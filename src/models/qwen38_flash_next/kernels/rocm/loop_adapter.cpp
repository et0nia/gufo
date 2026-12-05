#include "src/models/qwen38_flash_next/kernels/rocm/loop_adapter.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <span>
#include <stdexcept>
#include <unordered_map>
#include <vector>

#include "gufo/ext/json.hpp"
#include "gufo/ext/platform/mapped_file.hpp"
#include "gufo/ext/safetensors.hpp"
#include "gufo/ext/sha256.hpp"

namespace gufo::models::qwen38_flash_next::rocm {
namespace {

constexpr unsigned kWidth = LoopAdapter::kWidth;
constexpr std::size_t kAlignFloats = 64;  // 256-byte alignment for float4 loads
enum class HeadOrder { Same, Qkv, Value, Scalar, Out };

platform::ReadOnlyMappedFile Open(const std::filesystem::path& path) {
  std::string error;
  auto file = platform::ReadOnlyMappedFile::Open(path, &error);
  if (!file.valid())
    throw std::runtime_error("loop adapter: " + path.string() + ": " + error);
  return file;
}

void ValidateConfig(std::filesystem::path path) {
  auto file = Open(path.replace_extension(".json"));
  const auto root =
      json::parse({reinterpret_cast<const char*>(file.data()), file.size()});
  const auto* c = root.find("loop_config");
  if (root.member_size("version") != 3 ||
      root.member_str("arch") != "qwen4_exp" || !c ||
      c->member_str("mode") != "gated_workspace" ||
      c->member_size("core_start") != 16 || c->member_size("core_end") != 32 ||
      c->member_size("coda_lora_layers") != 8 ||
      c->member_size("mixer_rank") != 128 ||
      c->member_size("entry_rank") != 128 ||
      c->member_size("lora_rank") != 16 ||
      c->member_size("router_lora_rank") != 16 ||
      c->member_size("coda_lora_rank") != 16 ||
      c->member_double("lora_alpha") != 32.0 ||
      !c->find("per_pass_conditioning") ||
      !c->find("per_pass_conditioning")->as_bool())
    throw std::runtime_error(
        "incompatible Qwen Flash-Next T=2 loop adapter configuration");
}

// GGUF tiles V heads across 16 key heads. The checkpoint groups the three
// value heads of each key head. The V rows (or output projection's columns)
// must undergo exactly the same permutation as the original weights.
int HfValueIndex(int gguf, int width) {
  const int h = gguf / width;
  return ((h % 16) * 3 + h / 16) * width + gguf % width;
}

class Loader {
public:
  Loader(LoopAdapter& adapter, const std::string& path)
      : adapter_(adapter),
        file_(Open(path)),
        header_(safetensors::Parse(
            std::as_bytes(std::span(file_.data(), file_.size())))) {
    for (const auto& t : header_.tensors)
      tensors_.emplace(t.name, &t);
    adapter_.identity = crypto::Sha256Hex({file_.data(), file_.size()});
    staged_.reserve(70 * 1024 * 1024);
  }

  std::vector<float> Get(const std::string& name,
                         std::initializer_list<std::uint64_t> shape) const {
    const auto it = tensors_.find(name);
    if (it == tensors_.end() || it->second->dtype != safetensors::Dtype::kF32 ||
        !std::ranges::equal(it->second->shape, shape))
      throw std::runtime_error("loop adapter: missing or incompatible tensor " +
                               name);
    const auto& t = *it->second;
    std::vector<float> values((t.end - t.begin) / sizeof(float));
    std::memcpy(values.data(), file_.data() + header_.payload_offset + t.begin,
                t.end - t.begin);
    return values;
  }

  void Stage(std::span<const float> values, const float** target) {
    const std::size_t rem = staged_.size() % kAlignFloats;
    if (rem != 0)
      staged_.resize(staged_.size() + (kAlignFloats - rem), 0.0F);
    const std::size_t offset = staged_.size();
    staged_.insert(staged_.end(), values.begin(), values.end());
    bindings_.push_back({target, offset});
  }

  void StageHalf(std::span<const __half> values, const __half** target) {
    const std::size_t rem = staged_.size() % kAlignFloats;
    if (rem != 0)
      staged_.resize(staged_.size() + (kAlignFloats - rem), 0.0F);
    const std::size_t offset = staged_.size();
    const std::size_t words = (values.size() + 1) / 2;
    staged_.resize(offset + words, 0.0F);
    std::memcpy(staged_.data() + offset, values.data(),
                values.size() * sizeof(__half));
    half_bindings_.push_back({target, offset});
  }

  void StageHalfPair(std::span<const float> values, const __half** hi_target,
                     const __half** lo_target, float* inv_scale) {
    float max_abs = 0.0F;
    for (float v : values)
      max_abs = std::max(max_abs, std::fabs(v));
    // Exact power-of-two shift places |v * scale| peak in [2048, 4096) so both
    // hi and lo planes stay normal FP16 (gfx1151 WMMA flushes FP16 denormals).
    double scale = 1.0;
    *inv_scale = 1.0F;
    if (max_abs > 0.0F) {
      int exp = 0;
      (void)std::frexp(double(max_abs), &exp);
      const int shift = 12 - exp;
      scale = std::ldexp(1.0, shift);
      *inv_scale = static_cast<float>(std::ldexp(1.0, -shift));
    }
    std::vector<__half> hi(values.size());
    std::vector<__half> lo(values.size());
    for (std::size_t i = 0; i < values.size(); ++i) {
      const double vs = double(values[i]) * scale;
      const __half h = __float2half_rn(static_cast<float>(vs));
      hi[i] = h;
      lo[i] = __float2half_rn(static_cast<float>(vs - double(__half2float(h))));
    }
    StageHalf(hi, hi_target);
    StageHalf(lo, lo_target);
  }

  std::vector<float> GateValues(const std::string& base,
                                const std::string& steps,
                                bool tanh = false) const {
    const auto a = Get(base, {kWidth});
    const auto p = Get(steps + "_pass", {7, kWidth});
    const auto r = Get(steps + "_rem", {7, kWidth});
    std::vector<float> values(kWidth);
    for (unsigned i = 0; i < kWidth; ++i) {
      const float v = a[i] + p[i] + r[i];  // T=2: pass slot 0, remaining slot 0
      values[i] = tanh ? std::tanh(v) : v;
    }
    return values;
  }

  void Gate(const std::string& base, const std::string& steps,
            const float** target, bool tanh = false) {
    Stage(GateValues(base, steps, tanh), target);
  }

  void Lora(LoopPair* dst, const std::string& p, unsigned in, unsigned out,
            bool core, HeadOrder order = HeadOrder::Same,
            std::vector<float>* input_group = nullptr) {
    const auto a = Get(p + ".lora_a", {16, in});
    const auto b = Get(p + ".lora_b", {out, 16});
    std::array<double, 16> scale{};
    scale.fill(2.0);  // alpha / rank = 32 / 16
    if (core) {
      const auto pass = Get(p + ".pass_delta", {7, 16});
      const auto rem = Get(p + ".rem_delta", {7, 16});
      for (unsigned i = 0; i < 16; ++i)
        scale[i] *= 1.0 + double(pass[i]) + double(rem[i]);
    }
    dst->in = int(in);
    dst->out = int(out);
    dst->rank = 16;
    if (order == HeadOrder::Out) {
      std::vector<float> sorted(a.size());
      for (unsigned r = 0; r < 16; ++r)
        for (unsigned j = 0; j < in; ++j)
          sorted[r * in + j] = a[r * in + HfValueIndex(j, 128)];
      Stage(sorted, &dst->a);
    } else if (input_group) {
      input_group->insert(input_group->end(), a.begin(), a.end());
    } else {
      Stage(a, &dst->a);
    }
    // Store B transposed as [16, out] with scale folded so Up reads coalesced
    // 128-byte slices across wave32 lanes.
    std::vector<float> bt(std::size_t(16) * out);
    for (unsigned i = 0; i < out; ++i) {
      unsigned src = i;
      if (order == HeadOrder::Value || order == HeadOrder::Scalar)
        src = HfValueIndex(i, order == HeadOrder::Scalar ? 1 : 128);
      else if (order == HeadOrder::Qkv && i >= 4096)
        src = 4096 + HfValueIndex(i - 4096, 128);
      for (unsigned r = 0; r < 16; ++r)
        bt[std::size_t(r) * out + i] =
            static_cast<float>(double(b[src * 16 + r]) * scale[r]);
    }
    Stage(bt, &dst->b);
  }

  void FinishInputs(const std::vector<float>& weights,
                    std::initializer_list<LoopPair*> pairs) {
    const std::size_t rem = staged_.size() % kAlignFloats;
    if (rem != 0)
      staged_.resize(staged_.size() + (kAlignFloats - rem), 0.0F);
    std::size_t offset = staged_.size();
    staged_.insert(staged_.end(), weights.begin(), weights.end());
    for (auto* p : pairs) {
      bindings_.push_back({&p->a, offset});
      offset += std::size_t(p->rank) * p->in;
    }
  }

  void Read() {
    const std::string w = "workspace_entry.";
    {
      auto& e = adapter_.entry;
      e.projection.in = 2 * int(kWidth);
      e.projection.out = int(kWidth);
      e.projection.rank = 128;
      StageHalfPair(Get(w + "entry_a", {128, 2 * kWidth}), &e.a_hi, &e.a_lo,
                    &e.inv_a_scale);
      StageHalfPair(Get(w + "entry_b", {kWidth, 128}), &e.b_hi, &e.b_lo,
                    &e.inv_b_scale);
      Stage(Get(w + "norm_s.weight", {kWidth}), &e.norm);
      Stage(Get(w + "norm_a.weight", {kWidth}), &e.anchor_norm);
      Gate(w + "g_state_base", w + "g_state", &e.state_gate, true);
      Gate(w + "g_mix_base", w + "g_mix", &e.delta_gate);
    }
    for (unsigned i = 0; i < adapter_.layers.size(); ++i) {
      const bool core = i < adapter_.mixers.size();
      std::string p;
      if (core) {
        p = "core_steps." + std::to_string(i) + ".";
        const auto m = p + "mixer.";
        auto& mix = adapter_.mixers[i];
        mix.projection.in = int(kWidth);
        mix.projection.out = int(kWidth);
        mix.projection.rank = 128;
        // Fold core mixer norm (~1.0) into mix_a; keep delta_gate (gamma)
        // separate so b_hi/b_lo retain uniform dynamic range in normal FP16.
        auto mix_a = Get(m + "mix_a", {128, kWidth});
        const auto norm = Get(m + "norm.weight", {kWidth});
        for (unsigned r = 0; r < 128; ++r)
          for (unsigned j = 0; j < kWidth; ++j)
            mix_a[std::size_t(r) * kWidth + j] = static_cast<float>(
                double(mix_a[std::size_t(r) * kWidth + j]) * double(norm[j]));
        StageHalfPair(mix_a, &mix.a_hi, &mix.a_lo, &mix.inv_a_scale);
        StageHalfPair(Get(m + "mix_b", {kWidth, 128}), &mix.b_hi, &mix.b_lo,
                      &mix.inv_b_scale);
        mix.norm = nullptr;
        mix.anchor_norm = nullptr;
        Gate(m + "delta_kappa", m + "dkappa", &mix.state_gate);
        Gate(m + "gamma", m + "gamma", &mix.delta_gate);
        p += "layer.";
      } else {
        p = "coda." + std::to_string(i - 16) + ".";
      }
      auto& l = adapter_.layers[i];
      std::vector<float> inputs;
      if ((i + 1) % 4) {
        const auto s = p + "linear_attn.";
        Lora(&l.qkv, s + "in_proj_qkv", 2560, 10240, core, HeadOrder::Qkv,
             &inputs);
        Lora(&l.z, s + "in_proj_z", 2560, 6144, core, HeadOrder::Value,
             &inputs);
        Lora(&l.alpha, s + "in_proj_a", 2560, 48, core, HeadOrder::Scalar,
             &inputs);
        Lora(&l.beta, s + "in_proj_b", 2560, 48, core, HeadOrder::Scalar,
             &inputs);
        FinishInputs(inputs, {&l.qkv, &l.z, &l.alpha, &l.beta});
        Lora(&l.linear_out, s + "out_proj", 6144, 2560, core, HeadOrder::Out);
      } else {
        const auto s = p + "self_attn.";
        Lora(&l.q, s + "q_proj", 2560, 12288, core, HeadOrder::Same, &inputs);
        Lora(&l.k, s + "k_proj", 2560, 512, core, HeadOrder::Same, &inputs);
        Lora(&l.v, s + "v_proj", 2560, 512, core, HeadOrder::Same, &inputs);
        FinishInputs(inputs, {&l.q, &l.k, &l.v});
        Lora(&l.attn_out, s + "o_proj", 6144, 2560, core);
      }
      Lora(&l.router, p + "mlp.gate", 2560, 512, core);
      const auto s = p + "mlp.shared_expert.";
      std::vector<float> shared_inputs;
      Lora(&l.shared_gate, s + "gate_proj", 2560, 640, core, HeadOrder::Same,
           &shared_inputs);
      Lora(&l.shared_up, s + "up_proj", 2560, 640, core, HeadOrder::Same,
           &shared_inputs);
      FinishInputs(shared_inputs, {&l.shared_gate, &l.shared_up});
      Lora(&l.shared_down, s + "down_proj", 640, 2560, core);
    }
    Commit();
  }

private:
  void Commit() {
    const std::size_t bytes = staged_.size() * sizeof(float);
    float* p = nullptr;
    auto status = hipMalloc(&p, bytes);
    if (status != hipSuccess)
      throw std::runtime_error(std::string("loop adapter allocation: ") +
                               hipGetErrorString(status));
    adapter_.buffer = p;
    adapter_.bytes = bytes;
    status = hipMemcpy(p, staged_.data(), bytes, hipMemcpyHostToDevice);
    if (status != hipSuccess)
      throw std::runtime_error(std::string("loop adapter upload: ") +
                               hipGetErrorString(status));
    for (const auto& [target, offset] : bindings_)
      *target = p + offset;
    for (const auto& [target, offset] : half_bindings_)
      *target = reinterpret_cast<const __half*>(p + offset);
  }

  struct Binding {
    const float** target;
    std::size_t offset;
  };
  struct HalfBinding {
    const __half** target;
    std::size_t offset;
  };
  LoopAdapter& adapter_;
  platform::ReadOnlyMappedFile file_;
  safetensors::Header header_;
  std::unordered_map<std::string, const safetensors::Tensor*> tensors_;
  std::vector<float> staged_;
  std::vector<Binding> bindings_;
  std::vector<HalfBinding> half_bindings_;
};
}  // namespace

std::unique_ptr<LoopAdapter> LoopAdapter::Load(const std::string& path) {
  ValidateConfig(path);
  auto result = std::make_unique<LoopAdapter>();
  Loader(*result, path).Read();
  return result;
}

LoopAdapter::~LoopAdapter() {
  if (buffer)
    (void)hipFree(buffer);
}
}  // namespace gufo::models::qwen38_flash_next::rocm
