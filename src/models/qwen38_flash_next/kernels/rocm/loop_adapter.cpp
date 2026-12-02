#include "src/models/qwen38_flash_next/kernels/rocm/loop_adapter.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <span>
#include <stdexcept>
#include <unordered_map>

#include "src/core/crypto/sha256.hpp"
#include "src/core/json.hpp"
#include "src/core/platform/mapped_file.hpp"
#include "src/core/safetensors.hpp"

namespace gufo::models::qwen38_flash_next::rocm {
namespace {

constexpr unsigned kWidth = LoopAdapter::kWidth;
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

  const float* Upload(std::span<const float> values) {
    float* p = nullptr;
    auto status = hipMalloc(&p, values.size_bytes());
    if (status != hipSuccess)
      throw std::runtime_error(std::string("loop adapter allocation: ") +
                               hipGetErrorString(status));
    adapter_.allocations.push_back(p);
    adapter_.bytes += values.size_bytes();
    status =
        hipMemcpy(p, values.data(), values.size_bytes(), hipMemcpyHostToDevice);
    if (status != hipSuccess)
      throw std::runtime_error(std::string("loop adapter upload: ") +
                               hipGetErrorString(status));
    return p;
  }

  const float* Gate(const std::string& base, const std::string& steps,
                    bool tanh = false) {
    const auto a = Get(base, {kWidth});
    const auto p = Get(steps + "_pass", {7, kWidth});
    const auto r = Get(steps + "_rem", {7, kWidth});
    std::vector<float> values(kWidth);
    for (unsigned i = 0; i < kWidth; ++i) {
      const float v = a[i] + p[i] + r[i];  // T=2: pass slot 0, remaining slot 0
      values[i] = tanh ? std::tanh(v) : v;
    }
    return Upload(values);
  }

  LoopPair Lora(const std::string& p, unsigned in, unsigned out, bool core,
                HeadOrder order = HeadOrder::Same,
                std::vector<float>* input_group = nullptr) {
    const auto a = Get(p + ".lora_a", {16, in});
    const auto b = Get(p + ".lora_b", {out, 16});
    std::array<float, 16> scale{};
    scale.fill(2.0F);  // alpha / rank = 32 / 16
    if (core) {
      const auto pass = Get(p + ".pass_delta", {7, 16});
      const auto rem = Get(p + ".rem_delta", {7, 16});
      for (unsigned i = 0; i < 16; ++i)
        scale[i] *= 1.0F + pass[i] + rem[i];
    }
    const float* device_a = nullptr;
    if (order == HeadOrder::Out) {
      std::vector<float> sorted(a.size());
      for (unsigned r = 0; r < 16; ++r)
        for (unsigned j = 0; j < in; ++j)
          sorted[r * in + j] = a[r * in + HfValueIndex(j, 128)];
      device_a = Upload(sorted);
    } else if (input_group) {
      input_group->insert(input_group->end(), a.begin(), a.end());
    } else {
      device_a = Upload(a);
    }
    std::vector<float> folded(b.size());
    for (unsigned i = 0; i < out; ++i) {
      unsigned src = i;
      if (order == HeadOrder::Value || order == HeadOrder::Scalar)
        src = HfValueIndex(i, order == HeadOrder::Scalar ? 1 : 128);
      else if (order == HeadOrder::Qkv && i >= 4096)
        src = 4096 + HfValueIndex(i - 4096, 128);
      for (unsigned j = 0; j < 16; ++j)
        folded[i * 16 + j] = b[src * 16 + j] * scale[j];
    }
    return {device_a, Upload(folded), int(in), int(out), 16};
  }

  void FinishInputs(const std::vector<float>& weights,
                    std::initializer_list<LoopPair*> pairs) {
    const float* a = Upload(weights);
    for (auto* p : pairs) {
      p->a = a;
      a += p->rank * p->in;
    }
  }

  void Read() {
    const std::string w = "workspace_entry.";
    adapter_.entry = {
        {Upload(Get(w + "entry_a", {128, 2 * kWidth})),
         Upload(Get(w + "entry_b", {kWidth, 128})), 2 * kWidth, kWidth, 128},
        Upload(Get(w + "norm_s.weight", {kWidth})),
        Upload(Get(w + "norm_a.weight", {kWidth})),
        Gate(w + "g_state_base", w + "g_state", true),
        Gate(w + "g_mix_base", w + "g_mix")};
    for (unsigned i = 0; i < adapter_.layers.size(); ++i) {
      const bool core = i < adapter_.mixers.size();
      std::string p;
      if (core) {
        p = "core_steps." + std::to_string(i) + ".";
        const auto m = p + "mixer.";
        adapter_.mixers[i] = {
            {Upload(Get(m + "mix_a", {128, kWidth})),
             Upload(Get(m + "mix_b", {kWidth, 128})), kWidth, kWidth, 128},
            Upload(Get(m + "norm.weight", {kWidth})),
            nullptr,
            Gate(m + "delta_kappa", m + "dkappa"),
            Gate(m + "gamma", m + "gamma")};
        p += "layer.";
      } else {
        p = "coda." + std::to_string(i - 16) + ".";
      }
      auto& l = adapter_.layers[i];
      std::vector<float> inputs;
      if ((i + 1) % 4) {
        const auto s = p + "linear_attn.";
        l.qkv =
            Lora(s + "in_proj_qkv", 2560, 10240, core, HeadOrder::Qkv, &inputs);
        l.z =
            Lora(s + "in_proj_z", 2560, 6144, core, HeadOrder::Value, &inputs);
        l.alpha =
            Lora(s + "in_proj_a", 2560, 48, core, HeadOrder::Scalar, &inputs);
        l.beta =
            Lora(s + "in_proj_b", 2560, 48, core, HeadOrder::Scalar, &inputs);
        FinishInputs(inputs, {&l.qkv, &l.z, &l.alpha, &l.beta});
        l.linear_out = Lora(s + "out_proj", 6144, 2560, core, HeadOrder::Out);
      } else {
        const auto s = p + "self_attn.";
        l.q = Lora(s + "q_proj", 2560, 12288, core, HeadOrder::Same, &inputs);
        l.k = Lora(s + "k_proj", 2560, 512, core, HeadOrder::Same, &inputs);
        l.v = Lora(s + "v_proj", 2560, 512, core, HeadOrder::Same, &inputs);
        FinishInputs(inputs, {&l.q, &l.k, &l.v});
        l.attn_out = Lora(s + "o_proj", 6144, 2560, core);
      }
      l.router = Lora(p + "mlp.gate", 2560, 512, core);
      const auto s = p + "mlp.shared_expert.";
      l.shared_gate = Lora(s + "gate_proj", 2560, 640, core);
      l.shared_up = Lora(s + "up_proj", 2560, 640, core);
      l.shared_down = Lora(s + "down_proj", 640, 2560, core);
    }
  }

private:
  LoopAdapter& adapter_;
  platform::ReadOnlyMappedFile file_;
  safetensors::Header header_;
  std::unordered_map<std::string, const safetensors::Tensor*> tensors_;
};
}  // namespace

std::unique_ptr<LoopAdapter> LoopAdapter::Load(const std::string& path) {
  ValidateConfig(path);
  auto result = std::make_unique<LoopAdapter>();
  result->allocations.reserve(600);
  Loader(*result, path).Read();
  return result;
}

LoopAdapter::~LoopAdapter() {
  for (auto* p : allocations)
    (void)hipFree(p);
}
}  // namespace gufo::models::qwen38_flash_next::rocm
