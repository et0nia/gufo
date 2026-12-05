#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#include "gufo/ext/platform/mapped_file.hpp"
#include "gufo/ext/safetensors.hpp"
#include "qfn_mmq.h"
#include "src/models/qwen38_flash_next/kernels/rocm/kernels.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/loop_adapter.hpp"

namespace q = gufo::models::qwen38_flash_next::rocm;
namespace {

constexpr std::uint32_t kTokens = 19;
constexpr std::uint32_t kHidden = 2560;
constexpr std::uint32_t kStreams = 4;

void CheckHip(hipError_t error, const char* operation) {
  if (error != hipSuccess) {
    throw std::runtime_error(std::string(operation) + ": " +
                             hipGetErrorString(error));
  }
}

template<typename T>
class HipBuffer {
public:
  explicit HipBuffer(std::size_t count) : count_(count) {
    void* allocation = nullptr;
    CheckHip(hipMalloc(&allocation, bytes()), "hipMalloc");
    data_ = static_cast<T*>(allocation);
  }
  ~HipBuffer() {
    if (data_ != nullptr) {
      (void)hipFree(data_);
    }
  }

  HipBuffer(const HipBuffer&) = delete;
  HipBuffer& operator=(const HipBuffer&) = delete;
  HipBuffer(HipBuffer&&) = delete;
  HipBuffer& operator=(HipBuffer&&) = delete;

  [[nodiscard]] T* get() noexcept { return data_; }
  [[nodiscard]] std::size_t bytes() const noexcept {
    return count_ * sizeof(T);
  }

private:
  T* data_{nullptr};
  std::size_t count_{0};
};

std::uint32_t NextRandom(std::uint32_t* state) noexcept {
  *state ^= *state << 13;
  *state ^= *state >> 17;
  *state ^= *state << 5;
  return *state;
}

std::vector<float> MakeValues(std::size_t count, std::uint32_t seed,
                              float scale) {
  std::vector<float> values(count);
  for (float& value : values) {
    value = scale *
            static_cast<float>(static_cast<int>(NextRandom(&seed) & 0xFFFFU) -
                               32768) /
            32768.0F;
  }
  return values;
}

void Upload(HipBuffer<float>* destination, const std::vector<float>& source) {
  CheckHip(hipMemcpy(destination->get(), source.data(), destination->bytes(),
                     hipMemcpyHostToDevice),
           "upload");
}

std::vector<float> Download(HipBuffer<float>* source, std::size_t count) {
  std::vector<float> values(count);
  CheckHip(hipMemcpy(values.data(), source->get(), source->bytes(),
                     hipMemcpyDeviceToHost),
           "download");
  return values;
}

// Fusing the projection must preserve every downstream representation,
// including the inject partials' reduction order and quantization ties.
void CheckFusedProjection(std::uint32_t tokens) {
  constexpr std::size_t kRank = 320;
  constexpr std::size_t kDim = kStreams * kHidden;
  const std::size_t mixed_count = static_cast<std::size_t>(tokens) * kHidden;
  const std::size_t inject_count = static_cast<std::size_t>(tokens) * kStreams *
                                   q::HcInjectPartsVec4(kHidden);
  const std::size_t q8_bytes = q::Q8TiledBytes(tokens, kHidden);
  const auto low =
      MakeValues(static_cast<std::size_t>(tokens) * kRank, 0x12345678U, 1.0F);
  const auto norm =
      MakeValues(static_cast<std::size_t>(tokens) * kDim, 0x87654321U, 0.5F);
  std::vector<__half> low_half(low.size()), norm_half(norm.size());
  std::transform(low.begin(), low.end(), low_half.begin(),
                 [](float v) { return __float2half_rn(v); });
  std::transform(norm.begin(), norm.end(), norm_half.begin(),
                 [](float v) { return __float2half_rn(v); });
  std::vector<std::uint8_t> weights(kDim * (kRank / 32) * 34);
  std::uint32_t seed = 0xABCD0123U;
  for (std::size_t block = 0; block < weights.size() / 34; ++block) {
    const __half scale = __float2half_rn(
        static_cast<float>(1 + NextRandom(&seed) % 13) / 2048.0F);
    std::memcpy(weights.data() + block * 34, &scale, sizeof(scale));
    for (std::size_t j = 0; j < 32; ++j) {
      weights[block * 34 + 2 + j] = static_cast<std::uint8_t>(
          static_cast<int>(NextRandom(&seed) % 255) - 127);
    }
  }
  HipBuffer<std::uint8_t> d_up(weights.size());
  HipBuffer<__half> d_low(low.size()), d_norm(norm.size());
  HipBuffer<float> d_inject_w(kStreams * kDim);
  HipBuffer<float> d_gate(norm.size()), d_ref(mixed_count), d_out(mixed_count);
  HipBuffer<__half> d_ref_half(mixed_count), d_out_half(mixed_count);
  HipBuffer<std::uint8_t> d_ref_q8(q8_bytes), d_out_q8(q8_bytes);
  HipBuffer<float> d_ref_inject(inject_count), d_out_inject(inject_count);
  CheckHip(hipMemcpy(d_up.get(), weights.data(), d_up.bytes(),
                     hipMemcpyHostToDevice),
           "up weights");
  CheckHip(hipMemcpy(d_low.get(), low_half.data(), d_low.bytes(),
                     hipMemcpyHostToDevice),
           "low rank input");
  CheckHip(hipMemcpy(d_norm.get(), norm_half.data(), d_norm.bytes(),
                     hipMemcpyHostToDevice),
           "normalized streams");
  Upload(&d_inject_w, MakeValues(kStreams * kDim, 0xDEADBEEFU, 0.1F));
  CheckHip(hipMemset(d_ref_q8.get(), 0, q8_bytes), "clear reference Q8");
  CheckHip(hipMemset(d_out_q8.get(), 0, q8_bytes), "clear fused Q8");
  if (!q::DenseF16Gemm(d_up.get(), d_low.get(), d_gate.get(), tokens, kDim,
                       kRank, nullptr)) {
    throw std::runtime_error("HC reference projection rejected");
  }
  q::HcMixEpilogueVec4F16(d_norm.get(), d_gate.get(), d_inject_w.get(),
                          d_ref.get(), d_ref_half.get(), d_ref_q8.get(),
                          d_ref_inject.get(), tokens, kHidden, nullptr);
  const auto exact = [](auto& reference, auto& actual, const char* name) {
    std::vector<std::uint8_t> a(reference.bytes()), b(actual.bytes());
    CheckHip(
        hipMemcpy(a.data(), reference.get(), a.size(), hipMemcpyDeviceToHost),
        "reference download");
    CheckHip(hipMemcpy(b.data(), actual.get(), b.size(), hipMemcpyDeviceToHost),
             "fused download");
    if (a != b) {
      throw std::runtime_error(std::string("HC fusion changed ") + name);
    }
  };
  // Small case covers all optional outputs; the large ragged case also
  // replays the full path to catch cross-block races and tail writes.
  const unsigned first = tokens == 96 ? 0 : 7;
  const unsigned end = tokens == 96 ? 8 : 9;
  for (unsigned iteration = first; iteration < end; ++iteration) {
    const unsigned outputs = std::min(iteration, 7U);
    if (!q::HcMixF16Gemm(d_up.get(), d_low.get(), d_norm.get(),
                         outputs & 4 ? d_inject_w.get() : nullptr, d_out.get(),
                         outputs & 1 ? d_out_half.get() : nullptr,
                         outputs & 2 ? d_out_q8.get() : nullptr,
                         outputs & 4 ? d_out_inject.get() : nullptr, tokens,
                         kHidden, kRank, nullptr)) {
      throw std::runtime_error("HC fused projection rejected");
    }
    exact(d_ref, d_out, "F32 mixed row");
    if (outputs & 1)
      exact(d_ref_half, d_out_half, "F16 mixed row");
    if (outputs & 2)
      exact(d_ref_q8, d_out_q8, "Q8 mixed row");
    if (outputs & 4)
      exact(d_ref_inject, d_out_inject, "inject partials");
  }
  if (!q::HcMixF16Gemm(d_up.get(), d_low.get(), d_norm.get(), d_inject_w.get(),
                       nullptr, d_out_half.get(), nullptr, d_out_inject.get(),
                       tokens, kHidden, kRank, nullptr))
    throw std::runtime_error("HC F16-only projection rejected");
  exact(d_ref_half, d_out_half, "F16-only mixed row");
  exact(d_ref_inject, d_out_inject, "F16-only inject partials");
  std::cerr << "HC projection fusion exact at " << tokens << " tokens\n";
}

// A wide prefill pass gets the FFN mixer's inject partials from the
// attention combine (HcCombineF16 with inject_w); a short pass over the same
// rows computes them in the mixer epilogue (HcMixEpilogueVec4F16, and
// HcMixF16Gemm from 96 rows). Each token's partials must not depend on which
// pass computes them, bit for bit: a 1-ulp difference changes the stream
// weights of the next combine and with them the greedy tokens.
void CheckFusedInjectPartials(std::uint32_t tokens) {
  constexpr std::size_t kRank = 320;
  constexpr std::size_t kDim = kStreams * kHidden;
  constexpr float kEps = 1e-6F;
  const std::uint32_t parts = q::HcInjectPartsVec4(kHidden);
  const std::size_t rows = std::size_t{tokens} * kDim;
  const std::size_t inject_count = std::size_t{tokens} * kStreams * parts;
  HipBuffer<float> d_res(rows), d_block(std::size_t{tokens} * kHidden);
  HipBuffer<float> d_inject(inject_count), d_gamma(kDim);
  HipBuffer<float> d_inject_w(kStreams * kDim), d_defer(tokens * kStreams);
  HipBuffer<float> d_fused(inject_count), d_epilogue(inject_count);
  HipBuffer<float> d_gemm(inject_count), d_gate(rows);
  HipBuffer<float> d_mixed(std::size_t{tokens} * kHidden);
  HipBuffer<__half> d_xn(rows);
  Upload(&d_res, MakeValues(rows, 0x51CE0001U + tokens, 0.8F));
  Upload(&d_block,
         MakeValues(std::size_t{tokens} * kHidden, 0x51CE0002U, 0.3F));
  Upload(&d_inject, MakeValues(inject_count, 0x51CE0003U, 2.0F));
  auto gamma = MakeValues(kDim, 0x51CE0004U, 0.5F);
  for (float& g : gamma)
    g += 1.0F;
  Upload(&d_gamma, gamma);
  Upload(&d_inject_w, MakeValues(kStreams * kDim, 0x51CE0005U, 0.05F));
  Upload(&d_gate, MakeValues(rows, 0x51CE0006U, 2.0F));
  if (!q::HcCombineF16(d_res.get(), d_block.get(), d_inject.get(), parts,
                       d_gamma.get(), d_xn.get(), nullptr, tokens, kHidden,
                       kStreams, kEps, nullptr, d_defer.get(), d_fused.get(),
                       d_inject_w.get()))
    throw std::runtime_error("deferring HC combine rejected");
  q::HcMixEpilogueVec4F16(d_xn.get(), d_gate.get(), d_inject_w.get(),
                          d_mixed.get(), nullptr, nullptr, d_epilogue.get(),
                          tokens, kHidden, nullptr);
  const auto fused = Download(&d_fused, inject_count);
  const auto epilogue = Download(&d_epilogue, inject_count);
  std::size_t diffs = 0;
  for (std::size_t i = 0; i < inject_count; ++i)
    diffs += std::memcmp(&fused[i], &epilogue[i], sizeof(float)) != 0;
  std::cout << "HC inject partials, fused combine vs mixer epilogue at "
            << tokens << " tokens: " << diffs << " of " << inject_count
            << " differ\n";
  if (diffs != 0)
    throw std::runtime_error("HC inject partials depend on the pass route");
  if (tokens >= 96) {
    // The fused projection's partials (HcMixF16Gemm) over the same norm.
    std::vector<std::uint8_t> weights(kDim * (kRank / 32) * 34, 0);
    HipBuffer<std::uint8_t> d_up(weights.size());
    HipBuffer<__half> d_low(std::size_t{tokens} * kRank);
    CheckHip(hipMemcpy(d_up.get(), weights.data(), d_up.bytes(),
                       hipMemcpyHostToDevice),
             "zero up weights");
    CheckHip(hipMemset(d_low.get(), 0, d_low.bytes()), "zero low rank");
    if (!q::HcMixF16Gemm(d_up.get(), d_low.get(), d_xn.get(), d_inject_w.get(),
                         d_mixed.get(), nullptr, nullptr, d_gemm.get(), tokens,
                         kHidden, kRank, nullptr))
      throw std::runtime_error("HC fused projection rejected");
    const auto gemm = Download(&d_gemm, inject_count);
    if (std::memcmp(gemm.data(), fused.data(), inject_count * sizeof(float)))
      throw std::runtime_error("HC projection inject partials differ");
    std::cout << "HC inject partials, fused projection equal at " << tokens
              << " tokens\n";
  }
}

std::vector<std::uint8_t> MakeQ8_0(std::size_t blocks, std::uint32_t seed) {
  std::vector<std::uint8_t> weights(blocks * 34);
  for (std::size_t block = 0; block < blocks; ++block) {
    const __half scale = __float2half_rn(
        static_cast<float>(1 + NextRandom(&seed) % 13) / 2048.0F);
    std::memcpy(weights.data() + block * 34, &scale, sizeof(scale));
    for (std::size_t j = 0; j < 32; ++j) {
      weights[block * 34 + 2 + j] = static_cast<std::uint8_t>(
          static_cast<int>(NextRandom(&seed) % 255) - 127);
    }
  }
  return weights;
}

template<typename T>
std::vector<std::uint8_t> Bytes(HipBuffer<T>* buffer) {
  std::vector<std::uint8_t> bytes(buffer->bytes());
  CheckHip(hipMemcpy(bytes.data(), buffer->get(), bytes.size(),
                     hipMemcpyDeviceToHost),
           "download bytes");
  return bytes;
}

// Compare the one-launch decode mixer with the scalar or batch sequence,
// including small unsaturated activations and every active representation,
// across repeated launches and graph replays (the counters reset).
enum class MixerReference { Scalar, Batch };

// With `with_moe`, the fused launch also runs the MoE epilogue that writes
// block_out (reference: MoeEpilogue, then the mixer reading it).
void CheckFusedDecodeMixer(std::uint32_t tokens, bool with_inject,
                           float input_scale = 1.0F,
                           MixerReference reference = MixerReference::Scalar,
                           bool with_moe = false) {
  constexpr std::uint32_t kRank = 320;
  constexpr std::size_t kDim = std::size_t{kStreams} * kHidden;
  constexpr float kEps = 1e-6F;
  const std::uint32_t parts = q::HcInjectParts(kHidden);
  const std::uint32_t lo_cols =
      static_cast<std::uint32_t>(qfn_mmq_q8_1_bytes(1, kRank) / 36 * 32);
  const std::size_t rows = std::size_t{tokens} * kDim;
  const std::size_t mixed_count = std::size_t{tokens} * kHidden;
  const std::size_t inject_count = std::size_t{tokens} * kStreams * parts;
  const auto down = MakeQ8_0(kRank * kDim / 32, 0x5EED0001U + tokens);
  const auto up = MakeQ8_0(kDim * kRank / 32, 0x5EED0002U + tokens);
  const auto res = MakeValues(rows, 0x0123ABCDU + tokens, input_scale);
  const auto block_out =
      MakeValues(mixed_count, 0x0BADF00DU + tokens, 0.25F * input_scale);
  const auto inject = MakeValues(inject_count, 0xC0FFEE00U + tokens, 0.05F);
  auto gamma = MakeValues(kDim, 0x6A6A6A6AU, 0.25F);
  for (float& g : gamma) {
    g += 1.0F;
  }
  const auto inject_w = MakeValues(kStreams * kDim, 0x1F1F1F1FU, 0.02F);

  HipBuffer<std::uint8_t> d_down(down.size()), d_up(up.size());
  CheckHip(
      hipMemcpy(d_down.get(), down.data(), down.size(), hipMemcpyHostToDevice),
      "down weights");
  CheckHip(hipMemcpy(d_up.get(), up.data(), up.size(), hipMemcpyHostToDevice),
           "up weights");
  HipBuffer<float> d_block_out(mixed_count), d_inject(inject_count);
  HipBuffer<float> d_gamma(kDim), d_inject_w(kStreams * kDim);
  Upload(&d_block_out, block_out);
  // The MoE epilogue's operands: ten slot rows per token, their weights, the
  // shared expert's rows and its gate logit, one of 513 router columns.
  constexpr std::uint32_t kSlots = 10;
  constexpr std::uint32_t kGateStride = 513;
  const std::size_t slot_count = mixed_count * kSlots;
  HipBuffer<float> d_moe_rows(slot_count),
      d_moe_w(std::size_t{tokens} * kSlots);
  HipBuffer<float> d_moe_shared(mixed_count);
  HipBuffer<float> d_moe_gate(std::size_t{tokens} * kGateStride);
  HipBuffer<float> d_moe_out(mixed_count);
  if (with_moe) {
    Upload(&d_moe_rows,
           MakeValues(slot_count, 0x0E0E0000U + tokens, 0.5F * input_scale));
    auto w =
        MakeValues(std::size_t{tokens} * kSlots, 0x0E0E1000U + tokens, 0.05F);
    for (float& v : w)
      v += 0.1F;
    Upload(&d_moe_w, w);
    Upload(&d_moe_shared,
           MakeValues(mixed_count, 0x0E0E2000U + tokens, 0.25F * input_scale));
    Upload(&d_moe_gate, MakeValues(std::size_t{tokens} * kGateStride,
                                   0x0E0E3000U + tokens, 2.0F));
    q::MoeEpilogue(d_moe_rows.get(), d_moe_w.get(), d_moe_shared.get(),
                   d_moe_gate.get() + kGateStride - 1, kGateStride,
                   d_block_out.get(), tokens, kSlots, kHidden, nullptr);
    CheckHip(hipDeviceSynchronize(), "MoE epilogue reference");
  }
  Upload(&d_inject, inject);
  Upload(&d_gamma, gamma);
  Upload(&d_inject_w, inject_w);
  HipBuffer<std::uint8_t> d_state(q::HcMixQ8FusedStateBytes());
  CheckHip(hipMemset(d_state.get(), 0, d_state.bytes()), "clear state");
  HipBuffer<float> d_gate(rows);

  struct Outputs {
    explicit Outputs(std::uint32_t n, std::uint32_t lo_cols)
        : res(std::size_t{n} * kDim),
          xn(std::size_t{n} * kDim),
          xn_q8(qfn_mmq_q8_1_bytes(static_cast<int>(n), kDim)),
          lo(std::size_t{n} * kRank),
          lo_q8(qfn_mmq_q8_1_bytes(static_cast<int>(n), lo_cols)),
          mixed(std::size_t{n} * kHidden),
          mixed_q8(qfn_mmq_q8_1_bytes(static_cast<int>(n), kHidden)),
          inject(std::size_t{n} * kStreams * q::HcInjectParts(kHidden)) {}
    HipBuffer<float> res, xn;
    HipBuffer<std::uint8_t> xn_q8;
    HipBuffer<float> lo;
    HipBuffer<std::uint8_t> lo_q8;
    HipBuffer<float> mixed;
    HipBuffer<std::uint8_t> mixed_q8;
    HipBuffer<float> inject;
  };
  // Poisons every output (a skipped write cannot match) and reloads res.
  const auto reset = [&](Outputs* o, unsigned char poison) {
    CheckHip(hipMemset(o->xn.get(), poison, o->xn.bytes()), "poison");
    CheckHip(hipMemset(o->xn_q8.get(), poison, o->xn_q8.bytes()), "poison");
    CheckHip(hipMemset(o->lo.get(), poison, o->lo.bytes()), "poison");
    CheckHip(hipMemset(o->lo_q8.get(), poison, o->lo_q8.bytes()), "poison");
    CheckHip(hipMemset(o->mixed.get(), poison, o->mixed.bytes()), "poison");
    CheckHip(hipMemset(o->mixed_q8.get(), poison, o->mixed_q8.bytes()),
             "poison");
    CheckHip(hipMemset(o->inject.get(), poison, o->inject.bytes()), "poison");
    Upload(&o->res, res);
    if (with_moe)
      CheckHip(hipMemset(d_moe_out.get(), poison, d_moe_out.bytes()), "poison");
  };
  const float* w_inject = with_inject ? d_inject_w.get() : nullptr;
  Outputs ref(tokens, lo_cols), out(tokens, lo_cols);
  reset(&ref, 0x5A);
  if (reference == MixerReference::Batch) {
    // Current production CombineBatch/HcMixBatch reference, not the scalar
    // HcCombineQ8_1/SiluScaleQ8_1 sequence used by the original fused test.
    q::HcCombine(ref.res.get(), d_block_out.get(), d_inject.get(), parts,
                 d_gamma.get(), ref.xn.get(), tokens, kHidden, kStreams, kEps,
                 nullptr, true);
    if (qfn_mmq_quantize_q8_1(ref.xn.get(), ref.xn_q8.get(), tokens, kDim,
                              nullptr) != 0 ||
        qfn_mmq_q8_0_dense_vec_preq(
            d_down.get(), nullptr, ref.xn_q8.get(), ref.lo.get(), kRank,
            static_cast<int>(tokens), kDim, nullptr) != 0)
      throw std::runtime_error("batch down reference rejected");
    q::SiluScale(ref.lo.get(), 1.0F / kStreams, std::size_t{tokens} * kRank,
                 nullptr);
    if (qfn_mmq_quantize_q8_1(ref.lo.get(), ref.lo_q8.get(), tokens, kRank,
                              nullptr) != 0 ||
        qfn_mmq_q8_0_dense_vec_preq(
            d_up.get(), nullptr, ref.lo_q8.get(), d_gate.get(), kDim,
            static_cast<int>(tokens), kRank, nullptr) != 0)
      throw std::runtime_error("batch up reference rejected");
    q::HcMixEpilogue(ref.xn.get(), d_gate.get(), w_inject, ref.mixed.get(),
                     with_inject ? ref.inject.get() : nullptr, tokens, kHidden,
                     kStreams, nullptr);
    if (qfn_mmq_quantize_q8_1(ref.mixed.get(), ref.mixed_q8.get(), tokens,
                              kHidden, nullptr) != 0)
      throw std::runtime_error(
          "batch consumer quantization reference rejected");
  } else {
    if (!q::HcCombineQ8_1(ref.res.get(), d_block_out.get(), d_inject.get(),
                          parts, d_gamma.get(), ref.xn.get(), ref.xn_q8.get(),
                          tokens, kHidden, kStreams, kEps, nullptr) ||
        qfn_mmq_q8_0_dense_vec_preq(
            d_down.get(), nullptr, ref.xn_q8.get(), ref.lo.get(), kRank,
            static_cast<int>(tokens), kDim, nullptr) != 0 ||
        !q::SiluScaleQ8_1(ref.lo.get(), 1.0F / kStreams, tokens, kRank, lo_cols,
                          ref.lo_q8.get(), nullptr) ||
        qfn_mmq_q8_0_dense_vec_preq(
            d_up.get(), nullptr, ref.lo_q8.get(), d_gate.get(), kDim,
            static_cast<int>(tokens), kRank, nullptr) != 0) {
      throw std::runtime_error("decode mixer reference rejected");
    }
    q::HcMixEpilogue(ref.xn.get(), d_gate.get(), w_inject, ref.mixed.get(),
                     with_inject ? ref.inject.get() : nullptr, tokens, kHidden,
                     kStreams, nullptr, ref.mixed_q8.get());
  }
  CheckHip(hipDeviceSynchronize(), "decode mixer reference");

  const q::HcFusedMix mix{d_down.get(),
                          d_up.get(),
                          out.res.get(),
                          d_block_out.get(),
                          d_inject.get(),
                          parts,
                          d_gamma.get(),
                          out.xn.get(),
                          out.xn_q8.get(),
                          out.lo.get(),
                          out.lo_q8.get(),
                          lo_cols,
                          w_inject,
                          out.mixed.get(),
                          out.mixed_q8.get(),
                          with_inject ? out.inject.get() : nullptr,
                          kHidden,
                          kStreams,
                          kRank,
                          kEps,
                          1.0F / kStreams};
  q::HcFusedMix moe_mix = mix;
  if (with_moe) {
    moe_mix.block_out = d_moe_out.get();
    moe_mix.moe_out = d_moe_rows.get();
    moe_mix.moe_block_out = d_moe_out.get();
    moe_mix.moe_weights = d_moe_w.get();
    moe_mix.moe_shared = d_moe_shared.get();
    moe_mix.moe_gate = d_moe_gate.get() + kGateStride - 1;
    moe_mix.moe_gate_stride = kGateStride;
    moe_mix.moe_k = kSlots;
  }
  const q::HcFusedMix& launched = with_moe ? moe_mix : mix;
  const auto compare = [&](const char* when) {
    const auto check = [&](auto& a, auto& b, const char* name) {
      if (Bytes(&a) != Bytes(&b)) {
        throw std::runtime_error(std::string("fused decode mixer changed ") +
                                 name + " (" + when + ", " +
                                 std::to_string(tokens) + " tokens)");
      }
    };
    check(ref.res, out.res, "res");
    check(ref.xn, out.xn, "xn");
    check(ref.xn_q8, out.xn_q8, "xn Q8_1");
    check(ref.lo, out.lo, "lo");
    // Only each row's ten blocks are written; its padding keeps the poison.
    const auto lo_ref = Bytes(&ref.lo_q8);
    const auto lo_out = Bytes(&out.lo_q8);
    for (std::uint32_t t = 0; t < tokens; ++t) {
      const auto row = static_cast<std::ptrdiff_t>(t * lo_cols / 32 * 36);
      if (!std::equal(lo_ref.begin() + row,
                      lo_ref.begin() + row + kRank / 32 * 36,
                      lo_out.begin() + row)) {
        throw std::runtime_error(std::string("fused decode mixer changed ") +
                                 "lo Q8_1 (" + when + ", " +
                                 std::to_string(tokens) + " tokens)");
      }
    }
    check(ref.mixed, out.mixed, "mixed");
    check(ref.mixed_q8, out.mixed_q8, "mixed Q8_1");
    if (with_moe) {
      check(d_block_out, d_moe_out, "MoE epilogue block_out");
    }
    if (with_inject) {
      check(ref.inject, out.inject, "inject partials");
    }
  };
  // Eager launches, then a captured graph replayed from poisoned outputs.
  for (int launch = 0; launch < 3; ++launch) {
    reset(&out, static_cast<unsigned char>(0xA5 + launch));
    if (!q::HcMixQ8Fused(d_state.get(), launched, tokens, nullptr)) {
      throw std::runtime_error("fused decode mixer rejected");
    }
    CheckHip(hipDeviceSynchronize(), "fused decode mixer");
    compare("eager");
  }
  if (with_inject) {
    // Decode reads and rewrites one inject buffer (s_.inject).
    reset(&out, 0x77);
    Upload(&out.inject, inject);
    q::HcFusedMix aliased = launched;
    aliased.inject = out.inject.get();
    if (!q::HcMixQ8Fused(d_state.get(), aliased, tokens, nullptr)) {
      throw std::runtime_error("fused decode mixer rejected");
    }
    CheckHip(hipDeviceSynchronize(), "aliased fused decode mixer");
    compare("in-place inject");
  }
  hipStream_t stream = nullptr;
  CheckHip(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking), "stream");
  hipGraph_t graph = nullptr;
  hipGraphExec_t exec = nullptr;
  CheckHip(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal),
           "capture");
  const bool captured =
      q::HcMixQ8Fused(d_state.get(), launched, tokens, stream);
  CheckHip(hipStreamEndCapture(stream, &graph), "capture end");
  if (!captured) {
    throw std::runtime_error("fused decode mixer capture rejected");
  }
  CheckHip(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0),
           "instantiate");
  for (int replay = 0; replay < 3; ++replay) {
    reset(&out, static_cast<unsigned char>(0x3C + replay));
    // The poison memsets run on the legacy NULL stream, which does not
    // order with launches on this non-blocking stream; drain them before
    // replaying, the idiom the eager paths above already use.
    CheckHip(hipDeviceSynchronize(), "poison drain");
    CheckHip(hipGraphLaunch(exec, stream), "replay");
    CheckHip(hipStreamSynchronize(stream), "replay sync");
    compare("graph replay");
  }
  (void)hipGraphExecDestroy(exec);
  (void)hipGraphDestroy(graph);
  (void)hipStreamDestroy(stream);
  // Guards: the compared outputs are finite and carry real signal.
  for (auto* buffer : {&out.res, &out.xn, &out.lo, &out.mixed}) {
    const auto values = Download(buffer, buffer->bytes() / sizeof(float));
    std::size_t nonzero = 0;
    for (const float v : values) {
      if (!std::isfinite(v)) {
        throw std::runtime_error("fused decode mixer output not finite");
      }
      nonzero += v != 0.0F;
    }
    if (nonzero * 10 < values.size() * 9) {
      throw std::runtime_error("fused decode mixer output mostly zero");
    }
  }
  std::cout << "HC fused decode mixer exact at " << tokens << " tokens"
            << (with_inject ? " with" : " without") << " inject"
            << (with_moe ? " and the MoE epilogue" : "") << "\n";
}

void CheckLoopAdapter(const std::string& path) {
  constexpr int width = kHidden * kStreams;
  auto file = gufo::platform::ReadOnlyMappedFile::Open(path);
  if (!file.valid())
    throw std::runtime_error("cannot read test checkpoint");
  auto header = gufo::safetensors::Parse(
      std::as_bytes(std::span(file.data(), file.size())));
  std::map<std::string, std::vector<float>> weights;
  for (const auto& t : header.tensors) {
    if (t.dtype != gufo::safetensors::Dtype::kF32)
      continue;
    auto& values = weights[t.name];
    values.resize((t.end - t.begin) / sizeof(float));
    std::memcpy(values.data(), file.data() + header.payload_offset + t.begin,
                t.end - t.begin);
  }
  const auto weight = [&](const std::string& name) {
    return weights.at(name).data();
  };
  const auto matvec = [](const float* matrix, const std::vector<float>& x,
                         int out) {
    std::vector<float> result(out);
    for (int i = 0; i < out; ++i) {
      double sum = 0;
      for (std::size_t j = 0; j < x.size(); ++j)
        sum += double(matrix[i * x.size() + j]) * x[j];
      result[i] = static_cast<float>(sum);
    }
    return result;
  };
  const auto check = [](const auto& expect, const auto& got,
                        const char* what = "loop") {
    float scale = 0, error = 0;
    for (std::size_t i = 0; i < expect.size(); ++i) {
      if (!std::isfinite(got[i]))
        throw std::runtime_error(std::string("nonfinite ") + what + " output");
      scale = std::max(scale, std::abs(expect[i]));
      error = std::max(error, std::abs(expect[i] - got[i]));
    }
    if (!(scale > 1e-8F && error <= 5e-5F * scale + 1e-9F))
      throw std::runtime_error(
          std::string(what) + " FP32 reference mismatch: " +
          std::to_string(error) + " (scale " + std::to_string(scale) + ")");
  };
  auto anchor = MakeValues(width, 523, 0.7F);
  auto prev = MakeValues(width, 752, 0.3F);
  const auto rms = [](const auto& x, int group) {
    double sum = 0;
    for (unsigned j = 0; j < kHidden; ++j) {
      const float v = x[group * kHidden + j];
      sum += double(v) * v;
    }
    return static_cast<float>(std::sqrt(sum / kHidden + 1e-6));
  };
  std::vector<float> cat(2 * width), msg(width), expected(width);
  const std::string entry = "workspace_entry.";
  const std::string mixer = "core_steps.0.mixer.";
  for (unsigned g = 0; g < kStreams; ++g) {
    const float ra = rms(anchor, g), rp = rms(prev, g);
    for (unsigned i = g * kHidden; i < (g + 1) * kHidden; ++i) {
      cat[i] = prev[i] / rp * weight(entry + "norm_s.weight")[i];
      cat[width + i] = anchor[i] / ra * weight(entry + "norm_a.weight")[i];
      msg[i] = prev[i] / rp * weight(mixer + "norm.weight")[i];
      const float gs = weight(entry + "g_state_base")[i] +
                       weight(entry + "g_state_pass")[i] +
                       weight(entry + "g_state_rem")[i];
      expected[i] = anchor[i] + std::tanh(gs) * (cat[i] * ra - anchor[i]);
    }
  }
  const auto we = matvec(weight(entry + "entry_b"),
                         matvec(weight(entry + "entry_a"), cat, 128), width);
  const auto mixed = matvec(weight(mixer + "mix_b"),
                            matvec(weight(mixer + "mix_a"), msg, 128), width);
  for (int i = 0; i < width; ++i) {
    expected[i] += we[i] * (weight(entry + "g_mix_base")[i] +
                            weight(entry + "g_mix_pass")[i] +
                            weight(entry + "g_mix_rem")[i]);
    const float dk = weight(mixer + "delta_kappa")[i] +
                     weight(mixer + "dkappa_pass")[i] +
                     weight(mixer + "dkappa_rem")[i];
    const float g = weight(mixer + "gamma")[i] +
                    weight(mixer + "gamma_pass")[i] +
                    weight(mixer + "gamma_rem")[i];
    expected[i] += expected[i] * dk + mixed[i] * g;
  }
  auto adapter = q::LoopAdapter::Load(path);
  HipBuffer<float> res(width), saved(width), last(width),
      scratch(q::LoopAdapter::kMixerWorkPerRow);
  hipblasHandle_t blas{};
  if (hipblasCreate(&blas) != HIPBLAS_STATUS_SUCCESS)
    throw std::runtime_error("hipBLAS init");
  struct Release {
    hipblasHandle_t h;
    ~Release() { hipblasDestroy(h); }
  } release{blas};
  std::string error;
  Upload(&res, anchor);
  if (!adapter->Before(16, res.get(), saved.get(), last.get(), 1, scratch.get(),
                       blas, nullptr, &error))
    throw std::runtime_error(error);
  Upload(&res, prev);
  if (!adapter->Before(32, res.get(), saved.get(), last.get(), 1, scratch.get(),
                       blas, nullptr, &error))
    throw std::runtime_error(error);
  check(expected, Download(&res, width));

  // Compare a corrected GDN projection in HF head order, including the
  // pass-conditioned rank gate, and a coda projection without that gate.
  std::vector<float> x(anchor.begin(), anchor.begin() + kHidden);
  HipBuffer<float> input(kHidden), result(48);
  Upload(&input, x);
  for (const int index : {0, 16}) {
    const std::string p = index == 0
                              ? "core_steps.0.layer.linear_attn.in_proj_a."
                              : "coda.0.linear_attn.in_proj_a.";
    auto low = matvec(weight(p + "lora_a"), x, 16);
    for (int i = 0; i < 16; ++i)
      low[i] *= 2 * (index == 0 ? 1 + weight(p + "pass_delta")[i] +
                                      weight(p + "rem_delta")[i]
                                : 1);
    auto hf = matvec(weight(p + "lora_b"), low, 48);
    std::vector<float> ordered;
    for (int v = 0; v < 3; ++v)
      for (int k = 0; k < 16; ++k)
        ordered.push_back(hf[k * 3 + v]);
    CheckHip(hipMemset(result.get(), 0, result.bytes()), "clear loop result");
    if (!q::LoopAdd(adapter->layers[index].alpha, input.get(), result.get(), 1,
                    48, scratch.get(), blas, nullptr, &error))
      throw std::runtime_error(error);
    check(ordered, Download(&result, 48));
  }
  // Verify mixer Before(16/32/33) across ragged small and wide row counts.
  for (const int n_rows : {1, 2, 7, 8, 9, 64, 65, 130}) {
    const auto a_batch = MakeValues(n_rows * width, 523 + n_rows, 0.7F);
    const auto p_batch = MakeValues(n_rows * width, 752 + n_rows, 0.3F);
    HipBuffer<float> d_res(n_rows * width), d_anc(n_rows * width),
        d_prev(n_rows * width),
        d_work(n_rows * q::LoopAdapter::kMixerWorkPerRow);
    Upload(&d_res, a_batch);
    if (!adapter->Before(16, d_res.get(), d_anc.get(), d_prev.get(), n_rows,
                         d_work.get(), blas, nullptr, &error))
      throw std::runtime_error(error);
    Upload(&d_res, p_batch);
    if (!adapter->Before(32, d_res.get(), d_anc.get(), d_prev.get(), n_rows,
                         d_work.get(), blas, nullptr, &error) ||
        !adapter->Before(33, d_res.get(), d_anc.get(), d_prev.get(), n_rows,
                         d_work.get(), blas, nullptr, &error))
      throw std::runtime_error(error);
    const auto got = Download(&d_res, n_rows * width);
    const std::string mixer1 = "core_steps.1.mixer.";
    for (int t = 0; t < n_rows; ++t) {
      if (n_rows > 65 && t > 2 && t != 15 && t != 16 && t != 31 && t != 32 &&
          t != 63 && t != 64 && t != 65 && t != 95 && t != 96 && t != 127 &&
          t != 128 && t != 129)
        continue;
      std::vector<float> ta(a_batch.begin() + t * width,
                            a_batch.begin() + (t + 1) * width);
      std::vector<float> tp(p_batch.begin() + t * width,
                            p_batch.begin() + (t + 1) * width);
      std::vector<float> tcat(2 * width), tmsg0(width), tmsg1(width),
          texp(width);
      for (unsigned g = 0; g < kStreams; ++g) {
        const float ra = rms(ta, g), rp = rms(tp, g);
        for (unsigned i = g * kHidden; i < (g + 1) * kHidden; ++i) {
          tcat[i] = tp[i] / rp * weight(entry + "norm_s.weight")[i];
          tcat[width + i] = ta[i] / ra * weight(entry + "norm_a.weight")[i];
          tmsg0[i] = tp[i] / rp * weight(mixer + "norm.weight")[i];
          tmsg1[i] = tp[i] / rp * weight(mixer1 + "norm.weight")[i];
          const float gs = weight(entry + "g_state_base")[i] +
                           weight(entry + "g_state_pass")[i] +
                           weight(entry + "g_state_rem")[i];
          texp[i] = ta[i] + std::tanh(gs) * (tcat[i] * ra - ta[i]);
        }
      }
      const auto we_t =
          matvec(weight(entry + "entry_b"),
                 matvec(weight(entry + "entry_a"), tcat, 128), width);
      const auto m0_t =
          matvec(weight(mixer + "mix_b"),
                 matvec(weight(mixer + "mix_a"), tmsg0, 128), width);
      const auto m1_t =
          matvec(weight(mixer1 + "mix_b"),
                 matvec(weight(mixer1 + "mix_a"), tmsg1, 128), width);
      for (int i = 0; i < width; ++i) {
        texp[i] += we_t[i] * (weight(entry + "g_mix_base")[i] +
                              weight(entry + "g_mix_pass")[i] +
                              weight(entry + "g_mix_rem")[i]);
        const float dk0 = weight(mixer + "delta_kappa")[i] +
                          weight(mixer + "dkappa_pass")[i] +
                          weight(mixer + "dkappa_rem")[i];
        const float g0 = weight(mixer + "gamma")[i] +
                         weight(mixer + "gamma_pass")[i] +
                         weight(mixer + "gamma_rem")[i];
        texp[i] += texp[i] * dk0 + m0_t[i] * g0;
        const float dk1 = weight(mixer1 + "delta_kappa")[i] +
                          weight(mixer1 + "dkappa_pass")[i] +
                          weight(mixer1 + "dkappa_rem")[i];
        const float g1 = weight(mixer1 + "gamma")[i] +
                         weight(mixer1 + "gamma_pass")[i] +
                         weight(mixer1 + "gamma_rem")[i];
        texp[i] += texp[i] * dk1 + m1_t[i] * g1;
      }
      std::vector<float> trow(got.begin() + t * width,
                              got.begin() + (t + 1) * width);
      check(texp, trow);
      float mixer_err = 0.0F;
      float mixer_scale = 0.0F;
      for (int i = 0; i < width; ++i) {
        mixer_err = std::max(mixer_err, std::fabs(texp[i] - trow[i]));
        mixer_scale = std::max(mixer_scale, std::fabs(texp[i]));
      }
      const float tight = n_rows <= 64 ? 2e-6F : 1e-5F;
      if (mixer_err > tight * mixer_scale + 1e-9F) {
        throw std::runtime_error(
            "loop mixer FP16-pair error exceeded tight contract: " +
            std::to_string(mixer_err) + " (scale " +
            std::to_string(mixer_scale) + ", rows=" + std::to_string(n_rows) +
            ")");
      }
    }
  }
  // Distinct token rows and a sentinel column check the grouped low-rank
  // offsets and both slices of the stacked alpha/beta output across small and
  // wide paths.
  for (const int rows : {1, 5, 8, 9, 67, 129}) {
    constexpr int pitch = 97;
    auto batch = MakeValues(rows * kHidden, 557 + rows, 0.7F);
    std::vector<float> expected_gates(rows * pitch, 0.125F);
    const auto& l = adapter->layers[0];
    HipBuffer<float> inputs(batch.size()), qkv(rows * l.qkv.out),
        z(rows * l.z.out), gates(expected_gates.size()),
        ranks(rows * q::LoopAdapter::kInputRanks);
    CheckHip(hipMemset(qkv.get(), 0, qkv.bytes()), "clear loop QKV");
    CheckHip(hipMemset(z.get(), 0, z.bytes()), "clear loop Z");
    Upload(&inputs, batch);
    Upload(&gates, expected_gates);
    if (!q::LoopAddInputs({{l.qkv, qkv.get(), l.qkv.out},
                           {l.z, z.get(), l.z.out},
                           {l.alpha, gates.get(), pitch},
                           {l.beta, gates.get() + 48, pitch}},
                          inputs.get(), rows, ranks.get(), blas, nullptr,
                          &error))
      throw std::runtime_error(error);
    for (int t = 0; t < rows; ++t) {
      std::vector<float> row(batch.begin() + t * kHidden,
                             batch.begin() + (t + 1) * kHidden);
      for (int j = 0; j < 2; ++j) {
        const std::string p =
            std::string("core_steps.0.layer.linear_attn.in_proj_") +
            (j == 0 ? "a." : "b.");
        auto low = matvec(weight(p + "lora_a"), row, 16);
        for (int r = 0; r < 16; ++r)
          low[r] *= 2 * (1 + weight(p + "pass_delta")[r] +
                         weight(p + "rem_delta")[r]);
        const auto values = matvec(weight(p + "lora_b"), low, 48);
        for (int h = 0; h < 48; ++h)
          expected_gates[t * pitch + j * 48 + h] +=
              values[(h % 16) * 3 + h / 16];
      }
    }
    check(expected_gates, Download(&gates, expected_gates.size()));
    // Also verify grouped shared_gate + shared_up and single LoopAdd router.
    std::vector<float> exp_sg(rows * 640, -0.25F), exp_su(rows * 640, 0.5F);
    HipBuffer<float> d_sg(exp_sg.size()), d_su(exp_su.size());
    Upload(&d_sg, exp_sg);
    Upload(&d_su, exp_su);
    if (!q::LoopAddInputs(
            {{l.shared_gate, d_sg.get(), 640}, {l.shared_up, d_su.get(), 640}},
            inputs.get(), rows, ranks.get(), blas, nullptr, &error))
      throw std::runtime_error(error);
    for (int t = 0; t < rows; ++t) {
      std::vector<float> row(batch.begin() + t * kHidden,
                             batch.begin() + (t + 1) * kHidden);
      for (int j = 0; j < 2; ++j) {
        const std::string p =
            std::string("core_steps.0.layer.mlp.shared_expert.") +
            (j == 0 ? "gate_proj." : "up_proj.");
        auto low = matvec(weight(p + "lora_a"), row, 16);
        for (int r = 0; r < 16; ++r)
          low[r] *= 2 * (1 + weight(p + "pass_delta")[r] +
                         weight(p + "rem_delta")[r]);
        const auto values = matvec(weight(p + "lora_b"), low, 640);
        auto& dst = j == 0 ? exp_sg : exp_su;
        for (int h = 0; h < 640; ++h)
          dst[t * 640 + h] += values[h];
      }
    }
    check(exp_sg, Download(&d_sg, exp_sg.size()));
    check(exp_su, Download(&d_su, exp_su.size()));
    if (rows <= 8) {
      // Check fused LoopAddGatedSwigluQ8_1 against separate LoopAddInputs +
      // Swiglu + qfn_mmq_quantize_q8_1.
      std::vector<float> init_g = MakeValues(rows * 640, 910 + rows, 0.4F);
      std::vector<float> init_u = MakeValues(rows * 640, 970 + rows, 0.4F);
      HipBuffer<float> ref_g(init_g.size()), ref_u(init_u.size()),
          fus_g(init_g.size()), fus_u(init_u.size());
      const std::size_t q8_bytes = qfn_mmq_q8_1_bytes(rows, 640);
      HipBuffer<std::uint8_t> ref_q8(q8_bytes), fus_q8(q8_bytes);
      Upload(&ref_g, init_g);
      Upload(&ref_u, init_u);
      Upload(&fus_g, init_g);
      Upload(&fus_u, init_u);
      if (!q::LoopAddInputs({{l.shared_gate, ref_g.get(), 640},
                             {l.shared_up, ref_u.get(), 640}},
                            inputs.get(), rows, ranks.get(), blas, nullptr,
                            &error))
        throw std::runtime_error(error);
      q::Swiglu(ref_g.get(), ref_u.get(), std::size_t(rows) * 640, nullptr);
      if (qfn_mmq_quantize_q8_1(ref_g.get(), ref_q8.get(), rows, 640,
                                nullptr) != 0)
        throw std::runtime_error("reference swiglu q8_1 failed");
      const int q8_cols =
          static_cast<int>(qfn_mmq_q8_1_bytes(1, 640) / 36 * 32);
      if (!q::LoopAddGatedSwigluQ8_1(l.shared_gate, l.shared_up, inputs.get(),
                                     fus_g.get(), fus_u.get(), fus_q8.get(),
                                     q8_cols, rows, ranks.get(), nullptr,
                                     &error))
        throw std::runtime_error(error);
      CheckHip(hipDeviceSynchronize(), "fused swiglu q8 sync");
      check(Download(&ref_g, init_g.size()), Download(&fus_g, init_g.size()));
      std::vector<std::uint8_t> h_ref_q8(q8_bytes), h_fus_q8(q8_bytes);
      CheckHip(hipMemcpy(h_ref_q8.data(), ref_q8.get(), q8_bytes,
                         hipMemcpyDeviceToHost),
               "ref q8 download");
      CheckHip(hipMemcpy(h_fus_q8.data(), fus_q8.get(), q8_bytes,
                         hipMemcpyDeviceToHost),
               "fused q8 download");
      if (h_ref_q8 != h_fus_q8)
        throw std::runtime_error(
            "LoopAddGatedSwigluQ8_1 Q8_1 bytes differ from reference");
    } else {
      // Check fused LoopAddGatedSwigluHalf against separate LoopAddInputs +
      // SwigluHalf.
      std::vector<float> init_g = MakeValues(rows * 640, 1010 + rows, 0.4F);
      std::vector<float> init_u = MakeValues(rows * 640, 1070 + rows, 0.4F);
      HipBuffer<float> ref_g(init_g.size()), ref_u(init_u.size()),
          fus_g(init_g.size()), fus_u(init_u.size());
      HipBuffer<__half> ref_h(init_g.size()), fus_h(init_g.size());
      Upload(&ref_g, init_g);
      Upload(&ref_u, init_u);
      Upload(&fus_g, init_g);
      Upload(&fus_u, init_u);
      if (!q::LoopAddInputs({{l.shared_gate, ref_g.get(), 640},
                             {l.shared_up, ref_u.get(), 640}},
                            inputs.get(), rows, ranks.get(), blas, nullptr,
                            &error))
        throw std::runtime_error(error);
      q::SwigluHalf(ref_g.get(), ref_u.get(), ref_h.get(),
                    std::size_t(rows) * 640, nullptr);
      if (!q::LoopAddGatedSwigluHalf(l.shared_gate, l.shared_up, inputs.get(),
                                     fus_g.get(), fus_u.get(), fus_h.get(),
                                     rows, ranks.get(), nullptr, &error))
        throw std::runtime_error(error);
      CheckHip(hipDeviceSynchronize(), "fused swiglu half sync");
      std::vector<__half> h_ref(init_g.size()), h_fus(init_g.size());
      CheckHip(hipMemcpy(h_ref.data(), ref_h.get(), ref_h.bytes(),
                         hipMemcpyDeviceToHost),
               "ref half download");
      CheckHip(hipMemcpy(h_fus.data(), fus_h.get(), fus_h.bytes(),
                         hipMemcpyDeviceToHost),
               "fus half download");
      for (std::size_t i = 0; i < init_g.size(); ++i) {
        std::uint16_t a = 0, b = 0;
        std::memcpy(&a, &h_ref[i], 2);
        std::memcpy(&b, &h_fus[i], 2);
        if (a != b) {
          const float fa = __half2float(h_ref[i]);
          const float fb = __half2float(h_fus[i]);
          const int diff = std::abs(int(a) - int(b));
          if (diff > 1 && std::abs(fa - fb) > 1e-5F)
            throw std::runtime_error(
                "LoopAddGatedSwigluHalf differs by > 1 FP16 ULP: " +
                std::to_string(std::abs(fa - fb)));
        }
      }
    }
  }
  // Check DenseF16Gemm with fused LoraEpilogue against separate DenseF16Gemm +
  // LoopUpAdd (covering both BM=128/BN=64 and BM=256/BN=128 paths).
  {
    const auto& l = adapter->layers[0];
    constexpr std::uint32_t kM = 2560;
    constexpr std::uint32_t kK = 640;
    std::vector<std::uint8_t> w_q8(std::size_t(kM) * (kK / 32) * 34);
    for (std::size_t r = 0; r < kM; ++r) {
      for (std::size_t b = 0; b < kK / 32; ++b) {
        auto* blk = w_q8.data() + (r * (kK / 32) + b) * 34;
        const __half d = __float2half_rn(0.01F * (1.0F + float((r + b) % 7)));
        std::memcpy(blk, &d, 2);
        for (int j = 0; j < 32; ++j)
          blk[2 + j] = static_cast<std::uint8_t>(
              static_cast<std::int8_t>(((r * 13 + b * 7 + j * 5) % 127) - 63));
      }
    }
    HipBuffer<std::uint8_t> d_w(w_q8.size());
    CheckHip(
        hipMemcpy(d_w.get(), w_q8.data(), d_w.bytes(), hipMemcpyHostToDevice),
        "upload q8 w");
    for (const int rows : {67, 129}) {
      auto x_f = MakeValues(std::size_t(rows) * kK, 2000 + rows, 0.3F);
      std::vector<__half> x_h(x_f.size());
      for (std::size_t i = 0; i < x_f.size(); ++i)
        x_h[i] = __float2half_rn(x_f[i]);
      HipBuffer<__half> d_xh(x_h.size());
      CheckHip(hipMemcpy(d_xh.get(), x_h.data(), d_xh.bytes(),
                         hipMemcpyHostToDevice),
               "upload xh");
      HipBuffer<float> d_low(rows * 16), d_ref(rows * kM), d_fus(rows * kM);
      if (!q::LoopDownHalf(l.shared_down, 1, d_xh.get(), 0, rows, d_low.get(),
                           nullptr, &error))
        throw std::runtime_error(error);
      if (!q::DenseF16Gemm(d_w.get(), d_xh.get(), d_ref.get(), rows, kM, kK,
                           nullptr) ||
          !q::LoopUpAdd(l.shared_down, d_low.get(), d_ref.get(), rows, kM,
                        nullptr, &error))
        throw std::runtime_error("ref DenseF16Gemm+LoopUpAdd failed");
      q::LoraEpilogue lora{};
      lora.count = 1;
      lora.seg[0] = {l.shared_down.b, d_low.get(), kM};
      if (!q::DenseF16Gemm(d_w.get(), d_xh.get(), d_fus.get(), rows, kM, kK,
                           nullptr, 0, lora))
        throw std::runtime_error("fused DenseF16Gemm(lora) failed");
      CheckHip(hipDeviceSynchronize(), "fused lora gemm sync");
      check(Download(&d_ref, rows * kM), Download(&d_fus, rows * kM),
            "DenseF16Gemm(lora)");
    }
  }
  // Check RmsNormF16Q8Tiled against HcCombineF16 with zero block_out (exact).
  {
    constexpr std::uint32_t rows = 67;
    const auto h_res = MakeValues(std::size_t(rows) * width, 3001, 0.8F);
    const auto h_gamma = MakeValues(width, 3002, 0.6F);
    const auto h_inject_w = MakeValues(kStreams * width, 3003, 0.02F);
    const std::uint32_t parts = q::HcInjectPartsVec4(kHidden);
    const std::size_t q8_bytes = q::Q8TiledBytes(rows, width);
    HipBuffer<float> d_res(h_res.size()), d_zero_blk(rows * kHidden),
        d_zero_inj(rows * kStreams * parts), d_gamma(h_gamma.size()),
        d_inj_w(h_inject_w.size()), d_defer(rows * kStreams),
        d_ref_inj(rows * kStreams * parts), d_fus_inj(rows * kStreams * parts);
    HipBuffer<__half> d_ref_xn(rows * width), d_fus_xn(rows * width);
    HipBuffer<std::uint8_t> d_ref_q8(q8_bytes), d_fus_q8(q8_bytes);
    Upload(&d_res, h_res);
    Upload(&d_gamma, h_gamma);
    Upload(&d_inj_w, h_inject_w);
    CheckHip(hipMemset(d_zero_blk.get(), 0, d_zero_blk.bytes()), "zero blk");
    CheckHip(hipMemset(d_zero_inj.get(), 0, d_zero_inj.bytes()), "zero inj");
    CheckHip(hipMemset(d_ref_q8.get(), 0x5A, q8_bytes), "poison ref q8");
    CheckHip(hipMemset(d_fus_q8.get(), 0x5A, q8_bytes), "poison fus q8");
    constexpr float kTestEps = 1e-6F;
    if (!q::HcCombineF16(d_res.get(), d_zero_blk.get(), d_zero_inj.get(), parts,
                         d_gamma.get(), d_ref_xn.get(), d_ref_q8.get(), rows,
                         kHidden, kStreams, kTestEps, nullptr, d_defer.get(),
                         d_ref_inj.get(), d_inj_w.get()))
      throw std::runtime_error("ref HcCombineF16 failed");
    if (!q::RmsNormF16Q8Tiled(d_res.get(), d_gamma.get(), d_fus_xn.get(),
                              d_fus_q8.get(), rows, kHidden, kStreams, kTestEps,
                              nullptr, d_fus_inj.get(), d_inj_w.get()))
      throw std::runtime_error("RmsNormF16Q8Tiled failed");
    CheckHip(hipDeviceSynchronize(), "RmsNormF16Q8Tiled sync");
    if (Bytes(&d_ref_xn) != Bytes(&d_fus_xn) ||
        Bytes(&d_ref_q8) != Bytes(&d_fus_q8) ||
        Bytes(&d_ref_inj) != Bytes(&d_fus_inj))
      throw std::runtime_error("RmsNormF16Q8Tiled differs from HcCombineF16");
  }
  std::cout << "T=2 workspace, mixer, core and coda LoRA match independent "
               "FP32 reference\n";
}

}  // namespace

void CheckBatchedReadyQ8(std::uint32_t rows, bool inject, float scale) {
  constexpr std::size_t guard = 256;
  const auto input = MakeValues(std::size_t{rows} * kHidden * kStreams,
                                0x572100U + rows, scale);
  const auto gates = MakeValues(input.size(), 0x781900U + rows, 2.0F);
  const auto weights =
      MakeValues(kStreams * kHidden * kStreams, 0x124003U, 0.01F);
  HipBuffer<float> x(input.size()), g(gates.size()), w(weights.size());
  Upload(&x, input);
  Upload(&g, gates);
  Upload(&w, weights);
  const auto mixed_bytes = std::size_t{rows} * kHidden * sizeof(float);
  const auto inject_bytes =
      std::size_t{rows} * kStreams * q::HcInjectParts(kHidden) * sizeof(float);
  const auto q8_bytes = qfn_mmq_q8_1_bytes(rows, kHidden);
  HipBuffer<std::uint8_t> ref_mixed(mixed_bytes + 2 * guard),
      out_mixed(mixed_bytes + 2 * guard), ref_inject(inject_bytes + 2 * guard),
      out_inject(inject_bytes + 2 * guard), ref_q8(q8_bytes + 2 * guard),
      out_q8(q8_bytes + 2 * guard);
  for (auto* b :
       {&ref_mixed, &out_mixed, &ref_inject, &out_inject, &ref_q8, &out_q8})
    CheckHip(hipMemset(b->get(), 0xA5, b->bytes()), "ready-Q8 guards");
  auto floats = [&](auto& b) {
    return reinterpret_cast<float*>(b.get() + guard);
  };
  q::HcMixEpilogue(x.get(), g.get(), inject ? w.get() : nullptr,
                   floats(ref_mixed), floats(ref_inject), rows, kHidden,
                   kStreams, nullptr);
  if (qfn_mmq_quantize_q8_1(floats(ref_mixed), ref_q8.get() + guard, rows,
                            kHidden, nullptr) != 0)
    throw std::runtime_error("ready-Q8 reference quantization failed");
  q::HcMixEpilogue(x.get(), g.get(), inject ? w.get() : nullptr,
                   floats(out_mixed), floats(out_inject), rows, kHidden,
                   kStreams, nullptr, out_q8.get() + guard);
  CheckHip(hipDeviceSynchronize(), "ready-Q8 completion");
  const auto exact = [&](auto& a, auto& b, std::size_t used, bool live) {
    std::vector<std::uint8_t> reference(a.bytes()), actual(b.bytes());
    CheckHip(
        hipMemcpy(reference.data(), a.get(), a.bytes(), hipMemcpyDeviceToHost),
        "ready-Q8 reference");
    CheckHip(
        hipMemcpy(actual.data(), b.get(), b.bytes(), hipMemcpyDeviceToHost),
        "ready-Q8 producer");
    if (reference != actual)
      throw std::runtime_error("ready-Q8 producer differs from separate path");
    for (std::size_t i = 0; i < actual.size(); ++i)
      if ((!live || i < guard || i >= guard + used) && actual[i] != 0xA5)
        throw std::runtime_error("ready-Q8 guard or inactive output changed");
  };
  exact(ref_mixed, out_mixed, mixed_bytes, true);
  exact(ref_inject, out_inject, inject_bytes, inject);
  exact(ref_q8, out_q8, q8_bytes, true);
}

int main(int argc, char** argv) {
  try {
    if (argc == 3 && std::string_view(argv[1]) == "--loop-adapter") {
      CheckLoopAdapter(argv[2]);
      return 0;
    }
    for (std::uint32_t n = 1; n <= 8; ++n) {
      CheckFusedDecodeMixer(n, true);
    }
    for (std::uint32_t rows = 1; rows <= 8; ++rows)
      for (bool inject : {false, true})
        for (float scale : {0.0001F, 1.0F, 10000.0F})
          CheckBatchedReadyQ8(rows, inject, scale);
    CheckFusedDecodeMixer(1, false);
    CheckFusedDecodeMixer(5, false);
    for (std::uint32_t n = 1; n <= 8; ++n)
      for (float scale : {0.0001F, 1.0F, 10000.0F})
        CheckFusedDecodeMixer(n, n % 2 == 1, scale, MixerReference::Scalar,
                              true);
    // Target-batch routing changes must also match the separately launched
    // CombineBatch/HcMixBatch arithmetic, with small unsaturated inputs.
    for (std::uint32_t n = 1; n <= 8; ++n)
      for (bool with_inject : {false, true})
        for (float scale : {0.0001F, 1.0F, 10000.0F})
          CheckFusedDecodeMixer(n, with_inject, scale, MixerReference::Batch);
    CheckFusedProjection(96);
    CheckFusedProjection(2049);
    for (std::uint32_t n : {7U, 96U, 1619U})
      CheckFusedInjectPartials(n);
    constexpr std::size_t kHcDim = static_cast<std::size_t>(kHidden) * kStreams;
    constexpr std::size_t kRows = static_cast<std::size_t>(kTokens) * kHcDim;
    constexpr std::size_t kMixed = static_cast<std::size_t>(kTokens) * kHidden;
    const std::uint32_t scalar_parts = q::HcInjectParts(kHidden);
    const std::uint32_t vec_parts = q::HcInjectPartsVec4(kHidden);
    const std::size_t scalar_inject =
        static_cast<std::size_t>(kTokens) * kStreams * scalar_parts;
    const std::size_t vec_inject =
        static_cast<std::size_t>(kTokens) * kStreams * vec_parts;

    const auto xn = MakeValues(kRows, 0x1234ABCDU, 0.5F);
    const auto gate = MakeValues(kRows, 0xBADC0FFEU, 2.0F);
    const auto inject_w = MakeValues(kStreams * kHcDim, 0xDEADBEEFU, 0.1F);
    HipBuffer<float> d_xn(kRows);
    HipBuffer<float> d_gate(kRows);
    HipBuffer<float> d_weight(kStreams * kHcDim);
    HipBuffer<float> d_mixed_scalar(kMixed);
    HipBuffer<float> d_mixed_vec(kMixed);
    HipBuffer<float> d_inject_scalar(scalar_inject);
    HipBuffer<float> d_inject_vec(vec_inject);
    Upload(&d_xn, xn);
    Upload(&d_gate, gate);
    Upload(&d_weight, inject_w);

    q::HcMixEpilogue(d_xn.get(), d_gate.get(), d_weight.get(),
                     d_mixed_scalar.get(), d_inject_scalar.get(), kTokens,
                     kHidden, kStreams, nullptr);
    q::HcMixEpilogueVec4(d_xn.get(), d_gate.get(), d_weight.get(),
                         d_mixed_vec.get(), d_inject_vec.get(), kTokens,
                         kHidden, kStreams, nullptr);
    CheckHip(hipDeviceSynchronize(), "HC mix synchronization");

    const auto mixed_scalar = Download(&d_mixed_scalar, kMixed);
    const auto mixed_vec = Download(&d_mixed_vec, kMixed);
    const auto inject_scalar = Download(&d_inject_scalar, scalar_inject);
    const auto inject_vec = Download(&d_inject_vec, vec_inject);
    double worst_mixed = 0.0;
    for (std::size_t i = 0; i < kMixed; ++i) {
      worst_mixed = std::max(
          worst_mixed,
          std::abs(static_cast<double>(mixed_scalar[i] - mixed_vec[i])));
    }
    double worst_inject = 0.0;
    for (std::uint32_t t = 0; t < kTokens; ++t) {
      for (std::uint32_t s = 0; s < kStreams; ++s) {
        double scalar = 0.0;
        double vectorized = 0.0;
        const std::size_t scalar_base =
            (static_cast<std::size_t>(t) * kStreams + s) * scalar_parts;
        const std::size_t vec_base =
            (static_cast<std::size_t>(t) * kStreams + s) * vec_parts;
        for (std::uint32_t p = 0; p < scalar_parts; ++p) {
          scalar += inject_scalar[scalar_base + p];
        }
        for (std::uint32_t p = 0; p < vec_parts; ++p) {
          vectorized += inject_vec[vec_base + p];
        }
        const double scale = std::max(1.0, std::abs(scalar));
        worst_inject =
            std::max(worst_inject, std::abs(scalar - vectorized) / scale);
      }
    }
    std::cerr << "HC mix vec4 worst mixed absolute error " << worst_mixed
              << ", inject relative error " << worst_inject << std::endl;
    if (worst_mixed > 1e-6 || worst_inject > 5e-5) {
      return 1;
    }

    // F16 mixer input route: the combine writes the next mixer's norm as
    // F16 and the epilogue reads it back. The residual update must stay
    // bit-identical; the norm and the mixed output carry F16 rounding.
    constexpr float kEps = 1e-6F;
    const auto res = MakeValues(kRows, 0x0F0F0F0FU, 1.0F);
    const auto block_out = MakeValues(kMixed, 0xF0F0F0F0U, 1.0F);
    const auto gamma = MakeValues(kHcDim, 0x600DCAFEU, 0.5F);
    HipBuffer<float> d_res_ref(kRows);
    HipBuffer<float> d_res_f16(kRows);
    HipBuffer<float> d_block_out(kMixed);
    HipBuffer<float> d_gamma(kHcDim);
    HipBuffer<float> d_xn_ref(kRows);
    HipBuffer<__half> d_xn_f16(kRows);
    HipBuffer<float> d_inject_ref(vec_inject);
    Upload(&d_res_ref, res);
    Upload(&d_res_f16, res);
    Upload(&d_block_out, block_out);
    Upload(&d_gamma, gamma);
    q::HcCombine(d_res_ref.get(), d_block_out.get(), d_inject_vec.get(),
                 vec_parts, d_gamma.get(), d_xn_ref.get(), kTokens, kHidden,
                 kStreams, kEps, nullptr);
    const std::size_t q8_bytes = q::Q8TiledBytes(kTokens, kHcDim);
    HipBuffer<std::uint8_t> d_xn_q8(q8_bytes);
    q::HcCombineF16(d_res_f16.get(), d_block_out.get(), d_inject_vec.get(),
                    vec_parts, d_gamma.get(), d_xn_f16.get(), d_xn_q8.get(),
                    kTokens, kHidden, kStreams, kEps, nullptr);
    q::HcMixEpilogueVec4(d_xn_ref.get(), d_gate.get(), d_weight.get(),
                         d_mixed_scalar.get(), d_inject_ref.get(), kTokens,
                         kHidden, kStreams, nullptr);
    q::HcMixEpilogueVec4F16(d_xn_f16.get(), d_gate.get(), d_weight.get(),
                            d_mixed_vec.get(), nullptr, nullptr,
                            d_inject_vec.get(), kTokens, kHidden, nullptr);
    CheckHip(hipDeviceSynchronize(), "HC F16 synchronization");
    const auto res_ref = Download(&d_res_ref, kRows);
    const auto res_f16 = Download(&d_res_f16, kRows);
    const auto xn_ref = Download(&d_xn_ref, kRows);
    // CPU reference of the combine (residual update and grouped norm) over
    // the same inject partials.
    {
      double worst_cpu_res = 0.0;
      double worst_cpu_xn = 0.0;
      for (std::uint32_t t = 0; t < kTokens; ++t) {
        for (std::uint32_t s = 0; s < kStreams; ++s) {
          double logit = 0.0;
          for (std::uint32_t p = 0; p < vec_parts; ++p) {
            logit += inject_vec[(static_cast<std::size_t>(t) * kStreams + s) *
                                    vec_parts +
                                p];
          }
          const double w =
              2.0 / (1.0 + std::exp(-logit / static_cast<double>(kStreams)));
          const std::size_t base =
              (static_cast<std::size_t>(t) * kStreams + s) * kHidden;
          std::vector<double> v(kHidden);
          double ss = 0.0;
          for (std::uint32_t i = 0; i < kHidden; ++i) {
            v[i] = res[base + i] +
                   block_out[static_cast<std::size_t>(t) * kHidden + i] * w;
            ss += v[i] * v[i];
          }
          const double scale = 1.0 / std::sqrt(ss / kHidden + kEps);
          for (std::uint32_t i = 0; i < kHidden; ++i) {
            worst_cpu_res =
                std::max(worst_cpu_res, std::abs(v[i] - res_ref[base + i]));
            const double n = v[i] * scale * gamma[s * kHidden + i];
            worst_cpu_xn =
                std::max(worst_cpu_xn, std::abs(n - xn_ref[base + i]) /
                                           std::max(1e-2, std::abs(n)));
          }
        }
      }
      std::cerr << "HC combine vs CPU: residual " << worst_cpu_res << ", norm "
                << worst_cpu_xn << std::endl;
      if (worst_cpu_res > 1e-4 || worst_cpu_xn > 1e-3) {
        return 1;
      }
    }
    std::vector<__half> xn_f16(kRows);
    CheckHip(hipMemcpy(xn_f16.data(), d_xn_f16.get(), kRows * sizeof(__half),
                       hipMemcpyDeviceToHost),
             "download");
    const auto mixed_ref = Download(&d_mixed_scalar, kMixed);
    const auto mixed_f16 = Download(&d_mixed_vec, kMixed);
    const auto inject_ref = Download(&d_inject_ref, vec_inject);
    const auto inject_f16 = Download(&d_inject_vec, vec_inject);
    double worst_res = 0.0;
    double worst_xn = 0.0;
    for (std::size_t i = 0; i < kRows; ++i) {
      worst_res = std::max(
          worst_res, std::abs(static_cast<double>(res_ref[i] - res_f16[i])));
      const double scale =
          std::max(1e-2, std::abs(static_cast<double>(xn_ref[i])));
      worst_xn = std::max(
          worst_xn,
          std::abs(static_cast<double>(xn_ref[i] - __half2float(xn_f16[i]))) /
              scale);
    }
    // The mix sums four streams of either sign, so it is scored absolutely
    // on values of order one.
    double worst_mixed_f16 = 0.0;
    for (std::size_t i = 0; i < kMixed; ++i) {
      worst_mixed_f16 =
          std::max(worst_mixed_f16,
                   std::abs(static_cast<double>(mixed_ref[i] - mixed_f16[i])));
    }
    double worst_inject_f16 = 0.0;
    for (std::uint32_t t = 0; t < kTokens; ++t) {
      for (std::uint32_t s = 0; s < kStreams; ++s) {
        double reference = 0.0;
        double candidate = 0.0;
        const std::size_t base =
            (static_cast<std::size_t>(t) * kStreams + s) * vec_parts;
        for (std::uint32_t p = 0; p < vec_parts; ++p) {
          reference += inject_ref[base + p];
          candidate += inject_f16[base + p];
        }
        const double scale = std::max(1.0, std::abs(reference));
        worst_inject_f16 =
            std::max(worst_inject_f16, std::abs(reference - candidate) / scale);
      }
    }
    // The fused tiled-Q8 norm: dequantize each 32-block back and compare
    // with the F32 norm (8-bit rounding of the block's absmax).
    std::vector<std::uint8_t> xn_q8(q8_bytes);
    CheckHip(
        hipMemcpy(xn_q8.data(), d_xn_q8.get(), q8_bytes, hipMemcpyDeviceToHost),
        "download");
    double worst_q8 = 0.0;
    for (std::uint32_t t = 0; t < kTokens; ++t) {
      for (std::size_t kb = 0; kb < kHcDim / 32; ++kb) {
        const std::uint8_t* tile =
            xn_q8.data() + (((t / 16) * (kHcDim / 32)) + kb) * 576;
        float d = 0.0F;
        std::memcpy(&d, tile + 512 + (t % 16) * 4, 4);
        for (std::size_t j = 0; j < 32; ++j) {
          const auto code = static_cast<std::int8_t>(
              tile[((j / 16) * 256) + ((t % 16) * 16) + (j % 16)]);
          const double ref =
              xn_ref[static_cast<std::size_t>(t) * kHcDim + kb * 32 + j];
          const double err = std::abs(ref - d * static_cast<double>(code));
          // One rounding step of the block's absmax / 127 grid.
          worst_q8 = std::max(
              worst_q8, err / std::max(1e-3, static_cast<double>(std::abs(d))));
        }
      }
    }
    std::cout << "HC F16 mixer input: residual absolute error " << worst_res
              << ", tiled Q8 norm worst error " << worst_q8
              << " quantization steps\n";
    std::cout << "HC F16 mixer input: residual absolute error " << worst_res
              << ", norm relative error " << worst_xn
              << ", mixed absolute error " << worst_mixed_f16
              << ", inject relative error " << worst_inject_f16 << '\n';
    if (worst_res != 0.0 || worst_xn > 2e-3 || worst_mixed_f16 > 1e-3 ||
        worst_inject_f16 > 4e-3 || worst_q8 > 0.51) {
      return 1;
    }

    // Side outputs are independent: Q8 must also work without an F16
    // output or inject weights, including a one-token batch.
    for (const auto count : {1U, kTokens}) {
      const std::size_t mixed_count = static_cast<std::size_t>(count) * kHidden;
      const auto bytes = q::Q8TiledBytes(count, kHidden);
      HipBuffer<__half> d_half(mixed_count);
      HipBuffer<std::uint8_t> d_q8(bytes);
      for (unsigned outputs = 0; outputs < 8; ++outputs) {
        const bool half_output = (outputs & 1U) != 0;
        const bool q8_output = (outputs & 2U) != 0;
        const bool inject_output = (outputs & 4U) != 0;
        CheckHip(hipMemset(d_q8.get(), 0xA5, bytes), "poison Q8 output");
        q::HcMixEpilogueVec4F16(d_xn_f16.get(), d_gate.get(),
                                inject_output ? d_weight.get() : nullptr,
                                d_mixed_vec.get(),
                                half_output ? d_half.get() : nullptr,
                                q8_output ? d_q8.get() : nullptr,
                                inject_output ? d_inject_vec.get() : nullptr,
                                count, kHidden, nullptr);
        const auto actual = Download(&d_mixed_vec, kMixed);
        if (std::memcmp(actual.data(), mixed_f16.data(),
                        mixed_count * sizeof(float)) != 0) {
          throw std::runtime_error("optional outputs changed the mixed row");
        }
        if (inject_output) {
          const auto actual_inject = Download(&d_inject_vec, vec_inject);
          if (std::memcmp(actual_inject.data(), inject_f16.data(),
                          static_cast<std::size_t>(count) * kStreams *
                              vec_parts * sizeof(float)) != 0) {
            throw std::runtime_error("mixer replay changed inject partials");
          }
        }
        if (half_output) {
          std::vector<__half> half(mixed_count);
          CheckHip(hipMemcpy(half.data(), d_half.get(), d_half.bytes(),
                             hipMemcpyDeviceToHost),
                   "download mixed F16");
          for (std::size_t i = 0; i < mixed_count; ++i) {
            if (__half2float(half[i]) !=
                __half2float(__float2half(mixed_f16[i]))) {
              throw std::runtime_error("mixed F16 rounding differs");
            }
          }
        }
        if (q8_output) {
          std::vector<std::uint8_t> packed(bytes);
          CheckHip(hipMemcpy(packed.data(), d_q8.get(), bytes,
                             hipMemcpyDeviceToHost),
                   "download mixed Q8");
          for (std::uint32_t t = 0; t < count; ++t) {
            for (std::uint32_t kb = 0; kb < kHidden / 32; ++kb) {
              const auto* tile =
                  packed.data() + ((t / 16) * (kHidden / 32) + kb) * 576;
              float scale;
              std::memcpy(&scale, tile + 512 + (t % 16) * 4, 4);
              if (!std::isfinite(scale) || scale < 0.0F) {
                throw std::runtime_error("invalid mixed Q8 scale");
              }
              for (std::uint32_t j = 0; j < 32; ++j) {
                const auto code = static_cast<std::int8_t>(
                    tile[(j / 16) * 256 + (t % 16) * 16 + j % 16]);
                const float expected =
                    mixed_f16[static_cast<std::size_t>(t) * kHidden + kb * 32 +
                              j];
                if (std::abs(expected - scale * code) >
                    0.501F * scale + 1e-7F) {
                  throw std::runtime_error("mixed Q8 rounding differs");
                }
              }
            }
          }
        }
      }
    }
    for (const std::uint32_t chunk : {1U, 8U, 9U, 16U}) {
      Upload(&d_res_f16, res);
      Upload(&d_inject_vec, inject_vec);
      for (std::uint32_t off = 0; off < kTokens; off += chunk) {
        q::HcCombineF16(
            d_res_f16.get() + std::size_t(off) * kHcDim,
            d_block_out.get() + std::size_t(off) * kHidden,
            d_inject_vec.get() + std::size_t(off) * kStreams * vec_parts,
            vec_parts, d_gamma.get(),
            d_xn_f16.get() + std::size_t(off) * kHcDim, nullptr,
            std::min(chunk, kTokens - off), kHidden, kStreams, kEps, nullptr);
      }
      CheckHip(hipDeviceSynchronize(), "short HC prefill");
      const auto actual_res = Download(&d_res_f16, kRows);
      std::vector<__half> actual_norm(kRows);
      CheckHip(hipMemcpy(actual_norm.data(), d_xn_f16.get(),
                         kRows * sizeof(__half), hipMemcpyDeviceToHost),
               "short HC norm");
      if (actual_res != res_f16 ||
          std::memcmp(actual_norm.data(), xn_f16.data(),
                      kRows * sizeof(__half)) != 0)
        throw std::runtime_error("HC prefill depends on chunk width");
    }
    std::cout << "HC mixed outputs and short prefill chunks passed\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
