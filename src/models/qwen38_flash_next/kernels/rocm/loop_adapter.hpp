#pragma once

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>

#include <array>
#include <cstddef>
#include <initializer_list>
#include <memory>
#include <string>

namespace gufo::models::qwen38_flash_next::rocm {

struct LoopPair {
  const float* a{};  ///< [rank, in] row-major
  const float* b{};  ///< [rank, out] row-major (transposed for coalesced Up)
  int in{}, out{}, rank{};
};

struct LoopOutput {
  const LoopPair& pair;
  float* output;
  int stride;
};

struct LoopLayer {
  LoopPair qkv, z, alpha, beta, linear_out;
  LoopPair q, k, v, attn_out;
  LoopPair router, shared_gate, shared_up, shared_down;
};

struct LoopMixer {
  LoopPair projection;
  const __half* a_hi{};  ///< [rank, in] row-major scaled FP16 high plane
  const __half*
      a_lo{};  ///< [rank, in] row-major scaled FP16 low residual plane
  const __half* b_hi{};  ///< [out, rank] row-major scaled FP16 high plane
  const __half*
      b_lo{};  ///< [out, rank] row-major scaled FP16 low residual plane
  float inv_a_scale{1.0F};
  float inv_b_scale{1.0F};
  const float* norm{};         ///< entry only (core mixers fold norm into a)
  const float* anchor_norm{};  ///< entry only
  const float* state_gate{};
  const float* delta_gate{};
};

/// T=2 checkpoint. Virtual layers 32..47 repeat physical layers 16..31;
/// layers 48..55 carry the coda corrections.
struct LoopAdapter {
  static constexpr unsigned kCoreBegin = 16, kCoreEnd = 32;
  static constexpr int kWidth = 10240;
  static constexpr int kInputRanks = 4 * 16;
  static constexpr std::size_t kMixerWorkPerRow = 2 * kWidth + 128 + 4;
  static bool ReadsResidual(unsigned layer) {
    return layer == 16 || (layer >= 32 && layer < 48);
  }

  LoopMixer entry;
  std::array<LoopMixer, 16> mixers{};
  std::array<LoopLayer, 24> layers{};
  std::string identity;
  std::size_t bytes{};
  float* buffer{};
  ~LoopAdapter();
  LoopAdapter() = default;
  LoopAdapter(const LoopAdapter&) = delete;
  LoopAdapter& operator=(const LoopAdapter&) = delete;

  static std::unique_ptr<LoopAdapter> Load(const std::string& path);
  bool Before(unsigned layer, float* res, float* anchor, float* prev, int rows,
              float* work, hipblasHandle_t blas, hipStream_t stream,
              std::string* error) const;
};

bool LoopAdd(const LoopPair& pair, const float* x, float* y, int rows,
             int stride, float* work, hipblasHandle_t blas, hipStream_t stream,
             std::string* error);

/// Grouped LoRA inputs sharing consecutive A matrices in checkpoint order
/// ({qkv,z,alpha,beta}, {q,k,v}, or {shared_gate,shared_up}).
bool LoopAddInputs(std::initializer_list<LoopOutput> outputs, const float* x,
                   int rows, float* work, hipblasHandle_t blas,
                   hipStream_t stream, std::string* error);

/// Decode shared-expert fused epilogue: computes grouped LoRA Down for
/// (gate, up), adds both LoRA Ups into `gate_out`/`up_out`, applies SwiGLU
/// into `gate_out`, and writes Q8_1 rows of padded width `q8_cols` into
/// `out_q8` (1..8 rows).
bool LoopAddGatedSwigluQ8_1(const LoopPair& gate_pair, const LoopPair& up_pair,
                            const float* x, float* gate_out,
                            const float* up_out, void* out_q8, int q8_cols,
                            int rows, float* work, hipStream_t stream,
                            std::string* error);

/// Stream-native rank-16 grouped LoRA Down (`count` consecutive A matrices of
/// shape [16, in] sharing input `x` [rows, in]), writing `work` [count, rows,
/// 16]. Supports any `rows >= 1` when `in % 64 == 0`.
bool LoopDown(const LoopPair& first, int count, const float* x, int rows,
              float* work, hipStream_t stream, std::string* error);

/// Stream-native rank-16 LoRA Down reading F16 input `x` with row stride
/// `x_stride` (0 means `first.in`, must be a multiple of 4).
bool LoopDownHalf(const LoopPair& first, int count, const __half* x,
                  int x_stride, int rows, float* work, hipStream_t stream,
                  std::string* error);

/// Stream-native rank-16 LoRA Up adding `low [rows, 16] @ pair.b [16, out]`
/// into `y` (row stride `stride`).
bool LoopUpAdd(const LoopPair& pair, const float* low, float* y, int rows,
               int stride, hipStream_t stream, std::string* error);

/// Prefill shared-expert fused epilogue: computes grouped LoRA Down for
/// (gate, up) from `x`, adds both LoRA Ups to `gate_in`/`up_in`, applies
/// SwiGLU, and writes F16 rows directly into `out_half` (stream-native).
bool LoopAddGatedSwigluHalf(const LoopPair& gate_pair, const LoopPair& up_pair,
                            const float* x, const float* gate_in,
                            const float* up_in, __half* out_half, int rows,
                            float* work, hipStream_t stream,
                            std::string* error);

}  // namespace gufo::models::qwen38_flash_next::rocm
