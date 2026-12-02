#pragma once

#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>

#include <array>
#include <cstddef>
#include <initializer_list>
#include <memory>
#include <string>
#include <vector>

namespace gufo::models::qwen38_flash_next::rocm {

struct LoopPair {
  const float* a{};
  const float* b{};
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
  const float* norm{};
  const float* anchor_norm{};
  const float* state_gate{};
  const float* delta_gate{};
};

/// T=2 checkpoint. Virtual layers 32..47 repeat physical layers 16..31;
/// layers 48..55 carry the coda corrections.
struct LoopAdapter {
  static constexpr int kWidth = 10240;
  static constexpr int kInputRanks = 4 * 16;
  static constexpr std::size_t kMixerWorkPerRow = 3 * kWidth + 128 + 4;
  static bool ReadsResidual(unsigned layer) {
    return layer == 16 || (layer >= 32 && layer < 48);
  }

  LoopMixer entry;
  std::array<LoopMixer, 16> mixers{};
  std::array<LoopLayer, 24> layers{};
  std::string identity;
  std::size_t bytes{};
  std::vector<float*> allocations;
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
             int stride, float* work, hipblasHandle_t blas, std::string* error);

/// Input projections of one layer have consecutive A matrices in checkpoint
/// order.
bool LoopAddInputs(std::initializer_list<LoopOutput> outputs, const float* x,
                   int rows, float* work, hipblasHandle_t blas,
                   std::string* error);

}  // namespace gufo::models::qwen38_flash_next::rocm
