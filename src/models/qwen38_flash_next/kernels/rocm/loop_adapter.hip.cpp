#include "src/models/qwen38_flash_next/kernels/rocm/loop_adapter.hpp"

#include <cmath>

namespace gufo::models::qwen38_flash_next::rocm {
namespace {
constexpr int kWidth = LoopAdapter::kWidth;
constexpr int kGroup = kWidth / 4;

__global__ void NormalizeStreams(const float* prev, const float* anchor,
                                 LoopMixer mix, float* norm, float* rms) {
  const int t = blockIdx.y, g = blockIdx.x;
  const int base = t * kWidth + g * kGroup;
  __shared__ float sums[2][256];
  const int lane = threadIdx.x;
  float s = 0, a = 0;
  for (int j = lane; j < kGroup; j += blockDim.x) {
    const float v = prev[base + j];
    s += v * v;
    if (anchor) {
      const float z = anchor[base + j];
      a += z * z;
    }
  }
  sums[0][lane] = s;
  sums[1][lane] = a;
  __syncthreads();
  for (int half = 128; half; half /= 2) {
    if (lane < half) {
      sums[0][lane] += sums[0][lane + half];
      sums[1][lane] += sums[1][lane + half];
    }
    __syncthreads();
  }
  const float inv = rsqrtf(sums[0][0] / kGroup + 1e-6F);
  const float ra = sqrtf(sums[1][0] / kGroup + 1e-6F);
  if (anchor && lane == 0)
    rms[t * 4 + g] = ra;
  const int out = t * (anchor ? 2 * kWidth : kWidth) + g * kGroup;
  for (int j = lane; j < kGroup; j += blockDim.x) {
    const int i = g * kGroup + j;
    norm[out + j] = prev[base + j] * inv * mix.norm[i];
    if (anchor)
      norm[out + j + kWidth] = (anchor[base + j] / ra) * mix.anchor_norm[i];
  }
}

__global__ void MixRows(float* res, const float* anchor, const float* norm,
                        const float* rms, const float* delta, LoopMixer mix,
                        int count) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count)
    return;
  const int j = i % kWidth, t = i / kWidth;
  if (anchor) {
    const float a = anchor[i];
    const float s = norm[t * 2 * kWidth + j] * rms[t * 4 + j / kGroup];
    res[i] = a + mix.state_gate[j] * (s - a) + mix.delta_gate[j] * delta[i];
  } else {
    const float x = res[i];
    res[i] = x + mix.state_gate[j] * x + mix.delta_gate[j] * delta[i];
  }
}

bool Down(const LoopPair& p, const float* x, int rows, float* low,
          hipblasHandle_t blas) {
  constexpr float one = 1, zero = 0;
  return hipblasSgemm(blas, HIPBLAS_OP_T, HIPBLAS_OP_N, p.rank, rows, p.in,
                      &one, p.a, p.in, x, p.in, &zero, low,
                      p.rank) == HIPBLAS_STATUS_SUCCESS;
}

bool Up(const LoopPair& p, const float* low, float* y, int stride, int rows,
        bool add, hipblasHandle_t blas) {
  constexpr float one = 1, zero = 0;
  return hipblasSgemm(blas, HIPBLAS_OP_T, HIPBLAS_OP_N, p.out, rows, p.rank,
                      &one, p.b, p.rank, low, p.rank, add ? &one : &zero, y,
                      stride) == HIPBLAS_STATUS_SUCCESS;
}

bool Projected(bool ok, std::string* error) {
  if (!ok && error)
    *error = "loop adapter FP32 projection failed";
  return ok;
}

bool Mix(const LoopMixer& m, float* res, const float* anchor, const float* prev,
         int rows, float* work, hipblasHandle_t blas, hipStream_t stream,
         std::string* error) {
  const auto& p = m.projection;
  float* low = work + std::size_t(rows) * p.in;
  float* delta = low + rows * p.rank;
  float* rms = delta + std::size_t(rows) * kWidth;
  NormalizeStreams<<<dim3(4, rows), 256, 0, stream>>>(prev, anchor, m, work,
                                                      rms);
  if (!Projected(Down(p, work, rows, low, blas) &&
                     Up(p, low, delta, kWidth, rows, false, blas),
                 error))
    return false;
  const int count = rows * kWidth;
  MixRows<<<(count + 255) / 256, 256, 0, stream>>>(res, anchor, work, rms,
                                                   delta, m, count);
  const auto status = hipGetLastError();
  if (status != hipSuccess && error)
    *error = hipGetErrorString(status);
  return status == hipSuccess;
}
}  // namespace

bool LoopAdd(const LoopPair& p, const float* x, float* y, int rows, int stride,
             float* work, hipblasHandle_t blas, std::string* error) {
  return Projected(
      Down(p, x, rows, work, blas) && Up(p, work, y, stride, rows, true, blas),
      error);
}

bool LoopAddInputs(std::initializer_list<LoopOutput> outputs, const float* x,
                   int rows, float* work, hipblasHandle_t blas,
                   std::string* error) {
  // Preserve the individual projections used by greedy and wide verification.
  if (rows <= 64) {
    for (const auto& [p, y, stride] : outputs)
      if (!LoopAdd(p, x, y, rows, stride, work, blas, error))
        return false;
    return true;
  }
  // A single taller matrix changes rocBLAS's K traversal on gfx1151.
  // Batch independent rank-16 products so each one keeps its original grid.
  const auto& first = outputs.begin()->pair;
  const auto block = std::size_t(rows) * first.rank;
  constexpr float one = 1, zero = 0;
  if (!Projected(
          hipblasSgemmStridedBatched(
              blas, HIPBLAS_OP_T, HIPBLAS_OP_N, first.rank, rows, first.in,
              &one, first.a, first.in, first.rank * first.in, x, first.in, 0,
              &zero, work, first.rank, block,
              static_cast<int>(outputs.size())) == HIPBLAS_STATUS_SUCCESS,
          error))
    return false;
  for (const auto& [p, y, stride] : outputs) {
    if (!Projected(Up(p, work, y, stride, rows, true, blas), error))
      return false;
    work += block;
  }
  return true;
}

bool LoopAdapter::Before(unsigned layer, float* res, float* anchor, float* prev,
                         int rows, float* work, hipblasHandle_t blas,
                         hipStream_t stream, std::string* error) const {
  if (layer == 16 || layer == 32) {
    const auto status =
        hipMemcpyAsync(layer == 16 ? anchor : prev, res,
                       std::size_t(rows) * kWidth * sizeof(float),
                       hipMemcpyDeviceToDevice, stream);
    if (status != hipSuccess) {
      if (error)
        *error = hipGetErrorString(status);
      return false;
    }
  }
  if (layer == 32 &&
      !Mix(entry, res, anchor, prev, rows, work, blas, stream, error))
    return false;
  return layer < 32 || layer >= 48 ||
         Mix(mixers[layer - 32], res, nullptr, prev, rows, work, blas, stream,
             error);
}
}  // namespace gufo::models::qwen38_flash_next::rocm
