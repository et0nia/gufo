#include "src/models/qwen38_flash_next/kernels/rocm/loop_adapter.hpp"

#include <hip/hip_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace gufo::models::qwen38_flash_next::rocm {
namespace {

constexpr int kWidth = LoopAdapter::kWidth;
constexpr int kGroup = kWidth / 4;
constexpr int kSmallMaxRows = 64;

using v16h = __attribute__((__vector_size__(16 * sizeof(_Float16)))) _Float16;
using v8f = __attribute__((__vector_size__(8 * sizeof(float)))) float;

__device__ __forceinline__ v8f WmmaF16(v16h a, v16h b, v8f c) {
  return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
}

__device__ __forceinline__ v16h LoadV16h(uint4 c0, uint4 c1) {
  struct Pair {
    uint4 a;
    uint4 b;
  };
  return __builtin_bit_cast(v16h, Pair{c0, c1});
}

__device__ __forceinline__ void SplitFloat4ToHalf2(float4 v, uint2& hi,
                                                   uint2& lo) {
  const __half h0 = __float2half_rn(v.x);
  const __half h1 = __float2half_rn(v.y);
  const __half h2 = __float2half_rn(v.z);
  const __half h3 = __float2half_rn(v.w);
  const __half l0 = __float2half_rn(v.x - __half2float(h0));
  const __half l1 = __float2half_rn(v.y - __half2float(h1));
  const __half l2 = __float2half_rn(v.z - __half2float(h2));
  const __half l3 = __float2half_rn(v.w - __half2float(h3));
  hi = make_uint2(__builtin_bit_cast(std::uint32_t, __halves2half2(h0, h1)),
                  __builtin_bit_cast(std::uint32_t, __halves2half2(h2, h3)));
  lo = make_uint2(__builtin_bit_cast(std::uint32_t, __halves2half2(l0, l1)),
                  __builtin_bit_cast(std::uint32_t, __halves2half2(l2, l3)));
}

__device__ __forceinline__ float4 DecodeHalfPair4(uint2 hi, uint2 lo) {
  const __half2 h01 = __builtin_bit_cast(__half2, hi.x);
  const __half2 h23 = __builtin_bit_cast(__half2, hi.y);
  const __half2 l01 = __builtin_bit_cast(__half2, lo.x);
  const __half2 l23 = __builtin_bit_cast(__half2, lo.y);
  return float4{__low2float(h01) + __low2float(l01),
                __high2float(h01) + __high2float(l01),
                __low2float(h23) + __low2float(l23),
                __high2float(h23) + __high2float(l23)};
}

__device__ __forceinline__ float WaveSum32(float v) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1)
    v += __shfl_xor(v, offset, 32);
  return v;
}

// Single-pass preparation at layer 32:
//  - writes unit-normalized res into prev_unit (reused by all 16 core mixers)
//  - writes entry's [prev_unit * norm_s ; anchor_unit * norm_a] into work
//  - writes anchor's per-stream RMS into rms
__launch_bounds__(256) __global__ void PrepareEntryStreamsKernel(
    const float* __restrict__ res, const float* __restrict__ anchor,
    const float* __restrict__ norm_s, const float* __restrict__ norm_a,
    float* __restrict__ prev_unit, float* __restrict__ work,
    float* __restrict__ rms) {
  const int t = blockIdx.y;
  const int g = blockIdx.x;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wave = tid >> 5;
  const int base = t * kWidth + g * kGroup;
  __shared__ float shared[2][8];

  // kGroup = 2560 = 256 * 10 = 256 threads * 2.5 float4 -> use float2 (5/thr).
  float s = 0.0F;
  float a = 0.0F;
  const auto* res2 = reinterpret_cast<const float2*>(res + base);
  const auto* anc2 = reinterpret_cast<const float2*>(anchor + base);
  constexpr int kVec = kGroup / 2;  // 1280 = 256 * 5
#pragma unroll
  for (int j = tid; j < kVec; j += 256) {
    const float2 v = res2[j];
    const float2 z = anc2[j];
    s += v.x * v.x + v.y * v.y;
    a += z.x * z.x + z.y * z.y;
  }
  s = WaveSum32(s);
  a = WaveSum32(a);
  if (lane == 0) {
    shared[0][wave] = s;
    shared[1][wave] = a;
  }
  __syncthreads();
  float sum_s = 0.0F;
  float sum_a = 0.0F;
#pragma unroll
  for (int w = 0; w < 8; ++w) {
    sum_s += shared[0][w];
    sum_a += shared[1][w];
  }
  const float inv_s = rsqrtf(sum_s / float(kGroup) + 1e-6F);
  const float ra = sqrtf(sum_a / float(kGroup) + 1e-6F);
  const float inv_a = 1.0F / ra;
  if (tid == 0)
    rms[t * 4 + g] = ra;

  const int g_base = g * kGroup;
  const int w_base = t * 2 * kWidth + g_base;
  auto* prev2 = reinterpret_cast<float2*>(prev_unit + base);
  auto* work_s2 = reinterpret_cast<float2*>(work + w_base);
  auto* work_a2 = reinterpret_cast<float2*>(work + w_base + kWidth);
  const auto* ns2 = reinterpret_cast<const float2*>(norm_s + g_base);
  const auto* na2 = reinterpret_cast<const float2*>(norm_a + g_base);
#pragma unroll
  for (int j = tid; j < kVec; j += 256) {
    const float2 v = res2[j];
    const float2 z = anc2[j];
    const float2 pu{v.x * inv_s, v.y * inv_s};
    const float2 ns = ns2[j];
    const float2 na = na2[j];
    prev2[j] = pu;
    work_s2[j] = float2{pu.x * ns.x, pu.y * ns.y};
    work_a2[j] = float2{(z.x * inv_a) * na.x, (z.y * inv_a) * na.y};
  }
}

// Coalesced FP32 Down projection for narrow batches (1..8 rows per block-y):
//   low[t, r] = sum_k A[r, k] * x[t, k]
// A is [total_ranks, k] row-major (k divisible by 128), x is [rows, k].
// Output low is stored as [group_idx][rows][16] when group_rank == 16,
// or [rows][total_ranks] when group_rank == total_ranks.
template<int kTokens, int kThreads>
__launch_bounds__(kThreads) __global__
    void LoopDownSmallKernel(const float* __restrict__ a,
                             const float* __restrict__ x,
                             float* __restrict__ low, int rows, int k,
                             int group_rank) {
  const int r = blockIdx.x;
  const int t0 = blockIdx.y * kTokens;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wave = tid >> 5;
  constexpr int kWaves = kThreads / 32;
  __shared__ float shared[kTokens][kWaves];

  const auto* a4 =
      reinterpret_cast<const float4*>(a + std::size_t(r) * std::size_t(k));
  const int k4 = k >> 2;
  float acc[kTokens];
#pragma unroll
  for (int t = 0; t < kTokens; ++t)
    acc[t] = 0.0F;

  const int n_live = min(kTokens, rows - t0);
  for (int j = tid; j < k4; j += kThreads) {
    const float4 w = a4[j];
#pragma unroll
    for (int t = 0; t < kTokens; ++t) {
      if (t < n_live) {
        const float4 xv = reinterpret_cast<const float4*>(
            x + std::size_t(t0 + t) * std::size_t(k))[j];
        acc[t] += w.x * xv.x + w.y * xv.y + w.z * xv.z + w.w * xv.w;
      }
    }
  }
#pragma unroll
  for (int t = 0; t < kTokens; ++t) {
    if (t < n_live) {
      const float ws = WaveSum32(acc[t]);
      if (lane == 0)
        shared[t][wave] = ws;
    }
  }
  __syncthreads();
  if (tid < n_live) {
    float total = 0.0F;
#pragma unroll
    for (int w = 0; w < kWaves; ++w)
      total += shared[tid][w];
    const int grp = r / group_rank;
    const int r_in = r - grp * group_rank;
    low[(std::size_t(grp) * std::size_t(rows) + std::size_t(t0 + tid)) *
            std::size_t(group_rank) +
        std::size_t(r_in)] = total;
  }
}

template<int kThreads>
void LaunchLoopDownSmall(const float* a, const float* x, float* low, int rows,
                         int total_ranks, int k, int group_rank,
                         hipStream_t stream) {
  auto launch = [&]<int kTokens>() {
    const dim3 grid(total_ranks, (rows + kTokens - 1) / kTokens);
    hipLaunchKernelGGL((LoopDownSmallKernel<kTokens, kThreads>), grid,
                       dim3(kThreads), 0, stream, a, x, low, rows, k,
                       group_rank);
  };
  switch (rows) {
    case 1:
      launch.template operator()<1>();
      break;
    case 2:
      launch.template operator()<2>();
      break;
    case 3:
      launch.template operator()<3>();
      break;
    case 4:
      launch.template operator()<4>();
      break;
    case 5:
      launch.template operator()<5>();
      break;
    case 6:
      launch.template operator()<6>();
      break;
    case 7:
      launch.template operator()<7>();
      break;
    default:
      launch.template operator()<8>();
      break;
  }
}

struct UpSegment {
  const float* b_t;
  float* y;
  int out;
  int stride;
  int low_offset;
};

struct UpBatch {
  int count;
  int block_end[4];
  UpSegment seg[4];
};

// Multi-segment coalesced rank-16 Up + accumulate for narrow batches:
//   y[t, m] += sum_{r=0..15} b_t[r, m] * low[t, r]
template<int kTokens, int kThreads>
__launch_bounds__(kThreads) __global__
    void LoopUpAddSmallKernel(UpBatch batch, const float* __restrict__ low,
                              int rows) {
  const int blk = blockIdx.x;
  const int t0 = blockIdx.y * kTokens;
  int s = 0;
  int base_blk = 0;
  if (batch.count > 1) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      if (i < batch.count && blk >= batch.block_end[i]) {
        base_blk = batch.block_end[i];
        s = i + 1;
      }
    }
  }
  const UpSegment seg = batch.seg[s];
  const int m = (blk - base_blk) * kThreads + threadIdx.x;
  const int n_live = min(kTokens, rows - t0);

  __shared__ float s_low[kTokens][16];
  for (int idx = threadIdx.x; idx < kTokens * 16; idx += kThreads) {
    const int t = idx >> 4;
    const int r = idx & 15;
    s_low[t][r] = t < n_live ? low[seg.low_offset + (t0 + t) * 16 + r] : 0.0F;
  }
  __syncthreads();

  if (m >= seg.out)
    return;

  float acc[kTokens];
#pragma unroll
  for (int t = 0; t < kTokens; ++t)
    acc[t] = 0.0F;

#pragma unroll
  for (int r = 0; r < 16; ++r) {
    const float w = seg.b_t[std::size_t(r) * std::size_t(seg.out) + m];
#pragma unroll
    for (int t = 0; t < kTokens; ++t) {
      if (t < n_live)
        acc[t] += w * s_low[t][r];
    }
  }
#pragma unroll
  for (int t = 0; t < kTokens; ++t) {
    if (t < n_live)
      seg.y[std::size_t(t0 + t) * std::size_t(seg.stride) + m] += acc[t];
  }
}

void LaunchLoopUpAddSmall(const UpBatch& batch, const float* low, int rows,
                          int total_blocks, bool small_block,
                          hipStream_t stream) {
  auto launch = [&]<int kTokens, int kThreads>() {
    const dim3 grid(total_blocks, (rows + kTokens - 1) / kTokens);
    hipLaunchKernelGGL((LoopUpAddSmallKernel<kTokens, kThreads>), grid,
                       dim3(kThreads), 0, stream, batch, low, rows);
  };
  auto dispatch = [&]<int kThreads>() {
    switch (rows) {
      case 1:
        launch.template operator()<1, kThreads>();
        break;
      case 2:
        launch.template operator()<2, kThreads>();
        break;
      case 3:
        launch.template operator()<3, kThreads>();
        break;
      case 4:
        launch.template operator()<4, kThreads>();
        break;
      case 5:
        launch.template operator()<5, kThreads>();
        break;
      case 6:
        launch.template operator()<6, kThreads>();
        break;
      case 7:
        launch.template operator()<7, kThreads>();
        break;
      default:
        launch.template operator()<8, kThreads>();
        break;
    }
  };
  if (small_block)
    dispatch.template operator()<64>();
  else
    dispatch.template operator()<256>();
}

// Coalesced FP16-pair mixer Down for narrow batches (1..64 rows):
//   low[t, r] = sum_k (a_hi[r, k] + a_lo[r, k]) * x[t, k]
template<int kTokens, int kThreads>
__launch_bounds__(kThreads) __global__
    void LoopMixerDownSmallKernel(const __half* __restrict__ a_hi,
                                  const __half* __restrict__ a_lo,
                                  float inv_a_scale,
                                  const float* __restrict__ x,
                                  float* __restrict__ low, int rows, int k) {
  const int r = blockIdx.x;
  const int t0 = blockIdx.y * kTokens;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wave = tid >> 5;
  constexpr int kWaves = kThreads / 32;
  __shared__ float shared[kTokens][kWaves];

  const std::size_t row_off = std::size_t(r) * std::size_t(k);
  const auto* hi4 = reinterpret_cast<const uint2*>(a_hi + row_off);
  const auto* lo4 = reinterpret_cast<const uint2*>(a_lo + row_off);
  const int k4 = k >> 2;
  float acc[kTokens];
#pragma unroll
  for (int t = 0; t < kTokens; ++t)
    acc[t] = 0.0F;

  const int n_live = min(kTokens, rows - t0);
  for (int j = tid; j < k4; j += kThreads) {
    const float4 w = DecodeHalfPair4(hi4[j], lo4[j]);
#pragma unroll
    for (int t = 0; t < kTokens; ++t) {
      if (t < n_live) {
        const float4 xv = reinterpret_cast<const float4*>(
            x + std::size_t(t0 + t) * std::size_t(k))[j];
        acc[t] = __fmaf_rn(w.x, xv.x, acc[t]);
        acc[t] = __fmaf_rn(w.y, xv.y, acc[t]);
        acc[t] = __fmaf_rn(w.z, xv.z, acc[t]);
        acc[t] = __fmaf_rn(w.w, xv.w, acc[t]);
      }
    }
  }
#pragma unroll
  for (int t = 0; t < kTokens; ++t) {
    if (t < n_live) {
      const float ws = WaveSum32(acc[t]);
      if (lane == 0)
        shared[t][wave] = ws;
    }
  }
  __syncthreads();
  if (tid < n_live) {
    float total = 0.0F;
#pragma unroll
    for (int w = 0; w < kWaves; ++w)
      total += shared[tid][w];
    low[std::size_t(t0 + tid) * 128 + r] = total * inv_a_scale;
  }
}

void LaunchLoopMixerDownSmall(const __half* a_hi, const __half* a_lo,
                              float inv_a_scale, const float* x, float* low,
                              int rows, int k, hipStream_t stream) {
  auto launch = [&]<int kTokens>() {
    const dim3 grid(128, (rows + kTokens - 1) / kTokens);
    hipLaunchKernelGGL((LoopMixerDownSmallKernel<kTokens, 256>), grid,
                       dim3(256), 0, stream, a_hi, a_lo, inv_a_scale, x, low,
                       rows, k);
  };
  switch (rows) {
    case 1:
      launch.template operator()<1>();
      break;
    case 2:
      launch.template operator()<2>();
      break;
    case 3:
      launch.template operator()<3>();
      break;
    case 4:
      launch.template operator()<4>();
      break;
    case 5:
      launch.template operator()<5>();
      break;
    case 6:
      launch.template operator()<6>();
      break;
    case 7:
      launch.template operator()<7>();
      break;
    default:
      launch.template operator()<8>();
      break;
  }
}

// Fused FP16-pair Mixer Up ([10240, 128] row-major) + MixRows for narrow
// batches (1..64 rows). 16 lanes cooperatively load all 128 weights of one
// output column in two coalesced 256-byte transactions.
template<int kTokens, bool kEntry>
__launch_bounds__(256) __global__ void LoopMixerUpMixSmallKernel(
    const __half* __restrict__ b_hi, const __half* __restrict__ b_lo,
    float inv_b_scale, const float* __restrict__ low,
    const float* __restrict__ state_gate, const float* __restrict__ delta_gate,
    const float* __restrict__ anchor, const float* __restrict__ work,
    const float* __restrict__ rms, float* __restrict__ res, int rows) {
  const int tid = threadIdx.x;
  const int col_local = tid >> 4;  // 0..15 output cols per block
  const int k_lane = tid & 15;     // 0..15 -> 8 consecutive ranks
  const int m0 = blockIdx.x * 16;
  const int m = m0 + col_local;
  const int t0 = blockIdx.y * kTokens;
  const int n_live = min(kTokens, rows - t0);

  __shared__ float s_low[kTokens][128];
  __shared__ float s_delta[kTokens][16];
  if (tid < 128) {
#pragma unroll
    for (int t = 0; t < kTokens; ++t) {
      if (t < n_live)
        s_low[t][tid] = low[std::size_t(t0 + t) * 128 + tid];
    }
  }
  __syncthreads();

  const std::size_t row_off = std::size_t(m) * 128 + k_lane * 8;
  const uint4 vh = *reinterpret_cast<const uint4*>(b_hi + row_off);
  const uint4 vl = *reinterpret_cast<const uint4*>(b_lo + row_off);
  const float4 w0 =
      DecodeHalfPair4(make_uint2(vh.x, vh.y), make_uint2(vl.x, vl.y));
  const float4 w1 =
      DecodeHalfPair4(make_uint2(vh.z, vh.w), make_uint2(vl.z, vl.w));

  float acc[kTokens];
#pragma unroll
  for (int t = 0; t < kTokens; ++t) {
    float a = 0.0F;
    if (t < n_live) {
      const float4 l0 =
          *reinterpret_cast<const float4*>(&s_low[t][k_lane * 8 + 0]);
      const float4 l1 =
          *reinterpret_cast<const float4*>(&s_low[t][k_lane * 8 + 4]);
      a = __fmaf_rn(w0.x, l0.x, a);
      a = __fmaf_rn(w0.y, l0.y, a);
      a = __fmaf_rn(w0.z, l0.z, a);
      a = __fmaf_rn(w0.w, l0.w, a);
      a = __fmaf_rn(w1.x, l1.x, a);
      a = __fmaf_rn(w1.y, l1.y, a);
      a = __fmaf_rn(w1.z, l1.z, a);
      a = __fmaf_rn(w1.w, l1.w, a);
    }
#pragma unroll
    for (int off = 8; off > 0; off >>= 1)
      a += __shfl_xor(a, off, 16);
    acc[t] = a;
  }
  if (k_lane == 0) {
#pragma unroll
    for (int t = 0; t < kTokens; ++t)
      s_delta[t][col_local] = acc[t];
  }
  __syncthreads();

  if (tid < 16) {
    const int j = m0 + tid;
    const float sg = state_gate[j];
    const float dg = delta_gate[j] * inv_b_scale;
    const int g = j / kGroup;
#pragma unroll
    for (int t = 0; t < kTokens; ++t) {
      if (t < n_live) {
        const std::size_t idx = std::size_t(t0 + t) * kWidth + j;
        if constexpr (kEntry) {
          const float a = anchor[idx];
          const float s = work[std::size_t(t0 + t) * (2 * kWidth) + j] *
                          rms[(t0 + t) * 4 + g];
          res[idx] = a + sg * (s - a) + dg * s_delta[t][tid];
        } else {
          const float x = res[idx];
          res[idx] = x + sg * x + dg * s_delta[t][tid];
        }
      }
    }
  }
}

template<bool kEntry>
void LaunchLoopMixerUpMixSmall(const __half* b_hi, const __half* b_lo,
                               float inv_b_scale, const float* low,
                               const float* state_gate, const float* delta_gate,
                               const float* anchor, const float* work,
                               const float* rms, float* res, int rows,
                               hipStream_t stream) {
  auto launch = [&]<int kTokens>() {
    const dim3 grid(kWidth / 16, (rows + kTokens - 1) / kTokens);
    hipLaunchKernelGGL((LoopMixerUpMixSmallKernel<kTokens, kEntry>), grid,
                       dim3(256), 0, stream, b_hi, b_lo, inv_b_scale, low,
                       state_gate, delta_gate, anchor, work, rms, res, rows);
  };
  switch (rows) {
    case 1:
      launch.template operator()<1>();
      break;
    case 2:
      launch.template operator()<2>();
      break;
    case 3:
      launch.template operator()<3>();
      break;
    case 4:
      launch.template operator()<4>();
      break;
    case 5:
      launch.template operator()<5>();
      break;
    case 6:
      launch.template operator()<6>();
      break;
    case 7:
      launch.template operator()<7>();
      break;
    default:
      launch.template operator()<8>();
      break;
  }
}

// 3-WMMA FP16-pair Mixer Down for wide batches (rows > 64):
//   low[rows, 128] = X[rows, K] @ (A_hi + A_lo)[128, K]^T
// Tile: BM=128 (all 128 ranks, reading X once from DRAM while 5.2 MB A stays
// resident in MALL), BN=32 tokens, BK=32, WM=4, WN=2 (256 threads).
// Zero scratch spills, fixed K order for chunk-split invariance, split
// acc_hi/acc_lo.
__launch_bounds__(256, 2) __global__
    void LoopMixerDownWmmaKernel(const __half* __restrict__ a_hi,
                                 const __half* __restrict__ a_lo,
                                 float inv_a_scale, const float* __restrict__ x,
                                 float* __restrict__ low, int rows,
                                 int in_dim) {
  constexpr int kBM = 128;
  constexpr int kBN = 32;
  constexpr int kBK = 32;
  // prev_unit/work are RMS-normalized (|x| <= 52); scaling by 256 keeps both
  // x_hi and x_lo well inside normal FP16 without risking overflow (< 13,312).
  constexpr float kXScale = 256.0F;
  const int tid = threadIdx.x;
  const int wave_id = tid >> 5;
  const int lane_id = tid & 31;
  const int sub_lane = lane_id & 15;
  const int half_id = lane_id >> 4;
  const int wave_row = wave_id >> 1;  // 0..3 (each owns 32 rows)
  const int wave_tok = wave_id & 1;   // 0..1 (each owns 16 tokens)
  const int t_block = blockIdx.x * kBN;

  // 1280 uint4 = 20,480 B: s_a_hi[128][4], s_a_lo[128][4], s_x_hi[32][4],
  // s_x_lo[32][4]. Also reused for float s_out[32][132] (16,896 B) at store.
  __shared__ __attribute__((aligned(16))) uint4 s_lds[1280];
  auto* s_a_hi = reinterpret_cast<uint4(*)[4]>(s_lds);
  auto* s_a_lo = reinterpret_cast<uint4(*)[4]>(s_lds + kBM * 4);
  auto* s_x_hi = reinterpret_cast<uint4(*)[4]>(s_lds + 2 * kBM * 4);
  auto* s_x_lo = reinterpret_cast<uint4(*)[4]>(s_lds + 2 * kBM * 4 + kBN * 4);
  const auto swizzle = [](int row, int c) { return c ^ ((row >> 1) & 3); };

  const int r0 = tid >> 2;
  const int c0 = tid & 3;
  const int r1 = (256 + tid) >> 2;
  const int c1 = (256 + tid) & 3;
  const int sc_a0 = swizzle(r0, c0);
  const int sc_a1 = swizzle(r1, c1);
  const std::size_t off_a0 = std::size_t(r0) * std::size_t(in_dim) + c0 * 8;
  const std::size_t off_a1 = std::size_t(r1) * std::size_t(in_dim) + c1 * 8;

  const int xt = tid >> 3;  // 0..31
  const int xc4 = tid & 7;  // 0..7
  const int sc_x = swizzle(xt, xc4 >> 1);
  const int x_sub = xc4 & 1;
  const int t_load = t_block + xt;
  const float* x_row =
      t_load < rows ? (x + std::size_t(t_load) * std::size_t(in_dim) + xc4 * 4)
                    : nullptr;

  v8f acc_hi0{0, 0, 0, 0, 0, 0, 0, 0};
  v8f acc_hi1{0, 0, 0, 0, 0, 0, 0, 0};
  v8f acc_lo0{0, 0, 0, 0, 0, 0, 0, 0};
  v8f acc_lo1{0, 0, 0, 0, 0, 0, 0, 0};

  const int tok = wave_tok * 16 + sub_lane;
  const int row0 = (wave_row * 2 + 0) * 16 + sub_lane;
  const int row1 = (wave_row * 2 + 1) * 16 + sub_lane;

  for (int k0 = 0; k0 < in_dim; k0 += kBK) {
    s_a_hi[r0][sc_a0] = *reinterpret_cast<const uint4*>(a_hi + off_a0 + k0);
    s_a_hi[r1][sc_a1] = *reinterpret_cast<const uint4*>(a_hi + off_a1 + k0);
    s_a_lo[r0][sc_a0] = *reinterpret_cast<const uint4*>(a_lo + off_a0 + k0);
    s_a_lo[r1][sc_a1] = *reinterpret_cast<const uint4*>(a_lo + off_a1 + k0);
    const float4 xv = x_row != nullptr
                          ? *reinterpret_cast<const float4*>(x_row + k0)
                          : float4{0.0F, 0.0F, 0.0F, 0.0F};
    uint2 xh, xl;
    SplitFloat4ToHalf2(
        float4{xv.x * kXScale, xv.y * kXScale, xv.z * kXScale, xv.w * kXScale},
        xh, xl);
    reinterpret_cast<uint2*>(&s_x_hi[xt][sc_x])[x_sub] = xh;
    reinterpret_cast<uint2*>(&s_x_lo[xt][sc_x])[x_sub] = xl;
    __syncthreads();

#pragma unroll
    for (int kb = 0; kb < 2; ++kb) {
      const int bc0 = swizzle(tok, 2 * kb + 0);
      const int bc1 = swizzle(tok, 2 * kb + 1);
      const v16h b_hi_f = LoadV16h(s_x_hi[tok][bc0], s_x_hi[tok][bc1]);
      const v16h b_lo_f = LoadV16h(s_x_lo[tok][bc0], s_x_lo[tok][bc1]);
      {
        const int ac0 = swizzle(row0, 2 * kb + 0);
        const int ac1 = swizzle(row0, 2 * kb + 1);
        const v16h a_hi_f = LoadV16h(s_a_hi[row0][ac0], s_a_hi[row0][ac1]);
        const v16h a_lo_f = LoadV16h(s_a_lo[row0][ac0], s_a_lo[row0][ac1]);
        acc_hi0 = WmmaF16(a_hi_f, b_hi_f, acc_hi0);
        acc_lo0 = WmmaF16(a_hi_f, b_lo_f, acc_lo0);
        acc_lo0 = WmmaF16(a_lo_f, b_hi_f, acc_lo0);
      }
      {
        const int ac0 = swizzle(row1, 2 * kb + 0);
        const int ac1 = swizzle(row1, 2 * kb + 1);
        const v16h a_hi_f = LoadV16h(s_a_hi[row1][ac0], s_a_hi[row1][ac1]);
        const v16h a_lo_f = LoadV16h(s_a_lo[row1][ac0], s_a_lo[row1][ac1]);
        acc_hi1 = WmmaF16(a_hi_f, b_hi_f, acc_hi1);
        acc_lo1 = WmmaF16(a_hi_f, b_lo_f, acc_lo1);
        acc_lo1 = WmmaF16(a_lo_f, b_hi_f, acc_lo1);
      }
    }
    __syncthreads();
  }

  constexpr int kOutStride = 132;
  float* s_out = reinterpret_cast<float*>(s_lds);
  const float out_scale = inv_a_scale * (1.0F / kXScale);
  const int r_base0 = (wave_row * 2 + 0) * 16 + half_id;
  const int r_base1 = (wave_row * 2 + 1) * 16 + half_id;
#pragma unroll
  for (int l = 0; l < 8; ++l) {
    s_out[tok * kOutStride + r_base0 + 2 * l] =
        (acc_hi0[l] + acc_lo0[l]) * out_scale;
    s_out[tok * kOutStride + r_base1 + 2 * l] =
        (acc_hi1[l] + acc_lo1[l]) * out_scale;
  }
  __syncthreads();

#pragma unroll
  for (int p = 0; p < 4; ++p) {
    const int idx = p * 256 + tid;
    const int tl = idx >> 5;
    const int r4 = idx & 31;
    const int t = t_block + tl;
    if (t < rows) {
      *reinterpret_cast<float4*>(low + std::size_t(t) * 128 + r4 * 4) =
          *reinterpret_cast<const float4*>(s_out + tl * kOutStride + r4 * 4);
    }
  }
}

// 3-WMMA FP16-pair Fused Mixer Up + MixRows for wide batches (rows > 64):
// Computes delta = low @ (B_hi + B_lo)^T in registers/LDS and directly updates
// res in-place with zero delta DRAM traffic.
// Tile: BM=128 output cols (divides kGroup=2560 evenly), BN=32 tokens, BK=32,
// WM=4, WN=2 (256 threads). Uses only 2 v8f accumulators (16 VGPRs) and zero
// scratch spills for maximum wave occupancy.
template<bool kEntry>
__launch_bounds__(256, 2) __global__ void LoopMixerUpMixWmmaKernel(
    const __half* __restrict__ b_hi, const __half* __restrict__ b_lo,
    float inv_b_scale, const float* __restrict__ low,
    const float* __restrict__ state_gate, const float* __restrict__ delta_gate,
    const float* __restrict__ anchor, const float* __restrict__ work,
    const float* __restrict__ rms, float* __restrict__ res, int rows) {
  constexpr int kBM = 128;
  constexpr int kBN = 32;
  constexpr int kBK = 32;
  constexpr float kLowScale = 32.0F;
  const int tid = threadIdx.x;
  const int wave_id = tid >> 5;
  const int lane_id = tid & 31;
  const int sub_lane = lane_id & 15;
  const int half_id = lane_id >> 4;
  const int wave_row = wave_id >> 1;  // 0..3 (32 cols/wave)
  const int wave_tok = wave_id & 1;   // 0..1 (16 tokens/wave)
  const int m_block = blockIdx.x * kBM;
  const int t_block = blockIdx.y * kBN;

  // 1280 uint4 = 20,480 B: s_b_hi[128][4], s_b_lo[128][4], s_l_hi[32][4],
  // s_l_lo[32][4]. Reused in epilogue as s_delta[32][132] + s_sg[128] (17.4
  // KB).
  __shared__ __attribute__((aligned(16))) uint4 s_lds[1280];
  auto* s_b_hi = reinterpret_cast<uint4(*)[4]>(s_lds);
  auto* s_b_lo = reinterpret_cast<uint4(*)[4]>(s_lds + kBM * 4);
  auto* s_l_hi = reinterpret_cast<uint4(*)[4]>(s_lds + 2 * kBM * 4);
  auto* s_l_lo = reinterpret_cast<uint4(*)[4]>(s_lds + 2 * kBM * 4 + kBN * 4);
  const auto swizzle = [](int row, int c) { return c ^ ((row >> 1) & 3); };

  const int r0 = tid >> 2;
  const int c0 = tid & 3;
  const int r1 = (256 + tid) >> 2;
  const int c1 = (256 + tid) & 3;
  const int sc_b0 = swizzle(r0, c0);
  const int sc_b1 = swizzle(r1, c1);
  const std::size_t off_b0 = std::size_t(m_block + r0) * 128 + c0 * 8;
  const std::size_t off_b1 = std::size_t(m_block + r1) * 128 + c1 * 8;

  const int lt = tid >> 3;  // 0..31
  const int lc4 = tid & 7;  // 0..7
  const int sc_l = swizzle(lt, lc4 >> 1);
  const int l_sub = lc4 & 1;
  const int t_load = t_block + lt;
  const float* l_row =
      t_load < rows ? (low + std::size_t(t_load) * 128 + lc4 * 4) : nullptr;

  v8f acc0{0, 0, 0, 0, 0, 0, 0, 0};
  v8f acc1{0, 0, 0, 0, 0, 0, 0, 0};

  const int tok = wave_tok * 16 + sub_lane;
  const int row0 = (wave_row * 2 + 0) * 16 + sub_lane;
  const int row1 = (wave_row * 2 + 1) * 16 + sub_lane;

#pragma nounroll
  for (int k0 = 0; k0 < 128; k0 += kBK) {
    s_b_hi[r0][sc_b0] = *reinterpret_cast<const uint4*>(b_hi + off_b0 + k0);
    s_b_hi[r1][sc_b1] = *reinterpret_cast<const uint4*>(b_hi + off_b1 + k0);
    s_b_lo[r0][sc_b0] = *reinterpret_cast<const uint4*>(b_lo + off_b0 + k0);
    s_b_lo[r1][sc_b1] = *reinterpret_cast<const uint4*>(b_lo + off_b1 + k0);
    const float4 lv = l_row != nullptr
                          ? *reinterpret_cast<const float4*>(l_row + k0)
                          : float4{0.0F, 0.0F, 0.0F, 0.0F};
    uint2 lh, ll;
    SplitFloat4ToHalf2(float4{lv.x * kLowScale, lv.y * kLowScale,
                              lv.z * kLowScale, lv.w * kLowScale},
                       lh, ll);
    reinterpret_cast<uint2*>(&s_l_hi[lt][sc_l])[l_sub] = lh;
    reinterpret_cast<uint2*>(&s_l_lo[lt][sc_l])[l_sub] = ll;
    __syncthreads();

#pragma unroll
    for (int kb = 0; kb < 2; ++kb) {
      const int bc0 = swizzle(tok, 2 * kb + 0);
      const int bc1 = swizzle(tok, 2 * kb + 1);
      const v16h l_hi_f = LoadV16h(s_l_hi[tok][bc0], s_l_hi[tok][bc1]);
      const v16h l_lo_f = LoadV16h(s_l_lo[tok][bc0], s_l_lo[tok][bc1]);
      {
        const int ac0 = swizzle(row0, 2 * kb + 0);
        const int ac1 = swizzle(row0, 2 * kb + 1);
        const v16h a_hi_f = LoadV16h(s_b_hi[row0][ac0], s_b_hi[row0][ac1]);
        const v16h a_lo_f = LoadV16h(s_b_lo[row0][ac0], s_b_lo[row0][ac1]);
        acc0 = WmmaF16(a_hi_f, l_hi_f, acc0);
        acc0 = WmmaF16(a_hi_f, l_lo_f, acc0);
        acc0 = WmmaF16(a_lo_f, l_hi_f, acc0);
      }
      {
        const int ac0 = swizzle(row1, 2 * kb + 0);
        const int ac1 = swizzle(row1, 2 * kb + 1);
        const v16h a_hi_f = LoadV16h(s_b_hi[row1][ac0], s_b_hi[row1][ac1]);
        const v16h a_lo_f = LoadV16h(s_b_lo[row1][ac0], s_b_lo[row1][ac1]);
        acc1 = WmmaF16(a_hi_f, l_hi_f, acc1);
        acc1 = WmmaF16(a_hi_f, l_lo_f, acc1);
        acc1 = WmmaF16(a_lo_f, l_hi_f, acc1);
      }
    }
    __syncthreads();
  }

  constexpr int kDeltaStride = 132;
  float* s_delta = reinterpret_cast<float*>(s_lds);
  float* s_sg = s_delta + 32 * kDeltaStride;
  float* s_dg = s_sg + kBM;
  const float out_scale = inv_b_scale * (1.0F / kLowScale);
  if (tid < kBM) {
    s_sg[tid] = state_gate[m_block + tid];
    s_dg[tid] = delta_gate[m_block + tid] * out_scale;
  }
  const int g = m_block / kGroup;  // kGroup=2560 is a multiple of kBM=128

  const int c_base0 = (wave_row * 2 + 0) * 16 + half_id;
  const int c_base1 = (wave_row * 2 + 1) * 16 + half_id;
#pragma unroll
  for (int l = 0; l < 8; ++l) {
    s_delta[tok * kDeltaStride + c_base0 + 2 * l] = acc0[l];
    s_delta[tok * kDeltaStride + c_base1 + 2 * l] = acc1[l];
  }
  __syncthreads();

#pragma unroll
  for (int p = 0; p < 4; ++p) {
    const int idx = p * 256 + tid;
    const int tl = idx >> 5;  // 0..31
    const int c4 = idx & 31;  // 0..31 (32 * 4 = 128 cols)
    const int t = t_block + tl;
    if (t < rows) {
      const std::size_t off = std::size_t(t) * kWidth + m_block + c4 * 4;
      const float4 d = *reinterpret_cast<const float4*>(
          s_delta + tl * kDeltaStride + c4 * 4);
      const float4 sg = *reinterpret_cast<const float4*>(s_sg + c4 * 4);
      const float4 dg = *reinterpret_cast<const float4*>(s_dg + c4 * 4);
      if constexpr (kEntry) {
        const float ra = rms[t * 4 + g];
        const float4 a = *reinterpret_cast<const float4*>(anchor + off);
        const float4 wv = *reinterpret_cast<const float4*>(
            work + std::size_t(t) * (2 * kWidth) + m_block + c4 * 4);
        *reinterpret_cast<float4*>(res + off) =
            float4{a.x + sg.x * (wv.x * ra - a.x) + dg.x * d.x,
                   a.y + sg.y * (wv.y * ra - a.y) + dg.y * d.y,
                   a.z + sg.z * (wv.z * ra - a.z) + dg.z * d.z,
                   a.w + sg.w * (wv.w * ra - a.w) + dg.w * d.w};
      } else {
        const float4 r = *reinterpret_cast<const float4*>(res + off);
        *reinterpret_cast<float4*>(res + off) = float4{
            r.x + sg.x * r.x + dg.x * d.x, r.y + sg.y * r.y + dg.y * d.y,
            r.z + sg.z * r.z + dg.z * d.z, r.w + sg.w * r.w + dg.w * d.w};
      }
    }
  }
}

bool DownBlas(const LoopPair& p, const float* x, int rows, float* low,
              hipblasHandle_t blas) {
  constexpr float one = 1, zero = 0;
  return hipblasSgemm(blas, HIPBLAS_OP_T, HIPBLAS_OP_N, p.rank, rows, p.in,
                      &one, p.a, p.in, x, p.in, &zero, low,
                      p.rank) == HIPBLAS_STATUS_SUCCESS;
}

bool UpBlas(const LoopPair& p, const float* low, float* y, int stride, int rows,
            bool add, hipblasHandle_t blas) {
  constexpr float one = 1, zero = 0;
  // p.b is stored as [rank, out] row-major == [out, rank] column-major (OP_N).
  return hipblasSgemm(blas, HIPBLAS_OP_N, HIPBLAS_OP_N, p.out, rows, p.rank,
                      &one, p.b, p.out, low, p.rank, add ? &one : &zero, y,
                      stride) == HIPBLAS_STATUS_SUCCESS;
}

bool Projected(bool ok, std::string* error) {
  if (!ok && error)
    *error = "loop adapter FP32 projection failed";
  return ok;
}

bool CheckLaunch(std::string* error) {
  const auto status = hipGetLastError();
  if (status != hipSuccess && error)
    *error = hipGetErrorString(status);
  return status == hipSuccess;
}

bool MixEntry(const LoopMixer& m, float* res, const float* anchor,
              float* prev_unit, int rows, float* work, hipblasHandle_t /*blas*/,
              hipStream_t stream, std::string* error) {
  const auto& p = m.projection;
  float* low = work + std::size_t(rows) * p.in;
  float* rms = low + std::size_t(rows) * p.rank;
  hipLaunchKernelGGL(PrepareEntryStreamsKernel, dim3(4, rows), dim3(256), 0,
                     stream, res, anchor, m.norm, m.anchor_norm, prev_unit,
                     work, rms);
  if (rows <= kSmallMaxRows) {
    LaunchLoopMixerDownSmall(m.a_hi, m.a_lo, m.inv_a_scale, work, low, rows,
                             p.in, stream);
    LaunchLoopMixerUpMixSmall<true>(m.b_hi, m.b_lo, m.inv_b_scale, low,
                                    m.state_gate, m.delta_gate, anchor, work,
                                    rms, res, rows, stream);
    return CheckLaunch(error);
  }
  hipLaunchKernelGGL(LoopMixerDownWmmaKernel, dim3((rows + 31) / 32), dim3(256),
                     0, stream, m.a_hi, m.a_lo, m.inv_a_scale, work, low, rows,
                     p.in);
  hipLaunchKernelGGL(LoopMixerUpMixWmmaKernel<true>,
                     dim3(kWidth / 128, (rows + 31) / 32), dim3(256), 0, stream,
                     m.b_hi, m.b_lo, m.inv_b_scale, low, m.state_gate,
                     m.delta_gate, anchor, work, rms, res, rows);
  return CheckLaunch(error);
}

bool MixCore(const LoopMixer& m, float* res, const float* prev_unit, int rows,
             float* work, hipblasHandle_t /*blas*/, hipStream_t stream,
             std::string* error) {
  const auto& p = m.projection;
  float* low = work;
  if (rows <= kSmallMaxRows) {
    LaunchLoopMixerDownSmall(m.a_hi, m.a_lo, m.inv_a_scale, prev_unit, low,
                             rows, p.in, stream);
    LaunchLoopMixerUpMixSmall<false>(m.b_hi, m.b_lo, m.inv_b_scale, low,
                                     m.state_gate, m.delta_gate, nullptr,
                                     nullptr, nullptr, res, rows, stream);
    return CheckLaunch(error);
  }
  hipLaunchKernelGGL(LoopMixerDownWmmaKernel, dim3((rows + 31) / 32), dim3(256),
                     0, stream, m.a_hi, m.a_lo, m.inv_a_scale, prev_unit, low,
                     rows, p.in);
  hipLaunchKernelGGL(LoopMixerUpMixWmmaKernel<false>,
                     dim3(kWidth / 128, (rows + 31) / 32), dim3(256), 0, stream,
                     m.b_hi, m.b_lo, m.inv_b_scale, low, m.state_gate,
                     m.delta_gate, nullptr, nullptr, nullptr, res, rows);
  return CheckLaunch(error);
}

// Register-blocked (2 tokens x 2 ranks per thread, float4 LDS loads) wide
// rank-16 grouped LoRA Down kernel: BT=32 tokens, BK=64, 128 threads.
// Direct-to-LDS loads avoid register/scratch spills and keep high occupancy.
template<int kCount, typename InputT>
__launch_bounds__(128, 2) __global__
    void LoopDownWideKernel(const float* __restrict__ a,
                            const InputT* __restrict__ x,
                            float* __restrict__ work, int rows, int in_dim,
                            int x_stride) {
  static_assert(kCount >= 1 && kCount <= 4);
  constexpr int kRank = 16;
  constexpr int kLdsStride = 68;  // 17 float4s: 16B aligned, bank-conflict free
  const int tid = threadIdx.x;
  const int ct0 = (tid >> 3) * 2;  // 0, 2, ..., 30 (2 tokens/thread)
  const int cr0 = tid & 7;         // 0..7 (ranks cr0 and cr0 + 8)
  const int t_block = blockIdx.x * 32;

  __shared__ __attribute__((aligned(16))) float s_x[32][kLdsStride];
  __shared__ __attribute__((aligned(16))) float s_a[kCount * kRank][kLdsStride];

  float acc[kCount][2][2];
#pragma unroll
  for (int c = 0; c < kCount; ++c) {
    acc[c][0][0] = 0.0F;
    acc[c][0][1] = 0.0F;
    acc[c][1][0] = 0.0F;
    acc[c][1][1] = 0.0F;
  }

  for (int k0 = 0; k0 < in_dim; k0 += 64) {
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      const int idx = p * 128 + tid;
      const int lt = idx >> 4;
      const int lk4 = idx & 15;
      const int t = t_block + lt;
      float4 xv{0.0F, 0.0F, 0.0F, 0.0F};
      if (t < rows) {
        const InputT* x_ptr =
            x + std::size_t(t) * std::size_t(x_stride) + k0 + lk4 * 4;
        if constexpr (std::is_same_v<InputT, float>) {
          xv = *reinterpret_cast<const float4*>(x_ptr);
        } else {
          const __half2 h0 = *reinterpret_cast<const __half2*>(x_ptr);
          const __half2 h1 = *reinterpret_cast<const __half2*>(x_ptr + 2);
          xv = float4{__low2float(h0), __high2float(h0), __low2float(h1),
                      __high2float(h1)};
        }
      }
      *reinterpret_cast<float4*>(&s_x[lt][lk4 * 4]) = xv;
    }
#pragma unroll
    for (int c = 0; c < kCount; ++c) {
#pragma unroll
      for (int p = 0; p < 2; ++p) {
        const int idx = p * 128 + tid;
        const int lr = idx >> 4;
        const int lk4 = idx & 15;
        *reinterpret_cast<float4*>(&s_a[c * kRank + lr][lk4 * 4]) =
            *reinterpret_cast<const float4*>(
                a + std::size_t(c * kRank + lr) * std::size_t(in_dim) + k0 +
                lk4 * 4);
      }
    }
    __syncthreads();
#pragma nounroll
    for (int k4 = 0; k4 < 16; ++k4) {
      const float4 x0 = *reinterpret_cast<const float4*>(&s_x[ct0 + 0][k4 * 4]);
      const float4 x1 = *reinterpret_cast<const float4*>(&s_x[ct0 + 1][k4 * 4]);
#pragma unroll
      for (int c = 0; c < kCount; ++c) {
        const float4 a0 =
            *reinterpret_cast<const float4*>(&s_a[c * kRank + cr0][k4 * 4]);
        const float4 a1 =
            *reinterpret_cast<const float4*>(&s_a[c * kRank + cr0 + 8][k4 * 4]);
        acc[c][0][0] = __fmaf_rn(
            a0.w, x0.w,
            __fmaf_rn(
                a0.z, x0.z,
                __fmaf_rn(a0.y, x0.y, __fmaf_rn(a0.x, x0.x, acc[c][0][0]))));
        acc[c][0][1] = __fmaf_rn(
            a1.w, x0.w,
            __fmaf_rn(
                a1.z, x0.z,
                __fmaf_rn(a1.y, x0.y, __fmaf_rn(a1.x, x0.x, acc[c][0][1]))));
        acc[c][1][0] = __fmaf_rn(
            a0.w, x1.w,
            __fmaf_rn(
                a0.z, x1.z,
                __fmaf_rn(a0.y, x1.y, __fmaf_rn(a0.x, x1.x, acc[c][1][0]))));
        acc[c][1][1] = __fmaf_rn(
            a1.w, x1.w,
            __fmaf_rn(
                a1.z, x1.z,
                __fmaf_rn(a1.y, x1.y, __fmaf_rn(a1.x, x1.x, acc[c][1][1]))));
      }
    }
    __syncthreads();
  }

#pragma unroll
  for (int dt = 0; dt < 2; ++dt) {
    const int t_out = t_block + ct0 + dt;
    if (t_out < rows) {
#pragma unroll
      for (int c = 0; c < kCount; ++c) {
        const std::size_t base = (std::size_t(c) * rows + t_out) * kRank;
        work[base + cr0] = acc[c][dt][0];
        work[base + cr0 + 8] = acc[c][dt][1];
      }
    }
  }
}

template<typename InputT>
void LaunchLoopDownWide(const float* a, const InputT* x, float* work, int count,
                        int rows, int in_dim, int x_stride,
                        hipStream_t stream) {
  const dim3 grid((rows + 31) / 32);
  switch (count) {
    case 1:
      hipLaunchKernelGGL((LoopDownWideKernel<1, InputT>), grid, dim3(128), 0,
                         stream, a, x, work, rows, in_dim, x_stride);
      return;
    case 2:
      hipLaunchKernelGGL((LoopDownWideKernel<2, InputT>), grid, dim3(128), 0,
                         stream, a, x, work, rows, in_dim, x_stride);
      return;
    case 3:
      hipLaunchKernelGGL((LoopDownWideKernel<3, InputT>), grid, dim3(128), 0,
                         stream, a, x, work, rows, in_dim, x_stride);
      return;
    default:
      hipLaunchKernelGGL((LoopDownWideKernel<4, InputT>), grid, dim3(128), 0,
                         stream, a, x, work, rows, in_dim, x_stride);
      return;
  }
}

__launch_bounds__(256) __global__
    void LoopUpAddWideKernel(const float* __restrict__ b_t,
                             const float* __restrict__ low,
                             float* __restrict__ y, int rows, int out_dim,
                             int stride) {
  const int tid = threadIdx.x;
  const int m0 = blockIdx.x * 64;
  const int t0 = blockIdx.y * 16;

  __shared__ float s_bt[16][64];
  __shared__ float s_low[16][17];

#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int idx = i * 256 + tid;
    const int r = idx >> 6;
    const int ml = idx & 63;
    const int m = m0 + ml;
    s_bt[r][ml] = m < out_dim ? b_t[std::size_t(r) * out_dim + m] : 0.0F;
  }
  {
    const int tl = tid >> 4;
    const int r = tid & 15;
    const int t = t0 + tl;
    s_low[tl][r] = t < rows ? low[std::size_t(t) * 16 + r] : 0.0F;
  }
  __syncthreads();

  const int ml = tid & 63;
  const int tl0 = tid >> 6;  // 0..3
  const int m = m0 + ml;
  if (m >= out_dim)
    return;

#pragma unroll
  for (int tg = 0; tg < 4; ++tg) {
    const int tl = tl0 + tg * 4;
    const int t = t0 + tl;
    if (t < rows) {
      float acc = 0.0F;
#pragma unroll
      for (int r = 0; r < 16; ++r)
        acc = __fmaf_rn(s_bt[r][ml], s_low[tl][r], acc);
      y[std::size_t(t) * stride + m] += acc;
    }
  }
}

__launch_bounds__(256) __global__ void LoopUpSwigluHalfWideKernel(
    const float* __restrict__ b_gate_t, const float* __restrict__ b_up_t,
    const float* __restrict__ low, const float* __restrict__ gate_in,
    const float* __restrict__ up_in, __half* __restrict__ out_half, int rows,
    int out_dim) {
  const int tid = threadIdx.x;
  const int m0 = blockIdx.x * 64;
  const int t0 = blockIdx.y * 16;

  __shared__ float s_bg[16][64];
  __shared__ float s_bu[16][64];
  __shared__ float s_lg[16][17];
  __shared__ float s_lu[16][17];

#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int idx = i * 256 + tid;
    const int r = idx >> 6;
    const int ml = idx & 63;
    const int m = m0 + ml;
    if (m < out_dim) {
      const std::size_t off = std::size_t(r) * out_dim + m;
      s_bg[r][ml] = b_gate_t[off];
      s_bu[r][ml] = b_up_t[off];
    } else {
      s_bg[r][ml] = 0.0F;
      s_bu[r][ml] = 0.0F;
    }
  }
  {
    const int tl = tid >> 4;
    const int r = tid & 15;
    const int t = t0 + tl;
    if (t < rows) {
      s_lg[tl][r] = low[std::size_t(t) * 16 + r];
      s_lu[tl][r] = low[(std::size_t(rows) + t) * 16 + r];
    } else {
      s_lg[tl][r] = 0.0F;
      s_lu[tl][r] = 0.0F;
    }
  }
  __syncthreads();

  const int ml = tid & 63;
  const int tl0 = tid >> 6;
  const int m = m0 + ml;
  if (m >= out_dim)
    return;

#pragma unroll
  for (int tg = 0; tg < 4; ++tg) {
    const int tl = tl0 + tg * 4;
    const int t = t0 + tl;
    if (t < rows) {
      float ag = 0.0F;
      float au = 0.0F;
#pragma unroll
      for (int r = 0; r < 16; ++r) {
        ag = __fmaf_rn(s_bg[r][ml], s_lg[tl][r], ag);
        au = __fmaf_rn(s_bu[r][ml], s_lu[tl][r], au);
      }
      const std::size_t idx = std::size_t(t) * out_dim + m;
      const float g = gate_in[idx] + ag;
      const float u = up_in[idx] + au;
      out_half[idx] =
          __float2half_rn((g * __fdividef(1.0F, 1.0F + __expf(-g))) * u);
    }
  }
}

}  // namespace

bool LoopDown(const LoopPair& first, int count, const float* x, int rows,
              float* work, hipStream_t stream, std::string* error) {
  if (rows <= 0 || count <= 0 || count > 4 || first.rank != 16 ||
      (first.in % 64) != 0) {
    if (error)
      *error = "invalid LoopDown shape";
    return false;
  }
  if (rows <= kSmallMaxRows && (first.in % 128) == 0) {
    if (count == 1 && first.in >= 2560)
      LaunchLoopDownSmall<256>(first.a, x, work, rows, 16, first.in, 16,
                               stream);
    else
      LaunchLoopDownSmall<128>(first.a, x, work, rows, count * 16, first.in, 16,
                               stream);
    return CheckLaunch(error);
  }
  LaunchLoopDownWide<float>(first.a, x, work, count, rows, first.in, first.in,
                            stream);
  return CheckLaunch(error);
}

bool LoopDownHalf(const LoopPair& first, int count, const __half* x,
                  int x_stride, int rows, float* work, hipStream_t stream,
                  std::string* error) {
  const int stride = x_stride != 0 ? x_stride : first.in;
  if (rows <= 0 || count <= 0 || count > 4 || first.rank != 16 ||
      (first.in % 64) != 0 || stride < first.in || (stride % 4) != 0) {
    if (error)
      *error = "invalid LoopDownHalf shape";
    return false;
  }
  LaunchLoopDownWide<__half>(first.a, x, work, count, rows, first.in, stride,
                             stream);
  return CheckLaunch(error);
}

bool LoopUpAdd(const LoopPair& p, const float* low, float* y, int rows,
               int stride, hipStream_t stream, std::string* error) {
  if (rows <= 0 || p.rank != 16 || p.out <= 0) {
    if (error)
      *error = "invalid LoopUpAdd shape";
    return false;
  }
  if (rows <= kSmallMaxRows) {
    const bool small_block = p.out <= 4096;
    const int threads = small_block ? 64 : 256;
    const int blocks = (p.out + threads - 1) / threads;
    UpBatch batch{};
    batch.count = 1;
    batch.block_end[0] = blocks;
    batch.seg[0] = {p.b, y, p.out, stride, 0};
    LaunchLoopUpAddSmall(batch, low, rows, blocks, small_block, stream);
    return CheckLaunch(error);
  }
  hipLaunchKernelGGL(LoopUpAddWideKernel,
                     dim3((p.out + 63) / 64, (rows + 15) / 16), dim3(256), 0,
                     stream, p.b, low, y, rows, p.out, stride);
  return CheckLaunch(error);
}

bool LoopAddGatedSwigluHalf(const LoopPair& gate_pair, const LoopPair& up_pair,
                            const float* x, const float* gate_in,
                            const float* up_in, __half* out_half, int rows,
                            float* work, hipStream_t stream,
                            std::string* error) {
  if (rows <= 0 || gate_pair.rank != 16 || up_pair.rank != 16 ||
      gate_pair.in != up_pair.in || gate_pair.out != up_pair.out ||
      (gate_pair.in % 64) != 0 || out_half == nullptr) {
    if (error)
      *error = "invalid LoopAddGatedSwigluHalf shape";
    return false;
  }
  if (!LoopDown(gate_pair, 2, x, rows, work, stream, error))
    return false;
  hipLaunchKernelGGL(LoopUpSwigluHalfWideKernel,
                     dim3((gate_pair.out + 63) / 64, (rows + 15) / 16),
                     dim3(256), 0, stream, gate_pair.b, up_pair.b, work,
                     gate_in, up_in, out_half, rows, gate_pair.out);
  return CheckLaunch(error);
}

bool LoopAdd(const LoopPair& p, const float* x, float* y, int rows, int stride,
             float* work, hipblasHandle_t blas, hipStream_t stream,
             std::string* error) {
  if (p.rank == 16 && (p.in % 64) == 0) {
    return LoopDown(p, 1, x, rows, work, stream, error) &&
           LoopUpAdd(p, work, y, rows, stride, stream, error);
  }
  return Projected(DownBlas(p, x, rows, work, blas) &&
                       UpBlas(p, work, y, stride, rows, true, blas),
                   error);
}

bool LoopAddInputs(std::initializer_list<LoopOutput> outputs, const float* x,
                   int rows, float* work, hipblasHandle_t blas,
                   hipStream_t stream, std::string* error) {
  const auto& first = outputs.begin()->pair;
  const int count = static_cast<int>(outputs.size());
  if (rows <= kSmallMaxRows && count <= 4 && first.rank == 16 &&
      (first.in % 128) == 0) {
    // One grouped Down launch for all input projections sharing x, followed by
    // one multi-segment Up launch writing all target slices.
    LaunchLoopDownSmall<128>(first.a, x, work, rows, count * 16, first.in, 16,
                             stream);
    int total_out = 0;
    for (const auto& o : outputs)
      total_out += o.pair.out;
    const bool small_block = total_out <= 4096;
    const int threads = small_block ? 64 : 256;
    UpBatch batch{};
    batch.count = count;
    int total_blocks = 0;
    int idx = 0;
    for (const auto& [p, y, stride] : outputs) {
      const int blocks = (p.out + threads - 1) / threads;
      total_blocks += blocks;
      batch.block_end[idx] = total_blocks;
      batch.seg[idx] = {p.b, y, p.out, stride, idx * rows * 16};
      ++idx;
    }
    LaunchLoopUpAddSmall(batch, work, rows, total_blocks, small_block, stream);
    return CheckLaunch(error);
  }
  if (count <= 4 && first.rank == 16 && (first.in % 64) == 0) {
    if (!LoopDown(first, count, x, rows, work, stream, error))
      return false;
    const std::size_t block = std::size_t(rows) * 16;
    int idx = 0;
    for (const auto& [p, y, stride] : outputs) {
      if (!LoopUpAdd(p, work + idx * block, y, rows, stride, stream, error))
        return false;
      ++idx;
    }
    return true;
  }
  const auto block = std::size_t(rows) * first.rank;
  constexpr float one = 1, zero = 0;
  if (!Projected(
          hipblasSgemmStridedBatched(
              blas, HIPBLAS_OP_T, HIPBLAS_OP_N, first.rank, rows, first.in,
              &one, first.a, first.in, first.rank * first.in, x, first.in, 0,
              &zero, work, first.rank, block, count) == HIPBLAS_STATUS_SUCCESS,
          error))
    return false;
  for (const auto& [p, y, stride] : outputs) {
    if (!Projected(UpBlas(p, work, y, stride, rows, true, blas), error))
      return false;
    work += block;
  }
  return true;
}

bool LoopAdapter::Before(unsigned layer, float* res, float* anchor, float* prev,
                         int rows, float* work, hipblasHandle_t blas,
                         hipStream_t stream, std::string* error) const {
  if (layer == 16) {
    const auto status =
        hipMemcpyAsync(anchor, res, std::size_t(rows) * kWidth * sizeof(float),
                       hipMemcpyDeviceToDevice, stream);
    if (status != hipSuccess) {
      if (error)
        *error = hipGetErrorString(status);
      return false;
    }
    return true;
  }
  if (layer == 32 &&
      !MixEntry(entry, res, anchor, prev, rows, work, blas, stream, error))
    return false;
  return layer < 32 || layer >= 48 ||
         MixCore(mixers[layer - 32], res, prev, rows, work, blas, stream,
                 error);
}

namespace {

struct LoopQ8_1Block {
  __half2 ds;
  std::int8_t qs[32];
};
static_assert(sizeof(LoopQ8_1Block) == 36);

template<int kTokens>
__launch_bounds__(64) __global__
    void LoopUpSwigluQ8_1Kernel(const float* __restrict__ b_gate_t,
                                const float* __restrict__ b_up_t,
                                const float* __restrict__ low,
                                float* __restrict__ gate,
                                const float* __restrict__ up,
                                void* __restrict__ out_q8, int out_dim,
                                int q8_cols, int rows) {
  constexpr int kThreads = 64;
  const int m = blockIdx.x * kThreads + threadIdx.x;
  const int lane = threadIdx.x & 31;
  __shared__ float s_low[2][kTokens][16];
  for (int idx = threadIdx.x; idx < 2 * kTokens * 16; idx += kThreads) {
    const int p = idx / (kTokens * 16);
    const int rem = idx - p * (kTokens * 16);
    const int t = rem >> 4;
    const int r = rem & 15;
    s_low[p][t][r] = low[(p * rows + t) * 16 + r];
  }
  __syncthreads();

  if (m >= q8_cols)
    return;

  auto* blocks = static_cast<LoopQ8_1Block*>(out_q8);
  const bool in_bounds = m < out_dim;
  float ag[kTokens];
  float au[kTokens];
#pragma unroll
  for (int t = 0; t < kTokens; ++t) {
    ag[t] = 0.0F;
    au[t] = 0.0F;
  }
  if (in_bounds) {
#pragma unroll
    for (int r = 0; r < 16; ++r) {
      const std::size_t off = std::size_t(r) * std::size_t(out_dim) + m;
      const float wg = b_gate_t[off];
      const float wu = b_up_t[off];
#pragma unroll
      for (int t = 0; t < kTokens; ++t) {
        ag[t] += wg * s_low[0][t][r];
        au[t] += wu * s_low[1][t][r];
      }
    }
  }
#pragma unroll
  for (int t = 0; t < kTokens; ++t) {
    float v = 0.0F;
    if (in_bounds) {
      const std::size_t idx = std::size_t(t) * std::size_t(out_dim) + m;
      const float g = gate[idx] + ag[t];
      const float u = up[idx] + au[t];
      v = (g * __fdividef(1.0F, 1.0F + __expf(-g))) * u;
      gate[idx] = v;
    }
    float amax = fabsf(v);
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
      amax = fmaxf(amax, __shfl_xor(amax, offset, 32));
    const float d = amax / 127.0F;
    const std::int8_t q =
        amax == 0.0F ? static_cast<std::int8_t>(0)
                     : static_cast<std::int8_t>(roundf(__fdividef(v, d)));
    int sumq = q;
    sumq += __shfl_xor(sumq, 16, 32);
    sumq += __shfl_xor(sumq, 8, 32);
    sumq += __shfl_xor(sumq, 4, 32);
    sumq += __shfl_xor(sumq, 2, 32);
    sumq += __shfl_xor(sumq, 1, 32);
    const std::size_t blk =
        (std::size_t(t) * std::size_t(q8_cols) + std::size_t(m)) >> 5;
    blocks[blk].qs[lane] = q;
    if (lane == 0)
      blocks[blk].ds = make_half2(d, d * static_cast<float>(sumq));
  }
}

}  // namespace

bool LoopAddGatedSwigluQ8_1(const LoopPair& gate_pair, const LoopPair& up_pair,
                            const float* x, float* gate_out,
                            const float* up_out, void* out_q8, int q8_cols,
                            int rows, float* work, hipStream_t stream,
                            std::string* error) {
  if (rows <= 0 || rows > 8 || gate_pair.rank != 16 || up_pair.rank != 16 ||
      gate_pair.in != up_pair.in || gate_pair.out != up_pair.out ||
      (gate_pair.in % 128) != 0 || (gate_pair.out % 32) != 0 ||
      q8_cols < gate_pair.out || (q8_cols % 64) != 0 || out_q8 == nullptr) {
    if (error)
      *error = "invalid LoopAddGatedSwigluQ8_1 shape";
    return false;
  }
  LaunchLoopDownSmall<128>(gate_pair.a, x, work, rows, 32, gate_pair.in, 16,
                           stream);
  const dim3 grid(q8_cols / 64);
  auto launch = [&]<int kTokens>() {
    hipLaunchKernelGGL(LoopUpSwigluQ8_1Kernel<kTokens>, grid, dim3(64), 0,
                       stream, gate_pair.b, up_pair.b, work, gate_out, up_out,
                       out_q8, gate_pair.out, q8_cols, rows);
  };
  switch (rows) {
    case 1:
      launch.template operator()<1>();
      break;
    case 2:
      launch.template operator()<2>();
      break;
    case 3:
      launch.template operator()<3>();
      break;
    case 4:
      launch.template operator()<4>();
      break;
    case 5:
      launch.template operator()<5>();
      break;
    case 6:
      launch.template operator()<6>();
      break;
    case 7:
      launch.template operator()<7>();
      break;
    default:
      launch.template operator()<8>();
      break;
  }
  return CheckLaunch(error);
}

}  // namespace gufo::models::qwen38_flash_next::rocm
