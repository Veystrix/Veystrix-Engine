#include "cuda/kernels/kernels.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cfloat>
#include <cmath>

namespace veystrix::engine::cuda::kernels {

namespace {

template <typename T>
__device__ __forceinline__ float to_f32(T v);
template <> __device__ __forceinline__ float to_f32<__half>(__half v) { return __half2float(v); }
template <> __device__ __forceinline__ float to_f32<__nv_bfloat16>(__nv_bfloat16 v) { return __bfloat162float(v); }

template <typename T>
__device__ __forceinline__ T from_f32(float v);
template <> __device__ __forceinline__ __half from_f32<__half>(float v) { return __float2half_rn(v); }
template <> __device__ __forceinline__ __nv_bfloat16 from_f32<__nv_bfloat16>(float v) { return __float2bfloat16_rn(v); }

// Inkling 2 Mini relative-position bias + zero-value sink attention:
//   score(i, j, h) = q_i . k_j * scale + rel_logits[h, i, i - j] for 0 <= i - j < rel_max
//   sink contributes exp(sink[h, i]) to softmax denominator with zero value.
// Multi-warp FlashDecoding online softmax with Q and output accumulators held in registers
// (kNumWarps warps split kv_len and merge in shared memory; supports head_dim <= 256, with safe fallback above 256).
template <typename T, int kNumWarps>
__global__ void rel_sink_attn_kernel(const T* __restrict__ q,
                                     const T* __restrict__ k_cache,
                                     const T* __restrict__ v_cache,
                                     const float* __restrict__ rel_logits,
                                     const float* __restrict__ sink,
                                     T* __restrict__ out,
                                     int num_q_heads, int num_kv_heads,
                                     int head_dim, int q_len, int kv_len,
                                     int rel_max, float scale, int sliding_window,
                                     bool causal) {
  const int qi = blockIdx.x;
  const int h = blockIdx.y;
  if (qi >= q_len || h >= num_q_heads) return;

  const int gqa = num_q_heads / num_kv_heads;
  const int kvh = h / gqa;
  const int q_global_pos = (kv_len - q_len) + qi;
  const int j_end = causal ? q_global_pos : (kv_len - 1);
  const int j_start = (sliding_window > 0 && j_end - sliding_window + 1 > 0)
                          ? (j_end - sliding_window + 1)
                          : 0;

  const T* q_vec = q + (static_cast<size_t>(qi) * num_q_heads + h) * head_dim;
  T* o_vec = out + (static_cast<size_t>(qi) * num_q_heads + h) * head_dim;
  const float* rel_row =
      rel_logits ? (rel_logits + (static_cast<size_t>(h) * q_len + qi) * rel_max) : nullptr;
  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;

  // Fast single-pass register path for head_dim <= 256 (covers 64, 128, 256).
  if (head_dim <= 256) {
    constexpr int kMaxRegs = 8;
    float q_reg[kMaxRegs];
    float acc[kMaxRegs];
    const int n_regs = (head_dim + 31) / 32;
    #pragma unroll
    for (int r = 0; r < kMaxRegs; ++r) {
      int d = lane + r * 32;
      q_reg[r] = (d < head_dim) ? to_f32(q_vec[d]) : 0.0f;
      acc[r] = 0.0f;
    }

    float max_score = (wid == 0 && sink) ? sink[static_cast<size_t>(h) * q_len + qi] : -FLT_MAX;
    float sum_exp = (wid == 0 && sink) ? 1.0f : 0.0f;

    for (int j = j_start + wid; j <= j_end; j += kNumWarps) {
      const size_t kv_off = (static_cast<size_t>(j) * num_kv_heads + kvh) * head_dim;
      const T* k_vec = k_cache + kv_off;
      const T* v_vec = v_cache + kv_off;

      float dot = 0.0f;
      #pragma unroll
      for (int r = 0; r < kMaxRegs; ++r) {
        if (r < n_regs) {
          int d = lane + r * 32;
          if (d < head_dim) {
            dot += q_reg[r] * to_f32(k_vec[d]);
          }
        }
      }
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
      }

      float s = dot * scale;
      int rel_dist = q_global_pos - j;
      if (rel_row && rel_dist >= 0 && rel_dist < rel_max) {
        s += rel_row[rel_dist];
      }

      if (s > max_score) {
        float rescale = (sum_exp > 0.0f) ? expf(max_score - s) : 0.0f;
        #pragma unroll
        for (int r = 0; r < kMaxRegs; ++r) {
          if (r < n_regs) {
            int d = lane + r * 32;
            if (d < head_dim) {
              acc[r] = acc[r] * rescale + to_f32(v_vec[d]);
            }
          }
        }
        sum_exp = sum_exp * rescale + 1.0f;
        max_score = s;
      } else {
        float p = expf(s - max_score);
        #pragma unroll
        for (int r = 0; r < kMaxRegs; ++r) {
          if (r < n_regs) {
            int d = lane + r * 32;
            if (d < head_dim) {
              acc[r] += p * to_f32(v_vec[d]);
            }
          }
        }
        sum_exp += p;
      }
    }

    if constexpr (kNumWarps == 1) {
      const float inv_sum = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;
      #pragma unroll
      for (int r = 0; r < kMaxRegs; ++r) {
        if (r < n_regs) {
          int d = lane + r * 32;
          if (d < head_dim) {
            o_vec[d] = from_f32<T>(acc[r] * inv_sum);
          }
        }
      }
    } else {
      __shared__ float smem_max[kNumWarps];
      __shared__ float smem_sum[kNumWarps];
      __shared__ float smem_acc[kNumWarps][256];
      if (lane == 0) {
        smem_max[wid] = max_score;
        smem_sum[wid] = sum_exp;
      }
      #pragma unroll
      for (int r = 0; r < kMaxRegs; ++r) {
        if (r < n_regs) {
          int d = lane + r * 32;
          if (d < head_dim) {
            smem_acc[wid][d] = acc[r];
          }
        }
      }
      __syncthreads();

      if (wid == 0) {
        float g_max = -FLT_MAX;
        #pragma unroll
        for (int w = 0; w < kNumWarps; ++w) {
          if (smem_sum[w] > 0.0f && smem_max[w] > g_max) {
            g_max = smem_max[w];
          }
        }
        float w_scale[kNumWarps];
        float g_sum = 0.0f;
        #pragma unroll
        for (int w = 0; w < kNumWarps; ++w) {
          if (smem_sum[w] > 0.0f) {
            float sc = expf(smem_max[w] - g_max);
            w_scale[w] = sc;
            g_sum += smem_sum[w] * sc;
          } else {
            w_scale[w] = 0.0f;
          }
        }
        const float inv_sum = (g_sum > 0.0f) ? (1.0f / g_sum) : 0.0f;
        #pragma unroll
        for (int r = 0; r < kMaxRegs; ++r) {
          if (r < n_regs) {
            int d = lane + r * 32;
            if (d < head_dim) {
              float total = 0.0f;
              #pragma unroll
              for (int w = 0; w < kNumWarps; ++w) {
                total += smem_acc[w][d] * w_scale[w];
              }
              o_vec[d] = from_f32<T>(total * inv_sum);
            }
          }
        }
      }
    }
    return;
  }

  // Generic fallback for head_dim > 256 (always launched with kNumWarps == 1).
  float max_score = sink ? sink[static_cast<size_t>(h) * q_len + qi] : -FLT_MAX;
  float sum_exp = sink ? 1.0f : 0.0f;
  for (int j = j_start; j <= j_end; ++j) {
    const T* k_vec = k_cache + (static_cast<size_t>(j) * num_kv_heads + kvh) * head_dim;
    float dot = 0.0f;
    for (int d = lane; d < head_dim; d += blockDim.x) {
      dot += to_f32(q_vec[d]) * to_f32(k_vec[d]);
    }
    for (int off = 16; off > 0; off >>= 1) {
      dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
    }
    float s = dot * scale;
    int rel_dist = q_global_pos - j;
    if (rel_row && rel_dist >= 0 && rel_dist < rel_max) {
      s += rel_row[rel_dist];
    }
    if (s > max_score) {
      sum_exp = sum_exp * expf(max_score - s) + 1.0f;
      max_score = s;
    } else {
      sum_exp += expf(s - max_score);
    }
  }
  for (int d = lane; d < head_dim; d += blockDim.x) {
    float acc = 0.0f;
    for (int j = j_start; j <= j_end; ++j) {
      const T* k_vec = k_cache + (static_cast<size_t>(j) * num_kv_heads + kvh) * head_dim;
      const T* v_vec = v_cache + (static_cast<size_t>(j) * num_kv_heads + kvh) * head_dim;
      float dot = 0.0f;
      for (int dd = 0; dd < head_dim; ++dd) {
        dot += to_f32(q_vec[dd]) * to_f32(k_vec[dd]);
      }
      float s = dot * scale;
      int rel_dist = q_global_pos - j;
      if (rel_row && rel_dist >= 0 && rel_dist < rel_max) {
        s += rel_row[rel_dist];
      }
      acc += (expf(s - max_score) / sum_exp) * to_f32(v_vec[d]);
    }
    o_vec[d] = from_f32<T>(acc);
  }
}

// Paged variant of rel_sink_attn_kernel: reads directly from KVStoreCuda page
// pointers (each page holds `page_tokens` contiguous tokens) without k_cat/v_cat copies.
template <typename T, int kNumWarps>
__global__ void rel_sink_attn_paged_kernel(const T* __restrict__ q,
                                           const T* const* __restrict__ k_pages,
                                           const T* const* __restrict__ v_pages,
                                           int page_tokens,
                                           const float* __restrict__ rel_logits,
                                           const float* __restrict__ sink,
                                           T* __restrict__ out,
                                           int num_q_heads, int num_kv_heads,
                                           int head_dim, int q_len, int kv_len,
                                           int rel_max, float scale, int sliding_window,
                                           bool causal) {
  const int qi = blockIdx.x;
  const int h = blockIdx.y;
  if (qi >= q_len || h >= num_q_heads) return;

  const int gqa = num_q_heads / num_kv_heads;
  const int kvh = h / gqa;
  const int q_global_pos = (kv_len - q_len) + qi;
  const int j_end = causal ? q_global_pos : (kv_len - 1);
  const int j_start = (sliding_window > 0 && j_end - sliding_window + 1 > 0)
                          ? (j_end - sliding_window + 1)
                          : 0;

  const T* q_vec = q + (static_cast<size_t>(qi) * num_q_heads + h) * head_dim;
  T* o_vec = out + (static_cast<size_t>(qi) * num_q_heads + h) * head_dim;
  const float* rel_row =
      rel_logits ? (rel_logits + (static_cast<size_t>(h) * q_len + qi) * rel_max) : nullptr;
  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;

  if (head_dim <= 256) {
    constexpr int kMaxRegs = 8;
    float q_reg[kMaxRegs];
    float acc[kMaxRegs];
    const int n_regs = (head_dim + 31) / 32;
    #pragma unroll
    for (int r = 0; r < kMaxRegs; ++r) {
      int d = lane + r * 32;
      q_reg[r] = (d < head_dim) ? to_f32(q_vec[d]) : 0.0f;
      acc[r] = 0.0f;
    }

    float max_score = (wid == 0 && sink) ? sink[static_cast<size_t>(h) * q_len + qi] : -FLT_MAX;
    float sum_exp = (wid == 0 && sink) ? 1.0f : 0.0f;

    for (int j = j_start + wid; j <= j_end; j += kNumWarps) {
      const int pg = j / page_tokens;
      const int off_in_pg = j - pg * page_tokens;
      const size_t kv_off = (static_cast<size_t>(off_in_pg) * num_kv_heads + kvh) * head_dim;
      const T* k_vec = k_pages[pg] + kv_off;
      const T* v_vec = v_pages[pg] + kv_off;

      float dot = 0.0f;
      #pragma unroll
      for (int r = 0; r < kMaxRegs; ++r) {
        if (r < n_regs) {
          int d = lane + r * 32;
          if (d < head_dim) {
            dot += q_reg[r] * to_f32(k_vec[d]);
          }
        }
      }
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
      }

      float s = dot * scale;
      int rel_dist = q_global_pos - j;
      if (rel_row && rel_dist >= 0 && rel_dist < rel_max) {
        s += rel_row[rel_dist];
      }

      if (s > max_score) {
        float rescale = (sum_exp > 0.0f) ? expf(max_score - s) : 0.0f;
        #pragma unroll
        for (int r = 0; r < kMaxRegs; ++r) {
          if (r < n_regs) {
            int d = lane + r * 32;
            if (d < head_dim) {
              acc[r] = acc[r] * rescale + to_f32(v_vec[d]);
            }
          }
        }
        sum_exp = sum_exp * rescale + 1.0f;
        max_score = s;
      } else {
        float p = expf(s - max_score);
        #pragma unroll
        for (int r = 0; r < kMaxRegs; ++r) {
          if (r < n_regs) {
            int d = lane + r * 32;
            if (d < head_dim) {
              acc[r] += p * to_f32(v_vec[d]);
            }
          }
        }
        sum_exp += p;
      }
    }

    if constexpr (kNumWarps == 1) {
      const float inv_sum = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;
      #pragma unroll
      for (int r = 0; r < kMaxRegs; ++r) {
        if (r < n_regs) {
          int d = lane + r * 32;
          if (d < head_dim) {
            o_vec[d] = from_f32<T>(acc[r] * inv_sum);
          }
        }
      }
    } else {
      __shared__ float smem_max[kNumWarps];
      __shared__ float smem_sum[kNumWarps];
      __shared__ float smem_acc[kNumWarps][256];
      if (lane == 0) {
        smem_max[wid] = max_score;
        smem_sum[wid] = sum_exp;
      }
      #pragma unroll
      for (int r = 0; r < kMaxRegs; ++r) {
        if (r < n_regs) {
          int d = lane + r * 32;
          if (d < head_dim) {
            smem_acc[wid][d] = acc[r];
          }
        }
      }
      __syncthreads();

      if (wid == 0) {
        float g_max = -FLT_MAX;
        #pragma unroll
        for (int w = 0; w < kNumWarps; ++w) {
          if (smem_sum[w] > 0.0f && smem_max[w] > g_max) {
            g_max = smem_max[w];
          }
        }
        float w_scale[kNumWarps];
        float g_sum = 0.0f;
        #pragma unroll
        for (int w = 0; w < kNumWarps; ++w) {
          if (smem_sum[w] > 0.0f) {
            float sc = expf(smem_max[w] - g_max);
            w_scale[w] = sc;
            g_sum += smem_sum[w] * sc;
          } else {
            w_scale[w] = 0.0f;
          }
        }
        const float inv_sum = (g_sum > 0.0f) ? (1.0f / g_sum) : 0.0f;
        #pragma unroll
        for (int r = 0; r < kMaxRegs; ++r) {
          if (r < n_regs) {
            int d = lane + r * 32;
            if (d < head_dim) {
              float total = 0.0f;
              #pragma unroll
              for (int w = 0; w < kNumWarps; ++w) {
                total += smem_acc[w][d] * w_scale[w];
              }
              o_vec[d] = from_f32<T>(total * inv_sum);
            }
          }
        }
      }
    }
    return;
  }

  // Generic fallback for head_dim > 256 (always launched with kNumWarps == 1).
  float max_score = sink ? sink[static_cast<size_t>(h) * q_len + qi] : -FLT_MAX;
  float sum_exp = sink ? 1.0f : 0.0f;
  for (int j = j_start; j <= j_end; ++j) {
    const int pg = j / page_tokens;
    const int off_in_pg = j - pg * page_tokens;
    const T* k_vec = k_pages[pg] + (static_cast<size_t>(off_in_pg) * num_kv_heads + kvh) * head_dim;
    float dot = 0.0f;
    for (int d = lane; d < head_dim; d += blockDim.x) {
      dot += to_f32(q_vec[d]) * to_f32(k_vec[d]);
    }
    for (int off = 16; off > 0; off >>= 1) {
      dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
    }
    float s = dot * scale;
    int rel_dist = q_global_pos - j;
    if (rel_row && rel_dist >= 0 && rel_dist < rel_max) {
      s += rel_row[rel_dist];
    }
    if (s > max_score) {
      sum_exp = sum_exp * expf(max_score - s) + 1.0f;
      max_score = s;
    } else {
      sum_exp += expf(s - max_score);
    }
  }
  for (int d = lane; d < head_dim; d += blockDim.x) {
    float acc = 0.0f;
    for (int j = j_start; j <= j_end; ++j) {
      const int pg = j / page_tokens;
      const int off_in_pg = j - pg * page_tokens;
      const size_t kv_off = (static_cast<size_t>(off_in_pg) * num_kv_heads + kvh) * head_dim;
      const T* k_vec = k_pages[pg] + kv_off;
      const T* v_vec = v_pages[pg] + kv_off;
      float dot = 0.0f;
      for (int dd = 0; dd < head_dim; ++dd) {
        dot += to_f32(q_vec[dd]) * to_f32(k_vec[dd]);
      }
      float s = dot * scale;
      int rel_dist = q_global_pos - j;
      if (rel_row && rel_dist >= 0 && rel_dist < rel_max) {
        s += rel_row[rel_dist];
      }
      acc += (expf(s - max_score) / sum_exp) * to_f32(v_vec[d]);
    }
    o_vec[d] = from_f32<T>(acc);
  }
}

// Split-Q shared-memory tiled FlashAttention-2 prefill kernel (paged KV) for head_dim <= 128.
// 8 warps (256 threads) per block handle Br = 16 queries (2 queries/warp), sharing Bc = 32
// K/V vectors loaded cooperatively into 16 KB shared memory -> 16x less HBM traffic.
template <typename T>
__global__ void rel_sink_attn_paged_prefill_tiled_kernel(
    const T* __restrict__ q,
    const T* const* __restrict__ k_pages,
    const T* const* __restrict__ v_pages,
    int page_tokens,
    const float* __restrict__ rel_logits,
    const float* __restrict__ sink,
    T* __restrict__ out,
    int num_q_heads, int num_kv_heads,
    int head_dim, int q_len, int kv_len,
    int rel_max, float scale, int sliding_window,
    bool causal) {
  constexpr int kNumWarps = 8;
  constexpr int kQPerWarp = 2;
  constexpr int kBr = kNumWarps * kQPerWarp;  // 16 queries per block
  constexpr int kBc = 32;                     // 32 KV tokens per tile
  constexpr int kMaxRegs = 4;                 // head_dim <= 128 (32 * 4 = 128)

  const int q_block = blockIdx.x * kBr;
  const int h = blockIdx.y;
  if (q_block >= q_len || h >= num_q_heads) return;

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wid = tid >> 5;
  const int gqa = num_q_heads / num_kv_heads;
  const int kvh = h / gqa;
  const int n_regs = (head_dim + 31) / 32;

  const int qi[kQPerWarp] = {q_block + wid * 2, q_block + wid * 2 + 1};
  const bool valid_q[kQPerWarp] = {qi[0] < q_len, qi[1] < q_len};
  int q_pos[kQPerWarp];
  int q_j_start[kQPerWarp];
  int q_j_end[kQPerWarp];
  const float* rel_row[kQPerWarp];

  float q_reg[kQPerWarp][kMaxRegs];
  float acc[kQPerWarp][kMaxRegs];
  float max_score[kQPerWarp];
  float sum_exp[kQPerWarp];

  #pragma unroll
  for (int u = 0; u < kQPerWarp; ++u) {
    if (valid_q[u]) {
      q_pos[u] = (kv_len - q_len) + qi[u];
      q_j_end[u] = causal ? q_pos[u] : (kv_len - 1);
      q_j_start[u] = (sliding_window > 0 && q_j_end[u] - sliding_window + 1 > 0)
                         ? (q_j_end[u] - sliding_window + 1)
                         : 0;
      rel_row[u] = rel_logits ? (rel_logits + (static_cast<size_t>(h) * q_len + qi[u]) * rel_max) : nullptr;
      const T* q_vec = q + (static_cast<size_t>(qi[u]) * num_q_heads + h) * head_dim;
      #pragma unroll
      for (int r = 0; r < kMaxRegs; ++r) {
        int d = lane + r * 32;
        q_reg[u][r] = (d < head_dim) ? to_f32(q_vec[d]) : 0.0f;
        acc[u][r] = 0.0f;
      }
      max_score[u] = sink ? sink[static_cast<size_t>(h) * q_len + qi[u]] : -FLT_MAX;
      sum_exp[u] = sink ? 1.0f : 0.0f;
    } else {
      q_pos[u] = 0;
      q_j_start[u] = 0;
      q_j_end[u] = -1;
      rel_row[u] = nullptr;
      #pragma unroll
      for (int r = 0; r < kMaxRegs; ++r) {
        q_reg[u][r] = 0.0f;
        acc[u][r] = 0.0f;
      }
      max_score[u] = -FLT_MAX;
      sum_exp[u] = 0.0f;
    }
  }

  // Block-wide KV range across all 16 queries in this block
  const int first_q_pos = (kv_len - q_len) + q_block;
  const int last_qi = (q_block + kBr - 1 < q_len) ? (q_block + kBr - 1) : (q_len - 1);
  const int last_q_pos = (kv_len - q_len) + last_qi;
  const int blk_j_end = causal ? last_q_pos : (kv_len - 1);
  const int blk_j_start = (sliding_window > 0 && first_q_pos - sliding_window + 1 > 0)
                              ? (first_q_pos - sliding_window + 1)
                              : 0;

  __shared__ T smem_k[kBc][128];
  __shared__ T smem_v[kBc][128];

  const int load_c = tid >> 3;     // [0..31] KV slot in tile
  const int load_seg = tid & 7;    // [0..7] 8 threads per KV vector

  for (int j_base = blk_j_start; j_base <= blk_j_end; j_base += kBc) {
    const int tile_len = ((blk_j_end - j_base + 1) < kBc) ? (blk_j_end - j_base + 1) : kBc;

    // Cooperative coalesced load of K/V tile into shared memory
    if (load_c < tile_len) {
      const int j = j_base + load_c;
      const int pg = j / page_tokens;
      const int off_in_pg = j - pg * page_tokens;
      const size_t kv_off = (static_cast<size_t>(off_in_pg) * num_kv_heads + kvh) * head_dim;
      const T* k_vec = k_pages[pg] + kv_off;
      const T* v_vec = v_pages[pg] + kv_off;
      if (head_dim == 128) {
        // 8 threads x 2 uint4 (16 elems) = 128 elems/row
        const uint4* k4 = reinterpret_cast<const uint4*>(k_vec);
        const uint4* v4 = reinterpret_cast<const uint4*>(v_vec);
        uint4* sk4 = reinterpret_cast<uint4*>(smem_k[load_c]);
        uint4* sv4 = reinterpret_cast<uint4*>(smem_v[load_c]);
        sk4[load_seg] = k4[load_seg];
        sk4[load_seg + 8] = k4[load_seg + 8];
        sv4[load_seg] = v4[load_seg];
        sv4[load_seg + 8] = v4[load_seg + 8];
      } else {
        for (int d = load_seg; d < head_dim; d += 8) {
          smem_k[load_c][d] = k_vec[d];
          smem_v[load_c][d] = v_vec[d];
        }
      }
    }
    __syncthreads();

    // Each warp processes all `tile_len` keys for its 2 queries from shared memory
    for (int c = 0; c < tile_len; ++c) {
      const int j = j_base + c;
      float k_reg[kMaxRegs];
      float v_reg[kMaxRegs];
      #pragma unroll
      for (int r = 0; r < kMaxRegs; ++r) {
        int d = lane + r * 32;
        k_reg[r] = (d < head_dim) ? to_f32(smem_k[c][d]) : 0.0f;
        v_reg[r] = (d < head_dim) ? to_f32(smem_v[c][d]) : 0.0f;
      }

      #pragma unroll
      for (int u = 0; u < kQPerWarp; ++u) {
        if (!valid_q[u] || j < q_j_start[u] || j > q_j_end[u]) continue;
        float dot = 0.0f;
        #pragma unroll
        for (int r = 0; r < kMaxRegs; ++r) {
          if (r < n_regs) dot += q_reg[u][r] * k_reg[r];
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
          dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
        }
        float s = dot * scale;
        int rel_dist = q_pos[u] - j;
        if (rel_row[u] && rel_dist >= 0 && rel_dist < rel_max) {
          s += rel_row[u][rel_dist];
        }
        if (s > max_score[u]) {
          float rescale = (sum_exp[u] > 0.0f) ? __expf(max_score[u] - s) : 0.0f;
          #pragma unroll
          for (int r = 0; r < kMaxRegs; ++r) {
            if (r < n_regs) acc[u][r] = acc[u][r] * rescale + v_reg[r];
          }
          sum_exp[u] = sum_exp[u] * rescale + 1.0f;
          max_score[u] = s;
        } else {
          float p = __expf(s - max_score[u]);
          #pragma unroll
          for (int r = 0; r < kMaxRegs; ++r) {
            if (r < n_regs) acc[u][r] += p * v_reg[r];
          }
          sum_exp[u] += p;
        }
      }
    }
    __syncthreads();
  }

  #pragma unroll
  for (int u = 0; u < kQPerWarp; ++u) {
    if (!valid_q[u]) continue;
    T* o_vec = out + (static_cast<size_t>(qi[u]) * num_q_heads + h) * head_dim;
    const float inv_sum = (sum_exp[u] > 0.0f) ? (1.0f / sum_exp[u]) : 0.0f;
    #pragma unroll
    for (int r = 0; r < kMaxRegs; ++r) {
      if (r < n_regs) {
        int d = lane + r * 32;
        if (d < head_dim) {
          o_vec[d] = from_f32<T>(acc[u][r] * inv_sum);
        }
      }
    }
  }
}

__device__ __forceinline__ float unpack_nbits(const uint8_t* packed, int idx, int bits) {
  int bit_pos = idx * bits;
  int byte_idx = bit_pos >> 3;
  int bit_off = bit_pos & 7;
  uint32_t word = packed[byte_idx];
  if (bit_off + bits > 8) {
    word |= static_cast<uint32_t>(packed[byte_idx + 1]) << 8;
  }
  uint32_t mask = (1u << bits) - 1u;
  return static_cast<float>((word >> bit_off) & mask);
}

// Asymmetric quantized KV decode attention (k4v2 / k3v2 / int2).
template <typename T>
__global__ void quant_kv_attn_decode_kernel(
    const T* __restrict__ q,
    const uint8_t* __restrict__ k_packed, const float* __restrict__ k_scales, const float* __restrict__ k_zeros,
    const uint8_t* __restrict__ v_packed, const float* __restrict__ v_scales, const float* __restrict__ v_zeros,
    T* __restrict__ out,
    int num_q_heads, int num_kv_heads, int head_dim,
    int kv_len, int k_bits, int v_bits, float scale) {
  const int h = blockIdx.x;
  if (h >= num_q_heads) return;

  const int gqa = num_q_heads / num_kv_heads;
  const int kvh = h / gqa;
  const T* q_vec = q + static_cast<size_t>(h) * head_dim;

  float max_s = -FLT_MAX;
  float sum_exp = 0.0f;

  for (int j = 0; j < kv_len; ++j) {
    int sb_idx = j * num_kv_heads + kvh;
    float ks = k_scales[sb_idx];
    float kz = k_zeros[sb_idx];
    int k_elem_base = sb_idx * head_dim;

    float dot = 0.0f;
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
      float kv = unpack_nbits(k_packed, k_elem_base + d, k_bits) * ks + kz;
      dot += to_f32(q_vec[d]) * kv;
    }
    for (int off = 16; off > 0; off >>= 1) {
      dot += __shfl_down_sync(0xFFFFFFFFu, dot, off);
    }
    dot = __shfl_sync(0xFFFFFFFFu, dot, 0) * scale;
    if (dot > max_s) {
      sum_exp = sum_exp * expf(max_s - dot) + 1.0f;
      max_s = dot;
    } else {
      sum_exp += expf(dot - max_s);
    }
  }

  T* o_vec = out + static_cast<size_t>(h) * head_dim;
  for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
    float acc = 0.0f;
    for (int j = 0; j < kv_len; ++j) {
      int sb_idx = j * num_kv_heads + kvh;
      float ks = k_scales[sb_idx];
      float kz = k_zeros[sb_idx];
      float vs = v_scales[sb_idx];
      float vz = v_zeros[sb_idx];
      int elem_base = sb_idx * head_dim;

      float dot = 0.0f;
      for (int dd = 0; dd < head_dim; ++dd) {
        float kv = unpack_nbits(k_packed, elem_base + dd, k_bits) * ks + kz;
        dot += to_f32(q_vec[dd]) * kv;
      }
      float p = expf(dot * scale - max_s) / sum_exp;
      float vv = unpack_nbits(v_packed, elem_base + d, v_bits) * vs + vz;
      acc += p * vv;
    }
    o_vec[d] = from_f32<T>(acc);
  }
}

}  // namespace

void launch_rel_sink_attn(const void* q, const void* k_cache, const void* v_cache,
                          const void* rel_logits, const void* sink, void* out,
                          int num_q_heads, int num_kv_heads, int head_dim,
                          int q_len, int kv_len, int rel_max, float scale,
                          bool is_bf16, cudaStream_t stream, int sliding_window,
                          bool causal) {
  if (q_len <= 0 || kv_len <= 0) return;
  dim3 grid(q_len, num_q_heads);
  const bool use_multiwarp = (head_dim <= 256 && kv_len > 32);
  if (use_multiwarp) {
    constexpr int kW = 8;
    if (is_bf16) {
      rel_sink_attn_kernel<__nv_bfloat16, kW><<<grid, kW * 32, 0, stream>>>(
          static_cast<const __nv_bfloat16*>(q),
          static_cast<const __nv_bfloat16*>(k_cache),
          static_cast<const __nv_bfloat16*>(v_cache),
          static_cast<const float*>(rel_logits),
          static_cast<const float*>(sink),
          static_cast<__nv_bfloat16*>(out),
          num_q_heads, num_kv_heads, head_dim, q_len, kv_len, rel_max, scale, sliding_window,
          causal);
    } else {
      rel_sink_attn_kernel<__half, kW><<<grid, kW * 32, 0, stream>>>(
          static_cast<const __half*>(q),
          static_cast<const __half*>(k_cache),
          static_cast<const __half*>(v_cache),
          static_cast<const float*>(rel_logits),
          static_cast<const float*>(sink),
          static_cast<__half*>(out),
          num_q_heads, num_kv_heads, head_dim, q_len, kv_len, rel_max, scale, sliding_window,
          causal);
    }
  } else {
    if (is_bf16) {
      rel_sink_attn_kernel<__nv_bfloat16, 1><<<grid, 32, 0, stream>>>(
          static_cast<const __nv_bfloat16*>(q),
          static_cast<const __nv_bfloat16*>(k_cache),
          static_cast<const __nv_bfloat16*>(v_cache),
          static_cast<const float*>(rel_logits),
          static_cast<const float*>(sink),
          static_cast<__nv_bfloat16*>(out),
          num_q_heads, num_kv_heads, head_dim, q_len, kv_len, rel_max, scale, sliding_window,
          causal);
    } else {
      rel_sink_attn_kernel<__half, 1><<<grid, 32, 0, stream>>>(
          static_cast<const __half*>(q),
          static_cast<const __half*>(k_cache),
          static_cast<const __half*>(v_cache),
          static_cast<const float*>(rel_logits),
          static_cast<const float*>(sink),
          static_cast<__half*>(out),
          num_q_heads, num_kv_heads, head_dim, q_len, kv_len, rel_max, scale, sliding_window,
          causal);
    }
  }
}

void launch_rel_sink_attn_paged(const void* q,
                                const void* const* k_pages, const void* const* v_pages,
                                int page_tokens,
                                const void* rel_logits, const void* sink, void* out,
                                int num_q_heads, int num_kv_heads, int head_dim,
                                int q_len, int kv_len, int rel_max, float scale,
                                bool is_bf16, cudaStream_t stream, int sliding_window,
                                bool causal) {
  if (q_len <= 0 || kv_len <= 0 || page_tokens <= 0) return;
  // Split-Q shared-memory tiled FlashAttention-2 prefill (16 queries/block sharing 32-key tiles)
  if (q_len >= 16 && head_dim <= 128) {
    dim3 grid((q_len + 15) / 16, num_q_heads);
    if (is_bf16) {
      rel_sink_attn_paged_prefill_tiled_kernel<__nv_bfloat16><<<grid, 256, 0, stream>>>(
          static_cast<const __nv_bfloat16*>(q),
          reinterpret_cast<const __nv_bfloat16* const*>(k_pages),
          reinterpret_cast<const __nv_bfloat16* const*>(v_pages),
          page_tokens,
          static_cast<const float*>(rel_logits),
          static_cast<const float*>(sink),
          static_cast<__nv_bfloat16*>(out),
          num_q_heads, num_kv_heads, head_dim, q_len, kv_len, rel_max, scale, sliding_window,
          causal);
    } else {
      rel_sink_attn_paged_prefill_tiled_kernel<__half><<<grid, 256, 0, stream>>>(
          static_cast<const __half*>(q),
          reinterpret_cast<const __half* const*>(k_pages),
          reinterpret_cast<const __half* const*>(v_pages),
          page_tokens,
          static_cast<const float*>(rel_logits),
          static_cast<const float*>(sink),
          static_cast<__half*>(out),
          num_q_heads, num_kv_heads, head_dim, q_len, kv_len, rel_max, scale, sliding_window,
          causal);
    }
    return;
  }
  dim3 grid(q_len, num_q_heads);
  const bool use_multiwarp = (head_dim <= 256 && kv_len > 32);
  if (use_multiwarp) {
    constexpr int kW = 8;
    if (is_bf16) {
      rel_sink_attn_paged_kernel<__nv_bfloat16, kW><<<grid, kW * 32, 0, stream>>>(
          static_cast<const __nv_bfloat16*>(q),
          reinterpret_cast<const __nv_bfloat16* const*>(k_pages),
          reinterpret_cast<const __nv_bfloat16* const*>(v_pages),
          page_tokens,
          static_cast<const float*>(rel_logits),
          static_cast<const float*>(sink),
          static_cast<__nv_bfloat16*>(out),
          num_q_heads, num_kv_heads, head_dim, q_len, kv_len, rel_max, scale, sliding_window,
          causal);
    } else {
      rel_sink_attn_paged_kernel<__half, kW><<<grid, kW * 32, 0, stream>>>(
          static_cast<const __half*>(q),
          reinterpret_cast<const __half* const*>(k_pages),
          reinterpret_cast<const __half* const*>(v_pages),
          page_tokens,
          static_cast<const float*>(rel_logits),
          static_cast<const float*>(sink),
          static_cast<__half*>(out),
          num_q_heads, num_kv_heads, head_dim, q_len, kv_len, rel_max, scale, sliding_window,
          causal);
    }
  } else {
    if (is_bf16) {
      rel_sink_attn_paged_kernel<__nv_bfloat16, 1><<<grid, 32, 0, stream>>>(
          static_cast<const __nv_bfloat16*>(q),
          reinterpret_cast<const __nv_bfloat16* const*>(k_pages),
          reinterpret_cast<const __nv_bfloat16* const*>(v_pages),
          page_tokens,
          static_cast<const float*>(rel_logits),
          static_cast<const float*>(sink),
          static_cast<__nv_bfloat16*>(out),
          num_q_heads, num_kv_heads, head_dim, q_len, kv_len, rel_max, scale, sliding_window,
          causal);
    } else {
      rel_sink_attn_paged_kernel<__half, 1><<<grid, 32, 0, stream>>>(
          static_cast<const __half*>(q),
          reinterpret_cast<const __half* const*>(k_pages),
          reinterpret_cast<const __half* const*>(v_pages),
          page_tokens,
          static_cast<const float*>(rel_logits),
          static_cast<const float*>(sink),
          static_cast<__half*>(out),
          num_q_heads, num_kv_heads, head_dim, q_len, kv_len, rel_max, scale, sliding_window,
          causal);
    }
  }
}

void launch_quant_kv_attn_decode(const void* q, const void* k_packed, const void* k_scales,
                                  const void* k_zeros, const void* v_packed, const void* v_scales,
                                  const void* v_zeros, void* out,
                                  int num_q_heads, int num_kv_heads, int head_dim,
                                  int kv_len, int k_bits, int v_bits, float scale,
                                  bool is_bf16, cudaStream_t stream) {
  if (kv_len <= 0) return;
  int threads = 32;
  if (is_bf16) {
    quant_kv_attn_decode_kernel<<<num_q_heads, threads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(q),
        static_cast<const uint8_t*>(k_packed), static_cast<const float*>(k_scales), static_cast<const float*>(k_zeros),
        static_cast<const uint8_t*>(v_packed), static_cast<const float*>(v_scales), static_cast<const float*>(v_zeros),
        static_cast<__nv_bfloat16*>(out),
        num_q_heads, num_kv_heads, head_dim, kv_len, k_bits, v_bits, scale);
  } else {
    quant_kv_attn_decode_kernel<<<num_q_heads, threads, 0, stream>>>(
        static_cast<const __half*>(q),
        static_cast<const uint8_t*>(k_packed), static_cast<const float*>(k_scales), static_cast<const float*>(k_zeros),
        static_cast<const uint8_t*>(v_packed), static_cast<const float*>(v_scales), static_cast<const float*>(v_zeros),
        static_cast<__half*>(out),
        num_q_heads, num_kv_heads, head_dim, kv_len, k_bits, v_bits, scale);
  }
}

}  // namespace veystrix::engine::cuda::kernels
