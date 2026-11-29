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

__device__ __forceinline__ float warp_reduce_sum(float val) {
  for (int off = 16; off > 0; off >>= 1) {
    val += __shfl_down_sync(0xFFFFFFFFu, val, off);
  }
  return val;
}

// 4-tap causal depthwise short conv: conv_state is [3, hidden_dim]
template <typename T>
__global__ void short_conv4_kernel(const T* __restrict__ x,
                                   const T* __restrict__ w,
                                   const T* __restrict__ bias,
                                   T* __restrict__ conv_state,
                                   T* __restrict__ out,
                                   int seq_len, int hidden_dim) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= hidden_dim) return;

  float s0 = to_f32(conv_state[0 * hidden_dim + c]);
  float s1 = to_f32(conv_state[1 * hidden_dim + c]);
  float s2 = to_f32(conv_state[2 * hidden_dim + c]);

  float w0 = to_f32(w[c * 4 + 0]);
  float w1 = to_f32(w[c * 4 + 1]);
  float w2 = to_f32(w[c * 4 + 2]);
  float w3 = to_f32(w[c * 4 + 3]);
  float b = bias ? to_f32(bias[c]) : 0.0f;

  for (int t = 0; t < seq_len; ++t) {
    float xt = to_f32(x[static_cast<size_t>(t) * hidden_dim + c]);
    float yt = s0 * w0 + s1 * w1 + s2 * w2 + xt * w3 + b;
    out[static_cast<size_t>(t) * hidden_dim + c] = from_f32<T>(yt);
    s0 = s1;
    s1 = s2;
    s2 = xt;
  }

  conv_state[0 * hidden_dim + c] = from_f32<T>(s0);
  conv_state[1 * hidden_dim + c] = from_f32<T>(s1);
  conv_state[2 * hidden_dim + c] = from_f32<T>(s2);
}

// Inkling 2 full-attention K/V dynamic 4-tap short conv:
//   y[t, h, d] = (x[t] + sum_{lag=0..3} (static_w[lag, c] + dyn_w[t, h, lag]) * x[t - lag]) / 3.0
// static_w_f32 is [4, dk] (lag 0..3), conv_state is [3, dk] (s0=t-3, s1=t-2, s2=t-1).
template <typename T>
__global__ void dynamic_short_conv4_kernel(const T* __restrict__ x,
                                           const float* __restrict__ static_w,
                                           const T* __restrict__ dyn_w,
                                           T* __restrict__ conv_state,
                                           T* __restrict__ out,
                                           int seq_len, int kv_heads, int head_dim) {
  const int dk = kv_heads * head_dim;
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= dk) return;

  const int h = c / head_dim;
  float s0 = to_f32(conv_state[0 * dk + c]);  // lag 3
  float s1 = to_f32(conv_state[1 * dk + c]);  // lag 2
  float s2 = to_f32(conv_state[2 * dk + c]);  // lag 1

  const float sw0 = static_w[0 * dk + c];
  const float sw1 = static_w[1 * dk + c];
  const float sw2 = static_w[2 * dk + c];
  const float sw3 = static_w[3 * dk + c];
  constexpr float inv_norm = 1.0f / 3.0f;  // 1 / sqrt(2 * 4 + 1)

  for (int t = 0; t < seq_len; ++t) {
    float xt = to_f32(x[static_cast<size_t>(t) * dk + c]);
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    if (dyn_w) {
      const T* dp = dyn_w + (static_cast<size_t>(t) * kv_heads + h) * 4;
      d0 = to_f32(dp[0]);
      d1 = to_f32(dp[1]);
      d2 = to_f32(dp[2]);
      d3 = to_f32(dp[3]);
    }
    float acc = xt + (sw0 + d0) * xt + (sw1 + d1) * s2 + (sw2 + d2) * s1 + (sw3 + d3) * s0;
    out[static_cast<size_t>(t) * dk + c] = from_f32<T>(acc * inv_norm);
    s0 = s1;
    s1 = s2;
    s2 = xt;
  }

  conv_state[0 * dk + c] = from_f32<T>(s0);
  conv_state[1 * dk + c] = from_f32<T>(s1);
  conv_state[2 * dk + c] = from_f32<T>(s2);
}

// 2D-parallel 4-tap causal depthwise short conv for prefill (seq_len >= 16):
// All (t, c) are computed in parallel instead of a serial 2767-step loop on 2-9 blocks.
template <typename T>
__global__ void short_conv4_prefill_kernel(const T* __restrict__ x,
                                           const T* __restrict__ w,
                                           const T* __restrict__ bias,
                                           const T* __restrict__ conv_state,
                                           T* __restrict__ out,
                                           int seq_len, int hidden_dim) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  const int t = blockIdx.y;
  if (c >= hidden_dim || t >= seq_len) return;

  const float s0 = to_f32((t >= 3) ? x[static_cast<size_t>(t - 3) * hidden_dim + c]
                                   : conv_state[static_cast<size_t>(t) * hidden_dim + c]);
  const float s1 = to_f32((t >= 2) ? x[static_cast<size_t>(t - 2) * hidden_dim + c]
                                   : conv_state[static_cast<size_t>(t + 1) * hidden_dim + c]);
  const float s2 = to_f32((t >= 1) ? x[static_cast<size_t>(t - 1) * hidden_dim + c]
                                   : conv_state[static_cast<size_t>(2) * hidden_dim + c]);
  const float xt = to_f32(x[static_cast<size_t>(t) * hidden_dim + c]);

  const float w0 = to_f32(w[c * 4 + 0]);
  const float w1 = to_f32(w[c * 4 + 1]);
  const float w2 = to_f32(w[c * 4 + 2]);
  const float w3 = to_f32(w[c * 4 + 3]);
  const float b = bias ? to_f32(bias[c]) : 0.0f;
  out[static_cast<size_t>(t) * hidden_dim + c] = from_f32<T>(s0 * w0 + s1 * w1 + s2 * w2 + xt * w3 + b);
}

template <typename T>
__global__ void dynamic_short_conv4_prefill_kernel(const T* __restrict__ x,
                                                   const float* __restrict__ static_w,
                                                   const T* __restrict__ dyn_w,
                                                   const T* __restrict__ conv_state,
                                                   T* __restrict__ out,
                                                   int seq_len, int kv_heads, int head_dim) {
  const int dk = kv_heads * head_dim;
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  const int t = blockIdx.y;
  if (c >= dk || t >= seq_len) return;

  const int h = c / head_dim;
  const float s0 = to_f32((t >= 3) ? x[static_cast<size_t>(t - 3) * dk + c]
                                   : conv_state[static_cast<size_t>(t) * dk + c]);
  const float s1 = to_f32((t >= 2) ? x[static_cast<size_t>(t - 2) * dk + c]
                                   : conv_state[static_cast<size_t>(t + 1) * dk + c]);
  const float s2 = to_f32((t >= 1) ? x[static_cast<size_t>(t - 1) * dk + c]
                                   : conv_state[static_cast<size_t>(2) * dk + c]);
  const float xt = to_f32(x[static_cast<size_t>(t) * dk + c]);

  float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
  if (dyn_w) {
    const T* dp = dyn_w + (static_cast<size_t>(t) * kv_heads + h) * 4;
    d0 = to_f32(dp[0]);
    d1 = to_f32(dp[1]);
    d2 = to_f32(dp[2]);
    d3 = to_f32(dp[3]);
  }
  const float acc = xt + (static_w[0 * dk + c] + d0) * xt +
                    (static_w[1 * dk + c] + d1) * s2 +
                    (static_w[2 * dk + c] + d2) * s1 +
                    (static_w[3 * dk + c] + d3) * s0;
  out[static_cast<size_t>(t) * dk + c] = from_f32<T>(acc * (1.0f / 3.0f));
}

template <typename T>
__global__ void conv4_state_update_kernel(const T* __restrict__ x, T* __restrict__ conv_state,
                                          int seq_len, int dim) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= dim) return;
  conv_state[0 * dim + c] = x[static_cast<size_t>(seq_len - 3) * dim + c];
  conv_state[1 * dim + c] = x[static_cast<size_t>(seq_len - 2) * dim + c];
  conv_state[2 * dim + c] = x[static_cast<size_t>(seq_len - 1) * dim + c];
}

// Per-vector optional scale ([vec_dim] or [scale_num_heads, vec_dim]) + L2 norm clipping + extra scalar multiplier.
template <typename T>
__global__ void scale_l2_clip_kernel(const T* __restrict__ x,
                                     const float* __restrict__ scale_f32,
                                     T* __restrict__ out,
                                     int num_vecs, int vec_dim,
                                     int scale_num_heads,
                                     float thr, float eps, float extra_mult) {
  const int v = blockIdx.x;
  if (v >= num_vecs) return;
  const T* x_row = x + static_cast<size_t>(v) * vec_dim;
  T* o_row = out + static_cast<size_t>(v) * vec_dim;
  const int head = (scale_num_heads > 1) ? (v % scale_num_heads) : 0;
  const float* s_row = scale_f32 ? (scale_f32 + static_cast<size_t>(head) * vec_dim) : nullptr;

  float ss = 0.0f;
  for (int d = threadIdx.x; d < vec_dim; d += blockDim.x) {
    float val = to_f32(x_row[d]) * (s_row ? s_row[d] : 1.0f);
    ss += val * val;
  }
  ss = warp_reduce_sum(ss);

  __shared__ float shared[32];
  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;
  if (lane == 0) shared[wid] = ss;
  __syncthreads();

  if (wid == 0) {
    float val = (threadIdx.x < (blockDim.x + 31) / 32) ? shared[lane] : 0.0f;
    val = warp_reduce_sum(val);
    if (lane == 0) {
      float norm = sqrtf(val + eps);
      float fac = (thr > 0.0f && norm > thr) ? (thr / norm) : 1.0f;
      shared[0] = fac * extra_mult;
    }
  }
  __syncthreads();

  const float mult = shared[0];
  for (int d = threadIdx.x; d < vec_dim; d += blockDim.x) {
    float val = to_f32(x_row[d]) * (s_row ? s_row[d] : 1.0f) * mult;
    o_row[d] = from_f32<T>(val);
  }
}

template <typename T>
__global__ void gate_mul_sigmoid_kernel(const T* __restrict__ attn_out,
                                        const T* __restrict__ gate,
                                        T* __restrict__ out, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  float a = to_f32(attn_out[i]);
  float g = to_f32(gate[i]);
  out[i] = from_f32<T>(a * (1.0f / (1.0f + expf(-g))));
}

// Block Attention Residuals mix:
//   banks_contig: [num_banks, seq_len, hidden_dim]
//   partial_norm: optional [seq_len, hidden_dim]
//   query_f32: [hidden_dim]
//   out: [seq_len, hidden_dim]
template <typename T>
__global__ void attn_res_mix_kernel(const T* __restrict__ banks_contig,
                                    int num_banks,
                                    const T* __restrict__ partial_norm,
                                    const float* __restrict__ query_f32,
                                    T* __restrict__ out,
                                    int seq_len, int hidden_dim) {
  const int t = blockIdx.x;
  if (t >= seq_len) return;
  const int total = num_banks + (partial_norm ? 1 : 0);
  if (total <= 0) return;

  const float inv_sqrt_h = rsqrtf(static_cast<float>(hidden_dim));
  const size_t bank_stride = static_cast<size_t>(seq_len) * hidden_dim;
  const size_t tok_off = static_cast<size_t>(t) * hidden_dim;

  __shared__ float scores[64];
  __shared__ float warp_tmp[32];
  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;
  const int num_warps = (blockDim.x + 31) / 32;

  for (int b = 0; b < total; ++b) {
    const T* src = (b < num_banks)
                       ? (banks_contig + static_cast<size_t>(b) * bank_stride + tok_off)
                       : (partial_norm + tok_off);
    float dot = 0.0f;
    for (int d = threadIdx.x; d < hidden_dim; d += blockDim.x) {
      dot += to_f32(src[d]) * query_f32[d];
    }
    dot = warp_reduce_sum(dot);
    if (lane == 0) warp_tmp[wid] = dot;
    __syncthreads();
    if (wid == 0) {
      float v = (threadIdx.x < num_warps) ? warp_tmp[lane] : 0.0f;
      v = warp_reduce_sum(v);
      if (lane == 0) scores[b] = v * inv_sqrt_h;
    }
    __syncthreads();
  }

  if (threadIdx.x == 0) {
    float mx = -FLT_MAX;
    for (int b = 0; b < total; ++b) {
      if (scores[b] > mx) mx = scores[b];
    }
    float se = 0.0f;
    for (int b = 0; b < total; ++b) {
      scores[b] = expf(scores[b] - mx);
      se += scores[b];
    }
    float inv_se = (se > 0.0f) ? (1.0f / se) : 0.0f;
    for (int b = 0; b < total; ++b) {
      scores[b] *= inv_se;
    }
  }
  __syncthreads();

  T* o_row = out + tok_off;
  for (int d = threadIdx.x; d < hidden_dim; d += blockDim.x) {
    float acc = 0.0f;
    for (int b = 0; b < total; ++b) {
      const T* src = (b < num_banks)
                         ? (banks_contig + static_cast<size_t>(b) * bank_stride + tok_off)
                         : (partial_norm + tok_off);
      acc += scores[b] * to_f32(src[d]);
    }
    o_row[d] = from_f32<T>(acc);
  }
}

// Loop gate blend: out[t, i] = (1 - tanh(forget)) * x[t, i] + tanh(gain) * msg[t, i]
template <typename T>
__global__ void loop_gate_blend_kernel(const T* __restrict__ x,
                                       const T* __restrict__ msg,
                                       const T* __restrict__ gain_forget_pre,
                                       T* __restrict__ out,
                                       int seq_len, int hidden_dim) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int total = seq_len * hidden_dim;
  if (idx >= total) return;
  const int t = idx / hidden_dim;
  const int i = idx % hidden_dim;
  const size_t gf_base = static_cast<size_t>(t) * (2 * hidden_dim);
  float xv = to_f32(x[idx]);
  float mv = to_f32(msg[idx]);
  float gain = tanhf(to_f32(gain_forget_pre[gf_base + i]));
  float forget = tanhf(to_f32(gain_forget_pre[gf_base + hidden_dim + i]));
  out[idx] = from_f32<T>((1.0f - forget) * xv + gain * mv);
}

template <typename T>
__global__ void logit_softcap_and_mask_kernel(T* __restrict__ logits,
                                              int vocab_size, int unpadded_vocab,
                                              float softcap, float mask_val) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= vocab_size) return;
  if (unpadded_vocab > 0 && i >= unpadded_vocab) {
    logits[i] = from_f32<T>(mask_val);
    return;
  }
  if (softcap > 0.0f) {
    float v = to_f32(logits[i]);
    logits[i] = from_f32<T>(softcap * tanhf(v / softcap));
  }
}

// r: [seq_len, num_q_heads, d_rel], rel_proj_f32: [d_rel, rel_extent]
// rel_logits_f32: [num_q_heads, seq_len, eff_e]
template <typename T>
__global__ void rel_proj_matmul_kernel(const T* __restrict__ r,
                                       const float* __restrict__ rel_proj_f32,
                                       float* __restrict__ rel_logits_f32,
                                       int seq_len, int num_q_heads,
                                       int d_rel, int eff_e, int rel_extent) {
  const int e = blockIdx.x * blockDim.x + threadIdx.x;
  const int t = blockIdx.y;
  const int h = blockIdx.z;
  if (t >= seq_len || h >= num_q_heads) return;

  __shared__ float smem_r[64];
  const T* r_vec = r + (static_cast<size_t>(t) * num_q_heads + h) * d_rel;
  if (d_rel <= 64) {
    if (threadIdx.x < d_rel) {
      smem_r[threadIdx.x] = to_f32(r_vec[threadIdx.x]);
    }
    __syncthreads();
    if (e >= eff_e) return;
    float acc = 0.0f;
    #pragma unroll 8
    for (int d = 0; d < d_rel; ++d) {
      acc += smem_r[d] * rel_proj_f32[static_cast<size_t>(d) * rel_extent + e];
    }
    rel_logits_f32[(static_cast<size_t>(h) * seq_len + t) * eff_e + e] = acc;
    return;
  }

  if (e >= eff_e) return;
  float acc = 0.0f;
  for (int d = 0; d < d_rel; ++d) {
    acc += to_f32(r_vec[d]) * rel_proj_f32[static_cast<size_t>(d) * rel_extent + e];
  }
  rel_logits_f32[(static_cast<size_t>(h) * seq_len + t) * eff_e + e] = acc;
}

template <typename T>
__global__ void extract_slice_2d_kernel(const T* __restrict__ src, T* __restrict__ dst,
                                        int rows, int src_cols, int col_offset, int dst_cols) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int total = rows * dst_cols;
  if (idx >= total) return;
  const int r = idx / dst_cols;
  const int c = idx % dst_cols;
  dst[idx] = src[static_cast<size_t>(r) * src_cols + col_offset + c];
}

template <typename T>
__global__ void transpose_sink_to_f32_kernel(const T* __restrict__ sink_t_h,
                                             float* __restrict__ sink_h_t_f32,
                                             int seq_len, int num_q_heads) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int total = seq_len * num_q_heads;
  if (idx >= total) return;
  const int t = idx / num_q_heads;
  const int h = idx % num_q_heads;
  sink_h_t_f32[static_cast<size_t>(h) * seq_len + t] = to_f32(sink_t_h[idx]);
}

// Inkling looped residual gate: qkv_out = x + sigmoid(gate_w) * msg_proj_w
template <typename T>
__global__ void loop_msg_qkv_kernel(const T* __restrict__ x,
                                    const T* __restrict__ msg_proj_w,
                                    const T* __restrict__ gate_w,
                                    T* __restrict__ qkv_out,
                                    int hidden_dim) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= hidden_dim) return;
  float xv = to_f32(x[i]);
  float mv = to_f32(msg_proj_w[i]);
  float gv = 1.0f / (1.0f + expf(-to_f32(gate_w[i])));
  qkv_out[i] = from_f32<T>(xv + gv * mv);
}

// Fast single-block 256-thread GPU argmax (and optional top-1 softmax prob) for FP16/BF16 vocab logits.
// Deterministic tie-breaking: smallest index wins (matches std::max_element).
template <typename T>
__global__ void argmax_16_kernel(const T* __restrict__ logits, int n,
                                 int* __restrict__ out_idx,
                                 float* __restrict__ out_prob) {
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wid = tid >> 5;
  float best_v = -FLT_MAX;
  int best_i = 0;
  bool has_any = false;
  for (int i = tid; i < n; i += blockDim.x) {
    float v = to_f32(logits[i]);
    if (!has_any || v > best_v || (v == best_v && i < best_i)) {
      best_v = v;
      best_i = i;
      has_any = true;
    }
  }
  if (!has_any) {
    best_v = -FLT_MAX;
    best_i = n;
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, off);
    int oi = __shfl_xor_sync(0xFFFFFFFFu, best_i, off);
    if (ov > best_v || (ov == best_v && oi < best_i)) {
      best_v = ov;
      best_i = oi;
    }
  }
  __shared__ float smem_v[8];
  __shared__ int smem_i[8];
  __shared__ float smem_gmax;
  if (lane == 0) {
    smem_v[wid] = best_v;
    smem_i[wid] = best_i;
  }
  __syncthreads();
  if (wid == 0) {
    float wv = (lane < 8) ? smem_v[lane] : -FLT_MAX;
    int wi = (lane < 8) ? smem_i[lane] : n;
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      float ov = __shfl_xor_sync(0xFFFFFFFFu, wv, off);
      int oi = __shfl_xor_sync(0xFFFFFFFFu, wi, off);
      if (ov > wv || (ov == wv && oi < wi)) {
        wv = ov;
        wi = oi;
      }
    }
    if (lane == 0) {
      *out_idx = (wi < n) ? wi : 0;
      smem_gmax = wv;
    }
  }
  if (!out_prob) return;
  __syncthreads();
  const float gmax = smem_gmax;
  float local_sum = 0.0f;
  for (int i = tid; i < n; i += blockDim.x) {
    local_sum += expf(to_f32(logits[i]) - gmax);
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    local_sum += __shfl_xor_sync(0xFFFFFFFFu, local_sum, off);
  }
  if (lane == 0) smem_v[wid] = local_sum;
  __syncthreads();
  if (wid == 0) {
    float ws = (lane < 8) ? smem_v[lane] : 0.0f;
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      ws += __shfl_xor_sync(0xFFFFFFFFu, ws, off);
    }
    if (lane == 0) {
      *out_prob = 1.0f / fmaxf(ws, 1e-12f);
    }
  }
}

}  // namespace

void launch_short_conv4(const void* x, const void* w, const void* bias,
                        void* conv_state, void* out,
                        int seq_len, int hidden_dim, bool is_bf16,
                        cudaStream_t stream) {
  if (seq_len <= 0 || hidden_dim <= 0) return;
  int threads = 256;
  int grid_x = (hidden_dim + threads - 1) / threads;
  if (seq_len >= 16) {
    dim3 grid(grid_x, seq_len);
    if (is_bf16) {
      short_conv4_prefill_kernel<<<grid, threads, 0, stream>>>(
          static_cast<const __nv_bfloat16*>(x), static_cast<const __nv_bfloat16*>(w),
          static_cast<const __nv_bfloat16*>(bias), static_cast<const __nv_bfloat16*>(conv_state),
          static_cast<__nv_bfloat16*>(out), seq_len, hidden_dim);
      conv4_state_update_kernel<<<grid_x, threads, 0, stream>>>(
          static_cast<const __nv_bfloat16*>(x), static_cast<__nv_bfloat16*>(conv_state),
          seq_len, hidden_dim);
    } else {
      short_conv4_prefill_kernel<<<grid, threads, 0, stream>>>(
          static_cast<const __half*>(x), static_cast<const __half*>(w),
          static_cast<const __half*>(bias), static_cast<const __half*>(conv_state),
          static_cast<__half*>(out), seq_len, hidden_dim);
      conv4_state_update_kernel<<<grid_x, threads, 0, stream>>>(
          static_cast<const __half*>(x), static_cast<__half*>(conv_state),
          seq_len, hidden_dim);
    }
    return;
  }
  if (is_bf16) {
    short_conv4_kernel<<<grid_x, threads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x),
        static_cast<const __nv_bfloat16*>(w),
        static_cast<const __nv_bfloat16*>(bias),
        static_cast<__nv_bfloat16*>(conv_state),
        static_cast<__nv_bfloat16*>(out),
        seq_len, hidden_dim);
  } else {
    short_conv4_kernel<<<grid_x, threads, 0, stream>>>(
        static_cast<const __half*>(x),
        static_cast<const __half*>(w),
        static_cast<const __half*>(bias),
        static_cast<__half*>(conv_state),
        static_cast<__half*>(out),
        seq_len, hidden_dim);
  }
}

void launch_dynamic_short_conv4(const void* x, const float* static_w_f32,
                                const void* dyn_w, void* conv_state, void* out,
                                int seq_len, int kv_heads, int head_dim,
                                bool is_bf16, cudaStream_t stream) {
  int dk = kv_heads * head_dim;
  if (seq_len <= 0 || dk <= 0) return;
  int threads = 256;
  int grid_x = (dk + threads - 1) / threads;
  if (seq_len >= 16) {
    dim3 grid(grid_x, seq_len);
    if (is_bf16) {
      dynamic_short_conv4_prefill_kernel<<<grid, threads, 0, stream>>>(
          static_cast<const __nv_bfloat16*>(x), static_w_f32,
          static_cast<const __nv_bfloat16*>(dyn_w), static_cast<const __nv_bfloat16*>(conv_state),
          static_cast<__nv_bfloat16*>(out), seq_len, kv_heads, head_dim);
      conv4_state_update_kernel<<<grid_x, threads, 0, stream>>>(
          static_cast<const __nv_bfloat16*>(x), static_cast<__nv_bfloat16*>(conv_state),
          seq_len, dk);
    } else {
      dynamic_short_conv4_prefill_kernel<<<grid, threads, 0, stream>>>(
          static_cast<const __half*>(x), static_w_f32,
          static_cast<const __half*>(dyn_w), static_cast<const __half*>(conv_state),
          static_cast<__half*>(out), seq_len, kv_heads, head_dim);
      conv4_state_update_kernel<<<grid_x, threads, 0, stream>>>(
          static_cast<const __half*>(x), static_cast<__half*>(conv_state),
          seq_len, dk);
    }
    return;
  }
  if (is_bf16) {
    dynamic_short_conv4_kernel<<<grid_x, threads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x), static_w_f32,
        static_cast<const __nv_bfloat16*>(dyn_w),
        static_cast<__nv_bfloat16*>(conv_state),
        static_cast<__nv_bfloat16*>(out),
        seq_len, kv_heads, head_dim);
  } else {
    dynamic_short_conv4_kernel<<<grid_x, threads, 0, stream>>>(
        static_cast<const __half*>(x), static_w_f32,
        static_cast<const __half*>(dyn_w),
        static_cast<__half*>(conv_state),
        static_cast<__half*>(out),
        seq_len, kv_heads, head_dim);
  }
}

void launch_scale_l2_clip(const void* x, const float* scale_f32, void* out,
                          int num_vecs, int vec_dim, float thr, float eps,
                          float extra_mult, bool is_bf16, cudaStream_t stream,
                          int scale_num_heads) {
  if (num_vecs <= 0 || vec_dim <= 0) return;
  int threads = (vec_dim <= 32) ? 32 : ((vec_dim <= 128) ? 128 : 256);
  if (is_bf16) {
    scale_l2_clip_kernel<<<num_vecs, threads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x), scale_f32,
        static_cast<__nv_bfloat16*>(out), num_vecs, vec_dim, scale_num_heads,
        thr, eps, extra_mult);
  } else {
    scale_l2_clip_kernel<<<num_vecs, threads, 0, stream>>>(
        static_cast<const __half*>(x), scale_f32,
        static_cast<__half*>(out), num_vecs, vec_dim, scale_num_heads,
        thr, eps, extra_mult);
  }
}

void launch_gate_mul_sigmoid(const void* attn_out, const void* gate, void* out,
                             int n, bool is_bf16, cudaStream_t stream) {
  if (n <= 0) return;
  int threads = 256;
  int grid = (n + threads - 1) / threads;
  if (is_bf16) {
    gate_mul_sigmoid_kernel<<<grid, threads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(attn_out),
        static_cast<const __nv_bfloat16*>(gate),
        static_cast<__nv_bfloat16*>(out), n);
  } else {
    gate_mul_sigmoid_kernel<<<grid, threads, 0, stream>>>(
        static_cast<const __half*>(attn_out),
        static_cast<const __half*>(gate),
        static_cast<__half*>(out), n);
  }
}

void launch_attn_res_mix(const void* banks_contig, int num_banks,
                         const void* partial_norm, const float* query_f32,
                         void* out, int seq_len, int hidden_dim,
                         bool is_bf16, cudaStream_t stream) {
  if (seq_len <= 0 || hidden_dim <= 0 || (num_banks <= 0 && !partial_norm)) return;
  int threads = (hidden_dim <= 128) ? 128 : 256;
  if (is_bf16) {
    attn_res_mix_kernel<<<seq_len, threads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(banks_contig), num_banks,
        static_cast<const __nv_bfloat16*>(partial_norm), query_f32,
        static_cast<__nv_bfloat16*>(out), seq_len, hidden_dim);
  } else {
    attn_res_mix_kernel<<<seq_len, threads, 0, stream>>>(
        static_cast<const __half*>(banks_contig), num_banks,
        static_cast<const __half*>(partial_norm), query_f32,
        static_cast<__half*>(out), seq_len, hidden_dim);
  }
}

void launch_loop_gate_blend(const void* x, const void* msg,
                            const void* gain_forget_pre, void* out,
                            int seq_len, int hidden_dim, bool is_bf16,
                            cudaStream_t stream) {
  int total = seq_len * hidden_dim;
  if (total <= 0) return;
  int threads = 256;
  int grid = (total + threads - 1) / threads;
  if (is_bf16) {
    loop_gate_blend_kernel<<<grid, threads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x),
        static_cast<const __nv_bfloat16*>(msg),
        static_cast<const __nv_bfloat16*>(gain_forget_pre),
        static_cast<__nv_bfloat16*>(out), seq_len, hidden_dim);
  } else {
    loop_gate_blend_kernel<<<grid, threads, 0, stream>>>(
        static_cast<const __half*>(x),
        static_cast<const __half*>(msg),
        static_cast<const __half*>(gain_forget_pre),
        static_cast<__half*>(out), seq_len, hidden_dim);
  }
}

void launch_logit_softcap_and_mask(void* logits, int vocab_size, int unpadded_vocab,
                                   float softcap, bool is_bf16, cudaStream_t stream) {
  if (vocab_size <= 0) return;
  int threads = 256;
  int grid = (vocab_size + threads - 1) / threads;
  if (is_bf16) {
    logit_softcap_and_mask_kernel<<<grid, threads, 0, stream>>>(
        static_cast<__nv_bfloat16*>(logits), vocab_size, unpadded_vocab, softcap, -1e9f);
  } else {
    logit_softcap_and_mask_kernel<<<grid, threads, 0, stream>>>(
        static_cast<__half*>(logits), vocab_size, unpadded_vocab, softcap, -65000.0f);
  }
}

void launch_rel_proj_matmul(const void* r, const float* rel_proj_f32,
                            float* rel_logits_f32, int seq_len, int num_q_heads,
                            int d_rel, int eff_e, int rel_extent,
                            bool is_bf16, cudaStream_t stream) {
  if (seq_len <= 0 || num_q_heads <= 0 || eff_e <= 0) return;
  int threads = 128;
  dim3 grid((eff_e + threads - 1) / threads, seq_len, num_q_heads);
  if (is_bf16) {
    rel_proj_matmul_kernel<<<grid, threads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(r), rel_proj_f32, rel_logits_f32,
        seq_len, num_q_heads, d_rel, eff_e, rel_extent);
  } else {
    rel_proj_matmul_kernel<<<grid, threads, 0, stream>>>(
        static_cast<const __half*>(r), rel_proj_f32, rel_logits_f32,
        seq_len, num_q_heads, d_rel, eff_e, rel_extent);
  }
}

void launch_extract_slice_2d(const void* src, void* dst,
                             int rows, int src_cols, int col_offset, int dst_cols,
                             bool is_bf16, cudaStream_t stream) {
  int total = rows * dst_cols;
  if (total <= 0) return;
  int threads = 256;
  int grid = (total + threads - 1) / threads;
  if (is_bf16) {
    extract_slice_2d_kernel<<<grid, threads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(src), static_cast<__nv_bfloat16*>(dst),
        rows, src_cols, col_offset, dst_cols);
  } else {
    extract_slice_2d_kernel<<<grid, threads, 0, stream>>>(
        static_cast<const __half*>(src), static_cast<__half*>(dst),
        rows, src_cols, col_offset, dst_cols);
  }
}

void launch_transpose_sink_to_f32(const void* sink_t_h, float* sink_h_t_f32,
                                  int seq_len, int num_q_heads, bool is_bf16,
                                  cudaStream_t stream) {
  int total = seq_len * num_q_heads;
  if (total <= 0) return;
  int threads = 256;
  int grid = (total + threads - 1) / threads;
  if (is_bf16) {
    transpose_sink_to_f32_kernel<<<grid, threads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(sink_t_h), sink_h_t_f32, seq_len, num_q_heads);
  } else {
    transpose_sink_to_f32_kernel<<<grid, threads, 0, stream>>>(
        static_cast<const __half*>(sink_t_h), sink_h_t_f32, seq_len, num_q_heads);
  }
}

void launch_loop_msg_qkv(const void* x, const void* msg_proj_w, const void* gate_w,
                         void* qkv_out, int hidden_dim, bool is_bf16,
                         cudaStream_t stream) {
  if (hidden_dim <= 0) return;
  int threads = 256;
  int grid = (hidden_dim + threads - 1) / threads;
  if (is_bf16) {
    loop_msg_qkv_kernel<<<grid, threads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x),
        static_cast<const __nv_bfloat16*>(msg_proj_w),
        static_cast<const __nv_bfloat16*>(gate_w),
        static_cast<__nv_bfloat16*>(qkv_out),
        hidden_dim);
  } else {
    loop_msg_qkv_kernel<<<grid, threads, 0, stream>>>(
        static_cast<const __half*>(x),
        static_cast<const __half*>(msg_proj_w),
        static_cast<const __half*>(gate_w),
        static_cast<__half*>(qkv_out),
        hidden_dim);
  }
}

void launch_argmax_16(const void* logits_16, int n, int* out_idx,
                      bool is_bf16, cudaStream_t stream,
                      float* out_prob) {
  if (n <= 0) return;
  if (is_bf16) {
    argmax_16_kernel<<<1, 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(logits_16), n, out_idx, out_prob);
  } else {
    argmax_16_kernel<<<1, 256, 0, stream>>>(
        static_cast<const __half*>(logits_16), n, out_idx, out_prob);
  }
}

}  // namespace veystrix::engine::cuda::kernels
