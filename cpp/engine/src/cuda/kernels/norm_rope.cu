#include "cuda/kernels/kernels.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cmath>

namespace veystrix::engine::cuda::kernels {

namespace {

template <typename T>
__device__ __forceinline__ float to_f32(T v);

template <>
__device__ __forceinline__ float to_f32<__half>(__half v) {
  return __half2float(v);
}

template <>
__device__ __forceinline__ float to_f32<__nv_bfloat16>(__nv_bfloat16 v) {
  return __bfloat162float(v);
}

template <typename T>
__device__ __forceinline__ T from_f32(float v);

template <>
__device__ __forceinline__ __half from_f32<__half>(float v) {
  return __float2half_rn(v);
}

template <>
__device__ __forceinline__ __nv_bfloat16 from_f32<__nv_bfloat16>(float v) {
  return __float2bfloat16_rn(v);
}

__device__ __forceinline__ float warp_reduce_sum(float val) {
  for (int offset = 16; offset > 0; offset >>= 1) {
    val += __shfl_down_sync(0xFFFFFFFFu, val, offset);
  }
  return val;
}

template <typename T>
__global__ void rms_norm_kernel(const T* __restrict__ x, const T* __restrict__ w,
                                T* __restrict__ out, int hidden_dim, float eps) {
  const int row = blockIdx.x;
  const T* x_row = x + static_cast<size_t>(row) * hidden_dim;
  T* o_row = out + static_cast<size_t>(row) * hidden_dim;

  float ss = 0.0f;
  for (int i = threadIdx.x; i < hidden_dim; i += blockDim.x) {
    float v = to_f32(x_row[i]);
    ss += v * v;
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
    if (lane == 0) shared[0] = rsqrtf(val / static_cast<float>(hidden_dim) + eps);
  }
  __syncthreads();

  const float inv_rms = shared[0];
  for (int i = threadIdx.x; i < hidden_dim; i += blockDim.x) {
    float v = to_f32(x_row[i]) * inv_rms * (w ? to_f32(w[i]) : 1.0f);
    o_row[i] = from_f32<T>(v);
  }
}

template <typename T>
__global__ void rope_kernel(T* __restrict__ q, T* __restrict__ k,
                            int num_q_heads, int num_kv_heads, int head_dim,
                            int seq_len, int pos_offset, int rotary_dim, float theta) {
  const int tok = blockIdx.x;
  const int head = blockIdx.y;
  const int half_r = rotary_dim / 2;
  const int pos = pos_offset + tok;

  auto apply_pair = [&](T* base, int n_heads) {
    if (head >= n_heads) return;
    T* vec = base + (static_cast<size_t>(tok) * n_heads + head) * head_dim;
    for (int i = threadIdx.x; i < half_r; i += blockDim.x) {
      float freq = powf(theta, -2.0f * static_cast<float>(i) / static_cast<float>(rotary_dim));
      float angle = static_cast<float>(pos) * freq;
      float c = cosf(angle);
      float s = sinf(angle);
      float x0 = to_f32(vec[i]);
      float x1 = to_f32(vec[i + half_r]);
      vec[i] = from_f32<T>(x0 * c - x1 * s);
      vec[i + half_r] = from_f32<T>(x0 * s + x1 * c);
    }
  };

  apply_pair(q, num_q_heads);
  apply_pair(k, num_kv_heads);
}

}  // namespace

void launch_rms_norm(const void* x, const void* w, void* out,
                     int rows, int hidden_dim, float eps,
                     bool is_bf16, cudaStream_t stream) {
  if (rows <= 0 || hidden_dim <= 0) return;
  int threads = 256;
  if (hidden_dim <= 128) threads = 128;
  else if (hidden_dim >= 2048) threads = 512;

  if (is_bf16) {
    rms_norm_kernel<<<rows, threads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x),
        static_cast<const __nv_bfloat16*>(w),
        static_cast<__nv_bfloat16*>(out), hidden_dim, eps);
  } else {
    rms_norm_kernel<<<rows, threads, 0, stream>>>(
        static_cast<const __half*>(x),
        static_cast<const __half*>(w),
        static_cast<__half*>(out), hidden_dim, eps);
  }
}

void launch_rms_norm_no_gamma(const void* x, void* out,
                              int rows, int hidden_dim, float eps,
                              bool is_bf16, cudaStream_t stream) {
  launch_rms_norm(x, nullptr, out, rows, hidden_dim, eps, is_bf16, stream);
}

void launch_rope(void* q, void* k, int num_q_heads, int num_kv_heads,
                 int head_dim, int seq_len, int pos_offset,
                 int rotary_dim, float theta, bool is_bf16,
                 cudaStream_t stream) {
  if (seq_len <= 0 || rotary_dim <= 0) return;
  int max_h = (num_q_heads > num_kv_heads) ? num_q_heads : num_kv_heads;
  dim3 grid(seq_len, max_h);
  int threads = (rotary_dim / 2 < 128) ? (rotary_dim / 2) : 128;
  if (threads < 32) threads = 32;

  if (is_bf16) {
    rope_kernel<<<grid, threads, 0, stream>>>(
        static_cast<__nv_bfloat16*>(q), static_cast<__nv_bfloat16*>(k),
        num_q_heads, num_kv_heads, head_dim, seq_len, pos_offset, rotary_dim, theta);
  } else {
    rope_kernel<<<grid, threads, 0, stream>>>(
        static_cast<__half*>(q), static_cast<__half*>(k),
        num_q_heads, num_kv_heads, head_dim, seq_len, pos_offset, rotary_dim, theta);
  }
}

}  // namespace veystrix::engine::cuda::kernels
