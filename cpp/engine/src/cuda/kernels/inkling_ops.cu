#include "cuda/kernels/kernels.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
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

}  // namespace

void launch_short_conv4(const void* x, const void* w, const void* bias,
                        void* conv_state, void* out,
                        int seq_len, int hidden_dim, bool is_bf16,
                        cudaStream_t stream) {
  if (seq_len <= 0 || hidden_dim <= 0) return;
  int threads = 256;
  int grid = (hidden_dim + threads - 1) / threads;
  if (is_bf16) {
    short_conv4_kernel<<<grid, threads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x),
        static_cast<const __nv_bfloat16*>(w),
        static_cast<const __nv_bfloat16*>(bias),
        static_cast<__nv_bfloat16*>(conv_state),
        static_cast<__nv_bfloat16*>(out),
        seq_len, hidden_dim);
  } else {
    short_conv4_kernel<<<grid, threads, 0, stream>>>(
        static_cast<const __half*>(x),
        static_cast<const __half*>(w),
        static_cast<const __half*>(bias),
        static_cast<__half*>(conv_state),
        static_cast<__half*>(out),
        seq_len, hidden_dim);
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

}  // namespace veystrix::engine::cuda::kernels
