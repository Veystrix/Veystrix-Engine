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

template <typename T>
__global__ void topk_softmax_kernel(const T* __restrict__ logits,
                                    int* __restrict__ topk_ids,
                                    float* __restrict__ topk_weights,
                                    int num_tokens, int num_experts, int top_k,
                                    bool norm_topk, float scale) {
  const int tok = blockIdx.x;
  if (tok >= num_tokens || threadIdx.x != 0) return;

  const T* row = logits + static_cast<size_t>(tok) * num_experts;
  float max_val = -FLT_MAX;
  for (int e = 0; e < num_experts; ++e) {
    float v = to_f32(row[e]);
    if (v > max_val) max_val = v;
  }

  float sum_exp = 0.0f;
  for (int e = 0; e < num_experts; ++e) {
    sum_exp += expf(to_f32(row[e]) - max_val);
  }

  float selected_sum = 0.0f;
  for (int k = 0; k < top_k; ++k) {
    int best_e = -1;
    float best_v = -FLT_MAX;
    for (int e = 0; e < num_experts; ++e) {
      bool used = false;
      for (int prev = 0; prev < k; ++prev) {
        if (topk_ids[tok * top_k + prev] == e) {
          used = true;
          break;
        }
      }
      if (!used) {
        float v = to_f32(row[e]);
        if (v > best_v) {
          best_v = v;
          best_e = e;
        }
      }
    }
    float prob = expf(best_v - max_val) / sum_exp;
    topk_ids[tok * top_k + k] = best_e;
    topk_weights[tok * top_k + k] = prob;
    selected_sum += prob;
  }

  if (norm_topk && selected_sum > 0.0f) {
    for (int k = 0; k < top_k; ++k) {
      topk_weights[tok * top_k + k] = (topk_weights[tok * top_k + k] / selected_sum) * scale;
    }
  } else {
    for (int k = 0; k < top_k; ++k) {
      topk_weights[tok * top_k + k] *= scale;
    }
  }
}

// Inkling 2 Mini sigmoid router:
//   probs[e] = sigmoid(logits[e])
//   choice[e] = probs[e] + (bias ? bias[e] : 0)
//   top-k selected by choice[e], weights = probs[selected] / (sum(probs[selected]) + 1e-20) * route_scale
template <typename T>
__global__ void topk_sigmoid_kernel(const T* __restrict__ logits,
                                    const float* __restrict__ bias_f32,
                                    int* __restrict__ topk_ids,
                                    float* __restrict__ topk_weights,
                                    int num_tokens, int num_experts, int top_k,
                                    float route_scale) {
  const int tok = blockIdx.x;
  if (tok >= num_tokens || threadIdx.x != 0) return;

  const T* row = logits + static_cast<size_t>(tok) * num_experts;
  float selected_sum = 0.0f;
  for (int k = 0; k < top_k; ++k) {
    int best_e = -1;
    float best_choice = -FLT_MAX;
    float best_prob = 0.0f;
    for (int e = 0; e < num_experts; ++e) {
      bool used = false;
      for (int prev = 0; prev < k; ++prev) {
        if (topk_ids[tok * top_k + prev] == e) {
          used = true;
          break;
        }
      }
      if (!used) {
        float prob = 1.0f / (1.0f + expf(-to_f32(row[e])));
        float choice = bias_f32 ? (prob + bias_f32[e]) : prob;
        if (choice > best_choice) {
          best_choice = choice;
          best_prob = prob;
          best_e = e;
        }
      }
    }
    topk_ids[tok * top_k + k] = best_e;
    topk_weights[tok * top_k + k] = best_prob;
    selected_sum += best_prob;
  }

  const float denom = selected_sum + 1e-20f;
  for (int k = 0; k < top_k; ++k) {
    topk_weights[tok * top_k + k] = (topk_weights[tok * top_k + k] / denom) * route_scale;
  }
}

template <typename T>
__global__ void swiglu_kernel(const T* __restrict__ gate,
                              const T* __restrict__ up,
                              T* __restrict__ out, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  float g = to_f32(gate[i]);
  float u = to_f32(up[i]);
  float sig = 1.0f / (1.0f + expf(-g));
  out[i] = from_f32<T>((g * sig) * u);
}

// Soft-capped SwiGLU on interleaved [g0, u0, g1, u1, ...] output of w13.
template <typename T>
__global__ void softcap_swiglu_interleaved_kernel(const T* __restrict__ w13_out,
                                                  T* __restrict__ out,
                                                  int num_tokens, int inter,
                                                  float gate_softcap, float up_softcap,
                                                  float global_scale) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int total = num_tokens * inter;
  if (idx >= total) return;
  float g = to_f32(w13_out[idx * 2]) * global_scale;
  float u = to_f32(w13_out[idx * 2 + 1]) * global_scale;
  float sig = 1.0f / (1.0f + expf(-g));
  float g_cap = (gate_softcap > 0.0f) ? (gate_softcap * tanhf(g / gate_softcap)) : g;
  float u_cap = (up_softcap > 0.0f) ? (up_softcap * tanhf(u / up_softcap)) : u;
  out[idx] = from_f32<T>((g_cap * sig) * u_cap);
}

template <typename T>
__global__ void add_residual_kernel(T* __restrict__ dst, const T* __restrict__ src, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  dst[i] = from_f32<T>(to_f32(dst[i]) + to_f32(src[i]));
}

}  // namespace

void launch_topk_softmax(const void* router_logits, int* topk_ids, float* topk_weights,
                         int num_tokens, int num_experts, int top_k,
                         bool norm_topk, float scale, bool is_bf16,
                         cudaStream_t stream) {
  if (num_tokens <= 0 || num_experts <= 0) return;
  if (is_bf16) {
    topk_softmax_kernel<<<num_tokens, 1, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(router_logits),
        topk_ids, topk_weights, num_tokens, num_experts, top_k, norm_topk, scale);
  } else {
    topk_softmax_kernel<<<num_tokens, 1, 0, stream>>>(
        static_cast<const __half*>(router_logits),
        topk_ids, topk_weights, num_tokens, num_experts, top_k, norm_topk, scale);
  }
}

void launch_topk_sigmoid(const void* router_logits, const float* router_bias_f32,
                         int* topk_ids, float* topk_weights,
                         int num_tokens, int num_experts, int top_k,
                         float route_scale, bool is_bf16,
                         cudaStream_t stream) {
  if (num_tokens <= 0 || num_experts <= 0) return;
  if (is_bf16) {
    topk_sigmoid_kernel<<<num_tokens, 1, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(router_logits), router_bias_f32,
        topk_ids, topk_weights, num_tokens, num_experts, top_k, route_scale);
  } else {
    topk_sigmoid_kernel<<<num_tokens, 1, 0, stream>>>(
        static_cast<const __half*>(router_logits), router_bias_f32,
        topk_ids, topk_weights, num_tokens, num_experts, top_k, route_scale);
  }
}

void launch_swiglu(const void* gate, const void* up, void* out,
                   int n, bool is_bf16, cudaStream_t stream) {
  if (n <= 0) return;
  int threads = 256;
  int grid = (n + threads - 1) / threads;
  if (is_bf16) {
    swiglu_kernel<<<grid, threads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(gate),
        static_cast<const __nv_bfloat16*>(up),
        static_cast<__nv_bfloat16*>(out), n);
  } else {
    swiglu_kernel<<<grid, threads, 0, stream>>>(
        static_cast<const __half*>(gate),
        static_cast<const __half*>(up),
        static_cast<__half*>(out), n);
  }
}

void launch_softcap_swiglu_interleaved(const void* w13_out, void* out,
                                       int num_tokens, int inter,
                                       float gate_softcap, float up_softcap,
                                       float global_scale, bool is_bf16,
                                       cudaStream_t stream) {
  int total = num_tokens * inter;
  if (total <= 0) return;
  int threads = 256;
  int grid = (total + threads - 1) / threads;
  if (is_bf16) {
    softcap_swiglu_interleaved_kernel<<<grid, threads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(w13_out),
        static_cast<__nv_bfloat16*>(out), num_tokens, inter,
        gate_softcap, up_softcap, global_scale);
  } else {
    softcap_swiglu_interleaved_kernel<<<grid, threads, 0, stream>>>(
        static_cast<const __half*>(w13_out),
        static_cast<__half*>(out), num_tokens, inter,
        gate_softcap, up_softcap, global_scale);
  }
}

void launch_add_residual(void* dst, const void* src, int n,
                         bool is_bf16, cudaStream_t stream) {
  if (n <= 0) return;
  int threads = 256;
  int grid = (n + threads - 1) / threads;
  if (is_bf16) {
    add_residual_kernel<<<grid, threads, 0, stream>>>(
        static_cast<__nv_bfloat16*>(dst),
        static_cast<const __nv_bfloat16*>(src), n);
  } else {
    add_residual_kernel<<<grid, threads, 0, stream>>>(
        static_cast<__half*>(dst),
        static_cast<const __half*>(src), n);
  }
}

}  // namespace veystrix::engine::cuda::kernels
