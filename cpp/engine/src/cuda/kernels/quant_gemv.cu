#include "cuda/kernels/kernels.hpp"
#include "cuda/cuda_context.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdexcept>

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

// Warp-per-row affine 4-bit GEMV: y[out_features] = W[out_features, in_features/8] * x[in_features]
template <typename T>
__global__ void q4_gemv_kernel(const uint32_t* __restrict__ w_packed,
                               const T* __restrict__ scales,
                               const T* __restrict__ biases,
                               const T* __restrict__ x,
                               T* __restrict__ y,
                               int out_features, int in_features, int group_size) {
  const int row = blockIdx.x * blockDim.y + threadIdx.y;
  if (row >= out_features) return;

  const int lane = threadIdx.x;  // [0..31]
  const int words_per_row = in_features / 8;
  const int groups_per_row = in_features / group_size;

  const uint32_t* w_row = w_packed + static_cast<size_t>(row) * words_per_row;
  const T* s_row = scales + static_cast<size_t>(row) * groups_per_row;
  const T* b_row = biases ? (biases + static_cast<size_t>(row) * groups_per_row) : nullptr;

  float acc = 0.0f;
  for (int wi = lane; wi < words_per_row; wi += 32) {
    uint32_t packed = w_row[wi];
    int k_base = wi * 8;
    int g = k_base / group_size;
    float sc = to_f32(s_row[g]);
    float bz = b_row ? to_f32(b_row[g]) : 0.0f;

    float local = 0.0f;
    #pragma unroll
    for (int b = 0; b < 8; ++b) {
      float q = static_cast<float>((packed >> (b * 4)) & 0xFu);
      float xv = to_f32(x[k_base + b]);
      local += (q * sc + bz) * xv;
    }
    acc += local;
  }

  for (int offset = 16; offset > 0; offset >>= 1) {
    acc += __shfl_down_sync(0xFFFFFFFFu, acc, offset);
  }
  if (lane == 0) {
    y[row] = from_f32<T>(acc);
  }
}

__device__ __forceinline__ float decode_fp4_e2m1(uint8_t code) {
  static constexpr float kLut[16] = {
      0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
     -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
  };
  return kLut[code & 0xFu];
}

__device__ __forceinline__ float decode_fp8_e4m3fn(uint8_t bits) {
  const float sign = (bits & 0x80u) ? -1.0f : 1.0f;
  const int exp = (bits >> 3) & 0xFu;
  const int mant = bits & 0x7u;
  if (exp == 0) {
    return sign * ldexpf(static_cast<float>(mant), -9);
  }
  if (exp == 15 && mant == 7) {
    return 0.0f;  // NaN guard
  }
  return sign * ldexpf(1.0f + static_cast<float>(mant) * 0.125f, exp - 7);
}

// Warp-per-row NVFP4 (FP4 E2M1 + FP8 E4M3FN block scales, group_size=16) GEMV.
// w_packed_u8 is [out_features, in_features / 2] (2 nibbles/byte, LSB-first).
template <typename T>
__global__ void nvfp4_gemv_kernel(const uint8_t* __restrict__ w_packed,
                                  const uint8_t* __restrict__ scales_e4m3,
                                  const T* __restrict__ x,
                                  T* __restrict__ y,
                                  int out_features, int in_features,
                                  int group_size, float global_scale) {
  const int row = blockIdx.x * blockDim.y + threadIdx.y;
  if (row >= out_features) return;

  const int lane = threadIdx.x;
  const int bytes_per_row = in_features / 2;
  const int groups_per_row = in_features / group_size;

  const uint8_t* w_row = w_packed + static_cast<size_t>(row) * bytes_per_row;
  const uint8_t* s_row = scales_e4m3 + static_cast<size_t>(row) * groups_per_row;

  float acc = 0.0f;
  for (int bi = lane; bi < bytes_per_row; bi += 32) {
    uint8_t packed = w_row[bi];
    int k0 = bi * 2;
    int g = k0 / group_size;
    float sc = decode_fp8_e4m3fn(s_row[g]);
    float w0 = decode_fp4_e2m1(packed & 0xFu) * sc;
    float w1 = decode_fp4_e2m1(packed >> 4) * sc;
    acc += w0 * to_f32(x[k0]) + w1 * to_f32(x[k0 + 1]);
  }

  for (int offset = 16; offset > 0; offset >>= 1) {
    acc += __shfl_down_sync(0xFFFFFFFFu, acc, offset);
  }
  if (lane == 0) {
    y[row] = from_f32<T>(acc * global_scale);
  }
}

// Warp-per-row affine 8-bit GEMV: y[out_features] = W[out_features, in_features/4] * x[in_features]
template <typename T>
__global__ void q8_gemv_kernel(const uint32_t* __restrict__ w_packed,
                               const T* __restrict__ scales,
                               const T* __restrict__ biases,
                               const T* __restrict__ x,
                               T* __restrict__ y,
                               int out_features, int in_features, int group_size) {
  const int row = blockIdx.x * blockDim.y + threadIdx.y;
  if (row >= out_features) return;

  const int lane = threadIdx.x;
  const int words_per_row = in_features / 4;
  const int groups_per_row = in_features / group_size;

  const uint32_t* w_row = w_packed + static_cast<size_t>(row) * words_per_row;
  const T* s_row = scales + static_cast<size_t>(row) * groups_per_row;
  const T* b_row = biases ? (biases + static_cast<size_t>(row) * groups_per_row) : nullptr;

  float acc = 0.0f;
  for (int wi = lane; wi < words_per_row; wi += 32) {
    uint32_t packed = w_row[wi];
    int k_base = wi * 4;
    int g = k_base / group_size;
    float sc = to_f32(s_row[g]);
    float bz = b_row ? to_f32(b_row[g]) : 0.0f;

    float local = 0.0f;
    #pragma unroll
    for (int b = 0; b < 4; ++b) {
      float q = static_cast<float>((packed >> (b * 8)) & 0xFFu);
      local += (q * sc + bz) * to_f32(x[k_base + b]);
    }
    acc += local;
  }

  for (int offset = 16; offset > 0; offset >>= 1) {
    acc += __shfl_down_sync(0xFFFFFFFFu, acc, offset);
  }
  if (lane == 0) {
    y[row] = from_f32<T>(acc);
  }
}

// Single-token affine quantized embedding lookup (bits=4 or bits=8, packed uint32).
template <typename T>
__global__ void quant_embed_lookup_kernel(const uint32_t* __restrict__ w_packed,
                                          const T* __restrict__ scales,
                                          const T* __restrict__ biases,
                                          int token_id, T* __restrict__ out_row,
                                          int hidden_size, int bits, int group_size) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= hidden_size) return;

  const int elems_per_word = 32 / bits;
  const int words_per_row = hidden_size / elems_per_word;
  const int groups_per_row = hidden_size / group_size;
  const uint32_t mask = (1u << bits) - 1u;

  const uint32_t* w_row = w_packed + static_cast<size_t>(token_id) * words_per_row;
  const T* s_row = scales + static_cast<size_t>(token_id) * groups_per_row;
  const T* b_row = biases ? (biases + static_cast<size_t>(token_id) * groups_per_row) : nullptr;

  const uint32_t word = w_row[i / elems_per_word];
  const int shift = (i % elems_per_word) * bits;
  const float q = static_cast<float>((word >> shift) & mask);
  const int g = i / group_size;
  const float sc = to_f32(s_row[g]);
  const float bz = b_row ? to_f32(b_row[g]) : 0.0f;
  out_row[i] = from_f32<T>(q * sc + bz);
}

// Dequantize affine 4-bit [out_features, in_features/8] -> row-major [out_features, in_features] FP16/BF16.
template <typename T>
__global__ void dequant_q4_kernel(const uint32_t* __restrict__ w_packed,
                                  const T* __restrict__ scales,
                                  const T* __restrict__ biases,
                                  T* __restrict__ out,
                                  int out_features, int in_features, int group_size) {
  const int words_per_row = in_features / 8;
  const size_t total_words = static_cast<size_t>(out_features) * words_per_row;
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total_words) return;
  const int row = static_cast<int>(idx / words_per_row);
  const int wi = static_cast<int>(idx % words_per_row);
  const int k_base = wi * 8;
  const int groups_per_row = in_features / group_size;
  const int g = k_base / group_size;
  const size_t s_idx = static_cast<size_t>(row) * groups_per_row + g;
  const float sc = to_f32(scales[s_idx]);
  const float bz = biases ? to_f32(biases[s_idx]) : 0.0f;
  const uint32_t packed = w_packed[idx];
  T* dst = out + static_cast<size_t>(row) * in_features + k_base;
  #pragma unroll
  for (int b = 0; b < 8; ++b) {
    float q = static_cast<float>((packed >> (b * 4)) & 0xFu);
    dst[b] = from_f32<T>(q * sc + bz);
  }
}

// Dequantize affine 8-bit [out_features, in_features/4] -> row-major [out_features, in_features] FP16/BF16.
template <typename T>
__global__ void dequant_q8_kernel(const uint32_t* __restrict__ w_packed,
                                  const T* __restrict__ scales,
                                  const T* __restrict__ biases,
                                  T* __restrict__ out,
                                  int out_features, int in_features, int group_size) {
  const int words_per_row = in_features / 4;
  const size_t total_words = static_cast<size_t>(out_features) * words_per_row;
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total_words) return;
  const int row = static_cast<int>(idx / words_per_row);
  const int wi = static_cast<int>(idx % words_per_row);
  const int k_base = wi * 4;
  const int groups_per_row = in_features / group_size;
  const int g = k_base / group_size;
  const size_t s_idx = static_cast<size_t>(row) * groups_per_row + g;
  const float sc = to_f32(scales[s_idx]);
  const float bz = biases ? to_f32(biases[s_idx]) : 0.0f;
  const uint32_t packed = w_packed[idx];
  T* dst = out + static_cast<size_t>(row) * in_features + k_base;
  #pragma unroll
  for (int b = 0; b < 4; ++b) {
    float q = static_cast<float>((packed >> (b * 8)) & 0xFFu);
    dst[b] = from_f32<T>(q * sc + bz);
  }
}

// Dequantize NVFP4 [out_features, in_features/2] -> row-major [out_features, in_features] FP16/BF16.
template <typename T>
__global__ void dequant_nvfp4_kernel(const uint8_t* __restrict__ w_packed,
                                     const uint8_t* __restrict__ scales_e4m3,
                                     T* __restrict__ out,
                                     int out_features, int in_features,
                                     int group_size, float global_scale) {
  const int bytes_per_row = in_features / 2;
  const size_t total_bytes = static_cast<size_t>(out_features) * bytes_per_row;
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total_bytes) return;
  const int row = static_cast<int>(idx / bytes_per_row);
  const int bi = static_cast<int>(idx % bytes_per_row);
  const int k0 = bi * 2;
  const int groups_per_row = in_features / group_size;
  const int g = k0 / group_size;
  const float sc = decode_fp8_e4m3fn(scales_e4m3[static_cast<size_t>(row) * groups_per_row + g]) * global_scale;
  const uint8_t packed = w_packed[idx];
  T* dst = out + static_cast<size_t>(row) * in_features + k0;
  dst[0] = from_f32<T>(decode_fp4_e2m1(packed & 0xFu) * sc);
  dst[1] = from_f32<T>(decode_fp4_e2m1(packed >> 4) * sc);
}

}  // namespace

void launch_q4_gemv(const void* w_packed, const void* scales, const void* biases,
                    const void* x, void* y,
                    int out_features, int in_features, int group_size,
                    bool is_bf16, cudaStream_t stream) {
  if (out_features <= 0 || in_features <= 0) return;
  dim3 block(32, 4);
  int grid = (out_features + 3) / 4;
  if (is_bf16) {
    q4_gemv_kernel<<<grid, block, 0, stream>>>(
        static_cast<const uint32_t*>(w_packed),
        static_cast<const __nv_bfloat16*>(scales),
        static_cast<const __nv_bfloat16*>(biases),
        static_cast<const __nv_bfloat16*>(x),
        static_cast<__nv_bfloat16*>(y),
        out_features, in_features, group_size);
  } else {
    q4_gemv_kernel<<<grid, block, 0, stream>>>(
        static_cast<const uint32_t*>(w_packed),
        static_cast<const __half*>(scales),
        static_cast<const __half*>(biases),
        static_cast<const __half*>(x),
        static_cast<__half*>(y),
        out_features, in_features, group_size);
  }
}

void launch_q8_gemv(const void* w_packed, const void* scales, const void* biases,
                    const void* x, void* y,
                    int out_features, int in_features, int group_size,
                    bool is_bf16, cudaStream_t stream) {
  if (out_features <= 0 || in_features <= 0) return;
  dim3 block(32, 4);
  int grid = (out_features + 3) / 4;
  if (is_bf16) {
    q8_gemv_kernel<<<grid, block, 0, stream>>>(
        static_cast<const uint32_t*>(w_packed),
        static_cast<const __nv_bfloat16*>(scales),
        static_cast<const __nv_bfloat16*>(biases),
        static_cast<const __nv_bfloat16*>(x),
        static_cast<__nv_bfloat16*>(y),
        out_features, in_features, group_size);
  } else {
    q8_gemv_kernel<<<grid, block, 0, stream>>>(
        static_cast<const uint32_t*>(w_packed),
        static_cast<const __half*>(scales),
        static_cast<const __half*>(biases),
        static_cast<const __half*>(x),
        static_cast<__half*>(y),
        out_features, in_features, group_size);
  }
}

void launch_nvfp4_gemv(const void* w_packed_u8, const void* scales_e4m3,
                       const void* x, void* y,
                       int out_features, int in_features, int group_size,
                       float global_scale, bool is_bf16, cudaStream_t stream) {
  if (out_features <= 0 || in_features <= 0) return;
  dim3 block(32, 4);
  int grid = (out_features + 3) / 4;
  if (is_bf16) {
    nvfp4_gemv_kernel<<<grid, block, 0, stream>>>(
        static_cast<const uint8_t*>(w_packed_u8),
        static_cast<const uint8_t*>(scales_e4m3),
        static_cast<const __nv_bfloat16*>(x),
        static_cast<__nv_bfloat16*>(y),
        out_features, in_features, group_size, global_scale);
  } else {
    nvfp4_gemv_kernel<<<grid, block, 0, stream>>>(
        static_cast<const uint8_t*>(w_packed_u8),
        static_cast<const uint8_t*>(scales_e4m3),
        static_cast<const __half*>(x),
        static_cast<__half*>(y),
        out_features, in_features, group_size, global_scale);
  }
}

void launch_quant_embed_lookup(const void* w_packed, const void* scales, const void* biases,
                               int token_id, void* out_row,
                               int hidden_size, int bits, int group_size,
                               bool is_bf16, cudaStream_t stream) {
  if (hidden_size <= 0) return;
  int threads = 256;
  int grid = (hidden_size + threads - 1) / threads;
  if (is_bf16) {
    quant_embed_lookup_kernel<<<grid, threads, 0, stream>>>(
        static_cast<const uint32_t*>(w_packed),
        static_cast<const __nv_bfloat16*>(scales),
        static_cast<const __nv_bfloat16*>(biases),
        token_id, static_cast<__nv_bfloat16*>(out_row),
        hidden_size, bits, group_size);
  } else {
    quant_embed_lookup_kernel<<<grid, threads, 0, stream>>>(
        static_cast<const uint32_t*>(w_packed),
        static_cast<const __half*>(scales),
        static_cast<const __half*>(biases),
        token_id, static_cast<__half*>(out_row),
        hidden_size, bits, group_size);
  }
}

void launch_dequant_q4(const void* w_packed, const void* scales, const void* biases,
                       void* out_16, int out_features, int in_features, int group_size,
                       bool is_bf16, cudaStream_t stream) {
  if (out_features <= 0 || in_features <= 0) return;
  const size_t total_words = static_cast<size_t>(out_features) * (in_features / 8);
  const int threads = 256;
  const int grid = static_cast<int>((total_words + threads - 1) / threads);
  if (is_bf16) {
    dequant_q4_kernel<<<grid, threads, 0, stream>>>(
        static_cast<const uint32_t*>(w_packed),
        static_cast<const __nv_bfloat16*>(scales),
        static_cast<const __nv_bfloat16*>(biases),
        static_cast<__nv_bfloat16*>(out_16),
        out_features, in_features, group_size);
  } else {
    dequant_q4_kernel<<<grid, threads, 0, stream>>>(
        static_cast<const uint32_t*>(w_packed),
        static_cast<const __half*>(scales),
        static_cast<const __half*>(biases),
        static_cast<__half*>(out_16),
        out_features, in_features, group_size);
  }
}

void launch_dequant_q8(const void* w_packed, const void* scales, const void* biases,
                       void* out_16, int out_features, int in_features, int group_size,
                       bool is_bf16, cudaStream_t stream) {
  if (out_features <= 0 || in_features <= 0) return;
  const size_t total_words = static_cast<size_t>(out_features) * (in_features / 4);
  const int threads = 256;
  const int grid = static_cast<int>((total_words + threads - 1) / threads);
  if (is_bf16) {
    dequant_q8_kernel<<<grid, threads, 0, stream>>>(
        static_cast<const uint32_t*>(w_packed),
        static_cast<const __nv_bfloat16*>(scales),
        static_cast<const __nv_bfloat16*>(biases),
        static_cast<__nv_bfloat16*>(out_16),
        out_features, in_features, group_size);
  } else {
    dequant_q8_kernel<<<grid, threads, 0, stream>>>(
        static_cast<const uint32_t*>(w_packed),
        static_cast<const __half*>(scales),
        static_cast<const __half*>(biases),
        static_cast<__half*>(out_16),
        out_features, in_features, group_size);
  }
}

void launch_dequant_nvfp4(const void* w_packed_u8, const void* scales_e4m3,
                          void* out_16, int out_features, int in_features,
                          int group_size, float global_scale,
                          bool is_bf16, cudaStream_t stream) {
  if (out_features <= 0 || in_features <= 0) return;
  const size_t total_bytes = static_cast<size_t>(out_features) * (in_features / 2);
  const int threads = 256;
  const int grid = static_cast<int>((total_bytes + threads - 1) / threads);
  if (is_bf16) {
    dequant_nvfp4_kernel<<<grid, threads, 0, stream>>>(
        static_cast<const uint8_t*>(w_packed_u8),
        static_cast<const uint8_t*>(scales_e4m3),
        static_cast<__nv_bfloat16*>(out_16),
        out_features, in_features, group_size, global_scale);
  } else {
    dequant_nvfp4_kernel<<<grid, threads, 0, stream>>>(
        static_cast<const uint8_t*>(w_packed_u8),
        static_cast<const uint8_t*>(scales_e4m3),
        static_cast<__half*>(out_16),
        out_features, in_features, group_size, global_scale);
  }
}

void launch_dense_gemm(cublasLtHandle_t lt, void* workspace, size_t workspace_bytes,
                       const void* a, const void* b, void* c,
                       int m, int n, int k, bool is_bf16, cudaStream_t stream) {
  if (m <= 0 || n <= 0 || k <= 0) return;
  cudaDataType_t dtype = is_bf16 ? CUDA_R_16BF : CUDA_R_16F;

  cublasLtMatmulDesc_t op_desc = nullptr;
  cublasLtMatrixLayout_t a_desc = nullptr, b_desc = nullptr, c_desc = nullptr;
  cublasLtMatmulPreference_t pref = nullptr;

  VX_CUBLAS_CHECK(cublasLtMatmulDescCreate(&op_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
  cublasOperation_t transa = CUBLAS_OP_T;
  cublasOperation_t transb = CUBLAS_OP_N;
  VX_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_TRANSA, &transa, sizeof(transa)));
  VX_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_TRANSB, &transb, sizeof(transb)));

  VX_CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&a_desc, dtype, k, m, k));
  VX_CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&b_desc, dtype, k, n, k));
  VX_CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&c_desc, dtype, m, n, m));

  VX_CUBLAS_CHECK(cublasLtMatmulPreferenceCreate(&pref));
  VX_CUBLAS_CHECK(cublasLtMatmulPreferenceSetAttribute(
      pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &workspace_bytes, sizeof(workspace_bytes)));

  cublasLtMatmulHeuristicResult_t heuristic{};
  int returned = 0;
  VX_CUBLAS_CHECK(cublasLtMatmulAlgoGetHeuristic(
      lt, op_desc, a_desc, b_desc, c_desc, c_desc, pref, 1, &heuristic, &returned));

  float alpha = 1.0f, beta = 0.0f;
  if (returned == 0) {
    cublasLtMatmulPreferenceDestroy(pref);
    cublasLtMatrixLayoutDestroy(c_desc);
    cublasLtMatrixLayoutDestroy(b_desc);
    cublasLtMatrixLayoutDestroy(a_desc);
    cublasLtMatmulDescDestroy(op_desc);
    throw std::runtime_error("cublasLtMatmulAlgoGetHeuristic returned 0 algorithms");
  }
  VX_CUBLAS_CHECK(cublasLtMatmul(
      lt, op_desc, &alpha, a, a_desc, b, b_desc, &beta, c, c_desc, c, c_desc,
      &heuristic.algo, workspace, workspace_bytes, stream));

  cublasLtMatmulPreferenceDestroy(pref);
  cublasLtMatrixLayoutDestroy(c_desc);
  cublasLtMatrixLayoutDestroy(b_desc);
  cublasLtMatrixLayoutDestroy(a_desc);
  cublasLtMatmulDescDestroy(op_desc);
}

}  // namespace veystrix::engine::cuda::kernels
