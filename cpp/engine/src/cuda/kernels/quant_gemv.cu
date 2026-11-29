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
