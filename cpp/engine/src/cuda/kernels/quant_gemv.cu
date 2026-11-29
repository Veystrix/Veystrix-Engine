#include "cuda/kernels/kernels.hpp"
#include "cuda/cuda_context.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <type_traits>
#include <unordered_map>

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
  const uint4* x_vec4 = reinterpret_cast<const uint4*>(x);

  float acc = 0.0f;
  if ((words_per_row & 1) == 0 && group_size >= 16 &&
      (reinterpret_cast<uintptr_t>(w_row) & 7u) == 0) {
    // Vectorized 64-bit weight load (16 nibbles) + 2x 128-bit x loads per iteration
    const int pairs_per_row = words_per_row / 2;
    const uint2* w_row2 = reinterpret_cast<const uint2*>(w_row);
    for (int pi = lane; pi < pairs_per_row; pi += 32) {
      const uint2 w2 = w_row2[pi];
      const int g = (pi * 16) / group_size;
      const float sc = to_f32(s_row[g]);
      const float bz = b_row ? to_f32(b_row[g]) : 0.0f;
      const uint4 xv0 = x_vec4[pi * 2 + 0];
      const uint4 xv1 = x_vec4[pi * 2 + 1];
      const T* xp0 = reinterpret_cast<const T*>(&xv0);
      const T* xp1 = reinterpret_cast<const T*>(&xv1);
      float dot_q = 0.0f;
      float sum_x = 0.0f;
      #pragma unroll
      for (int b = 0; b < 8; ++b) {
        const float v0 = to_f32(xp0[b]);
        const float v1 = to_f32(xp1[b]);
        dot_q += static_cast<float>((w2.x >> (b * 4)) & 0xFu) * v0 +
                 static_cast<float>((w2.y >> (b * 4)) & 0xFu) * v1;
        sum_x += v0 + v1;
      }
      acc += dot_q * sc + sum_x * bz;
    }
  } else {
    for (int wi = lane; wi < words_per_row; wi += 32) {
      uint32_t packed = w_row[wi];
      int k_base = wi * 8;
      int g = k_base / group_size;
      float sc = to_f32(s_row[g]);
      float bz = b_row ? to_f32(b_row[g]) : 0.0f;

      uint4 xv4 = x_vec4[wi];
      const T* xp = reinterpret_cast<const T*>(&xv4);
      float dot_q = 0.0f;
      float sum_x = 0.0f;
      #pragma unroll
      for (int b = 0; b < 8; ++b) {
        float q = static_cast<float>((packed >> (b * 4)) & 0xFu);
        float xv = to_f32(xp[b]);
        dot_q += q * xv;
        sum_x += xv;
      }
      acc += dot_q * sc + sum_x * bz;
    }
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

// Decode two 4-bit FP4 E2M1 nibbles (packed in low 8 bits) directly into a __half2 for __hfma2.
__device__ __forceinline__ __half2 decode_fp4_pair_h2(uint32_t byte_val) {
  static constexpr uint16_t kHalfBits[16] = {
      0x0000u, 0x3800u, 0x3C00u, 0x3E00u, 0x4000u, 0x4200u, 0x4400u, 0x4600u,
      0x8000u, 0xB800u, 0xBC00u, 0xBE00u, 0xC000u, 0xC200u, 0xC400u, 0xC600u,
  };
  const uint32_t packed = static_cast<uint32_t>(kHalfBits[byte_val & 0xFu]) |
                          (static_cast<uint32_t>(kHalfBits[(byte_val >> 4) & 0xFu]) << 16);
  return *reinterpret_cast<const __half2*>(&packed);
}

// Fast bit-exact FP8 E4M3FN -> FP32 (no ldexpf software call).
__device__ __forceinline__ float decode_fp8_e4m3fn(uint8_t bits) {
  const uint32_t e = (bits >> 3) & 0xFu;
  const uint32_t m = bits & 0x7u;
  if (e == 0) {
    float v = static_cast<float>(m) * (1.0f / 512.0f);
    return (bits & 0x80u) ? -v : v;
  }
  if (e == 15 && m == 7) {
    return 0.0f;  // NaN guard
  }
  const uint32_t fbits = ((static_cast<uint32_t>(bits) & 0x80u) << 24) |
                         ((e + 120u) << 23) | (m << 20);
  return __uint_as_float(fbits);
}

// Warp-per-row NVFP4 (FP4 E2M1 + FP8 E4M3FN block scales, group_size=16) GEMV.
// Vectorized fast path for group_size == 16: 1 uint2 (8B = 16 nibbles) + 2 uint4 x-loads + 1 FP8 scale per group.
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
  if (group_size == 16 && (in_features & 15) == 0 &&
      (reinterpret_cast<uintptr_t>(w_row) & 7u) == 0 &&
      (reinterpret_cast<uintptr_t>(x) & 15u) == 0) {
    const uint2* w_g = reinterpret_cast<const uint2*>(w_row);
    const uint4* x_v = reinterpret_cast<const uint4*>(x);
    for (int g = lane; g < groups_per_row; g += 32) {
      const uint2 w8 = w_g[g];
      const float sc = decode_fp8_e4m3fn(s_row[g]);
      const uint4 xv0 = x_v[g * 2 + 0];
      const uint4 xv1 = x_v[g * 2 + 1];
      const T* xp0 = reinterpret_cast<const T*>(&xv0);
      const T* xp1 = reinterpret_cast<const T*>(&xv1);
      float gdot = 0.0f;
      if constexpr (std::is_same_v<T, __half>) {
        const __half2* xh0 = reinterpret_cast<const __half2*>(&xv0);
        const __half2* xh1 = reinterpret_cast<const __half2*>(&xv1);
        __half2 a2 = __float2half2_rn(0.0f);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
          a2 = __hfma2(decode_fp4_pair_h2(w8.x >> (i * 8)), xh0[i], a2);
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
          a2 = __hfma2(decode_fp4_pair_h2(w8.y >> (i * 8)), xh1[i], a2);
        }
        gdot = __half2float(a2.x) + __half2float(a2.y);
      } else {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
          gdot += decode_fp4_e2m1((w8.x >> (i * 4)) & 0xFu) * to_f32(xp0[i]);
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
          gdot += decode_fp4_e2m1((w8.y >> (i * 4)) & 0xFu) * to_f32(xp1[i]);
        }
      }
      acc += gdot * sc;
    }
  } else {
    for (int bi = lane; bi < bytes_per_row; bi += 32) {
      uint8_t packed = w_row[bi];
      int k0 = bi * 2;
      int g = k0 / group_size;
      float sc = decode_fp8_e4m3fn(s_row[g]);
      float w0 = decode_fp4_e2m1(packed & 0xFu) * sc;
      float w1 = decode_fp4_e2m1(packed >> 4) * sc;
      acc += w0 * to_f32(x[k0]) + w1 * to_f32(x[k0 + 1]);
    }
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
  const uint2* x_vec2 = reinterpret_cast<const uint2*>(x);

  float acc = 0.0f;
  if ((words_per_row & 3) == 0 && group_size >= 16 &&
      (reinterpret_cast<uintptr_t>(w_row) & 15u) == 0 &&
      (reinterpret_cast<uintptr_t>(x) & 15u) == 0) {
    // Vectorized 128-bit Q8 load (16 weights) + 2x 128-bit x loads per iteration (4x fewer scale/bias loads)
    const int quads_per_row = words_per_row / 4;
    const uint4* w_row4 = reinterpret_cast<const uint4*>(w_row);
    const uint4* x_vec4 = reinterpret_cast<const uint4*>(x);
    for (int qi = lane; qi < quads_per_row; qi += 32) {
      const uint4 w4 = w_row4[qi];
      const int g = (qi * 16) / group_size;
      const float sc = to_f32(s_row[g]);
      const float bz = b_row ? to_f32(b_row[g]) : 0.0f;
      const uint4 xv0 = x_vec4[qi * 2 + 0];
      const uint4 xv1 = x_vec4[qi * 2 + 1];
      const T* xp0 = reinterpret_cast<const T*>(&xv0);
      const T* xp1 = reinterpret_cast<const T*>(&xv1);
      float dot_q = 0.0f;
      float sum_x = 0.0f;
      #pragma unroll
      for (int b = 0; b < 4; ++b) {
        const float v0 = to_f32(xp0[b]);
        const float v1 = to_f32(xp0[4 + b]);
        const float v2 = to_f32(xp1[b]);
        const float v3 = to_f32(xp1[4 + b]);
        dot_q += static_cast<float>((w4.x >> (b * 8)) & 0xFFu) * v0 +
                 static_cast<float>((w4.y >> (b * 8)) & 0xFFu) * v1 +
                 static_cast<float>((w4.z >> (b * 8)) & 0xFFu) * v2 +
                 static_cast<float>((w4.w >> (b * 8)) & 0xFFu) * v3;
        sum_x += v0 + v1 + v2 + v3;
      }
      acc += dot_q * sc + sum_x * bz;
    }
  } else {
    for (int wi = lane; wi < words_per_row; wi += 32) {
      uint32_t packed = w_row[wi];
      int k_base = wi * 4;
      int g = k_base / group_size;
      float sc = to_f32(s_row[g]);
      float bz = b_row ? to_f32(b_row[g]) : 0.0f;

      uint2 xv2 = x_vec2[wi];
      const T* xp = reinterpret_cast<const T*>(&xv2);
      float dot_q = 0.0f;
      float sum_x = 0.0f;
      #pragma unroll
      for (int b = 0; b < 4; ++b) {
        float q = static_cast<float>((packed >> (b * 8)) & 0xFFu);
        float xv = to_f32(xp[b]);
        dot_q += q * xv;
        sum_x += xv;
      }
      acc += dot_q * sc + sum_x * bz;
    }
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
  uint4 o;
  T* dst = reinterpret_cast<T*>(&o);
  #pragma unroll
  for (int b = 0; b < 8; ++b) {
    float q = static_cast<float>((packed >> (b * 4)) & 0xFu);
    dst[b] = from_f32<T>(q * sc + bz);
  }
  reinterpret_cast<uint4*>(out)[idx] = o;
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
  uint2 o;
  T* dst = reinterpret_cast<T*>(&o);
  #pragma unroll
  for (int b = 0; b < 4; ++b) {
    float q = static_cast<float>((packed >> (b * 8)) & 0xFFu);
    dst[b] = from_f32<T>(q * sc + bz);
  }
  reinterpret_cast<uint2*>(out)[idx] = o;
}

// Vectorized NVFP4 dequant for group_size == 16: 1 thread = 1 full group of 16 weights
// (1 uint2 read + 1 FP8 scale decode + 2 uint4 coalesced 128-bit stores).
template <typename T>
__global__ void dequant_nvfp4_g16_kernel(const uint2* __restrict__ w_packed_u2,
                                         const uint8_t* __restrict__ scales_e4m3,
                                         uint4* __restrict__ out_u4,
                                         size_t total_groups,
                                         float global_scale) {
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total_groups) return;
  const uint2 w8 = w_packed_u2[idx];
  const float sc = decode_fp8_e4m3fn(scales_e4m3[idx]) * global_scale;
  uint4 o0, o1;
  T* p0 = reinterpret_cast<T*>(&o0);
  T* p1 = reinterpret_cast<T*>(&o1);
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    p0[i] = from_f32<T>(decode_fp4_e2m1((w8.x >> (i * 4)) & 0xFu) * sc);
    p1[i] = from_f32<T>(decode_fp4_e2m1((w8.y >> (i * 4)) & 0xFu) * sc);
  }
  out_u4[idx * 2 + 0] = o0;
  out_u4[idx * 2 + 1] = o1;
}

// Generic NVFP4 dequant fallback for group_size != 16.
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
  const int threads = 256;
  if (group_size == 16 && (in_features & 15) == 0 &&
      (reinterpret_cast<uintptr_t>(w_packed_u8) & 7u) == 0 &&
      (reinterpret_cast<uintptr_t>(out_16) & 15u) == 0) {
    const size_t total_groups = static_cast<size_t>(out_features) * (in_features / 16);
    const int grid = static_cast<int>((total_groups + threads - 1) / threads);
    if (is_bf16) {
      dequant_nvfp4_g16_kernel<__nv_bfloat16><<<grid, threads, 0, stream>>>(
          static_cast<const uint2*>(w_packed_u8),
          static_cast<const uint8_t*>(scales_e4m3),
          static_cast<uint4*>(out_16), total_groups, global_scale);
    } else {
      dequant_nvfp4_g16_kernel<__half><<<grid, threads, 0, stream>>>(
          static_cast<const uint2*>(w_packed_u8),
          static_cast<const uint8_t*>(scales_e4m3),
          static_cast<uint4*>(out_16), total_groups, global_scale);
    }
    return;
  }
  const size_t total_bytes = static_cast<size_t>(out_features) * (in_features / 2);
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

namespace {

struct LtPlanKey {
  uintptr_t lt_handle;
  int m, n, k;
  uint8_t is_bf16;
  bool operator==(const LtPlanKey& o) const {
    return lt_handle == o.lt_handle && m == o.m && n == o.n && k == o.k && is_bf16 == o.is_bf16;
  }
};

struct LtPlanKeyHash {
  size_t operator()(const LtPlanKey& x) const noexcept {
    size_t h = std::hash<uintptr_t>{}(x.lt_handle);
    h ^= static_cast<size_t>(x.m) * 2654435761u + 0x9e3779b9u + (h << 6) + (h >> 2);
    h ^= static_cast<size_t>(x.n) * 2246822519u + 0x9e3779b9u + (h << 6) + (h >> 2);
    h ^= static_cast<size_t>(x.k) * 3266489917u + 0x9e3779b9u + (h << 6) + (h >> 2);
    h ^= static_cast<size_t>(x.is_bf16);
    return h;
  }
};

struct CachedLtPlan {
  cublasLtMatmulDesc_t op_desc = nullptr;
  cublasLtMatrixLayout_t a_desc = nullptr;
  cublasLtMatrixLayout_t b_desc = nullptr;
  cublasLtMatrixLayout_t c_desc = nullptr;
  cublasLtMatmulAlgo_t algo{};
  ~CachedLtPlan() {
    if (c_desc) cublasLtMatrixLayoutDestroy(c_desc);
    if (b_desc) cublasLtMatrixLayoutDestroy(b_desc);
    if (a_desc) cublasLtMatrixLayoutDestroy(a_desc);
    if (op_desc) cublasLtMatmulDescDestroy(op_desc);
  }
};

std::mutex g_lt_cache_mu;
std::unordered_map<LtPlanKey, std::shared_ptr<CachedLtPlan>, LtPlanKeyHash> g_lt_cache;

}  // namespace

void launch_dense_gemm(cublasLtHandle_t lt, void* workspace, size_t workspace_bytes,
                       const void* a, const void* b, void* c,
                       int m, int n, int k, bool is_bf16, cudaStream_t stream) {
  if (m <= 0 || n <= 0 || k <= 0) return;

  LtPlanKey key{reinterpret_cast<uintptr_t>(lt), m, n, k, static_cast<uint8_t>(is_bf16 ? 1 : 0)};
  std::shared_ptr<CachedLtPlan> plan;
  {
    std::lock_guard<std::mutex> lk(g_lt_cache_mu);
    if (auto it = g_lt_cache.find(key); it != g_lt_cache.end()) {
      plan = it->second;
    }
  }

  if (!plan) {
    plan = std::make_shared<CachedLtPlan>();
    cudaDataType_t dtype = is_bf16 ? CUDA_R_16BF : CUDA_R_16F;
    cublasLtMatmulPreference_t pref = nullptr;

    VX_CUBLAS_CHECK(cublasLtMatmulDescCreate(&plan->op_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    cublasOperation_t transa = CUBLAS_OP_T;
    cublasOperation_t transb = CUBLAS_OP_N;
    VX_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(plan->op_desc, CUBLASLT_MATMUL_DESC_TRANSA, &transa, sizeof(transa)));
    VX_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(plan->op_desc, CUBLASLT_MATMUL_DESC_TRANSB, &transb, sizeof(transb)));

    VX_CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&plan->a_desc, dtype, k, m, k));
    VX_CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&plan->b_desc, dtype, k, n, k));
    VX_CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&plan->c_desc, dtype, m, n, m));

    VX_CUBLAS_CHECK(cublasLtMatmulPreferenceCreate(&pref));
    VX_CUBLAS_CHECK(cublasLtMatmulPreferenceSetAttribute(
        pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &workspace_bytes, sizeof(workspace_bytes)));

    cublasLtMatmulHeuristicResult_t heuristic{};
    int returned = 0;
    VX_CUBLAS_CHECK(cublasLtMatmulAlgoGetHeuristic(
        lt, plan->op_desc, plan->a_desc, plan->b_desc, plan->c_desc, plan->c_desc,
        pref, 1, &heuristic, &returned));
    cublasLtMatmulPreferenceDestroy(pref);

    if (returned == 0) {
      throw std::runtime_error("cublasLtMatmulAlgoGetHeuristic returned 0 algorithms");
    }
    plan->algo = heuristic.algo;

    std::lock_guard<std::mutex> lk(g_lt_cache_mu);
    if (g_lt_cache.size() > 4096) {
      g_lt_cache.clear();
    }
    g_lt_cache[key] = plan;
  }

  float alpha = 1.0f, beta = 0.0f;
  VX_CUBLAS_CHECK(cublasLtMatmul(
      lt, plan->op_desc, &alpha, a, plan->a_desc, b, plan->b_desc, &beta, c, plan->c_desc, c, plan->c_desc,
      &plan->algo, workspace, workspace_bytes, stream));
}

namespace {

// Fused GPU-side 1-token MoE W13 (interleaved gate+up) + softcap SwiGLU for NVFP4 g=16.
// 1 warp computes BOTH gate (row 2*i) and up (row 2*i+1), sharing x loads in registers.
template <typename T>
__global__ void fused_moe_w13_swiglu_nvfp4_kernel(
    const ResidentExpertPtrs* __restrict__ experts, int num_experts,
    const int* __restrict__ topk_ids,
    const T* __restrict__ x, T* __restrict__ act_out,
    int hidden_size, int inter_size,
    float gate_softcap, float up_softcap,
    int ep_world, int ep_rank) {
  const int k = blockIdx.y;
  const int eid = topk_ids[k];
  if (eid < 0 || eid >= num_experts) return;
  if (ep_world > 1 && (((eid % ep_world) + ep_world) % ep_world) != ep_rank) return;

  const ResidentExpertPtrs ep = experts[eid];
  if (!ep.gate_w || !ep.gate_s) return;

  // Cooperatively preload x into shared memory (shared across all 4 warps in block)
  __shared__ T smem_x[4096];
  const uint4* x_v = reinterpret_cast<const uint4*>(x);
  if (hidden_size <= 4096) {
    const int tid = threadIdx.y * 32 + threadIdx.x;
    const int n_v4 = hidden_size / 8;
    uint4* sx4 = reinterpret_cast<uint4*>(smem_x);
    for (int v = tid; v < n_v4; v += 128) {
      sx4[v] = x_v[v];
    }
    __syncthreads();
    x_v = reinterpret_cast<const uint4*>(smem_x);
  }

  const int i = blockIdx.x * blockDim.y + threadIdx.y;
  if (i >= inter_size) return;

  const int lane = threadIdx.x;
  const int groups_per_row = hidden_size / 16;
  const size_t row_bytes = static_cast<size_t>(hidden_size / 2);
  const uint8_t* w_base = static_cast<const uint8_t*>(ep.gate_w);
  const uint8_t* s_base = static_cast<const uint8_t*>(ep.gate_s);

  const uint2* wg_row = reinterpret_cast<const uint2*>(w_base + static_cast<size_t>(2 * i) * row_bytes);
  const uint2* wu_row = reinterpret_cast<const uint2*>(w_base + static_cast<size_t>(2 * i + 1) * row_bytes);
  const uint8_t* sg_row = s_base + static_cast<size_t>(2 * i) * groups_per_row;
  const uint8_t* su_row = s_base + static_cast<size_t>(2 * i + 1) * groups_per_row;

  float acc_g = 0.0f;
  float acc_u = 0.0f;
  for (int g = lane; g < groups_per_row; g += 32) {
    const uint4 xv0 = x_v[g * 2 + 0];
    const uint4 xv1 = x_v[g * 2 + 1];
    const T* xp0 = reinterpret_cast<const T*>(&xv0);
    const T* xp1 = reinterpret_cast<const T*>(&xv1);

    const uint2 wg8 = wg_row[g];
    const uint2 wu8 = wu_row[g];
    const float scg = decode_fp8_e4m3fn(sg_row[g]);
    const float scu = decode_fp8_e4m3fn(su_row[g]);

    float dg = 0.0f;
    float du = 0.0f;
    if constexpr (std::is_same_v<T, __half>) {
      const __half2* xh0 = reinterpret_cast<const __half2*>(&xv0);
      const __half2* xh1 = reinterpret_cast<const __half2*>(&xv1);
      __half2 ag2 = __float2half2_rn(0.0f);
      __half2 au2 = __float2half2_rn(0.0f);
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        const __half2 x0 = xh0[j];
        ag2 = __hfma2(decode_fp4_pair_h2(wg8.x >> (j * 8)), x0, ag2);
        au2 = __hfma2(decode_fp4_pair_h2(wu8.x >> (j * 8)), x0, au2);
      }
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        const __half2 x1 = xh1[j];
        ag2 = __hfma2(decode_fp4_pair_h2(wg8.y >> (j * 8)), x1, ag2);
        au2 = __hfma2(decode_fp4_pair_h2(wu8.y >> (j * 8)), x1, au2);
      }
      dg = __half2float(ag2.x) + __half2float(ag2.y);
      du = __half2float(au2.x) + __half2float(au2.y);
    } else {
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        const float x0 = to_f32(xp0[j]);
        dg += decode_fp4_e2m1((wg8.x >> (j * 4)) & 0xFu) * x0;
        du += decode_fp4_e2m1((wu8.x >> (j * 4)) & 0xFu) * x0;
      }
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        const float x1 = to_f32(xp1[j]);
        dg += decode_fp4_e2m1((wg8.y >> (j * 4)) & 0xFu) * x1;
        du += decode_fp4_e2m1((wu8.y >> (j * 4)) & 0xFu) * x1;
      }
    }
    acc_g += dg * scg;
    acc_u += du * scu;
  }

  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    acc_g += __shfl_down_sync(0xFFFFFFFFu, acc_g, off);
    acc_u += __shfl_down_sync(0xFFFFFFFFu, acc_u, off);
  }
  if (lane == 0) {
    const float gv = acc_g * ep.w13_scale;
    const float uv = acc_u * ep.w13_scale;
    const float sig = 1.0f / (1.0f + expf(-gv));
    const float g_cap = (gate_softcap > 0.0f) ? (gate_softcap * tanhf(gv / gate_softcap)) : gv;
    const float u_cap = (up_softcap > 0.0f) ? (up_softcap * tanhf(uv / up_softcap)) : uv;
    act_out[static_cast<size_t>(k) * inter_size + i] = from_f32<T>((g_cap * sig) * u_cap);
  }
}

// Fused GPU-side 1-token MoE W13 (interleaved gate+up) + softcap SwiGLU for Affine Q4.
template <typename T>
__global__ void fused_moe_w13_swiglu_q4_kernel(
    const ResidentExpertPtrs* __restrict__ experts, int num_experts,
    const int* __restrict__ topk_ids,
    const T* __restrict__ x, T* __restrict__ act_out,
    int hidden_size, int inter_size, int group_size,
    float gate_softcap, float up_softcap,
    int ep_world, int ep_rank) {
  const int k = blockIdx.y;
  const int i = blockIdx.x * blockDim.y + threadIdx.y;
  if (i >= inter_size) return;

  const int eid = topk_ids[k];
  if (eid < 0 || eid >= num_experts) return;
  if (ep_world > 1 && (((eid % ep_world) + ep_world) % ep_world) != ep_rank) return;

  const ResidentExpertPtrs ep = experts[eid];
  if (!ep.gate_w || !ep.gate_s) return;

  const int lane = threadIdx.x;
  const int words_per_row = hidden_size / 8;
  const int groups_per_row = hidden_size / group_size;
  const uint32_t* w_base = static_cast<const uint32_t*>(ep.gate_w);
  const T* s_base = static_cast<const T*>(ep.gate_s);
  const T* b_base = static_cast<const T*>(ep.gate_b);

  const uint32_t* wg_row = w_base + static_cast<size_t>(2 * i) * words_per_row;
  const uint32_t* wu_row = w_base + static_cast<size_t>(2 * i + 1) * words_per_row;
  const T* sg_row = s_base + static_cast<size_t>(2 * i) * groups_per_row;
  const T* su_row = s_base + static_cast<size_t>(2 * i + 1) * groups_per_row;
  const T* bg_row = b_base ? (b_base + static_cast<size_t>(2 * i) * groups_per_row) : nullptr;
  const T* bu_row = b_base ? (b_base + static_cast<size_t>(2 * i + 1) * groups_per_row) : nullptr;
  const uint4* x_v = reinterpret_cast<const uint4*>(x);

  float acc_g = 0.0f;
  float acc_u = 0.0f;
  for (int wi = lane; wi < words_per_row; wi += 32) {
    const uint4 xv4 = x_v[wi];
    const T* xp = reinterpret_cast<const T*>(&xv4);
    const int g = (wi * 8) / group_size;
    const uint32_t pg = wg_row[wi];
    const uint32_t pu = wu_row[wi];
    const float scg = to_f32(sg_row[g]);
    const float scu = to_f32(su_row[g]);
    const float bzg = bg_row ? to_f32(bg_row[g]) : 0.0f;
    const float bzu = bu_row ? to_f32(bu_row[g]) : 0.0f;

    float dq_g = 0.0f;
    float dq_u = 0.0f;
    float sum_x = 0.0f;
    #pragma unroll
    for (int b = 0; b < 8; ++b) {
      const float xv = to_f32(xp[b]);
      dq_g += static_cast<float>((pg >> (b * 4)) & 0xFu) * xv;
      dq_u += static_cast<float>((pu >> (b * 4)) & 0xFu) * xv;
      sum_x += xv;
    }
    acc_g += dq_g * scg + sum_x * bzg;
    acc_u += dq_u * scu + sum_x * bzu;
  }

  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    acc_g += __shfl_down_sync(0xFFFFFFFFu, acc_g, off);
    acc_u += __shfl_down_sync(0xFFFFFFFFu, acc_u, off);
  }
  if (lane == 0) {
    const float gv = acc_g * ep.w13_scale;
    const float uv = acc_u * ep.w13_scale;
    const float sig = 1.0f / (1.0f + expf(-gv));
    const float g_cap = (gate_softcap > 0.0f) ? (gate_softcap * tanhf(gv / gate_softcap)) : gv;
    const float u_cap = (up_softcap > 0.0f) ? (up_softcap * tanhf(uv / up_softcap)) : uv;
    act_out[static_cast<size_t>(k) * inter_size + i] = from_f32<T>((g_cap * sig) * u_cap);
  }
}

// Fused GPU-side 1-token MoE W2 + router-weighted sum across top_k experts for NVFP4 g=16.
// Half-warp (16 threads) per row -> 90% lane utilization for inter_size=1152 (72 groups / 16 = 4.5 iters).
template <typename T>
__global__ void fused_moe_w2_accum_nvfp4_kernel(
    const ResidentExpertPtrs* __restrict__ experts, int num_experts,
    const int* __restrict__ topk_ids, const float* __restrict__ topk_wts, int top_k,
    const T* __restrict__ act_in, T* __restrict__ out_16, float* __restrict__ out_f32,
    int hidden_size, int inter_size,
    int ep_world, int ep_rank) {
  const int row = blockIdx.x * blockDim.y + threadIdx.y;
  if (row >= hidden_size) return;

  const int lane = threadIdx.x;  // [0..15]
  const int groups_per_row = inter_size / 16;
  const size_t row_bytes = static_cast<size_t>(inter_size / 2);

  float total_acc = 0.0f;
  for (int k = 0; k < top_k; ++k) {
    const int eid = topk_ids[k];
    if (eid < 0 || eid >= num_experts) continue;
    if (ep_world > 1 && (((eid % ep_world) + ep_world) % ep_world) != ep_rank) continue;
    const ResidentExpertPtrs ep = experts[eid];
    if (!ep.down_w || !ep.down_s) continue;

    const uint2* w_row = reinterpret_cast<const uint2*>(
        static_cast<const uint8_t*>(ep.down_w) + static_cast<size_t>(row) * row_bytes);
    const uint8_t* s_row =
        static_cast<const uint8_t*>(ep.down_s) + static_cast<size_t>(row) * groups_per_row;
    const uint4* a_v = reinterpret_cast<const uint4*>(act_in + static_cast<size_t>(k) * inter_size);

    float acc = 0.0f;
    for (int g = lane; g < groups_per_row; g += 16) {
      const uint2 w8 = w_row[g];
      const float sc = decode_fp8_e4m3fn(s_row[g]);
      const uint4 av0 = a_v[g * 2 + 0];
      const uint4 av1 = a_v[g * 2 + 1];
      const T* ap0 = reinterpret_cast<const T*>(&av0);
      const T* ap1 = reinterpret_cast<const T*>(&av1);
      float gdot = 0.0f;
      if constexpr (std::is_same_v<T, __half>) {
        const __half2* ah0 = reinterpret_cast<const __half2*>(&av0);
        const __half2* ah1 = reinterpret_cast<const __half2*>(&av1);
        __half2 a2 = __float2half2_rn(0.0f);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
          a2 = __hfma2(decode_fp4_pair_h2(w8.x >> (j * 8)), ah0[j], a2);
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
          a2 = __hfma2(decode_fp4_pair_h2(w8.y >> (j * 8)), ah1[j], a2);
        }
        gdot = __half2float(a2.x) + __half2float(a2.y);
      } else {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
          gdot += decode_fp4_e2m1((w8.x >> (j * 4)) & 0xFu) * to_f32(ap0[j]);
        }
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
          gdot += decode_fp4_e2m1((w8.y >> (j * 4)) & 0xFu) * to_f32(ap1[j]);
        }
      }
      acc += gdot * sc;
    }
    total_acc += acc * (topk_wts[k] * ep.w2_scale);
  }

  #pragma unroll
  for (int off = 8; off > 0; off >>= 1) {
    total_acc += __shfl_down_sync(0xFFFFFFFFu, total_acc, off, 16);
  }
  if (lane == 0) {
    if (out_f32) {
      out_f32[row] = total_acc;
    } else {
      out_16[row] = from_f32<T>(total_acc);
    }
  }
}

// Fused GPU-side 1-token MoE W2 + router-weighted sum across top_k experts for Affine Q4.
template <typename T>
__global__ void fused_moe_w2_accum_q4_kernel(
    const ResidentExpertPtrs* __restrict__ experts, int num_experts,
    const int* __restrict__ topk_ids, const float* __restrict__ topk_wts, int top_k,
    const T* __restrict__ act_in, T* __restrict__ out_16, float* __restrict__ out_f32,
    int hidden_size, int inter_size, int group_size,
    int ep_world, int ep_rank) {
  const int row = blockIdx.x * blockDim.y + threadIdx.y;
  if (row >= hidden_size) return;

  const int lane = threadIdx.x;
  const int words_per_row = inter_size / 8;
  const int groups_per_row = inter_size / group_size;

  float total_acc = 0.0f;
  for (int k = 0; k < top_k; ++k) {
    const int eid = topk_ids[k];
    if (eid < 0 || eid >= num_experts) continue;
    if (ep_world > 1 && (((eid % ep_world) + ep_world) % ep_world) != ep_rank) continue;
    const ResidentExpertPtrs ep = experts[eid];
    if (!ep.down_w || !ep.down_s) continue;

    const uint32_t* w_row = static_cast<const uint32_t*>(ep.down_w) + static_cast<size_t>(row) * words_per_row;
    const T* s_row = static_cast<const T*>(ep.down_s) + static_cast<size_t>(row) * groups_per_row;
    const T* b_row = ep.down_b ? (static_cast<const T*>(ep.down_b) + static_cast<size_t>(row) * groups_per_row) : nullptr;
    const uint4* a_v = reinterpret_cast<const uint4*>(act_in + static_cast<size_t>(k) * inter_size);

    float acc = 0.0f;
    for (int wi = lane; wi < words_per_row; wi += 32) {
      const uint32_t packed = w_row[wi];
      const int g = (wi * 8) / group_size;
      const float sc = to_f32(s_row[g]);
      const float bz = b_row ? to_f32(b_row[g]) : 0.0f;
      const uint4 av4 = a_v[wi];
      const T* ap = reinterpret_cast<const T*>(&av4);
      float dq = 0.0f;
      float sum_a = 0.0f;
      #pragma unroll
      for (int b = 0; b < 8; ++b) {
        const float av = to_f32(ap[b]);
        dq += static_cast<float>((packed >> (b * 4)) & 0xFu) * av;
        sum_a += av;
      }
      acc += dq * sc + sum_a * bz;
    }
    total_acc += acc * (topk_wts[k] * ep.w2_scale);
  }

  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    total_acc += __shfl_down_sync(0xFFFFFFFFu, total_acc, off);
  }
  if (lane == 0) {
    if (out_f32) {
      out_f32[row] = total_acc;
    } else {
      out_16[row] = from_f32<T>(total_acc);
    }
  }
}

}  // namespace

void launch_fused_moe_1tok(const ResidentExpertPtrs* d_experts, int num_experts,
                           const int* d_topk_ids, const float* d_topk_wts, int top_k,
                           const void* d_x, void* d_act_scratch,
                           void* out_16, float* out_f32,
                           int hidden_size, int inter_size,
                           bool is_nvfp4, int group_size,
                           float gate_softcap, float up_softcap,
                           int ep_world, int ep_rank,
                           bool is_bf16, cudaStream_t stream) {
  if (top_k <= 0 || hidden_size <= 0 || inter_size <= 0) return;
  dim3 block(32, 4);
  dim3 grid_w13((inter_size + 3) / 4, top_k);
  int grid_w2 = (hidden_size + 3) / 4;

  if (is_nvfp4) {
    dim3 block_w2(16, 8);
    int grid_w2_hw = (hidden_size + 7) / 8;
    if (is_bf16) {
      fused_moe_w13_swiglu_nvfp4_kernel<__nv_bfloat16><<<grid_w13, block, 0, stream>>>(
          d_experts, num_experts, d_topk_ids,
          static_cast<const __nv_bfloat16*>(d_x), static_cast<__nv_bfloat16*>(d_act_scratch),
          hidden_size, inter_size, gate_softcap, up_softcap, ep_world, ep_rank);
      fused_moe_w2_accum_nvfp4_kernel<__nv_bfloat16><<<grid_w2_hw, block_w2, 0, stream>>>(
          d_experts, num_experts, d_topk_ids, d_topk_wts, top_k,
          static_cast<const __nv_bfloat16*>(d_act_scratch), static_cast<__nv_bfloat16*>(out_16), out_f32,
          hidden_size, inter_size, ep_world, ep_rank);
    } else {
      fused_moe_w13_swiglu_nvfp4_kernel<__half><<<grid_w13, block, 0, stream>>>(
          d_experts, num_experts, d_topk_ids,
          static_cast<const __half*>(d_x), static_cast<__half*>(d_act_scratch),
          hidden_size, inter_size, gate_softcap, up_softcap, ep_world, ep_rank);
      fused_moe_w2_accum_nvfp4_kernel<__half><<<grid_w2_hw, block_w2, 0, stream>>>(
          d_experts, num_experts, d_topk_ids, d_topk_wts, top_k,
          static_cast<const __half*>(d_act_scratch), static_cast<__half*>(out_16), out_f32,
          hidden_size, inter_size, ep_world, ep_rank);
    }
  } else {
    if (is_bf16) {
      fused_moe_w13_swiglu_q4_kernel<__nv_bfloat16><<<grid_w13, block, 0, stream>>>(
          d_experts, num_experts, d_topk_ids,
          static_cast<const __nv_bfloat16*>(d_x), static_cast<__nv_bfloat16*>(d_act_scratch),
          hidden_size, inter_size, group_size, gate_softcap, up_softcap, ep_world, ep_rank);
      fused_moe_w2_accum_q4_kernel<__nv_bfloat16><<<grid_w2, block, 0, stream>>>(
          d_experts, num_experts, d_topk_ids, d_topk_wts, top_k,
          static_cast<const __nv_bfloat16*>(d_act_scratch), static_cast<__nv_bfloat16*>(out_16), out_f32,
          hidden_size, inter_size, group_size, ep_world, ep_rank);
    } else {
      fused_moe_w13_swiglu_q4_kernel<__half><<<grid_w13, block, 0, stream>>>(
          d_experts, num_experts, d_topk_ids,
          static_cast<const __half*>(d_x), static_cast<__half*>(d_act_scratch),
          hidden_size, inter_size, group_size, gate_softcap, up_softcap, ep_world, ep_rank);
      fused_moe_w2_accum_q4_kernel<__half><<<grid_w2, block, 0, stream>>>(
          d_experts, num_experts, d_topk_ids, d_topk_wts, top_k,
          static_cast<const __half*>(d_act_scratch), static_cast<__half*>(out_16), out_f32,
          hidden_size, inter_size, group_size, ep_world, ep_rank);
    }
  }
}

}  // namespace veystrix::engine::cuda::kernels
