#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include <cublas_v2.h>
#include <cublasLt.h>
#include <cuda_runtime.h>

namespace veystrix::engine::cuda {

// Throw std::runtime_error with file/line/API context on any CUDA error.
void check_cuda_error(cudaError_t err, const char* expr, const char* file, int line);
void check_cublas_error(cublasStatus_t st, const char* expr, const char* file, int line);

#define VX_CUDA_CHECK(expr) \
  ::veystrix::engine::cuda::check_cuda_error((expr), #expr, __FILE__, __LINE__)

#define VX_CUBLAS_CHECK(expr) \
  ::veystrix::engine::cuda::check_cublas_error((expr), #expr, __FILE__, __LINE__)

enum class ComputePrecision : uint8_t {
  FP16 = 0,  // Turing (sm_75, e.g., T4) fallback: no native BF16 Tensor Cores
  BF16 = 1,  // Ampere+ (sm_80+, e.g., L4, RTX 30/40/50xx, A100)
};

struct DeviceCaps {
  int device_id = 0;
  std::string name;
  int sm_major = 0;
  int sm_minor = 0;
  int sm_arch = 0;  // major * 10 + minor (e.g., 75, 89, 120)
  size_t total_vram_bytes = 0;
  size_t free_vram_bytes = 0;
  bool native_bf16 = false;
  bool native_fp8 = false;
  ComputePrecision preferred_precision = ComputePrecision::FP16;
};

struct DeviceContext {
  DeviceCaps caps;
  cudaStream_t compute_stream = nullptr;
  cudaStream_t h2d_stream = nullptr;
  cudaStream_t d2h_stream = nullptr;
  cublasHandle_t cublas = nullptr;
  cublasLtHandle_t cublas_lt = nullptr;
  void* cublas_workspace = nullptr;
  size_t cublas_workspace_bytes = 32ULL * 1024 * 1024;  // 32 MiB
};

class CudaContext {
 public:
  CudaContext() = default;
  ~CudaContext();

  CudaContext(const CudaContext&) = delete;
  CudaContext& operator=(const CudaContext&) = delete;

  // Enumerate GPUs, detect WSL2, and initialize requested device IDs (empty = all visible).
  void init(const std::vector<int>& device_ids = {});
  void shutdown();

  bool is_initialized() const { return initialized_; }
  bool is_wsl2() const { return is_wsl2_; }
  size_t pinned_host_cap_bytes() const { return pinned_host_cap_bytes_; }
  bool allow_managed_memory() const { return !is_wsl2_; }

  int num_devices() const { return static_cast<int>(devices_.size()); }
  const DeviceContext& device(int idx = 0) const;
  DeviceContext& mutable_device(int idx = 0);

  void set_device(int idx) const;
  void synchronize(int idx = 0) const;
  void synchronize_all() const;

  // Allocate pinned host memory respecting WSL2 <= 1 GiB cap.
  // Falls back to std::aligned_alloc if cap is reached or under WSL2 bulk limit.
  void* alloc_host_pinned(size_t bytes, bool* out_is_pinned = nullptr);
  void free_host_pinned(void* ptr, size_t bytes, bool is_pinned);

  // Compute contiguous layer-split boundaries across num_devices() proportional to free VRAM.
  // Returns `num_devices() + 1` offsets (e.g., {0, 12, 24} for 24 layers across 2 GPUs).
  std::vector<int> compute_layer_splits(int num_layers) const;

  static bool detect_wsl2();

 private:
  bool initialized_ = false;
  bool is_wsl2_ = false;
  size_t pinned_host_cap_bytes_ = 0;  // 1 GiB on WSL2, 8 GiB on native Linux
  size_t pinned_host_used_bytes_ = 0;
  std::vector<DeviceContext> devices_;
};

}  // namespace veystrix::engine::cuda
