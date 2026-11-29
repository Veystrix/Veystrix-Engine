#include "cuda/cuda_context.hpp"

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <numeric>
#include <sstream>
#include <stdexcept>

namespace veystrix::engine::cuda {

void check_cuda_error(cudaError_t err, const char* expr, const char* file, int line) {
  if (err == cudaSuccess) return;
  std::ostringstream oss;
  oss << "CUDA error at " << file << ":" << line << " in `" << expr
      << "`: " << cudaGetErrorName(err) << " (" << cudaGetErrorString(err) << ")";
  throw std::runtime_error(oss.str());
}

void check_cublas_error(cublasStatus_t st, const char* expr, const char* file, int line) {
  if (st == CUBLAS_STATUS_SUCCESS) return;
  std::ostringstream oss;
  oss << "cuBLAS error at " << file << ":" << line << " in `" << expr
      << "`: status=" << static_cast<int>(st);
  throw std::runtime_error(oss.str());
}

bool CudaContext::detect_wsl2() {
  std::error_code ec;
  return std::filesystem::exists("/proc/sys/fs/binfmt_misc/WSLInterop", ec);
}

CudaContext::~CudaContext() {
  shutdown();
}

void CudaContext::init(const std::vector<int>& device_ids) {
  if (initialized_) return;

  is_wsl2_ = detect_wsl2();
  // WSL2 guard: cap cudaHostAlloc to <= 1 GiB to avoid WDDM page-table thrashing.
  pinned_host_cap_bytes_ = is_wsl2_ ? (1ULL << 30) : (16ULL << 30);
  pinned_host_used_bytes_ = 0;

  int count = 0;
  VX_CUDA_CHECK(cudaGetDeviceCount(&count));
  if (count <= 0) {
    throw std::runtime_error("CudaContext::init: no CUDA devices visible");
  }

  std::vector<int> target_ids = device_ids;
  if (target_ids.empty()) {
    target_ids.resize(count);
    std::iota(target_ids.begin(), target_ids.end(), 0);
  }

  devices_.reserve(target_ids.size());
  for (int dev_id : target_ids) {
    if (dev_id < 0 || dev_id >= count) {
      throw std::runtime_error("CudaContext::init: invalid device id");
    }
    VX_CUDA_CHECK(cudaSetDevice(dev_id));

    cudaDeviceProp prop{};
    VX_CUDA_CHECK(cudaGetDeviceProperties(&prop, dev_id));

    size_t free_b = 0, total_b = 0;
    VX_CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));

    DeviceContext ctx;
    ctx.caps.device_id = dev_id;
    ctx.caps.name = prop.name;
    ctx.caps.sm_major = prop.major;
    ctx.caps.sm_minor = prop.minor;
    ctx.caps.sm_arch = prop.major * 10 + prop.minor;
    ctx.caps.total_vram_bytes = total_b;
    ctx.caps.free_vram_bytes = free_b;
    // Ampere (sm_80) and newer have native BF16 Tensor Cores; Turing (sm_75) uses FP16.
    ctx.caps.native_bf16 = (prop.major >= 8);
    ctx.caps.native_fp8 = (ctx.caps.sm_arch >= 89);
    ctx.caps.preferred_precision =
        ctx.caps.native_bf16 ? ComputePrecision::BF16 : ComputePrecision::FP16;

    VX_CUDA_CHECK(cudaStreamCreateWithFlags(&ctx.compute_stream, cudaStreamNonBlocking));
    VX_CUDA_CHECK(cudaStreamCreateWithFlags(&ctx.h2d_stream, cudaStreamNonBlocking));
    VX_CUDA_CHECK(cudaStreamCreateWithFlags(&ctx.d2h_stream, cudaStreamNonBlocking));
    VX_CUBLAS_CHECK(cublasCreate(&ctx.cublas));
    VX_CUBLAS_CHECK(cublasSetStream(ctx.cublas, ctx.compute_stream));
    VX_CUBLAS_CHECK(cublasLtCreate(&ctx.cublas_lt));
    VX_CUDA_CHECK(cudaMalloc(&ctx.cublas_workspace, ctx.cublas_workspace_bytes));

    devices_.push_back(ctx);
  }
  // Enable P2P peer access between GPUs when supported by the PCIe/NVLink topology.
  for (size_t i = 0; i < devices_.size(); ++i) {
    for (size_t j = 0; j < devices_.size(); ++j) {
      if (i == j) continue;
      int can_access = 0;
      if (cudaDeviceCanAccessPeer(&can_access, devices_[i].caps.device_id,
                                  devices_[j].caps.device_id) == cudaSuccess &&
          can_access) {
        cudaSetDevice(devices_[i].caps.device_id);
        cudaError_t perr = cudaDeviceEnablePeerAccess(devices_[j].caps.device_id, 0);
        if (perr == cudaErrorPeerAccessAlreadyEnabled) {
          cudaGetLastError();
        }
      }
    }
  }
  VX_CUDA_CHECK(cudaSetDevice(devices_.front().caps.device_id));
  initialized_ = true;
}

void CudaContext::shutdown() {
  if (!initialized_) return;
  for (auto& ctx : devices_) {
    cudaSetDevice(ctx.caps.device_id);
    if (ctx.compute_stream) cudaStreamSynchronize(ctx.compute_stream);
    if (ctx.h2d_stream) cudaStreamSynchronize(ctx.h2d_stream);
    if (ctx.d2h_stream) cudaStreamSynchronize(ctx.d2h_stream);
    if (ctx.cublas_workspace) cudaFree(ctx.cublas_workspace);
    if (ctx.cublas_lt) cublasLtDestroy(ctx.cublas_lt);
    if (ctx.cublas) cublasDestroy(ctx.cublas);
    if (ctx.compute_stream) cudaStreamDestroy(ctx.compute_stream);
    if (ctx.h2d_stream) cudaStreamDestroy(ctx.h2d_stream);
    if (ctx.d2h_stream) cudaStreamDestroy(ctx.d2h_stream);
  }
  devices_.clear();
  initialized_ = false;
}

const DeviceContext& CudaContext::device(int idx) const {
  if (idx < 0 || idx >= num_devices()) {
    throw std::out_of_range("CudaContext::device index out of range");
  }
  return devices_[static_cast<size_t>(idx)];
}

DeviceContext& CudaContext::mutable_device(int idx) {
  if (idx < 0 || idx >= num_devices()) {
    throw std::out_of_range("CudaContext::mutable_device index out of range");
  }
  return devices_[static_cast<size_t>(idx)];
}

void CudaContext::set_device(int idx) const {
  VX_CUDA_CHECK(cudaSetDevice(device(idx).caps.device_id));
}

void CudaContext::synchronize(int idx) const {
  const auto& ctx = device(idx);
  set_device(idx);
  VX_CUDA_CHECK(cudaStreamSynchronize(ctx.compute_stream));
  VX_CUDA_CHECK(cudaStreamSynchronize(ctx.h2d_stream));
  VX_CUDA_CHECK(cudaStreamSynchronize(ctx.d2h_stream));
}

void CudaContext::synchronize_all() const {
  for (int i = 0; i < num_devices(); ++i) {
    synchronize(i);
  }
}

void* CudaContext::alloc_host_pinned(size_t bytes, bool* out_is_pinned) {
  if (bytes == 0) {
    if (out_is_pinned) *out_is_pinned = false;
    return nullptr;
  }
  if (pinned_host_used_bytes_ + bytes <= pinned_host_cap_bytes_) {
    void* ptr = nullptr;
    cudaError_t err = cudaHostAlloc(&ptr, bytes, cudaHostAllocDefault);
    if (err == cudaSuccess && ptr != nullptr) {
      pinned_host_used_bytes_ += bytes;
      if (out_is_pinned) *out_is_pinned = true;
      return ptr;
    }
  }
  // Fallback to 64-byte aligned host allocation (AVX-512 friendly)
  size_t aligned = ((bytes + 63) / 64) * 64;
  void* ptr = std::aligned_alloc(64, aligned);
  if (!ptr) throw std::bad_alloc();
  if (out_is_pinned) *out_is_pinned = false;
  return ptr;
}

void CudaContext::free_host_pinned(void* ptr, size_t bytes, bool is_pinned) {
  if (!ptr) return;
  if (is_pinned) {
    cudaFreeHost(ptr);
    pinned_host_used_bytes_ =
        (pinned_host_used_bytes_ >= bytes) ? (pinned_host_used_bytes_ - bytes) : 0;
  } else {
    std::free(ptr);
  }
}

std::vector<int> CudaContext::compute_layer_splits(int num_layers) const {
  const int n = num_devices();
  if (n <= 1 || num_layers <= 0) {
    return {0, std::max(0, num_layers)};
  }
  uint64_t total_free = 0;
  for (const auto& d : devices_) total_free += d.caps.free_vram_bytes;
  if (total_free == 0) total_free = 1;

  std::vector<int> splits(static_cast<size_t>(n + 1), 0);
  int assigned = 0;
  for (int i = 0; i < n - 1; ++i) {
    double frac = static_cast<double>(devices_[i].caps.free_vram_bytes) /
                  static_cast<double>(total_free);
    int cnt = std::max(1, static_cast<int>(frac * num_layers + 0.5));
    cnt = std::min(cnt, num_layers - assigned - (n - 1 - i));
    assigned += cnt;
    splits[static_cast<size_t>(i + 1)] = assigned;
  }
  splits[static_cast<size_t>(n)] = num_layers;
  return splits;
}

}  // namespace veystrix::engine::cuda
