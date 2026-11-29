#include "cuda/vram_slab.hpp"
#include "cuda/cuda_context.hpp"

#include <algorithm>
#include <cstdlib>
#include <stdexcept>

namespace veystrix::engine::cuda {

VramSlab::~VramSlab() {
  shutdown();
}

void VramSlab::init(int device_id, size_t budget_bytes, bool dry_run) {
  std::lock_guard<std::mutex> lock(mu_);
  if (initialized_) return;
  device_id_ = device_id;
  dry_run_ = dry_run;

  if (budget_bytes == 0) {
    if (const char* env = std::getenv("VEYSTRIX_CUDA_VRAM_LIMIT_MB")) {
      long long mb = std::atoll(env);
      if (mb > 0) budget_bytes = static_cast<size_t>(mb) * 1024ULL * 1024ULL;
    }
  }

  if (budget_bytes == 0 && !dry_run_) {
    VX_CUDA_CHECK(cudaSetDevice(device_id_));
    size_t free_b = 0, total_b = 0;
    VX_CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
    // Leave configurable headroom (default 512 MiB) for CUDA driver/cuBLASLt/context.
    // Note: CudaContext::init() already allocated cublas_workspace before this query.
    size_t headroom_mb = 512;
    if (const char* env = std::getenv("VEYSTRIX_CUDA_VRAM_HEADROOM_MB")) {
      long long mb = std::atoll(env);
      if (mb >= 128) headroom_mb = static_cast<size_t>(mb);
    }
    size_t headroom = headroom_mb * 1024ULL * 1024ULL;
    budget_bytes = (free_b > headroom) ? (free_b - headroom) : (free_b * 9 / 10);
  } else if (budget_bytes == 0) {
    budget_bytes = 8ULL * 1024 * 1024 * 1024;
  }

  budget_bytes_ = budget_bytes;
  resident_bytes_ = 0;
  scratch_bytes_ = 0;
  reusable_scratch_bytes_ = 0;
  kv_bytes_ = 0;
  expert_bytes_ = 0;
  expert_slots_yielded_ = 0;
  initialized_ = true;
}

void VramSlab::shutdown() {
  std::lock_guard<std::mutex> lock(mu_);
  if (!initialized_) return;
  if (!dry_run_) {
    cudaSetDevice(device_id_);
    for (const auto& rec : records_) {
      if (rec.ptr) cudaFree(rec.ptr);
    }
  }
  records_.clear();
  resident_bytes_ = scratch_bytes_ = reusable_scratch_bytes_ = kv_bytes_ = expert_bytes_ = 0;
  initialized_ = false;
}

void VramSlab::set_expert_evict_callback(EvictExpertsFn fn) {
  std::lock_guard<std::mutex> lock(mu_);
  evict_experts_fn_ = std::move(fn);
}

void* VramSlab::raw_alloc(size_t bytes) {
  if (dry_run_) {
    void* p = reinterpret_cast<void*>(dry_bump_);
    dry_bump_ += ((bytes + 255) / 256) * 256;
    return p;
  }
  VX_CUDA_CHECK(cudaSetDevice(device_id_));
  void* ptr = nullptr;
  cudaError_t err = cudaMalloc(&ptr, bytes);
  if (err != cudaSuccess) {
    cudaGetLastError();  // clear sticky error
    return nullptr;
  }
  return ptr;
}

void VramSlab::raw_free(void* ptr) {
  if (!ptr || dry_run_) return;
  cudaSetDevice(device_id_);
  cudaFree(ptr);
}

void* VramSlab::alloc(SlabRegion region, size_t bytes, size_t alignment) {
  if (bytes == 0) return nullptr;
  size_t aligned = ((bytes + alignment - 1) / alignment) * alignment;

  EvictExpertsFn evict_cb;
  {
    std::lock_guard<std::mutex> lock(mu_);
    size_t used = resident_bytes_ + scratch_bytes_ + reusable_scratch_bytes_ + kv_bytes_ + expert_bytes_;
    if (used + aligned <= budget_bytes_) {
      void* p = raw_alloc(aligned);
      if (!p) return nullptr;
      records_.push_back({p, aligned, region});
      switch (region) {
        case SlabRegion::ResidentCore: resident_bytes_ += aligned; break;
        case SlabRegion::PrefillScratch: scratch_bytes_ += aligned; break;
        case SlabRegion::KvPool: kv_bytes_ += aligned; break;
        case SlabRegion::ExpertCache: expert_bytes_ += aligned; break;
        case SlabRegion::Scratch: reusable_scratch_bytes_ += aligned; break;
      }
      return p;
    }
    if ((region == SlabRegion::KvPool || region == SlabRegion::Scratch) && evict_experts_fn_) {
      evict_cb = evict_experts_fn_;
    } else {
      return nullptr;
    }
  }

  // Outside lock: ask expert cache to yield slots so KV pool or scratch can grow.
  size_t need = aligned;
  size_t freed = evict_cb(need);
  if (freed == 0) return nullptr;

  std::lock_guard<std::mutex> lock(mu_);
  expert_slots_yielded_++;
  size_t used = resident_bytes_ + scratch_bytes_ + reusable_scratch_bytes_ + kv_bytes_ + expert_bytes_;
  if (used + aligned > budget_bytes_) return nullptr;
  void* p = raw_alloc(aligned);
  if (!p) return nullptr;
  records_.push_back({p, aligned, region});
  if (region == SlabRegion::KvPool) {
    kv_bytes_ += aligned;
  } else {
    reusable_scratch_bytes_ += aligned;
  }
  return p;
}

void VramSlab::free(SlabRegion region, void* ptr, size_t bytes) {
  if (!ptr) return;
  std::lock_guard<std::mutex> lock(mu_);
  for (size_t i = 0; i < records_.size(); ++i) {
    if (records_[i].ptr == ptr) {
      size_t sz = records_[i].bytes;
      raw_free(ptr);
      records_[i] = records_.back();
      records_.pop_back();
      switch (region) {
        case SlabRegion::ResidentCore:
          resident_bytes_ = (resident_bytes_ >= sz) ? (resident_bytes_ - sz) : 0;
          break;
        case SlabRegion::PrefillScratch:
          scratch_bytes_ = (scratch_bytes_ >= sz) ? (scratch_bytes_ - sz) : 0;
          break;
        case SlabRegion::KvPool:
          kv_bytes_ = (kv_bytes_ >= sz) ? (kv_bytes_ - sz) : 0;
          break;
        case SlabRegion::ExpertCache:
          expert_bytes_ = (expert_bytes_ >= sz) ? (expert_bytes_ - sz) : 0;
          break;
        case SlabRegion::Scratch:
          reusable_scratch_bytes_ = (reusable_scratch_bytes_ >= sz) ? (reusable_scratch_bytes_ - sz) : 0;
          break;
      }
      return;
    }
  }
  (void)bytes;
}

void VramSlab::reclaim_prefill_scratch() {
  std::lock_guard<std::mutex> lock(mu_);
  std::vector<AllocRecord> keep;
  keep.reserve(records_.size());
  for (const auto& rec : records_) {
    if (rec.region == SlabRegion::PrefillScratch) {
      raw_free(rec.ptr);
    } else {
      keep.push_back(rec);
    }
  }
  records_.swap(keep);
  scratch_bytes_ = 0;
}

size_t VramSlab::available_for_experts() const {
  std::lock_guard<std::mutex> lock(mu_);
  size_t used = resident_bytes_ + scratch_bytes_ + reusable_scratch_bytes_ + kv_bytes_ + expert_bytes_;
  return (budget_bytes_ > used) ? (budget_bytes_ - used) : 0;
}

SlabStats VramSlab::stats() const {
  std::lock_guard<std::mutex> lock(mu_);
  size_t used = resident_bytes_ + scratch_bytes_ + reusable_scratch_bytes_ + kv_bytes_ + expert_bytes_;
  return SlabStats{
      budget_bytes_,
      resident_bytes_,
      scratch_bytes_,
      kv_bytes_,
      expert_bytes_,
      (budget_bytes_ > used) ? (budget_bytes_ - used) : 0,
      expert_slots_yielded_,
      reusable_scratch_bytes_,
  };
}

}  // namespace veystrix::engine::cuda
