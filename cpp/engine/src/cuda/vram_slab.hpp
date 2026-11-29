#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <mutex>
#include <string>
#include <vector>

namespace veystrix::engine::cuda {

enum class SlabRegion : uint8_t {
  ResidentCore = 0,
  PrefillScratch = 1,
  KvPool = 2,
  ExpertCache = 3,
  Scratch = 4,  // Persistent reusable DeviceScratch (not wiped by reclaim_prefill_scratch)
};

struct SlabStats {
  size_t total_budget_bytes = 0;
  size_t resident_bytes = 0;
  size_t prefill_scratch_bytes = 0;
  size_t kv_pool_bytes = 0;
  size_t expert_cache_bytes = 0;
  size_t free_bytes = 0;
  int expert_slots_yielded_to_kv = 0;
  size_t reusable_scratch_bytes = 0;
};

// Unified Dynamic VRAM Slab per GPU.
// Enforces a hard VRAM budget (supporting simulated 8 GB / 12 GB caps on 24 GB GPUs),
// reclaims prefill scratchpad immediately after prefill, and dynamically yields
// hot-expert cache slots to the elastic KV pool as context grows.
class VramSlab {
 public:
  VramSlab() = default;
  ~VramSlab();

  VramSlab(const VramSlab&) = delete;
  VramSlab& operator=(const VramSlab&) = delete;

  // Initialize on `device_id`. If `budget_bytes == 0`, uses 90% of free VRAM
  // (or VEYSTRIX_CUDA_VRAM_LIMIT_MB env var if set).
  // `dry_run` = true skips cudaMalloc (useful for CPU-only unit tests).
  void init(int device_id, size_t budget_bytes = 0, bool dry_run = false);
  void shutdown();

  // Register a callback invoked when KV pool needs VRAM and expert cache must yield `min_bytes`.
  // Returns actual bytes freed by expert cache.
  using EvictExpertsFn = std::function<size_t(size_t min_bytes)>;
  void set_expert_evict_callback(EvictExpertsFn fn);

  // Allocate aligned block in the given region. Returns nullptr if budget exceeded.
  void* alloc(SlabRegion region, size_t bytes, size_t alignment = 256);
  void free(SlabRegion region, void* ptr, size_t bytes);

  // Reclaim all PrefillScratch allocations at once.
  void reclaim_prefill_scratch();

  // Query remaining budget available for expert cache (after resident + KV + scratch).
  size_t available_for_experts() const;
  SlabStats stats() const;
  int device_id() const { return device_id_; }

 private:
  struct AllocRecord {
    void* ptr = nullptr;
    size_t bytes = 0;
    SlabRegion region = SlabRegion::ResidentCore;
  };

  void* raw_alloc(size_t bytes);
  void raw_free(void* ptr);

  mutable std::mutex mu_;
  int device_id_ = 0;
  bool initialized_ = false;
  bool dry_run_ = false;
  size_t budget_bytes_ = 0;
  size_t resident_bytes_ = 0;
  size_t scratch_bytes_ = 0;
  size_t reusable_scratch_bytes_ = 0;
  size_t kv_bytes_ = 0;
  size_t expert_bytes_ = 0;
  int expert_slots_yielded_ = 0;
  uintptr_t dry_bump_ = 0x10000000ULL;
  std::vector<AllocRecord> records_;
  EvictExpertsFn evict_experts_fn_;
};

}  // namespace veystrix::engine::cuda
