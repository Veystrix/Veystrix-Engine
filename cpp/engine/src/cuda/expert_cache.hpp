#pragma once

#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <vector>

#include "cuda/backend_ops.hpp"
#include "cuda/cuda_context.hpp"
#include "cuda/vram_slab.hpp"

namespace veystrix::engine::cuda {

struct ExpertKey {
  int layer = 0;
  int expert_id = 0;

  bool operator==(const ExpertKey& o) const {
    return layer == o.layer && expert_id == o.expert_id;
  }
};

struct ExpertKeyHash {
  size_t operator()(const ExpertKey& k) const noexcept {
    return (static_cast<size_t>(k.layer) << 32) ^ static_cast<size_t>(k.expert_id);
  }
};

// Host-RAM storage for a single routed expert (gate, up, down weights in affine Q4 or BF16/FP16).
// When `fused_w13 == true` (Inkling 2 Mini stacked experts), `gate_{w,s,b}` stores the interleaved
// w13 projection [2*intermediate_size, hidden_size] and `down_{w,s,b}` stores w2 [hidden_size, intermediate_size].
struct HostExpertWeights {
  ExpertKey key;
  // Packed 4-bit weights (uint32) + scales + biases, or dense BF16/FP16
  std::vector<uint8_t> gate_w, gate_s, gate_b;
  std::vector<uint8_t> up_w, up_s, up_b;
  std::vector<uint8_t> down_w, down_s, down_b;
  bool quantized = true;
  bool fused_w13 = false;
  std::string quant_mode = "affine";  // "affine" or "nvfp4"
  int group_size = 64;
  int bits = 4;
  int hidden_size = 0;
  int intermediate_size = 0;
  bool is_bf16 = true;  // dense dtype when !quantized; scale/bias dtype
  float gate_softcap = 0.0f;
  float up_softcap = 0.0f;
  float w13_global_scale = 1.0f;
  float w2_global_scale = 1.0f;

  size_t total_bytes() const {
    return gate_w.size() + gate_s.size() + gate_b.size() +
           up_w.size() + up_s.size() + up_b.size() +
           down_w.size() + down_s.size() + down_b.size();
  }
};

struct VramExpertSlot {
  int slot_id = -1;
  void* d_blob = nullptr;
  size_t blob_bytes = 0;
  // Byte offsets into d_blob for gate/up/down w/s/b
  size_t gate_w_off = 0, gate_s_off = 0, gate_b_off = 0;
  size_t up_w_off = 0, up_s_off = 0, up_b_off = 0;
  size_t down_w_off = 0, down_s_off = 0, down_b_off = 0;
  bool has_gate_b = false, has_up_b = false, has_down_b = false;

  bool alive = false;     // false once d_blob has been freed by evict_bytes()
  bool occupied = false;
  ExpertKey key{};
  uint8_t freq = 0;       // S3-FIFO frequency counter [0..3]
  double ema_score = 0.0; // EMA locality score
  bool in_main = false;
};

struct ExpertCacheStats {
  uint64_t gpu_hits = 0;
  uint64_t cpu_misses = 0;
  uint64_t promotions = 0;
  uint64_t evictions = 0;
  int total_slots = 0;
  int occupied_slots = 0;
};

// Hybrid Host-RAM + Adaptive VRAM Expert Cache (S3-FIFO + EMA) with AVX2/FMA CPU worker pool.
class ExpertCache {
 public:
  ExpertCache() = default;
  ~ExpertCache();

  ExpertCache(const ExpertCache&) = delete;
  ExpertCache& operator=(const ExpertCache&) = delete;

  void init(CudaContext* ctx, VramSlab* slab, int device_idx,
            size_t slot_bytes, int max_slots, int cpu_threads = 0);
  void shutdown();

  // Register an expert in Host RAM (called once at model load).
  void register_host_expert(HostExpertWeights expert);
  const HostExpertWeights* get_host_expert(const ExpertKey& key) const;
  // Release host-RAM weight payloads for an expert already resident in VRAM
  // (preserves metadata so GPU execution works without holding a duplicate 13.8 GB RAM copy).
  void release_host_weights(const ExpertKey& key);

  // Lookup expert in VRAM cache; updates S3-FIFO/EMA state in O(1).
  // Returns nullptr on cache miss.
  const VramExpertSlot* lookup(const ExpertKey& key);

  struct BatchLookupResult {
    const VramExpertSlot* slot = nullptr;
    const HostExpertWeights* hw = nullptr;
  };
  // Single-lock batch lookup of `count` experts in `layer`.
  // Populates `out[i]` with (slot, hw) and returns true iff every expert with
  // valid host metadata hit in VRAM (allowing caller to skip pin/promote).
  bool lookup_batch(int layer, const int* eids, int count, BatchLookupResult* out);

  // Promote a host expert into VRAM (async H2D on h2d_stream).
  // When `compute_stream` is non-null, orders any evicted-slot reuse after
  // `compute_stream` via CUDA events and orders `compute_stream` after the H2D copy.
  // Returns slot or nullptr if no live VRAM slot is available.
  const VramExpertSlot* promote_async(const ExpertKey& key, cudaStream_t h2d_stream,
                                      cudaStream_t compute_stream = nullptr);

  // Pin/unpin keys so evict_one_s3fifo_locked() and evict_bytes() never evict
  // slots in use by the current layer.
  void pin_keys(const std::vector<ExpertKey>& keys);
  void unpin_keys(const std::vector<ExpertKey>& keys);
  void unpin_key(const ExpertKey& key);

  struct ScopedPin {
    ExpertCache* cache = nullptr;
    std::vector<ExpertKey> keys;
    ScopedPin(ExpertCache* c, std::vector<ExpertKey> ks) : cache(c), keys(std::move(ks)) {
      if (cache && !keys.empty()) cache->pin_keys(keys);
    }
    ~ScopedPin() {
      if (cache && !keys.empty()) cache->unpin_keys(keys);
    }
    void release_key(const ExpertKey& k) {
      if (!cache) return;
      for (size_t i = 0; i < keys.size(); ++i) {
        if (keys[i] == k) {
          cache->unpin_key(k);
          keys[i] = keys.back();
          keys.pop_back();
          return;
        }
      }
    }
    ScopedPin(const ScopedPin&) = delete;
    ScopedPin& operator=(const ScopedPin&) = delete;
  };

  // Evict up to `min_bytes` of VRAM expert slots (called by VramSlab when KV pool grows).
  size_t evict_bytes(size_t min_bytes);

  // Compute one expert MLP (SwiGLU: down(silu(gate(x)) * up(x))) on CPU in Host RAM.
  // `x_f32` is [hidden_size], `out_f32` is [hidden_size] (accumulated with `weight`).
  void compute_expert_cpu(const ExpertKey& key, const float* x_f32, float weight,
                          float* out_f32) const;

  // Batch-dispatch multiple cache-miss experts across the CPU worker pool in parallel.
  struct CpuTask {
    ExpertKey key;
    const float* x_f32 = nullptr;
    float router_weight = 1.0f;
    float* out_f32 = nullptr;  // per-task output buffer [hidden_size]
  };
  void run_cpu_misses(const std::vector<CpuTask>& tasks);

  ExpertCacheStats stats() const;
  bool has_evicted() const { return evictions_ > 0; }

 private:
  struct EmaEntry {
    double score = 0.0;
    uint64_t tick = 0;
  };

  int evict_one_s3fifo_locked();
  double update_ema_locked(const ExpertKey& key, bool bump);
  bool is_pinned_locked(const ExpertKey& key) const;
  void start_workers(int num_threads);
  void stop_workers();

  mutable std::mutex mu_;
  CudaContext* ctx_ = nullptr;
  VramSlab* slab_ = nullptr;
  int device_idx_ = 0;
  size_t slot_bytes_ = 0;
  int max_slots_ = 0;

  std::unordered_map<ExpertKey, HostExpertWeights, ExpertKeyHash> host_experts_;
  std::vector<VramExpertSlot> slots_;
  std::unordered_map<ExpertKey, int, ExpertKeyHash> vram_map_;
  std::unordered_map<ExpertKey, int, ExpertKeyHash> pinned_keys_;

  // S3-FIFO queues storing slot_id
  std::deque<int> small_q_;
  std::deque<int> main_q_;
  std::deque<ExpertKey> ghost_q_;
  uint64_t lookup_tick_ = 0;
  std::unordered_map<ExpertKey, EmaEntry, ExpertKeyHash> ema_scores_;

  // Stream ordering events and double-buffered pinned host staging for fast H2D
  cudaEvent_t compute_done_event_ = nullptr;
  cudaEvent_t h2d_done_event_ = nullptr;
  void* staging_buf_[2] = {nullptr, nullptr};
  bool staging_pinned_[2] = {false, false};
  cudaEvent_t staging_events_[2] = {nullptr, nullptr};
  bool staging_busy_[2] = {false, false};
  int staging_idx_ = 0;

  uint64_t gpu_hits_ = 0;
  uint64_t cpu_misses_ = 0;
  uint64_t promotions_ = 0;
  uint64_t evictions_ = 0;

  // CPU worker pool
  std::vector<std::thread> workers_;
  std::mutex pool_mu_;
  std::condition_variable pool_cv_;
  std::condition_variable pool_done_cv_;
  std::vector<CpuTask> pending_tasks_;
  size_t next_task_idx_ = 0;
  int active_workers_ = 0;
  bool stop_pool_ = false;
};

}  // namespace veystrix::engine::cuda
