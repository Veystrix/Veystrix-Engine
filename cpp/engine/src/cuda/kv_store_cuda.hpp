#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

#include "cuda/backend_ops.hpp"
#include "cuda/cuda_context.hpp"
#include "cuda/vram_slab.hpp"
#include "generic/kv_snapshot_store.hpp"

namespace veystrix::engine::cuda {

struct KVPolicyCuda {
  std::string name = "bf16";
  int prefix_tokens = 0;
  int prefix_bits = 16;
  int64_t recent_tokens = -1;
  int recent_bits = 16;
  int hist_k_bits = 16;  // 16, 8, 4, 3, 2
  int hist_v_bits = 16;  // 16, 8, 4, 2
  int group_size = 64;
  int page_tokens = 256;
  int64_t sliding_window = 0;
  bool sparse_paged = false;
  int sparse_top_pages = 32;

  static KVPolicyCuda from_mode(const std::string& mode, int64_t window = -2,
                                int prefix = -1, int hist_k = -1, int hist_v = -1);
};

// One 256-token KV page in VRAM (or Host fallback if slab is exhausted).
struct KVPageCuda {
  int64_t start_pos = 0;
  int len = 0;       // [0..page_tokens]
  int k_bits = 16;
  int v_bits = 16;
  void* d_k = nullptr;
  void* d_v = nullptr;
  void* d_k_scales = nullptr;
  void* d_k_zeros = nullptr;
  void* d_v_scales = nullptr;
  void* d_v_zeros = nullptr;
  size_t k_bytes = 0;
  size_t v_bytes = 0;
  // Quest-style per-page min/max key summary [Hkv, head_dim] in F32 (host copy for fast top-K)
  std::vector<float> k_min;
  std::vector<float> k_max;
};

class KVStoreCuda {
 public:
  KVStoreCuda() = default;
  ~KVStoreCuda();

  KVStoreCuda(const KVStoreCuda&) = delete;
  KVStoreCuda& operator=(const KVStoreCuda&) = delete;

  void init(CudaContext* ctx, VramSlab* slab, int device_idx,
            int num_kv_heads, int head_dim, const KVPolicyCuda& policy);
  void reset();

  int64_t offset() const { return n_; }
  const KVPolicyCuda& policy() const { return policy_; }
  int64_t num_pages() const { return static_cast<int64_t>(pages_.size()); }

  // Append S new tokens of rotated K, V ([Hkv, S, D] in F16/BF16 on device)
  void append_kv(const void* d_k, const void* d_v, int seq_len, bool is_bf16,
                 cudaStream_t stream);

  // Select top-K page indices for sparse-paged attention given query vector [Hq, D] on host/device.
  std::vector<int> select_sparse_pages(const float* q_host, int num_q_heads) const;

  // Rollback tail to `new_n <= n_` (for speculative verification).
  bool truncate(int64_t new_n);

  // Export/import pages as HostTensor for VXKV2 CAS snapshots.
  std::vector<generic::HostTensor> save(const std::string& prefix, cudaStream_t stream) const;
  void load(const std::string& prefix, const std::vector<generic::HostTensor>& tensors,
            int64_t n_tokens, cudaStream_t stream);

  const std::vector<KVPageCuda>& pages() const { return pages_; }

  // Cached device-side page pointer tables (updated only when page count changes).
  void get_device_page_ptrs(cudaStream_t stream, const void* const** out_k, const void* const** out_v);

 private:
  KVPageCuda& ensure_tail_page(int bits_k, int bits_v);
  void free_page(KVPageCuda& p);
  void free_ptr_tables();

  CudaContext* ctx_ = nullptr;
  VramSlab* slab_ = nullptr;
  int device_idx_ = 0;
  int num_kv_heads_ = 0;
  int head_dim_ = 0;
  KVPolicyCuda policy_;
  int64_t n_ = 0;
  std::vector<KVPageCuda> pages_;
  void* d_k_ptrs_ = nullptr;
  void* d_v_ptrs_ = nullptr;
  size_t ptrs_cap_ = 0;
  bool ptrs_dirty_ = true;
};

}  // namespace veystrix::engine::cuda
