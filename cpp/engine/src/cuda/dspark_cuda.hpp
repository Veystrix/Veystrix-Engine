#pragma once

#include <cstdint>
#include <functional>
#include <set>
#include <string>
#include <vector>

#include "cuda/backend_ops.hpp"
#include "cuda/cuda_context.hpp"
#include "cuda/vram_slab.hpp"
#include "generic/json_lite.hpp"
#include "generic/kv_snapshot_store.hpp"

namespace veystrix::engine::cuda {

struct DSparkConfigCuda {
  int hidden_size = 2304;
  int num_hidden_layers = 3;
  int num_attention_heads = 24;
  int num_key_value_heads = 8;
  int head_dim = 128;
  int intermediate_size = 9216;
  float rms_norm_eps = 1e-6f;
  float rope_theta = 1000000.0f;
  int sliding_window_size = 1024;
  int block_size = 8;
  int markov_rank = 256;
  std::set<int> local_layer_ids;
  std::vector<int> target_layer_ids;
};

struct DSparkStateCuda {
  int64_t ctx_len = 0;
  std::vector<void*> d_k_caches;
  std::vector<void*> d_v_caches;
  std::vector<int64_t> layer_lens;
  std::vector<int64_t> layer_caps;
  void* d_last_features = nullptr;
};

// Lossless temperature >= 0 DSpark / MTP speculative drafter for CUDA.
class DSparkCuda {
 public:
  DSparkCuda() = default;
  ~DSparkCuda() = default;

  bool init_from_recipe(const generic::Json& recipe, CudaContext* ctx, VramSlab* slab);
  bool is_enabled() const { return enabled_; }
  const DSparkConfigCuda& config() const { return cfg_; }
  int max_draft_tokens() const { return enabled_ ? std::max(0, cfg_.block_size - 1) : 0; }

  void reset(DSparkStateCuda& st) const;
  void truncate(DSparkStateCuda& st, int64_t new_n) const;

  void commit_context(DSparkStateCuda& st, const float* target_features_host,
                      int seq_len, cudaStream_t stream) const;

  // Propose up to `num_draft` tokens given `anchor_token`.
  // Supports lossless verification for both temperature == 0 and temperature > 0.
  std::vector<int32_t> draft_block(DSparkStateCuda& st, int32_t anchor_token,
                                   int num_draft, float temperature,
                                   uint64_t rng_seed) const;

  std::vector<generic::HostTensor> save(const DSparkStateCuda& st,
                                        const std::string& prefix = "dspark") const;
  void load(DSparkStateCuda& st, const std::vector<generic::HostTensor>& tensors,
            const std::string& prefix = "dspark") const;

 private:
  bool enabled_ = false;
  DSparkConfigCuda cfg_;
  CudaContext* ctx_ = nullptr;
  VramSlab* slab_ = nullptr;
};

}  // namespace veystrix::engine::cuda
