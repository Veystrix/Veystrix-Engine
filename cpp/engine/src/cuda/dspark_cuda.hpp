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
#include "generic/st_index.hpp"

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

struct DSparkDraftToken {
  int32_t token_id = 0;
  float prob = 1.0f;
};

struct DSparkStateCuda {
  int device_id = 0;
  int64_t ctx_len = 0;
  std::vector<void*> d_k_caches;
  std::vector<void*> d_v_caches;
  std::vector<int64_t> layer_lens;
  std::vector<int64_t> layer_caps;
  std::vector<void*> d_last_features;  // [num_targets] buffers of [H] compute16 on device 0
  std::vector<uint32_t> pending_tokens;

  DSparkStateCuda() = default;
  ~DSparkStateCuda();
  DSparkStateCuda(const DSparkStateCuda&) = delete;
  DSparkStateCuda& operator=(const DSparkStateCuda&) = delete;

  void free_gpu();
};

// Lossless temperature >= 0 DSpark / MTP speculative drafter for CUDA.
class DSparkCuda {
 public:
  DSparkCuda() = default;
  ~DSparkCuda() = default;

  bool init_from_recipe(const generic::Json& recipe, CudaContext* ctx, VramSlab* slab,
                        const generic::StIndex* st_index = nullptr);
  bool is_enabled() const { return enabled_; }
  bool weights_loaded() const { return weights_loaded_; }
  const DSparkConfigCuda& config() const { return cfg_; }
  int max_draft_tokens() const { return enabled_ ? std::max(0, cfg_.block_size - 1) : 0; }

  void reset(DSparkStateCuda& st) const;
  void truncate(DSparkStateCuda& st, int64_t new_n) const;

  // Legacy host-side stub kept for unit-test compatibility.
  void commit_context(DSparkStateCuda& st, const float* target_features_host,
                      int seq_len, cudaStream_t stream) const;

  // Device-side context commit: `target_features_d` holds `target_layer_ids.size()`
  // device pointers on GPU 0, each `[seq_len, hidden_size]` in compute16 dtype.
  void commit_context_device(DSparkStateCuda& st,
                             const std::vector<const void*>& target_features_d,
                             int seq_len, bool is_bf16, cudaStream_t stream) const;

  // Propose up to `num_draft` tokens given `anchor_token`.
  // `embed_one_fn(token_id, d_out_1xH, stream)` writes normalized anchor embedding `[1, H]`.
  // `lm_head_logits_fn(d_hidden_1xH, h_logits_f32, stream)` computes softcapped/masked logits `[V]`.
  std::vector<DSparkDraftToken> draft_block_full(
      const DSparkStateCuda& st, int32_t anchor_token, int num_draft,
      float temperature, uint64_t rng_seed,
      const std::function<void(int32_t, void*, cudaStream_t)>& embed_one_fn,
      const std::function<void(const void*, std::vector<float>&, cudaStream_t)>& lm_head_logits_fn,
      bool is_bf16, cudaStream_t stream, float min_cum_prob = 0.05f) const;

  // Legacy simplified draft_block kept for unit-test compatibility.
  std::vector<int32_t> draft_block(DSparkStateCuda& st, int32_t anchor_token,
                                   int num_draft, float temperature,
                                   uint64_t rng_seed) const;

  std::vector<generic::HostTensor> save(const DSparkStateCuda& st,
                                        const std::string& prefix = "dspark") const;
  void load(DSparkStateCuda& st, const std::vector<generic::HostTensor>& tensors,
            const std::string& prefix = "dspark") const;

 private:
  struct LayerWeights {
    bool is_local = false;
    TensorView input_ln;
    TensorView post_ln;
    TensorView dflare_norm;
    QLinearView q_proj, k_proj, v_proj;
    QLinearView k_proj_ctx, v_proj_ctx;
    QLinearView o_proj;
    TensorView q_norm, k_norm, k_norm_ctx;
    QLinearView gate_proj, up_proj, down_proj;
  };

  struct MarkovWeights {
    QLinearView markov_w1_q;       // quantized embedding [V, r] if quantized
    TensorView markov_w1_dense;    // dense embedding [V, r] if unquantized
    TensorView dflare_norm;        // [H] compute16
    QLinearView rnn_w_hf;          // [3r, 2H] compute16 on GPU
    std::vector<float> rnn_w_sp;   // [3r, 2r] F32 on host (tiny: 768x512 = 1.5 MiB)
    std::vector<float> rnn_bias;   // [3r] F32 on host
    QLinearView hidden_out_w;      // [H, r] compute16 on GPU
    std::vector<float> hidden_out_b;  // [H] F32 on host
  };

  void run_linear(const void* d_x, const QLinearView& w, void* d_out,
                  int rows, bool is_bf16, cudaStream_t stream) const;
  void mix_features_device(const std::vector<const void*>& feats_d, int seq_len,
                           int alpha_row, const TensorView& norm_w,
                           void* d_out, bool is_bf16, cudaStream_t stream) const;

  bool enabled_ = false;
  bool weights_loaded_ = false;
  DSparkConfigCuda cfg_;
  CudaContext* ctx_ = nullptr;
  VramSlab* slab_ = nullptr;

  std::vector<std::vector<float>> fuse_alpha_;  // [num_layers + 1][num_targets]
  TensorView mask_embed_;                       // [H] compute16
  TensorView final_norm_;                       // [H] compute16
  std::vector<LayerWeights> layers_;
  MarkovWeights markov_;
};

}  // namespace veystrix::engine::cuda
