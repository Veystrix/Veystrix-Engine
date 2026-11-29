#pragma once

#include <atomic>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "cuda/backend_ops.hpp"
#include "cuda/cuda_context.hpp"
#include "cuda/dspark_cuda.hpp"
#include "cuda/expert_cache.hpp"
#include "cuda/kv_store_cuda.hpp"
#include "cuda/layer_graph.hpp"
#include "cuda/vram_slab.hpp"
#include "cuda/weight_loader.hpp"
#include "generic/json_lite.hpp"
#include "generic/st_index.hpp"

namespace veystrix::engine::cuda {

struct CudaSessionState {
  int64_t tokens = 0;
  uint32_t last_token = 0;
  uint64_t rng_seed = 0;
  std::atomic<bool> cancelled{false};
  std::vector<std::unique_ptr<KVStoreCuda>> kv_layers;
  DSparkStateCuda dspark;
  std::string last_logit_digest;
  std::vector<float> last_logits_f32;
};

struct CudaLayerDesc {
  int layer_idx = 0;
  int device_idx = 0;
  std::string mixer_type;  // "attn.gated_gqa", "linear.gdn", "attn.rel_sink"
  std::string mlp_type;    // "moe.softmax_topk", "mlp.swiglu"
  TensorView input_norm;
  TensorView post_attn_norm;
  QLinearView q_proj, k_proj, v_proj, o_proj;
  QLinearView gate_proj, up_proj, down_proj;  // dense MLP
  bool has_shared_expert = false;
  QLinearView shared_gate, shared_up, shared_down;
  QLinearView router;
  MoEConfig moe_cfg;
  AttnParams attn_params;
  int rotary_dim = 0;
  float rope_theta = 10000.0f;
};

// Recipe-driven CUDA Generic Model implementing IBackendOps.
// Supports `inkling2_loop`, `attn.gated_gqa`, `linear.gdn`, `moe.softmax_topk`, `mlp.swiglu`.
class GenericModelCuda final : public IBackendOps {
 public:
  GenericModelCuda() = default;
  ~GenericModelCuda() override;

  void open(const std::string& model_dir, const std::string& profile_json);
  void close();

  std::unique_ptr<CudaSessionState> create_session();
  void prefill(CudaSessionState& st, const uint32_t* tokens, int n, bool append);
  uint32_t step(CudaSessionState& st, const char* sampler_json);
  std::vector<uint32_t> step_batch(const std::vector<CudaSessionState*>& sessions,
                                   const std::vector<std::string>& sampler_jsons);

  void save_snapshot(const CudaSessionState& st, const std::string& dir);
  void restore_snapshot(CudaSessionState& st, const std::string& dir);
  bool truncate(CudaSessionState& st, uint32_t target_tokens);
  void fork_session(const CudaSessionState& src, CudaSessionState& dst);

  std::string stats_json() const;
  std::string capabilities_json() const;
  static std::string supported_block_types();

  // IBackendOps implementation
  void rms_norm(const TensorView& x, const TensorView& weight, float eps,
                TensorView& out) override;
  void qlinear(const TensorView& x, const QLinearView& w, TensorView& out) override;
  void paged_attn(const TensorView& q, const TensorView& k_cache,
                  const TensorView& v_cache, const AttnParams& params,
                  int64_t seq_len, TensorView& out) override;
  void rel_sink_attn(const TensorView& q, const TensorView& k_cache,
                     const TensorView& v_cache, const TensorView& rel_logits,
                     const TensorView& sink, const RelSinkAttnParams& params,
                     int64_t seq_len, TensorView& out) override;
  void short_conv4(const TensorView& x, const TensorView& weight,
                   const TensorView& bias, TensorView& conv_state,
                   int64_t seq_len, TensorView& out) override;
  void loop_msg_qkv(const TensorView& x, const TensorView& msg_proj_w,
                    const TensorView& gate_w, TensorView& qkv_out) override;
  void moe_hybrid_forward(int layer_idx, const TensorView& x,
                          const TensorView& router_logits,
                          const MoEConfig& cfg, TensorView& out) override;
  int32_t sample(const TensorView& logits, float temperature, float top_p,
                 int top_k, uint64_t rng_seed) override;

 private:
  void forward_tokens(CudaSessionState& st, const uint32_t* tokens, int n);
  void forward_layer(int layer_idx, CudaSessionState& st, void* d_hidden,
                     int seq_len, int pos_offset, bool is_bf16, cudaStream_t stream);
  void copy_between_devices(int src_dev, const void* src_ptr, int dst_dev, void* dst_ptr,
                            size_t bytes);

  CudaContext ctx_;
  std::vector<std::unique_ptr<VramSlab>> slabs_;
  std::vector<std::unique_ptr<ExpertCache>> expert_caches_;
  std::vector<std::unique_ptr<LayerGraphRunner>> graph_runners_;
  DSparkCuda dspark_;

  std::unique_ptr<generic::StIndex> st_index_;
  generic::Json recipe_;
  std::string model_dir_;
  std::string kv_mode_ = "bf16";
  bool collect_digests_ = false;
  int context_window_ = 0;

  int hidden_size_ = 0;
  int vocab_size_ = 0;
  int num_layers_ = 0;
  float rms_eps_ = 1e-6f;
  bool is_inkling_loop_ = false;
  std::vector<int> layer_splits_;

  TensorView embed_tokens_;
  TensorView final_norm_;
  QLinearView lm_head_;
  bool tie_word_embeddings_ = false;
  std::vector<CudaLayerDesc> layers_;

  // Reusable device scratch per device
  std::vector<void*> d_hidden_bufs_;
  std::vector<void*> d_scratch_bufs_;
  std::vector<void*> d_logits_bufs_;
};

}  // namespace veystrix::engine::cuda
