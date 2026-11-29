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

struct VisitConvStateCuda {
  int device_id = 0;
  void* d_k_conv = nullptr;      // [3, nkvh * head_dim]
  void* d_v_conv = nullptr;      // [3, nkvh * head_dim]
  void* d_attn_sconv = nullptr;  // [3, hidden_size]
  void* d_mlp_sconv = nullptr;   // [3, hidden_size]
  size_t kv_conv_bytes = 0;
  size_t res_conv_bytes = 0;

  VisitConvStateCuda() = default;
  ~VisitConvStateCuda();
  VisitConvStateCuda(const VisitConvStateCuda&) = delete;
  VisitConvStateCuda& operator=(const VisitConvStateCuda&) = delete;

  void alloc(int dev_id, size_t kv_bytes, size_t res_bytes);
  void zero(cudaStream_t stream);
};

struct VisitConvVerifyRec {
  int device_id = 0;
  std::vector<uint8_t> k_hist;      // (3 + B) * dk * 2 bytes
  std::vector<uint8_t> v_hist;      // (3 + B) * dk * 2 bytes
  std::vector<uint8_t> attn_s_hist; // (3 + B) * H * 2 bytes
  std::vector<uint8_t> mlp_s_hist;  // (3 + B) * H * 2 bytes
  size_t kv_row_bytes = 0;
  size_t res_row_bytes = 0;
};

struct CudaSessionState {
  int64_t tokens = 0;
  uint32_t last_token = 0;
  uint64_t rng_seed = 0;
  std::atomic<bool> cancelled{false};
  std::vector<std::unique_ptr<KVStoreCuda>> kv_layers;
  std::vector<std::unique_ptr<VisitConvStateCuda>> visit_convs;
  DSparkStateCuda dspark;
  std::string last_logit_digest;
  std::vector<float> last_logits_f32;
  bool has_pending_logits = false;
};

struct LoopGateCuda {
  bool present = false;
  TensorView msg_query_f32;  // [4, H] F32
  QLinearView w0[4];         // [rank, H] compute dtype
  QLinearView w1[4];         // [rank, H] compute dtype
  QLinearView wgf[4];        // [2*H, rank] compute dtype
};

struct CudaLayerDesc {
  int layer_idx = 0;
  int device_idx = 0;
  std::string mixer_type;  // "attn.gated_gqa", "linear.gdn", "attn.inkling2_local", "attn.inkling2_full"
  std::string mlp_type;    // "moe.softmax_topk", "moe.inkling2_sigmoid", "mlp.swiglu"
  TensorView input_norm;
  TensorView post_attn_norm;
  QLinearView in_proj;  // fused in_proj for attn.inkling2_local
  QLinearView q_proj, k_proj, v_proj, o_proj;
  QLinearView gate_proj, up_proj, down_proj;  // dense MLP
  bool has_shared_expert = false;
  QLinearView shared_gate, shared_up, shared_down;
  QLinearView router;
  TensorView router_bias_f32;  // optional [E] F32 for moe.inkling2_sigmoid
  bool moe_use_sigmoid = false;
  float moe_gate_softcap = 0.0f;
  float moe_up_softcap = 0.0f;
  MoEConfig moe_cfg;
  AttnParams attn_params;
  int rotary_dim = 0;
  float rope_theta = 10000.0f;

  // Inkling 2 Mini attention & block_attn_res fields
  TensorView k_conv, v_conv;             // baked [dk, 4] compute dtype (local)
  TensorView k_static_f32, v_static_f32; // [4, dk] F32 (full)
  TensorView q_scale_f32, r_scale_f32;   // [head_dim] and [d_rel] F32
  TensorView rel_proj_f32;               // [d_rel, rel_extent] F32
  int d_rel = 16;
  int rel_extent = 1024;
  int64_t log_scaling_n_floor = 8192;
  float log_scaling_alpha = 0.1f;
  float qk_l2_clip = 22.627417f;
  float rel_l2_clip = 8.0f;
  bool use_value_norm_no_gamma = true;

  TensorView attn_res_q_f32;  // [H] or [3, H] F32
  TensorView mlp_res_q_f32;   // [H] F32
  TensorView attn_sconv;      // baked [H, 4] compute dtype
  TensorView mlp_sconv;       // baked [H, 4] compute dtype
  TensorView q_in_norm, k_in_norm, v_in_norm;
  LoopGateCuda loop_gate;

  // Device-side resident MoE pointer tables (per GPU) for zero-sync 1-token decode
  std::vector<void*> d_resident_experts;  // each is kernels::ResidentExpertPtrs[num_experts]
  bool fused_moe_ready = false;
  bool fused_moe_nvfp4 = false;
  int fused_moe_group_size = 64;
  float fused_moe_w13_scale = 1.0f;
  float fused_moe_w2_scale = 1.0f;
};

// Recipe-driven CUDA Generic Model implementing IBackendOps.
// Supports `inkling2_loop` (veystrix-recipe/3), `attn.inkling2_local`, `attn.inkling2_full`,
// `moe.inkling2_sigmoid`, `attn.gated_gqa`, `linear.gdn`, `moe.softmax_topk`, `mlp.swiglu`.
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
  struct CapturedTargetFeats {
    int device_id = 0;
    int seq_len = 0;
    std::vector<void*> d_feats;  // [num_targets] on GPU 0, each [seq_len, H] compute16
    CapturedTargetFeats() = default;
    ~CapturedTargetFeats();
    CapturedTargetFeats(const CapturedTargetFeats&) = delete;
    CapturedTargetFeats& operator=(const CapturedTargetFeats&) = delete;
  };

  void forward_tokens(CudaSessionState& st, const uint32_t* tokens, int n);
  void forward_inkling_tokens(CudaSessionState& st, const uint32_t* tokens, int n,
                              bool return_all_logits = false,
                              std::vector<std::vector<float>>* all_logits_out = nullptr,
                              bool commit_dspark_now = true,
                              CapturedTargetFeats* captured_feats_out = nullptr,
                              std::vector<VisitConvVerifyRec>* conv_verify_rec = nullptr,
                              std::vector<int32_t>* all_argmax_out = nullptr);
  void forward_inkling_mixer(int layer_idx, int visit_idx, CudaSessionState& st,
                             const void* d_xq, const void* d_xk, const void* d_xv,
                             void* d_out, int seq_len, bool is_bf16, cudaStream_t stream,
                             VisitConvVerifyRec* conv_rec = nullptr);
  void embed_single_token_normed(int32_t token_id, void* d_out_1xH, bool is_bf16,
                                 cudaStream_t stream);
  void lm_head_single_gpu(const void* d_hidden_1xH, bool is_bf16, cudaStream_t stream);
  void lm_head_single_logits(const void* d_hidden_1xH, std::vector<float>& logits_f32,
                             bool is_bf16, cudaStream_t stream);
  std::pair<int32_t, float> lm_head_single_argmax_prob(const void* d_hidden_1xH,
                                                       bool is_bf16, cudaStream_t stream);
  void apply_loop_msg_cuda(const void* d_x, const void* d_prev_sn, int num_prev,
                           const LoopGateCuda& lg, int target_idx, void* d_out,
                           int seq_len, int dev_idx, bool is_bf16, cudaStream_t stream);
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
  int unpadded_vocab_size_ = 0;
  float final_logit_softcap_ = 0.0f;
  int num_layers_ = 0;
  float rms_eps_ = 1e-6f;
  bool is_inkling_loop_ = false;
  bool block_attn_res_ = false;
  int res_block_size_ = 6;
  bool looped_ = false;
  int loop_core_start_ = 0;
  int loop_core_end_ = 0;
  int loop_passes_ = 1;
  int loop_gate_rank_ = 64;
  std::vector<int> visit_layer_;
  std::vector<int> visit_pass_;
  std::vector<int> layer_splits_;

  TensorView embed_tokens_;
  QLinearView embed_q_;  // quantized affine embedding table (e.g. Q8 in oQ4e-mtp)
  TensorView embed_norm_;
  TensorView final_norm_;
  TensorView final_res_query_f32_;
  QLinearView lm_head_;
  bool tie_word_embeddings_ = false;
  std::vector<CudaLayerDesc> layers_;

  // Reusable device scratch per device (routed through VramSlab::Scratch when available)
  struct DeviceScratch {
    int device_id = 0;
    VramSlab* slab = nullptr;
    void* d_dequant = nullptr;     size_t dequant_bytes = 0;
    void* d_moe_ids = nullptr;     size_t moe_ids_bytes = 0;
    void* d_moe_wts = nullptr;     size_t moe_wts_bytes = 0;
    void* d_moe_out_f32 = nullptr; size_t moe_out_f32_bytes = 0;
    void* d_moe_x_batch = nullptr; size_t moe_x_batch_bytes = 0;
    void* d_moe_gate = nullptr;    size_t moe_gate_bytes = 0;
    void* d_moe_up = nullptr;      size_t moe_up_bytes = 0;
    void* d_moe_act = nullptr;     size_t moe_act_bytes = 0;
    void* d_moe_eout = nullptr;    size_t moe_eout_bytes = 0;
    void* d_moe_idx = nullptr;     size_t moe_idx_bytes = 0;
    void* d_moe_wt_row = nullptr;  size_t moe_wt_row_bytes = 0;
    void* d_moe_cpu_f32 = nullptr; size_t moe_cpu_f32_bytes = 0;
    void* d_moe_ep_x = nullptr;    size_t moe_ep_x_bytes = 0;
    void* d_moe_ep_f32 = nullptr;  size_t moe_ep_f32_bytes = 0;
    // Paged KV pointer tables
    void* d_kv_k_ptrs = nullptr;   size_t kv_k_ptrs_bytes = 0;
    void* d_kv_v_ptrs = nullptr;   size_t kv_v_ptrs_bytes = 0;
    // apply_loop_msg_cuda reusable scratch
    void* d_lm_msg = nullptr;      size_t lm_msg_bytes = 0;
    void* d_lm_mrms = nullptr;     size_t lm_mrms_bytes = 0;
    void* d_lm_xrms = nullptr;     size_t lm_xrms_bytes = 0;
    void* d_lm_h0 = nullptr;       size_t lm_h0_bytes = 0;
    void* d_lm_h1 = nullptr;       size_t lm_h1_bytes = 0;
    void* d_lm_gf = nullptr;       size_t lm_gf_bytes = 0;
    // forward_inkling_mixer reusable scratch
    void* d_mx_q = nullptr;        size_t mx_q_bytes = 0;
    void* d_mx_k = nullptr;        size_t mx_k_bytes = 0;
    void* d_mx_v = nullptr;        size_t mx_v_bytes = 0;
    void* d_mx_r = nullptr;        size_t mx_r_bytes = 0;
    void* d_mx_gate = nullptr;     size_t mx_gate_bytes = 0;
    void* d_mx_sink = nullptr;     size_t mx_sink_bytes = 0;
    void* d_mx_k_conv = nullptr;   size_t mx_k_conv_bytes = 0;
    void* d_mx_v_conv = nullptr;   size_t mx_v_conv_bytes = 0;
    void* d_mx_pq = nullptr;       size_t mx_pq_bytes = 0;
    void* d_mx_pk = nullptr;       size_t mx_pk_bytes = 0;
    void* d_mx_pv = nullptr;       size_t mx_pv_bytes = 0;
    void* d_mx_kdyn = nullptr;     size_t mx_kdyn_bytes = 0;
    void* d_mx_vdyn = nullptr;     size_t mx_vdyn_bytes = 0;
    void* d_mx_rel_logits = nullptr; size_t mx_rel_logits_bytes = 0;
    void* d_mx_sink_f32 = nullptr; size_t mx_sink_f32_bytes = 0;
    void* d_mx_attn = nullptr;     size_t mx_attn_bytes = 0;
    // forward_inkling_tokens reusable scratch
    void* d_tok_emb = nullptr;           size_t tok_emb_bytes = 0;
    void* d_tok_banks = nullptr;         size_t tok_banks_bytes = 0;
    void* d_tok_partial = nullptr;       size_t tok_partial_bytes = 0;
    void* d_tok_prelude_banks = nullptr; size_t tok_prelude_banks_bytes = 0;
    void* d_tok_prev_sn = nullptr;       size_t tok_prev_sn_bytes = 0;
    void* d_tok_pnorm = nullptr;         size_t tok_pnorm_bytes = 0;
    void* d_tok_xq = nullptr;            size_t tok_xq_bytes = 0;
    void* d_tok_xk = nullptr;            size_t tok_xk_bytes = 0;
    void* d_tok_xv = nullptr;            size_t tok_xv_bytes = 0;
    void* d_tok_attn_out = nullptr;      size_t tok_attn_out_bytes = 0;
    void* d_tok_tmp_q = nullptr;         size_t tok_tmp_q_bytes = 0;
    void* d_tok_tmp_k = nullptr;         size_t tok_tmp_k_bytes = 0;
    void* d_tok_tmp_v = nullptr;         size_t tok_tmp_v_bytes = 0;
    void* d_tok_sc_out = nullptr;        size_t tok_sc_out_bytes = 0;
    void* d_tok_mlp_in = nullptr;        size_t tok_mlp_in_bytes = 0;
    void* d_tok_mlp_out = nullptr;       size_t tok_mlp_out_bytes = 0;
    void* d_tok_rlog = nullptr;          size_t tok_rlog_bytes = 0;
    void* d_tok_final_all = nullptr;     size_t tok_final_all_bytes = 0;
    void* d_tok_last_banks = nullptr;    size_t tok_last_banks_bytes = 0;
    void* d_argmax = nullptr;            size_t argmax_bytes = 0;
    void* d_argmax_prob = nullptr;       size_t argmax_prob_bytes = 0;
    // Pinned host staging for batched MoE prefill gather indices/weights
    void* h_moe_gather_idx = nullptr;    size_t h_moe_gather_idx_bytes = 0; bool h_moe_gather_idx_pinned = false;
    void* h_moe_gather_wt = nullptr;     size_t h_moe_gather_wt_bytes = 0;  bool h_moe_gather_wt_pinned = false;

    void* ensure(void*& ptr, size_t& cap, size_t need);
    void* ensure_host_pinned(CudaContext& ctx, void*& ptr, size_t& cap, bool& is_pinned, size_t need);
    void free_all(CudaContext* ctx = nullptr);
  };

  void run_moe_device_subset(int dev_idx, int layer_idx, const void* d_x_dev,
                             int seq_len, const MoEConfig& cfg, bool is_bf16,
                             const std::vector<std::tuple<int, int, float>>& tasks,
                             float* d_out_f32, std::vector<ExpertCache::CpuTask>& cpu_tasks,
                             std::vector<std::vector<float>>& cpu_task_outs,
                             std::vector<int>& cpu_task_tok,
                             std::vector<float>& h_xf32, bool& h_xf32_ready);

  bool ep_enabled_ = false;
  bool use_cuda_graphs_ = true;
  bool dspark_enabled_ = true;
  bool verbose_ = false;
  bool profile_ = false;
  int profile_decode_count_ = 0;
  bool no_cpu_experts_ = false;
  std::vector<DeviceScratch> dev_scratch_;
  std::vector<cudaEvent_t> p2p_events_;
  std::vector<void*> d_hidden_bufs_;
  std::vector<void*> d_scratch_bufs_;
  std::vector<void*> d_logits_bufs_;
  // Reusable pinned host buffers for MoE top-K D2H and async non-P2P cross-GPU transfers
  void* h_moe_ids_ = nullptr;    size_t h_moe_ids_bytes_ = 0;    bool h_moe_ids_pinned_ = false;
  void* h_moe_wts_ = nullptr;    size_t h_moe_wts_bytes_ = 0;    bool h_moe_wts_pinned_ = false;
  void* h_p2p_bounce_ = nullptr; size_t h_p2p_bounce_bytes_ = 0; bool h_p2p_bounce_pinned_ = false;
  int p2p_bounce_last_dst_ = -1;
};

}  // namespace veystrix::engine::cuda
