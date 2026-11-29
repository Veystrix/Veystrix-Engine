#pragma once

#include <cstdint>
#include <cuda_runtime.h>
#include <cublasLt.h>

namespace veystrix::engine::cuda::kernels {

void launch_rms_norm(const void* x, const void* w, void* out,
                     int rows, int hidden_dim, float eps,
                     bool is_bf16, cudaStream_t stream);

void launch_rms_norm_no_gamma(const void* x, void* out,
                              int rows, int hidden_dim, float eps,
                              bool is_bf16, cudaStream_t stream);

void launch_rope(void* q, void* k, int num_q_heads, int num_kv_heads,
                 int head_dim, int seq_len, int pos_offset,
                 int rotary_dim, float theta, bool is_bf16,
                 cudaStream_t stream);

void launch_q4_gemv(const void* w_packed, const void* scales, const void* biases,
                    const void* x, void* y,
                    int out_features, int in_features, int group_size,
                    bool is_bf16, cudaStream_t stream);

void launch_q8_gemv(const void* w_packed, const void* scales, const void* biases,
                    const void* x, void* y,
                    int out_features, int in_features, int group_size,
                    bool is_bf16, cudaStream_t stream);

void launch_nvfp4_gemv(const void* w_packed_u8, const void* scales_e4m3,
                       const void* x, void* y,
                       int out_features, int in_features, int group_size,
                       float global_scale, bool is_bf16, cudaStream_t stream);

void launch_quant_embed_lookup(const void* w_packed, const void* scales, const void* biases,
                               int token_id, void* out_row,
                               int hidden_size, int bits, int group_size,
                               bool is_bf16, cudaStream_t stream);

void launch_dequant_q4(const void* w_packed, const void* scales, const void* biases,
                       void* out_16, int out_features, int in_features, int group_size,
                       bool is_bf16, cudaStream_t stream);

void launch_dequant_q8(const void* w_packed, const void* scales, const void* biases,
                       void* out_16, int out_features, int in_features, int group_size,
                       bool is_bf16, cudaStream_t stream);

void launch_dequant_nvfp4(const void* w_packed_u8, const void* scales_e4m3,
                          void* out_16, int out_features, int in_features,
                          int group_size, float global_scale,
                          bool is_bf16, cudaStream_t stream);

void launch_dense_gemm(cublasLtHandle_t lt, void* workspace, size_t workspace_bytes,
                       const void* a, const void* b, void* c,
                       int m, int n, int k, bool is_bf16, cudaStream_t stream);

void launch_rel_sink_attn(const void* q, const void* k_cache, const void* v_cache,
                          const void* rel_logits, const void* sink, void* out,
                          int num_q_heads, int num_kv_heads, int head_dim,
                          int q_len, int kv_len, int rel_max, float scale,
                          bool is_bf16, cudaStream_t stream, int sliding_window = 0,
                          bool causal = true);

void launch_rel_sink_attn_paged(const void* q,
                                const void* const* k_pages, const void* const* v_pages,
                                int page_tokens,
                                const void* rel_logits, const void* sink, void* out,
                                int num_q_heads, int num_kv_heads, int head_dim,
                                int q_len, int kv_len, int rel_max, float scale,
                                bool is_bf16, cudaStream_t stream, int sliding_window = 0,
                                bool causal = true);

void launch_quant_kv_attn_decode(const void* q, const void* k_packed, const void* k_scales,
                                  const void* k_zeros, const void* v_packed, const void* v_scales,
                                  const void* v_zeros, void* out,
                                  int num_q_heads, int num_kv_heads, int head_dim,
                                  int kv_len, int k_bits, int v_bits, float scale,
                                  bool is_bf16, cudaStream_t stream);

void launch_short_conv4(const void* x, const void* w, const void* bias,
                        void* conv_state, void* out,
                        int seq_len, int hidden_dim, bool is_bf16,
                        cudaStream_t stream);

void launch_dynamic_short_conv4(const void* x, const float* static_w_f32,
                                const void* dyn_w, void* conv_state, void* out,
                                int seq_len, int kv_heads, int head_dim,
                                bool is_bf16, cudaStream_t stream);

void launch_scale_l2_clip(const void* x, const float* scale_f32, void* out,
                          int num_vecs, int vec_dim, float thr, float eps,
                          float extra_mult, bool is_bf16, cudaStream_t stream,
                          int scale_num_heads = 1);

void launch_gate_mul_sigmoid(const void* attn_out, const void* gate, void* out,
                             int n, bool is_bf16, cudaStream_t stream);

void launch_attn_res_mix(const void* banks_contig, int num_banks,
                         const void* partial_norm, const float* query_f32,
                         void* out, int seq_len, int hidden_dim,
                         bool is_bf16, cudaStream_t stream);

void launch_loop_gate_blend(const void* x, const void* msg,
                            const void* gain_forget_pre, void* out,
                            int seq_len, int hidden_dim, bool is_bf16,
                            cudaStream_t stream);

void launch_logit_softcap_and_mask(void* logits, int vocab_size, int unpadded_vocab,
                                   float softcap, bool is_bf16, cudaStream_t stream);

void launch_rel_proj_matmul(const void* r, const float* rel_proj_f32,
                            float* rel_logits_f32, int seq_len, int num_q_heads,
                            int d_rel, int eff_e, int rel_extent,
                            bool is_bf16, cudaStream_t stream);

void launch_extract_slice_2d(const void* src, void* dst,
                             int rows, int src_cols, int col_offset, int dst_cols,
                             bool is_bf16, cudaStream_t stream);

void launch_transpose_sink_to_f32(const void* sink_t_h, float* sink_h_t_f32,
                                  int seq_len, int num_q_heads, bool is_bf16,
                                  cudaStream_t stream);

void launch_loop_msg_qkv(const void* x, const void* msg_proj_w, const void* gate_w,
                         void* qkv_out, int hidden_dim, bool is_bf16,
                         cudaStream_t stream);

void launch_topk_softmax(const void* router_logits, int* topk_ids, float* topk_weights,
                         int num_tokens, int num_experts, int top_k,
                         bool norm_topk, float scale, bool is_bf16,
                         cudaStream_t stream);

void launch_topk_sigmoid(const void* router_logits, const float* router_bias_f32,
                         int* topk_ids, float* topk_weights,
                         int num_tokens, int num_experts, int top_k,
                         float route_scale, bool is_bf16,
                         cudaStream_t stream);

void launch_swiglu(const void* gate, const void* up, void* out,
                   int n, bool is_bf16, cudaStream_t stream);

void launch_softcap_swiglu_interleaved(const void* w13_out, void* out,
                                       int num_tokens, int inter,
                                       float gate_softcap, float up_softcap,
                                       float global_scale, bool is_bf16,
                                       cudaStream_t stream);

void launch_add_residual(void* dst, const void* src, int n,
                         bool is_bf16, cudaStream_t stream);

void launch_weighted_accum_f32(float* acc_f32, const void* src_16, float weight,
                               int n, bool is_bf16, cudaStream_t stream);

void launch_f32_to_compute16(const float* src_f32, void* dst_16, int n,
                             bool is_bf16, cudaStream_t stream);

void launch_gather_rows_16(const void* src_rows, const int* row_indices,
                           void* dst_rows, int num_rows, int cols,
                           bool is_bf16, cudaStream_t stream);

void launch_scatter_weighted_accum_f32(float* dst_f32, const void* src_rows_16,
                                       const int* row_indices, const float* row_weights,
                                       int num_rows, int cols, float extra_scale,
                                       bool is_bf16, cudaStream_t stream);

void launch_add_f32_inplace(float* dst_f32, const float* src_f32, int n,
                            cudaStream_t stream);

void launch_argmax_16(const void* logits_16, int n, int* out_idx,
                      bool is_bf16, cudaStream_t stream,
                      float* out_prob = nullptr);

struct ResidentExpertPtrs {
  const void* gate_w = nullptr;
  const void* gate_s = nullptr;
  const void* gate_b = nullptr;
  const void* down_w = nullptr;
  const void* down_s = nullptr;
  const void* down_b = nullptr;
};

// Zero-sync GPU-side fused MoE 1-token decode for fused_w13 (NVFP4 g=16 or Affine Q4)
// using a device pointer table `d_experts[num_experts]`.
void launch_fused_moe_1tok(const ResidentExpertPtrs* d_experts, int num_experts,
                           const int* d_topk_ids, const float* d_topk_wts, int top_k,
                           const void* d_x, void* d_act_scratch,
                           void* out_16, float* out_f32,
                           int hidden_size, int inter_size,
                           bool is_nvfp4, int group_size,
                           float gate_softcap, float up_softcap,
                           float w13_global_scale, float w2_global_scale,
                           int ep_world, int ep_rank,
                           bool is_bf16, cudaStream_t stream);

}  // namespace veystrix::engine::cuda::kernels
