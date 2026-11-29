#pragma once

#include <cstdint>
#include <cuda_runtime.h>
#include <cublasLt.h>

namespace veystrix::engine::cuda::kernels {

void launch_rms_norm(const void* x, const void* w, void* out,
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

void launch_dense_gemm(cublasLtHandle_t lt, void* workspace, size_t workspace_bytes,
                       const void* a, const void* b, void* c,
                       int m, int n, int k, bool is_bf16, cudaStream_t stream);

void launch_rel_sink_attn(const void* q, const void* k_cache, const void* v_cache,
                          const void* rel_logits, const void* sink, void* out,
                          int num_q_heads, int num_kv_heads, int head_dim,
                          int q_len, int kv_len, int rel_max, float scale,
                          bool is_bf16, cudaStream_t stream);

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

void launch_loop_msg_qkv(const void* x, const void* msg_proj_w, const void* gate_w,
                         void* qkv_out, int hidden_dim, bool is_bf16,
                         cudaStream_t stream);

void launch_topk_softmax(const void* router_logits, int* topk_ids, float* topk_weights,
                         int num_tokens, int num_experts, int top_k,
                         bool norm_topk, float scale, bool is_bf16,
                         cudaStream_t stream);

void launch_swiglu(const void* gate, const void* up, void* out,
                   int n, bool is_bf16, cudaStream_t stream);

void launch_add_residual(void* dst, const void* src, int n,
                         bool is_bf16, cudaStream_t stream);

}  // namespace veystrix::engine::cuda::kernels
