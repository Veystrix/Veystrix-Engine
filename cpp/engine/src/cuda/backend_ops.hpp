#pragma once

#include <cstdint>
#include <cstddef>
#include <string>
#include <vector>

namespace veystrix::engine::cuda {

enum class DType : uint8_t {
  F32 = 0,
  F16 = 1,
  BF16 = 2,
  U32 = 3,
  U8 = 4,
  I32 = 5,
};

inline size_t dtype_bytes(DType dt) {
  switch (dt) {
    case DType::F32:
    case DType::U32:
    case DType::I32:
      return 4;
    case DType::F16:
    case DType::BF16:
      return 2;
    case DType::U8:
      return 1;
  }
  return 0;
}

struct TensorView {
  void* data = nullptr;
  DType dtype = DType::BF16;
  std::vector<int64_t> shape;
  int device_id = 0;

  int64_t numel() const {
    int64_t n = 1;
    for (int64_t d : shape) n *= d;
    return shape.empty() ? 0 : n;
  }
  size_t nbytes() const { return static_cast<size_t>(numel()) * dtype_bytes(dtype); }
};

struct QuantSpec {
  bool quantized = false;
  int group_size = 64;
  int bits = 4;
  std::string mode = "affine";
};

struct QLinearView {
  TensorView weight;   // packed uint32 (affine) or uint8 (nvfp4), or BF16/FP16 dense
  TensorView scales;   // optional (BF16/FP16 for affine, F8_E4M3/U8 for nvfp4)
  TensorView biases;   // optional (affine zero-point)
  TensorView bias;     // optional linear bias
  QuantSpec q;
  float global_scale = 1.0f;  // NVFP4 tensor global_scale / 2688.0f
  int64_t in_features = 0;
  int64_t out_features = 0;
};

struct AttnParams {
  int num_q_heads = 0;
  int num_kv_heads = 0;
  int head_dim = 0;
  float scale = 1.0f;
  int sliding_window = 0;
  bool causal = true;
};

struct RelSinkAttnParams : AttnParams {
  int rel_pos_max = 0;      // E
  int d_rel = 0;            // 0 if precomputed rel_logits
  bool defer_compact = false;
};

struct MoEConfig {
  int num_experts = 0;
  int top_k = 0;
  bool norm_topk_prob = true;
  float routed_scaling_factor = 1.0f;
  int hidden_size = 0;
  int intermediate_size = 0;
  QuantSpec q;
};

// Coarse-grained C++20 backend operations interface.
// Decouples recipe execution from kernel/device specifics and supports unit testing.
class IBackendOps {
 public:
  virtual ~IBackendOps() = default;

  virtual void rms_norm(const TensorView& x, const TensorView& weight, float eps,
                        TensorView& out) = 0;

  virtual void qlinear(const TensorView& x, const QLinearView& w, TensorView& out) = 0;

  virtual void paged_attn(const TensorView& q, const TensorView& k_cache,
                          const TensorView& v_cache, const AttnParams& params,
                          int64_t seq_len, TensorView& out) = 0;

  virtual void rel_sink_attn(const TensorView& q, const TensorView& k_cache,
                             const TensorView& v_cache, const TensorView& rel_logits,
                             const TensorView& sink, const RelSinkAttnParams& params,
                             int64_t seq_len, TensorView& out) = 0;

  virtual void short_conv4(const TensorView& x, const TensorView& weight,
                           const TensorView& bias, TensorView& conv_state,
                           int64_t seq_len, TensorView& out) = 0;

  virtual void loop_msg_qkv(const TensorView& x, const TensorView& msg_proj_w,
                            const TensorView& gate_w, TensorView& qkv_out) = 0;

  virtual void moe_hybrid_forward(int layer_idx, const TensorView& x,
                                  const TensorView& router_logits,
                                  const MoEConfig& cfg, TensorView& out) = 0;

  virtual int32_t sample(const TensorView& logits, float temperature, float top_p,
                         int top_k, uint64_t rng_seed) = 0;
};

}  // namespace veystrix::engine::cuda
