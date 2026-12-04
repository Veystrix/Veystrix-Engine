// Native 1-layer Multi-Token Prediction (MTP) speculative drafter for
// Qwen 3.5 MoE (Cyber-Tiel) and Qwen 4 MoE checkpoints.
//
// Reuses the generic runtime's exact attention (`attn.gated_gqa` / `attn.qsa_gated`),
// MoE (`moe.softmax_topk`), and Hyper-Connection residual primitives so drafting
// stays lightweight (~0.45 GiB) and numerically faithful to the checkpoint.
#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include <mlx/mlx.h>

#include "generic/generic_model.hpp"

namespace veystrix::engine::generic {

namespace mx = mlx::core;

struct QwenMtpState {
  LayerState layer;
  std::optional<mx::array> last_hidden;  // [1, 1, H] BF16 from target's last accepted token
};

struct QwenMtpHyper {
  mx::array norm = mx::array(0.0f);
  QLinear down, up;
  std::optional<QLinear> inject;
};

class QwenMtpDrafter {
 public:
  static std::unique_ptr<QwenMtpDrafter> try_load(const Loader& loader, const Json& recipe, const KVPolicy& kv);

  int max_draft_tokens() const { return 6; }
  int64_t weight_bytes() const { return weight_bytes_; }
  bool is_hyper() const { return hyper_; }

  void reset(QwenMtpState& st) const;
  void truncate(QwenMtpState& st, int64_t new_n) const;

  // Record the target's latest accepted hidden state [1, S, H] (uses the last position).
  void set_last_hidden(QwenMtpState& st, const mx::array& hidden_1sh) const;

  // Advance the persistent MTP KV cache with `(hidden_i, tok_i)` pairs (batched [1, S, H]
  // + S tokens) so MTP attention sees real conversation context across rounds.
  void commit_steps(QwenMtpState& st, const mx::array& hiddens_1sh,
                    const std::vector<int32_t>& tokens,
                    const std::function<mx::array(const mx::array&)>& embed_fn) const;

  // Autoregressively draft up to `num_draft` tokens from `(st.last_hidden, anchor_token)`.
  // Uses `st.layer` (persistent MTP KV) during lookahead, then rewinds `st.layer` back to
  // its pre-draft length so only verified tokens are committed.
  std::vector<int32_t> draft(
      QwenMtpState& st, int32_t anchor_token, int num_draft,
      const std::function<mx::array(const mx::array&)>& embed_fn,
      const std::function<mx::array(const mx::array&)>& lm_head_fn,
      float min_cum_prob = 0.0f) const;

 private:
  mx::array rms_norm_op(const mx::array& x, const mx::array& w) const;
  std::pair<mx::array, mx::array> hyper_mix(const mx::array& h, const QwenMtpHyper& r) const;
  mx::array hyper_final(const mx::array& h, const QwenMtpHyper& r) const;

  bool hyper_ = false;
  bool one_centered_ = true;
  int hidden_ = 0;
  int hc_count_ = 4;
  float eps_ = 1e-6f;
  mx::array pre_fc_norm_emb_ = mx::array(0.0f);
  mx::array pre_fc_norm_hid_ = mx::array(0.0f);
  // Qwen 3.5 MoE: single fc(concat([emb, hid]))
  std::optional<QLinear> fc_;
  // Qwen 4 MoE: separate fc_embedding(emb) + fc_hidden(hid)
  std::optional<QLinear> fc_emb_;
  std::optional<QLinear> fc_hid_;
  // Standard residual norms (Qwen 3.5)
  mx::array in_norm_ = mx::array(0.0f);
  mx::array post_norm_ = mx::array(0.0f);
  mx::array final_norm_ = mx::array(0.0f);
  // Hyper-connection residuals (Qwen 4)
  QwenMtpHyper attn_hc_;
  QwenMtpHyper mlp_hc_;
  QwenMtpHyper final_hc_;

  std::unique_ptr<Mixer> mixer_;
  std::unique_ptr<Mlp> mlp_;
  int64_t weight_bytes_ = 0;
};

}  // namespace veystrix::engine::generic
