// Native 1-layer Multi-Token Prediction (MTP) speculative drafter for
// Qwen 3.5 MoE (Cyber-Tiel) and Qwen 4 MoE checkpoints.
#include "generic/qwen_mtp.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "engine.hpp"
#include "memory_budget.hpp"

namespace veystrix::engine::generic {

namespace {

bool env_flag_default(const char* name, bool def) {
  const char* e = std::getenv(name);
  if (!e || !*e) return def;
  return std::strcmp(e, "0") != 0 && std::strcmp(e, "off") != 0 && std::strcmp(e, "false") != 0;
}

Json clone_with_tensors(const Json& src, const std::string& tensors_tmpl) {
  // Build a minimal Json object by patching the "tensors" field in a copy.
  Json out = src;
  // Json objects store fields in a map; serialize/reparse or mutate via Json::parse.
  // Since Json in json_lite.hpp is immutable after parse, construct JSON text for this small block.
  std::string s = "{";
  bool first = true;
  for (const auto& [k, v] : src.obj("block")) {
    if (!first) s += ",";
    first = false;
    s += "\"" + k + "\":";
    if (k == "tensors") {
      s += "\"" + tensors_tmpl + "\"";
    } else if (v.is_string()) {
      s += "\"" + v.str() + "\"";
    } else if (v.is_bool()) {
      s += v.boolean() ? "true" : "false";
    } else if (v.is_number()) {
      char buf[64];
      std::snprintf(buf, sizeof buf, "%.17g", v.num());
      s += buf;
    } else if (v.is_null()) {
      s += "null";
    } else if (v.is_array()) {
      s += "[";
      bool af = true;
      for (const auto& elem : v.arr()) {
        if (!af) s += ",";
        af = false;
        if (elem.is_string()) s += "\"" + elem.str() + "\"";
        else if (elem.is_bool()) s += elem.boolean() ? "true" : "false";
        else if (elem.is_number()) {
          char buf[64];
          std::snprintf(buf, sizeof buf, "%.17g", elem.num());
          s += buf;
        }
      }
      s += "]";
    } else if (v.is_object()) {
      // Nested object (e.g., rope or indexer)
      s += "{";
      bool nf = true;
      for (const auto& [nk, nv] : v.obj()) {
        if (!nf) s += ",";
        nf = false;
        s += "\"" + nk + "\":";
        if (nv.is_string()) s += "\"" + nv.str() + "\"";
        else if (nv.is_bool()) s += nv.boolean() ? "true" : "false";
        else if (nv.is_number()) {
          char buf[64];
          std::snprintf(buf, sizeof buf, "%.17g", nv.num());
          s += buf;
        } else if (nv.is_array()) {
          s += "[";
          bool af2 = true;
          for (const auto& e2 : nv.arr()) {
            if (!af2) s += ",";
            af2 = false;
            if (e2.is_number()) {
              char buf[64];
              std::snprintf(buf, sizeof buf, "%.17g", e2.num());
              s += buf;
            }
          }
          s += "]";
        }
      }
      s += "}";
    }
  }
  s += "}";
  return Json::parse(s);
}

}  // namespace

mx::array QwenMtpDrafter::rms_norm_op(const mx::array& x, const mx::array& w) const {
  if (!hyper_) return mx::fast::rms_norm(x, w, eps_);
  const mx::Dtype d = x.dtype();
  if (x.shape(-1) == hc_count_ * hidden_) {
    mx::Shape gs(x.shape().begin(), x.shape().end() - 1);
    gs.push_back(hc_count_);
    gs.push_back(hidden_);
    mx::array y = mx::astype(mx::reshape(x, gs), mx::float32);
    y = y * mx::rsqrt(mx::mean(mx::square(y), -1, true) + eps_);
    mx::array g = mx::astype(mx::reshape(w, mx::Shape{hc_count_, hidden_}), mx::float32);
    if (!one_centered_) g = 1.0f + g;
    return mx::astype(mx::reshape(y * g, x.shape()), d);
  }
  mx::array y = mx::astype(x, mx::float32);
  y = y * mx::rsqrt(mx::mean(mx::square(y), -1, true) + eps_);
  mx::array g = mx::astype(w, mx::float32);
  if (!one_centered_) g = 1.0f + g;
  return mx::astype(y * g, d);
}

std::pair<mx::array, mx::array> QwenMtpDrafter::hyper_mix(const mx::array& h, const QwenMtpHyper& r) const {
  mx::Shape gs(h.shape().begin(), h.shape().end() - 1);
  gs.push_back(hc_count_);
  gs.push_back(hidden_);
  mx::array normed = rms_norm_op(h, r.norm);
  mx::array hc_arr = mx::array(hc_count_);
  mx::array low = r.down(normed) / hc_arr;
  mx::array mix = mx::sigmoid(r.up(engine::hc_silu(low)));
  mx::array mixed = mx::mean(mx::reshape(mix, gs) * mx::reshape(normed, gs), -2);
  mx::array two = mx::array(2);
  mx::array w = two * mx::sigmoid((*r.inject)(normed) / hc_arr);
  return {mixed, w};
}

mx::array QwenMtpDrafter::hyper_final(const mx::array& h, const QwenMtpHyper& r) const {
  mx::Shape gs(h.shape().begin(), h.shape().end() - 1);
  gs.push_back(hc_count_);
  gs.push_back(hidden_);
  mx::array normed = rms_norm_op(h, r.norm);
  mx::array hc_arr = mx::array(hc_count_);
  mx::array low = r.down(normed) / hc_arr;
  mx::array mix = mx::sigmoid(r.up(engine::hc_silu(low)));
  return mx::mean(mx::reshape(mix, gs) * mx::reshape(normed, gs), -2);
}

std::unique_ptr<QwenMtpDrafter> QwenMtpDrafter::try_load(const Loader& loader, const Json& recipe,
                                                         const KVPolicy& kv) {
  if (!env_flag_default("VEYSTRIX_QWEN_MTP", true)) return nullptr;

  const std::string mtype = recipe.get_str("model_type", "");
  const bool is_q35 = (mtype == "qwen3_5_moe" || mtype == "qwen3_5_moe_text");
  const bool is_q4 = (mtype == "qwen4_moe" || mtype == "qwen4_moe_text" ||
                      mtype == "qwen4_exp" || mtype == "qwen4_exp_text");
  if (!is_q35 && !is_q4) return nullptr;

  std::string pfx;
  if (loader.has("language_model.mtp.layers.0.self_attn.q_proj.weight")) {
    pfx = "language_model.mtp.";
  } else if (loader.has("mtp.layers.0.self_attn.q_proj.weight")) {
    pfx = "mtp.";
  } else {
    return nullptr;
  }

  auto d = std::make_unique<QwenMtpDrafter>();
  d->hidden_ = static_cast<int>(recipe.at("hidden_size").i64("hidden_size"));
  d->eps_ = static_cast<float>(recipe.get_num("rms_norm_eps", 1e-6));
  const bool shift = recipe.get_bool("norm_shift", false);

  const Json* residual = recipe.find("residual");
  d->hyper_ = residual && residual->is_object() && residual->get_str("type", "") == "hyper";
  if (d->hyper_) {
    d->hc_count_ = static_cast<int>(residual->get_i64("hc_count", 4));
    d->one_centered_ = residual->get_str("gain", "one") == "one";
  }

  auto load_hc = [&](const std::string& p, bool with_inject) {
    QwenMtpHyper r;
    r.norm = loader.tensor(p + ".hc_norm.weight");
    r.down = loader.linear(p + ".input_mix_weight_down");
    r.up = loader.linear(p + ".input_mix_weight_up");
    if (with_inject) r.inject = loader.linear(p + ".block_inject_weight");
    return r;
  };

  try {
    d->pre_fc_norm_emb_ = d->hyper_ ? loader.tensor(pfx + "pre_fc_norm_embedding.weight")
                                    : loader.norm_weight(pfx + "pre_fc_norm_embedding", shift);
    d->pre_fc_norm_hid_ = d->hyper_ ? loader.tensor(pfx + "pre_fc_norm_hidden.weight")
                                    : loader.norm_weight(pfx + "pre_fc_norm_hidden", shift);
    if (d->hyper_) {
      d->fc_emb_ = loader.linear(pfx + "fc_embedding");
      d->fc_hid_ = loader.linear(pfx + "fc_hidden");
      d->attn_hc_ = load_hc(pfx + "layers.0.attn_hyper_connection", true);
      d->mlp_hc_ = load_hc(pfx + "layers.0.mlp_hyper_connection", true);
      d->final_hc_ = load_hc(pfx + "hyper_connection_mixer", false);
    } else {
      d->fc_ = loader.linear(pfx + "fc");
      d->in_norm_ = loader.norm_weight(pfx + "layers.0.input_layernorm", shift);
      d->post_norm_ = loader.norm_weight(pfx + "layers.0.post_attention_layernorm", shift);
      d->final_norm_ = loader.norm_weight(pfx + "norm", shift);
    }

    const Json& blocks = recipe.at("blocks");
    const Json& attn_def = blocks.at("attn");
    const Json& moe_def = blocks.at("moe");

    // Keep MTP's single MoE layer resident (~0.43 GiB) unless explicitly disabled,
    // so drafting K tokens takes ~2-3 ms with zero SSD reads.
    const bool mtp_resident = env_flag_default("VEYSTRIX_QWEN_MTP_RESIDENT", true);
    Json mtp_attn_def = clone_with_tensors(attn_def, pfx + "layers.{L}.self_attn");
    Json mtp_moe_def = clone_with_tensors(moe_def, pfx + "layers.{L}.mlp");

    KVPolicy mtp_kv = KVPolicy::from_mode("bf16");
    BlockCtx mc{loader, mtp_attn_def, 0, mtp_resident, &mtp_kv};
    const std::string mtype_blk = mtp_attn_def.at("type").str("type");
    d->mixer_ = mixer_registry().at(mtype_blk)(mc);

    BlockCtx pc{loader, mtp_moe_def, 0, mtp_resident, &mtp_kv};
    const std::string ptype_blk = mtp_moe_def.at("type").str("type");
    d->mlp_ = mlp_registry().at(ptype_blk)(pc);

    std::vector<mx::array> ev{d->pre_fc_norm_emb_, d->pre_fc_norm_hid_};
    if (d->hyper_) {
      auto add_hc = [&](const QwenMtpHyper& r) {
        ev.push_back(r.norm);
        for (const QLinear* q : {&r.down, &r.up, r.inject ? &*r.inject : nullptr})
          if (q)
            for (const auto* a : {&q->w, &q->scales, &q->biases, &q->bias})
              if (*a) ev.push_back(**a);
      };
      add_hc(d->attn_hc_);
      add_hc(d->mlp_hc_);
      add_hc(d->final_hc_);
    } else {
      ev.push_back(d->in_norm_);
      ev.push_back(d->post_norm_);
      ev.push_back(d->final_norm_);
    }
    mx::eval(ev);
    mx::clear_cache();

    int64_t bytes = d->mixer_->weight_bytes() + d->mlp_->weight_bytes();
    if (d->fc_) bytes += d->fc_->nbytes();
    if (d->fc_emb_) bytes += d->fc_emb_->nbytes();
    if (d->fc_hid_) bytes += d->fc_hid_->nbytes();
    d->weight_bytes_ = bytes;
    return d;
  } catch (const std::exception& exc) {
    std::fprintf(stderr, "[generic] QwenMtpDrafter disabled (%s)\n", exc.what());
    return nullptr;
  }
}

void QwenMtpDrafter::reset(QwenMtpState& st) const {
  mixer_->reset(st.layer);
  st.last_hidden.reset();
}

void QwenMtpDrafter::truncate(QwenMtpState& st, int64_t new_n) const {
  if (new_n <= 0) {
    reset(st);
    return;
  }
  if (st.layer.kv) {
    if (!st.layer.kv->truncate(new_n)) {
      mixer_->reset(st.layer);
      return;
    }
  }
  st.layer.tokens = std::min<int64_t>(st.layer.tokens, new_n);
}

void QwenMtpDrafter::set_last_hidden(QwenMtpState& st, const mx::array& hidden_1sh) const {
  const int S = hidden_1sh.shape(1);
  if (S <= 0) return;
  st.last_hidden = mx::contiguous(mx::slice(hidden_1sh, {0, S - 1, 0}, {1, S, hidden_1sh.shape(2)}));
}

void QwenMtpDrafter::commit_steps(QwenMtpState& st, const mx::array& hiddens_1sh,
                                  const std::vector<int32_t>& tokens,
                                  const std::function<mx::array(const mx::array&)>& embed_fn) const {
  const int S = static_cast<int>(tokens.size());
  if (S <= 0 || hiddens_1sh.shape(1) != S) return;
  mx::array tids(tokens.data(), mx::Shape{1, S}, mx::int32);
  mx::array emb = embed_fn(tids);
  mx::array e_n = rms_norm_op(emb, pre_fc_norm_emb_);
  mx::array h_n = rms_norm_op(hiddens_1sh, pre_fc_norm_hid_);
  if (hyper_) {
    mx::array h_streams = mx::reshape(h_n, {1, S, hc_count_, hidden_});
    mx::array e_fc = mx::expand_dims((*fc_emb_)(e_n), -2);
    mx::array h_fc = (*fc_hid_)(h_streams);
    mx::array h = mx::reshape(mx::add(e_fc, h_fc), {1, S, hc_count_ * hidden_});
    auto [m1, w1] = hyper_mix(h, attn_hc_);
    (void)mixer_->forward(m1, st.layer);
  } else {
    mx::array x = (*fc_)(mx::concatenate({e_n, h_n}, -1));
    (void)mixer_->forward(mx::fast::rms_norm(x, in_norm_, eps_), st.layer);
  }
}

std::vector<int32_t> QwenMtpDrafter::draft(
    QwenMtpState& st, int32_t anchor_token, int num_draft,
    const std::function<mx::array(const mx::array&)>& embed_fn,
    const std::function<mx::array(const mx::array&)>& lm_head_fn,
    float min_cum_prob) const {
  if (num_draft <= 0 || !st.last_hidden) return {};

  const int64_t saved_n = st.layer.tokens;
  const std::vector<mx::array> saved_arrays = st.layer.arrays;

  std::vector<int32_t> out;
  out.reserve(static_cast<size_t>(num_draft));
  mx::array cur_hid = *st.last_hidden;  // [1, 1, H] or [1, 1, hc_count * H]
  int32_t cur_tok = anchor_token;
  float cum_prob = 1.0f;

  for (int k = 0; k < num_draft; ++k) {
    mx::array tid = mx::array(&cur_tok, mx::Shape{1, 1}, mx::int32);
    mx::array emb = embed_fn(tid);  // [1, 1, H]
    mx::array e_n = rms_norm_op(emb, pre_fc_norm_emb_);
    mx::array h_n = rms_norm_op(cur_hid, pre_fc_norm_hid_);

    MlpStats ms;
    mx::array next_hid = mx::array(0.0f);
    mx::array head_in = mx::array(0.0f);
    if (hyper_) {
      mx::array h_streams = mx::reshape(h_n, {1, 1, hc_count_, hidden_});
      mx::array e_fc = mx::expand_dims((*fc_emb_)(e_n), -2);
      mx::array h_fc = (*fc_hid_)(h_streams);
      mx::array h = mx::reshape(mx::add(e_fc, h_fc), {1, 1, hc_count_ * hidden_});
      auto [m1, w1] = hyper_mix(h, attn_hc_);
      mx::array r1 = mixer_->forward(m1, st.layer);
      h = h + mx::reshape(mx::expand_dims(r1, -2) * mx::expand_dims(w1, -1), h.shape());
      auto [m2, w2] = hyper_mix(h, mlp_hc_);
      std::vector<mx::array> ys = mlp_->forward({m2}, ms);
      h = h + mx::reshape(mx::expand_dims(ys[0], -2) * mx::expand_dims(w2, -1), h.shape());
      next_hid = h;
      head_in = hyper_final(h, final_hc_);
    } else {
      mx::array h = (*fc_)(mx::concatenate({e_n, h_n}, -1));
      mx::array r1 = mixer_->forward(mx::fast::rms_norm(h, in_norm_, eps_), st.layer);
      h = mx::add(h, r1);
      std::vector<mx::array> ys = mlp_->forward({mx::fast::rms_norm(h, post_norm_, eps_)}, ms);
      h = mx::add(h, ys[0]);
      next_hid = h;
      head_in = mx::fast::rms_norm(next_hid, final_norm_, eps_);
    }

    mx::array logits = mx::reshape(lm_head_fn(head_in), {1, -1});  // [1, V]
    mx::array top1 = mx::argmax(logits, -1);

    if (min_cum_prob > 0.0f) {
      mx::array lg32 = mx::astype(logits, mx::float32);
      mx::array lse = mx::logsumexp(lg32, -1);
      mx::array maxv = mx::max(lg32, -1);
      mx::array p1 = mx::exp(mx::subtract(maxv, lse));
      mx::eval(std::vector<mx::array>{top1, p1, next_hid});
      const float prob = p1.data<float>()[0];
      cum_prob *= prob;
      if (cum_prob < min_cum_prob) break;
    } else {
      mx::eval(std::vector<mx::array>{top1, next_hid});
    }

    const int32_t tok = static_cast<int32_t>(top1.data<uint32_t>()[0]);
    out.push_back(tok);
    cur_tok = tok;
    cur_hid = next_hid;
  }

  // Rewind MTP KV back to saved_n so only verified target hidden states are committed.
  if (st.layer.kv) st.layer.kv->truncate(saved_n);
  st.layer.arrays = saved_arrays;
  st.layer.tokens = saved_n;
  return out;
}

}  // namespace veystrix::engine::generic
