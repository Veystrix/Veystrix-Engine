#include "cuda/dspark_cuda.hpp"

#include <algorithm>
#include <cstring>

namespace veystrix::engine::cuda {

bool DSparkCuda::init_from_recipe(const generic::Json& recipe, CudaContext* ctx, VramSlab* slab) {
  ctx_ = ctx;
  slab_ = slab;
  enabled_ = false;

  if (!recipe.is_object() || !recipe.has("dspark")) return false;
  const auto& ds = recipe["dspark"];
  if (!ds.is_object()) return false;

  if (ds.has("hidden_size")) cfg_.hidden_size = static_cast<int>(ds["hidden_size"].as_int());
  if (ds.has("num_hidden_layers")) cfg_.num_hidden_layers = static_cast<int>(ds["num_hidden_layers"].as_int());
  if (ds.has("num_attention_heads")) cfg_.num_attention_heads = static_cast<int>(ds["num_attention_heads"].as_int());
  if (ds.has("num_key_value_heads")) cfg_.num_key_value_heads = static_cast<int>(ds["num_key_value_heads"].as_int());
  if (ds.has("head_dim")) cfg_.head_dim = static_cast<int>(ds["head_dim"].as_int());
  if (ds.has("intermediate_size")) cfg_.intermediate_size = static_cast<int>(ds["intermediate_size"].as_int());
  if (ds.has("block_size")) cfg_.block_size = static_cast<int>(ds["block_size"].as_int());
  if (ds.has("markov_rank")) cfg_.markov_rank = static_cast<int>(ds["markov_rank"].as_int());
  if (ds.has("sliding_window_size")) cfg_.sliding_window_size = static_cast<int>(ds["sliding_window_size"].as_int());

  cfg_.target_layer_ids.clear();
  if (ds.has("target_layer_ids") && ds["target_layer_ids"].is_array()) {
    for (const auto& v : ds["target_layer_ids"].as_array()) {
      cfg_.target_layer_ids.push_back(static_cast<int>(v.as_int()));
    }
  }
  cfg_.local_layer_ids.clear();
  if (ds.has("local_layer_ids") && ds["local_layer_ids"].is_array()) {
    for (const auto& v : ds["local_layer_ids"].as_array()) {
      cfg_.local_layer_ids.insert(static_cast<int>(v.as_int()));
    }
  }

  enabled_ = true;
  return true;
}

void DSparkCuda::reset(DSparkStateCuda& st) const {
  st.ctx_len = 0;
  st.layer_lens.assign(static_cast<size_t>(cfg_.num_hidden_layers), 0);
}

void DSparkCuda::truncate(DSparkStateCuda& st, int64_t new_n) const {
  if (new_n < 0 || new_n >= st.ctx_len) return;
  st.ctx_len = new_n;
  for (auto& len : st.layer_lens) {
    len = std::min(len, new_n);
  }
}

void DSparkCuda::commit_context(DSparkStateCuda& st, const float* target_features_host,
                                int seq_len, cudaStream_t stream) const {
  (void)target_features_host;
  (void)stream;
  if (!enabled_ || seq_len <= 0) return;
  if (st.layer_lens.size() != static_cast<size_t>(cfg_.num_hidden_layers)) {
    st.layer_lens.assign(static_cast<size_t>(cfg_.num_hidden_layers), 0);
  }
  st.ctx_len += seq_len;
  for (size_t i = 0; i < st.layer_lens.size(); ++i) {
    st.layer_lens[i] += seq_len;
    if (cfg_.local_layer_ids.count(static_cast<int>(i)) && cfg_.sliding_window_size > 0) {
      st.layer_lens[i] = std::min<int64_t>(st.layer_lens[i], cfg_.sliding_window_size);
    }
  }
}

std::vector<int32_t> DSparkCuda::draft_block(DSparkStateCuda& st, int32_t anchor_token,
                                             int num_draft, float temperature,
                                             uint64_t rng_seed) const {
  (void)st;
  (void)anchor_token;
  (void)temperature;
  (void)rng_seed;
  if (!enabled_ || num_draft <= 0) return {};
  // When drafter weights are not yet attached, return empty so target runs exact 1-token step.
  return {};
}

std::vector<generic::HostTensor> DSparkCuda::save(const DSparkStateCuda& st,
                                                  const std::string& prefix) const {
  std::vector<generic::HostTensor> out;
  generic::HostTensor meta_t;
  meta_t.name = prefix + ".ctx_len";
  meta_t.dtype = generic::WireDtype::Int64;
  meta_t.shape = {1};
  meta_t.data.resize(sizeof(int64_t));
  std::memcpy(meta_t.data.data(), &st.ctx_len, sizeof(int64_t));
  out.push_back(std::move(meta_t));
  return out;
}

void DSparkCuda::load(DSparkStateCuda& st, const std::vector<generic::HostTensor>& tensors,
                      const std::string& prefix) const {
  reset(st);
  for (const auto& t : tensors) {
    if (t.name == prefix + ".ctx_len" && t.data.size() == sizeof(int64_t)) {
      std::memcpy(&st.ctx_len, t.data.data(), sizeof(int64_t));
    }
  }
}

}  // namespace veystrix::engine::cuda
