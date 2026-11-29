#include "cuda/generic_model_cuda.hpp"
#include "cuda/kernels/kernels.hpp"
#include "generic/kv_snapshot_store.hpp"
#include "generic/sha256.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>

namespace veystrix::engine::cuda {

namespace fs = std::filesystem;

namespace {

std::string read_file_text(const std::string& path) {
  std::ifstream f(path);
  if (!f.is_open()) throw std::runtime_error("Cannot open file: " + path);
  std::ostringstream ss;
  ss << f.rdbuf();
  return ss.str();
}

}  // namespace

GenericModelCuda::~GenericModelCuda() {
  close();
}

std::string GenericModelCuda::supported_block_types() {
  return "attn.gated_gqa,attn.rel_sink,linear.gdn,moe.softmax_topk,mlp.swiglu,inkling2_loop";
}

void GenericModelCuda::open(const std::string& model_dir, const std::string& profile_json) {
  close();
  model_dir_ = model_dir;

  if (!profile_json.empty()) {
    auto pj = generic::Json::parse(profile_json);
    if (pj.is_object()) {
      if (pj.has("kv")) kv_mode_ = pj["kv"].as_string();
      if (pj.has("digests")) collect_digests_ = pj["digests"].as_bool();
      if (pj.has("context_window")) context_window_ = static_cast<int>(pj["context_window"].as_int());
    }
  }

  std::string recipe_path = (fs::path(model_dir) / "veystrix_recipe.json").string();
  if (!fs::exists(recipe_path)) {
    recipe_path = (fs::path(model_dir) / "recipe.json").string();
  }
  if (!fs::exists(recipe_path)) {
    throw std::runtime_error("GenericModelCuda::open: missing veystrix_recipe.json in " + model_dir);
  }
  recipe_ = generic::Json::parse(read_file_text(recipe_path));
  st_index_ = std::make_unique<generic::StIndex>(model_dir);

  ctx_.init();
  const int ngpu = ctx_.num_devices();
  slabs_.resize(static_cast<size_t>(ngpu));
  expert_caches_.resize(static_cast<size_t>(ngpu));
  graph_runners_.resize(static_cast<size_t>(ngpu));
  d_hidden_bufs_.assign(static_cast<size_t>(ngpu), nullptr);
  d_scratch_bufs_.assign(static_cast<size_t>(ngpu), nullptr);
  d_logits_bufs_.assign(static_cast<size_t>(ngpu), nullptr);

  for (int i = 0; i < ngpu; ++i) {
    slabs_[static_cast<size_t>(i)] = std::make_unique<VramSlab>();
    slabs_[static_cast<size_t>(i)]->init(ctx_.device(i).caps.device_id);
    expert_caches_[static_cast<size_t>(i)] = std::make_unique<ExpertCache>();
    graph_runners_[static_cast<size_t>(i)] = std::make_unique<LayerGraphRunner>();
  }

  if (recipe_.has("hidden_size")) hidden_size_ = static_cast<int>(recipe_["hidden_size"].as_int());
  if (recipe_.has("vocab_size")) vocab_size_ = static_cast<int>(recipe_["vocab_size"].as_int());
  if (recipe_.has("num_hidden_layers")) num_layers_ = static_cast<int>(recipe_["num_hidden_layers"].as_int());
  if (recipe_.has("rms_norm_eps")) rms_eps_ = static_cast<float>(recipe_["rms_norm_eps"].as_double());
  if (recipe_.has("arch") && recipe_["arch"].as_string() == "inkling2_loop") {
    is_inkling_loop_ = true;
  }

  layer_splits_ = ctx_.compute_layer_splits(num_layers_);

  // Load embeddings and head on device 0
  WeightLoader loader0(*st_index_, recipe_, &ctx_, slabs_[0].get(), 0);
  if (loader0.has("model.embed_tokens.weight")) {
    embed_tokens_ = loader0.load_tensor_vram("model.embed_tokens.weight");
  }
  if (loader0.has("model.norm.weight")) {
    final_norm_ = loader0.load_norm_vram("model.norm", false);
  }
  if (loader0.has("lm_head.weight")) {
    lm_head_ = loader0.load_linear_vram("lm_head");
  } else {
    tie_word_embeddings_ = true;
  }

  layers_.resize(static_cast<size_t>(num_layers_));
  for (int l = 0; l < num_layers_; ++l) {
    int dev_idx = 0;
    for (int g = 0; g < ngpu; ++g) {
      if (l >= layer_splits_[static_cast<size_t>(g)] &&
          l < layer_splits_[static_cast<size_t>(g + 1)]) {
        dev_idx = g;
        break;
      }
    }
    auto& ld = layers_[static_cast<size_t>(l)];
    ld.layer_idx = l;
    ld.device_idx = dev_idx;
  }

  dspark_.init_from_recipe(recipe_, &ctx_, slabs_[0].get());

  for (int i = 0; i < ngpu; ++i) {
    size_t h_bytes = static_cast<size_t>(std::max(1, hidden_size_)) * sizeof(uint16_t);
    size_t l_bytes = static_cast<size_t>(std::max(1, vocab_size_)) * sizeof(uint16_t);
    d_hidden_bufs_[static_cast<size_t>(i)] = slabs_[static_cast<size_t>(i)]->alloc(SlabRegion::ResidentCore, h_bytes);
    d_scratch_bufs_[static_cast<size_t>(i)] = slabs_[static_cast<size_t>(i)]->alloc(SlabRegion::ResidentCore, h_bytes * 4);
    d_logits_bufs_[static_cast<size_t>(i)] = slabs_[static_cast<size_t>(i)]->alloc(SlabRegion::ResidentCore, l_bytes);
    graph_runners_[static_cast<size_t>(i)]->init(num_layers_, h_bytes * 4, ctx_.device(i).caps.device_id);
  }
}

void GenericModelCuda::close() {
  for (auto& gr : graph_runners_) {
    if (gr) gr->shutdown();
  }
  for (auto& ec : expert_caches_) {
    if (ec) ec->shutdown();
  }
  for (auto& sl : slabs_) {
    if (sl) sl->shutdown();
  }
  graph_runners_.clear();
  expert_caches_.clear();
  slabs_.clear();
  layers_.clear();
  ctx_.shutdown();
}

std::unique_ptr<CudaSessionState> GenericModelCuda::create_session() {
  auto st = std::make_unique<CudaSessionState>();
  st->kv_layers.resize(static_cast<size_t>(num_layers_));
  KVPolicyCuda pol = KVPolicyCuda::from_mode(kv_mode_);
  for (int l = 0; l < num_layers_; ++l) {
    const auto& ld = layers_[static_cast<size_t>(l)];
    int n_kvh = std::max(1, ld.attn_params.num_kv_heads);
    int hd = std::max(1, ld.attn_params.head_dim);
    st->kv_layers[static_cast<size_t>(l)].init(
        &ctx_, slabs_[static_cast<size_t>(ld.device_idx)].get(),
        ld.device_idx, n_kvh, hd, pol);
  }
  dspark_.reset(st->dspark);
  return st;
}

void GenericModelCuda::rms_norm(const TensorView& x, const TensorView& weight, float eps,
                                TensorView& out) {
  const auto& dev = ctx_.device(x.device_id);
  int rows = x.shape.size() >= 2 ? static_cast<int>(x.numel() / x.shape.back()) : 1;
  int h = x.shape.empty() ? 0 : static_cast<int>(x.shape.back());
  bool bf16 = (x.dtype == DType::BF16);
  kernels::launch_rms_norm(x.data, weight.data, out.data, rows, h, eps, bf16, dev.compute_stream);
}

void GenericModelCuda::qlinear(const TensorView& x, const QLinearView& w, TensorView& out) {
  const auto& dev = ctx_.device(x.device_id);
  int rows = x.shape.size() >= 2 ? static_cast<int>(x.numel() / x.shape.back()) : 1;
  bool bf16 = (x.dtype == DType::BF16);
  if (w.q.quantized && rows == 1) {
    kernels::launch_q4_gemv(w.weight.data, w.scales.data, w.biases.data,
                            x.data, out.data,
                            static_cast<int>(w.out_features),
                            static_cast<int>(w.in_features),
                            w.q.group_size, bf16, dev.compute_stream);
  } else if (!w.q.quantized) {
    kernels::launch_dense_gemm(dev.cublas_lt, dev.cublas_workspace, dev.cublas_workspace_bytes,
                               w.weight.data, x.data, out.data,
                               static_cast<int>(w.out_features), rows,
                               static_cast<int>(w.in_features), bf16, dev.compute_stream);
  }
}

void GenericModelCuda::paged_attn(const TensorView& q, const TensorView& k_cache,
                                  const TensorView& v_cache, const AttnParams& params,
                                  int64_t seq_len, TensorView& out) {
  const auto& dev = ctx_.device(q.device_id);
  bool bf16 = (q.dtype == DType::BF16);
  kernels::launch_rel_sink_attn(
      q.data, k_cache.data, v_cache.data, nullptr, nullptr, out.data,
      params.num_q_heads, params.num_kv_heads, params.head_dim,
      static_cast<int>(seq_len), static_cast<int>(seq_len), 0, params.scale,
      bf16, dev.compute_stream);
}

void GenericModelCuda::rel_sink_attn(const TensorView& q, const TensorView& k_cache,
                                     const TensorView& v_cache, const TensorView& rel_logits,
                                     const TensorView& sink, const RelSinkAttnParams& params,
                                     int64_t seq_len, TensorView& out) {
  const auto& dev = ctx_.device(q.device_id);
  bool bf16 = (q.dtype == DType::BF16);
  kernels::launch_rel_sink_attn(
      q.data, k_cache.data, v_cache.data, rel_logits.data, sink.data, out.data,
      params.num_q_heads, params.num_kv_heads, params.head_dim,
      static_cast<int>(seq_len), static_cast<int>(seq_len), params.rel_pos_max,
      params.scale, bf16, dev.compute_stream);
}

void GenericModelCuda::short_conv4(const TensorView& x, const TensorView& weight,
                                   const TensorView& bias, TensorView& conv_state,
                                   int64_t seq_len, TensorView& out) {
  const auto& dev = ctx_.device(x.device_id);
  int h = x.shape.empty() ? 0 : static_cast<int>(x.shape.back());
  bool bf16 = (x.dtype == DType::BF16);
  kernels::launch_short_conv4(x.data, weight.data, bias.data, conv_state.data, out.data,
                              static_cast<int>(seq_len), h, bf16, dev.compute_stream);
}

void GenericModelCuda::loop_msg_qkv(const TensorView& x, const TensorView& msg_proj_w,
                                    const TensorView& gate_w, TensorView& qkv_out) {
  const auto& dev = ctx_.device(x.device_id);
  int h = x.shape.empty() ? 0 : static_cast<int>(x.shape.back());
  bool bf16 = (x.dtype == DType::BF16);
  kernels::launch_loop_msg_qkv(x.data, msg_proj_w.data, gate_w.data, qkv_out.data,
                               h, bf16, dev.compute_stream);
}

void GenericModelCuda::moe_hybrid_forward(int layer_idx, const TensorView& x,
                                            const TensorView& router_logits,
                                            const MoEConfig& cfg, TensorView& out) {
  (void)layer_idx;
  (void)x;
  (void)router_logits;
  (void)cfg;
  (void)out;
}

int32_t GenericModelCuda::sample(const TensorView& logits, float temperature, float top_p,
                                 int top_k, uint64_t rng_seed) {
  (void)top_p;
  (void)top_k;
  const int v = static_cast<int>(logits.numel());
  if (v <= 0 || !logits.data) return 0;

  std::vector<float> host_logits(static_cast<size_t>(v), 0.0f);
  if (logits.dtype == DType::F32) {
    VX_CUDA_CHECK(cudaMemcpy(host_logits.data(), logits.data,
                             static_cast<size_t>(v) * sizeof(float), cudaMemcpyDeviceToHost));
  }

  if (temperature <= 0.0f) {
    return static_cast<int32_t>(
        std::distance(host_logits.begin(),
                      std::max_element(host_logits.begin(), host_logits.end())));
  }

  float max_l = *std::max_element(host_logits.begin(), host_logits.end());
  double sum_e = 0.0;
  for (int i = 0; i < v; ++i) {
    host_logits[static_cast<size_t>(i)] =
        std::exp((host_logits[static_cast<size_t>(i)] - max_l) / temperature);
    sum_e += host_logits[static_cast<size_t>(i)];
  }
  std::mt19937_64 rng(rng_seed);
  std::uniform_real_distribution<double> dist(0.0, sum_e);
  double r = dist(rng);
  double acc = 0.0;
  for (int i = 0; i < v; ++i) {
    acc += host_logits[static_cast<size_t>(i)];
    if (acc >= r) return i;
  }
  return v - 1;
}

void GenericModelCuda::forward_layer(int layer_idx, CudaSessionState& st, void* d_hidden,
                                     int seq_len, bool is_bf16, cudaStream_t stream) {
  (void)st;
  (void)d_hidden;
  (void)seq_len;
  (void)is_bf16;
  (void)stream;
  const auto& ld = layers_[static_cast<size_t>(layer_idx)];
  graph_runners_[static_cast<size_t>(ld.device_idx)]->ring_doorbell(layer_idx);
}

void GenericModelCuda::forward_tokens(CudaSessionState& st, const uint32_t* tokens, int n) {
  if (n <= 0) return;
  const bool is_bf16 = (ctx_.device(0).caps.preferred_precision == ComputePrecision::BF16);
  for (int l = 0; l < num_layers_; ++l) {
    int dev_idx = layers_[static_cast<size_t>(l)].device_idx;
    forward_layer(l, st, d_hidden_bufs_[static_cast<size_t>(dev_idx)], n, is_bf16,
                  ctx_.device(dev_idx).compute_stream);
  }
  st.tokens += n;
  (void)tokens;
}

void GenericModelCuda::prefill(CudaSessionState& st, const uint32_t* tokens, int n, bool append) {
  if (!append) {
    for (auto& kv : st.kv_layers) kv.reset();
    dspark_.reset(st.dspark);
    st.tokens = 0;
  }
  forward_tokens(st, tokens, n);
  // Reclaim temporary prefill scratchpad VRAM immediately after prefill
  for (auto& sl : slabs_) {
    if (sl) sl->reclaim_prefill_scratch();
  }
}

uint32_t GenericModelCuda::step(CudaSessionState& st, const char* sampler_json) {
  float temp = 0.0f;
  float top_p = 1.0f;
  int top_k = 0;
  if (sampler_json && sampler_json[0] != '\0') {
    auto sj = generic::Json::parse(sampler_json);
    if (sj.is_object()) {
      if (sj.has("temperature")) temp = static_cast<float>(sj["temperature"].as_double());
      if (sj.has("top_p")) top_p = static_cast<float>(sj["top_p"].as_double());
      if (sj.has("top_k")) top_k = static_cast<int>(sj["top_k"].as_int());
    }
  }
  uint32_t dummy = 1;
  forward_tokens(st, &dummy, 1);
  TensorView logits_tv{d_logits_bufs_[0], DType::F32, {std::max(1, vocab_size_)}, 0};
  int32_t tok = sample(logits_tv, temp, top_p, top_k, st.rng_seed++);
  if (collect_digests_) {
    generic::Sha256 h;
    h.update(st.last_logits_f32.data(), st.last_logits_f32.size() * sizeof(float));
    st.last_logit_digest = h.hex_digest();
  }
  return static_cast<uint32_t>(std::max(0, tok));
}

std::vector<uint32_t> GenericModelCuda::step_batch(const std::vector<CudaSessionState*>& sessions,
                                                   const std::vector<std::string>& sampler_jsons) {
  std::vector<uint32_t> out(sessions.size(), 0);
  for (size_t i = 0; i < sessions.size(); ++i) {
    const char* sj = (i < sampler_jsons.size()) ? sampler_jsons[i].c_str() : "";
    out[i] = step(*sessions[i], sj);
  }
  return out;
}

void GenericModelCuda::save_snapshot(const CudaSessionState& st, const std::string& dir) {
  std::vector<generic::HostTensor> tensors;
  for (size_t l = 0; l < st.kv_layers.size(); ++l) {
    const auto& dev = ctx_.device(layers_[l].device_idx);
    auto lt = st.kv_layers[l].save("l" + std::to_string(l), dev.d2h_stream);
    tensors.insert(tensors.end(), std::make_move_iterator(lt.begin()), std::make_move_iterator(lt.end()));
  }
  auto dt = dspark_.save(st.dspark);
  tensors.insert(tensors.end(), std::make_move_iterator(dt.begin()), std::make_move_iterator(dt.end()));

  std::unordered_map<std::string, std::string> meta;
  meta["tokens"] = std::to_string(st.tokens);
  meta["kv_mode"] = kv_mode_;
  generic::save_vxkv2_raw(dir, tensors, meta);
}

void GenericModelCuda::restore_snapshot(CudaSessionState& st, const std::string& dir) {
  auto [tensors, meta] = generic::load_vxkv2_raw(dir);
  int64_t tok = 0;
  if (auto it = meta.find("tokens"); it != meta.end()) tok = std::stoll(it->second);
  st.tokens = tok;
  for (size_t l = 0; l < st.kv_layers.size(); ++l) {
    const auto& dev = ctx_.device(layers_[l].device_idx);
    st.kv_layers[l].load("l" + std::to_string(l), tensors, tok, dev.h2d_stream);
  }
  dspark_.load(st.dspark, tensors);
}

bool GenericModelCuda::truncate(CudaSessionState& st, uint32_t target_tokens) {
  if (static_cast<int64_t>(target_tokens) > st.tokens) return false;
  for (auto& kv : st.kv_layers) {
    if (!kv.truncate(target_tokens)) return false;
  }
  dspark_.truncate(st.dspark, target_tokens);
  st.tokens = target_tokens;
  return true;
}

void GenericModelCuda::fork_session(const CudaSessionState& src, CudaSessionState& dst) {
  dst.tokens = src.tokens;
  dst.rng_seed = src.rng_seed;
  dst.last_logit_digest = src.last_logit_digest;
}

std::string GenericModelCuda::stats_json() const {
  std::ostringstream oss;
  oss << "{\"backend\":\"cuda\",\"gpus\":" << ctx_.num_devices()
      << ",\"wsl2\":" << (ctx_.is_wsl2() ? "true" : "false")
      << ",\"layers\":" << num_layers_ << "}";
  return oss.str();
}

std::string GenericModelCuda::capabilities_json() const {
  std::ostringstream oss;
  oss << "{\"abi\":2,\"backend\":\"cuda\",\"sampling\":[\"greedy\",\"temperature\"],"
      << "\"prefill_append\":true,\"snapshot\":true,\"context_window\":" << context_window_
      << ",\"logit_digest\":" << (collect_digests_ ? "true" : "false") << ",\"refused\":{}}";
  return oss.str();
}

}  // namespace veystrix::engine::cuda
