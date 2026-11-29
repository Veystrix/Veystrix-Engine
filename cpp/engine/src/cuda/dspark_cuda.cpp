#include "cuda/dspark_cuda.hpp"
#include "cuda/kernels/kernels.hpp"
#include "cuda/weight_loader.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>
#include <numeric>
#include <random>
#include <stdexcept>

namespace veystrix::engine::cuda {

namespace {

inline float fp16_to_f32(uint16_t bits) {
  __half h;
  std::memcpy(&h, &bits, sizeof(h));
  return __half2float(h);
}

inline float bf16_to_f32(uint16_t bits) {
  __nv_bfloat16 b;
  std::memcpy(&b, &bits, sizeof(b));
  return __bfloat162float(b);
}

inline uint16_t f32_to_fp16(float v) {
  __half h = __float2half_rn(v);
  uint16_t bits;
  std::memcpy(&bits, &h, sizeof(bits));
  return bits;
}

inline uint16_t f32_to_bf16(float v) {
  __nv_bfloat16 b = __float2bfloat16_rn(v);
  uint16_t bits;
  std::memcpy(&bits, &b, sizeof(bits));
  return bits;
}

std::vector<float> read_f32_host(const generic::StIndex& idx, const std::string& name) {
  const auto& meta = idx.at(name);
  std::vector<uint8_t> raw(static_cast<size_t>(meta.nbytes));
  idx.read_raw(name, raw.data(), raw.size());
  if (meta.dtype == "F32") {
    std::vector<float> out(raw.size() / 4);
    std::memcpy(out.data(), raw.data(), raw.size());
    return out;
  }
  const size_t n = raw.size() / 2;
  std::vector<float> out(n);
  const uint16_t* p = reinterpret_cast<const uint16_t*>(raw.data());
  const bool is_bf16 = (meta.dtype == "BF16");
  for (size_t i = 0; i < n; ++i) {
    out[i] = is_bf16 ? bf16_to_f32(p[i]) : fp16_to_f32(p[i]);
  }
  return out;
}

QLinearView upload_dense_linear_f32(const std::vector<float>& vals, int out_dim, int in_dim,
                                    VramSlab* slab, int dev_idx, bool is_bf16) {
  std::vector<uint16_t> w16(static_cast<size_t>(out_dim) * in_dim);
  for (size_t i = 0; i < w16.size(); ++i) {
    w16[i] = is_bf16 ? f32_to_bf16(vals[i]) : f32_to_fp16(vals[i]);
  }
  size_t bytes = w16.size() * sizeof(uint16_t);
  void* d_ptr = slab->alloc(SlabRegion::ResidentCore, bytes);
  if (!d_ptr) throw std::runtime_error("VRAM slab exhausted uploading DSpark dense linear");
  VX_CUDA_CHECK(cudaMemcpy(d_ptr, w16.data(), bytes, cudaMemcpyHostToDevice));
  QLinearView ql;
  ql.weight.data = d_ptr;
  ql.weight.dtype = is_bf16 ? DType::BF16 : DType::F16;
  ql.weight.shape = {out_dim, in_dim};
  ql.weight.device_id = dev_idx;
  ql.in_features = in_dim;
  ql.out_features = out_dim;
  ql.q.quantized = false;
  return ql;
}

}  // namespace

DSparkCuda::~DSparkCuda() {
  shutdown();
}

void DSparkCuda::shutdown() {
  scratch_.free_all();
  scratch_.slab = nullptr;
  weights_loaded_ = false;
  enabled_ = false;
  layers_.clear();
  fuse_alpha_.clear();
}

void* DSparkCuda::DSparkScratch::ensure(void*& ptr, size_t& cap, size_t need) {
  if (need == 0) return ptr;
  if (ptr && cap >= need) return ptr;
  VX_CUDA_CHECK(cudaSetDevice(device_id));
  if (ptr) {
    if (slab) {
      slab->free(SlabRegion::Scratch, ptr, cap);
    } else {
      cudaFree(ptr);
    }
    ptr = nullptr;
    cap = 0;
  }
  size_t alloc_sz = (need + 255ULL) & ~255ULL;
  if (slab) {
    ptr = slab->alloc(SlabRegion::Scratch, alloc_sz);
    if (!ptr) {
      throw std::runtime_error("DSparkScratch::ensure: VramSlab exhausted requesting " +
                               std::to_string(alloc_sz) + " bytes");
    }
  } else {
    VX_CUDA_CHECK(cudaMalloc(&ptr, alloc_sz));
  }
  cap = alloc_sz;
  return ptr;
}

void DSparkCuda::DSparkScratch::free_all() {
  auto rel = [&](void*& p, size_t& c) {
    if (p) {
      if (slab) {
        slab->free(SlabRegion::Scratch, p, c);
      } else {
        cudaSetDevice(device_id);
        cudaFree(p);
      }
      p = nullptr;
    }
    c = 0;
  };
  rel(d_acc, acc_bytes);
  rel(d_ctx, ctx_bytes);
  rel(d_k, k_bytes);
  rel(d_v, v_bytes);
  rel(d_tmp_k, tmp_k_bytes);
  rel(d_tmp_v, tmp_v_bytes);
  rel(d_x, x_bytes);
  rel(d_h, h_bytes);
  rel(d_q, q_bytes);
  rel(d_attn, attn_bytes);
  rel(d_o, o_bytes);
  rel(d_gate, gate_bytes);
  rel(d_up, up_bytes);
  rel(d_act, act_bytes);
  rel(d_k_cat, k_cat_bytes);
  rel(d_v_cat, v_cat_bytes);
  rel(d_frnn, frnn_bytes);
  rel(d_hf, hf_bytes);
  rel(d_ctx_rnn, ctx_rnn_bytes);
  rel(d_prev_emb, prev_emb_bytes);
  rel(d_latent, latent_bytes);
  rel(d_hcorr, hcorr_bytes);
  rel(d_hstep, hstep_bytes);
  rel(d_hb, hb_bytes);
  rel(d_dequant, dequant_bytes);
  hb_uploaded = false;
}

DSparkStateCuda::~DSparkStateCuda() {
  free_gpu();
}

void DSparkStateCuda::free_gpu() {
  bool any = false;
  for (void* p : d_k_caches) if (p) any = true;
  for (void* p : d_v_caches) if (p) any = true;
  for (void* p : d_last_features) if (p) any = true;
  if (!any) return;
  cudaSetDevice(device_id);
  for (void*& p : d_k_caches) {
    if (p) { cudaFree(p); p = nullptr; }
  }
  for (void*& p : d_v_caches) {
    if (p) { cudaFree(p); p = nullptr; }
  }
  for (void*& p : d_last_features) {
    if (p) { cudaFree(p); p = nullptr; }
  }
  layer_lens.clear();
  layer_caps.clear();
}

bool DSparkCuda::init_from_recipe(const generic::Json& recipe, CudaContext* ctx, VramSlab* slab,
                                  const generic::StIndex* st_index) {
  shutdown();
  ctx_ = ctx;
  slab_ = slab;
  if (ctx_ && ctx_->is_initialized()) {
    scratch_.device_id = ctx_->device(0).caps.device_id;
  }
  scratch_.slab = slab_;
  enabled_ = false;
  weights_loaded_ = false;
  layers_.clear();
  fuse_alpha_.clear();

  if (!recipe.is_object()) return false;

  const generic::Json* ds = nullptr;
  if (recipe.has("mtp") && recipe.at("mtp").is_object()) {
    const auto& mtp = recipe.at("mtp");
    if (mtp.get_bool("present", false) && mtp.get_str("draft_type", "") == "dspark") {
      ds = &mtp;
    }
  }
  if (!ds && recipe.has("dspark") && recipe.at("dspark").is_object()) {
    ds = &recipe.at("dspark");
  }
  if (!ds) return false;

  cfg_.hidden_size = static_cast<int>(ds->get_i64("hidden_size", recipe.get_i64("hidden_size", cfg_.hidden_size)));
  cfg_.num_hidden_layers = static_cast<int>(ds->get_i64("num_hidden_layers", cfg_.num_hidden_layers));
  cfg_.num_attention_heads = static_cast<int>(ds->get_i64("num_attention_heads", cfg_.num_attention_heads));
  cfg_.num_key_value_heads = static_cast<int>(ds->get_i64("num_key_value_heads", cfg_.num_key_value_heads));
  cfg_.head_dim = static_cast<int>(ds->get_i64("head_dim", cfg_.head_dim));
  cfg_.intermediate_size = static_cast<int>(ds->get_i64("intermediate_size", cfg_.intermediate_size));
  cfg_.rms_norm_eps = static_cast<float>(ds->get_num("rms_norm_eps", cfg_.rms_norm_eps));
  cfg_.rope_theta = static_cast<float>(ds->get_num("rope_theta", cfg_.rope_theta));
  cfg_.block_size = static_cast<int>(ds->get_i64("block_size", cfg_.block_size));
  cfg_.markov_rank = static_cast<int>(ds->get_i64("markov_rank", cfg_.markov_rank));
  cfg_.sliding_window_size = static_cast<int>(ds->get_i64("sliding_window_size", cfg_.sliding_window_size));

  cfg_.target_layer_ids.clear();
  if (ds->has("target_layer_ids") && ds->at("target_layer_ids").is_array()) {
    for (const auto& v : ds->at("target_layer_ids").arr()) {
      cfg_.target_layer_ids.push_back(v.i32());
    }
  }
  cfg_.local_layer_ids.clear();
  if (ds->has("local_layer_ids") && ds->at("local_layer_ids").is_array()) {
    for (const auto& v : ds->at("local_layer_ids").arr()) {
      cfg_.local_layer_ids.insert(v.i32());
    }
  }

  enabled_ = true;
  if (!st_index || !ctx_ || !slab_ || cfg_.target_layer_ids.size() < 2) {
    return true;
  }

  // Detect tensor prefix ("", "mtp.", "model.")
  std::string pfx;
  bool found_pfx = false;
  for (const char* cand : {"", "mtp.", "model."}) {
    if (st_index->has(std::string(cand) + "fuse_weight") &&
        st_index->has(std::string(cand) + "mask_embed")) {
      pfx = cand;
      found_pfx = true;
      break;
    }
  }
  if (!found_pfx) return true;

  const int dev_id = ctx_->device(0).caps.device_id;
  const bool is_bf16 = (ctx_->device(0).caps.preferred_precision == ComputePrecision::BF16);
  VX_CUDA_CHECK(cudaSetDevice(dev_id));
  WeightLoader loader(*st_index, recipe, ctx_, slab_, 0);

  // 1. Fuse weights -> row-wise softmax fuse_alpha_[num_layers + 1][num_targets]
  auto fw = read_f32_host(*st_index, pfx + "fuse_weight");
  const int n_rows = cfg_.num_hidden_layers + 1;
  const int n_t = static_cast<int>(cfg_.target_layer_ids.size());
  if (static_cast<int>(fw.size()) < n_rows * n_t) return true;
  fuse_alpha_.assign(static_cast<size_t>(n_rows), std::vector<float>(static_cast<size_t>(n_t), 0.0f));
  for (int r = 0; r < n_rows; ++r) {
    float mx = fw[static_cast<size_t>(r * n_t)];
    for (int t = 1; t < n_t; ++t) mx = std::max(mx, fw[static_cast<size_t>(r * n_t + t)]);
    float sum = 0.0f;
    for (int t = 0; t < n_t; ++t) {
      fuse_alpha_[static_cast<size_t>(r)][static_cast<size_t>(t)] =
          std::exp(fw[static_cast<size_t>(r * n_t + t)] - mx);
      sum += fuse_alpha_[static_cast<size_t>(r)][static_cast<size_t>(t)];
    }
    for (int t = 0; t < n_t; ++t) {
      fuse_alpha_[static_cast<size_t>(r)][static_cast<size_t>(t)] /= std::max(sum, 1e-12f);
    }
  }

  mask_embed_ = loader.load_tensor_vram_compute(pfx + "mask_embed");
  if (!loader.has(pfx + "norm.weight")) return true;
  final_norm_ = loader.load_norm_vram(pfx + "norm", false);

  // 2. Load 3 dense drafter layers into VRAM on GPU 0
  layers_.resize(static_cast<size_t>(cfg_.num_hidden_layers));
  for (int i = 0; i < cfg_.num_hidden_layers; ++i) {
    const std::string lp = pfx + "layers." + std::to_string(i) + ".";
    auto& ly = layers_[static_cast<size_t>(i)];
    ly.is_local = (cfg_.local_layer_ids.count(i) > 0);
    if (!loader.has(lp + "self_attn.q_proj.weight") || !loader.has(lp + "mlp.down_proj.weight")) {
      layers_.clear();
      return true;
    }
    ly.input_ln = loader.load_norm_vram(lp + "input_layernorm", false);
    ly.post_ln = loader.load_norm_vram(lp + "post_attention_layernorm", false);
    ly.dflare_norm = loader.load_norm_vram(lp + "dflare_norm", false);
    ly.q_proj = loader.load_linear_vram(lp + "self_attn.q_proj");
    ly.k_proj = loader.load_linear_vram(lp + "self_attn.k_proj");
    ly.v_proj = loader.load_linear_vram(lp + "self_attn.v_proj");
    ly.k_proj_ctx = loader.load_linear_vram(lp + "self_attn.k_proj_ctx");
    ly.v_proj_ctx = loader.load_linear_vram(lp + "self_attn.v_proj_ctx");
    ly.o_proj = loader.load_linear_vram(lp + "self_attn.o_proj");
    ly.q_norm = loader.load_norm_vram(lp + "self_attn.q_norm", false);
    ly.k_norm = loader.load_norm_vram(lp + "self_attn.k_norm", false);
    ly.k_norm_ctx = loader.load_norm_vram(lp + "self_attn.k_norm_ctx", false);
    ly.gate_proj = loader.load_linear_vram(lp + "mlp.gate_proj");
    ly.up_proj = loader.load_linear_vram(lp + "mlp.up_proj");
    ly.down_proj = loader.load_linear_vram(lp + "mlp.down_proj");
  }

  // 3. Load Markov head weights
  const std::string mp = pfx + "markov_head.";
  if (!loader.has(mp + "rnn_proj.weight") || !loader.has(mp + "hidden_out.weight")) {
    layers_.clear();
    return true;
  }
  if (loader.has(mp + "markov_w1.scales")) {
    markov_.markov_w1_q = loader.load_linear_vram(mp + "markov_w1");
  } else if (loader.has(mp + "markov_w1.weight")) {
    markov_.markov_w1_dense = loader.load_tensor_vram_compute(mp + "markov_w1.weight");
  } else {
    layers_.clear();
    return true;
  }
  markov_.dflare_norm = loader.load_norm_vram(mp + "dflare_norm", false);

  const int r = cfg_.markov_rank;
  const int r3 = 3 * r;
  const int r2 = 2 * r;
  const int H2 = 2 * cfg_.hidden_size;
  auto rnn_w = read_f32_host(*st_index, mp + "rnn_proj.weight");  // [3r, 2r + 2H]
  const int rnn_cols = r2 + H2;
  if (static_cast<int>(rnn_w.size()) < r3 * rnn_cols) {
    layers_.clear();
    return true;
  }
  markov_.rnn_w_sp.resize(static_cast<size_t>(r3 * r2));
  std::vector<float> rnn_hf_vals(static_cast<size_t>(r3 * H2));
  for (int row = 0; row < r3; ++row) {
    const float* src = rnn_w.data() + static_cast<size_t>(row) * rnn_cols;
    std::memcpy(markov_.rnn_w_sp.data() + static_cast<size_t>(row) * r2, src,
                static_cast<size_t>(r2) * sizeof(float));
    std::memcpy(rnn_hf_vals.data() + static_cast<size_t>(row) * H2, src + r2,
                static_cast<size_t>(H2) * sizeof(float));
  }
  markov_.rnn_w_hf = upload_dense_linear_f32(rnn_hf_vals, r3, H2, slab_, 0, is_bf16);
  markov_.rnn_bias = read_f32_host(*st_index, mp + "rnn_proj.bias");

  auto hout_w = read_f32_host(*st_index, mp + "hidden_out.weight");  // [H, r]
  markov_.hidden_out_w = upload_dense_linear_f32(hout_w, cfg_.hidden_size, r, slab_, 0, is_bf16);
  markov_.hidden_out_b = read_f32_host(*st_index, mp + "hidden_out.bias");

  weights_loaded_ = true;
  return true;
}

void DSparkCuda::reset(DSparkStateCuda& st) const {
  st.ctx_len = 0;
  st.pending_tokens.clear();
  if (ctx_) st.device_id = ctx_->device(0).caps.device_id;
  st.layer_lens.assign(static_cast<size_t>(cfg_.num_hidden_layers), 0);
  if (st.d_k_caches.size() != static_cast<size_t>(cfg_.num_hidden_layers)) {
    st.free_gpu();
    st.d_k_caches.assign(static_cast<size_t>(cfg_.num_hidden_layers), nullptr);
    st.d_v_caches.assign(static_cast<size_t>(cfg_.num_hidden_layers), nullptr);
    st.layer_lens.assign(static_cast<size_t>(cfg_.num_hidden_layers), 0);
    st.layer_caps.assign(static_cast<size_t>(cfg_.num_hidden_layers), 0);
  }
}

void DSparkCuda::truncate(DSparkStateCuda& st, int64_t new_n) const {
  st.pending_tokens.clear();
  if (new_n < 0 || new_n >= st.ctx_len) return;
  st.ctx_len = new_n;
  for (size_t i = 0; i < st.layer_lens.size(); ++i) {
    const bool is_local = (cfg_.local_layer_ids.count(static_cast<int>(i)) > 0);
    const int64_t cap = is_local ? std::min<int64_t>(cfg_.sliding_window_size, new_n) : new_n;
    st.layer_lens[i] = std::min(st.layer_lens[i], cap);
  }
}

void DSparkCuda::run_linear(const void* d_x, const QLinearView& w, void* d_out,
                            int rows, bool is_bf16, cudaStream_t stream) const {
  const auto& dev = ctx_->device(0);
  const int M = static_cast<int>(w.out_features);
  const int K = static_cast<int>(w.in_features);
  if (w.q.quantized) {
    const bool is_nvfp4 = (w.q.mode == "nvfp4");
    const size_t deq_bytes = static_cast<size_t>(M) * static_cast<size_t>(K) * 2;
    if (rows >= 4 && deq_bytes <= (64ULL << 20)) {
      void* d_w16 = scratch_.ensure(scratch_.d_dequant, scratch_.dequant_bytes, deq_bytes);
      if (is_nvfp4) {
        kernels::launch_dequant_nvfp4(w.weight.data, w.scales.data, d_w16, M, K,
                                      w.q.group_size, w.global_scale, is_bf16, stream);
      } else if (w.q.bits == 8) {
        kernels::launch_dequant_q8(w.weight.data, w.scales.data, w.biases.data, d_w16, M, K,
                                   w.q.group_size, is_bf16, stream);
      } else {
        kernels::launch_dequant_q4(w.weight.data, w.scales.data, w.biases.data, d_w16, M, K,
                                   w.q.group_size, is_bf16, stream);
      }
      kernels::launch_dense_gemm(dev.cublas_lt, dev.cublas_workspace, dev.cublas_workspace_bytes,
                                 d_w16, d_x, d_out, M, rows, K, is_bf16, stream);
      return;
    }
    for (int r = 0; r < rows; ++r) {
      const uint8_t* xr = static_cast<const uint8_t*>(d_x) +
                          static_cast<size_t>(r) * static_cast<size_t>(K) * 2;
      uint8_t* yr = static_cast<uint8_t*>(d_out) +
                    static_cast<size_t>(r) * static_cast<size_t>(M) * 2;
      if (is_nvfp4) {
        kernels::launch_nvfp4_gemv(w.weight.data, w.scales.data, xr, yr,
                                   M, K, w.q.group_size, w.global_scale, is_bf16, stream);
      } else if (w.q.bits == 8) {
        kernels::launch_q8_gemv(w.weight.data, w.scales.data, w.biases.data, xr, yr,
                                M, K, w.q.group_size, is_bf16, stream);
      } else {
        kernels::launch_q4_gemv(w.weight.data, w.scales.data, w.biases.data, xr, yr,
                                M, K, w.q.group_size, is_bf16, stream);
      }
    }
  } else {
    kernels::launch_dense_gemm(dev.cublas_lt, dev.cublas_workspace, dev.cublas_workspace_bytes,
                               w.weight.data, d_x, d_out, M, rows, K, is_bf16, stream);
  }
}

void DSparkCuda::mix_features_device(const std::vector<const void*>& feats_d, int seq_len,
                                     int alpha_row, const TensorView& norm_w,
                                     void* d_out, bool is_bf16, cudaStream_t stream) const {
  const int n_elems = seq_len * cfg_.hidden_size;
  void* d_acc = scratch_.ensure(scratch_.d_acc, scratch_.acc_bytes, static_cast<size_t>(n_elems) * sizeof(float));
  VX_CUDA_CHECK(cudaMemsetAsync(d_acc, 0, static_cast<size_t>(n_elems) * sizeof(float), stream));
  const auto& alphas = fuse_alpha_[static_cast<size_t>(alpha_row)];
  const int n_t = std::min<int>(static_cast<int>(feats_d.size()), static_cast<int>(alphas.size()));
  for (int t = 0; t < n_t; ++t) {
    if (feats_d[static_cast<size_t>(t)]) {
      kernels::launch_weighted_accum_f32(static_cast<float*>(d_acc),
                                         feats_d[static_cast<size_t>(t)],
                                         alphas[static_cast<size_t>(t)],
                                         n_elems, is_bf16, stream);
    }
  }
  kernels::launch_f32_to_compute16(static_cast<const float*>(d_acc), d_out,
                                   n_elems, is_bf16, stream);
  if (norm_w.data) {
    kernels::launch_rms_norm(d_out, norm_w.data, d_out, seq_len, cfg_.hidden_size,
                             cfg_.rms_norm_eps, is_bf16, stream);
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

void DSparkCuda::commit_context_device(DSparkStateCuda& st,
                                       const std::vector<const void*>& target_features_d,
                                       int seq_len, bool is_bf16, cudaStream_t stream) const {
  if (!enabled_ || !weights_loaded_ || seq_len <= 0 || !ctx_) return;
  const int dev_id = ctx_->device(0).caps.device_id;
  VX_CUDA_CHECK(cudaSetDevice(dev_id));
  st.device_id = dev_id;
  if (static_cast<int>(st.d_k_caches.size()) != cfg_.num_hidden_layers) {
    reset(st);
  }

  const int H = cfg_.hidden_size;
  const int nkvh = cfg_.num_key_value_heads;
  const int hd = cfg_.head_dim;
  const int dk = nkvh * hd;
  const size_t tok_kv_bytes = static_cast<size_t>(dk) * 2;

  void* d_ctx = scratch_.ensure(scratch_.d_ctx, scratch_.ctx_bytes, static_cast<size_t>(seq_len * H) * 2);
  void* d_k = scratch_.ensure(scratch_.d_k, scratch_.k_bytes, static_cast<size_t>(seq_len * dk) * 2);
  void* d_v = scratch_.ensure(scratch_.d_v, scratch_.v_bytes, static_cast<size_t>(seq_len * dk) * 2);

  for (int i = 0; i < cfg_.num_hidden_layers; ++i) {
    const auto& ly = layers_[static_cast<size_t>(i)];
    mix_features_device(target_features_d, seq_len, i, ly.dflare_norm, d_ctx, is_bf16, stream);
    run_linear(d_ctx, ly.k_proj_ctx, d_k, seq_len, is_bf16, stream);
    run_linear(d_ctx, ly.v_proj_ctx, d_v, seq_len, is_bf16, stream);
    kernels::launch_rms_norm(d_k, ly.k_norm_ctx.data, d_k,
                             seq_len * nkvh, hd, cfg_.rms_norm_eps, is_bf16, stream);
    kernels::launch_rope(nullptr, d_k, 0, nkvh, hd, seq_len,
                         static_cast<int>(st.ctx_len), hd, cfg_.rope_theta, is_bf16, stream);

    // Append into bounded KV cache (1024 for local, 4096 for global)
    const int64_t sw = ly.is_local ? static_cast<int64_t>(cfg_.sliding_window_size) : int64_t{4096};
    const int64_t old_len = st.layer_lens[static_cast<size_t>(i)];
    const int64_t total = old_len + seq_len;
    const int64_t new_len = std::min(total, sw);

    if (st.layer_caps[static_cast<size_t>(i)] < new_len) {
      const int64_t new_cap = std::min<int64_t>(sw, std::max<int64_t>(new_len, st.layer_caps[static_cast<size_t>(i)] * 2 + 256));
      void* nk = nullptr;
      void* nv = nullptr;
      VX_CUDA_CHECK(cudaMalloc(&nk, static_cast<size_t>(new_cap) * tok_kv_bytes));
      VX_CUDA_CHECK(cudaMalloc(&nv, static_cast<size_t>(new_cap) * tok_kv_bytes));
      if (st.d_k_caches[static_cast<size_t>(i)] && old_len > 0) {
        VX_CUDA_CHECK(cudaMemcpyAsync(nk, st.d_k_caches[static_cast<size_t>(i)],
                                      static_cast<size_t>(old_len) * tok_kv_bytes,
                                      cudaMemcpyDeviceToDevice, stream));
        VX_CUDA_CHECK(cudaMemcpyAsync(nv, st.d_v_caches[static_cast<size_t>(i)],
                                      static_cast<size_t>(old_len) * tok_kv_bytes,
                                      cudaMemcpyDeviceToDevice, stream));
      }
      VX_CUDA_CHECK(cudaStreamSynchronize(stream));
      if (st.d_k_caches[static_cast<size_t>(i)]) cudaFree(st.d_k_caches[static_cast<size_t>(i)]);
      if (st.d_v_caches[static_cast<size_t>(i)]) cudaFree(st.d_v_caches[static_cast<size_t>(i)]);
      st.d_k_caches[static_cast<size_t>(i)] = nk;
      st.d_v_caches[static_cast<size_t>(i)] = nv;
      st.layer_caps[static_cast<size_t>(i)] = new_cap;
    }

    if (total <= sw) {
      VX_CUDA_CHECK(cudaMemcpyAsync(
          static_cast<uint8_t*>(st.d_k_caches[static_cast<size_t>(i)]) + static_cast<size_t>(old_len) * tok_kv_bytes,
          d_k, static_cast<size_t>(seq_len) * tok_kv_bytes, cudaMemcpyDeviceToDevice, stream));
      VX_CUDA_CHECK(cudaMemcpyAsync(
          static_cast<uint8_t*>(st.d_v_caches[static_cast<size_t>(i)]) + static_cast<size_t>(old_len) * tok_kv_bytes,
          d_v, static_cast<size_t>(seq_len) * tok_kv_bytes, cudaMemcpyDeviceToDevice, stream));
    } else if (seq_len >= sw) {
      const size_t skip = static_cast<size_t>(seq_len - sw) * tok_kv_bytes;
      VX_CUDA_CHECK(cudaMemcpyAsync(
          st.d_k_caches[static_cast<size_t>(i)],
          static_cast<const uint8_t*>(d_k) + skip,
          static_cast<size_t>(sw) * tok_kv_bytes, cudaMemcpyDeviceToDevice, stream));
      VX_CUDA_CHECK(cudaMemcpyAsync(
          st.d_v_caches[static_cast<size_t>(i)],
          static_cast<const uint8_t*>(d_v) + skip,
          static_cast<size_t>(sw) * tok_kv_bytes, cudaMemcpyDeviceToDevice, stream));
    } else {
      const int64_t keep_old = sw - seq_len;
      const int64_t drop_old = old_len - keep_old;
      void* tmp_k = scratch_.ensure(scratch_.d_tmp_k, scratch_.tmp_k_bytes, static_cast<size_t>(keep_old) * tok_kv_bytes);
      void* tmp_v = scratch_.ensure(scratch_.d_tmp_v, scratch_.tmp_v_bytes, static_cast<size_t>(keep_old) * tok_kv_bytes);
      VX_CUDA_CHECK(cudaMemcpyAsync(
          tmp_k,
          static_cast<const uint8_t*>(st.d_k_caches[static_cast<size_t>(i)]) + static_cast<size_t>(drop_old) * tok_kv_bytes,
          static_cast<size_t>(keep_old) * tok_kv_bytes, cudaMemcpyDeviceToDevice, stream));
      VX_CUDA_CHECK(cudaMemcpyAsync(
          tmp_v,
          static_cast<const uint8_t*>(st.d_v_caches[static_cast<size_t>(i)]) + static_cast<size_t>(drop_old) * tok_kv_bytes,
          static_cast<size_t>(keep_old) * tok_kv_bytes, cudaMemcpyDeviceToDevice, stream));
      VX_CUDA_CHECK(cudaMemcpyAsync(st.d_k_caches[static_cast<size_t>(i)], tmp_k,
                                    static_cast<size_t>(keep_old) * tok_kv_bytes,
                                    cudaMemcpyDeviceToDevice, stream));
      VX_CUDA_CHECK(cudaMemcpyAsync(st.d_v_caches[static_cast<size_t>(i)], tmp_v,
                                    static_cast<size_t>(keep_old) * tok_kv_bytes,
                                    cudaMemcpyDeviceToDevice, stream));
      VX_CUDA_CHECK(cudaMemcpyAsync(
          static_cast<uint8_t*>(st.d_k_caches[static_cast<size_t>(i)]) + static_cast<size_t>(keep_old) * tok_kv_bytes,
          d_k, static_cast<size_t>(seq_len) * tok_kv_bytes, cudaMemcpyDeviceToDevice, stream));
      VX_CUDA_CHECK(cudaMemcpyAsync(
          static_cast<uint8_t*>(st.d_v_caches[static_cast<size_t>(i)]) + static_cast<size_t>(keep_old) * tok_kv_bytes,
          d_v, static_cast<size_t>(seq_len) * tok_kv_bytes, cudaMemcpyDeviceToDevice, stream));
    }
    st.layer_lens[static_cast<size_t>(i)] = new_len;
  }

  // Save last token's target features for Markov head
  const size_t n_t = cfg_.target_layer_ids.size();
  const size_t one_h = static_cast<size_t>(H) * 2;
  if (st.d_last_features.size() != n_t) {
    for (void* p : st.d_last_features) if (p) cudaFree(p);
    st.d_last_features.assign(n_t, nullptr);
    for (size_t t = 0; t < n_t; ++t) {
      VX_CUDA_CHECK(cudaMalloc(&st.d_last_features[t], one_h));
    }
  }
  for (size_t t = 0; t < n_t; ++t) {
    if (t < target_features_d.size() && target_features_d[t]) {
      const uint8_t* src = static_cast<const uint8_t*>(target_features_d[t]) +
                           static_cast<size_t>(seq_len - 1) * one_h;
      VX_CUDA_CHECK(cudaMemcpyAsync(st.d_last_features[t], src, one_h,
                                    cudaMemcpyDeviceToDevice, stream));
    }
  }
  st.ctx_len += seq_len;
}

std::vector<DSparkDraftToken> DSparkCuda::draft_block_full(
    const DSparkStateCuda& st, int32_t anchor_token, int num_draft,
    float temperature, uint64_t rng_seed,
    const std::function<void(int32_t, void*, cudaStream_t)>& embed_one_fn,
    const std::function<void(const void*, std::vector<float>&, cudaStream_t)>& lm_head_logits_fn,
    bool is_bf16, cudaStream_t stream, float min_cum_prob,
    const std::function<std::pair<int32_t, float>(const void*, cudaStream_t)>& lm_head_argmax_prob_fn) const {
  const int K = std::clamp(num_draft, 0, max_draft_tokens());
  if (!enabled_ || !weights_loaded_ || K <= 0 || st.d_last_features.empty() || !ctx_) {
    return {};
  }

  const int dev_id = ctx_->device(0).caps.device_id;
  VX_CUDA_CHECK(cudaSetDevice(dev_id));
  const int B = K + 1;
  const int H = cfg_.hidden_size;
  const int nqh = cfg_.num_attention_heads;
  const int nkvh = cfg_.num_key_value_heads;
  const int hd = cfg_.head_dim;
  const int dq = nqh * hd;
  const int dk = nkvh * hd;
  const int I = cfg_.intermediate_size;
  const int r = cfg_.markov_rank;
  const size_t one_h = static_cast<size_t>(H) * 2;
  const float scale = 1.0f / std::sqrt(static_cast<float>(hd));

  // 1. Build [anchor_emb, mask_embed, ..., mask_embed] of shape [B, H]
  void* d_x = scratch_.ensure(scratch_.d_x, scratch_.x_bytes, static_cast<size_t>(B) * one_h);
  embed_one_fn(anchor_token, d_x, stream);
  for (int k = 0; k < K; ++k) {
    uint8_t* dst = static_cast<uint8_t*>(d_x) + static_cast<size_t>(k + 1) * one_h;
    VX_CUDA_CHECK(cudaMemcpyAsync(dst, mask_embed_.data, one_h, cudaMemcpyDeviceToDevice, stream));
  }

  // 2. Run 3 dense drafter layers with bidirectional block attention
  void* d_h = scratch_.ensure(scratch_.d_h, scratch_.h_bytes, static_cast<size_t>(B) * one_h);
  void* d_q = scratch_.ensure(scratch_.d_q, scratch_.q_bytes, static_cast<size_t>(B * dq) * 2);
  void* d_k = scratch_.ensure(scratch_.d_k, scratch_.k_bytes, static_cast<size_t>(B * dk) * 2);
  void* d_v = scratch_.ensure(scratch_.d_v, scratch_.v_bytes, static_cast<size_t>(B * dk) * 2);
  void* d_attn = scratch_.ensure(scratch_.d_attn, scratch_.attn_bytes, static_cast<size_t>(B * dq) * 2);
  void* d_o = scratch_.ensure(scratch_.d_o, scratch_.o_bytes, static_cast<size_t>(B) * one_h);
  void* d_gate = scratch_.ensure(scratch_.d_gate, scratch_.gate_bytes, static_cast<size_t>(B * I) * 2);
  void* d_up = scratch_.ensure(scratch_.d_up, scratch_.up_bytes, static_cast<size_t>(B * I) * 2);
  void* d_act = scratch_.ensure(scratch_.d_act, scratch_.act_bytes, static_cast<size_t>(B * I) * 2);

  for (int i = 0; i < cfg_.num_hidden_layers; ++i) {
    const auto& ly = layers_[static_cast<size_t>(i)];
    kernels::launch_rms_norm(d_x, ly.input_ln.data, d_h, B, H, cfg_.rms_norm_eps, is_bf16, stream);
    run_linear(d_h, ly.q_proj, d_q, B, is_bf16, stream);
    run_linear(d_h, ly.k_proj, d_k, B, is_bf16, stream);
    run_linear(d_h, ly.v_proj, d_v, B, is_bf16, stream);
    kernels::launch_rms_norm(d_q, ly.q_norm.data, d_q, B * nqh, hd, cfg_.rms_norm_eps, is_bf16, stream);
    kernels::launch_rms_norm(d_k, ly.k_norm.data, d_k, B * nkvh, hd, cfg_.rms_norm_eps, is_bf16, stream);
    kernels::launch_rope(d_q, d_k, nqh, nkvh, hd, B,
                         static_cast<int>(st.ctx_len), hd, cfg_.rope_theta, is_bf16, stream);

    const int ctx_kv = (i < static_cast<int>(st.layer_lens.size())) ? static_cast<int>(st.layer_lens[static_cast<size_t>(i)]) : 0;
    const int tot_kv = ctx_kv + B;
    const size_t tok_kv_bytes = static_cast<size_t>(dk) * 2;
    const void* k_all_ptr = d_k;
    const void* v_all_ptr = d_v;
    if (ctx_kv > 0 && st.d_k_caches[static_cast<size_t>(i)]) {
      void* k_cat = scratch_.ensure(scratch_.d_k_cat, scratch_.k_cat_bytes, static_cast<size_t>(tot_kv) * tok_kv_bytes);
      void* v_cat = scratch_.ensure(scratch_.d_v_cat, scratch_.v_cat_bytes, static_cast<size_t>(tot_kv) * tok_kv_bytes);
      VX_CUDA_CHECK(cudaMemcpyAsync(k_cat, st.d_k_caches[static_cast<size_t>(i)],
                                    static_cast<size_t>(ctx_kv) * tok_kv_bytes,
                                    cudaMemcpyDeviceToDevice, stream));
      VX_CUDA_CHECK(cudaMemcpyAsync(static_cast<uint8_t*>(k_cat) + static_cast<size_t>(ctx_kv) * tok_kv_bytes,
                                    d_k, static_cast<size_t>(B) * tok_kv_bytes,
                                    cudaMemcpyDeviceToDevice, stream));
      VX_CUDA_CHECK(cudaMemcpyAsync(v_cat, st.d_v_caches[static_cast<size_t>(i)],
                                    static_cast<size_t>(ctx_kv) * tok_kv_bytes,
                                    cudaMemcpyDeviceToDevice, stream));
      VX_CUDA_CHECK(cudaMemcpyAsync(static_cast<uint8_t*>(v_cat) + static_cast<size_t>(ctx_kv) * tok_kv_bytes,
                                    d_v, static_cast<size_t>(B) * tok_kv_bytes,
                                    cudaMemcpyDeviceToDevice, stream));
      k_all_ptr = k_cat;
      v_all_ptr = v_cat;
    }

    // Bidirectional block attention (causal = false)
    kernels::launch_rel_sink_attn(d_q, k_all_ptr, v_all_ptr, nullptr, nullptr, d_attn,
                                  nqh, nkvh, hd, B, tot_kv, 0, scale, is_bf16, stream,
                                  ly.is_local ? cfg_.sliding_window_size : 0, /*causal=*/false);
    run_linear(d_attn, ly.o_proj, d_o, B, is_bf16, stream);
    kernels::launch_add_residual(d_x, d_o, B * H, is_bf16, stream);

    kernels::launch_rms_norm(d_x, ly.post_ln.data, d_h, B, H, cfg_.rms_norm_eps, is_bf16, stream);
    run_linear(d_h, ly.gate_proj, d_gate, B, is_bf16, stream);
    run_linear(d_h, ly.up_proj, d_up, B, is_bf16, stream);
    kernels::launch_swiglu(d_gate, d_up, d_act, B * I, is_bf16, stream);
    run_linear(d_act, ly.down_proj, d_o, B, is_bf16, stream);
    kernels::launch_add_residual(d_x, d_o, B * H, is_bf16, stream);
  }

  kernels::launch_rms_norm(d_x, final_norm_.data, d_x, B, H, cfg_.rms_norm_eps, is_bf16, stream);

  // 3. Recurrent Markov head
  // Mix last target features with fuse_alpha_[num_hidden_layers] + markov_.dflare_norm -> f_rnn [1, H]
  std::vector<const void*> last_ptrs(st.d_last_features.begin(), st.d_last_features.end());
  void* d_frnn = scratch_.ensure(scratch_.d_frnn, scratch_.frnn_bytes, one_h);
  mix_features_device(last_ptrs, 1, cfg_.num_hidden_layers, markov_.dflare_norm,
                      d_frnn, is_bf16, stream);

  // Build hf [K, 2H] = concat(h_pred[k], f_rnn) and compute ctx_rnn = hf @ rnn_w_hf^T + rnn_bias
  void* d_hf = scratch_.ensure(scratch_.d_hf, scratch_.hf_bytes, static_cast<size_t>(K * 2 * H) * 2);
  for (int k = 0; k < K; ++k) {
    const uint8_t* h_src = static_cast<const uint8_t*>(d_x) + static_cast<size_t>(k + 1) * one_h;
    uint8_t* dst = static_cast<uint8_t*>(d_hf) + static_cast<size_t>(k * 2) * one_h;
    VX_CUDA_CHECK(cudaMemcpyAsync(dst, h_src, one_h, cudaMemcpyDeviceToDevice, stream));
    VX_CUDA_CHECK(cudaMemcpyAsync(dst + one_h, d_frnn, one_h, cudaMemcpyDeviceToDevice, stream));
  }
  const int r3 = 3 * r;
  const int r2 = 2 * r;
  void* d_ctx_rnn = scratch_.ensure(scratch_.d_ctx_rnn, scratch_.ctx_rnn_bytes, static_cast<size_t>(K * r3) * 2);
  run_linear(d_hf, markov_.rnn_w_hf, d_ctx_rnn, K, is_bf16, stream);

  std::vector<uint16_t> h_ctx_rnn16(static_cast<size_t>(K * r3));
  VX_CUDA_CHECK(cudaMemcpyAsync(h_ctx_rnn16.data(), d_ctx_rnn,
                                h_ctx_rnn16.size() * sizeof(uint16_t),
                                cudaMemcpyDeviceToHost, stream));
  VX_CUDA_CHECK(cudaStreamSynchronize(stream));

  void* d_prev_emb = scratch_.ensure(scratch_.d_prev_emb, scratch_.prev_emb_bytes, static_cast<size_t>(r) * 2);
  void* d_latent = scratch_.ensure(scratch_.d_latent, scratch_.latent_bytes, static_cast<size_t>(r) * 2);
  void* d_hcorr = scratch_.ensure(scratch_.d_hcorr, scratch_.hcorr_bytes, one_h);
  void* d_hstep = scratch_.ensure(scratch_.d_hstep, scratch_.hstep_bytes, one_h);
  void* d_hb = scratch_.ensure(scratch_.d_hb, scratch_.hb_bytes, one_h);
  if (!scratch_.hb_uploaded) {
    std::vector<uint16_t> hb16(static_cast<size_t>(H));
    for (int j = 0; j < H; ++j) {
      float bv = (j < static_cast<int>(markov_.hidden_out_b.size())) ? markov_.hidden_out_b[static_cast<size_t>(j)] : 0.0f;
      hb16[static_cast<size_t>(j)] = is_bf16 ? f32_to_bf16(bv) : f32_to_fp16(bv);
    }
    VX_CUDA_CHECK(cudaMemcpyAsync(d_hb, hb16.data(), one_h, cudaMemcpyHostToDevice, stream));
    VX_CUDA_CHECK(cudaStreamSynchronize(stream));
    scratch_.hb_uploaded = true;
  }

  std::vector<float> state(static_cast<size_t>(r), 0.0f);
  std::vector<uint16_t> h_prev_emb16(static_cast<size_t>(r));
  std::vector<float> sp(static_cast<size_t>(r2));
  std::vector<float> raw(static_cast<size_t>(r3));
  std::vector<uint16_t> h_latent16(static_cast<size_t>(r));
  std::vector<float> logits_f32;
  std::mt19937_64 rng(rng_seed);

  int32_t prev_tok = anchor_token;
  float cum_p = 1.0f;
  std::vector<DSparkDraftToken> drafted;
  drafted.reserve(static_cast<size_t>(K));

  for (int step = 0; step < K; ++step) {
    // Lookup markov_w1[prev_tok] -> [r]
    if (markov_.markov_w1_q.weight.data) {
      int vocab_r = std::max<int>(1, static_cast<int>(markov_.markov_w1_q.out_features));
      int tid = ((prev_tok % vocab_r) + vocab_r) % vocab_r;
      kernels::launch_quant_embed_lookup(
          markov_.markov_w1_q.weight.data, markov_.markov_w1_q.scales.data,
          markov_.markov_w1_q.biases.data, tid, d_prev_emb, r,
          markov_.markov_w1_q.q.bits, markov_.markov_w1_q.q.group_size, is_bf16, stream);
    } else if (markov_.markov_w1_dense.data) {
      int vocab_r = markov_.markov_w1_dense.shape.empty() ? 1 : static_cast<int>(markov_.markov_w1_dense.shape[0]);
      int tid = ((prev_tok % vocab_r) + vocab_r) % vocab_r;
      const uint8_t* src = static_cast<const uint8_t*>(markov_.markov_w1_dense.data) +
                           static_cast<size_t>(tid) * static_cast<size_t>(r) * 2;
      VX_CUDA_CHECK(cudaMemcpyAsync(d_prev_emb, src, static_cast<size_t>(r) * 2,
                                    cudaMemcpyDeviceToDevice, stream));
    }
    VX_CUDA_CHECK(cudaMemcpyAsync(h_prev_emb16.data(), d_prev_emb,
                                  static_cast<size_t>(r) * sizeof(uint16_t),
                                  cudaMemcpyDeviceToHost, stream));
    VX_CUDA_CHECK(cudaStreamSynchronize(stream));

    for (int i = 0; i < r; ++i) {
      sp[static_cast<size_t>(i)] = state[static_cast<size_t>(i)];
      sp[static_cast<size_t>(r + i)] = is_bf16 ? bf16_to_f32(h_prev_emb16[static_cast<size_t>(i)])
                                               : fp16_to_f32(h_prev_emb16[static_cast<size_t>(i)]);
    }

    // raw = ctx_rnn[step] + rnn_bias + rnn_w_sp @ sp
    for (int row = 0; row < r3; ++row) {
      float acc = is_bf16 ? bf16_to_f32(h_ctx_rnn16[static_cast<size_t>(step * r3 + row)])
                          : fp16_to_f32(h_ctx_rnn16[static_cast<size_t>(step * r3 + row)]);
      if (row < static_cast<int>(markov_.rnn_bias.size())) {
        acc += markov_.rnn_bias[static_cast<size_t>(row)];
      }
      const float* wrow = markov_.rnn_w_sp.data() + static_cast<size_t>(row) * r2;
      for (int j = 0; j < r2; ++j) {
        acc += wrow[j] * sp[static_cast<size_t>(j)];
      }
      raw[static_cast<size_t>(row)] = acc;
    }

    for (int i = 0; i < r; ++i) {
      float g = 1.0f / (1.0f + std::exp(-raw[static_cast<size_t>(i)]));
      float c = std::tanh(raw[static_cast<size_t>(r + i)]);
      float o = std::tanh(raw[static_cast<size_t>(2 * r + i)]);
      state[static_cast<size_t>(i)] = g * state[static_cast<size_t>(i)] + (1.0f - g) * c;
      h_latent16[static_cast<size_t>(i)] = is_bf16 ? f32_to_bf16(o) : f32_to_fp16(o);
    }

    // h_step = h_pred[step] + hidden_out_w @ latent + hidden_out_b
    VX_CUDA_CHECK(cudaMemcpyAsync(d_latent, h_latent16.data(),
                                  static_cast<size_t>(r) * sizeof(uint16_t),
                                  cudaMemcpyHostToDevice, stream));
    run_linear(d_latent, markov_.hidden_out_w, d_hcorr, 1, is_bf16, stream);
    const uint8_t* h_pred_s = static_cast<const uint8_t*>(d_x) + static_cast<size_t>(step + 1) * one_h;
    VX_CUDA_CHECK(cudaMemcpyAsync(d_hstep, h_pred_s, one_h, cudaMemcpyDeviceToDevice, stream));
    kernels::launch_add_residual(d_hstep, d_hcorr, H, is_bf16, stream);
    kernels::launch_add_residual(d_hstep, d_hb, H, is_bf16, stream);

    int32_t chosen = 0;
    float prob = 1.0f;
    if (temperature <= 0.0f && lm_head_argmax_prob_fn) {
      auto ap = lm_head_argmax_prob_fn(d_hstep, stream);
      chosen = ap.first;
      prob = ap.second;
    } else {
      lm_head_logits_fn(d_hstep, logits_f32, stream);
      if (logits_f32.empty()) break;

      if (temperature <= 0.0f) {
        auto it = std::max_element(logits_f32.begin(), logits_f32.end());
        chosen = static_cast<int32_t>(std::distance(logits_f32.begin(), it));
        float mx = *it;
        double sum_e = 0.0;
        for (float lv : logits_f32) sum_e += std::exp(static_cast<double>(lv - mx));
        prob = static_cast<float>(1.0 / std::max(sum_e, 1e-12));
      } else {
        float mx = *std::max_element(logits_f32.begin(), logits_f32.end());
        double sum_e = 0.0;
        std::vector<double> probs(logits_f32.size());
        for (size_t i = 0; i < logits_f32.size(); ++i) {
          probs[i] = std::exp(static_cast<double>(logits_f32[i] - mx) / temperature);
          sum_e += probs[i];
        }
        std::uniform_real_distribution<double> dist(0.0, sum_e);
        double u = dist(rng);
        double acc = 0.0;
        chosen = static_cast<int32_t>(logits_f32.size() - 1);
        for (size_t i = 0; i < probs.size(); ++i) {
          acc += probs[i];
          if (acc >= u) {
            chosen = static_cast<int32_t>(i);
            break;
          }
        }
        prob = static_cast<float>(probs[static_cast<size_t>(chosen)] / std::max(sum_e, 1e-12));
      }
    }

    if (min_cum_prob > 0.0f && (prob < 0.15f || (cum_p * prob < min_cum_prob && !drafted.empty()))) {
      break;
    }
    cum_p *= prob;
    prev_tok = chosen;
    drafted.push_back({chosen, prob});
    if (min_cum_prob > 0.0f && cum_p < min_cum_prob) break;
  }
  return drafted;
}

std::vector<int32_t> DSparkCuda::draft_block(DSparkStateCuda& st, int32_t anchor_token,
                                             int num_draft, float temperature,
                                             uint64_t rng_seed) const {
  (void)st;
  (void)anchor_token;
  (void)temperature;
  (void)rng_seed;
  if (!enabled_ || num_draft <= 0) return {};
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
