#include "cuda/generic_model_cuda.hpp"
#include "cuda/kernels/kernels.hpp"
#include "generic/kv_snapshot_store.hpp"
#include "generic/sha256.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <tuple>
#include <unordered_map>

namespace veystrix::engine::cuda {

namespace fs = std::filesystem;

namespace {

bool env_flag_set(const char* name, bool default_val) {
  const char* v = std::getenv(name);
  if (!v || !*v) return default_val;
  return (v[0] == '1' || v[0] == 't' || v[0] == 'T' || v[0] == 'y' || v[0] == 'Y');
}

int env_int_val(const char* name, int default_val) {
  const char* v = std::getenv(name);
  if (!v || !*v) return default_val;
  return std::atoi(v);
}

std::string read_file_text(const std::string& path) {
  std::ifstream f(path);
  if (!f.is_open()) throw std::runtime_error("Cannot open file: " + path);
  std::ostringstream ss;
  ss << f.rdbuf();
  return ss.str();
}

std::string ensure_trailing_dot(const std::string& s) {
  return (!s.empty() && s.back() != '.') ? (s + ".") : s;
}

std::string strip_trailing_dot(const std::string& s) {
  return (!s.empty() && s.back() == '.') ? s.substr(0, s.size() - 1) : s;
}

inline float fp16_to_f32_host(uint16_t bits) {
  __half h;
  std::memcpy(&h, &bits, sizeof(h));
  return __half2float(h);
}

inline float bf16_to_f32_host(uint16_t bits) {
  __nv_bfloat16 b;
  std::memcpy(&b, &bits, sizeof(b));
  return __bfloat162float(b);
}

inline uint16_t f32_to_fp16_host(float v) {
  __half h = __float2half_rn(v);
  uint16_t bits;
  std::memcpy(&bits, &h, sizeof(bits));
  return bits;
}

inline uint16_t f32_to_bf16_host(float v) {
  __nv_bfloat16 b = __float2bfloat16_rn(v);
  uint16_t bits;
  std::memcpy(&bits, &b, sizeof(bits));
  return bits;
}

std::vector<float> read_tensor_f32_host(const generic::StIndex& idx, const std::string& name) {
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
    out[i] = is_bf16 ? bf16_to_f32_host(p[i]) : fp16_to_f32_host(p[i]);
  }
  return out;
}

TensorView upload_f32_to_slab(const std::vector<float>& vals, const std::vector<int64_t>& shape,
                              VramSlab* slab, int dev_idx) {
  size_t bytes = vals.size() * sizeof(float);
  void* d_ptr = slab->alloc(SlabRegion::ResidentCore, bytes);
  if (!d_ptr) throw std::runtime_error("VRAM slab exhausted uploading F32 tensor");
  VX_CUDA_CHECK(cudaMemcpy(d_ptr, vals.data(), bytes, cudaMemcpyHostToDevice));
  TensorView tv;
  tv.data = d_ptr;
  tv.dtype = DType::F32;
  tv.shape = shape;
  tv.device_id = dev_idx;
  return tv;
}

QLinearView upload_transposed_dense_linear(const float* src_in_out, int in_dim, int out_dim,
                                           VramSlab* slab, int dev_idx, bool is_bf16) {
  std::vector<uint16_t> w_t(static_cast<size_t>(out_dim) * in_dim);
  for (int o = 0; o < out_dim; ++o) {
    for (int k = 0; k < in_dim; ++k) {
      float v = src_in_out[static_cast<size_t>(k) * out_dim + o];
      w_t[static_cast<size_t>(o) * in_dim + k] =
          is_bf16 ? f32_to_bf16_host(v) : f32_to_fp16_host(v);
    }
  }
  size_t bytes = w_t.size() * sizeof(uint16_t);
  void* d_ptr = slab->alloc(SlabRegion::ResidentCore, bytes);
  if (!d_ptr) throw std::runtime_error("VRAM slab exhausted uploading loop gate weight");
  VX_CUDA_CHECK(cudaMemcpy(d_ptr, w_t.data(), bytes, cudaMemcpyHostToDevice));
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

struct ScopedDeviceBuf {
  void* ptr = nullptr;
  int dev_id = 0;
  ScopedDeviceBuf(int device_id, size_t bytes) : dev_id(device_id) {
    if (bytes > 0) {
      VX_CUDA_CHECK(cudaSetDevice(dev_id));
      VX_CUDA_CHECK(cudaMalloc(&ptr, bytes));
    }
  }
  ~ScopedDeviceBuf() {
    if (ptr) {
      cudaSetDevice(dev_id);
      cudaFree(ptr);
    }
  }
  ScopedDeviceBuf(const ScopedDeviceBuf&) = delete;
  ScopedDeviceBuf& operator=(const ScopedDeviceBuf&) = delete;
};

void record_conv_history(std::vector<uint8_t>& hist, const void* d_conv_state,
                         const void* d_input, int seq_len, size_t row_bytes,
                         cudaStream_t stream) {
  if (!d_conv_state || !d_input || row_bytes == 0 || seq_len <= 0) return;
  hist.resize(static_cast<size_t>(3 + seq_len) * row_bytes);
  VX_CUDA_CHECK(cudaMemcpyAsync(hist.data(), d_conv_state, 3 * row_bytes,
                                cudaMemcpyDeviceToHost, stream));
  VX_CUDA_CHECK(cudaMemcpyAsync(hist.data() + 3 * row_bytes, d_input,
                                static_cast<size_t>(seq_len) * row_bytes,
                                cudaMemcpyDeviceToHost, stream));
}

void restore_conv_from_history(void* d_conv_state, const std::vector<uint8_t>& hist,
                               int keep_tokens, size_t row_bytes, cudaStream_t stream) {
  if (!d_conv_state || row_bytes == 0) return;
  const size_t off = static_cast<size_t>(keep_tokens) * row_bytes;
  if (off + 3 * row_bytes > hist.size()) return;
  VX_CUDA_CHECK(cudaMemcpyAsync(d_conv_state, hist.data() + off, 3 * row_bytes,
                                cudaMemcpyHostToDevice, stream));
}

}  // namespace

GenericModelCuda::CapturedTargetFeats::~CapturedTargetFeats() {
  bool any = false;
  for (void* p : d_feats) if (p) any = true;
  if (!any) return;
  cudaSetDevice(device_id);
  for (void*& p : d_feats) {
    if (p) { cudaFree(p); p = nullptr; }
  }
}

void* GenericModelCuda::DeviceScratch::ensure(void*& ptr, size_t& cap, size_t need) {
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
      throw std::runtime_error("DeviceScratch::ensure: VramSlab exhausted requesting " +
                               std::to_string(alloc_sz) + " bytes");
    }
  } else {
    VX_CUDA_CHECK(cudaMalloc(&ptr, alloc_sz));
  }
  cap = alloc_sz;
  return ptr;
}

void* GenericModelCuda::DeviceScratch::ensure_host_pinned(
    CudaContext& ctx, void*& ptr, size_t& cap, bool& is_pinned, size_t need) {
  if (need == 0) return ptr;
  if (ptr && cap >= need) return ptr;
  if (ptr) {
    ctx.free_host_pinned(ptr, cap, is_pinned);
    ptr = nullptr;
    cap = 0;
    is_pinned = false;
  }
  size_t alloc_bytes = std::max(need, static_cast<size_t>(4096));
  ptr = ctx.alloc_host_pinned(alloc_bytes, &is_pinned);
  cap = alloc_bytes;
  return ptr;
}

void GenericModelCuda::DeviceScratch::free_all(CudaContext* ctx) {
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
  auto rel_host = [&](void*& p, size_t& c, bool& pinned) {
    if (p) {
      if (ctx) {
        ctx->free_host_pinned(p, c, pinned);
      } else if (pinned) {
        cudaFreeHost(p);
      } else {
        std::free(p);
      }
      p = nullptr;
    }
    c = 0;
    pinned = false;
  };
  rel(d_dequant, dequant_bytes);
  rel(d_moe_ids, moe_ids_bytes);
  rel(d_moe_wts, moe_wts_bytes);
  rel(d_moe_out_f32, moe_out_f32_bytes);
  rel(d_moe_x_batch, moe_x_batch_bytes);
  rel(d_moe_gate, moe_gate_bytes);
  rel(d_moe_up, moe_up_bytes);
  rel(d_moe_act, moe_act_bytes);
  rel(d_moe_eout, moe_eout_bytes);
  rel(d_moe_idx, moe_idx_bytes);
  rel(d_moe_wt_row, moe_wt_row_bytes);
  rel(d_moe_cpu_f32, moe_cpu_f32_bytes);
  rel(d_moe_ep_x, moe_ep_x_bytes);
  rel(d_moe_ep_f32, moe_ep_f32_bytes);
  rel(d_kv_k_ptrs, kv_k_ptrs_bytes);
  rel(d_kv_v_ptrs, kv_v_ptrs_bytes);
  rel(d_lm_msg, lm_msg_bytes);
  rel(d_lm_mrms, lm_mrms_bytes);
  rel(d_lm_xrms, lm_xrms_bytes);
  rel(d_lm_h0, lm_h0_bytes);
  rel(d_lm_h1, lm_h1_bytes);
  rel(d_lm_gf, lm_gf_bytes);
  rel(d_mx_q, mx_q_bytes);
  rel(d_mx_k, mx_k_bytes);
  rel(d_mx_v, mx_v_bytes);
  rel(d_mx_r, mx_r_bytes);
  rel(d_mx_gate, mx_gate_bytes);
  rel(d_mx_sink, mx_sink_bytes);
  rel(d_mx_k_conv, mx_k_conv_bytes);
  rel(d_mx_v_conv, mx_v_conv_bytes);
  rel(d_mx_pq, mx_pq_bytes);
  rel(d_mx_pk, mx_pk_bytes);
  rel(d_mx_pv, mx_pv_bytes);
  rel(d_mx_kdyn, mx_kdyn_bytes);
  rel(d_mx_vdyn, mx_vdyn_bytes);
  rel(d_mx_rel_logits, mx_rel_logits_bytes);
  rel(d_mx_sink_f32, mx_sink_f32_bytes);
  rel(d_mx_attn, mx_attn_bytes);
  rel(d_tok_emb, tok_emb_bytes);
  rel(d_tok_banks, tok_banks_bytes);
  rel(d_tok_partial, tok_partial_bytes);
  rel(d_tok_prelude_banks, tok_prelude_banks_bytes);
  rel(d_tok_prev_sn, tok_prev_sn_bytes);
  rel(d_tok_pnorm, tok_pnorm_bytes);
  rel(d_tok_xq, tok_xq_bytes);
  rel(d_tok_xk, tok_xk_bytes);
  rel(d_tok_xv, tok_xv_bytes);
  rel(d_tok_attn_out, tok_attn_out_bytes);
  rel(d_tok_tmp_q, tok_tmp_q_bytes);
  rel(d_tok_tmp_k, tok_tmp_k_bytes);
  rel(d_tok_tmp_v, tok_tmp_v_bytes);
  rel(d_tok_sc_out, tok_sc_out_bytes);
  rel(d_tok_mlp_in, tok_mlp_in_bytes);
  rel(d_tok_mlp_out, tok_mlp_out_bytes);
  rel(d_tok_rlog, tok_rlog_bytes);
  rel(d_tok_final_all, tok_final_all_bytes);
  rel(d_tok_last_banks, tok_last_banks_bytes);
  rel(d_argmax, argmax_bytes);
  rel(d_argmax_prob, argmax_prob_bytes);
  rel_host(h_moe_gather_idx, h_moe_gather_idx_bytes, h_moe_gather_idx_pinned);
  rel_host(h_moe_gather_wt, h_moe_gather_wt_bytes, h_moe_gather_wt_pinned);
}

VisitConvStateCuda::~VisitConvStateCuda() {
  if (d_k_conv || d_v_conv || d_attn_sconv || d_mlp_sconv) {
    cudaSetDevice(device_id);
    if (d_k_conv) cudaFree(d_k_conv);
    if (d_v_conv) cudaFree(d_v_conv);
    if (d_attn_sconv) cudaFree(d_attn_sconv);
    if (d_mlp_sconv) cudaFree(d_mlp_sconv);
  }
}

void VisitConvStateCuda::alloc(int dev_id, size_t kv_bytes, size_t res_bytes) {
  device_id = dev_id;
  kv_conv_bytes = kv_bytes;
  res_conv_bytes = res_bytes;
  VX_CUDA_CHECK(cudaSetDevice(device_id));
  if (kv_bytes > 0) {
    VX_CUDA_CHECK(cudaMalloc(&d_k_conv, kv_bytes));
    VX_CUDA_CHECK(cudaMalloc(&d_v_conv, kv_bytes));
    VX_CUDA_CHECK(cudaMemset(d_k_conv, 0, kv_bytes));
    VX_CUDA_CHECK(cudaMemset(d_v_conv, 0, kv_bytes));
  }
  if (res_bytes > 0) {
    VX_CUDA_CHECK(cudaMalloc(&d_attn_sconv, res_bytes));
    VX_CUDA_CHECK(cudaMalloc(&d_mlp_sconv, res_bytes));
    VX_CUDA_CHECK(cudaMemset(d_attn_sconv, 0, res_bytes));
    VX_CUDA_CHECK(cudaMemset(d_mlp_sconv, 0, res_bytes));
  }
}

void VisitConvStateCuda::zero(cudaStream_t stream) {
  VX_CUDA_CHECK(cudaSetDevice(device_id));
  if (d_k_conv && kv_conv_bytes > 0) VX_CUDA_CHECK(cudaMemsetAsync(d_k_conv, 0, kv_conv_bytes, stream));
  if (d_v_conv && kv_conv_bytes > 0) VX_CUDA_CHECK(cudaMemsetAsync(d_v_conv, 0, kv_conv_bytes, stream));
  if (d_attn_sconv && res_conv_bytes > 0) VX_CUDA_CHECK(cudaMemsetAsync(d_attn_sconv, 0, res_conv_bytes, stream));
  if (d_mlp_sconv && res_conv_bytes > 0) VX_CUDA_CHECK(cudaMemsetAsync(d_mlp_sconv, 0, res_conv_bytes, stream));
}

GenericModelCuda::~GenericModelCuda() {
  close();
}

std::string GenericModelCuda::supported_block_types() {
  return "attn.gated_gqa,attn.rel_sink,attn.inkling2_local,attn.inkling2_full,"
         "linear.gdn,moe.softmax_topk,moe.inkling2_sigmoid,mlp.swiglu,inkling2_loop";
}

void GenericModelCuda::open(const std::string& model_dir, const std::string& profile_json) {
  close();
  model_dir_ = model_dir;

  bool ep_req = env_flag_set("VEYSTRIX_CUDA_EP", false);
  use_cuda_graphs_ = env_flag_set("VEYSTRIX_CUDA_GRAPHS", true);
  dspark_enabled_ = env_flag_set("VEYSTRIX_CUDA_DSPARK", true);
  verbose_ = env_flag_set("VEYSTRIX_CUDA_VERBOSE", false);
  profile_ = env_flag_set("VEYSTRIX_CUDA_PROFILE", false);
  profile_decode_count_ = 0;
  no_cpu_experts_ = env_flag_set("VEYSTRIX_CUDA_NO_CPU_EXPERTS", false);

  std::string recipe_override;
  if (!profile_json.empty()) {
    auto pj = generic::Json::parse(profile_json);
    if (pj.is_object()) {
      kv_mode_ = pj.get_str("kv", kv_mode_);
      collect_digests_ = pj.get_bool("digests", collect_digests_);
      context_window_ = static_cast<int>(pj.get_i64("context_window", context_window_));
      recipe_override = pj.get_str("recipe", "");
      if (pj.has("ep")) ep_req = pj.get_bool("ep", ep_req);
      if (pj.has("cuda_graphs")) use_cuda_graphs_ = pj.get_bool("cuda_graphs", use_cuda_graphs_);
      if (pj.has("dspark")) dspark_enabled_ = pj.get_bool("dspark", dspark_enabled_);
    }
  }

  std::string recipe_path = recipe_override;
  if (recipe_path.empty() || !fs::exists(recipe_path)) {
    recipe_path = (fs::path(model_dir) / "veystrix_recipe.json").string();
  }
  if (!fs::exists(recipe_path)) {
    recipe_path = (fs::path(model_dir) / "recipe.json").string();
  }
  if (!fs::exists(recipe_path)) {
    throw std::runtime_error("GenericModelCuda::open: missing veystrix_recipe.json in " + model_dir);
  }
  const auto t_open_start = std::chrono::steady_clock::now();
  auto open_sec = [&]() -> double {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t_open_start).count();
  };

  if (verbose_) {
    std::fprintf(stderr, "[veystrix-cuda] open: reading recipe & StIndex from %s...\n", model_dir.c_str());
    std::fflush(stderr);
  }
  recipe_ = generic::Json::parse(read_file_text(recipe_path));
  st_index_ = std::make_unique<generic::StIndex>(model_dir);

  ctx_.init();
  const int ngpu = ctx_.num_devices();
  ep_enabled_ = ep_req && (ngpu >= 2);
  if (verbose_) {
    std::fprintf(stderr, "[veystrix-cuda] open: StIndex (%zu shards) & %d GPU(s) ready in %.2fs\n",
                 st_index_->shards().size(), ngpu, open_sec());
    std::fflush(stderr);
  }

  slabs_.resize(static_cast<size_t>(ngpu));
  expert_caches_.resize(static_cast<size_t>(ngpu));
  graph_runners_.resize(static_cast<size_t>(ngpu));
  dev_scratch_.resize(static_cast<size_t>(ngpu));
  p2p_events_.assign(static_cast<size_t>(ngpu), nullptr);
  d_hidden_bufs_.assign(static_cast<size_t>(ngpu), nullptr);
  d_scratch_bufs_.assign(static_cast<size_t>(ngpu), nullptr);
  d_logits_bufs_.assign(static_cast<size_t>(ngpu), nullptr);

  for (int i = 0; i < ngpu; ++i) {
    VX_CUDA_CHECK(cudaSetDevice(ctx_.device(i).caps.device_id));
    VX_CUDA_CHECK(cudaEventCreateWithFlags(&p2p_events_[static_cast<size_t>(i)], cudaEventDisableTiming));
    slabs_[static_cast<size_t>(i)] = std::make_unique<VramSlab>();
    slabs_[static_cast<size_t>(i)]->init(ctx_.device(i).caps.device_id);
    expert_caches_[static_cast<size_t>(i)] = std::make_unique<ExpertCache>();
    graph_runners_[static_cast<size_t>(i)] = std::make_unique<LayerGraphRunner>();
    dev_scratch_[static_cast<size_t>(i)].device_id = ctx_.device(i).caps.device_id;
    dev_scratch_[static_cast<size_t>(i)].slab = slabs_[static_cast<size_t>(i)].get();
  }

  hidden_size_ = static_cast<int>(recipe_.get_i64("hidden_size", hidden_size_));
  vocab_size_ = static_cast<int>(recipe_.get_i64("vocab_size", vocab_size_));
  unpadded_vocab_size_ = static_cast<int>(recipe_.get_i64("unpadded_vocab_size", vocab_size_));
  final_logit_softcap_ = static_cast<float>(recipe_.get_num("final_logit_softcapping", 0.0));
  rms_eps_ = static_cast<float>(recipe_.get_num("rms_norm_eps", rms_eps_));
  const bool norm_shift = recipe_.get_bool("norm_shift", false);

  if (recipe_.has("layers") && recipe_.at("layers").is_object()) {
    num_layers_ = static_cast<int>(recipe_.at("layers").get_i64("count", num_layers_));
  } else {
    num_layers_ = static_cast<int>(recipe_.get_i64("num_hidden_layers", num_layers_));
  }

  block_attn_res_ = false;
  res_block_size_ = 6;
  if (recipe_.has("residual") && recipe_.at("residual").is_object()) {
    const auto& res = recipe_.at("residual");
    if (res.get_str("type", "") == "block_attn_res") {
      block_attn_res_ = true;
      res_block_size_ = static_cast<int>(res.get_i64("block_size", 6));
    }
  }

  visit_layer_.clear();
  visit_pass_.clear();
  looped_ = false;
  if (recipe_.has("loop") && recipe_.at("loop").is_object()) {
    const auto& lp = recipe_.at("loop");
    looped_ = true;
    loop_core_start_ = static_cast<int>(lp.get_i64("core_start", 6));
    loop_core_end_ = static_cast<int>(lp.get_i64("core_end", 18));
    loop_passes_ = static_cast<int>(lp.get_i64("passes", 3));
    loop_gate_rank_ = static_cast<int>(lp.get_i64("gate_rank", 64));
    for (int l = 0; l < loop_core_start_; ++l) {
      visit_layer_.push_back(l);
      visit_pass_.push_back(0);
    }
    for (int p = 0; p < loop_passes_; ++p) {
      for (int l = loop_core_start_; l < loop_core_end_; ++l) {
        visit_layer_.push_back(l);
        visit_pass_.push_back(p);
      }
    }
    for (int l = loop_core_end_; l < num_layers_; ++l) {
      visit_layer_.push_back(l);
      visit_pass_.push_back(0);
    }
  } else {
    for (int l = 0; l < num_layers_; ++l) {
      visit_layer_.push_back(l);
      visit_pass_.push_back(0);
    }
  }

  is_inkling_loop_ = block_attn_res_ || looped_ ||
                     recipe_.get_str("arch", "") == "inkling2_loop" ||
                     recipe_.get_str("model_type", "") == "inkling2_loop" ||
                     recipe_.get_str("model_type", "") == "inkling2_loop_text";

  layer_splits_ = ctx_.compute_layer_splits(num_layers_);

  auto layer_dev_idx = [&](int l) -> int {
    if (ep_enabled_ && ngpu >= 2) {
      // Expert Parallelism: keep dense weights + KV on GPU 0; shard MoE experts across all GPUs.
      return 0;
    }
    if (ngpu == 2 && looped_) {
      // Loop-Aware 2-GPU Layer Split: GPU 0 = prelude + coda; GPU 1 = all core layers.
      // Cuts PCIe transfers per token from 7 hops to 2 hops (GPU 0 -> GPU 1 -> GPU 0).
      return (l >= loop_core_start_ && l < loop_core_end_) ? 1 : 0;
    }
    for (int g = 0; g < ngpu; ++g) {
      if (l >= layer_splits_[static_cast<size_t>(g)] &&
          l < layer_splits_[static_cast<size_t>(g + 1)]) {
        return g;
      }
    }
    return 0;
  };

  // Load embeddings, optional embed_norm, final_norm, optional final_res_query, and head on device 0
  VX_CUDA_CHECK(cudaSetDevice(ctx_.device(0).caps.device_id));
  WeightLoader loader0(*st_index_, recipe_, &ctx_, slabs_[0].get(), 0);
  const std::string embed_path = recipe_.get_str("embed", "model.embed_tokens");
  const std::string final_norm_path = recipe_.get_str("final_norm", "model.norm");
  const std::string head_path = recipe_.get_str("head", "lm_head");
  tie_word_embeddings_ = recipe_.get_bool("tie_word_embeddings", false);

  if (loader0.has(embed_path + ".scales")) {
    embed_q_ = loader0.load_linear_vram(embed_path);
  } else if (loader0.has(embed_path + ".weight")) {
    embed_tokens_ = loader0.load_tensor_vram(embed_path + ".weight", true);
  }
  if (recipe_.has("embed_norm") && recipe_.at("embed_norm").is_string()) {
    const std::string en_p = recipe_.get_str("embed_norm", "");
    if (!en_p.empty() && loader0.has(en_p + ".weight")) {
      embed_norm_ = loader0.load_norm_vram(en_p, norm_shift);
    }
  }
  if (loader0.has(final_norm_path + ".weight")) {
    final_norm_ = loader0.load_norm_vram(final_norm_path, norm_shift);
  }
  if (block_attn_res_ && recipe_.has("residual") && recipe_.at("residual").is_object()) {
    const std::string fq = recipe_.at("residual").get_str("final_query", "");
    if (!fq.empty() && loader0.has(fq)) {
      final_res_query_f32_ = loader0.load_tensor_vram_f32(fq);
    }
  }
  if (!tie_word_embeddings_ && loader0.has(head_path + ".weight")) {
    lm_head_ = loader0.load_linear_vram(head_path);
  } else {
    tie_word_embeddings_ = true;
  }

  const int default_nqh = static_cast<int>(recipe_.get_i64("num_attention_heads", 1));
  const int default_nkvh = static_cast<int>(recipe_.get_i64("num_key_value_heads", default_nqh));
  const int default_hdim = static_cast<int>(recipe_.get_i64(
      "head_dim", default_nqh > 0 ? (hidden_size_ / default_nqh) : hidden_size_));
  const int default_rdim = static_cast<int>(recipe_.get_i64("rotary_dim", default_hdim));
  const float default_theta = static_cast<float>(recipe_.get_num("rope_theta", 10000.0));
  const int default_inter = static_cast<int>(recipe_.get_i64("intermediate_size", hidden_size_ * 2));
  const int default_nexp = static_cast<int>(recipe_.get_i64("num_experts", 0));
  const int default_topk = static_cast<int>(recipe_.get_i64("num_experts_per_tok", 2));

  const generic::Json* blocks = (recipe_.has("blocks") && recipe_.at("blocks").is_object())
                                    ? &recipe_.at("blocks")
                                    : nullptr;
  const generic::Json* layers_obj = (recipe_.has("layers") && recipe_.at("layers").is_object())
                                        ? &recipe_.at("layers")
                                        : nullptr;
  const generic::Json* pattern =
      (layers_obj && layers_obj->has("pattern") && layers_obj->at("pattern").is_array())
          ? &layers_obj->at("pattern")
          : nullptr;
  const generic::Json* overrides =
      (layers_obj && layers_obj->has("overrides") && layers_obj->at("overrides").is_object())
          ? &layers_obj->at("overrides")
          : nullptr;
  const generic::Json* layer_norms =
      (recipe_.has("layer_norms") && recipe_.at("layer_norms").is_object())
          ? &recipe_.at("layer_norms")
          : nullptr;

  layers_.resize(static_cast<size_t>(num_layers_));
  std::vector<size_t> max_expert_bytes(static_cast<size_t>(ngpu), 0);
  std::vector<size_t> total_experts(static_cast<size_t>(ngpu), 0);
  struct MoeLayerPlan {
    int layer_idx = 0;
    int dev_idx = 0;
    bool stacked = false;
    std::string prefix;
  };
  std::vector<MoeLayerPlan> moe_plans;

  for (int l = 0; l < num_layers_; ++l) {
    const int dev_idx = layer_dev_idx(l);
    const bool dev_bf16 =
        (ctx_.device(dev_idx).caps.preferred_precision == ComputePrecision::BF16);
    VX_CUDA_CHECK(cudaSetDevice(ctx_.device(dev_idx).caps.device_id));
    WeightLoader loader(*st_index_, recipe_, &ctx_, slabs_[static_cast<size_t>(dev_idx)].get(), dev_idx);

    auto& ld = layers_[static_cast<size_t>(l)];
    ld.layer_idx = l;
    ld.device_idx = dev_idx;

    const generic::Json* entry = nullptr;
    if (pattern && !pattern->arr().empty()) {
      entry = &pattern->arr()[static_cast<size_t>(l) % pattern->arr().size()];
    }
    if (overrides && overrides->has(std::to_string(l))) {
      entry = &overrides->at(std::to_string(l));
    }

    const generic::Json* mdef = nullptr;
    const generic::Json* pdef = nullptr;
    if (entry && blocks) {
      std::string mk = entry->get_str("mixer", "");
      std::string pk = entry->get_str("mlp", "");
      if (!mk.empty() && blocks->has(mk)) mdef = &blocks->at(mk);
      if (!pk.empty() && blocks->has(pk)) pdef = &blocks->at(pk);
    }

    ld.mixer_type = mdef ? mdef->get_str("type", "attn.gated_gqa") : "attn.gated_gqa";
    ld.mlp_type = pdef ? pdef->get_str("type", default_nexp > 0 ? "moe.softmax_topk" : "mlp.swiglu")
                       : (default_nexp > 0 ? "moe.softmax_topk" : "mlp.swiglu");

    const std::string default_lp = "model.layers." + std::to_string(l) + ".";
    const std::string raw_mpfx = mdef ? WeightLoader::expand(mdef->get_str("tensors", default_lp + "self_attn."), l)
                                      : (default_lp + "self_attn.");
    const std::string raw_ppfx = pdef ? WeightLoader::expand(pdef->get_str("tensors", default_lp + "mlp."), l)
                                      : (default_lp + "mlp.");
    const std::string mpfx = ensure_trailing_dot(raw_mpfx);
    const std::string ppfx = ensure_trailing_dot(raw_ppfx);
    const std::string ppfx_nodot = strip_trailing_dot(raw_ppfx);

    if (block_attn_res_) {
      const std::string lp = mpfx;
      if (loader.has(lp + "attn_norm.weight")) ld.input_norm = loader.load_norm_vram(lp + "attn_norm", norm_shift);
      if (loader.has(lp + "mlp_norm.weight")) ld.post_attn_norm = loader.load_norm_vram(lp + "mlp_norm", norm_shift);
      if (loader.has(lp + "q_input_norm.weight")) ld.q_in_norm = loader.load_norm_vram(lp + "q_input_norm", norm_shift);
      if (loader.has(lp + "k_input_norm.weight")) ld.k_in_norm = loader.load_norm_vram(lp + "k_input_norm", norm_shift);
      if (loader.has(lp + "v_input_norm.weight")) ld.v_in_norm = loader.load_norm_vram(lp + "v_input_norm", norm_shift);
      if (loader.has(lp + "attn_input.query")) ld.attn_res_q_f32 = loader.load_tensor_vram_f32(lp + "attn_input.query");
      if (loader.has(lp + "mlp_input.query")) ld.mlp_res_q_f32 = loader.load_tensor_vram_f32(lp + "mlp_input.query");
      if (loader.has(lp + "attn_conv")) ld.attn_sconv = loader.load_baked_sconv_vram(lp + "attn_conv");
      if (loader.has(lp + "mlp_conv")) ld.mlp_sconv = loader.load_baked_sconv_vram(lp + "mlp_conv");

      if (loader.has(lp + "loop_down") && loader.has(lp + "loop_gain_forget") &&
          loader.has(lp + "loop_message.query")) {
        ld.loop_gate.present = true;
        ld.loop_gate.msg_query_f32 = loader.load_tensor_vram_f32(lp + "loop_message.query");
        auto down_f32 = read_tensor_f32_host(*st_index_, lp + "loop_down");
        auto gf_f32 = read_tensor_f32_host(*st_index_, lp + "loop_gain_forget");
        const int R = loop_gate_rank_;
        const int H = hidden_size_;
        for (int t = 0; t < 4; ++t) {
          const float* w0_src = down_f32.data() + static_cast<size_t>(t * 2 + 0) * H * R;
          const float* w1_src = down_f32.data() + static_cast<size_t>(t * 2 + 1) * H * R;
          const float* gf_src = gf_f32.data() + static_cast<size_t>(t) * R * (2 * H);
          ld.loop_gate.w0[t] = upload_transposed_dense_linear(
              w0_src, H, R, slabs_[static_cast<size_t>(dev_idx)].get(), dev_idx, dev_bf16);
          ld.loop_gate.w1[t] = upload_transposed_dense_linear(
              w1_src, H, R, slabs_[static_cast<size_t>(dev_idx)].get(), dev_idx, dev_bf16);
          ld.loop_gate.wgf[t] = upload_transposed_dense_linear(
              gf_src, R, 2 * H, slabs_[static_cast<size_t>(dev_idx)].get(), dev_idx, dev_bf16);
        }
      }
    } else {
      std::string in_norm_p = layer_norms
                                  ? WeightLoader::expand(layer_norms->get_str("input", default_lp + "input_layernorm"), l)
                                  : (default_lp + "input_layernorm");
      std::string post_norm_p = layer_norms
                                    ? WeightLoader::expand(layer_norms->get_str("post", default_lp + "post_attention_layernorm"), l)
                                    : (default_lp + "post_attention_layernorm");
      if (loader.has(in_norm_p + ".weight")) ld.input_norm = loader.load_norm_vram(in_norm_p, norm_shift);
      if (loader.has(post_norm_p + ".weight")) ld.post_attn_norm = loader.load_norm_vram(post_norm_p, norm_shift);
    }

    ld.attn_params.num_q_heads =
        mdef ? static_cast<int>(mdef->get_i64("num_heads",
                                              mdef->get_i64("num_q_heads",
                                                            mdef->get_i64("num_attention_heads", default_nqh))))
             : default_nqh;
    ld.attn_params.num_kv_heads =
        mdef ? static_cast<int>(mdef->get_i64("num_kv_heads", mdef->get_i64("num_key_value_heads", default_nkvh)))
             : default_nkvh;
    ld.attn_params.head_dim =
        mdef ? static_cast<int>(mdef->get_i64("head_dim", default_hdim)) : default_hdim;
    ld.attn_params.scale = 1.0f / std::sqrt(static_cast<float>(std::max(1, ld.attn_params.head_dim)));
    ld.attn_params.sliding_window =
        mdef ? static_cast<int>(mdef->get_i64("sliding_window", 0)) : 0;
    ld.rotary_dim = mdef ? static_cast<int>(mdef->get_i64("rotary_dim", ld.attn_params.head_dim)) : default_rdim;
    ld.rope_theta = mdef ? static_cast<float>(mdef->get_num("rope_theta", default_theta)) : default_theta;

    if (ld.mixer_type == "attn.inkling2_local" || ld.mixer_type == "attn.inkling2_full") {
      const std::string ap = mpfx + "attn.";
      ld.d_rel = mdef ? static_cast<int>(mdef->get_i64("d_rel", 16)) : 16;
      ld.rel_extent = mdef ? static_cast<int>(mdef->get_i64("rel_extent", 1024)) : 1024;
      ld.log_scaling_n_floor = mdef ? mdef->get_i64("log_scaling_n_floor", 8192) : 8192;
      ld.log_scaling_alpha = mdef ? static_cast<float>(mdef->get_num("log_scaling_alpha", 0.1)) : 0.1f;
      ld.qk_l2_clip = mdef ? static_cast<float>(mdef->get_num("qk_l2_clip_threshold", 22.627417)) : 22.627417f;
      ld.rel_l2_clip = mdef ? static_cast<float>(mdef->get_num("rel_l2_clip_threshold", 8.0)) : 8.0f;
      ld.use_value_norm_no_gamma = mdef ? mdef->get_bool("use_value_norm_no_gamma", true) : true;

      if (ld.mixer_type == "attn.inkling2_local") {
        if (loader.has(ap + "in_proj.weight")) ld.in_proj = loader.load_linear_vram(ap + "in_proj");
        if (loader.has(ap + "k_conv")) ld.k_conv = loader.load_baked_sconv_vram(ap + "k_conv");
        if (loader.has(ap + "v_conv")) ld.v_conv = loader.load_baked_sconv_vram(ap + "v_conv");
      } else {
        if (loader.has(ap + "q_proj.weight")) ld.q_proj = loader.load_linear_vram(ap + "q_proj");
        if (loader.has(ap + "k_proj.weight")) ld.k_proj = loader.load_linear_vram(ap + "k_proj");
        if (loader.has(ap + "v_proj.weight")) ld.v_proj = loader.load_linear_vram(ap + "v_proj");
        auto load_static_4dk = [&](const std::string& tname) -> TensorView {
          const auto& meta = st_index_->at(tname);
          auto f32 = read_tensor_f32_host(*st_index_, tname);
          const int dk = ld.attn_params.num_kv_heads * ld.attn_params.head_dim;
          if (meta.shape.size() == 2 && meta.shape[0] == dk && meta.shape[1] != dk) {
            const int W = static_cast<int>(meta.shape[1]);
            std::vector<float> tr(f32.size());
            for (int w = 0; w < W; ++w) {
              for (int c = 0; c < dk; ++c) {
                tr[static_cast<size_t>(w) * dk + c] = f32[static_cast<size_t>(c) * W + w];
              }
            }
            return upload_f32_to_slab(tr, {W, dk}, slabs_[static_cast<size_t>(dev_idx)].get(), dev_idx);
          }
          return upload_f32_to_slab(f32, meta.shape, slabs_[static_cast<size_t>(dev_idx)].get(), dev_idx);
        };
        if (loader.has(ap + "k_static")) ld.k_static_f32 = load_static_4dk(ap + "k_static");
        if (loader.has(ap + "v_static")) ld.v_static_f32 = load_static_4dk(ap + "v_static");
      }
      if (loader.has(ap + "o_proj.weight")) ld.o_proj = loader.load_linear_vram(ap + "o_proj");
      if (loader.has(ap + "q_scale")) ld.q_scale_f32 = loader.load_tensor_vram_f32(ap + "q_scale");
      if (loader.has(ap + "r_scale")) ld.r_scale_f32 = loader.load_tensor_vram_f32(ap + "r_scale");
      if (loader.has(ap + "rel_proj")) ld.rel_proj_f32 = loader.load_tensor_vram_f32(ap + "rel_proj");
    } else {
      if (loader.has(mpfx + "q_proj.weight")) ld.q_proj = loader.load_linear_vram(mpfx + "q_proj");
      if (loader.has(mpfx + "k_proj.weight")) ld.k_proj = loader.load_linear_vram(mpfx + "k_proj");
      if (loader.has(mpfx + "v_proj.weight")) ld.v_proj = loader.load_linear_vram(mpfx + "v_proj");
      if (loader.has(mpfx + "o_proj.weight")) ld.o_proj = loader.load_linear_vram(mpfx + "o_proj");
    }

    if (ld.mlp_type == "moe.inkling2_sigmoid") {
      ld.moe_use_sigmoid = true;
      ld.moe_cfg.num_experts =
          pdef ? static_cast<int>(pdef->get_i64("num_experts", default_nexp)) : default_nexp;
      ld.moe_cfg.top_k =
          pdef ? static_cast<int>(pdef->get_i64("top_k", default_topk)) : default_topk;
      ld.moe_cfg.norm_topk_prob = true;
      ld.moe_cfg.routed_scaling_factor =
          pdef ? static_cast<float>(pdef->get_num("route_scale", 8.0)) : 8.0f;
      ld.moe_cfg.hidden_size = hidden_size_;
      ld.moe_cfg.intermediate_size =
          pdef ? static_cast<int>(pdef->get_i64("intermediate_size", default_inter)) : default_inter;
      ld.moe_gate_softcap = pdef ? static_cast<float>(pdef->get_num("gate_softcap", 4.0)) : 4.0f;
      ld.moe_up_softcap = pdef ? static_cast<float>(pdef->get_num("up_softcap", 25.0)) : 25.0f;

      if (loader.has(ppfx + "router_weight")) {
        ld.router.weight = loader.load_tensor_vram_compute(ppfx + "router_weight");
        ld.router.q.quantized = false;
        ld.router.out_features = ld.moe_cfg.num_experts;
        ld.router.in_features = hidden_size_;
      }
      if (loader.has(ppfx + "router_bias")) {
        ld.router_bias_f32 = loader.load_tensor_vram_f32(ppfx + "router_bias");
      }

      // Compute per-expert byte size from safetensors headers (0 disk I/O, 0 host RAM)
      const std::string w13_p = ppfx_nodot + ".experts.w13";
      const std::string w2_p = ppfx_nodot + ".experts.w2";
      if (st_index_->has(w13_p + ".weight") && st_index_->has(w2_p + ".weight") &&
          ld.moe_cfg.num_experts > 0) {
        size_t per_exp_bytes = 0;
        for (const std::string& tn : {w13_p + ".weight", w13_p + ".scales", w13_p + ".biases",
                                      w2_p + ".weight", w2_p + ".scales", w2_p + ".biases"}) {
          if (const auto* ti = st_index_->find(tn)) {
            per_exp_bytes += static_cast<size_t>(ti->nbytes) / static_cast<size_t>(ld.moe_cfg.num_experts);
          }
        }
        for (int e = 0; e < ld.moe_cfg.num_experts; ++e) {
          const int owner_dev = (ep_enabled_ && ngpu >= 2) ? (e % ngpu) : dev_idx;
          max_expert_bytes[static_cast<size_t>(owner_dev)] =
              std::max(max_expert_bytes[static_cast<size_t>(owner_dev)], per_exp_bytes);
          ++total_experts[static_cast<size_t>(owner_dev)];
        }
        moe_plans.push_back({l, dev_idx, /*stacked=*/true, ppfx_nodot});
      }
    } else if (ld.mlp_type == "moe.softmax_topk") {
      ld.moe_cfg.num_experts =
          pdef ? static_cast<int>(pdef->get_i64("num_experts", default_nexp)) : default_nexp;
      ld.moe_cfg.top_k =
          pdef ? static_cast<int>(pdef->get_i64("top_k", pdef->get_i64("num_experts_per_tok", default_topk)))
               : default_topk;
      ld.moe_cfg.norm_topk_prob = pdef ? pdef->get_bool("norm_topk_prob", true) : true;
      ld.moe_cfg.routed_scaling_factor =
          pdef ? static_cast<float>(pdef->get_num("routed_scaling_factor", 1.0)) : 1.0f;
      ld.moe_cfg.hidden_size = hidden_size_;
      ld.moe_cfg.intermediate_size =
          pdef ? static_cast<int>(pdef->get_i64("intermediate_size", default_inter)) : default_inter;

      if (loader.has(ppfx + "gate.weight")) {
        ld.router = loader.load_linear_vram(ppfx + "gate");
      } else if (loader.has(ppfx + "router.weight")) {
        ld.router = loader.load_linear_vram(ppfx + "router");
      }

      if (loader.has(ppfx + "shared_expert.gate_proj.weight")) {
        ld.has_shared_expert = true;
        ld.shared_gate = loader.load_linear_vram(ppfx + "shared_expert.gate_proj");
        ld.shared_up = loader.load_linear_vram(ppfx + "shared_expert.up_proj");
        ld.shared_down = loader.load_linear_vram(ppfx + "shared_expert.down_proj");
      }

      const std::string exp_pfx = ppfx + "experts";
      bool any_exp = false;
      for (int e = 0; e < ld.moe_cfg.num_experts; ++e) {
        const std::string ep = exp_pfx + "." + std::to_string(e);
        if (!st_index_->has(ep + ".gate_proj.weight")) continue;
        any_exp = true;
        size_t exp_bytes = 0;
        for (const char* suf : {".gate_proj.weight", ".gate_proj.scales", ".gate_proj.biases",
                                ".up_proj.weight", ".up_proj.scales", ".up_proj.biases",
                                ".down_proj.weight", ".down_proj.scales", ".down_proj.biases"}) {
          if (const auto* ti = st_index_->find(ep + suf)) {
            exp_bytes += static_cast<size_t>(ti->nbytes);
          }
        }
        const int owner_dev = (ep_enabled_ && ngpu >= 2) ? (e % ngpu) : dev_idx;
        max_expert_bytes[static_cast<size_t>(owner_dev)] =
            std::max(max_expert_bytes[static_cast<size_t>(owner_dev)], exp_bytes);
        ++total_experts[static_cast<size_t>(owner_dev)];
      }
      if (any_exp) {
        moe_plans.push_back({l, dev_idx, /*stacked=*/false, exp_pfx});
      }
    } else {
      if (loader.has(ppfx + "gate_proj.weight")) ld.gate_proj = loader.load_linear_vram(ppfx + "gate_proj");
      if (loader.has(ppfx + "up_proj.weight")) ld.up_proj = loader.load_linear_vram(ppfx + "up_proj");
      if (loader.has(ppfx + "down_proj.weight")) ld.down_proj = loader.load_linear_vram(ppfx + "down_proj");
    }
  }
  if (verbose_) {
    std::fprintf(stderr, "[veystrix-cuda] open: loaded dense weights for %d layers (%.2fs)\n",
                 num_layers_, open_sec());
    std::fflush(stderr);
  }

  // Load DSpark drafter weights into GPU 0 slab BEFORE reserving remaining VRAM for ExpertCache
  if (dspark_enabled_) {
    try {
      dspark_.init_from_recipe(recipe_, &ctx_, slabs_[0].get(), st_index_.get());
    } catch (...) {
      // Gracefully fall back if VRAM is tight on smaller GPUs
      dspark_.init_from_recipe(recipe_, &ctx_, slabs_[0].get(), nullptr);
    }
  }

  // Allocate resident hidden/scratch/logits buffers and graph runners BEFORE sizing ExpertCache
  for (int i = 0; i < ngpu; ++i) {
    VX_CUDA_CHECK(cudaSetDevice(ctx_.device(i).caps.device_id));
    size_t h_bytes = static_cast<size_t>(std::max(1, hidden_size_)) * sizeof(uint16_t);
    size_t l_bytes = static_cast<size_t>(std::max(1, vocab_size_)) * sizeof(uint16_t);
    d_hidden_bufs_[static_cast<size_t>(i)] =
        slabs_[static_cast<size_t>(i)]->alloc(SlabRegion::ResidentCore, h_bytes);
    d_scratch_bufs_[static_cast<size_t>(i)] =
        slabs_[static_cast<size_t>(i)]->alloc(SlabRegion::ResidentCore, h_bytes * 4);
    d_logits_bufs_[static_cast<size_t>(i)] =
        slabs_[static_cast<size_t>(i)]->alloc(SlabRegion::ResidentCore, l_bytes);
    // Reserve +1 slot for the fixed-address decode tail CUDA Graph (final_norm + lm_head + softcap)
    graph_runners_[static_cast<size_t>(i)]->init(
        static_cast<int>(visit_layer_.size()) + 1, h_bytes * 4, ctx_.device(i).caps.device_id);
  }

  // Initialize ExpertCache VRAM slots BEFORE streaming MoE layers so each layer uploads
  // directly to VRAM and immediately releases its host RAM (peak Host RAM < 1.2 GiB vs 14.4 GiB).
  const size_t kv_headroom_mb =
      static_cast<size_t>(std::max(128, env_int_val("VEYSTRIX_CUDA_KV_HEADROOM_MB", 1024)));
  const size_t kv_reserve_bytes = kv_headroom_mb * 1024ULL * 1024ULL;
  const bool drop_host_req = env_flag_set("VEYSTRIX_CUDA_DROP_HOST_EXPERTS", true);
  std::vector<int> gpu_max_slots(static_cast<size_t>(ngpu), 0);
  std::vector<int> gpu_preloaded(static_cast<size_t>(ngpu), 0);
  std::vector<bool> gpu_drop_host(static_cast<size_t>(ngpu), false);
  std::vector<size_t> gpu_slot_sz(static_cast<size_t>(ngpu), 0);
  std::vector<SlabStats> gpu_pre_stats(static_cast<size_t>(ngpu));

  if (verbose_) {
    std::fprintf(stderr,
                 "[veystrix-cuda] open: gpus=%d mode=%s layers=%d visits=%zu dspark=%d graphs=%d "
                 "no_cpu_experts=%d kv_headroom=%zuMiB (%.2fs)\n",
                 ngpu, ep_enabled_ ? "EP" : "PP", num_layers_, visit_layer_.size(),
                 (dspark_enabled_ && dspark_.weights_loaded()) ? 1 : 0,
                 use_cuda_graphs_ ? 1 : 0, no_cpu_experts_ ? 1 : 0, kv_headroom_mb, open_sec());
    std::fflush(stderr);
  }

  for (int i = 0; i < ngpu; ++i) {
    gpu_pre_stats[static_cast<size_t>(i)] = slabs_[static_cast<size_t>(i)]->stats();
    const size_t n_exp = total_experts[static_cast<size_t>(i)];
    if (n_exp == 0) continue;
    VX_CUDA_CHECK(cudaSetDevice(ctx_.device(i).caps.device_id));
    size_t slot_sz = max_expert_bytes[static_cast<size_t>(i)] + 4096;
    size_t avail = slabs_[static_cast<size_t>(i)]->available_for_experts();
    size_t reserve = std::min(kv_reserve_bytes, avail / 4);
    size_t exp_budget = (avail > reserve) ? (avail - reserve) : ((avail * 3) / 4);
    int max_by_vram = static_cast<int>(exp_budget / std::max<size_t>(1, slot_sz));
    int max_slots = std::min(static_cast<int>(n_exp), std::max(1, max_by_vram));
    expert_caches_[static_cast<size_t>(i)]->init(
        &ctx_, slabs_[static_cast<size_t>(i)].get(), i, slot_sz, max_slots, /*cpu_threads=*/0);
    const SlabStats post_alloc = slabs_[static_cast<size_t>(i)]->stats();
    gpu_slot_sz[static_cast<size_t>(i)] = slot_sz;
    gpu_max_slots[static_cast<size_t>(i)] = max_slots;
    gpu_drop_host[static_cast<size_t>(i)] =
        drop_host_req && (max_slots == static_cast<int>(n_exp)) &&
        (post_alloc.free_bytes >= (1024ULL * 1024 * 1024));
  }

  // Pass 2: stream MoE experts layer-by-layer directly into VRAM and free host RAM per layer
  for (size_t pi = 0; pi < moe_plans.size(); ++pi) {
    const auto& plan = moe_plans[pi];
    const auto& ld = layers_[static_cast<size_t>(plan.layer_idx)];
    WeightLoader loader(*st_index_, recipe_, &ctx_, slabs_[static_cast<size_t>(plan.dev_idx)].get(),
                        plan.dev_idx);
    std::vector<HostExpertWeights> layer_exps;
    if (plan.stacked) {
      layer_exps = loader.load_stacked_experts_host(
          plan.layer_idx, plan.prefix, ld.moe_cfg.num_experts, ld.moe_cfg.hidden_size,
          ld.moe_cfg.intermediate_size, ld.moe_gate_softcap, ld.moe_up_softcap);
    } else {
      layer_exps.reserve(static_cast<size_t>(ld.moe_cfg.num_experts));
      for (int e = 0; e < ld.moe_cfg.num_experts; ++e) {
        if (!loader.has(plan.prefix + "." + std::to_string(e) + ".gate_proj.weight")) continue;
        layer_exps.push_back(loader.load_expert_host(
            plan.layer_idx, e, plan.prefix, ld.moe_cfg.hidden_size, ld.moe_cfg.intermediate_size));
      }
    }

    std::vector<bool> touched_gpu(static_cast<size_t>(ngpu), false);
    std::vector<std::vector<ExpertKey>> drop_keys(static_cast<size_t>(ngpu));
    for (auto& hw : layer_exps) {
      const int owner = (ep_enabled_ && ngpu >= 2) ? (hw.key.expert_id % ngpu) : plan.dev_idx;
      hw.is_bf16 = (ctx_.device(owner).caps.preferred_precision == ComputePrecision::BF16);
      const ExpertKey key = hw.key;
      auto* ec = expert_caches_[static_cast<size_t>(owner)].get();
      ec->register_host_expert(std::move(hw));
      if (gpu_preloaded[static_cast<size_t>(owner)] < gpu_max_slots[static_cast<size_t>(owner)]) {
        if (ec->promote_async(key, ctx_.device(owner).h2d_stream)) {
          ++gpu_preloaded[static_cast<size_t>(owner)];
          touched_gpu[static_cast<size_t>(owner)] = true;
          if (gpu_drop_host[static_cast<size_t>(owner)]) {
            drop_keys[static_cast<size_t>(owner)].push_back(key);
          }
        }
      }
    }
    for (int g = 0; g < ngpu; ++g) {
      if (!touched_gpu[static_cast<size_t>(g)]) continue;
      VX_CUDA_CHECK(cudaSetDevice(ctx_.device(g).caps.device_id));
      VX_CUDA_CHECK(cudaStreamSynchronize(ctx_.device(g).h2d_stream));
      for (const auto& k : drop_keys[static_cast<size_t>(g)]) {
        expert_caches_[static_cast<size_t>(g)]->release_host_weights(k);
      }
    }
    if (verbose_) {
      std::fprintf(stderr, "[veystrix-cuda] open: streamed MoE layer %d/%zu to VRAM (%.2fs)\n",
                   plan.layer_idx + 1, moe_plans.size(), open_sec());
      std::fflush(stderr);
    }
  }

  // Build device-side resident MoE pointer tables (6 KB/layer) for zero-sync 1-token decode
  int fused_moe_layers = 0;
  for (const auto& plan : moe_plans) {
    auto& ld = layers_[static_cast<size_t>(plan.layer_idx)];
    const int E = ld.moe_cfg.num_experts;
    const int H = ld.moe_cfg.hidden_size;
    const int I = ld.moe_cfg.intermediate_size;
    if (E <= 0 || H <= 0 || I <= 0) continue;

    std::vector<std::vector<kernels::ResidentExpertPtrs>> h_tbl(
        static_cast<size_t>(ngpu), std::vector<kernels::ResidentExpertPtrs>(static_cast<size_t>(E)));
    bool all_ok = true;
    bool meta_set = false;
    bool is_nvfp4 = false;
    int group_size = 64;
    float w13_sc = 1.0f;
    float w2_sc = 1.0f;

    for (int e = 0; e < E; ++e) {
      const int owner = (ep_enabled_ && ngpu >= 2) ? (e % ngpu) : plan.dev_idx;
      auto* ec = expert_caches_[static_cast<size_t>(owner)].get();
      ExpertCache::BatchLookupResult r{};
      if (!ec->lookup_batch(plan.layer_idx, &e, 1, &r) || !r.slot || !r.slot->d_blob || !r.hw) {
        all_ok = false;
        break;
      }
      const auto* hw = r.hw;
      const bool e_nvfp4 = (hw->quant_mode == "nvfp4");
      const bool supported =
          hw->fused_w13 && hw->quantized &&
          (e_nvfp4 ? (hw->group_size == 16 && (H & 15) == 0 && (I & 15) == 0)
                   : (hw->bits == 4 && (H & 7) == 0 && (I & 7) == 0));
      if (!supported) {
        all_ok = false;
        break;
      }
      if (!meta_set) {
        is_nvfp4 = e_nvfp4;
        group_size = hw->group_size;
        w13_sc = hw->w13_global_scale;
        w2_sc = hw->w2_global_scale;
        meta_set = true;
      } else if (e_nvfp4 != is_nvfp4 || hw->group_size != group_size) {
        all_ok = false;
        break;
      }
      const uint8_t* base = static_cast<const uint8_t*>(r.slot->d_blob);
      auto& dst = h_tbl[static_cast<size_t>(owner)][static_cast<size_t>(e)];
      dst.gate_w = base + r.slot->gate_w_off;
      dst.gate_s = base + r.slot->gate_s_off;
      dst.gate_b = r.slot->has_gate_b ? (base + r.slot->gate_b_off) : nullptr;
      dst.down_w = base + r.slot->down_w_off;
      dst.down_s = base + r.slot->down_s_off;
      dst.down_b = r.slot->has_down_b ? (base + r.slot->down_b_off) : nullptr;
      dst.w13_scale = hw->w13_global_scale;
      dst.w2_scale = hw->w2_global_scale;
    }

    if (all_ok && meta_set) {
      ld.d_resident_experts.assign(static_cast<size_t>(ngpu), nullptr);
      const size_t tbl_bytes = static_cast<size_t>(E) * sizeof(kernels::ResidentExpertPtrs);
      bool alloc_ok = true;
      for (int g = 0; g < ngpu; ++g) {
        if (!ep_enabled_ && g != plan.dev_idx) continue;
        VX_CUDA_CHECK(cudaSetDevice(ctx_.device(g).caps.device_id));
        void* d_tbl = slabs_[static_cast<size_t>(g)]->alloc(SlabRegion::ResidentCore, tbl_bytes);
        if (!d_tbl) {
          alloc_ok = false;
          break;
        }
        VX_CUDA_CHECK(cudaMemcpy(d_tbl, h_tbl[static_cast<size_t>(g)].data(),
                                 tbl_bytes, cudaMemcpyHostToDevice));
        ld.d_resident_experts[static_cast<size_t>(g)] = d_tbl;
      }
      if (alloc_ok) {
        ld.fused_moe_ready = true;
        ld.fused_moe_nvfp4 = is_nvfp4;
        ld.fused_moe_group_size = group_size;
        ld.fused_moe_w13_scale = w13_sc;
        ld.fused_moe_w2_scale = w2_sc;
        ++fused_moe_layers;
      }
    }
  }
  if (verbose_ && fused_moe_layers > 0) {
    std::fprintf(stderr, "[veystrix-cuda] open: enabled zero-sync fused MoE decode for %d/%zu layers (%.2fs)\n",
                 fused_moe_layers, moe_plans.size(), open_sec());
    std::fflush(stderr);
  }

  if (verbose_) {
    for (int i = 0; i < ngpu; ++i) {
      const auto& caps = ctx_.device(i).caps;
      const SlabStats post_st = slabs_[static_cast<size_t>(i)]->stats();
      const ExpertCacheStats ecs = expert_caches_[static_cast<size_t>(i)]->stats();
      const size_t n_exp = total_experts[static_cast<size_t>(i)];
      std::fprintf(stderr,
                   "[veystrix-cuda] gpu%d (%s sm_%d %s): slab_budget=%.1fMiB resident=%.1fMiB "
                   "exp_used=%.1fMiB slab_free=%.1fMiB slot_sz=%zuB max_slots=%d/%zu preloaded=%d occ=%d/%d drop_host=%d (%.2fs)\n",
                   i, caps.name.c_str(), caps.sm_arch,
                   caps.preferred_precision == ComputePrecision::BF16 ? "BF16" : "FP16",
                   static_cast<double>(gpu_pre_stats[static_cast<size_t>(i)].total_budget_bytes) / (1024.0 * 1024.0),
                   static_cast<double>(post_st.resident_bytes) / (1024.0 * 1024.0),
                   static_cast<double>(post_st.expert_cache_bytes) / (1024.0 * 1024.0),
                   static_cast<double>(post_st.free_bytes) / (1024.0 * 1024.0),
                   gpu_slot_sz[static_cast<size_t>(i)], gpu_max_slots[static_cast<size_t>(i)],
                   n_exp, gpu_preloaded[static_cast<size_t>(i)], ecs.occupied_slots, ecs.total_slots,
                   gpu_drop_host[static_cast<size_t>(i)] ? 1 : 0, open_sec());
      std::fflush(stderr);
    }
  }
}

void GenericModelCuda::close() {
  for (size_t i = 0; i < p2p_events_.size(); ++i) {
    if (p2p_events_[i]) {
      if (ctx_.is_initialized() && static_cast<int>(i) < ctx_.num_devices()) {
        cudaSetDevice(ctx_.device(static_cast<int>(i)).caps.device_id);
      }
      cudaEventDestroy(p2p_events_[i]);
      p2p_events_[i] = nullptr;
    }
  }
  p2p_events_.clear();
  for (auto& ds : dev_scratch_) {
    ds.free_all(&ctx_);
  }
  dev_scratch_.clear();
  if (h_moe_ids_) {
    ctx_.free_host_pinned(h_moe_ids_, h_moe_ids_bytes_, h_moe_ids_pinned_);
    h_moe_ids_ = nullptr;
    h_moe_ids_bytes_ = 0;
    h_moe_ids_pinned_ = false;
  }
  if (h_moe_wts_) {
    ctx_.free_host_pinned(h_moe_wts_, h_moe_wts_bytes_, h_moe_wts_pinned_);
    h_moe_wts_ = nullptr;
    h_moe_wts_bytes_ = 0;
    h_moe_wts_pinned_ = false;
  }
  if (h_p2p_bounce_) {
    ctx_.free_host_pinned(h_p2p_bounce_, h_p2p_bounce_bytes_, h_p2p_bounce_pinned_);
    h_p2p_bounce_ = nullptr;
    h_p2p_bounce_bytes_ = 0;
    h_p2p_bounce_pinned_ = false;
    p2p_bounce_last_dst_ = -1;
  }
  dspark_.shutdown();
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
  visit_layer_.clear();
  visit_pass_.clear();
  ep_enabled_ = false;
  ctx_.shutdown();
}

std::unique_ptr<CudaSessionState> GenericModelCuda::create_session() {
  auto st = std::make_unique<CudaSessionState>();
  const size_t n_visits = visit_layer_.size();
  st->kv_layers.reserve(n_visits);
  st->visit_convs.reserve(n_visits);
  KVPolicyCuda pol = KVPolicyCuda::from_mode(kv_mode_);
  for (size_t v = 0; v < n_visits; ++v) {
    const int l = visit_layer_[v];
    const auto& ld = layers_[static_cast<size_t>(l)];
    int n_kvh = std::max(1, ld.attn_params.num_kv_heads);
    int hd = std::max(1, ld.attn_params.head_dim);
    auto kv = std::make_unique<KVStoreCuda>();
    kv->init(&ctx_, slabs_[static_cast<size_t>(ld.device_idx)].get(),
             ld.device_idx, n_kvh, hd, pol);
    st->kv_layers.push_back(std::move(kv));

    auto vc = std::make_unique<VisitConvStateCuda>();
    if (is_inkling_loop_) {
      size_t kv_cb = static_cast<size_t>(3 * n_kvh * hd) * sizeof(uint16_t);
      size_t res_cb = static_cast<size_t>(3 * std::max(1, hidden_size_)) * sizeof(uint16_t);
      vc->alloc(ctx_.device(ld.device_idx).caps.device_id, kv_cb, res_cb);
    }
    st->visit_convs.push_back(std::move(vc));
  }
  dspark_.reset(st->dspark);
  return st;
}

void GenericModelCuda::rms_norm(const TensorView& x, const TensorView& weight, float eps,
                                TensorView& out) {
  const auto& dev = ctx_.device(x.device_id);
  VX_CUDA_CHECK(cudaSetDevice(dev.caps.device_id));
  int rows = x.shape.size() >= 2 ? static_cast<int>(x.numel() / x.shape.back()) : 1;
  int h = x.shape.empty() ? 0 : static_cast<int>(x.shape.back());
  bool bf16 = (x.dtype == DType::BF16);
  kernels::launch_rms_norm(x.data, weight.data, out.data, rows, h, eps, bf16, dev.compute_stream);
}

void GenericModelCuda::qlinear(const TensorView& x, const QLinearView& w, TensorView& out) {
  const int dev_idx = x.device_id;
  const auto& dev = ctx_.device(dev_idx);
  VX_CUDA_CHECK(cudaSetDevice(dev.caps.device_id));
  const int rows = x.shape.size() >= 2 ? static_cast<int>(x.numel() / x.shape.back()) : 1;
  const bool bf16 = (x.dtype == DType::BF16);
  const int M = static_cast<int>(w.out_features);
  const int K = static_cast<int>(w.in_features);

  if (w.q.quantized) {
    const bool is_nvfp4 = (w.q.mode == "nvfp4");
    const size_t deq_bytes = static_cast<size_t>(M) * static_cast<size_t>(K) * 2;
    // Batched prefill / verify path: dequantize into reusable scratch + cublasLt Tensor Core GEMM.
    // Cap at 64 MiB so huge vocab projections (lm_head) stay on low-VRAM GEMV.
    if (rows >= 4 && deq_bytes <= (64ULL << 20) &&
        dev_idx >= 0 && dev_idx < static_cast<int>(dev_scratch_.size())) {
      auto& scr = dev_scratch_[static_cast<size_t>(dev_idx)];
      void* d_w16 = scr.ensure(scr.d_dequant, scr.dequant_bytes, deq_bytes);
      if (is_nvfp4) {
        kernels::launch_dequant_nvfp4(w.weight.data, w.scales.data, d_w16, M, K,
                                      w.q.group_size, w.global_scale, bf16, dev.compute_stream);
      } else if (w.q.bits == 8) {
        kernels::launch_dequant_q8(w.weight.data, w.scales.data, w.biases.data, d_w16, M, K,
                                   w.q.group_size, bf16, dev.compute_stream);
      } else {
        kernels::launch_dequant_q4(w.weight.data, w.scales.data, w.biases.data, d_w16, M, K,
                                   w.q.group_size, bf16, dev.compute_stream);
      }
      kernels::launch_dense_gemm(dev.cublas_lt, dev.cublas_workspace, dev.cublas_workspace_bytes,
                                 d_w16, x.data, out.data, M, rows, K, bf16, dev.compute_stream);
      return;
    }

    for (int r = 0; r < rows; ++r) {
      const uint8_t* xr = static_cast<const uint8_t*>(x.data) +
                          static_cast<size_t>(r) * static_cast<size_t>(K) * 2;
      uint8_t* yr = static_cast<uint8_t*>(out.data) +
                    static_cast<size_t>(r) * static_cast<size_t>(M) * 2;
      if (is_nvfp4) {
        kernels::launch_nvfp4_gemv(w.weight.data, w.scales.data, xr, yr,
                                   M, K, w.q.group_size, w.global_scale, bf16, dev.compute_stream);
      } else if (w.q.bits == 8) {
        kernels::launch_q8_gemv(w.weight.data, w.scales.data, w.biases.data,
                                xr, yr, M, K, w.q.group_size, bf16, dev.compute_stream);
      } else {
        kernels::launch_q4_gemv(w.weight.data, w.scales.data, w.biases.data,
                                xr, yr, M, K, w.q.group_size, bf16, dev.compute_stream);
      }
    }
  } else {
    kernels::launch_dense_gemm(dev.cublas_lt, dev.cublas_workspace, dev.cublas_workspace_bytes,
                               w.weight.data, x.data, out.data,
                               M, rows, K, bf16, dev.compute_stream);
  }
}

void GenericModelCuda::paged_attn(const TensorView& q, const TensorView& k_cache,
                                  const TensorView& v_cache, const AttnParams& params,
                                  int64_t seq_len, TensorView& out) {
  const auto& dev = ctx_.device(q.device_id);
  VX_CUDA_CHECK(cudaSetDevice(dev.caps.device_id));
  bool bf16 = (q.dtype == DType::BF16);
  kernels::launch_rel_sink_attn(
      q.data, k_cache.data, v_cache.data, nullptr, nullptr, out.data,
      params.num_q_heads, params.num_kv_heads, params.head_dim,
      static_cast<int>(seq_len), static_cast<int>(seq_len), 0, params.scale,
      bf16, dev.compute_stream, params.sliding_window);
}

void GenericModelCuda::rel_sink_attn(const TensorView& q, const TensorView& k_cache,
                                     const TensorView& v_cache, const TensorView& rel_logits,
                                     const TensorView& sink, const RelSinkAttnParams& params,
                                     int64_t seq_len, TensorView& out) {
  const auto& dev = ctx_.device(q.device_id);
  VX_CUDA_CHECK(cudaSetDevice(dev.caps.device_id));
  bool bf16 = (q.dtype == DType::BF16);
  kernels::launch_rel_sink_attn(
      q.data, k_cache.data, v_cache.data, rel_logits.data, sink.data, out.data,
      params.num_q_heads, params.num_kv_heads, params.head_dim,
      static_cast<int>(seq_len), static_cast<int>(seq_len), params.rel_pos_max,
      params.scale, bf16, dev.compute_stream, params.sliding_window);
}

void GenericModelCuda::short_conv4(const TensorView& x, const TensorView& weight,
                                   const TensorView& bias, TensorView& conv_state,
                                   int64_t seq_len, TensorView& out) {
  const auto& dev = ctx_.device(x.device_id);
  VX_CUDA_CHECK(cudaSetDevice(dev.caps.device_id));
  int h = x.shape.empty() ? 0 : static_cast<int>(x.shape.back());
  bool bf16 = (x.dtype == DType::BF16);
  kernels::launch_short_conv4(x.data, weight.data, bias.data, conv_state.data, out.data,
                              static_cast<int>(seq_len), h, bf16, dev.compute_stream);
}

void GenericModelCuda::loop_msg_qkv(const TensorView& x, const TensorView& msg_proj_w,
                                    const TensorView& gate_w, TensorView& qkv_out) {
  const auto& dev = ctx_.device(x.device_id);
  VX_CUDA_CHECK(cudaSetDevice(dev.caps.device_id));
  int h = x.shape.empty() ? 0 : static_cast<int>(x.shape.back());
  bool bf16 = (x.dtype == DType::BF16);
  kernels::launch_loop_msg_qkv(x.data, msg_proj_w.data, gate_w.data, qkv_out.data,
                               h, bf16, dev.compute_stream);
}

void GenericModelCuda::run_moe_device_subset(
    int dev_idx, int layer_idx, const void* d_x_dev, int seq_len,
    const MoEConfig& cfg, bool is_bf16,
    const std::vector<std::tuple<int, int, float>>& tasks,
    float* d_out_f32, std::vector<ExpertCache::CpuTask>& cpu_tasks,
    std::vector<std::vector<float>>& cpu_task_outs,
    std::vector<int>& cpu_task_tok,
    std::vector<float>& h_xf32, bool& h_xf32_ready) {
  if (tasks.empty()) return;
  const auto& dev = ctx_.device(dev_idx);
  const int dev_id = dev.caps.device_id;
  cudaStream_t stream = dev.compute_stream;
  VX_CUDA_CHECK(cudaSetDevice(dev_id));

  auto* cache = expert_caches_[static_cast<size_t>(dev_idx)].get();
  auto& scr = dev_scratch_[static_cast<size_t>(dev_idx)];
  const int H = cfg.hidden_size;
  const int I = cfg.intermediate_size;

  // Helper to run one expert GEMV + SwiGLU + FP32 weighted accum for a single token `t`.
  auto run_expert_gemv_1tok = [&](const VramExpertSlot* slot, const HostExpertWeights* hw,
                                  int t, float wt,
                                  void* d_gate, void* d_up, void* d_act, void* d_eout) {
    const uint8_t* base = static_cast<const uint8_t*>(slot->d_blob);
    const void* gb = slot->has_gate_b ? (base + slot->gate_b_off) : nullptr;
    const void* ub = slot->has_up_b ? (base + slot->up_b_off) : nullptr;
    const void* db = slot->has_down_b ? (base + slot->down_b_off) : nullptr;
    const bool is_nvfp4 = (hw->quant_mode == "nvfp4");
    const float extra_scale =
        (hw->fused_w13 && !(hw->quantized && is_nvfp4)) ? hw->w2_global_scale : 1.0f;
    const uint8_t* xt = static_cast<const uint8_t*>(d_x_dev) + static_cast<size_t>(t * H) * 2;
    if (hw->fused_w13) {
      if (hw->quantized && is_nvfp4) {
        kernels::launch_nvfp4_gemv(base + slot->gate_w_off, base + slot->gate_s_off,
                                   xt, d_gate, 2 * I, H, hw->group_size,
                                   hw->w13_global_scale, is_bf16, stream);
      } else if (hw->quantized) {
        kernels::launch_q4_gemv(base + slot->gate_w_off, base + slot->gate_s_off, gb,
                                xt, d_gate, 2 * I, H, hw->group_size, is_bf16, stream);
      } else {
        kernels::launch_dense_gemm(dev.cublas_lt, dev.cublas_workspace, dev.cublas_workspace_bytes,
                                   base + slot->gate_w_off, xt, d_gate, 2 * I, 1, H, is_bf16, stream);
      }
      kernels::launch_softcap_swiglu_interleaved(
          d_gate, d_act, 1, I, hw->gate_softcap, hw->up_softcap,
          (hw->quantized && is_nvfp4) ? 1.0f : hw->w13_global_scale, is_bf16, stream);
      if (hw->quantized && is_nvfp4) {
        kernels::launch_nvfp4_gemv(base + slot->down_w_off, base + slot->down_s_off,
                                   d_act, d_eout, H, I, hw->group_size,
                                   hw->w2_global_scale, is_bf16, stream);
      } else if (hw->quantized) {
        kernels::launch_q4_gemv(base + slot->down_w_off, base + slot->down_s_off, db,
                                d_act, d_eout, H, I, hw->group_size, is_bf16, stream);
      } else {
        kernels::launch_dense_gemm(dev.cublas_lt, dev.cublas_workspace, dev.cublas_workspace_bytes,
                                   base + slot->down_w_off, d_act, d_eout, H, 1, I, is_bf16, stream);
      }
    } else if (hw->quantized && is_nvfp4) {
      kernels::launch_nvfp4_gemv(base + slot->gate_w_off, base + slot->gate_s_off,
                                 xt, d_gate, I, H, hw->group_size, 1.0f, is_bf16, stream);
      kernels::launch_nvfp4_gemv(base + slot->up_w_off, base + slot->up_s_off,
                                 xt, d_up, I, H, hw->group_size, 1.0f, is_bf16, stream);
      kernels::launch_swiglu(d_gate, d_up, d_act, I, is_bf16, stream);
      kernels::launch_nvfp4_gemv(base + slot->down_w_off, base + slot->down_s_off,
                                 d_act, d_eout, H, I, hw->group_size, 1.0f, is_bf16, stream);
    } else if (hw->quantized) {
      kernels::launch_q4_gemv(base + slot->gate_w_off, base + slot->gate_s_off, gb,
                              xt, d_gate, I, H, hw->group_size, is_bf16, stream);
      kernels::launch_q4_gemv(base + slot->up_w_off, base + slot->up_s_off, ub,
                              xt, d_up, I, H, hw->group_size, is_bf16, stream);
      kernels::launch_swiglu(d_gate, d_up, d_act, I, is_bf16, stream);
      kernels::launch_q4_gemv(base + slot->down_w_off, base + slot->down_s_off, db,
                              d_act, d_eout, H, I, hw->group_size, is_bf16, stream);
    } else {
      kernels::launch_dense_gemm(dev.cublas_lt, dev.cublas_workspace, dev.cublas_workspace_bytes,
                                 base + slot->gate_w_off, xt, d_gate, I, 1, H, is_bf16, stream);
      kernels::launch_dense_gemm(dev.cublas_lt, dev.cublas_workspace, dev.cublas_workspace_bytes,
                                 base + slot->up_w_off, xt, d_up, I, 1, H, is_bf16, stream);
      kernels::launch_swiglu(d_gate, d_up, d_act, I, is_bf16, stream);
      kernels::launch_dense_gemm(dev.cublas_lt, dev.cublas_workspace, dev.cublas_workspace_bytes,
                                 base + slot->down_w_off, d_act, d_eout, H, 1, I, is_bf16, stream);
    }
    kernels::launch_weighted_accum_f32(
        d_out_f32 + static_cast<size_t>(t * H), d_eout, wt * extra_scale, H, is_bf16, stream);
  };

  // Zero-alloc fast path for single-token decode when all top-K experts hit in VRAM.
  if (seq_len == 1 && tasks.size() <= 32) {
    const int n_tasks = static_cast<int>(tasks.size());
    int eids[32];
    float wts[32];
    for (int i = 0; i < n_tasks; ++i) {
      eids[i] = std::get<0>(tasks[static_cast<size_t>(i)]);
      wts[i] = std::get<2>(tasks[static_cast<size_t>(i)]);
    }
    ExpertCache::BatchLookupResult res[32];
    if (cache->lookup_batch(layer_idx, eids, n_tasks, res)) {
      void* d_gate = scr.ensure(scr.d_moe_gate, scr.moe_gate_bytes, static_cast<size_t>(2 * I) * 2);
      void* d_up = nullptr;
      void* d_act = scr.ensure(scr.d_moe_act, scr.moe_act_bytes, static_cast<size_t>(I) * 2);
      void* d_eout = scr.ensure(scr.d_moe_eout, scr.moe_eout_bytes, static_cast<size_t>(H) * 2);
      for (int i = 0; i < n_tasks; ++i) {
        if (!res[i].hw || !res[i].slot || !res[i].slot->d_blob) continue;
        if (!res[i].hw->fused_w13 && !d_up) {
          d_up = scr.ensure(scr.d_moe_up, scr.moe_up_bytes, static_cast<size_t>(I) * 2);
        }
        run_expert_gemv_1tok(res[i].slot, res[i].hw, 0, wts[i], d_gate, d_up, d_act, d_eout);
      }
      return;
    }
  }

  // Group (tok, wt) by expert_id using a flat vector (avoids unordered_map hashing overhead).
  int max_eid = std::max(0, cfg.num_experts - 1);
  for (const auto& [eid, tok, wt] : tasks) {
    if (eid > max_eid) max_eid = eid;
  }
  std::vector<std::vector<std::pair<int, float>>> by_expert(static_cast<size_t>(max_eid + 1));
  std::vector<int> active_eids;
  active_eids.reserve(std::min<size_t>(tasks.size(), static_cast<size_t>(max_eid + 1)));
  for (const auto& [eid, tok, wt] : tasks) {
    if (eid < 0) continue;
    auto& vec = by_expert[static_cast<size_t>(eid)];
    if (vec.empty()) active_eids.push_back(eid);
    vec.emplace_back(tok, wt);
  }

  // Single-lock batch lookup for all active experts in this layer.
  const int n_active = static_cast<int>(active_eids.size());
  std::vector<ExpertCache::BatchLookupResult> batch_res(static_cast<size_t>(n_active));
  const bool all_hit = cache->lookup_batch(layer_idx, active_eids.data(), n_active, batch_res.data());

  // Only pin keys if at least one expert missed and may trigger promotion/eviction.
  std::unique_ptr<ExpertCache::ScopedPin> layer_pin;
  std::vector<ExpertKey> completed_keys;
  if (!all_hit) {
    std::vector<ExpertKey> layer_keys;
    layer_keys.reserve(active_eids.size());
    for (int eid : active_eids) {
      layer_keys.push_back(ExpertKey{layer_idx, eid});
    }
    layer_pin = std::make_unique<ExpertCache::ScopedPin>(cache, std::move(layer_keys));
    completed_keys.reserve(active_eids.size());
  }

  // Pre-pack all batched (cnt >= 4) gather indices & weights into ONE pinned H2D transfer
  // instead of issuing up to 128 pageable synchronous H2D copies per visit.
  size_t total_gather = 0;
  std::vector<size_t> gather_off(static_cast<size_t>(n_active), 0);
  for (int i = 0; i < n_active; ++i) {
    const size_t cnt = by_expert[static_cast<size_t>(active_eids[static_cast<size_t>(i)])].size();
    if (cnt >= 4) {
      gather_off[static_cast<size_t>(i)] = total_gather;
      total_gather += cnt;
    }
  }
  int* d_idx_all = nullptr;
  float* d_wt_all = nullptr;
  if (total_gather > 0) {
    int* h_idx_all = static_cast<int*>(scr.ensure_host_pinned(
        ctx_, scr.h_moe_gather_idx, scr.h_moe_gather_idx_bytes, scr.h_moe_gather_idx_pinned,
        total_gather * sizeof(int)));
    float* h_wt_all = static_cast<float*>(scr.ensure_host_pinned(
        ctx_, scr.h_moe_gather_wt, scr.h_moe_gather_wt_bytes, scr.h_moe_gather_wt_pinned,
        total_gather * sizeof(float)));
    for (int i = 0; i < n_active; ++i) {
      const auto& tl = by_expert[static_cast<size_t>(active_eids[static_cast<size_t>(i)])];
      if (tl.size() < 4) continue;
      size_t off = gather_off[static_cast<size_t>(i)];
      for (size_t j = 0; j < tl.size(); ++j) {
        h_idx_all[off + j] = tl[j].first;
        h_wt_all[off + j] = tl[j].second;
      }
    }
    d_idx_all = static_cast<int*>(scr.ensure(
        scr.d_moe_idx, scr.moe_idx_bytes, total_gather * sizeof(int)));
    d_wt_all = static_cast<float*>(scr.ensure(
        scr.d_moe_wt_row, scr.moe_wt_row_bytes, total_gather * sizeof(float)));
    VX_CUDA_CHECK(cudaMemcpyAsync(d_idx_all, h_idx_all, total_gather * sizeof(int),
                                  cudaMemcpyHostToDevice, stream));
    VX_CUDA_CHECK(cudaMemcpyAsync(d_wt_all, h_wt_all, total_gather * sizeof(float),
                                  cudaMemcpyHostToDevice, stream));
  }

  for (int ai = 0; ai < n_active; ++ai) {
    const int eid = active_eids[static_cast<size_t>(ai)];
    const auto& tok_list = by_expert[static_cast<size_t>(eid)];
    ExpertKey key{layer_idx, eid};
    const VramExpertSlot* slot = batch_res[static_cast<size_t>(ai)].slot;
    const HostExpertWeights* hw = batch_res[static_cast<size_t>(ai)].hw;
    if (!hw) continue;

    // On a miss, promote to VRAM on h2d_stream (event-ordered with compute_stream) and run on GPU.
    if (!slot || !slot->d_blob) {
      slot = cache->promote_async(key, dev.h2d_stream, stream);
      if ((!slot || !slot->d_blob) && !completed_keys.empty() && layer_pin) {
        // Tiny-cache fallback: unpin already-scheduled experts (compute_done_event_ protects them)
        for (const auto& ck : completed_keys) layer_pin->release_key(ck);
        completed_keys.clear();
        slot = cache->promote_async(key, dev.h2d_stream, stream);
      }
    }

    if (slot && slot->d_blob) {
      const uint8_t* base = static_cast<const uint8_t*>(slot->d_blob);
      const void* gb = slot->has_gate_b ? (base + slot->gate_b_off) : nullptr;
      const void* ub = slot->has_up_b ? (base + slot->up_b_off) : nullptr;
      const void* db = slot->has_down_b ? (base + slot->down_b_off) : nullptr;
      const bool is_nvfp4 = (hw->quant_mode == "nvfp4");
      const int cnt = static_cast<int>(tok_list.size());
      const float extra_scale =
          (hw->fused_w13 && !(hw->quantized && is_nvfp4)) ? hw->w2_global_scale : 1.0f;

      if (cnt >= 4) {
        // Grouped-expert batched Tensor Core GEMM path (prefill / verify)
        const size_t off = gather_off[static_cast<size_t>(ai)];
        const int* d_idx = d_idx_all + off;
        const float* d_wt = d_wt_all + off;
        void* d_xb = scr.ensure(
            scr.d_moe_x_batch, scr.moe_x_batch_bytes, static_cast<size_t>(cnt * H) * 2);
        void* d_gate = scr.ensure(
            scr.d_moe_gate, scr.moe_gate_bytes, static_cast<size_t>(cnt * 2 * I) * 2);
        void* d_act = scr.ensure(
            scr.d_moe_act, scr.moe_act_bytes, static_cast<size_t>(cnt * I) * 2);
        void* d_eout = scr.ensure(
            scr.d_moe_eout, scr.moe_eout_bytes, static_cast<size_t>(cnt * H) * 2);

        kernels::launch_gather_rows_16(d_x_dev, d_idx, d_xb, cnt, H, is_bf16, stream);

        auto dequant_or_ptr = [&](const void* w_ptr, const void* s_ptr, const void* b_ptr,
                                  int M, int K, float gscale) -> const void* {
          if (!hw->quantized) return w_ptr;
          size_t db_sz = static_cast<size_t>(M) * static_cast<size_t>(K) * 2;
          void* d_w16 = scr.ensure(scr.d_dequant, scr.dequant_bytes, db_sz);
          if (is_nvfp4) {
            kernels::launch_dequant_nvfp4(w_ptr, s_ptr, d_w16, M, K, hw->group_size, gscale, is_bf16, stream);
          } else {
            kernels::launch_dequant_q4(w_ptr, s_ptr, b_ptr, d_w16, M, K, hw->group_size, is_bf16, stream);
          }
          return d_w16;
        };

        if (hw->fused_w13) {
          const void* w13 = dequant_or_ptr(base + slot->gate_w_off, base + slot->gate_s_off, gb,
                                           2 * I, H, hw->w13_global_scale);
          kernels::launch_dense_gemm(dev.cublas_lt, dev.cublas_workspace, dev.cublas_workspace_bytes,
                                     w13, d_xb, d_gate, 2 * I, cnt, H, is_bf16, stream);
          kernels::launch_softcap_swiglu_interleaved(
              d_gate, d_act, cnt, I, hw->gate_softcap, hw->up_softcap,
              (hw->quantized && is_nvfp4) ? 1.0f : hw->w13_global_scale, is_bf16, stream);
          const void* w2 = dequant_or_ptr(base + slot->down_w_off, base + slot->down_s_off, db,
                                          H, I, hw->w2_global_scale);
          kernels::launch_dense_gemm(dev.cublas_lt, dev.cublas_workspace, dev.cublas_workspace_bytes,
                                     w2, d_act, d_eout, H, cnt, I, is_bf16, stream);
        } else {
          void* d_up = scr.ensure(
              scr.d_moe_up, scr.moe_up_bytes, static_cast<size_t>(cnt * I) * 2);
          const void* wg = dequant_or_ptr(base + slot->gate_w_off, base + slot->gate_s_off, gb,
                                          I, H, 1.0f);
          kernels::launch_dense_gemm(dev.cublas_lt, dev.cublas_workspace, dev.cublas_workspace_bytes,
                                     wg, d_xb, d_gate, I, cnt, H, is_bf16, stream);
          const void* wu = dequant_or_ptr(base + slot->up_w_off, base + slot->up_s_off, ub,
                                          I, H, 1.0f);
          kernels::launch_dense_gemm(dev.cublas_lt, dev.cublas_workspace, dev.cublas_workspace_bytes,
                                     wu, d_xb, d_up, I, cnt, H, is_bf16, stream);
          kernels::launch_swiglu(d_gate, d_up, d_act, cnt * I, is_bf16, stream);
          const void* wd = dequant_or_ptr(base + slot->down_w_off, base + slot->down_s_off, db,
                                          H, I, 1.0f);
          kernels::launch_dense_gemm(dev.cublas_lt, dev.cublas_workspace, dev.cublas_workspace_bytes,
                                     wd, d_act, d_eout, H, cnt, I, is_bf16, stream);
        }

        kernels::launch_scatter_weighted_accum_f32(
            d_out_f32, d_eout, d_idx, d_wt, cnt, H, extra_scale, is_bf16, stream);
      } else {
        // Zero-sync decode / small-batch path: fused GEMV + GPU FP32 weighted accumulation
        void* d_gate = scr.ensure(
            scr.d_moe_gate, scr.moe_gate_bytes, static_cast<size_t>(2 * I) * 2);
        void* d_up = hw->fused_w13 ? nullptr : scr.ensure(
            scr.d_moe_up, scr.moe_up_bytes, static_cast<size_t>(I) * 2);
        void* d_act = scr.ensure(
            scr.d_moe_act, scr.moe_act_bytes, static_cast<size_t>(I) * 2);
        void* d_eout = scr.ensure(
            scr.d_moe_eout, scr.moe_eout_bytes, static_cast<size_t>(H) * 2);

        for (const auto& [t, wt] : tok_list) {
          run_expert_gemv_1tok(slot, hw, t, wt, d_gate, d_up, d_act, d_eout);
        }
      }
      if (layer_pin) completed_keys.push_back(key);
    } else {
      if (no_cpu_experts_ || seq_len > 1) {
        const ExpertCacheStats ecs = cache->stats();
        std::ostringstream oss;
        oss << (no_cpu_experts_ ? "VEYSTRIX_CUDA_NO_CPU_EXPERTS=1: " : "MoE prefill (seq_len>1): ")
            << "unable to promote expert to VRAM at layer="
            << layer_idx << " expert=" << eid << " gpu=" << dev_idx
            << " seq_len=" << seq_len
            << " (occupied=" << ecs.occupied_slots << "/" << ecs.total_slots
            << " gpu_hits=" << ecs.gpu_hits << " cpu_misses=" << ecs.cpu_misses
            << " promotions=" << ecs.promotions << " evictions=" << ecs.evictions << ")";
        throw std::runtime_error(oss.str());
      }
      // Last-resort CPU fallback for seq_len == 1 only when VRAM promotion is impossible
      if (!h_xf32_ready) {
        std::vector<uint16_t> h_x16(static_cast<size_t>(seq_len * H));
        VX_CUDA_CHECK(cudaMemcpyAsync(h_x16.data(), d_x_dev, h_x16.size() * sizeof(uint16_t),
                                      cudaMemcpyDeviceToHost, stream));
        VX_CUDA_CHECK(cudaStreamSynchronize(stream));
        h_xf32.resize(static_cast<size_t>(seq_len * H));
        for (size_t i = 0; i < h_x16.size(); ++i) {
          h_xf32[i] = is_bf16 ? bf16_to_f32_host(h_x16[i]) : fp16_to_f32_host(h_x16[i]);
        }
        h_xf32_ready = true;
      }
      for (const auto& [t, wt] : tok_list) {
        cpu_task_outs.emplace_back(static_cast<size_t>(H), 0.0f);
        cpu_task_tok.push_back(t);
        cpu_tasks.push_back({key, h_xf32.data() + static_cast<size_t>(t * H), wt, nullptr});
      }
    }
  }
}

void GenericModelCuda::moe_hybrid_forward(int layer_idx, const TensorView& x,
                                          const TensorView& router_logits,
                                          const MoEConfig& cfg, TensorView& out) {
  const int dev_idx = x.device_id;
  const auto& dev = ctx_.device(dev_idx);
  const auto& ld = layers_[static_cast<size_t>(layer_idx)];
  const int ngpu = ctx_.num_devices();
  VX_CUDA_CHECK(cudaSetDevice(dev.caps.device_id));

  const int seq_len = x.shape.size() >= 2 ? static_cast<int>(x.numel() / x.shape.back()) : 1;
  const int H = cfg.hidden_size;
  const int E = cfg.num_experts;
  const int K = std::min(cfg.top_k, E);
  const bool is_bf16 = (x.dtype == DType::BF16);

  auto& scr0 = dev_scratch_[static_cast<size_t>(dev_idx)];
  int* d_ids = static_cast<int*>(scr0.ensure(
      scr0.d_moe_ids, scr0.moe_ids_bytes,
      static_cast<size_t>(seq_len * K) * sizeof(int)));
  float* d_wts = static_cast<float*>(scr0.ensure(
      scr0.d_moe_wts, scr0.moe_wts_bytes,
      static_cast<size_t>(seq_len * K) * sizeof(float)));

  if (ld.moe_use_sigmoid) {
    kernels::launch_topk_sigmoid(router_logits.data,
                                 static_cast<const float*>(ld.router_bias_f32.data),
                                 d_ids, d_wts, seq_len, E, K, cfg.routed_scaling_factor,
                                 is_bf16, dev.compute_stream);
  } else {
    kernels::launch_topk_softmax(router_logits.data, d_ids, d_wts,
                                 seq_len, E, K, cfg.norm_topk_prob,
                                 cfg.routed_scaling_factor, is_bf16, dev.compute_stream);
  }

  // Zero-sync GPU-side fused MoE decode fast path (seq_len == 1, all experts resident, 0 evictions)
  if (seq_len == 1 && ld.fused_moe_ready) {
    bool any_evicted = false;
    for (int g = 0; g < ngpu; ++g) {
      if (expert_caches_[static_cast<size_t>(g)] &&
          expert_caches_[static_cast<size_t>(g)]->has_evicted()) {
        any_evicted = true;
        break;
      }
    }
    if (!any_evicted) {
      const int I = cfg.intermediate_size;
      if (!ep_enabled_ || ngpu < 2) {
        if (dev_idx < static_cast<int>(ld.d_resident_experts.size()) &&
            ld.d_resident_experts[static_cast<size_t>(dev_idx)]) {
          void* d_act = scr0.ensure(scr0.d_moe_act, scr0.moe_act_bytes, static_cast<size_t>(K * I) * 2);
          kernels::launch_fused_moe_1tok(
              static_cast<const kernels::ResidentExpertPtrs*>(ld.d_resident_experts[static_cast<size_t>(dev_idx)]),
              E, d_ids, d_wts, K, x.data, d_act, out.data, nullptr,
              H, I, ld.fused_moe_nvfp4, ld.fused_moe_group_size,
              ld.moe_gate_softcap, ld.moe_up_softcap,
              /*ep_world=*/1, /*ep_rank=*/0, is_bf16, dev.compute_stream);
          return;
        }
      } else {
        // Zero-sync EP=ngpu fused decode: async P2P broadcast of x/ids/wts -> concurrent fused MoE -> P2P reduce
        const size_t x_bytes = static_cast<size_t>(H) * 2;
        const size_t ids_bytes = static_cast<size_t>(K) * sizeof(int);
        const size_t wts_bytes = static_cast<size_t>(K) * sizeof(float);
        const size_t out_f32_bytes = static_cast<size_t>(H) * sizeof(float);
        float* d_out_f32 = static_cast<float*>(scr0.ensure(
            scr0.d_moe_out_f32, scr0.moe_out_f32_bytes, out_f32_bytes));

        for (int g = 0; g < ngpu; ++g) {
          if (g == dev_idx) continue;
          auto& scrg = dev_scratch_[static_cast<size_t>(g)];
          void* d_xg = scrg.ensure(scrg.d_moe_ep_x, scrg.moe_ep_x_bytes, x_bytes);
          void* d_ids_g = scrg.ensure(scrg.d_moe_ids, scrg.moe_ids_bytes, ids_bytes);
          void* d_wts_g = scrg.ensure(scrg.d_moe_wts, scrg.moe_wts_bytes, wts_bytes);
          copy_between_devices(dev_idx, x.data, g, d_xg, x_bytes);
          copy_between_devices(dev_idx, d_ids, g, d_ids_g, ids_bytes);
          copy_between_devices(dev_idx, d_wts, g, d_wts_g, wts_bytes);
        }

        for (int g = 0; g < ngpu; ++g) {
          const auto& dev_g = ctx_.device(g);
          VX_CUDA_CHECK(cudaSetDevice(dev_g.caps.device_id));
          auto& scrg = dev_scratch_[static_cast<size_t>(g)];
          const void* d_xg = (g == dev_idx) ? x.data : scrg.d_moe_ep_x;
          const int* d_ids_g = (g == dev_idx) ? d_ids : static_cast<const int*>(scrg.d_moe_ids);
          const float* d_wts_g = (g == dev_idx) ? d_wts : static_cast<const float*>(scrg.d_moe_wts);
          float* d_og = (g == dev_idx) ? d_out_f32
                                       : static_cast<float*>(scrg.ensure(scrg.d_moe_out_f32, scrg.moe_out_f32_bytes, out_f32_bytes));
          void* d_act_g = scrg.ensure(scrg.d_moe_act, scrg.moe_act_bytes, static_cast<size_t>(K * I) * 2);
          const bool g_bf16 = (dev_g.caps.preferred_precision == ComputePrecision::BF16);
          kernels::launch_fused_moe_1tok(
              static_cast<const kernels::ResidentExpertPtrs*>(ld.d_resident_experts[static_cast<size_t>(g)]),
              E, d_ids_g, d_wts_g, K, d_xg, d_act_g, nullptr, d_og,
              H, I, ld.fused_moe_nvfp4, ld.fused_moe_group_size,
              ld.moe_gate_softcap, ld.moe_up_softcap,
              /*ep_world=*/ngpu, /*ep_rank=*/g, g_bf16, dev_g.compute_stream);
        }

        float* d_ep_tmp = static_cast<float*>(scr0.ensure(
            scr0.d_moe_ep_f32, scr0.moe_ep_f32_bytes, out_f32_bytes));
        for (int g = 0; g < ngpu; ++g) {
          if (g == dev_idx) continue;
          copy_between_devices(g, dev_scratch_[static_cast<size_t>(g)].d_moe_out_f32,
                               dev_idx, d_ep_tmp, out_f32_bytes);
          VX_CUDA_CHECK(cudaSetDevice(dev.caps.device_id));
          kernels::launch_add_f32_inplace(d_out_f32, d_ep_tmp, H, dev.compute_stream);
        }
        VX_CUDA_CHECK(cudaSetDevice(dev.caps.device_id));
        kernels::launch_f32_to_compute16(d_out_f32, out.data, H, is_bf16, dev.compute_stream);
        return;
      }
    }
  }

  // Copy only the tiny top-K ids and weights into reusable pinned host memory
  const size_t n_topk = static_cast<size_t>(seq_len * K);
  const size_t ids_need = n_topk * sizeof(int);
  const size_t wts_need = n_topk * sizeof(float);
  if (!h_moe_ids_ || h_moe_ids_bytes_ < ids_need) {
    if (h_moe_ids_) ctx_.free_host_pinned(h_moe_ids_, h_moe_ids_bytes_, h_moe_ids_pinned_);
    h_moe_ids_bytes_ = std::max(ids_need, static_cast<size_t>(4096));
    h_moe_ids_ = ctx_.alloc_host_pinned(h_moe_ids_bytes_, &h_moe_ids_pinned_);
  }
  if (!h_moe_wts_ || h_moe_wts_bytes_ < wts_need) {
    if (h_moe_wts_) ctx_.free_host_pinned(h_moe_wts_, h_moe_wts_bytes_, h_moe_wts_pinned_);
    h_moe_wts_bytes_ = std::max(wts_need, static_cast<size_t>(4096));
    h_moe_wts_ = ctx_.alloc_host_pinned(h_moe_wts_bytes_, &h_moe_wts_pinned_);
  }
  int* h_ids = static_cast<int*>(h_moe_ids_);
  float* h_wts = static_cast<float*>(h_moe_wts_);
  VX_CUDA_CHECK(cudaMemcpyAsync(h_ids, d_ids, ids_need,
                                cudaMemcpyDeviceToHost, dev.compute_stream));
  VX_CUDA_CHECK(cudaMemcpyAsync(h_wts, d_wts, wts_need,
                                cudaMemcpyDeviceToHost, dev.compute_stream));
  VX_CUDA_CHECK(cudaStreamSynchronize(dev.compute_stream));

  const size_t out_f32_bytes = static_cast<size_t>(seq_len * H) * sizeof(float);
  float* d_out_f32 = static_cast<float*>(scr0.ensure(
      scr0.d_moe_out_f32, scr0.moe_out_f32_bytes, out_f32_bytes));
  VX_CUDA_CHECK(cudaMemsetAsync(d_out_f32, 0, out_f32_bytes, dev.compute_stream));

  std::vector<float> h_xf32;
  bool h_xf32_ready = false;

  if (ep_enabled_ && ngpu >= 2) {
    // Expert Parallelism (EP=ngpu): partition tasks by owner_dev = eid % ngpu
    std::vector<std::vector<std::tuple<int, int, float>>> dev_tasks(static_cast<size_t>(ngpu));
    for (int t = 0; t < seq_len; ++t) {
      for (int k = 0; k < K; ++k) {
        int eid = h_ids[static_cast<size_t>(t * K + k)];
        float wt = h_wts[static_cast<size_t>(t * K + k)];
        int owner = ((eid % ngpu) + ngpu) % ngpu;
        dev_tasks[static_cast<size_t>(owner)].emplace_back(eid, t, wt);
      }
    }

    const size_t x_bytes = static_cast<size_t>(seq_len * H) * 2;
    std::vector<std::vector<ExpertCache::CpuTask>> per_dev_cpu_tasks(static_cast<size_t>(ngpu));
    std::vector<std::vector<std::vector<float>>> per_dev_cpu_outs(static_cast<size_t>(ngpu));
    std::vector<std::vector<int>> per_dev_cpu_tok(static_cast<size_t>(ngpu));

    // Broadcast x to remote GPUs that have work and zero their partial FP32 outputs
    for (int g = 0; g < ngpu; ++g) {
      if (g == dev_idx || dev_tasks[static_cast<size_t>(g)].empty()) continue;
      auto& scrg = dev_scratch_[static_cast<size_t>(g)];
      const int gid = ctx_.device(g).caps.device_id;
      void* d_xg = scrg.ensure(scrg.d_moe_ep_x, scrg.moe_ep_x_bytes, x_bytes);
      float* d_og = static_cast<float*>(scrg.ensure(
          scrg.d_moe_out_f32, scrg.moe_out_f32_bytes, out_f32_bytes));
      copy_between_devices(dev_idx, x.data, g, d_xg, x_bytes);
      VX_CUDA_CHECK(cudaSetDevice(gid));
      VX_CUDA_CHECK(cudaMemsetAsync(d_og, 0, out_f32_bytes, ctx_.device(g).compute_stream));
    }

    // Launch MoE expert compute CONCURRENTLY on all participating GPUs
    for (int g = 0; g < ngpu; ++g) {
      if (dev_tasks[static_cast<size_t>(g)].empty()) continue;
      const void* d_xg = (g == dev_idx) ? x.data : dev_scratch_[static_cast<size_t>(g)].d_moe_ep_x;
      float* d_og = (g == dev_idx) ? d_out_f32
                                   : static_cast<float*>(dev_scratch_[static_cast<size_t>(g)].d_moe_out_f32);
      const bool g_bf16 = (ctx_.device(g).caps.preferred_precision == ComputePrecision::BF16);
      run_moe_device_subset(g, layer_idx, d_xg, seq_len, cfg, g_bf16,
                            dev_tasks[static_cast<size_t>(g)], d_og,
                            per_dev_cpu_tasks[static_cast<size_t>(g)],
                            per_dev_cpu_outs[static_cast<size_t>(g)],
                            per_dev_cpu_tok[static_cast<size_t>(g)],
                            h_xf32, h_xf32_ready);
    }

    // Peer-reduce remote FP32 partial sums into GPU 0's d_out_f32
    float* d_ep_tmp = static_cast<float*>(scr0.ensure(
        scr0.d_moe_ep_f32, scr0.moe_ep_f32_bytes, out_f32_bytes));
    for (int g = 0; g < ngpu; ++g) {
      if (g == dev_idx || dev_tasks[static_cast<size_t>(g)].empty()) continue;
      copy_between_devices(g, dev_scratch_[static_cast<size_t>(g)].d_moe_out_f32,
                           dev_idx, d_ep_tmp, out_f32_bytes);
      VX_CUDA_CHECK(cudaSetDevice(dev.caps.device_id));
      kernels::launch_add_f32_inplace(d_out_f32, d_ep_tmp, seq_len * H, dev.compute_stream);
    }

    // Merge any CPU cache-miss outputs across all GPUs
    std::vector<float> h_cpu_accum;
    bool has_cpu = false;
    for (int g = 0; g < ngpu; ++g) {
      auto& ctasks = per_dev_cpu_tasks[static_cast<size_t>(g)];
      if (ctasks.empty()) continue;
      auto& couts = per_dev_cpu_outs[static_cast<size_t>(g)];
      auto& ctoks = per_dev_cpu_tok[static_cast<size_t>(g)];
      for (size_t i = 0; i < ctasks.size(); ++i) ctasks[i].out_f32 = couts[i].data();
      expert_caches_[static_cast<size_t>(g)]->run_cpu_misses(ctasks);
      VX_CUDA_CHECK(cudaSetDevice(ctx_.device(g).caps.device_id));
      VX_CUDA_CHECK(cudaStreamSynchronize(ctx_.device(g).h2d_stream));
      if (!has_cpu) {
        h_cpu_accum.assign(static_cast<size_t>(seq_len * H), 0.0f);
        has_cpu = true;
      }
      for (size_t i = 0; i < ctasks.size(); ++i) {
        int t = ctoks[i];
        for (int j = 0; j < H; ++j) {
          h_cpu_accum[static_cast<size_t>(t * H + j)] += couts[i][static_cast<size_t>(j)];
        }
      }
    }
    VX_CUDA_CHECK(cudaSetDevice(dev.caps.device_id));
    if (has_cpu) {
      float* d_cpu = static_cast<float*>(scr0.ensure(
          scr0.d_moe_cpu_f32, scr0.moe_cpu_f32_bytes, out_f32_bytes));
      VX_CUDA_CHECK(cudaMemcpyAsync(d_cpu, h_cpu_accum.data(), out_f32_bytes,
                                    cudaMemcpyHostToDevice, dev.compute_stream));
      kernels::launch_add_f32_inplace(d_out_f32, d_cpu, seq_len * H, dev.compute_stream);
    }
  } else {
    // Single-GPU or PP=2 path: all experts for this layer live on dev_idx
    std::vector<std::tuple<int, int, float>> tasks;
    tasks.reserve(static_cast<size_t>(seq_len * K));
    for (int t = 0; t < seq_len; ++t) {
      for (int k = 0; k < K; ++k) {
        tasks.emplace_back(h_ids[static_cast<size_t>(t * K + k)], t,
                           h_wts[static_cast<size_t>(t * K + k)]);
      }
    }
    std::vector<ExpertCache::CpuTask> cpu_tasks;
    std::vector<std::vector<float>> cpu_task_outs;
    std::vector<int> cpu_task_tok;
    run_moe_device_subset(dev_idx, layer_idx, x.data, seq_len, cfg, is_bf16,
                          tasks, d_out_f32, cpu_tasks, cpu_task_outs, cpu_task_tok,
                          h_xf32, h_xf32_ready);
    if (!cpu_tasks.empty()) {
      for (size_t i = 0; i < cpu_tasks.size(); ++i) {
        cpu_tasks[i].out_f32 = cpu_task_outs[i].data();
      }
      expert_caches_[static_cast<size_t>(dev_idx)]->run_cpu_misses(cpu_tasks);
      VX_CUDA_CHECK(cudaStreamSynchronize(dev.h2d_stream));
      std::vector<float> h_cpu_accum(static_cast<size_t>(seq_len * H), 0.0f);
      for (size_t i = 0; i < cpu_tasks.size(); ++i) {
        int t = cpu_task_tok[i];
        for (int j = 0; j < H; ++j) {
          h_cpu_accum[static_cast<size_t>(t * H + j)] += cpu_task_outs[i][static_cast<size_t>(j)];
        }
      }
      float* d_cpu = static_cast<float*>(scr0.ensure(
          scr0.d_moe_cpu_f32, scr0.moe_cpu_f32_bytes, out_f32_bytes));
      VX_CUDA_CHECK(cudaMemcpyAsync(d_cpu, h_cpu_accum.data(), out_f32_bytes,
                                    cudaMemcpyHostToDevice, dev.compute_stream));
      kernels::launch_add_f32_inplace(d_out_f32, d_cpu, seq_len * H, dev.compute_stream);
    }
  }

  kernels::launch_f32_to_compute16(d_out_f32, out.data, seq_len * H, is_bf16, dev.compute_stream);
}

int32_t GenericModelCuda::sample(const TensorView& logits, float temperature, float top_p,
                                 int top_k, uint64_t rng_seed) {
  (void)top_p;
  (void)top_k;
  const int v = static_cast<int>(logits.numel());
  if (v <= 0 || !logits.data) return 0;

  // Fast GPU-side argmax for greedy decoding (copies 4 bytes instead of 262 KB + 131k CPU conversions)
  if (temperature <= 0.0f &&
      (logits.dtype == DType::F16 || logits.dtype == DType::BF16) &&
      logits.device_id >= 0 && logits.device_id < static_cast<int>(dev_scratch_.size())) {
    const auto& dev = ctx_.device(logits.device_id);
    VX_CUDA_CHECK(cudaSetDevice(dev.caps.device_id));
    auto& scr = dev_scratch_[static_cast<size_t>(logits.device_id)];
    int* d_idx = static_cast<int*>(scr.ensure(scr.d_argmax, scr.argmax_bytes, sizeof(int)));
    kernels::launch_argmax_16(logits.data, v, d_idx, (logits.dtype == DType::BF16), dev.compute_stream);
    int best_idx = 0;
    VX_CUDA_CHECK(cudaMemcpyAsync(&best_idx, d_idx, sizeof(int), cudaMemcpyDeviceToHost, dev.compute_stream));
    VX_CUDA_CHECK(cudaStreamSynchronize(dev.compute_stream));
    return best_idx;
  }

  std::vector<float> host_logits(static_cast<size_t>(v), 0.0f);
  if (logits.dtype == DType::F32) {
    VX_CUDA_CHECK(cudaMemcpy(host_logits.data(), logits.data,
                             static_cast<size_t>(v) * sizeof(float), cudaMemcpyDeviceToHost));
  } else if (logits.dtype == DType::F16 || logits.dtype == DType::BF16) {
    std::vector<uint16_t> raw(static_cast<size_t>(v));
    VX_CUDA_CHECK(cudaMemcpy(raw.data(), logits.data,
                             static_cast<size_t>(v) * sizeof(uint16_t), cudaMemcpyDeviceToHost));
    for (int i = 0; i < v; ++i) {
      host_logits[static_cast<size_t>(i)] = (logits.dtype == DType::BF16)
                                                ? bf16_to_f32_host(raw[static_cast<size_t>(i)])
                                                : fp16_to_f32_host(raw[static_cast<size_t>(i)]);
    }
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

void GenericModelCuda::copy_between_devices(int src_dev, const void* src_ptr,
                                            int dst_dev, void* dst_ptr, size_t bytes) {
  if (src_dev == dst_dev || bytes == 0) return;
  const int src_id = ctx_.device(src_dev).caps.device_id;
  const int dst_id = ctx_.device(dst_dev).caps.device_id;
  cudaStream_t src_stream = ctx_.device(src_dev).compute_stream;
  cudaStream_t dst_stream = ctx_.device(dst_dev).compute_stream;

  // Order dst_stream after src_stream using a CUDA event (no host stall)
  if (static_cast<size_t>(src_dev) < p2p_events_.size() && p2p_events_[static_cast<size_t>(src_dev)]) {
    VX_CUDA_CHECK(cudaSetDevice(src_id));
    VX_CUDA_CHECK(cudaEventRecord(p2p_events_[static_cast<size_t>(src_dev)], src_stream));
    VX_CUDA_CHECK(cudaSetDevice(dst_id));
    VX_CUDA_CHECK(cudaStreamWaitEvent(dst_stream, p2p_events_[static_cast<size_t>(src_dev)], 0));
  } else {
    VX_CUDA_CHECK(cudaSetDevice(src_id));
    VX_CUDA_CHECK(cudaStreamSynchronize(src_stream));
  }

  // Direct GPU-to-GPU P2P transfer when peer access is available (zero host round-trip)
  cudaError_t err = cudaMemcpyPeerAsync(dst_ptr, dst_id, src_ptr, src_id, bytes, dst_stream);
  if (err == cudaSuccess) {
    return;
  }
  cudaGetLastError();  // Clear non-P2P error and fall back to async pinned host bounce

  if (!h_p2p_bounce_ || h_p2p_bounce_bytes_ < bytes) {
    if (p2p_bounce_last_dst_ >= 0 && p2p_bounce_last_dst_ < static_cast<int>(p2p_events_.size()) &&
        p2p_events_[static_cast<size_t>(p2p_bounce_last_dst_)]) {
      cudaEventSynchronize(p2p_events_[static_cast<size_t>(p2p_bounce_last_dst_)]);
    }
    if (h_p2p_bounce_) {
      ctx_.free_host_pinned(h_p2p_bounce_, h_p2p_bounce_bytes_, h_p2p_bounce_pinned_);
    }
    h_p2p_bounce_bytes_ = std::max(bytes, static_cast<size_t>(64 * 1024));
    h_p2p_bounce_ = ctx_.alloc_host_pinned(h_p2p_bounce_bytes_, &h_p2p_bounce_pinned_);
  }

  VX_CUDA_CHECK(cudaSetDevice(src_id));
  if (p2p_bounce_last_dst_ >= 0 && p2p_bounce_last_dst_ < static_cast<int>(p2p_events_.size()) &&
      p2p_events_[static_cast<size_t>(p2p_bounce_last_dst_)]) {
    VX_CUDA_CHECK(cudaStreamWaitEvent(src_stream, p2p_events_[static_cast<size_t>(p2p_bounce_last_dst_)], 0));
  }
  VX_CUDA_CHECK(cudaMemcpyAsync(h_p2p_bounce_, src_ptr, bytes, cudaMemcpyDeviceToHost, src_stream));
  VX_CUDA_CHECK(cudaEventRecord(p2p_events_[static_cast<size_t>(src_dev)], src_stream));

  VX_CUDA_CHECK(cudaSetDevice(dst_id));
  VX_CUDA_CHECK(cudaStreamWaitEvent(dst_stream, p2p_events_[static_cast<size_t>(src_dev)], 0));
  VX_CUDA_CHECK(cudaMemcpyAsync(dst_ptr, h_p2p_bounce_, bytes, cudaMemcpyHostToDevice, dst_stream));
  VX_CUDA_CHECK(cudaEventRecord(p2p_events_[static_cast<size_t>(dst_dev)], dst_stream));
  p2p_bounce_last_dst_ = dst_dev;
}

void GenericModelCuda::embed_single_token_normed(int32_t token_id, void* d_out_1xH,
                                                 bool is_bf16, cudaStream_t stream) {
  const int H = std::max(1, hidden_size_);
  const DType dt = is_bf16 ? DType::BF16 : DType::F16;
  const int tid = vocab_size_ > 0 ? (((token_id % vocab_size_) + vocab_size_) % vocab_size_) : 0;
  if (embed_q_.weight.data && vocab_size_ > 0) {
    kernels::launch_quant_embed_lookup(embed_q_.weight.data, embed_q_.scales.data,
                                       embed_q_.biases.data, tid, d_out_1xH, H,
                                       embed_q_.q.bits, embed_q_.q.group_size, is_bf16, stream);
  } else if (embed_tokens_.data && vocab_size_ > 0) {
    const uint8_t* src = static_cast<const uint8_t*>(embed_tokens_.data) +
                         static_cast<size_t>(tid) * static_cast<size_t>(H) * 2;
    VX_CUDA_CHECK(cudaMemcpyAsync(d_out_1xH, src, static_cast<size_t>(H) * 2,
                                  cudaMemcpyDeviceToDevice, stream));
  } else {
    VX_CUDA_CHECK(cudaMemsetAsync(d_out_1xH, 0, static_cast<size_t>(H) * 2, stream));
  }
  if (embed_norm_.data) {
    TensorView tv_e{d_out_1xH, dt, {1, H}, 0};
    rms_norm(tv_e, embed_norm_, rms_eps_, tv_e);
  }
}

void GenericModelCuda::lm_head_single_gpu(const void* d_hidden_1xH,
                                          bool is_bf16, cudaStream_t stream) {
  const int H = std::max(1, hidden_size_);
  const DType dt = is_bf16 ? DType::BF16 : DType::F16;
  TensorView tv_in{const_cast<void*>(d_hidden_1xH), dt, {1, H}, 0};
  TensorView tv_logits{d_logits_bufs_[0], dt, {1, std::max(1, vocab_size_)}, 0};
  if (!tie_word_embeddings_ && lm_head_.weight.data) {
    qlinear(tv_in, lm_head_, tv_logits);
  } else if (embed_q_.weight.data && vocab_size_ > 0) {
    qlinear(tv_in, embed_q_, tv_logits);
  } else if (embed_tokens_.data && vocab_size_ > 0) {
    QLinearView tied_head;
    tied_head.weight = embed_tokens_;
    tied_head.in_features = H;
    tied_head.out_features = vocab_size_;
    tied_head.q.quantized = false;
    qlinear(tv_in, tied_head, tv_logits);
  }
  if (final_logit_softcap_ > 0.0f || (unpadded_vocab_size_ > 0 && unpadded_vocab_size_ < vocab_size_)) {
    kernels::launch_logit_softcap_and_mask(d_logits_bufs_[0], vocab_size_, unpadded_vocab_size_,
                                           final_logit_softcap_, is_bf16, stream);
  }
}

std::pair<int32_t, float> GenericModelCuda::lm_head_single_argmax_prob(
    const void* d_hidden_1xH, bool is_bf16, cudaStream_t stream) {
  if (vocab_size_ <= 0) return {0, 1.0f};
  lm_head_single_gpu(d_hidden_1xH, is_bf16, stream);
  auto& scr0 = dev_scratch_[0];
  int* d_idx = static_cast<int*>(scr0.ensure(scr0.d_argmax, scr0.argmax_bytes, sizeof(int)));
  float* d_prob = static_cast<float*>(scr0.ensure(scr0.d_argmax_prob, scr0.argmax_prob_bytes, sizeof(float)));
  kernels::launch_argmax_16(d_logits_bufs_[0], vocab_size_, d_idx, is_bf16, stream, d_prob);
  int32_t idx = 0;
  float prob = 1.0f;
  VX_CUDA_CHECK(cudaMemcpyAsync(&idx, d_idx, sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
  VX_CUDA_CHECK(cudaMemcpyAsync(&prob, d_prob, sizeof(float), cudaMemcpyDeviceToHost, stream));
  VX_CUDA_CHECK(cudaStreamSynchronize(stream));
  return {idx, prob};
}

void GenericModelCuda::lm_head_single_logits(const void* d_hidden_1xH,
                                             std::vector<float>& logits_f32,
                                             bool is_bf16, cudaStream_t stream) {
  lm_head_single_gpu(d_hidden_1xH, is_bf16, stream);
  VX_CUDA_CHECK(cudaStreamSynchronize(stream));
  if (vocab_size_ > 0) {
    std::vector<uint16_t> raw(static_cast<size_t>(vocab_size_));
    VX_CUDA_CHECK(cudaMemcpy(raw.data(), d_logits_bufs_[0],
                             raw.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
    logits_f32.resize(static_cast<size_t>(vocab_size_));
    for (int i = 0; i < vocab_size_; ++i) {
      logits_f32[static_cast<size_t>(i)] =
          is_bf16 ? bf16_to_f32_host(raw[static_cast<size_t>(i)])
                  : fp16_to_f32_host(raw[static_cast<size_t>(i)]);
    }
  }
}

void GenericModelCuda::apply_loop_msg_cuda(const void* d_x, const void* d_prev_sn, int num_prev,
                                           const LoopGateCuda& lg, int target_idx, void* d_out,
                                           int seq_len, int dev_idx, bool is_bf16,
                                           cudaStream_t stream) {
  const int H = hidden_size_;
  const int R = loop_gate_rank_;
  const DType dt = is_bf16 ? DType::BF16 : DType::F16;
  const size_t sh_bytes = static_cast<size_t>(seq_len * H) * 2;
  const size_t sr_bytes = static_cast<size_t>(seq_len * R) * 2;

  auto& scr = dev_scratch_[static_cast<size_t>(dev_idx)];
  void* d_msg = scr.ensure(scr.d_lm_msg, scr.lm_msg_bytes, sh_bytes);
  void* d_mrms = scr.ensure(scr.d_lm_mrms, scr.lm_mrms_bytes, sh_bytes);
  void* d_xrms = scr.ensure(scr.d_lm_xrms, scr.lm_xrms_bytes, sh_bytes);
  void* d_h0 = scr.ensure(scr.d_lm_h0, scr.lm_h0_bytes, sr_bytes);
  void* d_h1 = scr.ensure(scr.d_lm_h1, scr.lm_h1_bytes, sr_bytes);
  void* d_gf = scr.ensure(scr.d_lm_gf, scr.lm_gf_bytes, sh_bytes * 2);

  const float* mq = static_cast<const float*>(lg.msg_query_f32.data) +
                    static_cast<size_t>(target_idx) * H;
  kernels::launch_attn_res_mix(d_prev_sn, num_prev, nullptr, mq, d_msg,
                               seq_len, H, is_bf16, stream);
  kernels::launch_rms_norm_no_gamma(d_msg, d_mrms, seq_len, H, rms_eps_, is_bf16, stream);
  kernels::launch_rms_norm_no_gamma(d_x, d_xrms, seq_len, H, rms_eps_, is_bf16, stream);

  TensorView tv_xrms{d_xrms, dt, {seq_len, H}, dev_idx};
  TensorView tv_mrms{d_mrms, dt, {seq_len, H}, dev_idx};
  TensorView tv_h0{d_h0, dt, {seq_len, R}, dev_idx};
  TensorView tv_h1{d_h1, dt, {seq_len, R}, dev_idx};
  TensorView tv_gf{d_gf, dt, {seq_len, 2 * H}, dev_idx};

  qlinear(tv_xrms, lg.w0[target_idx], tv_h0);
  qlinear(tv_mrms, lg.w1[target_idx], tv_h1);
  kernels::launch_add_residual(d_h0, d_h1, seq_len * R, is_bf16, stream);
  qlinear(tv_h0, lg.wgf[target_idx], tv_gf);
  kernels::launch_loop_gate_blend(d_x, d_msg, d_gf, d_out, seq_len, H, is_bf16, stream);
}

void GenericModelCuda::forward_inkling_mixer(int layer_idx, int visit_idx, CudaSessionState& st,
                                             const void* d_xq, const void* d_xk, const void* d_xv,
                                             void* d_out, int seq_len, bool is_bf16,
                                             cudaStream_t stream,
                                             VisitConvVerifyRec* conv_rec) {
  const auto& ld = layers_[static_cast<size_t>(layer_idx)];
  const int dev_idx = ld.device_idx;
  const int dev_id = ctx_.device(dev_idx).caps.device_id;
  const DType dt = is_bf16 ? DType::BF16 : DType::F16;
  const int H = hidden_size_;
  const int nqh = ld.attn_params.num_q_heads;
  const int nkvh = ld.attn_params.num_kv_heads;
  const int hd = ld.attn_params.head_dim;
  const int dq = nqh * hd;
  const int dk = nkvh * hd;
  const int dr = nqh * ld.d_rel;
  const int dg = dq;

  auto& scr = dev_scratch_[static_cast<size_t>(dev_idx)];
  void* d_q = scr.ensure(scr.d_mx_q, scr.mx_q_bytes, static_cast<size_t>(seq_len * dq) * 2);
  void* d_k = scr.ensure(scr.d_mx_k, scr.mx_k_bytes, static_cast<size_t>(seq_len * dk) * 2);
  void* d_v = scr.ensure(scr.d_mx_v, scr.mx_v_bytes, static_cast<size_t>(seq_len * dk) * 2);
  void* d_r = scr.ensure(scr.d_mx_r, scr.mx_r_bytes, static_cast<size_t>(seq_len * dr) * 2);
  void* d_gate = scr.ensure(scr.d_mx_gate, scr.mx_gate_bytes, static_cast<size_t>(seq_len * dg) * 2);
  void* d_sink = scr.ensure(scr.d_mx_sink, scr.mx_sink_bytes, static_cast<size_t>(seq_len * nqh) * 2);
  void* d_k_conv_out = scr.ensure(scr.d_mx_k_conv, scr.mx_k_conv_bytes, static_cast<size_t>(seq_len * dk) * 2);
  void* d_v_conv_out = scr.ensure(scr.d_mx_v_conv, scr.mx_v_conv_bytes, static_cast<size_t>(seq_len * dk) * 2);

  auto& vc = *st.visit_convs[static_cast<size_t>(visit_idx)];
  const size_t dk_row_bytes = static_cast<size_t>(dk) * 2;
  if (conv_rec) {
    conv_rec->device_id = dev_id;
    conv_rec->kv_row_bytes = dk_row_bytes;
  }

  if (ld.mixer_type == "attn.inkling2_local") {
    const int total_cols = static_cast<int>(ld.in_proj.out_features);
    void* d_pq = scr.ensure(scr.d_mx_pq, scr.mx_pq_bytes, static_cast<size_t>(seq_len * total_cols) * 2);
    TensorView tv_xq{const_cast<void*>(d_xq), dt, {seq_len, H}, dev_idx};
    TensorView tv_pq{d_pq, dt, {seq_len, total_cols}, dev_idx};
    qlinear(tv_xq, ld.in_proj, tv_pq);
    kernels::launch_extract_slice_2d(d_pq, d_q, seq_len, total_cols, 0, dq, is_bf16, stream);
    kernels::launch_extract_slice_2d(d_pq, d_r, seq_len, total_cols, dq + 2 * dk, dr, is_bf16, stream);
    kernels::launch_extract_slice_2d(d_pq, d_gate, seq_len, total_cols, dq + 2 * dk + dr, dg, is_bf16, stream);
    kernels::launch_extract_slice_2d(d_pq, d_sink, seq_len, total_cols, dq + 2 * dk + dr + dg, nqh, is_bf16, stream);

    if (d_xk == d_xq && d_xv == d_xq) {
      kernels::launch_extract_slice_2d(d_pq, d_k, seq_len, total_cols, dq, dk, is_bf16, stream);
      kernels::launch_extract_slice_2d(d_pq, d_v, seq_len, total_cols, dq + dk, dk, is_bf16, stream);
    } else {
      void* d_pk = scr.ensure(scr.d_mx_pk, scr.mx_pk_bytes, static_cast<size_t>(seq_len * total_cols) * 2);
      void* d_pv = scr.ensure(scr.d_mx_pv, scr.mx_pv_bytes, static_cast<size_t>(seq_len * total_cols) * 2);
      TensorView tv_xk{const_cast<void*>(d_xk), dt, {seq_len, H}, dev_idx};
      TensorView tv_xv{const_cast<void*>(d_xv), dt, {seq_len, H}, dev_idx};
      TensorView tv_pk{d_pk, dt, {seq_len, total_cols}, dev_idx};
      TensorView tv_pv{d_pv, dt, {seq_len, total_cols}, dev_idx};
      qlinear(tv_xk, ld.in_proj, tv_pk);
      qlinear(tv_xv, ld.in_proj, tv_pv);
      kernels::launch_extract_slice_2d(d_pk, d_k, seq_len, total_cols, dq, dk, is_bf16, stream);
      kernels::launch_extract_slice_2d(d_pv, d_v, seq_len, total_cols, dq + dk, dk, is_bf16, stream);
    }

    if (ld.k_conv.data && vc.d_k_conv) {
      if (conv_rec) record_conv_history(conv_rec->k_hist, vc.d_k_conv, d_k, seq_len, dk_row_bytes, stream);
      kernels::launch_short_conv4(d_k, ld.k_conv.data, nullptr, vc.d_k_conv,
                                  d_k_conv_out, seq_len, dk, is_bf16, stream);
      VX_CUDA_CHECK(cudaMemcpyAsync(d_k, d_k_conv_out, static_cast<size_t>(seq_len * dk) * 2,
                                    cudaMemcpyDeviceToDevice, stream));
    }
    if (ld.v_conv.data && vc.d_v_conv) {
      if (conv_rec) record_conv_history(conv_rec->v_hist, vc.d_v_conv, d_v, seq_len, dk_row_bytes, stream);
      kernels::launch_short_conv4(d_v, ld.v_conv.data, nullptr, vc.d_v_conv,
                                  d_v_conv_out, seq_len, dk, is_bf16, stream);
      VX_CUDA_CHECK(cudaMemcpyAsync(d_v, d_v_conv_out, static_cast<size_t>(seq_len * dk) * 2,
                                    cudaMemcpyDeviceToDevice, stream));
    }
  } else {
    const int q_cols = static_cast<int>(ld.q_proj.out_features);
    const int k_cols = static_cast<int>(ld.k_proj.out_features);
    const int v_cols = static_cast<int>(ld.v_proj.out_features);
    void* d_qp = scr.ensure(scr.d_mx_pq, scr.mx_pq_bytes, static_cast<size_t>(seq_len * q_cols) * 2);
    void* d_kp = scr.ensure(scr.d_mx_pk, scr.mx_pk_bytes, static_cast<size_t>(seq_len * k_cols) * 2);
    void* d_vp = scr.ensure(scr.d_mx_pv, scr.mx_pv_bytes, static_cast<size_t>(seq_len * v_cols) * 2);

    TensorView tv_xq{const_cast<void*>(d_xq), dt, {seq_len, H}, dev_idx};
    TensorView tv_xk{const_cast<void*>(d_xk), dt, {seq_len, H}, dev_idx};
    TensorView tv_xv{const_cast<void*>(d_xv), dt, {seq_len, H}, dev_idx};
    TensorView tv_qp{d_qp, dt, {seq_len, q_cols}, dev_idx};
    TensorView tv_kp{d_kp, dt, {seq_len, k_cols}, dev_idx};
    TensorView tv_vp{d_vp, dt, {seq_len, v_cols}, dev_idx};
    qlinear(tv_xq, ld.q_proj, tv_qp);
    qlinear(tv_xk, ld.k_proj, tv_kp);
    qlinear(tv_xv, ld.v_proj, tv_vp);

    kernels::launch_extract_slice_2d(d_qp, d_q, seq_len, q_cols, 0, dq, is_bf16, stream);
    kernels::launch_extract_slice_2d(d_qp, d_r, seq_len, q_cols, dq, dr, is_bf16, stream);
    kernels::launch_extract_slice_2d(d_qp, d_gate, seq_len, q_cols, dq + dr, dg, is_bf16, stream);
    kernels::launch_extract_slice_2d(d_qp, d_sink, seq_len, q_cols, dq + dr + dg, nqh, is_bf16, stream);
    kernels::launch_extract_slice_2d(d_kp, d_k, seq_len, k_cols, 0, dk, is_bf16, stream);
    kernels::launch_extract_slice_2d(d_vp, d_v, seq_len, v_cols, 0, dk, is_bf16, stream);

    const void* kdyn_ptr = nullptr;
    const void* vdyn_ptr = nullptr;
    if (k_cols > dk) {
      void* d_kdyn = scr.ensure(scr.d_mx_kdyn, scr.mx_kdyn_bytes, static_cast<size_t>(seq_len * (k_cols - dk)) * 2);
      kernels::launch_extract_slice_2d(d_kp, d_kdyn, seq_len, k_cols, dk, k_cols - dk, is_bf16, stream);
      kdyn_ptr = d_kdyn;
    }
    if (v_cols > dk) {
      void* d_vdyn = scr.ensure(scr.d_mx_vdyn, scr.mx_vdyn_bytes, static_cast<size_t>(seq_len * (v_cols - dk)) * 2);
      kernels::launch_extract_slice_2d(d_vp, d_vdyn, seq_len, v_cols, dk, v_cols - dk, is_bf16, stream);
      vdyn_ptr = d_vdyn;
    }

    if (ld.k_static_f32.data && vc.d_k_conv) {
      if (conv_rec) record_conv_history(conv_rec->k_hist, vc.d_k_conv, d_k, seq_len, dk_row_bytes, stream);
      kernels::launch_dynamic_short_conv4(
          d_k, static_cast<const float*>(ld.k_static_f32.data), kdyn_ptr,
          vc.d_k_conv, d_k_conv_out, seq_len, nkvh, hd, is_bf16, stream);
      VX_CUDA_CHECK(cudaMemcpyAsync(d_k, d_k_conv_out, static_cast<size_t>(seq_len * dk) * 2,
                                    cudaMemcpyDeviceToDevice, stream));
    }
    if (ld.v_static_f32.data && vc.d_v_conv) {
      if (conv_rec) record_conv_history(conv_rec->v_hist, vc.d_v_conv, d_v, seq_len, dk_row_bytes, stream);
      kernels::launch_dynamic_short_conv4(
          d_v, static_cast<const float*>(ld.v_static_f32.data), vdyn_ptr,
          vc.d_v_conv, d_v_conv_out, seq_len, nkvh, hd, is_bf16, stream);
      VX_CUDA_CHECK(cudaMemcpyAsync(d_v, d_v_conv_out, static_cast<size_t>(seq_len * dk) * 2,
                                    cudaMemcpyDeviceToDevice, stream));
    }
  }

  auto& kv = *st.kv_layers[static_cast<size_t>(visit_idx)];
  const int64_t pos_end = kv.offset() + seq_len;
  float log_mult = 1.0f;
  if (ld.mixer_type == "attn.inkling2_full" && pos_end > ld.log_scaling_n_floor &&
      ld.log_scaling_alpha > 0.0f) {
    float ratio = static_cast<float>(pos_end) / static_cast<float>(ld.log_scaling_n_floor);
    log_mult = 1.0f + ld.log_scaling_alpha * std::log(ratio);
  }

  const int q_scale_heads =
      (ld.q_scale_f32.shape.size() >= 2) ? static_cast<int>(ld.q_scale_f32.shape[0]) : 1;
  const int r_scale_heads =
      (ld.r_scale_f32.shape.size() >= 2) ? static_cast<int>(ld.r_scale_f32.shape[0]) : 1;
  kernels::launch_scale_l2_clip(d_q, static_cast<const float*>(ld.q_scale_f32.data), d_q,
                                seq_len * nqh, hd, ld.qk_l2_clip, rms_eps_, log_mult, is_bf16, stream,
                                q_scale_heads);
  kernels::launch_scale_l2_clip(d_k, nullptr, d_k,
                                seq_len * nkvh, hd, ld.qk_l2_clip, rms_eps_, 1.0f, is_bf16, stream);
  if (ld.use_value_norm_no_gamma) {
    kernels::launch_rms_norm_no_gamma(d_v, d_v, seq_len * nkvh, hd, rms_eps_, is_bf16, stream);
  }
  kernels::launch_scale_l2_clip(d_r, static_cast<const float*>(ld.r_scale_f32.data), d_r,
                                seq_len * nqh, ld.d_rel, ld.rel_l2_clip, rms_eps_, 1.0f, is_bf16, stream,
                                r_scale_heads);

  kv.append_kv(d_k, d_v, seq_len, is_bf16, stream);
  const int kv_len = static_cast<int>(kv.offset());

  const int eff_e = std::min(ld.rel_extent, kv_len);
  void* d_rel_logits_f32 = scr.ensure(
      scr.d_mx_rel_logits, scr.mx_rel_logits_bytes,
      static_cast<size_t>(nqh * seq_len * std::max(1, eff_e)) * sizeof(float));
  void* d_sink_f32 = scr.ensure(
      scr.d_mx_sink_f32, scr.mx_sink_f32_bytes,
      static_cast<size_t>(nqh * seq_len) * sizeof(float));
  void* d_attn = scr.ensure(
      scr.d_mx_attn, scr.mx_attn_bytes,
      static_cast<size_t>(seq_len * dq) * 2);

  if (ld.rel_proj_f32.data && eff_e > 0) {
    kernels::launch_rel_proj_matmul(d_r, static_cast<const float*>(ld.rel_proj_f32.data),
                                    static_cast<float*>(d_rel_logits_f32),
                                    seq_len, nqh, ld.d_rel, eff_e, ld.rel_extent, is_bf16, stream);
  }
  kernels::launch_transpose_sink_to_f32(d_sink, static_cast<float*>(d_sink_f32),
                                        seq_len, nqh, is_bf16, stream);

  if (kv.pages().size() == 1) {
    kernels::launch_rel_sink_attn(d_q, kv.pages()[0].d_k, kv.pages()[0].d_v,
                                  ld.rel_proj_f32.data ? d_rel_logits_f32 : nullptr,
                                  d_sink_f32, d_attn,
                                  nqh, nkvh, hd, seq_len, kv_len, eff_e,
                                  ld.attn_params.scale, is_bf16, stream,
                                  ld.attn_params.sliding_window);
  } else {
    const void* const* d_kp_tbl = nullptr;
    const void* const* d_vp_tbl = nullptr;
    kv.get_device_page_ptrs(stream, &d_kp_tbl, &d_vp_tbl);
    kernels::launch_rel_sink_attn_paged(
        d_q, d_kp_tbl, d_vp_tbl,
        kv.policy().page_tokens,
        ld.rel_proj_f32.data ? d_rel_logits_f32 : nullptr,
        d_sink_f32, d_attn,
        nqh, nkvh, hd, seq_len, kv_len, eff_e,
        ld.attn_params.scale, is_bf16, stream,
        ld.attn_params.sliding_window);
  }

  kernels::launch_gate_mul_sigmoid(d_attn, d_gate, d_attn, seq_len * dq, is_bf16, stream);

  TensorView tv_attn{d_attn, dt, {seq_len, dq}, dev_idx};
  TensorView tv_out{d_out, dt, {seq_len, H}, dev_idx};
  qlinear(tv_attn, ld.o_proj, tv_out);
}

void GenericModelCuda::forward_inkling_tokens(
    CudaSessionState& st, const uint32_t* tokens, int n,
    bool return_all_logits, std::vector<std::vector<float>>* all_logits_out,
    bool commit_dspark_now, CapturedTargetFeats* captured_feats_out,
    std::vector<VisitConvVerifyRec>* conv_verify_rec,
    std::vector<int32_t>* all_argmax_out) {
  if (n <= 0) return;
  const bool is_bf16 = (ctx_.device(0).caps.preferred_precision == ComputePrecision::BF16);
  const DType dt = is_bf16 ? DType::BF16 : DType::F16;
  const int H = std::max(1, hidden_size_);
  const size_t one_h = static_cast<size_t>(H) * 2;
  const size_t sh_bytes = static_cast<size_t>(n) * one_h;
  const int max_banks = 32;

  const bool need_dspark_feats =
      dspark_enabled_ && dspark_.weights_loaded() && (commit_dspark_now || captured_feats_out != nullptr);
  CapturedTargetFeats local_feats;
  CapturedTargetFeats* active_feats = captured_feats_out ? captured_feats_out : (need_dspark_feats ? &local_feats : nullptr);
  const auto& target_ids = dspark_.config().target_layer_ids;
  if (active_feats && !target_ids.empty()) {
    active_feats->device_id = ctx_.device(0).caps.device_id;
    active_feats->seq_len = n;
    active_feats->d_feats.assign(target_ids.size(), nullptr);
    VX_CUDA_CHECK(cudaSetDevice(active_feats->device_id));
    for (size_t ti = 0; ti < target_ids.size(); ++ti) {
      VX_CUDA_CHECK(cudaMalloc(&active_feats->d_feats[ti], sh_bytes));
    }
  }
  if (conv_verify_rec) {
    conv_verify_rec->assign(visit_layer_.size(), VisitConvVerifyRec{});
  }

  int cur_dev = 0;
  int cur_dev_id = ctx_.device(0).caps.device_id;
  VX_CUDA_CHECK(cudaSetDevice(cur_dev_id));
  auto cur_stream = [&]() { return ctx_.device(cur_dev).compute_stream; };
  auto cur_scr = [&]() -> DeviceScratch& { return dev_scratch_[static_cast<size_t>(cur_dev)]; };

  void* emb_ptr = cur_scr().ensure(cur_scr().d_tok_emb, cur_scr().tok_emb_bytes, sh_bytes);
  if (embed_q_.weight.data && vocab_size_ > 0) {
    for (int t = 0; t < n; ++t) {
      int tid = static_cast<int>(tokens[t]) % vocab_size_;
      uint8_t* dst = static_cast<uint8_t*>(emb_ptr) + static_cast<size_t>(t) * one_h;
      kernels::launch_quant_embed_lookup(embed_q_.weight.data, embed_q_.scales.data,
                                         embed_q_.biases.data, tid, dst, H,
                                         embed_q_.q.bits, embed_q_.q.group_size,
                                         is_bf16, cur_stream());
    }
  } else if (embed_tokens_.data && vocab_size_ > 0) {
    for (int t = 0; t < n; ++t) {
      int tid = static_cast<int>(tokens[t]) % vocab_size_;
      const uint8_t* src = static_cast<const uint8_t*>(embed_tokens_.data) +
                           static_cast<size_t>(tid) * one_h;
      uint8_t* dst = static_cast<uint8_t*>(emb_ptr) + static_cast<size_t>(t) * one_h;
      VX_CUDA_CHECK(cudaMemcpyAsync(dst, src, one_h, cudaMemcpyDeviceToDevice, cur_stream()));
    }
  } else {
    VX_CUDA_CHECK(cudaMemsetAsync(emb_ptr, 0, sh_bytes, cur_stream()));
  }
  if (embed_norm_.data) {
    TensorView tv_e{emb_ptr, dt, {n, H}, 0};
    rms_norm(tv_e, embed_norm_, rms_eps_, tv_e);
  }

  void* banks_ptr = cur_scr().ensure(cur_scr().d_tok_banks, cur_scr().tok_banks_bytes,
                                     static_cast<size_t>(max_banks) * sh_bytes);
  int num_banks = 1;
  kernels::launch_rms_norm_no_gamma(emb_ptr, banks_ptr, n, H, rms_eps_, is_bf16, cur_stream());

  void* partial_ptr = cur_scr().ensure(cur_scr().d_tok_partial, cur_scr().tok_partial_bytes, sh_bytes);
  bool has_partial = false;

  void* prelude_banks_ptr = nullptr;
  int prelude_num_banks = 0;
  void* prev_sn_ptr = nullptr;
  int prev_sn_count = 0;

  const bool do_prof = profile_ && (n >= 200 || (n == 1 && ++profile_decode_count_ == 10));
  double p_pre_ms = 0.0, p_mixer_ms = 0.0, p_post_ms = 0.0, p_moe_ms = 0.0, p_tail_ms = 0.0;
  auto prof_tick = [&](cudaStream_t strm) {
    if (do_prof) VX_CUDA_CHECK(cudaStreamSynchronize(strm));
    return std::chrono::steady_clock::now();
  };
  auto prof_add = [&](double& dst, cudaStream_t strm, std::chrono::steady_clock::time_point t0) {
    if (!do_prof) return;
    VX_CUDA_CHECK(cudaStreamSynchronize(strm));
    dst += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  };

  auto migrate_state_to = [&](int next_dev) {
    if (next_dev == cur_dev) return;
    int next_id = ctx_.device(next_dev).caps.device_id;
    auto& nscr = dev_scratch_[static_cast<size_t>(next_dev)];
    void* nb = nscr.ensure(nscr.d_tok_banks, nscr.tok_banks_bytes,
                           static_cast<size_t>(max_banks) * sh_bytes);
    copy_between_devices(cur_dev, banks_ptr, next_dev, nb,
                         static_cast<size_t>(num_banks) * sh_bytes);
    banks_ptr = nb;

    void* np = nscr.ensure(nscr.d_tok_partial, nscr.tok_partial_bytes, sh_bytes);
    if (has_partial) copy_between_devices(cur_dev, partial_ptr, next_dev, np, sh_bytes);
    partial_ptr = np;

    if (prelude_banks_ptr && prelude_num_banks > 0) {
      void* npre = nscr.ensure(nscr.d_tok_prelude_banks, nscr.tok_prelude_banks_bytes,
                               static_cast<size_t>(prelude_num_banks) * sh_bytes);
      copy_between_devices(cur_dev, prelude_banks_ptr, next_dev, npre,
                           static_cast<size_t>(prelude_num_banks) * sh_bytes);
      prelude_banks_ptr = npre;
    }
    if (prev_sn_ptr && prev_sn_count > 0) {
      void* nprev = nscr.ensure(nscr.d_tok_prev_sn, nscr.tok_prev_sn_bytes,
                                static_cast<size_t>(prev_sn_count) * sh_bytes);
      copy_between_devices(cur_dev, prev_sn_ptr, next_dev, nprev,
                           static_cast<size_t>(prev_sn_count) * sh_bytes);
      prev_sn_ptr = nprev;
    }
    cur_dev = next_dev;
    cur_dev_id = next_id;
    VX_CUDA_CHECK(cudaSetDevice(cur_dev_id));
  };

  auto capture_feature_at = [&](int visit_id, const void* d_src_cur_dev) {
    if (!active_feats || target_ids.empty() || !d_src_cur_dev) return;
    for (size_t ti = 0; ti < target_ids.size(); ++ti) {
      if (target_ids[ti] == visit_id && active_feats->d_feats[ti]) {
        if (cur_dev == 0) {
          VX_CUDA_CHECK(cudaMemcpyAsync(active_feats->d_feats[ti], d_src_cur_dev, sh_bytes,
                                        cudaMemcpyDeviceToDevice, cur_stream()));
        } else {
          copy_between_devices(cur_dev, d_src_cur_dev, 0, active_feats->d_feats[ti], sh_bytes);
          VX_CUDA_CHECK(cudaSetDevice(cur_dev_id));
        }
      }
    }
  };

  for (size_t v = 0; v < visit_layer_.size(); ++v) {
    const int l = visit_layer_[v];
    const int pass = visit_pass_[v];
    const auto& ld = layers_[static_cast<size_t>(l)];
    migrate_state_to(ld.device_idx);
    cudaStream_t stream = cur_stream();
    auto& scr = cur_scr();

    if (looped_ && l == loop_core_start_ && pass > 0 && prelude_banks_ptr) {
      if (num_banks > prelude_num_banks) {
        prev_sn_count = num_banks - prelude_num_banks;
        prev_sn_ptr = scr.ensure(scr.d_tok_prev_sn, scr.tok_prev_sn_bytes,
                                 static_cast<size_t>(prev_sn_count) * sh_bytes);
        const uint8_t* src = static_cast<const uint8_t*>(banks_ptr) +
                             static_cast<size_t>(prelude_num_banks) * sh_bytes;
        VX_CUDA_CHECK(cudaMemcpyAsync(prev_sn_ptr, src,
                                      static_cast<size_t>(prev_sn_count) * sh_bytes,
                                      cudaMemcpyDeviceToDevice, stream));
      } else {
        prev_sn_ptr = nullptr;
        prev_sn_count = 0;
      }
      VX_CUDA_CHECK(cudaMemcpyAsync(banks_ptr, prelude_banks_ptr,
                                    static_cast<size_t>(prelude_num_banks) * sh_bytes,
                                    cudaMemcpyDeviceToDevice, stream));
      num_banks = prelude_num_banks;
      has_partial = false;
    }

    // Capture target feature at visit v (before executing visit v) if in target_layer_ids
    if (active_feats) {
      const void* feat_src = has_partial
                                 ? partial_ptr
                                 : (static_cast<const uint8_t*>(banks_ptr) +
                                    static_cast<size_t>(num_banks - 1) * sh_bytes);
      capture_feature_at(static_cast<int>(v), feat_src);
    }

    void* d_pnorm = scr.ensure(scr.d_tok_pnorm, scr.tok_pnorm_bytes, sh_bytes);
    const void* pnorm_ptr = nullptr;
    if (has_partial) {
      kernels::launch_rms_norm_no_gamma(partial_ptr, d_pnorm, n, H, rms_eps_, is_bf16, stream);
      pnorm_ptr = d_pnorm;
    }

    const bool has_msg = (pass > 0 && ld.loop_gate.present && prev_sn_ptr && prev_sn_count > 0);
    const bool three_q = (ld.attn_res_q_f32.data && ld.attn_res_q_f32.shape.size() == 2 &&
                          ld.attn_res_q_f32.shape[0] == 3);

    void* d_xq = scr.ensure(scr.d_tok_xq, scr.tok_xq_bytes, sh_bytes);
    void* d_xk = scr.ensure(scr.d_tok_xk, scr.tok_xk_bytes, sh_bytes);
    void* d_xv = scr.ensure(scr.d_tok_xv, scr.tok_xv_bytes, sh_bytes);
    void* d_attn_out = scr.ensure(scr.d_tok_attn_out, scr.tok_attn_out_bytes, sh_bytes);
    VisitConvVerifyRec* vrec = conv_verify_rec ? &(*conv_verify_rec)[v] : nullptr;
    if (vrec) {
      vrec->device_id = cur_dev_id;
      vrec->res_row_bytes = one_h;
    }

    auto norm_with = [&](void* buf, const TensorView& specific_norm) {
      const TensorView& nw = specific_norm.data ? specific_norm : ld.input_norm;
      if (nw.data) {
        TensorView tv{buf, dt, {n, H}, cur_dev};
        rms_norm(tv, nw, rms_eps_, tv);
      } else {
        kernels::launch_rms_norm_no_gamma(buf, buf, n, H, rms_eps_, is_bf16, stream);
      }
    };

    if (three_q) {
      auto tp_pre3 = prof_tick(stream);
      const float* q3 = static_cast<const float*>(ld.attn_res_q_f32.data);
      kernels::launch_attn_res_mix(banks_ptr, num_banks, pnorm_ptr, q3 + 0 * H, d_xq, n, H, is_bf16, stream);
      kernels::launch_attn_res_mix(banks_ptr, num_banks, pnorm_ptr, q3 + 1 * H, d_xk, n, H, is_bf16, stream);
      kernels::launch_attn_res_mix(banks_ptr, num_banks, pnorm_ptr, q3 + 2 * H, d_xv, n, H, is_bf16, stream);
      if (has_msg) {
        void* tmp_q = scr.ensure(scr.d_tok_tmp_q, scr.tok_tmp_q_bytes, sh_bytes);
        void* tmp_k = scr.ensure(scr.d_tok_tmp_k, scr.tok_tmp_k_bytes, sh_bytes);
        void* tmp_v = scr.ensure(scr.d_tok_tmp_v, scr.tok_tmp_v_bytes, sh_bytes);
        apply_loop_msg_cuda(d_xq, prev_sn_ptr, prev_sn_count, ld.loop_gate, 0, tmp_q, n, cur_dev, is_bf16, stream);
        apply_loop_msg_cuda(d_xk, prev_sn_ptr, prev_sn_count, ld.loop_gate, 1, tmp_k, n, cur_dev, is_bf16, stream);
        apply_loop_msg_cuda(d_xv, prev_sn_ptr, prev_sn_count, ld.loop_gate, 2, tmp_v, n, cur_dev, is_bf16, stream);
        VX_CUDA_CHECK(cudaMemcpyAsync(d_xq, tmp_q, sh_bytes, cudaMemcpyDeviceToDevice, stream));
        VX_CUDA_CHECK(cudaMemcpyAsync(d_xk, tmp_k, sh_bytes, cudaMemcpyDeviceToDevice, stream));
        VX_CUDA_CHECK(cudaMemcpyAsync(d_xv, tmp_v, sh_bytes, cudaMemcpyDeviceToDevice, stream));
      }
      norm_with(d_xq, ld.q_in_norm);
      norm_with(d_xk, ld.k_in_norm);
      norm_with(d_xv, ld.v_in_norm);
      prof_add(p_pre_ms, stream, tp_pre3);
      auto tp_mx3 = prof_tick(stream);
      forward_inkling_mixer(l, static_cast<int>(v), st, d_xq, d_xk, d_xv,
                            d_attn_out, n, is_bf16, stream, vrec);
      prof_add(p_mixer_ms, stream, tp_mx3);
    } else {
      auto tp_pre = prof_tick(stream);
    if (ld.attn_res_q_f32.data) {
        kernels::launch_attn_res_mix(banks_ptr, num_banks, pnorm_ptr,
                                     static_cast<const float*>(ld.attn_res_q_f32.data),
                                     d_xq, n, H, is_bf16, stream);
      } else if (has_partial) {
        VX_CUDA_CHECK(cudaMemcpyAsync(d_xq, partial_ptr, sh_bytes, cudaMemcpyDeviceToDevice, stream));
      } else {
        const uint8_t* last_b = static_cast<const uint8_t*>(banks_ptr) +
                                static_cast<size_t>(num_banks - 1) * sh_bytes;
        VX_CUDA_CHECK(cudaMemcpyAsync(d_xq, last_b, sh_bytes, cudaMemcpyDeviceToDevice, stream));
      }

      if (has_msg) {
        void* tmp_q = scr.ensure(scr.d_tok_tmp_q, scr.tok_tmp_q_bytes, sh_bytes);
        apply_loop_msg_cuda(d_xq, prev_sn_ptr, prev_sn_count, ld.loop_gate, 0, tmp_q, n, cur_dev, is_bf16, stream);
        apply_loop_msg_cuda(d_xq, prev_sn_ptr, prev_sn_count, ld.loop_gate, 1, d_xk, n, cur_dev, is_bf16, stream);
        apply_loop_msg_cuda(d_xq, prev_sn_ptr, prev_sn_count, ld.loop_gate, 2, d_xv, n, cur_dev, is_bf16, stream);
        VX_CUDA_CHECK(cudaMemcpyAsync(d_xq, tmp_q, sh_bytes, cudaMemcpyDeviceToDevice, stream));
        norm_with(d_xq, ld.q_in_norm);
        norm_with(d_xk, ld.k_in_norm);
        norm_with(d_xv, ld.v_in_norm);
        forward_inkling_mixer(l, static_cast<int>(v), st, d_xq, d_xk, d_xv,
                              d_attn_out, n, is_bf16, stream, vrec);
      } else if (ld.q_in_norm.data && ld.k_in_norm.data && ld.v_in_norm.data) {
        VX_CUDA_CHECK(cudaMemcpyAsync(d_xk, d_xq, sh_bytes, cudaMemcpyDeviceToDevice, stream));
        VX_CUDA_CHECK(cudaMemcpyAsync(d_xv, d_xq, sh_bytes, cudaMemcpyDeviceToDevice, stream));
        norm_with(d_xq, ld.q_in_norm);
        norm_with(d_xk, ld.k_in_norm);
        norm_with(d_xv, ld.v_in_norm);
        auto tp_mx = prof_tick(stream);
        prof_add(p_pre_ms, stream, tp_pre);
        forward_inkling_mixer(l, static_cast<int>(v), st, d_xq, d_xk, d_xv,
                              d_attn_out, n, is_bf16, stream, vrec);
        prof_add(p_mixer_ms, stream, tp_mx);
      } else {
        norm_with(d_xq, ld.input_norm);
        auto tp_mx = prof_tick(stream);
        prof_add(p_pre_ms, stream, tp_pre);
        forward_inkling_mixer(l, static_cast<int>(v), st, d_xq, d_xq, d_xq,
                              d_attn_out, n, is_bf16, stream, vrec);
        prof_add(p_mixer_ms, stream, tp_mx);
      }
    }

    auto tp_post = prof_tick(stream);
    if (ld.attn_sconv.data && st.visit_convs[v]->d_attn_sconv) {
      if (vrec) record_conv_history(vrec->attn_s_hist, st.visit_convs[v]->d_attn_sconv, d_attn_out, n, one_h, stream);
      void* d_sc_out = scr.ensure(scr.d_tok_sc_out, scr.tok_sc_out_bytes, sh_bytes);
      kernels::launch_short_conv4(d_attn_out, ld.attn_sconv.data, nullptr,
                                  st.visit_convs[v]->d_attn_sconv, d_sc_out,
                                  n, H, is_bf16, stream);
      VX_CUDA_CHECK(cudaMemcpyAsync(d_attn_out, d_sc_out, sh_bytes, cudaMemcpyDeviceToDevice, stream));
    }

    if (has_partial) {
      kernels::launch_add_residual(partial_ptr, d_attn_out, n * H, is_bf16, stream);
    } else {
      VX_CUDA_CHECK(cudaMemcpyAsync(partial_ptr, d_attn_out, sh_bytes, cudaMemcpyDeviceToDevice, stream));
      has_partial = true;
    }

    void* d_mlp_in = scr.ensure(scr.d_tok_mlp_in, scr.tok_mlp_in_bytes, sh_bytes);
    if (ld.mlp_res_q_f32.data) {
      kernels::launch_rms_norm_no_gamma(partial_ptr, d_pnorm, n, H, rms_eps_, is_bf16, stream);
      kernels::launch_attn_res_mix(banks_ptr, num_banks, d_pnorm,
                                   static_cast<const float*>(ld.mlp_res_q_f32.data),
                                   d_mlp_in, n, H, is_bf16, stream);
    } else {
      VX_CUDA_CHECK(cudaMemcpyAsync(d_mlp_in, partial_ptr, sh_bytes, cudaMemcpyDeviceToDevice, stream));
    }
    if (has_msg) {
      void* tmp_m = scr.ensure(scr.d_tok_tmp_q, scr.tok_tmp_q_bytes, sh_bytes);
      apply_loop_msg_cuda(d_mlp_in, prev_sn_ptr, prev_sn_count, ld.loop_gate, 3,
                          tmp_m, n, cur_dev, is_bf16, stream);
      VX_CUDA_CHECK(cudaMemcpyAsync(d_mlp_in, tmp_m, sh_bytes, cudaMemcpyDeviceToDevice, stream));
    }
    if (ld.post_attn_norm.data) {
      TensorView tv_m{d_mlp_in, dt, {n, H}, cur_dev};
      rms_norm(tv_m, ld.post_attn_norm, rms_eps_, tv_m);
    }

    prof_add(p_post_ms, stream, tp_post);
    auto tp_moe = prof_tick(stream);
    void* d_mlp_out = scr.ensure(scr.d_tok_mlp_out, scr.tok_mlp_out_bytes, sh_bytes);
    if ((ld.mlp_type == "moe.inkling2_sigmoid" || ld.mlp_type == "moe.softmax_topk") &&
        ld.router.weight.data && ld.moe_cfg.num_experts > 0) {
      void* d_rlog = scr.ensure(scr.d_tok_rlog, scr.tok_rlog_bytes,
                                static_cast<size_t>(n * ld.moe_cfg.num_experts) * 2);
      TensorView tv_min{d_mlp_in, dt, {n, H}, cur_dev};
      TensorView tv_rlog{d_rlog, dt, {n, ld.moe_cfg.num_experts}, cur_dev};
      TensorView tv_mout{d_mlp_out, dt, {n, H}, cur_dev};
      qlinear(tv_min, ld.router, tv_rlog);
      moe_hybrid_forward(l, tv_min, tv_rlog, ld.moe_cfg, tv_mout);
    } else {
      VX_CUDA_CHECK(cudaMemsetAsync(d_mlp_out, 0, sh_bytes, stream));
    }
    prof_add(p_moe_ms, stream, tp_moe);

    if (ld.mlp_sconv.data && st.visit_convs[v]->d_mlp_sconv) {
      if (vrec) record_conv_history(vrec->mlp_s_hist, st.visit_convs[v]->d_mlp_sconv, d_mlp_out, n, one_h, stream);
      void* d_sc_out = scr.ensure(scr.d_tok_sc_out, scr.tok_sc_out_bytes, sh_bytes);
      kernels::launch_short_conv4(d_mlp_out, ld.mlp_sconv.data, nullptr,
                                  st.visit_convs[v]->d_mlp_sconv, d_sc_out,
                                  n, H, is_bf16, stream);
      VX_CUDA_CHECK(cudaMemcpyAsync(d_mlp_out, d_sc_out, sh_bytes, cudaMemcpyDeviceToDevice, stream));
    }

    kernels::launch_add_residual(partial_ptr, d_mlp_out, n * H, is_bf16, stream);

    const bool at_block_end = (res_block_size_ > 0 && ((l + 1) % res_block_size_ == 0));
    if (at_block_end && num_banks < max_banks) {
      uint8_t* dst = static_cast<uint8_t*>(banks_ptr) + static_cast<size_t>(num_banks) * sh_bytes;
      kernels::launch_rms_norm_no_gamma(partial_ptr, dst, n, H, rms_eps_, is_bf16, stream);
      ++num_banks;
      has_partial = false;
    }

    if (looped_ && l == loop_core_start_ - 1 && pass == 0) {
      prelude_num_banks = num_banks;
      prelude_banks_ptr = scr.ensure(scr.d_tok_prelude_banks, scr.tok_prelude_banks_bytes,
                                     static_cast<size_t>(num_banks) * sh_bytes);
      VX_CUDA_CHECK(cudaMemcpyAsync(prelude_banks_ptr, banks_ptr,
                                    static_cast<size_t>(num_banks) * sh_bytes,
                                    cudaMemcpyDeviceToDevice, stream));
    }

    graph_runners_[static_cast<size_t>(cur_dev)]->ring_doorbell(static_cast<int>(v));
  }

  // Final mix + final_norm + lm_head on device 0
  migrate_state_to(0);
  cudaStream_t s0 = ctx_.device(0).compute_stream;
  auto& scr0 = dev_scratch_[0];
  auto tp_tail = prof_tick(s0);

  const bool need_all_final = return_all_logits || (all_argmax_out != nullptr) || (active_feats != nullptr);
  if (need_all_final && n > 1) {
    void* d_final_all = scr0.ensure(scr0.d_tok_final_all, scr0.tok_final_all_bytes, sh_bytes);
    void* d_all_pnorm = scr0.ensure(scr0.d_tok_pnorm, scr0.tok_pnorm_bytes, sh_bytes);
    const void* all_pnorm_ptr = nullptr;
    if (has_partial) {
      kernels::launch_rms_norm_no_gamma(partial_ptr, d_all_pnorm, n, H, rms_eps_, is_bf16, s0);
      all_pnorm_ptr = d_all_pnorm;
    }
    if (final_res_query_f32_.data) {
      kernels::launch_attn_res_mix(banks_ptr, num_banks, all_pnorm_ptr,
                                   static_cast<const float*>(final_res_query_f32_.data),
                                   d_final_all, n, H, is_bf16, s0);
    } else if (has_partial) {
      VX_CUDA_CHECK(cudaMemcpyAsync(d_final_all, partial_ptr, sh_bytes, cudaMemcpyDeviceToDevice, s0));
    } else {
      const uint8_t* bsrc = static_cast<const uint8_t*>(banks_ptr) +
                            static_cast<size_t>(num_banks - 1) * sh_bytes;
      VX_CUDA_CHECK(cudaMemcpyAsync(d_final_all, bsrc, sh_bytes, cudaMemcpyDeviceToDevice, s0));
    }
    if (final_norm_.data) {
      TensorView tv_all{d_final_all, dt, {n, H}, 0};
      rms_norm(tv_all, final_norm_, rms_eps_, tv_all);
    }
    if (active_feats) {
      capture_feature_at(static_cast<int>(visit_layer_.size()), d_final_all);
    }
    if (all_argmax_out && !return_all_logits) {
      int* d_idx = static_cast<int*>(scr0.ensure(scr0.d_argmax, scr0.argmax_bytes,
                                                 static_cast<size_t>(n) * sizeof(int)));
      for (int t = 0; t < n; ++t) {
        const uint8_t* h_t = static_cast<const uint8_t*>(d_final_all) + static_cast<size_t>(t) * one_h;
        lm_head_single_gpu(h_t, is_bf16, s0);
        if (vocab_size_ > 0) {
          kernels::launch_argmax_16(d_logits_bufs_[0], vocab_size_, d_idx + t, is_bf16, s0);
        }
      }
      all_argmax_out->assign(static_cast<size_t>(n), 0);
      if (vocab_size_ > 0) {
        VX_CUDA_CHECK(cudaMemcpyAsync(all_argmax_out->data(), d_idx,
                                      static_cast<size_t>(n) * sizeof(int32_t),
                                      cudaMemcpyDeviceToHost, s0));
      }
      VX_CUDA_CHECK(cudaStreamSynchronize(s0));
    } else if (return_all_logits && all_logits_out) {
      all_logits_out->resize(static_cast<size_t>(n));
      for (int t = 0; t < n; ++t) {
        const uint8_t* h_t = static_cast<const uint8_t*>(d_final_all) + static_cast<size_t>(t) * one_h;
        lm_head_single_logits(h_t, (*all_logits_out)[static_cast<size_t>(t)], is_bf16, s0);
      }
      st.last_logits_f32 = all_logits_out->back();
    } else {
      const uint8_t* h_last = static_cast<const uint8_t*>(d_final_all) + static_cast<size_t>(n - 1) * one_h;
      if (collect_digests_) {
        lm_head_single_logits(h_last, st.last_logits_f32, is_bf16, s0);
      } else {
        lm_head_single_gpu(h_last, is_bf16, s0);
      }
    }
  } else {
    // Fast 1-token (or last-token-only) path with CUDA Graph capture for final_norm + lm_head + softcap
    void* d_last_banks = scr0.ensure(scr0.d_tok_last_banks, scr0.tok_last_banks_bytes,
                                     static_cast<size_t>(num_banks) * one_h);
    for (int b = 0; b < num_banks; ++b) {
      const uint8_t* src = static_cast<const uint8_t*>(banks_ptr) +
                           static_cast<size_t>(b) * sh_bytes + static_cast<size_t>(n - 1) * one_h;
      uint8_t* dst = static_cast<uint8_t*>(d_last_banks) + static_cast<size_t>(b) * one_h;
      VX_CUDA_CHECK(cudaMemcpyAsync(dst, src, one_h, cudaMemcpyDeviceToDevice, s0));
    }

    void* d_last_pnorm = scr0.ensure(scr0.d_tok_pnorm, scr0.tok_pnorm_bytes, one_h);
    const void* last_pnorm_ptr = nullptr;
    if (has_partial) {
      const uint8_t* psrc = static_cast<const uint8_t*>(partial_ptr) + static_cast<size_t>(n - 1) * one_h;
      kernels::launch_rms_norm_no_gamma(psrc, d_last_pnorm, 1, H, rms_eps_, is_bf16, s0);
      last_pnorm_ptr = d_last_pnorm;
    }

    if (final_res_query_f32_.data) {
      kernels::launch_attn_res_mix(d_last_banks, num_banks, last_pnorm_ptr,
                                   static_cast<const float*>(final_res_query_f32_.data),
                                   d_hidden_bufs_[0], 1, H, is_bf16, s0);
    } else if (has_partial) {
      const uint8_t* psrc = static_cast<const uint8_t*>(partial_ptr) + static_cast<size_t>(n - 1) * one_h;
      VX_CUDA_CHECK(cudaMemcpyAsync(d_hidden_bufs_[0], psrc, one_h, cudaMemcpyDeviceToDevice, s0));
    } else {
      const uint8_t* bsrc = static_cast<const uint8_t*>(d_last_banks) +
                            static_cast<size_t>(num_banks - 1) * one_h;
      VX_CUDA_CHECK(cudaMemcpyAsync(d_hidden_bufs_[0], bsrc, one_h, cudaMemcpyDeviceToDevice, s0));
    }

    auto run_tail_ops = [&]() {
      TensorView tv_last{d_hidden_bufs_[0], dt, {1, H}, 0};
      TensorView tv_fnorm{d_scratch_bufs_[0], dt, {1, H}, 0};
      if (final_norm_.data) {
        rms_norm(tv_last, final_norm_, rms_eps_, tv_fnorm);
      } else {
        VX_CUDA_CHECK(cudaMemcpyAsync(d_scratch_bufs_[0], d_hidden_bufs_[0], one_h,
                                      cudaMemcpyDeviceToDevice, s0));
      }
      TensorView tv_logits{d_logits_bufs_[0], dt, {1, std::max(1, vocab_size_)}, 0};
      if (!tie_word_embeddings_ && lm_head_.weight.data) {
        qlinear(tv_fnorm, lm_head_, tv_logits);
      } else if (embed_q_.weight.data && vocab_size_ > 0) {
        qlinear(tv_fnorm, embed_q_, tv_logits);
      } else if (embed_tokens_.data && vocab_size_ > 0) {
        QLinearView tied_head;
        tied_head.weight = embed_tokens_;
        tied_head.in_features = H;
        tied_head.out_features = vocab_size_;
        tied_head.q.quantized = false;
        qlinear(tv_fnorm, tied_head, tv_logits);
      }
      if (final_logit_softcap_ > 0.0f || (unpadded_vocab_size_ > 0 && unpadded_vocab_size_ < vocab_size_)) {
        kernels::launch_logit_softcap_and_mask(d_logits_bufs_[0], vocab_size_, unpadded_vocab_size_,
                                               final_logit_softcap_, is_bf16, s0);
      }
    };

    const int tail_slot = static_cast<int>(visit_layer_.size());
    if (use_cuda_graphs_ && !active_feats && graph_runners_[0]) {
      if (!graph_runners_[0]->is_captured(tail_slot)) {
        graph_runners_[0]->capture_layer(tail_slot, s0, run_tail_ops);
      }
      graph_runners_[0]->launch_layer(tail_slot, s0, run_tail_ops);
    } else {
      run_tail_ops();
      if (active_feats && n == 1) {
        capture_feature_at(static_cast<int>(visit_layer_.size()), d_scratch_bufs_[0]);
      }
    }

    if (all_argmax_out && !return_all_logits) {
      int* d_idx = static_cast<int*>(scr0.ensure(scr0.d_argmax, scr0.argmax_bytes, sizeof(int)));
      int32_t idx = 0;
      if (vocab_size_ > 0) {
        kernels::launch_argmax_16(d_logits_bufs_[0], vocab_size_, d_idx, is_bf16, s0);
        VX_CUDA_CHECK(cudaMemcpyAsync(&idx, d_idx, sizeof(int32_t), cudaMemcpyDeviceToHost, s0));
        VX_CUDA_CHECK(cudaStreamSynchronize(s0));
      }
      *all_argmax_out = {idx};
    } else if (collect_digests_ || (return_all_logits && all_logits_out)) {
      VX_CUDA_CHECK(cudaStreamSynchronize(s0));
      if (vocab_size_ > 0) {
        std::vector<uint16_t> raw(static_cast<size_t>(vocab_size_));
        VX_CUDA_CHECK(cudaMemcpy(raw.data(), d_logits_bufs_[0],
                                 raw.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
        st.last_logits_f32.resize(static_cast<size_t>(vocab_size_));
        for (int i = 0; i < vocab_size_; ++i) {
          st.last_logits_f32[static_cast<size_t>(i)] =
              is_bf16 ? bf16_to_f32_host(raw[static_cast<size_t>(i)])
                      : fp16_to_f32_host(raw[static_cast<size_t>(i)]);
        }
      }
      if (return_all_logits && all_logits_out) {
        *all_logits_out = {st.last_logits_f32};
      }
    }
  }

  if (commit_dspark_now && active_feats && !active_feats->d_feats.empty()) {
    std::vector<const void*> fptrs(active_feats->d_feats.begin(), active_feats->d_feats.end());
    dspark_.commit_context_device(st.dspark, fptrs, n, is_bf16, s0);
  }

  prof_add(p_tail_ms, s0, tp_tail);
  if (do_prof) {
    const double tot = p_pre_ms + p_mixer_ms + p_post_ms + p_moe_ms + p_tail_ms;
    std::fprintf(stderr,
                 "[veystrix-prof] n=%d mode=%s | pre=%.2fms mixer=%.2fms post=%.2fms moe=%.2fms tail=%.2fms | sum=%.2fms\n",
                 n, ep_enabled_ ? "EP" : "PP", p_pre_ms, p_mixer_ms, p_post_ms, p_moe_ms, p_tail_ms, tot);
    std::fflush(stderr);
  }

  st.has_pending_logits = true;
  st.tokens += n;
  st.last_token = tokens[n - 1];
}

void GenericModelCuda::forward_layer(int layer_idx, CudaSessionState& st, void* d_hidden,
                                     int seq_len, int pos_offset, bool is_bf16,
                                     cudaStream_t stream) {
  const auto& ld = layers_[static_cast<size_t>(layer_idx)];
  const int dev_idx = ld.device_idx;
  const int dev_id = ctx_.device(dev_idx).caps.device_id;
  const DType dt = is_bf16 ? DType::BF16 : DType::F16;
  const int H = hidden_size_;
  VX_CUDA_CHECK(cudaSetDevice(dev_id));

  if (ld.q_proj.weight.data && ld.k_proj.weight.data && ld.v_proj.weight.data && ld.o_proj.weight.data) {
    const int nqh = ld.attn_params.num_q_heads;
    const int nkvh = ld.attn_params.num_kv_heads;
    const int hd = ld.attn_params.head_dim;

    ScopedDeviceBuf d_norm(dev_id, static_cast<size_t>(seq_len * H) * 2);
    ScopedDeviceBuf d_q(dev_id, static_cast<size_t>(seq_len * nqh * hd) * 2);
    ScopedDeviceBuf d_k(dev_id, static_cast<size_t>(seq_len * nkvh * hd) * 2);
    ScopedDeviceBuf d_v(dev_id, static_cast<size_t>(seq_len * nkvh * hd) * 2);
    ScopedDeviceBuf d_attn(dev_id, static_cast<size_t>(seq_len * nqh * hd) * 2);
    ScopedDeviceBuf d_oproj(dev_id, static_cast<size_t>(seq_len * H) * 2);

    TensorView tv_h{d_hidden, dt, {seq_len, H}, dev_idx};
    TensorView tv_norm{d_norm.ptr, dt, {seq_len, H}, dev_idx};
    if (ld.input_norm.data) {
      rms_norm(tv_h, ld.input_norm, rms_eps_, tv_norm);
    } else {
      VX_CUDA_CHECK(cudaMemcpyAsync(d_norm.ptr, d_hidden, static_cast<size_t>(seq_len * H) * 2,
                                    cudaMemcpyDeviceToDevice, stream));
    }

    TensorView tv_q{d_q.ptr, dt, {seq_len, nqh * hd}, dev_idx};
    TensorView tv_k{d_k.ptr, dt, {seq_len, nkvh * hd}, dev_idx};
    TensorView tv_v{d_v.ptr, dt, {seq_len, nkvh * hd}, dev_idx};
    qlinear(tv_norm, ld.q_proj, tv_q);
    qlinear(tv_norm, ld.k_proj, tv_k);
    qlinear(tv_norm, ld.v_proj, tv_v);

    kernels::launch_rope(d_q.ptr, d_k.ptr, nqh, nkvh, hd, seq_len, pos_offset,
                         ld.rotary_dim, ld.rope_theta, is_bf16, stream);

    auto& kv = *st.kv_layers[static_cast<size_t>(layer_idx)];
    kv.append_kv(d_k.ptr, d_v.ptr, seq_len, is_bf16, stream);
    const int kv_len = static_cast<int>(kv.offset());

    if (kv.pages().size() == 1) {
      kernels::launch_rel_sink_attn(d_q.ptr, kv.pages()[0].d_k, kv.pages()[0].d_v,
                                    nullptr, nullptr, d_attn.ptr,
                                    nqh, nkvh, hd, seq_len, kv_len, 0,
                                    ld.attn_params.scale, is_bf16, stream,
                                    ld.attn_params.sliding_window);
    } else {
      auto& scr = dev_scratch_[static_cast<size_t>(dev_idx)];
      const size_t npg = kv.pages().size();
      std::vector<const void*> h_k_ptrs(npg), h_v_ptrs(npg);
      for (size_t p = 0; p < npg; ++p) {
        h_k_ptrs[p] = kv.pages()[p].d_k;
        h_v_ptrs[p] = kv.pages()[p].d_v;
      }
      const size_t ptr_bytes = npg * sizeof(const void*);
      void* d_kp_tbl = scr.ensure(scr.d_kv_k_ptrs, scr.kv_k_ptrs_bytes, ptr_bytes);
      void* d_vp_tbl = scr.ensure(scr.d_kv_v_ptrs, scr.kv_v_ptrs_bytes, ptr_bytes);
      VX_CUDA_CHECK(cudaMemcpyAsync(d_kp_tbl, h_k_ptrs.data(), ptr_bytes, cudaMemcpyHostToDevice, stream));
      VX_CUDA_CHECK(cudaMemcpyAsync(d_vp_tbl, h_v_ptrs.data(), ptr_bytes, cudaMemcpyHostToDevice, stream));
      kernels::launch_rel_sink_attn_paged(
          d_q.ptr,
          static_cast<const void* const*>(d_kp_tbl),
          static_cast<const void* const*>(d_vp_tbl),
          kv.policy().page_tokens,
          nullptr, nullptr, d_attn.ptr,
          nqh, nkvh, hd, seq_len, kv_len, 0,
          ld.attn_params.scale, is_bf16, stream,
          ld.attn_params.sliding_window);
    }

    TensorView tv_attn{d_attn.ptr, dt, {seq_len, nqh * hd}, dev_idx};
    TensorView tv_oproj{d_oproj.ptr, dt, {seq_len, H}, dev_idx};
    qlinear(tv_attn, ld.o_proj, tv_oproj);
    kernels::launch_add_residual(d_hidden, d_oproj.ptr, seq_len * H, is_bf16, stream);
  }

  ScopedDeviceBuf d_mnorm(dev_id, static_cast<size_t>(seq_len * H) * 2);
  TensorView tv_h2{d_hidden, dt, {seq_len, H}, dev_idx};
  TensorView tv_mnorm{d_mnorm.ptr, dt, {seq_len, H}, dev_idx};
  if (ld.post_attn_norm.data) {
    rms_norm(tv_h2, ld.post_attn_norm, rms_eps_, tv_mnorm);
  } else {
    VX_CUDA_CHECK(cudaMemcpyAsync(d_mnorm.ptr, d_hidden, static_cast<size_t>(seq_len * H) * 2,
                                  cudaMemcpyDeviceToDevice, stream));
  }

  if (ld.mlp_type == "moe.softmax_topk" && ld.router.weight.data && ld.moe_cfg.num_experts > 0) {
    ScopedDeviceBuf d_rlog(dev_id, static_cast<size_t>(seq_len * ld.moe_cfg.num_experts) * 2);
    ScopedDeviceBuf d_mout(dev_id, static_cast<size_t>(seq_len * H) * 2);
    TensorView tv_rlog{d_rlog.ptr, dt, {seq_len, ld.moe_cfg.num_experts}, dev_idx};
    TensorView tv_mout{d_mout.ptr, dt, {seq_len, H}, dev_idx};
    qlinear(tv_mnorm, ld.router, tv_rlog);
    moe_hybrid_forward(layer_idx, tv_mnorm, tv_rlog, ld.moe_cfg, tv_mout);
    kernels::launch_add_residual(d_hidden, d_mout.ptr, seq_len * H, is_bf16, stream);

    if (ld.has_shared_expert) {
      const int I = static_cast<int>(ld.shared_gate.out_features);
      ScopedDeviceBuf d_sg(dev_id, static_cast<size_t>(seq_len * I) * 2);
      ScopedDeviceBuf d_su(dev_id, static_cast<size_t>(seq_len * I) * 2);
      ScopedDeviceBuf d_sa(dev_id, static_cast<size_t>(seq_len * I) * 2);
      ScopedDeviceBuf d_so(dev_id, static_cast<size_t>(seq_len * H) * 2);
      TensorView tv_sg{d_sg.ptr, dt, {seq_len, I}, dev_idx};
      TensorView tv_su{d_su.ptr, dt, {seq_len, I}, dev_idx};
      TensorView tv_sa{d_sa.ptr, dt, {seq_len, I}, dev_idx};
      TensorView tv_so{d_so.ptr, dt, {seq_len, H}, dev_idx};
      qlinear(tv_mnorm, ld.shared_gate, tv_sg);
      qlinear(tv_mnorm, ld.shared_up, tv_su);
      kernels::launch_swiglu(d_sg.ptr, d_su.ptr, d_sa.ptr, seq_len * I, is_bf16, stream);
      qlinear(tv_sa, ld.shared_down, tv_so);
      kernels::launch_add_residual(d_hidden, d_so.ptr, seq_len * H, is_bf16, stream);
    }
  } else if (ld.gate_proj.weight.data && ld.up_proj.weight.data && ld.down_proj.weight.data) {
    const int I = static_cast<int>(ld.gate_proj.out_features);
    ScopedDeviceBuf d_g(dev_id, static_cast<size_t>(seq_len * I) * 2);
    ScopedDeviceBuf d_u(dev_id, static_cast<size_t>(seq_len * I) * 2);
    ScopedDeviceBuf d_a(dev_id, static_cast<size_t>(seq_len * I) * 2);
    ScopedDeviceBuf d_o(dev_id, static_cast<size_t>(seq_len * H) * 2);
    TensorView tv_g{d_g.ptr, dt, {seq_len, I}, dev_idx};
    TensorView tv_u{d_u.ptr, dt, {seq_len, I}, dev_idx};
    TensorView tv_a{d_a.ptr, dt, {seq_len, I}, dev_idx};
    TensorView tv_o{d_o.ptr, dt, {seq_len, H}, dev_idx};
    qlinear(tv_mnorm, ld.gate_proj, tv_g);
    qlinear(tv_mnorm, ld.up_proj, tv_u);
    kernels::launch_swiglu(d_g.ptr, d_u.ptr, d_a.ptr, seq_len * I, is_bf16, stream);
    qlinear(tv_a, ld.down_proj, tv_o);
    kernels::launch_add_residual(d_hidden, d_o.ptr, seq_len * H, is_bf16, stream);
  }

  graph_runners_[static_cast<size_t>(dev_idx)]->ring_doorbell(layer_idx);
}

void GenericModelCuda::forward_tokens(CudaSessionState& st, const uint32_t* tokens, int n) {
  if (n <= 0) return;
  if (block_attn_res_) {
    forward_inkling_tokens(st, tokens, n);
    return;
  }

  const bool is_bf16 = (ctx_.device(0).caps.preferred_precision == ComputePrecision::BF16);
  const DType dt = is_bf16 ? DType::BF16 : DType::F16;
  const int H = std::max(1, hidden_size_);
  const size_t seq_h_bytes = static_cast<size_t>(n * H) * 2;
  const int pos_offset = static_cast<int>(st.tokens);

  const int ngpu = ctx_.num_devices();
  std::vector<std::unique_ptr<ScopedDeviceBuf>> cur_h;
  cur_h.reserve(static_cast<size_t>(ngpu));
  for (int i = 0; i < ngpu; ++i) {
    cur_h.push_back(std::make_unique<ScopedDeviceBuf>(ctx_.device(i).caps.device_id, seq_h_bytes));
  }

  VX_CUDA_CHECK(cudaSetDevice(ctx_.device(0).caps.device_id));
  if (embed_q_.weight.data && vocab_size_ > 0) {
    for (int t = 0; t < n; ++t) {
      int tid = static_cast<int>(tokens[t]) % vocab_size_;
      uint8_t* dst = static_cast<uint8_t*>(cur_h[0]->ptr) +
                     static_cast<size_t>(t) * static_cast<size_t>(H) * 2;
      kernels::launch_quant_embed_lookup(embed_q_.weight.data, embed_q_.scales.data,
                                         embed_q_.biases.data, tid, dst, H,
                                         embed_q_.q.bits, embed_q_.q.group_size,
                                         is_bf16, ctx_.device(0).compute_stream);
    }
  } else if (embed_tokens_.data && vocab_size_ > 0) {
    for (int t = 0; t < n; ++t) {
      int tid = static_cast<int>(tokens[t]) % vocab_size_;
      const uint8_t* src = static_cast<const uint8_t*>(embed_tokens_.data) +
                           static_cast<size_t>(tid) * static_cast<size_t>(H) * 2;
      uint8_t* dst = static_cast<uint8_t*>(cur_h[0]->ptr) +
                     static_cast<size_t>(t) * static_cast<size_t>(H) * 2;
      VX_CUDA_CHECK(cudaMemcpyAsync(dst, src, static_cast<size_t>(H) * 2,
                                    cudaMemcpyDeviceToDevice, ctx_.device(0).compute_stream));
    }
  } else {
    VX_CUDA_CHECK(cudaMemsetAsync(cur_h[0]->ptr, 0, seq_h_bytes, ctx_.device(0).compute_stream));
  }

  int cur_dev = 0;
  for (int l = 0; l < num_layers_; ++l) {
    int next_dev = layers_[static_cast<size_t>(l)].device_idx;
    if (next_dev != cur_dev) {
      copy_between_devices(cur_dev, cur_h[static_cast<size_t>(cur_dev)]->ptr,
                           next_dev, cur_h[static_cast<size_t>(next_dev)]->ptr, seq_h_bytes);
      cur_dev = next_dev;
    }
    forward_layer(l, st, cur_h[static_cast<size_t>(cur_dev)]->ptr, n, pos_offset, is_bf16,
                  ctx_.device(cur_dev).compute_stream);
  }

  const uint8_t* last_src = static_cast<const uint8_t*>(cur_h[static_cast<size_t>(cur_dev)]->ptr) +
                            static_cast<size_t>(n - 1) * static_cast<size_t>(H) * 2;
  if (cur_dev != 0) {
    copy_between_devices(cur_dev, last_src, 0, d_hidden_bufs_[0], static_cast<size_t>(H) * 2);
  } else {
    VX_CUDA_CHECK(cudaSetDevice(ctx_.device(0).caps.device_id));
    VX_CUDA_CHECK(cudaMemcpyAsync(d_hidden_bufs_[0], last_src, static_cast<size_t>(H) * 2,
                                  cudaMemcpyDeviceToDevice, ctx_.device(0).compute_stream));
  }

  VX_CUDA_CHECK(cudaSetDevice(ctx_.device(0).caps.device_id));
  TensorView tv_last{d_hidden_bufs_[0], dt, {1, H}, 0};
  TensorView tv_fnorm{d_scratch_bufs_[0], dt, {1, H}, 0};
  if (final_norm_.data) {
    rms_norm(tv_last, final_norm_, rms_eps_, tv_fnorm);
  } else {
    VX_CUDA_CHECK(cudaMemcpyAsync(d_scratch_bufs_[0], d_hidden_bufs_[0], static_cast<size_t>(H) * 2,
                                  cudaMemcpyDeviceToDevice, ctx_.device(0).compute_stream));
  }

  TensorView tv_logits{d_logits_bufs_[0], dt, {1, std::max(1, vocab_size_)}, 0};
  if (!tie_word_embeddings_ && lm_head_.weight.data) {
    qlinear(tv_fnorm, lm_head_, tv_logits);
  } else if (embed_q_.weight.data && vocab_size_ > 0) {
    qlinear(tv_fnorm, embed_q_, tv_logits);
  } else if (embed_tokens_.data && vocab_size_ > 0) {
    QLinearView tied_head;
    tied_head.weight = embed_tokens_;
    tied_head.in_features = H;
    tied_head.out_features = vocab_size_;
    tied_head.q.quantized = false;
    qlinear(tv_fnorm, tied_head, tv_logits);
  }

  if (collect_digests_) {
    VX_CUDA_CHECK(cudaStreamSynchronize(ctx_.device(0).compute_stream));
    if (vocab_size_ > 0) {
      std::vector<uint16_t> raw(static_cast<size_t>(vocab_size_));
      VX_CUDA_CHECK(cudaMemcpy(raw.data(), d_logits_bufs_[0],
                               raw.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
      st.last_logits_f32.resize(static_cast<size_t>(vocab_size_));
      for (int i = 0; i < vocab_size_; ++i) {
        st.last_logits_f32[static_cast<size_t>(i)] =
            is_bf16 ? bf16_to_f32_host(raw[static_cast<size_t>(i)])
                    : fp16_to_f32_host(raw[static_cast<size_t>(i)]);
      }
    }
  }

  st.has_pending_logits = true;
  st.tokens += n;
  st.last_token = tokens[n - 1];
}

void GenericModelCuda::prefill(CudaSessionState& st, const uint32_t* tokens, int n, bool append) {
  if (!append) {
    for (size_t v = 0; v < st.kv_layers.size(); ++v) {
      st.kv_layers[v]->reset();
      if (v < st.visit_convs.size() && st.visit_convs[v]) {
        const int dev_idx = layers_[static_cast<size_t>(visit_layer_[v])].device_idx;
        st.visit_convs[v]->zero(ctx_.device(dev_idx).compute_stream);
      }
    }
    dspark_.reset(st.dspark);
    st.tokens = 0;
    st.last_token = 0;
    st.has_pending_logits = false;
    st.last_logits_f32.clear();
  } else {
    st.dspark.pending_tokens.clear();
  }
  forward_tokens(st, tokens, n);
  for (auto& sl : slabs_) {
    if (sl) sl->reclaim_prefill_scratch();
  }
}

uint32_t GenericModelCuda::step(CudaSessionState& st, const char* sampler_json) {
  // Drain any already-verified speculative tokens first
  if (!st.dspark.pending_tokens.empty()) {
    uint32_t tok = st.dspark.pending_tokens.front();
    st.dspark.pending_tokens.erase(st.dspark.pending_tokens.begin());
    return tok;
  }

  float temp = 0.0f;
  float top_p = 1.0f;
  int top_k = 0;
  if (sampler_json && sampler_json[0] != '\0') {
    auto sj = generic::Json::parse(sampler_json);
    if (sj.is_object()) {
      temp = static_cast<float>(sj.get_num("temperature", temp));
      top_p = static_cast<float>(sj.get_num("top_p", top_p));
      top_k = static_cast<int>(sj.get_i64("top_k", top_k));
    }
  }
  const bool is_bf16 = (ctx_.device(0).caps.preferred_precision == ComputePrecision::BF16);
  const DType dt = is_bf16 ? DType::BF16 : DType::F16;

  // Lossless DSpark speculative decoding when weights are loaded and we are decoding
  if (!st.has_pending_logits && dspark_enabled_ && dspark_.weights_loaded() &&
      block_attn_res_ && !collect_digests_ && st.dspark.ctx_len > 0) {
    const int req_k = std::clamp(env_int_val("VEYSTRIX_DSPARK_K", 4), 1, dspark_.max_draft_tokens());
    cudaStream_t s0 = ctx_.device(0).compute_stream;
    auto drafted = dspark_.draft_block_full(
        st.dspark, static_cast<int32_t>(st.last_token), req_k, temp, st.rng_seed,
        [&](int32_t tid, void* d_out, cudaStream_t stream) {
          embed_single_token_normed(tid, d_out, is_bf16, stream);
        },
        [&](const void* d_h, std::vector<float>& logits, cudaStream_t stream) {
          lm_head_single_logits(d_h, logits, is_bf16, stream);
        },
        is_bf16, s0, /*min_cum_prob=*/0.05f,
        [&](const void* d_h, cudaStream_t stream) {
          return lm_head_single_argmax_prob(d_h, is_bf16, stream);
        });

    if (!drafted.empty()) {
      const int K = static_cast<int>(drafted.size());
      const int B = K + 1;
      std::vector<uint32_t> verify_toks(static_cast<size_t>(B));
      verify_toks[0] = st.last_token;
      for (int k = 0; k < K; ++k) {
        verify_toks[static_cast<size_t>(k + 1)] = static_cast<uint32_t>(std::max(0, drafted[static_cast<size_t>(k)].token_id));
      }

      const int64_t old_n = st.tokens;
      std::vector<std::vector<float>> all_logits;
      std::vector<int32_t> all_argmax;
      CapturedTargetFeats cap_feats;
      std::vector<VisitConvVerifyRec> conv_recs;
      if (temp <= 0.0f) {
        forward_inkling_tokens(st, verify_toks.data(), B, /*return_all_logits=*/false,
                               nullptr, /*commit_dspark_now=*/false, &cap_feats, &conv_recs,
                               &all_argmax);
      } else {
        forward_inkling_tokens(st, verify_toks.data(), B, /*return_all_logits=*/true,
                               &all_logits, /*commit_dspark_now=*/false, &cap_feats, &conv_recs);
      }

      // Lossless acceptance (greedy for temp <= 0, rejection sampling for temp > 0)
      int matched = 0;
      uint32_t bonus_tok = 0;
      std::mt19937_64 rng(st.rng_seed++);
      std::uniform_real_distribution<double> u01(0.0, 1.0);

      auto sample_from_f32 = [&](const std::vector<float>& lg) -> uint32_t {
        if (lg.empty()) return 0;
        if (temp <= 0.0f) {
          return static_cast<uint32_t>(std::distance(lg.begin(), std::max_element(lg.begin(), lg.end())));
        }
        float mx = *std::max_element(lg.begin(), lg.end());
        double sum = 0.0;
        std::vector<double> pr(lg.size());
        for (size_t i = 0; i < lg.size(); ++i) {
          pr[i] = std::exp(static_cast<double>(lg[i] - mx) / temp);
          sum += pr[i];
        }
        double r = u01(rng) * sum;
        double acc = 0.0;
        for (size_t i = 0; i < pr.size(); ++i) {
          acc += pr[i];
          if (acc >= r) return static_cast<uint32_t>(i);
        }
        return static_cast<uint32_t>(lg.size() - 1);
      };

      bool rejected = false;
      for (int k = 0; k < K; ++k) {
        const uint32_t dtok = verify_toks[static_cast<size_t>(k + 1)];
        if (temp <= 0.0f) {
          uint32_t ttok = static_cast<uint32_t>(std::max(0, all_argmax[static_cast<size_t>(k)]));
          if (ttok == dtok) {
            ++matched;
          } else {
            bonus_tok = ttok;
            rejected = true;
            break;
          }
        } else {
          const auto& lg = all_logits[static_cast<size_t>(k)];
          float mx = *std::max_element(lg.begin(), lg.end());
          double sum = 0.0;
          for (float lv : lg) sum += std::exp(static_cast<double>(lv - mx) / temp);
          double p_d = (dtok < lg.size())
                           ? (std::exp(static_cast<double>(lg[dtok] - mx) / temp) / std::max(sum, 1e-12))
                           : 0.0;
          double q_d = std::max<double>(drafted[static_cast<size_t>(k)].prob, 1e-12);
          if (u01(rng) < std::min(1.0, p_d / q_d)) {
            ++matched;
          } else {
            bonus_tok = sample_from_f32(lg);
            rejected = true;
            break;
          }
        }
      }
      if (!rejected) {
        bonus_tok = (temp <= 0.0f)
                        ? static_cast<uint32_t>(std::max(0, all_argmax[static_cast<size_t>(K)]))
                        : sample_from_f32(all_logits[static_cast<size_t>(K)]);
      }

      const int keep = matched + 1;  // anchor + matched draft tokens kept in KV/conv
      if (keep < B) {
        const int64_t target_n = old_n + keep;
        for (auto& kv : st.kv_layers) {
          kv->truncate(target_n);
        }
        for (size_t v = 0; v < st.visit_convs.size() && v < conv_recs.size(); ++v) {
          if (!st.visit_convs[v]) continue;
          const int dev_idx = layers_[static_cast<size_t>(visit_layer_[v])].device_idx;
          const auto& rec = conv_recs[v];
          VX_CUDA_CHECK(cudaSetDevice(ctx_.device(dev_idx).caps.device_id));
          cudaStream_t sv = ctx_.device(dev_idx).compute_stream;
          restore_conv_from_history(st.visit_convs[v]->d_k_conv, rec.k_hist, keep, rec.kv_row_bytes, sv);
          restore_conv_from_history(st.visit_convs[v]->d_v_conv, rec.v_hist, keep, rec.kv_row_bytes, sv);
          restore_conv_from_history(st.visit_convs[v]->d_attn_sconv, rec.attn_s_hist, keep, rec.res_row_bytes, sv);
          restore_conv_from_history(st.visit_convs[v]->d_mlp_sconv, rec.mlp_s_hist, keep, rec.res_row_bytes, sv);
        }
        st.tokens = target_n;
      }

      // Commit the accepted prefix's target features to DSpark context KV
      if (!cap_feats.d_feats.empty()) {
        std::vector<const void*> fptrs(cap_feats.d_feats.begin(), cap_feats.d_feats.end());
        dspark_.commit_context_device(st.dspark, fptrs, keep, is_bf16, s0);
      }

      // Queue accepted draft tokens + bonus token; next un-fed token is bonus_tok
      st.has_pending_logits = false;
      st.last_logits_f32.clear();
      st.last_token = bonus_tok;
      for (int k = 0; k < matched; ++k) {
        st.dspark.pending_tokens.push_back(verify_toks[static_cast<size_t>(k + 1)]);
      }
      st.dspark.pending_tokens.push_back(bonus_tok);
      uint32_t first_out = st.dspark.pending_tokens.front();
      st.dspark.pending_tokens.erase(st.dspark.pending_tokens.begin());
      return first_out;
    }
  }

  if (!st.has_pending_logits) {
    uint32_t next_in = st.last_token;
    forward_tokens(st, &next_in, 1);
  }
  TensorView logits_tv{d_logits_bufs_[0], dt, {std::max(1, vocab_size_)}, 0};
  int32_t tok = sample(logits_tv, temp, top_p, top_k, st.rng_seed++);
  if (collect_digests_ && !st.last_logits_f32.empty()) {
    st.last_logit_digest = generic::sha256_hex(
        st.last_logits_f32.data(), st.last_logits_f32.size() * sizeof(float));
  }
  uint32_t sampled = static_cast<uint32_t>(std::max(0, tok));
  st.has_pending_logits = false;
  st.last_logits_f32.clear();
  st.last_token = sampled;
  return sampled;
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
  for (size_t v = 0; v < st.kv_layers.size(); ++v) {
    const int l = visit_layer_[v];
    const auto& dev = ctx_.device(layers_[static_cast<size_t>(l)].device_idx);
    VX_CUDA_CHECK(cudaSetDevice(dev.caps.device_id));
    auto lt = st.kv_layers[v]->save("l" + std::to_string(v), dev.d2h_stream);
    tensors.insert(tensors.end(), std::make_move_iterator(lt.begin()), std::make_move_iterator(lt.end()));

    if (v < st.visit_convs.size() && st.visit_convs[v]) {
      const auto& vc = *st.visit_convs[v];
      auto save_buf = [&](const std::string& name, const void* d_ptr, size_t nbytes) {
        if (!d_ptr || nbytes == 0) return;
        generic::HostTensor ht;
        ht.name = name;
        ht.dtype = (dev.caps.preferred_precision == ComputePrecision::BF16)
                       ? generic::WireDtype::BFloat16
                       : generic::WireDtype::Float16;
        ht.shape = {static_cast<int64_t>(nbytes / 2)};
        ht.data.resize(nbytes);
        VX_CUDA_CHECK(cudaMemcpy(ht.data.data(), d_ptr, nbytes, cudaMemcpyDeviceToHost));
        tensors.push_back(std::move(ht));
      };
      const std::string vp = "l" + std::to_string(v);
      save_buf(vp + ".kconv", vc.d_k_conv, vc.kv_conv_bytes);
      save_buf(vp + ".vconv", vc.d_v_conv, vc.kv_conv_bytes);
      save_buf(vp + ".asconv", vc.d_attn_sconv, vc.res_conv_bytes);
      save_buf(vp + ".msconv", vc.d_mlp_sconv, vc.res_conv_bytes);
    }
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
  for (size_t v = 0; v < st.kv_layers.size(); ++v) {
    const int l = visit_layer_[v];
    const auto& dev = ctx_.device(layers_[static_cast<size_t>(l)].device_idx);
    VX_CUDA_CHECK(cudaSetDevice(dev.caps.device_id));
    st.kv_layers[v]->load("l" + std::to_string(v), tensors, tok, dev.h2d_stream);

    if (v < st.visit_convs.size() && st.visit_convs[v]) {
      auto& vc = *st.visit_convs[v];
      auto load_buf = [&](const std::string& name, void* d_ptr, size_t nbytes) {
        if (!d_ptr || nbytes == 0) return;
        for (const auto& t : tensors) {
          if (t.name == name && t.data.size() == nbytes) {
            VX_CUDA_CHECK(cudaMemcpy(d_ptr, t.data.data(), nbytes, cudaMemcpyHostToDevice));
            break;
          }
        }
      };
      const std::string vp = "l" + std::to_string(v);
      load_buf(vp + ".kconv", vc.d_k_conv, vc.kv_conv_bytes);
      load_buf(vp + ".vconv", vc.d_v_conv, vc.kv_conv_bytes);
      load_buf(vp + ".asconv", vc.d_attn_sconv, vc.res_conv_bytes);
      load_buf(vp + ".msconv", vc.d_mlp_sconv, vc.res_conv_bytes);
    }
  }
  dspark_.load(st.dspark, tensors);
}

bool GenericModelCuda::truncate(CudaSessionState& st, uint32_t target_tokens) {
  if (static_cast<int64_t>(target_tokens) > st.tokens) return false;
  for (auto& kv : st.kv_layers) {
    if (!kv->truncate(target_tokens)) return false;
  }
  dspark_.truncate(st.dspark, target_tokens);
  st.tokens = target_tokens;
  return true;
}

void GenericModelCuda::fork_session(const CudaSessionState& src, CudaSessionState& dst) {
  dst.tokens = src.tokens;
  dst.last_token = src.last_token;
  dst.rng_seed = src.rng_seed;
  dst.last_logit_digest = src.last_logit_digest;
}

std::string GenericModelCuda::stats_json() const {
  std::ostringstream oss;
  oss << "{\"backend\":\"cuda\",\"gpus\":" << ctx_.num_devices()
      << ",\"wsl2\":" << (ctx_.is_wsl2() ? "true" : "false")
      << ",\"ep\":" << (ep_enabled_ ? "true" : "false")
      << ",\"cuda_graphs\":" << (use_cuda_graphs_ ? "true" : "false")
      << ",\"dspark\":" << ((dspark_enabled_ && dspark_.weights_loaded()) ? "true" : "false")
      << ",\"layers\":" << num_layers_
      << ",\"visits\":" << visit_layer_.size()
      << ",\"expert_caches\":[";
  for (size_t i = 0; i < expert_caches_.size(); ++i) {
    if (i > 0) oss << ",";
    const ExpertCacheStats s = expert_caches_[i] ? expert_caches_[i]->stats() : ExpertCacheStats{};
    oss << "{\"gpu\":" << i
        << ",\"gpu_hits\":" << s.gpu_hits
        << ",\"cpu_misses\":" << s.cpu_misses
        << ",\"promotions\":" << s.promotions
        << ",\"evictions\":" << s.evictions
        << ",\"occupied\":" << s.occupied_slots
        << ",\"total\":" << s.total_slots << "}";
  }
  oss << "],\"slabs\":[";
  for (size_t i = 0; i < slabs_.size(); ++i) {
    if (i > 0) oss << ",";
    const SlabStats s = slabs_[i] ? slabs_[i]->stats() : SlabStats{};
    oss << "{\"gpu\":" << i
        << ",\"budget_bytes\":" << s.total_budget_bytes
        << ",\"resident_bytes\":" << s.resident_bytes
        << ",\"prefill_scratch_bytes\":" << s.prefill_scratch_bytes
        << ",\"reusable_scratch_bytes\":" << s.reusable_scratch_bytes
        << ",\"kv_pool_bytes\":" << s.kv_pool_bytes
        << ",\"expert_cache_bytes\":" << s.expert_cache_bytes
        << ",\"free_bytes\":" << s.free_bytes
        << ",\"yielded_to_kv\":" << s.expert_slots_yielded_to_kv << "}";
  }
  oss << "]}";
  return oss.str();
}

std::string GenericModelCuda::capabilities_json() const {
  std::ostringstream oss;
  oss << "{\"abi\":2,\"backend\":\"cuda\",\"sampling\":[\"greedy\",\"temperature\"],"
      << "\"prefill_append\":true,\"snapshot\":true,\"context_window\":" << context_window_
      << ",\"ep\":" << (ep_enabled_ ? "true" : "false")
      << ",\"cuda_graphs\":" << (use_cuda_graphs_ ? "true" : "false")
      << ",\"dspark\":" << ((dspark_enabled_ && dspark_.weights_loaded()) ? "true" : "false")
      << ",\"logit_digest\":" << (collect_digests_ ? "true" : "false") << ",\"refused\":{}}";
  return oss.str();
}

}  // namespace veystrix::engine::cuda
