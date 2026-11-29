#include "cuda/generic_model_cuda.hpp"
#include "cuda/kernels/kernels.hpp"
#include "generic/kv_snapshot_store.hpp"
#include "generic/sha256.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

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
      kv_mode_ = pj.get_str("kv", kv_mode_);
      collect_digests_ = pj.get_bool("digests", collect_digests_);
      context_window_ = static_cast<int>(pj.get_i64("context_window", context_window_));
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

  hidden_size_ = static_cast<int>(recipe_.get_i64("hidden_size", hidden_size_));
  vocab_size_ = static_cast<int>(recipe_.get_i64("vocab_size", vocab_size_));
  rms_eps_ = static_cast<float>(recipe_.get_num("rms_norm_eps", rms_eps_));
  const bool norm_shift = recipe_.get_bool("norm_shift", false);

  if (recipe_.has("layers") && recipe_.at("layers").is_object()) {
    num_layers_ = static_cast<int>(recipe_.at("layers").get_i64("count", num_layers_));
  } else {
    num_layers_ = static_cast<int>(recipe_.get_i64("num_hidden_layers", num_layers_));
  }

  if (recipe_.get_str("arch", "") == "inkling2_loop" ||
      recipe_.get_str("model_type", "") == "inkling2_loop" ||
      (recipe_.has("loop") && recipe_.at("loop").is_object())) {
    is_inkling_loop_ = true;
  }

  layer_splits_ = ctx_.compute_layer_splits(num_layers_);

  // Load embeddings and head on device 0
  VX_CUDA_CHECK(cudaSetDevice(ctx_.device(0).caps.device_id));
  WeightLoader loader0(*st_index_, recipe_, &ctx_, slabs_[0].get(), 0);
  const std::string embed_path = recipe_.get_str("embed", "model.embed_tokens");
  const std::string final_norm_path = recipe_.get_str("final_norm", "model.norm");
  const std::string head_path = recipe_.get_str("head", "lm_head");
  tie_word_embeddings_ = recipe_.get_bool("tie_word_embeddings", false);

  if (loader0.has(embed_path + ".weight")) {
    embed_tokens_ = loader0.load_tensor_vram(embed_path + ".weight", true);
  }
  if (loader0.has(final_norm_path + ".weight")) {
    final_norm_ = loader0.load_norm_vram(final_norm_path, norm_shift);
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
  std::vector<std::vector<HostExpertWeights>> pending_experts(static_cast<size_t>(ngpu));

  for (int l = 0; l < num_layers_; ++l) {
    int dev_idx = 0;
    for (int g = 0; g < ngpu; ++g) {
      if (l >= layer_splits_[static_cast<size_t>(g)] &&
          l < layer_splits_[static_cast<size_t>(g + 1)]) {
        dev_idx = g;
        break;
      }
    }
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
    const std::string mpfx = mdef ? WeightLoader::expand(mdef->get_str("tensors", default_lp + "self_attn."), l)
                                  : (default_lp + "self_attn.");
    const std::string ppfx = pdef ? WeightLoader::expand(pdef->get_str("tensors", default_lp + "mlp."), l)
                                  : (default_lp + "mlp.");

    // Layer norms
    std::string in_norm_p = layer_norms
                                ? WeightLoader::expand(layer_norms->get_str("input", default_lp + "input_layernorm"), l)
                                : (default_lp + "input_layernorm");
    std::string post_norm_p = layer_norms
                                  ? WeightLoader::expand(layer_norms->get_str("post", default_lp + "post_attention_layernorm"), l)
                                  : (default_lp + "post_attention_layernorm");
    if (loader.has(in_norm_p + ".weight")) {
      ld.input_norm = loader.load_norm_vram(in_norm_p, norm_shift);
    }
    if (loader.has(post_norm_p + ".weight")) {
      ld.post_attn_norm = loader.load_norm_vram(post_norm_p, norm_shift);
    }

    // Attention parameters & projections
    ld.attn_params.num_q_heads =
        mdef ? static_cast<int>(mdef->get_i64("num_q_heads", mdef->get_i64("num_attention_heads", default_nqh)))
             : default_nqh;
    ld.attn_params.num_kv_heads =
        mdef ? static_cast<int>(mdef->get_i64("num_kv_heads", mdef->get_i64("num_key_value_heads", default_nkvh)))
             : default_nkvh;
    ld.attn_params.head_dim =
        mdef ? static_cast<int>(mdef->get_i64("head_dim", default_hdim)) : default_hdim;
    ld.attn_params.scale = 1.0f / std::sqrt(static_cast<float>(std::max(1, ld.attn_params.head_dim)));
    ld.rotary_dim = mdef ? static_cast<int>(mdef->get_i64("rotary_dim", ld.attn_params.head_dim)) : default_rdim;
    ld.rope_theta = mdef ? static_cast<float>(mdef->get_num("rope_theta", default_theta)) : default_theta;

    if (loader.has(mpfx + "q_proj.weight")) ld.q_proj = loader.load_linear_vram(mpfx + "q_proj");
    if (loader.has(mpfx + "k_proj.weight")) ld.k_proj = loader.load_linear_vram(mpfx + "k_proj");
    if (loader.has(mpfx + "v_proj.weight")) ld.v_proj = loader.load_linear_vram(mpfx + "v_proj");
    if (loader.has(mpfx + "o_proj.weight")) ld.o_proj = loader.load_linear_vram(mpfx + "o_proj");

    // MLP / MoE weights
    if (ld.mlp_type == "moe.softmax_topk") {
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

      // Stage routed experts for Host RAM registration after ExpertCache::init()
      const std::string exp_pfx = ppfx + "experts";
      for (int e = 0; e < ld.moe_cfg.num_experts; ++e) {
        if (!loader.has(exp_pfx + "." + std::to_string(e) + ".gate_proj.weight")) continue;
        HostExpertWeights hw = loader.load_expert_host(
            l, e, exp_pfx, ld.moe_cfg.hidden_size, ld.moe_cfg.intermediate_size);
        hw.is_bf16 = (ctx_.device(dev_idx).caps.preferred_precision == ComputePrecision::BF16);
        max_expert_bytes[static_cast<size_t>(dev_idx)] =
            std::max(max_expert_bytes[static_cast<size_t>(dev_idx)], hw.total_bytes());
        pending_experts[static_cast<size_t>(dev_idx)].push_back(std::move(hw));
      }
    } else {
      if (loader.has(ppfx + "gate_proj.weight")) ld.gate_proj = loader.load_linear_vram(ppfx + "gate_proj");
      if (loader.has(ppfx + "up_proj.weight")) ld.up_proj = loader.load_linear_vram(ppfx + "up_proj");
      if (loader.has(ppfx + "down_proj.weight")) ld.down_proj = loader.load_linear_vram(ppfx + "down_proj");
    }
  }

  // Initialize ExpertCache VRAM slots (with 4 KiB alignment padding) BEFORE registering host experts
  for (int i = 0; i < ngpu; ++i) {
    if (!pending_experts[static_cast<size_t>(i)].empty()) {
      VX_CUDA_CHECK(cudaSetDevice(ctx_.device(i).caps.device_id));
      size_t slot_sz = max_expert_bytes[static_cast<size_t>(i)] + 4096;
      int max_slots = std::max(1, static_cast<int>(pending_experts[static_cast<size_t>(i)].size()) / 2);
      expert_caches_[static_cast<size_t>(i)]->init(
          &ctx_, slabs_[static_cast<size_t>(i)].get(), i, slot_sz, max_slots, 2);
      for (auto& hw : pending_experts[static_cast<size_t>(i)]) {
        expert_caches_[static_cast<size_t>(i)]->register_host_expert(std::move(hw));
      }
    }
  }

  dspark_.init_from_recipe(recipe_, &ctx_, slabs_[0].get());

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
    graph_runners_[static_cast<size_t>(i)]->init(num_layers_, h_bytes * 4,
                                                 ctx_.device(i).caps.device_id);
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
  st->kv_layers.reserve(static_cast<size_t>(num_layers_));
  KVPolicyCuda pol = KVPolicyCuda::from_mode(kv_mode_);
  for (int l = 0; l < num_layers_; ++l) {
    const auto& ld = layers_[static_cast<size_t>(l)];
    int n_kvh = std::max(1, ld.attn_params.num_kv_heads);
    int hd = std::max(1, ld.attn_params.head_dim);
    auto kv = std::make_unique<KVStoreCuda>();
    kv->init(&ctx_, slabs_[static_cast<size_t>(ld.device_idx)].get(),
             ld.device_idx, n_kvh, hd, pol);
    st->kv_layers.push_back(std::move(kv));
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
  const auto& dev = ctx_.device(x.device_id);
  VX_CUDA_CHECK(cudaSetDevice(dev.caps.device_id));
  int rows = x.shape.size() >= 2 ? static_cast<int>(x.numel() / x.shape.back()) : 1;
  bool bf16 = (x.dtype == DType::BF16);
  if (w.q.quantized) {
    for (int r = 0; r < rows; ++r) {
      const uint8_t* xr = static_cast<const uint8_t*>(x.data) +
                          static_cast<size_t>(r) * static_cast<size_t>(w.in_features) * 2;
      uint8_t* yr = static_cast<uint8_t*>(out.data) +
                    static_cast<size_t>(r) * static_cast<size_t>(w.out_features) * 2;
      kernels::launch_q4_gemv(w.weight.data, w.scales.data, w.biases.data,
                              xr, yr,
                              static_cast<int>(w.out_features),
                              static_cast<int>(w.in_features),
                              w.q.group_size, bf16, dev.compute_stream);
    }
  } else {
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
  VX_CUDA_CHECK(cudaSetDevice(dev.caps.device_id));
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
  VX_CUDA_CHECK(cudaSetDevice(dev.caps.device_id));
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

void GenericModelCuda::moe_hybrid_forward(int layer_idx, const TensorView& x,
                                          const TensorView& router_logits,
                                          const MoEConfig& cfg, TensorView& out) {
  const int dev_idx = x.device_id;
  const auto& dev = ctx_.device(dev_idx);
  VX_CUDA_CHECK(cudaSetDevice(dev.caps.device_id));

  const int seq_len = x.shape.size() >= 2 ? static_cast<int>(x.numel() / x.shape.back()) : 1;
  const int H = cfg.hidden_size;
  const int I = cfg.intermediate_size;
  const int E = cfg.num_experts;
  const int K = std::min(cfg.top_k, E);
  const bool is_bf16 = (x.dtype == DType::BF16);

  ScopedDeviceBuf d_ids(dev.caps.device_id, static_cast<size_t>(seq_len * K) * sizeof(int));
  ScopedDeviceBuf d_wts(dev.caps.device_id, static_cast<size_t>(seq_len * K) * sizeof(float));

  kernels::launch_topk_softmax(router_logits.data,
                               static_cast<int*>(d_ids.ptr),
                               static_cast<float*>(d_wts.ptr),
                               seq_len, E, K, cfg.norm_topk_prob,
                               cfg.routed_scaling_factor, is_bf16, dev.compute_stream);

  std::vector<int> h_ids(static_cast<size_t>(seq_len * K));
  std::vector<float> h_wts(static_cast<size_t>(seq_len * K));
  std::vector<uint16_t> h_x16(static_cast<size_t>(seq_len * H));
  VX_CUDA_CHECK(cudaMemcpyAsync(h_ids.data(), d_ids.ptr, h_ids.size() * sizeof(int),
                                cudaMemcpyDeviceToHost, dev.compute_stream));
  VX_CUDA_CHECK(cudaMemcpyAsync(h_wts.data(), d_wts.ptr, h_wts.size() * sizeof(float),
                                cudaMemcpyDeviceToHost, dev.compute_stream));
  VX_CUDA_CHECK(cudaMemcpyAsync(h_x16.data(), x.data, h_x16.size() * sizeof(uint16_t),
                                cudaMemcpyDeviceToHost, dev.compute_stream));
  VX_CUDA_CHECK(cudaStreamSynchronize(dev.compute_stream));

  std::vector<float> h_xf32(static_cast<size_t>(seq_len * H));
  for (size_t i = 0; i < h_x16.size(); ++i) {
    h_xf32[i] = is_bf16 ? bf16_to_f32_host(h_x16[i]) : fp16_to_f32_host(h_x16[i]);
  }

  std::vector<float> h_out_f32(static_cast<size_t>(seq_len * H), 0.0f);
  auto* cache = expert_caches_[static_cast<size_t>(dev_idx)].get();

  // Temporary GPU buffers for VRAM-hit experts
  ScopedDeviceBuf d_gate(dev.caps.device_id, static_cast<size_t>(I) * sizeof(uint16_t));
  ScopedDeviceBuf d_up(dev.caps.device_id, static_cast<size_t>(I) * sizeof(uint16_t));
  ScopedDeviceBuf d_act(dev.caps.device_id, static_cast<size_t>(I) * sizeof(uint16_t));
  ScopedDeviceBuf d_eout(dev.caps.device_id, static_cast<size_t>(H) * sizeof(uint16_t));
  std::vector<uint16_t> h_gpu_eout(static_cast<size_t>(H));

  std::vector<ExpertCache::CpuTask> cpu_tasks;
  std::vector<std::vector<float>> cpu_task_outs;
  std::vector<int> cpu_task_tok;

  for (int t = 0; t < seq_len; ++t) {
    for (int k = 0; k < K; ++k) {
      int eid = h_ids[static_cast<size_t>(t * K + k)];
      float wt = h_wts[static_cast<size_t>(t * K + k)];
      ExpertKey key{layer_idx, eid};
      const VramExpertSlot* slot = cache->lookup(key);
      const HostExpertWeights* hw = cache->get_host_expert(key);
      if (!hw) continue;

      if (slot && slot->d_blob) {
        // GPU hit path
        const uint8_t* base = static_cast<const uint8_t*>(slot->d_blob);
        const uint8_t* xt = static_cast<const uint8_t*>(x.data) + static_cast<size_t>(t * H) * 2;
        if (hw->quantized) {
          const void* gb = hw->gate_b.empty() ? nullptr : (base + slot->gate_b_off);
          const void* ub = hw->up_b.empty() ? nullptr : (base + slot->up_b_off);
          const void* db = hw->down_b.empty() ? nullptr : (base + slot->down_b_off);
          kernels::launch_q4_gemv(base + slot->gate_w_off, base + slot->gate_s_off, gb,
                                  xt, d_gate.ptr, I, H, hw->group_size, is_bf16, dev.compute_stream);
          kernels::launch_q4_gemv(base + slot->up_w_off, base + slot->up_s_off, ub,
                                  xt, d_up.ptr, I, H, hw->group_size, is_bf16, dev.compute_stream);
          kernels::launch_swiglu(d_gate.ptr, d_up.ptr, d_act.ptr, I, is_bf16, dev.compute_stream);
          kernels::launch_q4_gemv(base + slot->down_w_off, base + slot->down_s_off, db,
                                  d_act.ptr, d_eout.ptr, H, I, hw->group_size, is_bf16, dev.compute_stream);
        } else {
          kernels::launch_dense_gemm(dev.cublas_lt, dev.cublas_workspace, dev.cublas_workspace_bytes,
                                     base + slot->gate_w_off, xt, d_gate.ptr, I, 1, H, is_bf16, dev.compute_stream);
          kernels::launch_dense_gemm(dev.cublas_lt, dev.cublas_workspace, dev.cublas_workspace_bytes,
                                     base + slot->up_w_off, xt, d_up.ptr, I, 1, H, is_bf16, dev.compute_stream);
          kernels::launch_swiglu(d_gate.ptr, d_up.ptr, d_act.ptr, I, is_bf16, dev.compute_stream);
          kernels::launch_dense_gemm(dev.cublas_lt, dev.cublas_workspace, dev.cublas_workspace_bytes,
                                     base + slot->down_w_off, d_act.ptr, d_eout.ptr, H, 1, I, is_bf16, dev.compute_stream);
        }
        VX_CUDA_CHECK(cudaMemcpyAsync(h_gpu_eout.data(), d_eout.ptr, H * sizeof(uint16_t),
                                      cudaMemcpyDeviceToHost, dev.compute_stream));
        VX_CUDA_CHECK(cudaStreamSynchronize(dev.compute_stream));
        for (int i = 0; i < H; ++i) {
          float v = is_bf16 ? bf16_to_f32_host(h_gpu_eout[static_cast<size_t>(i)])
                            : fp16_to_f32_host(h_gpu_eout[static_cast<size_t>(i)]);
          h_out_f32[static_cast<size_t>(t * H + i)] += wt * v;
        }
      } else {
        // CPU miss path (computed in place in Host RAM + async VRAM promotion)
        cpu_task_outs.emplace_back(static_cast<size_t>(H), 0.0f);
        cpu_task_tok.push_back(t);
        cpu_tasks.push_back({key, h_xf32.data() + static_cast<size_t>(t * H), wt, nullptr});
        cache->promote_async(key, dev.h2d_stream);
      }
    }
  }

  for (size_t i = 0; i < cpu_tasks.size(); ++i) {
    cpu_tasks[i].out_f32 = cpu_task_outs[i].data();
  }
  if (!cpu_tasks.empty()) {
    cache->run_cpu_misses(cpu_tasks);
    VX_CUDA_CHECK(cudaStreamSynchronize(dev.h2d_stream));
    for (size_t i = 0; i < cpu_tasks.size(); ++i) {
      int t = cpu_task_tok[i];
      for (int j = 0; j < H; ++j) {
        h_out_f32[static_cast<size_t>(t * H + j)] += cpu_task_outs[i][static_cast<size_t>(j)];
      }
    }
  }

  std::vector<uint16_t> h_out16(static_cast<size_t>(seq_len * H));
  for (size_t i = 0; i < h_out_f32.size(); ++i) {
    h_out16[i] = is_bf16 ? f32_to_bf16_host(h_out_f32[i]) : f32_to_fp16_host(h_out_f32[i]);
  }
  VX_CUDA_CHECK(cudaMemcpyAsync(out.data, h_out16.data(), h_out16.size() * sizeof(uint16_t),
                                cudaMemcpyHostToDevice, dev.compute_stream));
  VX_CUDA_CHECK(cudaStreamSynchronize(dev.compute_stream));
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
  int src_id = ctx_.device(src_dev).caps.device_id;
  int dst_id = ctx_.device(dst_dev).caps.device_id;
  std::vector<uint8_t> tmp(bytes);
  VX_CUDA_CHECK(cudaSetDevice(src_id));
  VX_CUDA_CHECK(cudaStreamSynchronize(ctx_.device(src_dev).compute_stream));
  VX_CUDA_CHECK(cudaMemcpy(tmp.data(), src_ptr, bytes, cudaMemcpyDeviceToHost));
  VX_CUDA_CHECK(cudaSetDevice(dst_id));
  VX_CUDA_CHECK(cudaMemcpy(dst_ptr, tmp.data(), bytes, cudaMemcpyHostToDevice));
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

  // 1. Attention sub-block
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

    // Zero-copy when KV fits in page 0; otherwise gather pages contiguously
    const void* k_ptr = nullptr;
    const void* v_ptr = nullptr;
    std::unique_ptr<ScopedDeviceBuf> k_cat, v_cat;
    if (kv.pages().size() == 1) {
      k_ptr = kv.pages()[0].d_k;
      v_ptr = kv.pages()[0].d_v;
    } else {
      const size_t tok_bytes = static_cast<size_t>(nkvh * hd) * 2;
      k_cat = std::make_unique<ScopedDeviceBuf>(dev_id, static_cast<size_t>(kv_len) * tok_bytes);
      v_cat = std::make_unique<ScopedDeviceBuf>(dev_id, static_cast<size_t>(kv_len) * tok_bytes);
      size_t off = 0;
      for (const auto& pg : kv.pages()) {
        size_t nb = static_cast<size_t>(pg.len) * tok_bytes;
        VX_CUDA_CHECK(cudaMemcpyAsync(static_cast<uint8_t*>(k_cat->ptr) + off, pg.d_k, nb,
                                      cudaMemcpyDeviceToDevice, stream));
        VX_CUDA_CHECK(cudaMemcpyAsync(static_cast<uint8_t*>(v_cat->ptr) + off, pg.d_v, nb,
                                      cudaMemcpyDeviceToDevice, stream));
        off += nb;
      }
      k_ptr = k_cat->ptr;
      v_ptr = v_cat->ptr;
    }

    kernels::launch_rel_sink_attn(d_q.ptr, k_ptr, v_ptr, nullptr, nullptr, d_attn.ptr,
                                  nqh, nkvh, hd, seq_len, kv_len, 0,
                                  ld.attn_params.scale, is_bf16, stream);

    TensorView tv_attn{d_attn.ptr, dt, {seq_len, nqh * hd}, dev_idx};
    TensorView tv_oproj{d_oproj.ptr, dt, {seq_len, H}, dev_idx};
    qlinear(tv_attn, ld.o_proj, tv_oproj);
    kernels::launch_add_residual(d_hidden, d_oproj.ptr, seq_len * H, is_bf16, stream);
  }

  // 2. MLP / Hybrid MoE sub-block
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
  const bool is_bf16 = (ctx_.device(0).caps.preferred_precision == ComputePrecision::BF16);
  const DType dt = is_bf16 ? DType::BF16 : DType::F16;
  const int H = std::max(1, hidden_size_);
  const size_t seq_h_bytes = static_cast<size_t>(n * H) * 2;
  const int pos_offset = static_cast<int>(st.tokens);

  // Allocate per-device hidden buffer for this sequence length
  const int ngpu = ctx_.num_devices();
  std::vector<std::unique_ptr<ScopedDeviceBuf>> cur_h;
  cur_h.reserve(static_cast<size_t>(ngpu));
  for (int i = 0; i < ngpu; ++i) {
    cur_h.push_back(std::make_unique<ScopedDeviceBuf>(ctx_.device(i).caps.device_id, seq_h_bytes));
  }

  // Embedding lookup on device 0
  VX_CUDA_CHECK(cudaSetDevice(ctx_.device(0).caps.device_id));
  if (embed_tokens_.data && vocab_size_ > 0) {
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

  // Bring last token's hidden state back to device 0 for final norm + lm_head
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
  } else if (embed_tokens_.data && vocab_size_ > 0) {
    QLinearView tied_head;
    tied_head.weight = embed_tokens_;
    tied_head.in_features = H;
    tied_head.out_features = vocab_size_;
    tied_head.q.quantized = false;
    qlinear(tv_fnorm, tied_head, tv_logits);
  }

  VX_CUDA_CHECK(cudaStreamSynchronize(ctx_.device(0).compute_stream));

  // Copy final logits to host F32 for sampling + optional digest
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

  st.tokens += n;
  st.last_token = tokens[n - 1];
}

void GenericModelCuda::prefill(CudaSessionState& st, const uint32_t* tokens, int n, bool append) {
  if (!append) {
    for (auto& kv : st.kv_layers) kv->reset();
    dspark_.reset(st.dspark);
    st.tokens = 0;
    st.last_token = 0;
  }
  forward_tokens(st, tokens, n);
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
      temp = static_cast<float>(sj.get_num("temperature", temp));
      top_p = static_cast<float>(sj.get_num("top_p", top_p));
      top_k = static_cast<int>(sj.get_i64("top_k", top_k));
    }
  }
  const bool is_bf16 = (ctx_.device(0).caps.preferred_precision == ComputePrecision::BF16);
  const DType dt = is_bf16 ? DType::BF16 : DType::F16;

  // If prefill already produced logits for the last prompt token, sample from them on first step,
  // otherwise run a 1-token decode step feeding `st.last_token`.
  if (st.last_logits_f32.empty()) {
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
  // Advance KV + logits with the newly sampled token so the next step is ready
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
  for (size_t l = 0; l < st.kv_layers.size(); ++l) {
    const auto& dev = ctx_.device(layers_[l].device_idx);
    VX_CUDA_CHECK(cudaSetDevice(dev.caps.device_id));
    auto lt = st.kv_layers[l]->save("l" + std::to_string(l), dev.d2h_stream);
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
    VX_CUDA_CHECK(cudaSetDevice(dev.caps.device_id));
    st.kv_layers[l]->load("l" + std::to_string(l), tensors, tok, dev.h2d_stream);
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
