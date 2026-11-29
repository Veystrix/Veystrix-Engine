#include "cuda/weight_loader.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <exception>
#include <stdexcept>
#include <thread>

namespace veystrix::engine::cuda {

namespace {

inline uint16_t f32_to_fp16_bits(float f) {
  __half h = __float2half_rn(f);
  uint16_t bits;
  std::memcpy(&bits, &h, sizeof(bits));
  return bits;
}

inline uint16_t f32_to_bf16_bits(float f) {
  __nv_bfloat16 b = __float2bfloat16_rn(f);
  uint16_t bits;
  std::memcpy(&bits, &b, sizeof(bits));
  return bits;
}

inline uint16_t bf16_to_fp16_bits(uint16_t b) {
  uint32_t u = static_cast<uint32_t>(b) << 16;
  float f;
  std::memcpy(&f, &u, sizeof(f));
  return f32_to_fp16_bits(f);
}

inline float bf16_bits_to_f32(uint16_t b) {
  uint32_t u = static_cast<uint32_t>(b) << 16;
  float f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

inline float fp16_bits_to_f32(uint16_t h) {
  uint32_t sign = (h & 0x8000u) << 16;
  uint32_t exp = (h >> 10) & 0x1Fu;
  uint32_t mant = h & 0x3FFu;
  uint32_t u;
  if (exp == 0) {
    if (mant == 0) {
      u = sign;
    } else {
      exp = 1;
      while ((mant & 0x400u) == 0) {
        mant <<= 1;
        --exp;
      }
      mant &= 0x3FFu;
      u = sign | ((exp + 112u) << 23) | (mant << 13);
    }
  } else if (exp == 31) {
    u = sign | 0x7F800000u | (mant << 13);
  } else {
    u = sign | ((exp + 112u) << 23) | (mant << 13);
  }
  float f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

std::vector<float> decode_to_f32(const std::vector<uint8_t>& buf, DType dt) {
  if (dt == DType::F32) {
    size_t n = buf.size() / 4;
    std::vector<float> out(n);
    std::memcpy(out.data(), buf.data(), n * 4);
    return out;
  }
  if (dt == DType::BF16 || dt == DType::F16) {
    size_t n = buf.size() / 2;
    std::vector<float> out(n);
    const uint16_t* p = reinterpret_cast<const uint16_t*>(buf.data());
    for (size_t i = 0; i < n; ++i) {
      out[i] = (dt == DType::BF16) ? bf16_bits_to_f32(p[i]) : fp16_bits_to_f32(p[i]);
    }
    return out;
  }
  throw std::runtime_error("WeightLoader: cannot decode non-float tensor to F32");
}

}  // namespace

WeightLoader::WeightLoader(const generic::StIndex& index, const generic::Json& recipe,
                           CudaContext* ctx, VramSlab* slab, int device_idx)
    : idx_(index), recipe_(recipe), ctx_(ctx), slab_(slab), device_idx_(device_idx) {}

std::string WeightLoader::expand(const std::string& tmpl, int layer) {
  std::string out = tmpl;
  for (const std::string& needle : {std::string("{layer}"), std::string("{L}")}) {
    size_t pos = 0;
    while ((pos = out.find(needle, pos)) != std::string::npos) {
      out.replace(pos, needle.size(), std::to_string(layer));
    }
  }
  return out;
}

DType WeightLoader::map_st_dtype(const std::string& st_dtype) {
  if (st_dtype == "F32") return DType::F32;
  if (st_dtype == "F16") return DType::F16;
  if (st_dtype == "BF16") return DType::BF16;
  if (st_dtype == "U32") return DType::U32;
  if (st_dtype == "U8" || st_dtype == "I8" || st_dtype == "F8_E4M3") return DType::U8;
  if (st_dtype == "I32") return DType::I32;
  throw std::runtime_error("WeightLoader: unsupported safetensors dtype " + st_dtype);
}

QuantSpec WeightLoader::quant_for(const std::string& module_path) const {
  QuantSpec q;
  if (idx_.has(module_path + ".scales")) {
    q.quantized = true;
  }
  if (recipe_.is_object()) {
    if (recipe_.has("quant") && recipe_.at("quant").is_object()) {
      const auto& qroot = recipe_.at("quant");
      if (qroot.has("default") && qroot.at("default").is_object()) {
        const auto& def = qroot.at("default");
        q.group_size = static_cast<int>(def.get_i64("group_size", q.group_size));
        q.bits = static_cast<int>(def.get_i64("bits", q.bits));
        q.mode = def.get_str("mode", q.mode);
      }
      if (qroot.has("overrides") && qroot.at("overrides").is_object()) {
        const auto& ov = qroot.at("overrides");
        if (ov.has(module_path) && ov.at(module_path).is_object()) {
          const auto& mo = ov.at(module_path);
          q.group_size = static_cast<int>(mo.get_i64("group_size", q.group_size));
          q.bits = static_cast<int>(mo.get_i64("bits", q.bits));
          q.mode = mo.get_str("mode", q.mode);
        }
      }
    } else if (recipe_.has("quantization") && recipe_.at("quantization").is_object()) {
      const auto& qobj = recipe_.at("quantization");
      q.group_size = static_cast<int>(qobj.get_i64("group_size", q.group_size));
      q.bits = static_cast<int>(qobj.get_i64("bits", q.bits));
      q.mode = qobj.get_str("mode", q.mode);
    }
  }
  return q;
}

TensorView WeightLoader::load_tensor_vram(const std::string& name, bool convert_bf16_if_turing) {
  const auto& meta = idx_.at(name);
  std::vector<uint8_t> host_buf(static_cast<size_t>(meta.nbytes));
  idx_.read_raw(name, host_buf.data(), host_buf.size());

  DType dt = map_st_dtype(meta.dtype);
  if (convert_bf16_if_turing && dt == DType::BF16 && ctx_ && ctx_->is_initialized() &&
      ctx_->device(device_idx_).caps.preferred_precision == ComputePrecision::FP16) {
    uint16_t* p = reinterpret_cast<uint16_t*>(host_buf.data());
    size_t n = host_buf.size() / 2;
    for (size_t i = 0; i < n; ++i) p[i] = bf16_to_fp16_bits(p[i]);
    dt = DType::F16;
  }

  void* d_ptr = slab_->alloc(SlabRegion::ResidentCore, host_buf.size());
  if (!d_ptr) {
    throw std::runtime_error("WeightLoader: VRAM slab exhausted loading " + name);
  }
  if (ctx_ && ctx_->is_initialized()) {
    VX_CUDA_CHECK(cudaMemcpy(d_ptr, host_buf.data(), host_buf.size(), cudaMemcpyHostToDevice));
  }

  TensorView tv;
  tv.data = d_ptr;
  tv.dtype = dt;
  tv.shape = meta.shape;
  tv.device_id = device_idx_;
  return tv;
}

TensorView WeightLoader::load_tensor_vram_compute(const std::string& name) {
  const auto& meta = idx_.at(name);
  std::vector<uint8_t> host_buf(static_cast<size_t>(meta.nbytes));
  idx_.read_raw(name, host_buf.data(), host_buf.size());

  DType src_dt = map_st_dtype(meta.dtype);
  bool use_fp16 = ctx_ && ctx_->is_initialized() &&
                  ctx_->device(device_idx_).caps.preferred_precision == ComputePrecision::FP16;
  DType dst_dt = use_fp16 ? DType::F16 : DType::BF16;

  std::vector<uint8_t> out_buf;
  if (src_dt == dst_dt) {
    out_buf = std::move(host_buf);
  } else {
    auto f32 = decode_to_f32(host_buf, src_dt);
    out_buf.resize(f32.size() * 2);
    uint16_t* dst = reinterpret_cast<uint16_t*>(out_buf.data());
    for (size_t i = 0; i < f32.size(); ++i) {
      dst[i] = use_fp16 ? f32_to_fp16_bits(f32[i]) : f32_to_bf16_bits(f32[i]);
    }
  }

  void* d_ptr = slab_->alloc(SlabRegion::ResidentCore, out_buf.size());
  if (!d_ptr) throw std::runtime_error("WeightLoader: VRAM slab exhausted loading " + name);
  if (ctx_ && ctx_->is_initialized()) {
    VX_CUDA_CHECK(cudaMemcpy(d_ptr, out_buf.data(), out_buf.size(), cudaMemcpyHostToDevice));
  }

  TensorView tv;
  tv.data = d_ptr;
  tv.dtype = dst_dt;
  tv.shape = meta.shape;
  tv.device_id = device_idx_;
  return tv;
}

TensorView WeightLoader::load_tensor_vram_f32(const std::string& name) {
  const auto& meta = idx_.at(name);
  std::vector<uint8_t> host_buf(static_cast<size_t>(meta.nbytes));
  idx_.read_raw(name, host_buf.data(), host_buf.size());
  auto f32 = decode_to_f32(host_buf, map_st_dtype(meta.dtype));

  size_t bytes = f32.size() * sizeof(float);
  void* d_ptr = slab_->alloc(SlabRegion::ResidentCore, bytes);
  if (!d_ptr) throw std::runtime_error("WeightLoader: VRAM slab exhausted loading f32 " + name);
  if (ctx_ && ctx_->is_initialized()) {
    VX_CUDA_CHECK(cudaMemcpy(d_ptr, f32.data(), bytes, cudaMemcpyHostToDevice));
  }

  TensorView tv;
  tv.data = d_ptr;
  tv.dtype = DType::F32;
  tv.shape = meta.shape;
  tv.device_id = device_idx_;
  return tv;
}

TensorView WeightLoader::load_baked_sconv_vram(const std::string& name) {
  const auto& meta = idx_.at(name);
  if (meta.shape.size() != 2) {
    throw std::runtime_error("WeightLoader: expected 2D [C, W] for static sconv " + name);
  }
  const int C = static_cast<int>(meta.shape[0]);
  const int W = static_cast<int>(meta.shape[1]);
  std::vector<uint8_t> host_buf(static_cast<size_t>(meta.nbytes));
  idx_.read_raw(name, host_buf.data(), host_buf.size());
  auto f32 = decode_to_f32(host_buf, map_st_dtype(meta.dtype));

  const float inv_norm = 1.0f / std::sqrt(static_cast<float>(W + 1));
  bool use_fp16 = ctx_ && ctx_->is_initialized() &&
                  ctx_->device(device_idx_).caps.preferred_precision == ComputePrecision::FP16;
  std::vector<uint16_t> baked(static_cast<size_t>(C * W));
  for (int c = 0; c < C; ++c) {
    for (int k = 0; k < W; ++k) {
      float v = f32[static_cast<size_t>(c * W + k)];
      if (k == W - 1) v += 1.0f;
      v *= inv_norm;
      baked[static_cast<size_t>(c * W + k)] =
          use_fp16 ? f32_to_fp16_bits(v) : f32_to_bf16_bits(v);
    }
  }

  size_t bytes = baked.size() * sizeof(uint16_t);
  void* d_ptr = slab_->alloc(SlabRegion::ResidentCore, bytes);
  if (!d_ptr) throw std::runtime_error("WeightLoader: VRAM slab exhausted loading sconv " + name);
  if (ctx_ && ctx_->is_initialized()) {
    VX_CUDA_CHECK(cudaMemcpy(d_ptr, baked.data(), bytes, cudaMemcpyHostToDevice));
  }

  TensorView tv;
  tv.data = d_ptr;
  tv.dtype = use_fp16 ? DType::F16 : DType::BF16;
  tv.shape = meta.shape;
  tv.device_id = device_idx_;
  return tv;
}

QLinearView WeightLoader::load_linear_vram(const std::string& module_path) {
  QLinearView ql;
  ql.q = quant_for(module_path);
  const bool is_nvfp4 = (ql.q.mode == "nvfp4");
  ql.weight = load_tensor_vram(module_path + ".weight", !ql.q.quantized);
  if (ql.q.quantized) {
    ql.scales = load_tensor_vram(module_path + ".scales", !is_nvfp4);
    if (idx_.has(module_path + ".biases")) {
      ql.biases = load_tensor_vram(module_path + ".biases", true);
    }
    if (idx_.has(module_path + ".global_scale")) {
      const auto& m = idx_.at(module_path + ".global_scale");
      std::vector<uint8_t> raw(static_cast<size_t>(m.nbytes));
      idx_.read_raw(module_path + ".global_scale", raw.data(), raw.size());
      auto vals = decode_to_f32(raw, map_st_dtype(m.dtype));
      if (!vals.empty()) {
        ql.global_scale = is_nvfp4 ? (vals[0] / 2688.0f) : vals[0];
      }
    }
  }
  if (idx_.has(module_path + ".bias")) {
    ql.bias = load_tensor_vram(module_path + ".bias", true);
  }
  if (ql.weight.shape.size() >= 2) {
    ql.out_features = ql.weight.shape[0];
    const int elem_bits = static_cast<int>(dtype_bytes(ql.weight.dtype) * 8);
    ql.in_features = ql.q.quantized ? (ql.weight.shape[1] * (elem_bits / ql.q.bits)) : ql.weight.shape[1];
  }
  return ql;
}

TensorView WeightLoader::load_norm_vram(const std::string& module_path, bool shift) {
  const std::string name = module_path + ".weight";
  const auto& meta = idx_.at(name);
  std::vector<uint8_t> host_buf(static_cast<size_t>(meta.nbytes));
  idx_.read_raw(name, host_buf.data(), host_buf.size());

  DType dt = map_st_dtype(meta.dtype);
  bool use_fp16 = ctx_ && ctx_->is_initialized() &&
                  ctx_->device(device_idx_).caps.preferred_precision == ComputePrecision::FP16;

  if (shift || dt == DType::F32 || (dt == DType::BF16 && use_fp16) ||
      (dt == DType::F16 && !use_fp16)) {
    auto f32 = decode_to_f32(host_buf, dt);
    std::vector<uint8_t> out_buf(f32.size() * 2);
    uint16_t* p = reinterpret_cast<uint16_t*>(out_buf.data());
    for (size_t i = 0; i < f32.size(); ++i) {
      float v = f32[i] + (shift ? 1.0f : 0.0f);
      p[i] = use_fp16 ? f32_to_fp16_bits(v) : f32_to_bf16_bits(v);
    }
    host_buf = std::move(out_buf);
    dt = use_fp16 ? DType::F16 : DType::BF16;
  }

  void* d_ptr = slab_->alloc(SlabRegion::ResidentCore, host_buf.size());
  if (!d_ptr) throw std::runtime_error("WeightLoader: VRAM slab exhausted loading norm " + name);
  if (ctx_ && ctx_->is_initialized()) {
    VX_CUDA_CHECK(cudaMemcpy(d_ptr, host_buf.data(), host_buf.size(), cudaMemcpyHostToDevice));
  }

  TensorView tv;
  tv.data = d_ptr;
  tv.dtype = dt;
  tv.shape = meta.shape;
  tv.device_id = device_idx_;
  return tv;
}

HostExpertWeights WeightLoader::load_expert_host(int layer, int expert_id,
                                                 const std::string& prefix,
                                                 int hidden_size, int intermediate_size) {
  HostExpertWeights hw;
  hw.key = {layer, expert_id};
  hw.hidden_size = hidden_size;
  hw.intermediate_size = intermediate_size;

  auto read_vec = [&](const std::string& tname, std::vector<uint8_t>& dst) {
    if (!idx_.has(tname)) return;
    const auto& m = idx_.at(tname);
    dst.resize(static_cast<size_t>(m.nbytes));
    idx_.read_raw(tname, dst.data(), dst.size());
  };

  const std::string ep = prefix + "." + std::to_string(expert_id);
  hw.quantized = idx_.has(ep + ".gate_proj.scales");
  read_vec(ep + ".gate_proj.weight", hw.gate_w);
  read_vec(ep + ".gate_proj.scales", hw.gate_s);
  read_vec(ep + ".gate_proj.biases", hw.gate_b);
  read_vec(ep + ".up_proj.weight", hw.up_w);
  read_vec(ep + ".up_proj.scales", hw.up_s);
  read_vec(ep + ".up_proj.biases", hw.up_b);
  read_vec(ep + ".down_proj.weight", hw.down_w);
  read_vec(ep + ".down_proj.scales", hw.down_s);
  read_vec(ep + ".down_proj.biases", hw.down_b);
  return hw;
}

std::vector<HostExpertWeights> WeightLoader::load_stacked_experts_host(
    int layer, const std::string& mlp_prefix, int num_experts,
    int hidden_size, int intermediate_size,
    float gate_softcap, float up_softcap) {
  const std::string w13_p = mlp_prefix + ".experts.w13";
  const std::string w2_p = mlp_prefix + ".experts.w2";
  if (!idx_.has(w13_p + ".weight") || !idx_.has(w2_p + ".weight")) {
    return {};
  }

  const bool use_fp16 = ctx_ && ctx_->is_initialized() &&
                        ctx_->device(device_idx_).caps.preferred_precision == ComputePrecision::FP16;
  const QuantSpec q13 = quant_for(w13_p);
  const QuantSpec q2 = quant_for(w2_p);
  const bool quantized = idx_.has(w13_p + ".scales");
  const bool is_nvfp4_13 = (q13.mode == "nvfp4");
  const bool is_nvfp4_2 = (q2.mode == "nvfp4");

  std::vector<float> gs13(static_cast<size_t>(num_experts), 1.0f);
  std::vector<float> gs2(static_cast<size_t>(num_experts), 1.0f);
  if (idx_.has(w13_p + ".global_scale")) {
    const auto& m = idx_.at(w13_p + ".global_scale");
    std::vector<uint8_t> raw(static_cast<size_t>(m.nbytes));
    idx_.read_raw(w13_p + ".global_scale", raw.data(), raw.size());
    auto vals = decode_to_f32(raw, map_st_dtype(m.dtype));
    const float div = is_nvfp4_13 ? 2688.0f : 1.0f;
    for (int e = 0; e < num_experts && static_cast<size_t>(e) < vals.size(); ++e) {
      gs13[static_cast<size_t>(e)] = vals[static_cast<size_t>(e)] / div;
    }
  }
  if (idx_.has(w2_p + ".global_scale")) {
    const auto& m = idx_.at(w2_p + ".global_scale");
    std::vector<uint8_t> raw(static_cast<size_t>(m.nbytes));
    idx_.read_raw(w2_p + ".global_scale", raw.data(), raw.size());
    auto vals = decode_to_f32(raw, map_st_dtype(m.dtype));
    const float div = is_nvfp4_2 ? 2688.0f : 1.0f;
    for (int e = 0; e < num_experts && static_cast<size_t>(e) < vals.size(); ++e) {
      gs2[static_cast<size_t>(e)] = vals[static_cast<size_t>(e)] / div;
    }
  }

  // Pre-resolve tensor metadata for direct multithreaded pread per expert (zero full-layer copy)
  struct StackedPart {
    const generic::TensorInfo* info = nullptr;
    int fd = -1;
    size_t per_expert = 0;
    bool convert_bf16_to_fp16 = false;
  };
  auto resolve_part = [&](const std::string& name, bool convert_bf16) -> StackedPart {
    StackedPart p;
    p.info = idx_.find(name);
    if (!p.info || num_experts <= 0 || p.info->nbytes <= 0) {
      p.info = nullptr;
      return p;
    }
    p.fd = idx_.load_fd(p.info->shard, p.info->fd);
    p.per_expert = static_cast<size_t>(p.info->nbytes) / static_cast<size_t>(num_experts);
    p.convert_bf16_to_fp16 = (convert_bf16 && map_st_dtype(p.info->dtype) == DType::BF16 && use_fp16);
    return p;
  };

  const StackedPart p_w13_w = resolve_part(w13_p + ".weight", !quantized);
  const StackedPart p_w13_s = resolve_part(w13_p + ".scales", !is_nvfp4_13);
  const StackedPart p_w13_b = resolve_part(w13_p + ".biases", true);
  const StackedPart p_w2_w = resolve_part(w2_p + ".weight", !quantized);
  const StackedPart p_w2_s = resolve_part(w2_p + ".scales", !is_nvfp4_2);
  const StackedPart p_w2_b = resolve_part(w2_p + ".biases", true);

  auto read_expert_part = [&](const StackedPart& p, int e, std::vector<uint8_t>& dst) {
    if (!p.info || p.per_expert == 0) return;
    dst.resize(p.per_expert);
    const int64_t file_off = p.info->offset + static_cast<int64_t>(e) * static_cast<int64_t>(p.per_expert);
    generic::pread_full(p.fd, dst.data(), static_cast<int64_t>(p.per_expert), file_off);
    if (p.convert_bf16_to_fp16) {
      uint16_t* ptr = reinterpret_cast<uint16_t*>(dst.data());
      const size_t n = dst.size() / 2;
      for (size_t i = 0; i < n; ++i) ptr[i] = bf16_to_fp16_bits(ptr[i]);
    }
  };

  std::vector<HostExpertWeights> out(static_cast<size_t>(std::max(0, num_experts)));
  auto worker = [&](int e_begin, int e_end) {
    for (int e = e_begin; e < e_end; ++e) {
      auto& hw = out[static_cast<size_t>(e)];
      hw.key = {layer, e};
      hw.quantized = quantized;
      hw.fused_w13 = true;
      hw.quant_mode = q13.mode;
      hw.group_size = q13.group_size;
      hw.bits = q13.bits;
      hw.hidden_size = hidden_size;
      hw.intermediate_size = intermediate_size;
      hw.is_bf16 = !use_fp16;
      hw.gate_softcap = gate_softcap;
      hw.up_softcap = up_softcap;
      hw.w13_global_scale = gs13[static_cast<size_t>(e)];
      hw.w2_global_scale = gs2[static_cast<size_t>(e)];
      read_expert_part(p_w13_w, e, hw.gate_w);
      read_expert_part(p_w13_s, e, hw.gate_s);
      read_expert_part(p_w13_b, e, hw.gate_b);
      read_expert_part(p_w2_w, e, hw.down_w);
      read_expert_part(p_w2_s, e, hw.down_s);
      read_expert_part(p_w2_b, e, hw.down_b);
    }
  };

  const int hw_threads = std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
  const int n_threads = std::min(num_experts, std::min(hw_threads, 8));
  if (n_threads <= 1) {
    worker(0, num_experts);
  } else {
    std::vector<std::thread> threads;
    std::vector<std::exception_ptr> errors(static_cast<size_t>(n_threads), nullptr);
    threads.reserve(static_cast<size_t>(n_threads));
    const int chunk = (num_experts + n_threads - 1) / n_threads;
    for (int t = 0; t < n_threads; ++t) {
      const int b = t * chunk;
      const int e = std::min(num_experts, b + chunk);
      if (b >= e) break;
      threads.emplace_back([&, t, b, e]() {
        try {
          worker(b, e);
        } catch (...) {
          errors[static_cast<size_t>(t)] = std::current_exception();
        }
      });
    }
    for (auto& th : threads) th.join();
    for (const auto& ep : errors) {
      if (ep) std::rethrow_exception(ep);
    }
  }
  return out;
}

}  // namespace veystrix::engine::cuda