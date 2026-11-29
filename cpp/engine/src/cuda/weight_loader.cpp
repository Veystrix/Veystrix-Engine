#include "cuda/weight_loader.hpp"

#include <cstring>
#include <stdexcept>

namespace veystrix::engine::cuda {

namespace {

inline uint16_t bf16_to_fp16_bits(uint16_t b) {
  uint32_t u = static_cast<uint32_t>(b) << 16;
  float f;
  std::memcpy(&f, &u, sizeof(f));
  uint32_t bits;
  std::memcpy(&bits, &f, sizeof(bits));
  uint32_t sign = (bits >> 16) & 0x8000u;
  int32_t exp = static_cast<int32_t>((bits >> 23) & 0xFFu) - 127 + 15;
  uint32_t mant = (bits >> 13) & 0x3FFu;
  if (exp <= 0) return static_cast<uint16_t>(sign);
  if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
  return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | mant);
}

inline uint16_t f32_to_bf16_bits(float f) {
  uint32_t u;
  std::memcpy(&u, &f, sizeof(u));
  return static_cast<uint16_t>(u >> 16);
}

inline uint16_t f32_to_fp16_bits(float f) {
  uint32_t bits;
  std::memcpy(&bits, &f, sizeof(bits));
  uint32_t sign = (bits >> 16) & 0x8000u;
  int32_t exp = static_cast<int32_t>((bits >> 23) & 0xFFu) - 127 + 15;
  uint32_t mant = (bits >> 13) & 0x3FFu;
  if (exp <= 0) return static_cast<uint16_t>(sign);
  if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
  return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | mant);
}

inline float bf16_bits_to_f32(uint16_t b) {
  uint32_t u = static_cast<uint32_t>(b) << 16;
  float f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

}  // namespace

WeightLoader::WeightLoader(const generic::StIndex& index, const generic::Json& recipe,
                           CudaContext* ctx, VramSlab* slab, int device_idx)
    : idx_(index), recipe_(recipe), ctx_(ctx), slab_(slab), device_idx_(device_idx) {}

std::string WeightLoader::expand(const std::string& tmpl, int layer) {
  std::string out = tmpl;
  std::string needle = "{layer}";
  size_t pos = 0;
  while ((pos = out.find(needle, pos)) != std::string::npos) {
    out.replace(pos, needle.size(), std::to_string(layer));
  }
  return out;
}

DType WeightLoader::map_st_dtype(const std::string& st_dtype) {
  if (st_dtype == "F32") return DType::F32;
  if (st_dtype == "F16") return DType::F16;
  if (st_dtype == "BF16") return DType::BF16;
  if (st_dtype == "U32") return DType::U32;
  if (st_dtype == "U8") return DType::U8;
  if (st_dtype == "I32") return DType::I32;
  throw std::runtime_error("WeightLoader: unsupported safetensors dtype " + st_dtype);
}

QuantSpec WeightLoader::quant_for(const std::string& module_path) const {
  QuantSpec q;
  if (idx_.has(module_path + ".scales")) {
    q.quantized = true;
  }
  if (recipe_.is_object() && recipe_.has("quantization") && recipe_["quantization"].is_object()) {
    const auto& qobj = recipe_["quantization"];
    if (qobj.has("group_size")) q.group_size = static_cast<int>(qobj["group_size"].as_int());
    if (qobj.has("bits")) q.bits = static_cast<int>(qobj["bits"].as_int());
    if (qobj.has("mode")) q.mode = qobj["mode"].as_string();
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

QLinearView WeightLoader::load_linear_vram(const std::string& module_path) {
  QLinearView ql;
  ql.q = quant_for(module_path);
  ql.weight = load_tensor_vram(module_path + ".weight", !ql.q.quantized);
  if (ql.q.quantized) {
    ql.scales = load_tensor_vram(module_path + ".scales", true);
    if (idx_.has(module_path + ".biases")) {
      ql.biases = load_tensor_vram(module_path + ".biases", true);
    }
  }
  if (idx_.has(module_path + ".bias")) {
    ql.bias = load_tensor_vram(module_path + ".bias", true);
  }
  if (ql.weight.shape.size() >= 2) {
    ql.out_features = ql.weight.shape[0];
    ql.in_features = ql.q.quantized ? (ql.weight.shape[1] * (32 / ql.q.bits)) : ql.weight.shape[1];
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

  if (shift && dt == DType::BF16) {
    uint16_t* p = reinterpret_cast<uint16_t*>(host_buf.data());
    size_t n = host_buf.size() / 2;
    for (size_t i = 0; i < n; ++i) {
      float v = bf16_bits_to_f32(p[i]) + 1.0f;
      p[i] = use_fp16 ? f32_to_fp16_bits(v) : f32_to_bf16_bits(v);
    }
    if (use_fp16) dt = DType::F16;
  } else if (dt == DType::BF16 && use_fp16) {
    uint16_t* p = reinterpret_cast<uint16_t*>(host_buf.data());
    size_t n = host_buf.size() / 2;
    for (size_t i = 0; i < n; ++i) p[i] = bf16_to_fp16_bits(p[i]);
    dt = DType::F16;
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

}  // namespace veystrix::engine::cuda
