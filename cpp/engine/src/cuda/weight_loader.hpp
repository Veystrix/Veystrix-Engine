#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "cuda/backend_ops.hpp"
#include "cuda/cuda_context.hpp"
#include "cuda/expert_cache.hpp"
#include "cuda/vram_slab.hpp"
#include "generic/json_lite.hpp"
#include "generic/st_index.hpp"

namespace veystrix::engine::cuda {

// Loads safetensors weights (oQ4e affine 4-bit + BF16/FP16/F32) into VRAM Slab or Host RAM,
// automatically converting BF16 -> FP16 on Turing (sm_75) when preferred_precision == FP16.
class WeightLoader {
 public:
  WeightLoader(const generic::StIndex& index, const generic::Json& recipe,
               CudaContext* ctx, VramSlab* slab, int device_idx = 0);

  bool has(const std::string& name) const { return idx_.has(name); }
  QuantSpec quant_for(const std::string& module_path) const;

  // Load a single tensor into VRAM (SlabRegion::ResidentCore).
  TensorView load_tensor_vram(const std::string& name, bool convert_bf16_if_turing = true);

  // Load any F32/BF16/F16 tensor into VRAM converted to the device's compute precision (BF16 or FP16).
  TensorView load_tensor_vram_compute(const std::string& name);

  // Load any F32/BF16/F16 tensor into VRAM converted to F32.
  TensorView load_tensor_vram_f32(const std::string& name);

  // Bake Inkling 2 static 4-tap residual/KV short-conv kernel [C, W] -> (w_head, w_last + 1)/sqrt(W+1)
  // in device compute precision (BF16 or FP16).
  TensorView load_baked_sconv_vram(const std::string& name);

  // Load a quantized or dense linear layer into VRAM.
  QLinearView load_linear_vram(const std::string& module_path);

  // Load RMSNorm weight (+1 shift if `shift == true`) into VRAM as compute dtype.
  TensorView load_norm_vram(const std::string& module_path, bool shift);

  // Load one routed expert's weights (gate/up/down) into Host RAM for ExpertCache.
  HostExpertWeights load_expert_host(int layer, int expert_id,
                                     const std::string& prefix,
                                     int hidden_size, int intermediate_size);

  // Load Inkling 2 Mini stacked 2-projection experts (`experts.w13` + `experts.w2`) into Host RAM.
  std::vector<HostExpertWeights> load_stacked_experts_host(
      int layer, const std::string& mlp_prefix, int num_experts,
      int hidden_size, int intermediate_size,
      float gate_softcap, float up_softcap);

  static std::string expand(const std::string& tmpl, int layer);
  static DType map_st_dtype(const std::string& st_dtype);

 private:
  const generic::StIndex& idx_;
  const generic::Json& recipe_;
  CudaContext* ctx_ = nullptr;
  VramSlab* slab_ = nullptr;
  int device_idx_ = 0;
};

}  // namespace veystrix::engine::cuda
