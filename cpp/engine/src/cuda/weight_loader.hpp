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

  // Load a quantized or dense linear layer into VRAM.
  QLinearView load_linear_vram(const std::string& module_path);

  // Load RMSNorm weight (+1 shift if `shift == true`) into VRAM as F32 or compute dtype.
  TensorView load_norm_vram(const std::string& module_path, bool shift);

  // Load one routed expert's weights (gate/up/down) into Host RAM for ExpertCache.
  HostExpertWeights load_expert_host(int layer, int expert_id,
                                     const std::string& prefix,
                                     int hidden_size, int intermediate_size);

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
