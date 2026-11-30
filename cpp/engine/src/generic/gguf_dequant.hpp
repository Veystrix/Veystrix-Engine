#pragma once
// Pure C++20 GGUF v2/v3 parser and GGML quantization block dequantizer.
// Zero MLX dependency so it compiles and unit-tests standalone on macOS and Linux.

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

namespace veystrix::engine::generic {

// Matches ggml_type in llama.cpp/ggml/include/ggml.h.
enum class GgmlType : uint32_t {
  F32 = 0,
  F16 = 1,
  Q4_0 = 2,
  Q4_1 = 3,
  Q5_0 = 6,
  Q5_1 = 7,
  Q8_0 = 8,
  Q8_1 = 9,
  Q2_K = 10,
  Q3_K = 11,
  Q4_K = 12,
  Q5_K = 13,
  Q6_K = 14,
  Q8_K = 15,
  IQ2_XXS = 16,
  IQ2_XS = 17,
  IQ3_XXS = 18,
  IQ1_S = 19,
  IQ4_NL = 20,
  IQ3_S = 21,
  IQ2_S = 22,
  IQ4_XS = 23,
  I8 = 24,
  I16 = 25,
  I32 = 26,
  I64 = 27,
  F64 = 28,
  IQ1_M = 29,
  BF16 = 30,
  TQ1_0 = 34,
  TQ2_0 = 35,
  MXFP4 = 39,
  NVFP4 = 40,
  Q1_0 = 41,
  Q2_0 = 42,
  F8_E4M3 = 43,
};

struct GgmlTypeInfo {
  const char* name;
  int block_size;   // elements per block (qk)
  int type_size;    // bytes per block
  bool quantized;
  int target_mlx_bits;  // recommended MLX affine repack bits (4 or 8; 0 = keep dense)
};

const GgmlTypeInfo* ggml_type_info(GgmlType t);
const char* ggml_type_name(GgmlType t);
int64_t ggml_row_nbytes(GgmlType t, int64_t ne0);
int64_t ggml_tensor_nbytes(GgmlType t, const std::vector<int64_t>& shape_row_major);

// IEEE-754 conversions (round-to-nearest-even for fp32 -> bf16).
float fp16_to_fp32(uint16_t h);
uint16_t fp32_to_fp16(float f);
float bf16_to_fp32(uint16_t b);
uint16_t fp32_to_bf16(float f);

// Dequantize one contiguous row of `n` elements (must be a multiple of block_size)
// from GGML block bytes `src` into `dst`.
void dequantize_row_f32(GgmlType t, const void* src, float* dst, int64_t n);
void dequantize_row_bf16(GgmlType t, const void* src, uint16_t* dst, int64_t n);

// Dequantize a full 2D/3D/ND tensor whose innermost dimension is `ne0` and outer product is `nrows`.
void dequantize_rows_f32(GgmlType t, const void* src, float* dst, int64_t nrows, int64_t ne0);
void dequantize_rows_bf16(GgmlType t, const void* src, uint16_t* dst, int64_t nrows, int64_t ne0);

// -----------------------------------------------------------------------------
// GGUF v2/v3 metadata & tensor index (single file or split shards)
// -----------------------------------------------------------------------------
struct GgufTensorEntry {
  std::string name;
  std::string shard_path;
  int shard_idx = 0;
  GgmlType type = GgmlType::F32;
  std::vector<int64_t> shape;  // Row-major (reversed from GGUF's inner-first dims)
  uint64_t file_offset = 0;    // Absolute byte offset in shard_path
  uint64_t nbytes = 0;
};

struct GgufScalar {
  enum Kind { NONE, INT64, UINT64, DOUBLE, BOOL, STRING } kind = NONE;
  int64_t i64 = 0;
  uint64_t u64 = 0;
  double f64 = 0.0;
  bool b = false;
  std::string s;
};

class GgufIndex {
 public:
  // Open a single `.gguf` file or a directory containing primary `.gguf` shard(s).
  // Automatically skips auxiliary `mmproj-*.gguf` and `*-lora.gguf` files when scanning a directory.
  explicit GgufIndex(const std::string& path);

  // Lightweight probe: returns general.architecture (e.g. "inkling2_loop") or empty string if not GGUF.
  static std::string probe_architecture(const std::string& path);
  static bool is_gguf_path(const std::string& path);
  static std::vector<std::string> resolve_shards(const std::string& path);

  const std::vector<std::string>& shards() const { return shards_; }
  const std::vector<GgufTensorEntry>& tensors() const { return tensors_; }
  const GgufTensorEntry* find(const std::string& name) const;
  bool has(const std::string& name) const { return find(name) != nullptr; }

  std::string architecture() const { return meta_str("general.architecture", ""); }
  std::string meta_str(const std::string& key, const std::string& def = "") const;
  int64_t meta_i64(const std::string& key, int64_t def = 0) const;
  double meta_f64(const std::string& key, double def = 0.0) const;
  bool meta_bool(const std::string& key, bool def = false) const;
  bool has_meta(const std::string& key) const { return meta_.count(key) > 0; }

 private:
  void parse_shard(int shard_idx, const std::string& filepath, bool keep_meta);

  std::vector<std::string> shards_;
  std::vector<GgufTensorEntry> tensors_;
  std::unordered_map<std::string, size_t> by_name_;
  std::unordered_map<std::string, GgufScalar> meta_;
};

}  // namespace veystrix::engine::generic
