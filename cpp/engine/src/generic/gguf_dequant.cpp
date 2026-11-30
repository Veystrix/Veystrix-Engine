#include "generic/gguf_dequant.hpp"
#include "generic/gguf_iq_tables.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <regex>
#include <stdexcept>

namespace veystrix::engine::generic {

namespace {

constexpr int kQK_K = 256;
constexpr int kKScaleSize = 12;

inline uint16_t rd_u16(const uint8_t* p) {
  uint16_t v;
  std::memcpy(&v, p, sizeof(v));
  return v;
}

inline uint32_t rd_u32(const uint8_t* p) {
  uint32_t v;
  std::memcpy(&v, p, sizeof(v));
  return v;
}

inline float rd_f32(const uint8_t* p) {
  float v;
  std::memcpy(&v, p, sizeof(v));
  return v;
}

// IEEE-754 UE4M3 (unsigned, bias 7) divided by 2 (because kvalues_fp4 is doubled).
inline float ue4m3_to_fp32_half(uint8_t b) {
  const uint32_t exp = (b >> 3) & 0x0Fu;
  const uint32_t man = b & 0x07u;
  if (exp == 0) {
    // Subnormal: (man / 8) * 2^-6, times 0.5 for doubled fp4 table = man * 2^-10
    return static_cast<float>(man) * (1.0f / 1024.0f);
  }
  if (exp == 15 && man == 7) {
    return 0.0f;  // NaN guard
  }
  // Normal: (1 + man/8) * 2^(exp - 7) * 0.5 = (8 + man) * 2^(exp - 11)
  return std::ldexp(static_cast<float>(8u + man), static_cast<int>(exp) - 11);
}

// E8M0 scale divided by 2 (because kvalues_fp4 is doubled).
inline float e8m0_to_fp32_half(uint8_t e) {
  if (e < 2) {
    // Match GGML_E8M0_TO_FP32_HALF: e=0 -> 2^-127 (subnormal min/2), e=1 -> 2^-127
    uint32_t bits = (e == 0) ? 0x00200000u : 0x00400000u;
    float out;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
  }
  uint32_t bits = static_cast<uint32_t>(e - 1) << 23;
  float out;
  std::memcpy(&out, &bits, sizeof(out));
  return out;
}

// IEEE FP8 E4M3FN -> FP32.
inline float f8_e4m3_to_fp32(uint8_t b) {
  const float sign = (b & 0x80u) ? -1.0f : 1.0f;
  const uint32_t exp = (b >> 3) & 0x0Fu;
  const uint32_t man = b & 0x07u;
  if (exp == 0) return sign * static_cast<float>(man) * (1.0f / 512.0f);
  if (exp == 15 && man == 7) return 0.0f;
  return sign * std::ldexp(static_cast<float>(8u + man), static_cast<int>(exp) - 10);
}

// Unpack 6-bit scale and min for Q4_K / Q5_K (from ggml get_scale_min_k4).
inline void get_scale_min_k4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
  if (j < 4) {
    d = q[j] & 63;
    m = q[j + 4] & 63;
  } else {
    d = (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4);
    m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
  }
}

std::string ascii_lower(std::string s) {
  for (char& c : s) {
    if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
  }
  return s;
}

bool is_auxiliary_gguf(const std::string& filename_lower) {
  if (filename_lower.rfind("mmproj", 0) == 0 || filename_lower.find("mmproj") != std::string::npos)
    return true;
  if (filename_lower.find("lora") != std::string::npos) return true;
  if (filename_lower.find("imatrix") != std::string::npos) return true;
  if (filename_lower.rfind("dspark-", 0) == 0) return true;
  return false;
}

// Buffered streaming reader for GGUF headers (avoids loading gigabytes into RAM).
class FileReader {
 public:
  explicit FileReader(const std::string& path) : f_(path, std::ios::binary), path_(path) {
    if (!f_) throw std::runtime_error("gguf: cannot open " + path);
  }

  uint64_t tell() { return pos_; }

  void read_bytes(void* dst, size_t n) {
    if (n == 0) return;
    f_.read(reinterpret_cast<char*>(dst), static_cast<std::streamsize>(n));
    if (!f_) throw std::runtime_error("gguf: unexpected EOF in " + path_);
    pos_ += n;
  }

  void skip_bytes(uint64_t n) {
    if (n == 0) return;
    f_.seekg(static_cast<std::streamoff>(n), std::ios::cur);
    if (!f_) throw std::runtime_error("gguf: seek failed in " + path_);
    pos_ += n;
  }

  template <typename T>
  T read() {
    T v{};
    read_bytes(&v, sizeof(T));
    return v;
  }

  std::string read_string() {
    const uint64_t n = read<uint64_t>();
    if (n > (uint64_t{64} << 20))
      throw std::runtime_error("gguf: implausible string length in " + path_);
    std::string s(static_cast<size_t>(n), '\0');
    if (n > 0) read_bytes(s.data(), static_cast<size_t>(n));
    return s;
  }

  void skip_string() {
    const uint64_t n = read<uint64_t>();
    skip_bytes(n);
  }

 private:
  std::ifstream f_;
  std::string path_;
  uint64_t pos_ = 0;
};

constexpr uint32_t kGgufTypeUint8 = 0;
constexpr uint32_t kGgufTypeInt8 = 1;
constexpr uint32_t kGgufTypeUint16 = 2;
constexpr uint32_t kGgufTypeInt16 = 3;
constexpr uint32_t kGgufTypeUint32 = 4;
constexpr uint32_t kGgufTypeInt32 = 5;
constexpr uint32_t kGgufTypeFloat32 = 6;
constexpr uint32_t kGgufTypeBool = 7;
constexpr uint32_t kGgufTypeString = 8;
constexpr uint32_t kGgufTypeArray = 9;
constexpr uint32_t kGgufTypeUint64 = 10;
constexpr uint32_t kGgufTypeInt64 = 11;
constexpr uint32_t kGgufTypeFloat64 = 12;

size_t gguf_scalar_size(uint32_t vtype) {
  switch (vtype) {
    case kGgufTypeUint8:
    case kGgufTypeInt8:
    case kGgufTypeBool:
      return 1;
    case kGgufTypeUint16:
    case kGgufTypeInt16:
      return 2;
    case kGgufTypeUint32:
    case kGgufTypeInt32:
    case kGgufTypeFloat32:
      return 4;
    case kGgufTypeUint64:
    case kGgufTypeInt64:
    case kGgufTypeFloat64:
      return 8;
    default:
      return 0;
  }
}

void skip_gguf_value(FileReader& r, uint32_t vtype) {
  if (vtype == kGgufTypeString) {
    r.skip_string();
    return;
  }
  if (vtype == kGgufTypeArray) {
    const uint32_t etype = r.read<uint32_t>();
    const uint64_t len = r.read<uint64_t>();
    const size_t esz = gguf_scalar_size(etype);
    if (esz > 0) {
      r.skip_bytes(len * esz);
    } else if (etype == kGgufTypeString) {
      for (uint64_t i = 0; i < len; ++i) r.skip_string();
    } else {
      for (uint64_t i = 0; i < len; ++i) skip_gguf_value(r, etype);
    }
    return;
  }
  const size_t sz = gguf_scalar_size(vtype);
  if (sz == 0) throw std::runtime_error("gguf: unsupported metadata value type " + std::to_string(vtype));
  r.skip_bytes(sz);
}

GgufScalar read_gguf_scalar_or_skip(FileReader& r, uint32_t vtype) {
  GgufScalar out;
  switch (vtype) {
    case kGgufTypeUint8:
      out.kind = GgufScalar::UINT64;
      out.u64 = r.read<uint8_t>();
      return out;
    case kGgufTypeInt8:
      out.kind = GgufScalar::INT64;
      out.i64 = r.read<int8_t>();
      return out;
    case kGgufTypeUint16:
      out.kind = GgufScalar::UINT64;
      out.u64 = r.read<uint16_t>();
      return out;
    case kGgufTypeInt16:
      out.kind = GgufScalar::INT64;
      out.i64 = r.read<int16_t>();
      return out;
    case kGgufTypeUint32:
      out.kind = GgufScalar::UINT64;
      out.u64 = r.read<uint32_t>();
      return out;
    case kGgufTypeInt32:
      out.kind = GgufScalar::INT64;
      out.i64 = r.read<int32_t>();
      return out;
    case kGgufTypeUint64:
      out.kind = GgufScalar::UINT64;
      out.u64 = r.read<uint64_t>();
      return out;
    case kGgufTypeInt64:
      out.kind = GgufScalar::INT64;
      out.i64 = r.read<int64_t>();
      return out;
    case kGgufTypeFloat32:
      out.kind = GgufScalar::DOUBLE;
      out.f64 = static_cast<double>(r.read<float>());
      return out;
    case kGgufTypeFloat64:
      out.kind = GgufScalar::DOUBLE;
      out.f64 = r.read<double>();
      return out;
    case kGgufTypeBool:
      out.kind = GgufScalar::BOOL;
      out.b = (r.read<uint8_t>() != 0);
      return out;
    case kGgufTypeString:
      out.kind = GgufScalar::STRING;
      out.s = r.read_string();
      return out;
    case kGgufTypeArray:
      skip_gguf_value(r, vtype);
      return out;
    default:
      throw std::runtime_error("gguf: unknown metadata type " + std::to_string(vtype));
  }
}

}  // namespace

const GgmlTypeInfo* ggml_type_info(GgmlType t) {
  static const std::unordered_map<uint32_t, GgmlTypeInfo> kTable = {
      {static_cast<uint32_t>(GgmlType::F32), {"F32", 1, 4, false, 0}},
      {static_cast<uint32_t>(GgmlType::F16), {"F16", 1, 2, false, 0}},
      {static_cast<uint32_t>(GgmlType::BF16), {"BF16", 1, 2, false, 0}},
      {static_cast<uint32_t>(GgmlType::Q4_0), {"Q4_0", 32, 18, true, 4}},
      {static_cast<uint32_t>(GgmlType::Q4_1), {"Q4_1", 32, 20, true, 4}},
      {static_cast<uint32_t>(GgmlType::Q5_0), {"Q5_0", 32, 22, true, 8}},
      {static_cast<uint32_t>(GgmlType::Q5_1), {"Q5_1", 32, 24, true, 8}},
      {static_cast<uint32_t>(GgmlType::Q8_0), {"Q8_0", 32, 34, true, 8}},
      {static_cast<uint32_t>(GgmlType::Q8_1), {"Q8_1", 32, 36, true, 8}},
      {static_cast<uint32_t>(GgmlType::Q2_K), {"Q2_K", 256, 84, true, 4}},
      {static_cast<uint32_t>(GgmlType::Q3_K), {"Q3_K", 256, 110, true, 4}},
      {static_cast<uint32_t>(GgmlType::Q4_K), {"Q4_K", 256, 144, true, 4}},
      {static_cast<uint32_t>(GgmlType::Q5_K), {"Q5_K", 256, 176, true, 8}},
      {static_cast<uint32_t>(GgmlType::Q6_K), {"Q6_K", 256, 210, true, 8}},
      {static_cast<uint32_t>(GgmlType::Q8_K), {"Q8_K", 256, 292, true, 8}},
      {static_cast<uint32_t>(GgmlType::IQ2_XXS), {"IQ2_XXS", 256, 66, true, 4}},
      {static_cast<uint32_t>(GgmlType::IQ2_XS), {"IQ2_XS", 256, 74, true, 4}},
      {static_cast<uint32_t>(GgmlType::IQ3_XXS), {"IQ3_XXS", 256, 98, true, 4}},
      {static_cast<uint32_t>(GgmlType::IQ1_S), {"IQ1_S", 256, 50, true, 4}},
      {static_cast<uint32_t>(GgmlType::IQ4_NL), {"IQ4_NL", 32, 18, true, 4}},
      {static_cast<uint32_t>(GgmlType::IQ3_S), {"IQ3_S", 256, 110, true, 4}},
      {static_cast<uint32_t>(GgmlType::IQ2_S), {"IQ2_S", 256, 82, true, 4}},
      {static_cast<uint32_t>(GgmlType::IQ4_XS), {"IQ4_XS", 256, 136, true, 4}},
      {static_cast<uint32_t>(GgmlType::I8), {"I8", 1, 1, false, 0}},
      {static_cast<uint32_t>(GgmlType::I16), {"I16", 1, 2, false, 0}},
      {static_cast<uint32_t>(GgmlType::I32), {"I32", 1, 4, false, 0}},
      {static_cast<uint32_t>(GgmlType::I64), {"I64", 1, 8, false, 0}},
      {static_cast<uint32_t>(GgmlType::F64), {"F64", 1, 8, false, 0}},
      {static_cast<uint32_t>(GgmlType::IQ1_M), {"IQ1_M", 256, 56, true, 4}},
      {static_cast<uint32_t>(GgmlType::TQ1_0), {"TQ1_0", 256, 54, true, 4}},
      {static_cast<uint32_t>(GgmlType::TQ2_0), {"TQ2_0", 256, 66, true, 4}},
      {static_cast<uint32_t>(GgmlType::MXFP4), {"MXFP4", 32, 17, true, 4}},
      {static_cast<uint32_t>(GgmlType::NVFP4), {"NVFP4", 64, 36, true, 4}},
      {static_cast<uint32_t>(GgmlType::Q1_0), {"Q1_0", 128, 18, true, 4}},
      {static_cast<uint32_t>(GgmlType::Q2_0), {"Q2_0", 64, 18, true, 4}},
      {static_cast<uint32_t>(GgmlType::F8_E4M3), {"F8_E4M3", 1, 1, true, 8}},
  };
  auto it = kTable.find(static_cast<uint32_t>(t));
  return it == kTable.end() ? nullptr : &it->second;
}

const char* ggml_type_name(GgmlType t) {
  const GgmlTypeInfo* info = ggml_type_info(t);
  return info ? info->name : "UNKNOWN";
}

int64_t ggml_row_nbytes(GgmlType t, int64_t ne0) {
  const GgmlTypeInfo* info = ggml_type_info(t);
  if (!info) throw std::runtime_error("gguf: unsupported ggml_type " + std::to_string(static_cast<uint32_t>(t)));
  if (ne0 < 0 || (ne0 % info->block_size) != 0)
    throw std::runtime_error("gguf: row length " + std::to_string(ne0) + " not divisible by block size " +
                             std::to_string(info->block_size) + " for " + info->name);
  return (ne0 / info->block_size) * info->type_size;
}

int64_t ggml_tensor_nbytes(GgmlType t, const std::vector<int64_t>& shape_row_major) {
  if (shape_row_major.empty()) return 0;
  int64_t rows = 1;
  for (size_t i = 0; i + 1 < shape_row_major.size(); ++i) rows *= shape_row_major[i];
  return rows * ggml_row_nbytes(t, shape_row_major.back());
}

float fp16_to_fp32(uint16_t h) {
  const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
  const uint32_t exp = (h >> 10) & 0x1Fu;
  const uint32_t man = h & 0x03FFu;
  uint32_t bits = 0;
  if (exp == 0) {
    if (man == 0) {
      bits = sign;
    } else {
      uint32_t m = man;
      int32_t e = -14;
      while ((m & 0x0400u) == 0) {
        m <<= 1;
        --e;
      }
      m &= 0x03FFu;
      bits = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
    }
  } else if (exp == 31) {
    bits = sign | 0x7F800000u | (man << 13);
  } else {
    bits = sign | ((exp + 112u) << 23) | (man << 13);
  }
  float f;
  std::memcpy(&f, &bits, sizeof(f));
  return f;
}

uint16_t fp32_to_fp16(float f) {
  uint32_t bits;
  std::memcpy(&bits, &f, sizeof(bits));
  const uint16_t sign = static_cast<uint16_t>((bits >> 16) & 0x8000u);
  const int32_t exp = static_cast<int32_t>((bits >> 23) & 0xFFu) - 127;
  const uint32_t man = bits & 0x007FFFFFu;
  if (exp > 15) return static_cast<uint16_t>(sign | 0x7C00u);
  if (exp < -14) {
    if (exp < -24) return sign;
    const uint32_t m = (0x00800000u | man) >> static_cast<uint32_t>(-14 - exp + 13);
    return static_cast<uint16_t>(sign | m);
  }
  const uint16_t hexp = static_cast<uint16_t>((exp + 15) << 10);
  const uint16_t hman = static_cast<uint16_t>((man + 0x00001000u) >> 13);
  return static_cast<uint16_t>(sign | hexp | hman);
}

float bf16_to_fp32(uint16_t b) {
  uint32_t bits = static_cast<uint32_t>(b) << 16;
  float f;
  std::memcpy(&f, &bits, sizeof(f));
  return f;
}

uint16_t fp32_to_bf16(float f) {
  uint32_t bits;
  std::memcpy(&bits, &f, sizeof(bits));
  if ((bits & 0x7FFFFFFFu) > 0x7F800000u) {
    return static_cast<uint16_t>((bits >> 16) | 0x0040u);  // quiet NaN
  }
  const uint32_t rounding = 0x7FFFu + ((bits >> 16) & 1u);
  return static_cast<uint16_t>((bits + rounding) >> 16);
}

void dequantize_row_f32(GgmlType t, const void* src, float* dst, int64_t n) {
  const auto* p = static_cast<const uint8_t*>(src);
  using namespace gguf_tables;

  switch (t) {
    case GgmlType::F32:
      std::memcpy(dst, p, static_cast<size_t>(n) * sizeof(float));
      return;

    case GgmlType::F16:
      for (int64_t i = 0; i < n; ++i) dst[i] = fp16_to_fp32(rd_u16(p + i * 2));
      return;

    case GgmlType::BF16:
      for (int64_t i = 0; i < n; ++i) dst[i] = bf16_to_fp32(rd_u16(p + i * 2));
      return;

    case GgmlType::F8_E4M3:
      for (int64_t i = 0; i < n; ++i) dst[i] = f8_e4m3_to_fp32(p[i]);
      return;

    case GgmlType::Q4_0: {
      const int64_t nb = n / 32;
      for (int64_t b = 0; b < nb; ++b, p += 18, dst += 32) {
        const float d = fp16_to_fp32(rd_u16(p));
        const uint8_t* qs = p + 2;
        for (int j = 0; j < 16; ++j) {
          dst[j] = static_cast<float>(static_cast<int>(qs[j] & 0x0F) - 8) * d;
          dst[j + 16] = static_cast<float>(static_cast<int>(qs[j] >> 4) - 8) * d;
        }
      }
      return;
    }

    case GgmlType::Q4_1: {
      const int64_t nb = n / 32;
      for (int64_t b = 0; b < nb; ++b, p += 20, dst += 32) {
        const float d = fp16_to_fp32(rd_u16(p));
        const float m = fp16_to_fp32(rd_u16(p + 2));
        const uint8_t* qs = p + 4;
        for (int j = 0; j < 16; ++j) {
          dst[j] = static_cast<float>(qs[j] & 0x0F) * d + m;
          dst[j + 16] = static_cast<float>(qs[j] >> 4) * d + m;
        }
      }
      return;
    }

    case GgmlType::Q5_0: {
      const int64_t nb = n / 32;
      for (int64_t b = 0; b < nb; ++b, p += 22, dst += 32) {
        const float d = fp16_to_fp32(rd_u16(p));
        const uint32_t qh = rd_u32(p + 2);
        const uint8_t* qs = p + 6;
        for (int j = 0; j < 16; ++j) {
          const uint8_t xh_0 = static_cast<uint8_t>(((qh >> j) << 4) & 0x10u);
          const uint8_t xh_1 = static_cast<uint8_t>((qh >> (j + 12)) & 0x10u);
          const int32_t x0 = static_cast<int32_t>((qs[j] & 0x0Fu) | xh_0) - 16;
          const int32_t x1 = static_cast<int32_t>((qs[j] >> 4) | xh_1) - 16;
          dst[j] = static_cast<float>(x0) * d;
          dst[j + 16] = static_cast<float>(x1) * d;
        }
      }
      return;
    }

    case GgmlType::Q5_1: {
      const int64_t nb = n / 32;
      for (int64_t b = 0; b < nb; ++b, p += 24, dst += 32) {
        const float d = fp16_to_fp32(rd_u16(p));
        const float m = fp16_to_fp32(rd_u16(p + 2));
        const uint32_t qh = rd_u32(p + 4);
        const uint8_t* qs = p + 8;
        for (int j = 0; j < 16; ++j) {
          const uint8_t xh_0 = static_cast<uint8_t>(((qh >> j) << 4) & 0x10u);
          const uint8_t xh_1 = static_cast<uint8_t>((qh >> (j + 12)) & 0x10u);
          const int32_t x0 = static_cast<int32_t>((qs[j] & 0x0Fu) | xh_0);
          const int32_t x1 = static_cast<int32_t>((qs[j] >> 4) | xh_1);
          dst[j] = static_cast<float>(x0) * d + m;
          dst[j + 16] = static_cast<float>(x1) * d + m;
        }
      }
      return;
    }

    case GgmlType::Q8_0: {
      const int64_t nb = n / 32;
      for (int64_t b = 0; b < nb; ++b, p += 34, dst += 32) {
        const float d = fp16_to_fp32(rd_u16(p));
        const auto* qs = reinterpret_cast<const int8_t*>(p + 2);
        for (int j = 0; j < 32; ++j) dst[j] = static_cast<float>(qs[j]) * d;
      }
      return;
    }

    case GgmlType::Q2_0: {
      // block_q2_0: f16 d + uint8_t qs[16], QK2_0 = 64 (00=-1, 01=0, 10=+1, 11=+2)
      const int64_t nb = n / 64;
      for (int64_t b = 0; b < nb; ++b, p += 18, dst += 64) {
        const float d = fp16_to_fp32(rd_u16(p));
        const uint8_t* qs = p + 2;
        for (int j = 0; j < 64; ++j) {
          const uint8_t q = (qs[j >> 2] >> ((j & 3) * 2)) & 0x03u;
          dst[j] = static_cast<float>(static_cast<int>(q) - 1) * d;
        }
      }
      return;
    }

    case GgmlType::Q2_K: {
      // scales[16], qs[64], d (f16), dmin (f16)
      const int64_t nb = n / kQK_K;
      for (int64_t b = 0; b < nb; ++b, p += 84) {
        const uint8_t* scales = p;
        const uint8_t* q = p + 16;
        const float d = fp16_to_fp32(rd_u16(p + 80));
        const float dmin = fp16_to_fp32(rd_u16(p + 82));
        int is = 0;
        for (int n0 = 0; n0 < kQK_K; n0 += 128) {
          int shift = 0;
          for (int j = 0; j < 4; ++j) {
            uint8_t sc = scales[is++];
            float dl = d * static_cast<float>(sc & 0x0F);
            float ml = dmin * static_cast<float>(sc >> 4);
            for (int l = 0; l < 16; ++l) *dst++ = dl * static_cast<float>((q[l] >> shift) & 3) - ml;
            sc = scales[is++];
            dl = d * static_cast<float>(sc & 0x0F);
            ml = dmin * static_cast<float>(sc >> 4);
            for (int l = 0; l < 16; ++l) *dst++ = dl * static_cast<float>((q[l + 16] >> shift) & 3) - ml;
            shift += 2;
          }
          q += 32;
        }
      }
      return;
    }

    case GgmlType::Q3_K: {
      // hmask[32], qs[64], scales[12], d (f16)
      const int64_t nb = n / kQK_K;
      constexpr uint32_t kmask1 = 0x03030303u;
      constexpr uint32_t kmask2 = 0x0F0F0F0Fu;
      for (int64_t b = 0; b < nb; ++b, p += 110) {
        const uint8_t* hm = p;
        const uint8_t* q = p + 32;
        uint32_t aux[4];
        std::memcpy(aux, p + 96, 12);
        const uint32_t tmp = aux[2];
        aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
        aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
        aux[0] = (aux[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
        aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);
        const auto* scales = reinterpret_cast<const int8_t*>(aux);
        const float d_all = fp16_to_fp32(rd_u16(p + 108));
        int is = 0;
        uint8_t m = 1;
        for (int n0 = 0; n0 < kQK_K; n0 += 128) {
          int shift = 0;
          for (int j = 0; j < 4; ++j) {
            float dl = d_all * static_cast<float>(scales[is++] - 32);
            for (int l = 0; l < 16; ++l) {
              *dst++ = dl * static_cast<float>(static_cast<int8_t>((q[l] >> shift) & 3) - ((hm[l] & m) ? 0 : 4));
            }
            dl = d_all * static_cast<float>(scales[is++] - 32);
            for (int l = 0; l < 16; ++l) {
              *dst++ = dl * static_cast<float>(static_cast<int8_t>((q[l + 16] >> shift) & 3) -
                                               ((hm[l + 16] & m) ? 0 : 4));
            }
            shift += 2;
            m <<= 1;
          }
          q += 32;
        }
      }
      return;
    }

    case GgmlType::Q4_K: {
      // d (f16), dmin (f16), scales[12], qs[128]
      const int64_t nb = n / kQK_K;
      for (int64_t b = 0; b < nb; ++b, p += 144) {
        const float d = fp16_to_fp32(rd_u16(p));
        const float min = fp16_to_fp32(rd_u16(p + 2));
        const uint8_t* scales = p + 4;
        const uint8_t* q = p + 16;
        int is = 0;
        for (int j = 0; j < kQK_K; j += 64) {
          uint8_t sc, m;
          get_scale_min_k4(is + 0, scales, sc, m);
          const float d1 = d * sc;
          const float m1 = min * m;
          get_scale_min_k4(is + 1, scales, sc, m);
          const float d2 = d * sc;
          const float m2 = min * m;
          for (int l = 0; l < 32; ++l) *dst++ = d1 * static_cast<float>(q[l] & 0x0F) - m1;
          for (int l = 0; l < 32; ++l) *dst++ = d2 * static_cast<float>(q[l] >> 4) - m2;
          q += 32;
          is += 2;
        }
      }
      return;
    }

    case GgmlType::Q5_K: {
      // d (f16), dmin (f16), scales[12], qh[32], qs[128]
      const int64_t nb = n / kQK_K;
      for (int64_t b = 0; b < nb; ++b, p += 176) {
        const float d = fp16_to_fp32(rd_u16(p));
        const float min = fp16_to_fp32(rd_u16(p + 2));
        const uint8_t* scales = p + 4;
        const uint8_t* qh = p + 16;
        const uint8_t* ql = p + 48;
        int is = 0;
        uint8_t u1 = 1, u2 = 2;
        for (int j = 0; j < kQK_K; j += 64) {
          uint8_t sc, m;
          get_scale_min_k4(is + 0, scales, sc, m);
          const float d1 = d * sc;
          const float m1 = min * m;
          get_scale_min_k4(is + 1, scales, sc, m);
          const float d2 = d * sc;
          const float m2 = min * m;
          for (int l = 0; l < 32; ++l)
            *dst++ = d1 * static_cast<float>((ql[l] & 0x0F) + ((qh[l] & u1) ? 16 : 0)) - m1;
          for (int l = 0; l < 32; ++l)
            *dst++ = d2 * static_cast<float>((ql[l] >> 4) + ((qh[l] & u2) ? 16 : 0)) - m2;
          ql += 32;
          is += 2;
          u1 <<= 2;
          u2 <<= 2;
        }
      }
      return;
    }

    case GgmlType::Q6_K: {
      // ql[128], qh[64], int8_t scales[16], d (f16)
      const int64_t nb = n / kQK_K;
      for (int64_t b = 0; b < nb; ++b, p += 210) {
        const uint8_t* ql = p;
        const uint8_t* qh = p + 128;
        const auto* sc = reinterpret_cast<const int8_t*>(p + 192);
        const float d = fp16_to_fp32(rd_u16(p + 208));
        for (int n0 = 0; n0 < kQK_K; n0 += 128) {
          for (int l = 0; l < 32; ++l) {
            const int is = l / 16;
            const int8_t q1 = static_cast<int8_t>((ql[l + 0] & 0x0F) | (((qh[l] >> 0) & 3) << 4)) - 32;
            const int8_t q2 = static_cast<int8_t>((ql[l + 32] & 0x0F) | (((qh[l] >> 2) & 3) << 4)) - 32;
            const int8_t q3 = static_cast<int8_t>((ql[l + 0] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
            const int8_t q4 = static_cast<int8_t>((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
            dst[l + 0] = d * sc[is + 0] * q1;
            dst[l + 32] = d * sc[is + 2] * q2;
            dst[l + 64] = d * sc[is + 4] * q3;
            dst[l + 96] = d * sc[is + 6] * q4;
          }
          dst += 128;
          ql += 64;
          qh += 32;
          sc += 8;
        }
      }
      return;
    }

    case GgmlType::IQ4_NL: {
      // d (f16), qs[16]
      const int64_t nb = n / 32;
      for (int64_t b = 0; b < nb; ++b, p += 18, dst += 32) {
        const float d = fp16_to_fp32(rd_u16(p));
        const uint8_t* qs = p + 2;
        for (int j = 0; j < 16; ++j) {
          dst[j] = d * static_cast<float>(kvalues_iq4nl[qs[j] & 0x0F]);
          dst[j + 16] = d * static_cast<float>(kvalues_iq4nl[qs[j] >> 4]);
        }
      }
      return;
    }

    case GgmlType::IQ4_XS: {
      // d (f16), uint16_t scales_h, uint8_t scales_l[4], uint8_t qs[128]
      const int64_t nb = n / kQK_K;
      for (int64_t b = 0; b < nb; ++b, p += 136) {
        const float d = fp16_to_fp32(rd_u16(p));
        const uint16_t scales_h = rd_u16(p + 2);
        const uint8_t* scales_l = p + 4;
        const uint8_t* qs = p + 8;
        for (int ib = 0; ib < kQK_K / 32; ++ib) {
          const int ls = ((scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0F) | (((scales_h >> (2 * ib)) & 3) << 4);
          const float dl = d * static_cast<float>(ls - 32);
          for (int j = 0; j < 16; ++j) {
            dst[j] = dl * static_cast<float>(kvalues_iq4nl[qs[j] & 0x0F]);
            dst[j + 16] = dl * static_cast<float>(kvalues_iq4nl[qs[j] >> 4]);
          }
          dst += 32;
          qs += 16;
        }
      }
      return;
    }

    case GgmlType::IQ3_S: {
      // d (f16), qs[64], qh[8], signs[32], scales[4]
      const int64_t nb = n / kQK_K;
      for (int64_t b = 0; b < nb; ++b, p += 110) {
        const float d = fp16_to_fp32(rd_u16(p));
        const uint8_t* qs = p + 2;
        const uint8_t* qh = p + 66;
        const uint8_t* signs = p + 74;
        const uint8_t* scales = p + 106;
        for (int ib32 = 0; ib32 < kQK_K / 32; ib32 += 2) {
          const float db1 = d * static_cast<float>(1 + 2 * (scales[ib32 / 2] & 0x0F));
          const float db2 = d * static_cast<float>(1 + 2 * (scales[ib32 / 2] >> 4));
          for (int l = 0; l < 4; ++l) {
            const uint32_t g1 = iq3s_grid[qs[2 * l + 0] | ((qh[0] << (8 - 2 * l)) & 256)];
            const uint32_t g2 = iq3s_grid[qs[2 * l + 1] | ((qh[0] << (7 - 2 * l)) & 256)];
            const auto* grid1 = reinterpret_cast<const uint8_t*>(&g1);
            const auto* grid2 = reinterpret_cast<const uint8_t*>(&g2);
            for (int j = 0; j < 4; ++j) {
              dst[j + 0] = db1 * static_cast<float>(grid1[j]) * ((signs[l] & kmask_iq2xs[j + 0]) ? -1.0f : 1.0f);
              dst[j + 4] = db1 * static_cast<float>(grid2[j]) * ((signs[l] & kmask_iq2xs[j + 4]) ? -1.0f : 1.0f);
            }
            dst += 8;
          }
          qs += 8;
          signs += 4;
          for (int l = 0; l < 4; ++l) {
            const uint32_t g1 = iq3s_grid[qs[2 * l + 0] | ((qh[1] << (8 - 2 * l)) & 256)];
            const uint32_t g2 = iq3s_grid[qs[2 * l + 1] | ((qh[1] << (7 - 2 * l)) & 256)];
            const auto* grid1 = reinterpret_cast<const uint8_t*>(&g1);
            const auto* grid2 = reinterpret_cast<const uint8_t*>(&g2);
            for (int j = 0; j < 4; ++j) {
              dst[j + 0] = db2 * static_cast<float>(grid1[j]) * ((signs[l] & kmask_iq2xs[j + 0]) ? -1.0f : 1.0f);
              dst[j + 4] = db2 * static_cast<float>(grid2[j]) * ((signs[l] & kmask_iq2xs[j + 4]) ? -1.0f : 1.0f);
            }
            dst += 8;
          }
          qh += 2;
          qs += 8;
          signs += 4;
        }
      }
      return;
    }

    case GgmlType::IQ3_XXS: {
      // d (f16), qs[96] (64 grid indices + 32 scale/sign bytes)
      const int64_t nb = n / kQK_K;
      for (int64_t b = 0; b < nb; ++b, p += 98) {
        const float d = fp16_to_fp32(rd_u16(p));
        const uint8_t* qs = p + 2;
        const uint8_t* scales_and_signs = qs + kQK_K / 4;
        for (int ib32 = 0; ib32 < kQK_K / 32; ++ib32) {
          const uint32_t aux32 = rd_u32(scales_and_signs + 4 * ib32);
          const float db = d * (0.5f + static_cast<float>(aux32 >> 28)) * 0.5f;
          for (int l = 0; l < 4; ++l) {
            const uint8_t signs = ksigns_iq2xs[(aux32 >> (7 * l)) & 127];
            const uint32_t g1 = iq3xxs_grid[qs[2 * l + 0]];
            const uint32_t g2 = iq3xxs_grid[qs[2 * l + 1]];
            const auto* grid1 = reinterpret_cast<const uint8_t*>(&g1);
            const auto* grid2 = reinterpret_cast<const uint8_t*>(&g2);
            for (int j = 0; j < 4; ++j) {
              dst[j + 0] = db * static_cast<float>(grid1[j]) * ((signs & kmask_iq2xs[j + 0]) ? -1.0f : 1.0f);
              dst[j + 4] = db * static_cast<float>(grid2[j]) * ((signs & kmask_iq2xs[j + 4]) ? -1.0f : 1.0f);
            }
            dst += 8;
          }
          qs += 8;
        }
      }
      return;
    }

    case GgmlType::IQ2_XXS: {
      // d (f16), uint16_t qs[32] (64 bytes)
      const int64_t nb = n / kQK_K;
      for (int64_t b = 0; b < nb; ++b, p += 66) {
        const float d = fp16_to_fp32(rd_u16(p));
        const uint8_t* qbase = p + 2;
        for (int ib32 = 0; ib32 < kQK_K / 32; ++ib32) {
          uint32_t aux32[2];
          std::memcpy(aux32, qbase + 8 * ib32, 8);
          const auto* aux8 = reinterpret_cast<const uint8_t*>(aux32);
          const float db = d * (0.5f + static_cast<float>(aux32[1] >> 28)) * 0.25f;
          for (int l = 0; l < 4; ++l) {
            const uint64_t g = iq2xxs_grid[aux8[l]];
            const auto* grid = reinterpret_cast<const uint8_t*>(&g);
            const uint8_t signs = ksigns_iq2xs[(aux32[1] >> (7 * l)) & 127];
            for (int j = 0; j < 8; ++j) {
              dst[j] = db * static_cast<float>(grid[j]) * ((signs & kmask_iq2xs[j]) ? -1.0f : 1.0f);
            }
            dst += 8;
          }
        }
      }
      return;
    }

    case GgmlType::IQ2_XS: {
      // d (f16), uint16_t qs[32] (64 bytes), uint8_t scales[8]
      const int64_t nb = n / kQK_K;
      for (int64_t b = 0; b < nb; ++b, p += 74) {
        const float d = fp16_to_fp32(rd_u16(p));
        const uint8_t* qbase = p + 2;
        const uint8_t* scales = p + 66;
        for (int ib32 = 0; ib32 < kQK_K / 32; ++ib32) {
          const float db0 = d * (0.5f + static_cast<float>(scales[ib32] & 0x0F)) * 0.25f;
          const float db1 = d * (0.5f + static_cast<float>(scales[ib32] >> 4)) * 0.25f;
          for (int l = 0; l < 4; ++l) {
            const uint16_t qv = rd_u16(qbase + 2 * (4 * ib32 + l));
            const uint64_t g = iq2xs_grid[qv & 511];
            const auto* grid = reinterpret_cast<const uint8_t*>(&g);
            const uint8_t signs = ksigns_iq2xs[qv >> 9];
            const float db = (l < 2) ? db0 : db1;
            for (int j = 0; j < 8; ++j) {
              dst[j] = db * static_cast<float>(grid[j]) * ((signs & kmask_iq2xs[j]) ? -1.0f : 1.0f);
            }
            dst += 8;
          }
        }
      }
      return;
    }

    case GgmlType::IQ2_S: {
      // d (f16), qs[64] (32 grid + 32 signs), qh[8], scales[8]
      const int64_t nb = n / kQK_K;
      for (int64_t b = 0; b < nb; ++b, p += 82) {
        const float d = fp16_to_fp32(rd_u16(p));
        const uint8_t* qs = p + 2;
        const uint8_t* signs = qs + 32;
        const uint8_t* qh = p + 66;
        const uint8_t* scales = p + 74;
        for (int ib32 = 0; ib32 < kQK_K / 32; ++ib32) {
          const float db0 = d * (0.5f + static_cast<float>(scales[ib32] & 0x0F)) * 0.25f;
          const float db1 = d * (0.5f + static_cast<float>(scales[ib32] >> 4)) * 0.25f;
          for (int l = 0; l < 4; ++l) {
            const uint32_t idx = qs[l] | ((static_cast<uint32_t>(qh[ib32]) << (8 - 2 * l)) & 0x300u);
            const uint64_t g = iq2s_grid[idx];
            const auto* grid = reinterpret_cast<const uint8_t*>(&g);
            const float db = (l < 2) ? db0 : db1;
            for (int j = 0; j < 8; ++j) {
              dst[j] = db * static_cast<float>(grid[j]) * ((signs[l] & kmask_iq2xs[j]) ? -1.0f : 1.0f);
            }
            dst += 8;
          }
          qs += 4;
          signs += 4;
        }
      }
      return;
    }

    case GgmlType::MXFP4: {
      // uint8_t e, uint8_t qs[16], QK=32
      const int64_t nb = n / 32;
      for (int64_t b = 0; b < nb; ++b, p += 17, dst += 32) {
        const float d = e8m0_to_fp32_half(p[0]);
        const uint8_t* qs = p + 1;
        for (int j = 0; j < 16; ++j) {
          dst[j] = static_cast<float>(kvalues_mxfp4[qs[j] & 0x0F]) * d;
          dst[j + 16] = static_cast<float>(kvalues_mxfp4[qs[j] >> 4]) * d;
        }
      }
      return;
    }

    case GgmlType::NVFP4: {
      // uint8_t d[4], uint8_t qs[32], QK=64 (4 sub-blocks of 16)
      const int64_t nb = n / 64;
      for (int64_t b = 0; b < nb; ++b, p += 36, dst += 64) {
        const uint8_t* ds = p;
        const uint8_t* qs = p + 4;
        for (int s = 0; s < 4; ++s) {
          const float d = ue4m3_to_fp32_half(ds[s]);
          float* yb = dst + s * 16;
          const uint8_t* qb = qs + s * 8;
          for (int j = 0; j < 8; ++j) {
            yb[j] = static_cast<float>(kvalues_fp4[qb[j] & 0x0F]) * d;
            yb[j + 8] = static_cast<float>(kvalues_fp4[qb[j] >> 4]) * d;
          }
        }
      }
      return;
    }

    default:
      throw std::runtime_error("gguf: dequantization not implemented for ggml_type " +
                               std::string(ggml_type_name(t)) + " (" +
                               std::to_string(static_cast<uint32_t>(t)) + ")");
  }
}

void dequantize_row_bf16(GgmlType t, const void* src, uint16_t* dst, int64_t n) {
  if (t == GgmlType::BF16) {
    std::memcpy(dst, src, static_cast<size_t>(n) * sizeof(uint16_t));
    return;
  }
  thread_local std::vector<float> tmp;
  if (static_cast<int64_t>(tmp.size()) < n) tmp.resize(static_cast<size_t>(n));
  dequantize_row_f32(t, src, tmp.data(), n);
  for (int64_t i = 0; i < n; ++i) dst[i] = fp32_to_bf16(tmp[static_cast<size_t>(i)]);
}

void dequantize_rows_f32(GgmlType t, const void* src, float* dst, int64_t nrows, int64_t ne0) {
  const int64_t row_bytes = ggml_row_nbytes(t, ne0);
  const auto* p = static_cast<const uint8_t*>(src);
  for (int64_t r = 0; r < nrows; ++r) {
    dequantize_row_f32(t, p + r * row_bytes, dst + r * ne0, ne0);
  }
}

void dequantize_rows_bf16(GgmlType t, const void* src, uint16_t* dst, int64_t nrows, int64_t ne0) {
  const int64_t row_bytes = ggml_row_nbytes(t, ne0);
  const auto* p = static_cast<const uint8_t*>(src);
  if (t == GgmlType::BF16) {
    std::memcpy(dst, p, static_cast<size_t>(nrows) * static_cast<size_t>(ne0) * sizeof(uint16_t));
    return;
  }
  thread_local std::vector<float> tmp;
  if (static_cast<int64_t>(tmp.size()) < ne0) tmp.resize(static_cast<size_t>(ne0));
  for (int64_t r = 0; r < nrows; ++r) {
    dequantize_row_f32(t, p + r * row_bytes, tmp.data(), ne0);
    uint16_t* out = dst + r * ne0;
    for (int64_t i = 0; i < ne0; ++i) out[i] = fp32_to_bf16(tmp[static_cast<size_t>(i)]);
  }
}

// -----------------------------------------------------------------------------
// GgufIndex implementation
// -----------------------------------------------------------------------------

std::vector<std::string> GgufIndex::resolve_shards(const std::string& path) {
  namespace fs = std::filesystem;
  std::error_code ec;
  fs::path p(path);
  if (!fs::exists(p, ec)) return {};

  auto check_split_siblings = [](const fs::path& file) -> std::vector<std::string> {
    const std::string name = file.filename().string();
    static const std::regex split_re(R"(^(.*)-(\d{5})-of-(\d{5})\.gguf$)", std::regex::icase);
    std::smatch m;
    if (!std::regex_match(name, m, split_re)) {
      return {file.string()};
    }
    const std::string stem = m[1].str();
    const int total = std::stoi(m[3].str());
    std::vector<std::string> out;
    out.reserve(static_cast<size_t>(total));
    for (int i = 1; i <= total; ++i) {
      char buf[32];
      std::snprintf(buf, sizeof(buf), "-%05d-of-%05d.gguf", i, total);
      fs::path cand = file.parent_path() / (stem + buf);
      if (!fs::exists(cand)) {
        throw std::runtime_error("gguf: missing split shard " + cand.string());
      }
      out.push_back(cand.string());
    }
    return out;
  };

  if (fs::is_regular_file(p, ec)) {
    if (ascii_lower(p.extension().string()) != ".gguf") return {};
    return check_split_siblings(p);
  }

  if (!fs::is_directory(p, ec)) return {};
  std::vector<fs::path> primaries;
  for (const auto& entry : fs::directory_iterator(p, ec)) {
    if (!entry.is_regular_file(ec)) continue;
    const fs::path ep = entry.path();
    if (ascii_lower(ep.extension().string()) != ".gguf") continue;
    if (is_auxiliary_gguf(ascii_lower(ep.filename().string()))) continue;
    primaries.push_back(ep);
  }
  if (primaries.empty()) return {};
  std::sort(primaries.begin(), primaries.end());

  // If split shards exist for the first primary, return the full sorted split set.
  static const std::regex split_re(R"(^(.*)-(\d{5})-of-(\d{5})\.gguf$)", std::regex::icase);
  std::smatch m;
  const std::string first_name = primaries[0].filename().string();
  if (std::regex_match(first_name, m, split_re)) {
    return check_split_siblings(primaries[0]);
  }
  // Otherwise, if a directory holds a single primary GGUF (the standard case), use it.
  // If multiple independent quants live in the same directory, prefer Q4_K / first sorted.
  if (primaries.size() == 1) return {primaries[0].string()};
  for (const auto& cand : primaries) {
    const std::string low = ascii_lower(cand.filename().string());
    if (low.find("q4_k") != std::string::npos) return {cand.string()};
  }
  return {primaries[0].string()};
}

bool GgufIndex::is_gguf_path(const std::string& path) {
  try {
    return !resolve_shards(path).empty();
  } catch (...) {
    return false;
  }
}

std::string GgufIndex::probe_architecture(const std::string& path) {
  try {
    auto shards = resolve_shards(path);
    if (shards.empty()) return "";
    FileReader r(shards[0]);
    char magic[4];
    r.read_bytes(magic, 4);
    if (std::memcmp(magic, "GGUF", 4) != 0) return "";
    const uint32_t ver = r.read<uint32_t>();
    if (ver < 2 || ver > 3) return "";
    (void)r.read<uint64_t>();  // tensor_count
    const uint64_t kv_count = r.read<uint64_t>();
    for (uint64_t i = 0; i < kv_count; ++i) {
      const std::string key = r.read_string();
      const uint32_t vtype = r.read<uint32_t>();
      if (key == "general.architecture" && vtype == kGgufTypeString) {
        return r.read_string();
      }
      skip_gguf_value(r, vtype);
    }
    return "";
  } catch (...) {
    return "";
  }
}

GgufIndex::GgufIndex(const std::string& path) {
  shards_ = resolve_shards(path);
  if (shards_.empty()) throw std::runtime_error("gguf: no .gguf model files found at " + path);
  for (size_t i = 0; i < shards_.size(); ++i) {
    parse_shard(static_cast<int>(i), shards_[i], /*keep_meta=*/i == 0);
  }
}

void GgufIndex::parse_shard(int shard_idx, const std::string& filepath, bool keep_meta) {
  FileReader r(filepath);
  char magic[4];
  r.read_bytes(magic, 4);
  if (std::memcmp(magic, "GGUF", 4) != 0)
    throw std::runtime_error("gguf: invalid magic in " + filepath);
  const uint32_t version = r.read<uint32_t>();
  if (version < 2 || version > 3)
    throw std::runtime_error("gguf: unsupported version " + std::to_string(version) + " in " + filepath);
  const uint64_t n_tensors = r.read<uint64_t>();
  const uint64_t n_kv = r.read<uint64_t>();

  uint64_t alignment = 32;
  for (uint64_t i = 0; i < n_kv; ++i) {
    const std::string key = r.read_string();
    const uint32_t vtype = r.read<uint32_t>();
    if (key == "general.alignment") {
      GgufScalar sc = read_gguf_scalar_or_skip(r, vtype);
      if (sc.kind == GgufScalar::UINT64 && sc.u64 > 0) alignment = sc.u64;
      else if (sc.kind == GgufScalar::INT64 && sc.i64 > 0) alignment = static_cast<uint64_t>(sc.i64);
      if (keep_meta && sc.kind != GgufScalar::NONE) meta_[key] = std::move(sc);
    } else if (keep_meta && vtype != kGgufTypeArray) {
      GgufScalar sc = read_gguf_scalar_or_skip(r, vtype);
      if (sc.kind != GgufScalar::NONE) meta_[key] = std::move(sc);
    } else {
      skip_gguf_value(r, vtype);
    }
  }

  struct RawInfo {
    std::string name;
    std::vector<int64_t> shape;
    GgmlType type;
    uint64_t rel_offset;
  };
  std::vector<RawInfo> raw;
  raw.reserve(static_cast<size_t>(n_tensors));
  for (uint64_t i = 0; i < n_tensors; ++i) {
    RawInfo info;
    info.name = r.read_string();
    const uint32_t n_dims = r.read<uint32_t>();
    if (n_dims > 8) throw std::runtime_error("gguf: invalid tensor ndims in " + filepath);
    std::vector<int64_t> ggml_dims(n_dims);
    for (uint32_t d = 0; d < n_dims; ++d) ggml_dims[d] = static_cast<int64_t>(r.read<uint64_t>());
    // Reverse GGML inner-first dims [ne0, ne1, ...] -> row-major [..., ne1, ne0].
    info.shape.assign(ggml_dims.rbegin(), ggml_dims.rend());
    info.type = static_cast<GgmlType>(r.read<uint32_t>());
    info.rel_offset = r.read<uint64_t>();
    raw.push_back(std::move(info));
  }

  const uint64_t header_end = r.tell();
  const uint64_t rem = header_end % alignment;
  const uint64_t data_offset = rem == 0 ? header_end : (header_end + (alignment - rem));

  for (auto& info : raw) {
    GgufTensorEntry e;
    e.name = std::move(info.name);
    e.shard_path = filepath;
    e.shard_idx = shard_idx;
    e.type = info.type;
    e.shape = std::move(info.shape);
    e.file_offset = data_offset + info.rel_offset;
    e.nbytes = static_cast<uint64_t>(ggml_tensor_nbytes(e.type, e.shape));
    by_name_[e.name] = tensors_.size();
    tensors_.push_back(std::move(e));
  }
}

const GgufTensorEntry* GgufIndex::find(const std::string& name) const {
  auto it = by_name_.find(name);
  return it == by_name_.end() ? nullptr : &tensors_[it->second];
}

std::string GgufIndex::meta_str(const std::string& key, const std::string& def) const {
  auto it = meta_.find(key);
  if (it == meta_.end() || it->second.kind != GgufScalar::STRING) return def;
  return it->second.s;
}

int64_t GgufIndex::meta_i64(const std::string& key, int64_t def) const {
  auto it = meta_.find(key);
  if (it == meta_.end()) return def;
  if (it->second.kind == GgufScalar::INT64) return it->second.i64;
  if (it->second.kind == GgufScalar::UINT64) return static_cast<int64_t>(it->second.u64);
  return def;
}

double GgufIndex::meta_f64(const std::string& key, double def) const {
  auto it = meta_.find(key);
  if (it == meta_.end()) return def;
  if (it->second.kind == GgufScalar::DOUBLE) return it->second.f64;
  if (it->second.kind == GgufScalar::INT64) return static_cast<double>(it->second.i64);
  if (it->second.kind == GgufScalar::UINT64) return static_cast<double>(it->second.u64);
  return def;
}

bool GgufIndex::meta_bool(const std::string& key, bool def) const {
  auto it = meta_.find(key);
  if (it == meta_.end() || it->second.kind != GgufScalar::BOOL) return def;
  return it->second.b;
}

}  // namespace veystrix::engine::generic
