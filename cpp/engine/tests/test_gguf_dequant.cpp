// Standalone CPU-only unit test for GGUF v2/v3 parsing and GGML block dequantization.
#include "generic/gguf_dequant.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace veystrix::engine::generic;

namespace {

int g_failures = 0;

void check(bool cond, const char* msg) {
  if (!cond) {
    std::cerr << "FAIL: " << msg << "\n";
    ++g_failures;
  }
}

void check_near(float got, float exp, float tol, const char* msg) {
  if (!std::isfinite(got) || std::fabs(got - exp) > tol) {
    std::cerr << "FAIL: " << msg << " (got=" << got << ", expected=" << exp
              << ", tol=" << tol << ")\n";
    ++g_failures;
  }
}

// Helper to build a valid synthetic GGUF binary file.
struct GgufWriter {
  std::vector<uint8_t> buf;

  void u8(uint8_t v) { buf.push_back(v); }
  void u32(uint32_t v) {
    for (int i = 0; i < 4; ++i) buf.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xFF));
  }
  void i32(int32_t v) { u32(static_cast<uint32_t>(v)); }
  void u64(uint64_t v) {
    for (int i = 0; i < 8; ++i) buf.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xFF));
  }
  void f32(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, 4);
    u32(u);
  }
  void str(const std::string& s) {
    u64(s.size());
    buf.insert(buf.end(), s.begin(), s.end());
  }
  void kv_str(const std::string& k, const std::string& v) {
    str(k);
    u32(8);  // GGUF_TYPE_STRING
    str(v);
  }
  void kv_u32(const std::string& k, uint32_t v) {
    str(k);
    u32(4);  // GGUF_TYPE_UINT32
    u32(v);
  }
  void kv_f32(const std::string& k, float v) {
    str(k);
    u32(6);  // GGUF_TYPE_FLOAT32
    f32(v);
  }
  void kv_bool(const std::string& k, bool v) {
    str(k);
    u32(7);  // GGUF_TYPE_BOOL
    u8(v ? 1 : 0);
  }
  void kv_str_arr(const std::string& k, const std::vector<std::string>& vals) {
    str(k);
    u32(9);  // GGUF_TYPE_ARRAY
    u32(8);  // elem string
    u64(vals.size());
    for (const auto& v : vals) str(v);
  }
  void align(size_t a) {
    while (buf.size() % a != 0) buf.push_back(0);
  }
  void raw(const void* p, size_t n) {
    const auto* b = static_cast<const uint8_t*>(p);
    buf.insert(buf.end(), b, b + n);
  }
};

void test_float_conversions() {
  check_near(fp16_to_fp32(fp32_to_fp16(0.0f)), 0.0f, 1e-6f, "fp16 zero");
  check_near(fp16_to_fp32(fp32_to_fp16(1.0f)), 1.0f, 1e-6f, "fp16 one");
  check_near(fp16_to_fp32(fp32_to_fp16(-3.5f)), -3.5f, 1e-3f, "fp16 -3.5");
  check_near(fp16_to_fp32(fp32_to_fp16(0.00001f)), 0.00001f, 2e-6f, "fp16 subnormal");

  check_near(bf16_to_fp32(fp32_to_bf16(0.0f)), 0.0f, 1e-6f, "bf16 zero");
  check_near(bf16_to_fp32(fp32_to_bf16(1.5f)), 1.5f, 1e-6f, "bf16 1.5");
  check_near(bf16_to_fp32(fp32_to_bf16(-42.25f)), -42.25f, 0.2f, "bf16 -42.25");
}

void test_basic_quants() {
  // Q4_0: 32 elems, d=0.5, qs[i]=0x91 -> lo=1-8=-7 (-3.5), hi=9-8=1 (+0.5)
  {
    uint8_t blk[18]{};
    uint16_t d = fp32_to_fp16(0.5f);
    std::memcpy(blk, &d, 2);
    std::memset(blk + 2, 0x91, 16);
    float out[32]{};
    dequantize_row_f32(GgmlType::Q4_0, blk, out, 32);
    check_near(out[0], -3.5f, 1e-3f, "Q4_0 lo");
    check_near(out[16], 0.5f, 1e-3f, "Q4_0 hi");
  }

  // Q4_1: d=0.25, m=1.0, qs[i]=0x42 -> lo=2*0.25+1=1.5, hi=4*0.25+1=2.0
  {
    uint8_t blk[20]{};
    uint16_t d = fp32_to_fp16(0.25f), m = fp32_to_fp16(1.0f);
    std::memcpy(blk, &d, 2);
    std::memcpy(blk + 2, &m, 2);
    std::memset(blk + 4, 0x42, 16);
    float out[32]{};
    dequantize_row_f32(GgmlType::Q4_1, blk, out, 32);
    check_near(out[0], 1.5f, 1e-3f, "Q4_1 lo");
    check_near(out[16], 2.0f, 1e-3f, "Q4_1 hi");
  }

  // Q5_0: d=0.5, qh=0x00010001 (bit 0 and bit 16 set), qs[0]=0x21
  // lo = (1 | 16) - 16 = 1 -> +0.5; hi = (2 | 16) - 16 = 2 -> +1.0
  {
    uint8_t blk[22]{};
    uint16_t d = fp32_to_fp16(0.5f);
    uint32_t qh = (1u << 0) | (1u << 16);
    std::memcpy(blk, &d, 2);
    std::memcpy(blk + 2, &qh, 4);
    blk[6] = 0x21;
    float out[32]{};
    dequantize_row_f32(GgmlType::Q5_0, blk, out, 32);
    check_near(out[0], 0.5f, 1e-3f, "Q5_0 lo");
    check_near(out[16], 1.0f, 1e-3f, "Q5_0 hi");
  }

  // Q8_0: d=0.125, qs[j] = j - 16
  {
    uint8_t blk[34]{};
    uint16_t d = fp32_to_fp16(0.125f);
    std::memcpy(blk, &d, 2);
    for (int j = 0; j < 32; ++j) blk[2 + j] = static_cast<uint8_t>(static_cast<int8_t>(j - 16));
    float out[32]{};
    dequantize_row_f32(GgmlType::Q8_0, blk, out, 32);
    check_near(out[0], -2.0f, 1e-3f, "Q8_0[0]");
    check_near(out[16], 0.0f, 1e-5f, "Q8_0[16]");
    check_near(out[31], 15.0f * 0.125f, 1e-3f, "Q8_0[31]");
  }

  // Q2_0 (GGML type 42, used in Inkling-2-Mini-Uncensored-AD-IQ2_M.gguf):
  // 64 elems, 18 bytes: fp16 d + 16 bytes of 2-bit quants (0->-1, 1->0, 2->+1, 3->+2).
  {
    uint8_t blk[18]{};
    uint16_t d = fp32_to_fp16(2.0f);
    std::memcpy(blk, &d, 2);
    // byte 0 = 0b11_10_01_00 = 0xE4 (matches llama.cpp byte_index = j/4, bit_offset = (j%4)*2):
    //   out[0] = ((0xE4 >> 0) & 3) - 1 = -1 -> -2.0
    //   out[1] = ((0xE4 >> 2) & 3) - 1 =  0 ->  0.0
    //   out[2] = ((0xE4 >> 4) & 3) - 1 = +1 -> +2.0
    //   out[3] = ((0xE4 >> 6) & 3) - 1 = +2 -> +4.0
    blk[2] = 0xE4;
    float out[64]{};
    dequantize_row_f32(GgmlType::Q2_0, blk, out, 64);
    check_near(out[0], -2.0f, 1e-3f, "Q2_0[0]");
    check_near(out[1], 0.0f, 1e-5f, "Q2_0[1]");
    check_near(out[2], 2.0f, 1e-3f, "Q2_0[2]");
    check_near(out[3], 4.0f, 1e-3f, "Q2_0[3]");
  }

  // Q4_K (used in Inkling-2-Mini-Uncensored-AD-Q4_K.gguf): 256 elems, 144 bytes.
  {
    uint8_t blk[144]{};
    uint16_t d = fp32_to_fp16(0.5f), dmin = fp32_to_fp16(0.25f);
    std::memcpy(blk, &d, 2);
    std::memcpy(blk + 2, &dmin, 2);
    // scales[0..3]: sc[0]=2, sc[1]=3, m[0]=1, m[1]=2
    blk[4 + 0] = 2;
    blk[4 + 1] = 3;
    blk[4 + 4] = 1;
    blk[4 + 5] = 2;
    // qs[0] = 0x54: first 32 get lo=4 -> d*2*4 - dmin*1 = 4.0 - 0.25 = 3.75
    // next 32 get hi=5 -> d*3*5 - dmin*2 = 7.5 - 0.5 = 7.0
    blk[16 + 0] = 0x54;
    float out[256]{};
    dequantize_row_f32(GgmlType::Q4_K, blk, out, 256);
    check_near(out[0], 3.75f, 1e-2f, "Q4_K[0]");
    check_near(out[32], 7.0f, 1e-2f, "Q4_K[32]");
  }

  // Q6_K: 256 elems, 210 bytes.
  {
    uint8_t blk[210]{};
    uint16_t d = fp32_to_fp16(1.0f);
    std::memcpy(blk + 208, &d, 2);
    // scales at offset 192..207: set sc[0] = 2
    blk[192] = 2;
    // ql[0] = 0x05 (lo=5), qh[0] = 0x01 (bits 0..1 = 1 -> +16), q = 21 - 32 = -11 -> -22.0
    blk[0] = 0x05;
    blk[128] = 0x01;
    float out[256]{};
    dequantize_row_f32(GgmlType::Q6_K, blk, out, 256);
    check_near(out[0], -22.0f, 1e-2f, "Q6_K[0]");
  }

  // IQ4_NL (used in AD-IQ3_S & AD-IQ2_M): 32 elems, 18 bytes.
  {
    uint8_t blk[18]{};
    uint16_t d = fp32_to_fp16(0.5f);
    std::memcpy(blk, &d, 2);
    // kvalues_iq4nl[0] = -127, kvalues_iq4nl[15] = 113
    blk[2] = 0xF0;  // lo=0 -> -127*0.5=-63.5, hi=15 -> 113*0.5=56.5
    float out[32]{};
    dequantize_row_f32(GgmlType::IQ4_NL, blk, out, 32);
    check_near(out[0], -63.5f, 1e-2f, "IQ4_NL lo");
    check_near(out[16], 56.5f, 1e-2f, "IQ4_NL hi");
  }
}

void test_all_types_finite_and_bf16() {
  // Smoke-test EVERY supported GGML type for valid info, non-crashing F32 and BF16 dequantization.
  const GgmlType types[] = {
      GgmlType::F32,     GgmlType::F16,    GgmlType::BF16,    GgmlType::F8_E4M3,
      GgmlType::Q4_0,    GgmlType::Q4_1,   GgmlType::Q5_0,    GgmlType::Q5_1,
      GgmlType::Q8_0,    GgmlType::Q2_0,   GgmlType::Q2_K,    GgmlType::Q3_K,
      GgmlType::Q4_K,    GgmlType::Q5_K,   GgmlType::Q6_K,    GgmlType::IQ4_NL,
      GgmlType::IQ4_XS,  GgmlType::IQ3_S,  GgmlType::IQ3_XXS, GgmlType::IQ2_XXS,
      GgmlType::IQ2_XS,  GgmlType::IQ2_S,  GgmlType::MXFP4,   GgmlType::NVFP4,
  };
  for (GgmlType t : types) {
    const GgmlTypeInfo* info = ggml_type_info(t);
    check(info != nullptr, "type_info non-null");
    if (!info) continue;
    const int64_t ne0 = 256;
    const int64_t nrows = 3;
    const int64_t row_bytes = ggml_row_nbytes(t, ne0);
    check(row_bytes == (ne0 / info->block_size) * info->type_size, "row_nbytes formula");
    std::vector<uint8_t> src(static_cast<size_t>(nrows * row_bytes), 0);
    // Put non-zero finite pattern (valid FP16/F32/BF16 zero or small byte patterns)
    if (t == GgmlType::IQ3_S || t == GgmlType::IQ2_XXS || t == GgmlType::IQ2_XS ||
        t == GgmlType::IQ2_S || t == GgmlType::IQ3_XXS || t == GgmlType::Q2_K ||
        t == GgmlType::Q3_K || t == GgmlType::Q4_K || t == GgmlType::Q5_K) {
      // Set leading fp16 d = 1.0 in every 256-elem block
      uint16_t one = fp32_to_fp16(1.0f);
      for (int64_t r = 0; r < nrows; ++r) {
        std::memcpy(src.data() + r * row_bytes, &one, 2);
      }
    }
    std::vector<float> out_f32(static_cast<size_t>(nrows * ne0), 999.0f);
    std::vector<uint16_t> out_bf16(static_cast<size_t>(nrows * ne0), 0xFFFF);
    dequantize_rows_f32(t, src.data(), out_f32.data(), nrows, ne0);
    dequantize_rows_bf16(t, src.data(), out_bf16.data(), nrows, ne0);
    for (size_t i = 0; i < out_f32.size(); ++i) {
      if (!std::isfinite(out_f32[i]) || !std::isfinite(bf16_to_fp32(out_bf16[i]))) {
        std::cerr << "FAIL: non-finite output for " << info->name << " at " << i << "\n";
        ++g_failures;
        break;
      }
    }
  }
}

void test_gguf_parser_single_and_split() {
  namespace fs = std::filesystem;
  fs::path tmp = fs::temp_directory_path() / "veystrix_test_gguf_dequant";
  fs::remove_all(tmp);
  fs::create_directories(tmp);

  // 1) Single GGUF v3 file with inkling2_loop metadata + F32 and Q4_K tensors.
  fs::path single = tmp / "model.gguf";
  {
    GgufWriter w;
    w.raw("GGUF", 4);
    w.u32(3);  // version 3
    w.u64(2);  // tensor_count
    w.u64(5);  // kv_count
    w.kv_str("general.architecture", "inkling2_loop");
    w.kv_u32("inkling2_loop.block_count", 24);
    w.kv_f32("inkling2_loop.attention.layer_norm_rms_epsilon", 1e-6f);
    w.kv_bool("inkling2_loop.loop.varying", false);
    w.kv_str_arr("tokenizer.ggml.tokens", {"<pad>", "hello", "world"});

    // Tensor 0: output_norm.weight, 1D [4], F32, offset 0
    w.str("output_norm.weight");
    w.u32(1);
    w.u64(4);
    w.u32(static_cast<uint32_t>(GgmlType::F32));
    w.u64(0);

    // Tensor 1: blk.0.ffn_gate_up_exps.weight, GGML dims {256, 4, 2} -> row-major [2, 4, 256], Q4_K, offset 32
    w.str("blk.0.ffn_gate_up_exps.weight");
    w.u32(3);
    w.u64(256);
    w.u64(4);
    w.u64(2);
    w.u32(static_cast<uint32_t>(GgmlType::Q4_K));
    w.u64(32);

    w.align(32);
    float norm_vals[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    w.raw(norm_vals, sizeof(norm_vals));
    w.align(32);
    std::vector<uint8_t> q4k(2 * 4 * 144, 0);
    w.raw(q4k.data(), q4k.size());

    std::ofstream f(single, std::ios::binary);
    f.write(reinterpret_cast<const char*>(w.buf.data()), static_cast<std::streamsize>(w.buf.size()));
  }

  check(GgufIndex::is_gguf_path(single.string()), "is_gguf_path single file");
  check(GgufIndex::probe_architecture(single.string()) == "inkling2_loop", "probe_architecture single");

  GgufIndex idx(single.string());
  check(idx.architecture() == "inkling2_loop", "architecture metadata");
  check(idx.meta_i64("inkling2_loop.block_count") == 24, "block_count metadata");
  check(std::fabs(idx.meta_f64("inkling2_loop.attention.layer_norm_rms_epsilon") - 1e-6) < 1e-9, "eps metadata");
  check(idx.meta_bool("inkling2_loop.loop.varying", true) == false, "bool metadata");
  check(idx.tensors().size() == 2, "tensor count");

  const GgufTensorEntry* t1 = idx.find("blk.0.ffn_gate_up_exps.weight");
  check(t1 != nullptr, "found expert tensor");
  if (t1) {
    check(t1->shape.size() == 3 && t1->shape[0] == 2 && t1->shape[1] == 4 && t1->shape[2] == 256,
          "row-major reversed dims [2, 4, 256]");
    check(t1->nbytes == 2 * 4 * 144, "Q4_K tensor nbytes");
  }

  // 2) Directory with split shards + auxiliary mmproj/lora files that MUST be skipped.
  fs::path split_dir = tmp / "split";
  fs::create_directories(split_dir);
  for (int s = 1; s <= 2; ++s) {
    GgufWriter w;
    w.raw("GGUF", 4);
    w.u32(3);
    w.u64(1);
    w.u64(s == 1 ? 1 : 0);
    if (s == 1) w.kv_str("general.architecture", "inkling2_loop");
    w.str(s == 1 ? "token_embd.weight" : "output.weight");
    w.u32(2);
    w.u64(32);
    w.u64(4);
    w.u32(static_cast<uint32_t>(GgmlType::Q8_0));
    w.u64(0);
    w.align(32);
    std::vector<uint8_t> data(4 * 34, 0);
    w.raw(data.data(), data.size());
    char name[64];
    std::snprintf(name, sizeof(name), "Inkling-Q4_K-0000%d-of-00002.gguf", s);
    std::ofstream f(split_dir / name, std::ios::binary);
    f.write(reinterpret_cast<const char*>(w.buf.data()), static_cast<std::streamsize>(w.buf.size()));
  }
  // Auxiliary files that must be ignored when scanning directory
  {
    std::ofstream f1(split_dir / "mmproj-Inkling-F16.gguf", std::ios::binary);
    f1.write("GGUF", 4);
    std::ofstream f2(split_dir / "Inkling-LoRA.gguf", std::ios::binary);
    f2.write("GGUF", 4);
  }

  check(GgufIndex::is_gguf_path(split_dir.string()), "is_gguf_path split dir");
  check(GgufIndex::probe_architecture(split_dir.string()) == "inkling2_loop", "probe_architecture split dir");
  GgufIndex sidx(split_dir.string());
  check(sidx.shards().size() == 2, "resolved 2 split shards and skipped mmproj/lora");
  check(sidx.has("token_embd.weight") && sidx.has("output.weight"), "merged tensors across shards");
  check(sidx.find("output.weight")->shard_idx == 1, "shard 1 index recorded");

  fs::remove_all(tmp);
}

}  // namespace

int main() {
  test_float_conversions();
  test_basic_quants();
  test_all_types_finite_and_bf16();
  test_gguf_parser_single_and_split();
  if (g_failures > 0) {
    std::cerr << g_failures << " test(s) failed\n";
    return 1;
  }
  std::cout << "test_gguf_dequant: ALL PASSED\n";
  return 0;
}
