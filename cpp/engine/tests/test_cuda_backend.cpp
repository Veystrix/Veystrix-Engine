#include "cuda/cuda_context.hpp"
#include "cuda/dspark_cuda.hpp"
#include "cuda/expert_cache.hpp"
#include "cuda/generic_model_cuda.hpp"
#include "cuda/kernels/kernels.hpp"
#include "cuda/kv_store_cuda.hpp"
#include "cuda/layer_graph.hpp"
#include "cuda/vram_slab.hpp"
#include "veystrix_c.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <dlfcn.h>

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <sstream>
#include <vector>

using namespace veystrix::engine::cuda;
namespace K = veystrix::engine::cuda::kernels;

namespace {

std::vector<__half> f32_to_f16(const std::vector<float>& v) {
  std::vector<__half> out(v.size());
  for (size_t i = 0; i < v.size(); ++i) out[i] = __float2half_rn(v[i]);
  return out;
}

std::vector<float> f16_to_f32(const std::vector<__half>& v) {
  std::vector<float> out(v.size());
  for (size_t i = 0; i < v.size(); ++i) out[i] = __half2float(v[i]);
  return out;
}

std::vector<__nv_bfloat16> f32_to_bf16(const std::vector<float>& v) {
  std::vector<__nv_bfloat16> out(v.size());
  for (size_t i = 0; i < v.size(); ++i) out[i] = __float2bfloat16_rn(v[i]);
  return out;
}

std::vector<float> bf16_to_f32(const std::vector<__nv_bfloat16>& v) {
  std::vector<float> out(v.size());
  for (size_t i = 0; i < v.size(); ++i) out[i] = __bfloat162float(v[i]);
  return out;
}

float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
  assert(a.size() == b.size());
  float m = 0.0f;
  for (size_t i = 0; i < a.size(); ++i) {
    m = std::max(m, std::fabs(a[i] - b[i]));
  }
  return m;
}

template <typename T>
T* dev_alloc_copy(const std::vector<T>& h) {
  T* d = nullptr;
  VX_CUDA_CHECK(cudaMalloc(&d, h.size() * sizeof(T)));
  VX_CUDA_CHECK(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
  return d;
}

template <typename T>
std::vector<T> dev_copy_back(const T* d, size_t n) {
  std::vector<T> h(n);
  VX_CUDA_CHECK(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost));
  return h;
}

void pack_nbits_host(const std::vector<uint8_t>& vals, int bits, std::vector<uint8_t>& packed) {
  size_t total_bits = vals.size() * static_cast<size_t>(bits);
  packed.assign((total_bits + 7) / 8 + 1, 0);
  uint32_t mask = (1u << bits) - 1u;
  for (size_t i = 0; i < vals.size(); ++i) {
    size_t bit_pos = i * static_cast<size_t>(bits);
    size_t byte_idx = bit_pos >> 3;
    size_t bit_off = bit_pos & 7;
    uint32_t v = static_cast<uint32_t>(vals[i]) & mask;
    packed[byte_idx] |= static_cast<uint8_t>(v << bit_off);
    if (bit_off + bits > 8) {
      packed[byte_idx + 1] |= static_cast<uint8_t>(v >> (8 - bit_off));
    }
  }
}

void test_vram_slab_dry_run() {
  VramSlab slab;
  const size_t cap = 8ULL * 1024 * 1024 * 1024;
  slab.init(0, cap, /*dry_run=*/true);

  void* res = slab.alloc(SlabRegion::ResidentCore, 2ULL * 1024 * 1024 * 1024);
  assert(res != nullptr);

  void* scratch = slab.alloc(SlabRegion::PrefillScratch, 1ULL * 1024 * 1024 * 1024);
  assert(scratch != nullptr);
  assert(slab.stats().prefill_scratch_bytes == 1ULL * 1024 * 1024 * 1024);

  slab.reclaim_prefill_scratch();
  assert(slab.stats().prefill_scratch_bytes == 0);

  bool evicted = false;
  slab.set_expert_evict_callback([&](size_t min_bytes) -> size_t {
    evicted = true;
    (void)min_bytes;
    return 0;
  });

  void* kv = slab.alloc(SlabRegion::KvPool, 1ULL * 1024 * 1024 * 1024);
  assert(kv != nullptr);
  assert(!evicted);

  void* kv_big = slab.alloc(SlabRegion::KvPool, 6ULL * 1024 * 1024 * 1024);
  assert(kv_big == nullptr);
  assert(evicted);

  slab.shutdown();
  std::cout << "[PASS] test_vram_slab_dry_run\n";
}

void test_expert_cache_cpu_q4() {
  ExpertCache cache;
  cache.init(nullptr, nullptr, 0, 0, 0, 2);

  HostExpertWeights hw;
  hw.key = {0, 3};
  hw.quantized = true;
  hw.group_size = 64;
  hw.bits = 4;
  hw.hidden_size = 64;
  hw.intermediate_size = 64;
  hw.is_bf16 = true;

  hw.gate_w.assign(64 * 8 * 4, 0);
  hw.up_w.assign(64 * 8 * 4, 0);
  hw.down_w.assign(64 * 8 * 4, 0);
  hw.gate_s.assign(64 * 2, 0);
  hw.gate_b.assign(64 * 2, 0);
  hw.up_s.assign(64 * 2, 0);
  hw.up_b.assign(64 * 2, 0);
  hw.down_s.assign(64 * 2, 0);
  hw.down_b.assign(64 * 2, 0);

  cache.register_host_expert(std::move(hw));
  assert(cache.get_host_expert({0, 3}) != nullptr);

  std::vector<float> x(64, 1.0f);
  std::vector<float> out(64, 1.0f);
  cache.run_cpu_misses({{{0, 3}, x.data(), 0.5f, out.data()}});
  for (float v : out) assert(std::fabs(v) < 1e-5f);

  cache.shutdown();

  // Verify evict_bytes() dead-slot safety, key pinning, and O(1) lookup stats on dry-run VramSlab
  VramSlab dry_slab;
  dry_slab.init(0, 16ULL * 1024 * 1024, /*dry_run=*/true);
  ExpertCache vcache;
  vcache.init(nullptr, &dry_slab, 0, 4096, 3, 1);
  for (int e = 0; e < 4; ++e) {
    HostExpertWeights ehw;
    ehw.key = {0, e};
    ehw.gate_w.assign(1024, static_cast<uint8_t>(e + 1));
    vcache.register_host_expert(std::move(ehw));
  }
  assert(vcache.promote_async({0, 0}, nullptr) != nullptr);
  assert(vcache.promote_async({0, 1}, nullptr) != nullptr);
  assert(vcache.promote_async({0, 2}, nullptr) != nullptr);
  assert(vcache.stats().total_slots == 3 && vcache.stats().occupied_slots == 3);

  // Pin {0, 0} and {0, 1}; evicting 4096 bytes must only evict {0, 2} and mark it dead
  {
    ExpertCache::ScopedPin pin(&vcache, {{0, 0}, {0, 1}});
    size_t freed = vcache.evict_bytes(4096);
    assert(freed >= 4096);
    assert(vcache.lookup({0, 0}) != nullptr);
    assert(vcache.lookup({0, 1}) != nullptr);
    assert(vcache.lookup({0, 2}) == nullptr);
    assert(vcache.stats().total_slots == 2 && vcache.stats().occupied_slots == 2);
    // With all live slots pinned, promote_async must NOT reuse the dead slot with d_blob==nullptr
    assert(vcache.promote_async({0, 3}, nullptr) == nullptr);
  }
  // After unpinning, promote_async evicts a live slot (never the dead slot) and succeeds
  const VramExpertSlot* s3 = vcache.promote_async({0, 3}, nullptr);
  assert(s3 != nullptr && s3->d_blob != nullptr && s3->alive);
  assert(vcache.stats().total_slots == 2 && vcache.stats().occupied_slots == 2);

  vcache.shutdown();
  dry_slab.shutdown();
  std::cout << "[PASS] test_expert_cache_cpu_q4 (CPU Q4 + evict_bytes dead-slot safety + pinning)\n";
}

void test_kv_policy_and_cuda_device(CudaContext& ctx) {
  auto p1 = KVPolicyCuda::from_mode("k4v2");
  assert(p1.hist_k_bits == 4 && p1.hist_v_bits == 2);
  auto p2 = KVPolicyCuda::from_mode("k3v2");
  assert(p2.hist_k_bits == 3 && p2.hist_v_bits == 2);
  auto p3 = KVPolicyCuda::from_mode("sparse-paged-k2v2");
  assert(p3.sparse_paged && p3.hist_k_bits == 2 && p3.hist_v_bits == 2);

  assert(ctx.num_devices() >= 1);
  const auto& dev = ctx.device(0);
  std::cout << "[INFO] CUDA devices=" << ctx.num_devices()
            << " dev0=" << dev.caps.name
            << " sm_" << dev.caps.sm_arch
            << " native_bf16=" << dev.caps.native_bf16
            << " wsl2=" << ctx.is_wsl2() << "\n";
  auto splits = ctx.compute_layer_splits(24);
  assert(splits.front() == 0 && splits.back() == 24);
  std::cout << "[PASS] test_kv_policy_and_cuda_device\n";
}

void test_rms_norm_and_rope_gpu(CudaContext& ctx) {
  auto& dev = ctx.device(0);
  VX_CUDA_CHECK(cudaSetDevice(0));

  // RMSNorm parity (both FP16 and BF16)
  const int rows = 3, hidden = 128;
  const float eps = 1e-6f;
  std::vector<float> hx(rows * hidden), hw(hidden), ref(rows * hidden);
  for (int i = 0; i < rows * hidden; ++i) hx[i] = std::sin(0.13f * i) * 1.5f;
  for (int i = 0; i < hidden; ++i) hw[i] = 0.75f + 0.25f * std::cos(0.17f * i);

  for (int r = 0; r < rows; ++r) {
    float ss = 0.0f;
    for (int i = 0; i < hidden; ++i) ss += hx[r * hidden + i] * hx[r * hidden + i];
    float inv = 1.0f / std::sqrt(ss / hidden + eps);
    for (int i = 0; i < hidden; ++i) ref[r * hidden + i] = hx[r * hidden + i] * inv * hw[i];
  }

  for (bool is_bf16 : {false, true}) {
    void *dx = nullptr, *dw = nullptr, *dout = nullptr;
    if (is_bf16) {
      auto bx = f32_to_bf16(hx), bw = f32_to_bf16(hw);
      dx = dev_alloc_copy(bx);
      dw = dev_alloc_copy(bw);
      VX_CUDA_CHECK(cudaMalloc(&dout, bx.size() * sizeof(__nv_bfloat16)));
    } else {
      auto fx = f32_to_f16(hx), fw = f32_to_f16(hw);
      dx = dev_alloc_copy(fx);
      dw = dev_alloc_copy(fw);
      VX_CUDA_CHECK(cudaMalloc(&dout, fx.size() * sizeof(__half)));
    }
    K::launch_rms_norm(dx, dw, dout, rows, hidden, eps, is_bf16, dev.compute_stream);
    VX_CUDA_CHECK(cudaStreamSynchronize(dev.compute_stream));
    auto got = is_bf16 ? bf16_to_f32(dev_copy_back(static_cast<__nv_bfloat16*>(dout), ref.size()))
                       : f16_to_f32(dev_copy_back(static_cast<__half*>(dout), ref.size()));
    float diff = max_abs_diff(got, ref);
    assert(diff < (is_bf16 ? 2e-2f : 5e-3f));
    VX_CUDA_CHECK(cudaFree(dx));
    VX_CUDA_CHECK(cudaFree(dw));
    VX_CUDA_CHECK(cudaFree(dout));
  }

  // RoPE parity (partial rotary_dim=32 inside head_dim=64)
  const int nqh = 4, nkvh = 2, hdim = 64, slen = 3, pos_off = 7, rdim = 32;
  const float theta = 10000.0f;
  std::vector<float> hq(slen * nqh * hdim), hk(slen * nkvh * hdim);
  for (size_t i = 0; i < hq.size(); ++i) hq[i] = std::cos(0.07f * i);
  for (size_t i = 0; i < hk.size(); ++i) hk[i] = std::sin(0.11f * i);
  std::vector<float> ref_q = hq, ref_k = hk;

  auto apply_ref = [&](std::vector<float>& buf, int nh) {
    for (int t = 0; t < slen; ++t) {
      int pos = pos_off + t;
      for (int h = 0; h < nh; ++h) {
        size_t base = (static_cast<size_t>(t) * nh + h) * hdim;
        for (int i = 0; i < rdim / 2; ++i) {
          float freq = std::pow(theta, -2.0f * i / rdim);
          float ang = pos * freq;
          float c = std::cos(ang), s = std::sin(ang);
          float x0 = buf[base + i], x1 = buf[base + i + rdim / 2];
          buf[base + i] = x0 * c - x1 * s;
          buf[base + i + rdim / 2] = x0 * s + x1 * c;
        }
      }
    }
  };
  apply_ref(ref_q, nqh);
  apply_ref(ref_k, nkvh);

  auto fq = f32_to_f16(hq), fk = f32_to_f16(hk);
  auto* dq = dev_alloc_copy(fq);
  auto* dk = dev_alloc_copy(fk);
  K::launch_rope(dq, dk, nqh, nkvh, hdim, slen, pos_off, rdim, theta, false, dev.compute_stream);
  VX_CUDA_CHECK(cudaStreamSynchronize(dev.compute_stream));
  assert(max_abs_diff(f16_to_f32(dev_copy_back(dq, fq.size())), ref_q) < 5e-3f);
  assert(max_abs_diff(f16_to_f32(dev_copy_back(dk, fk.size())), ref_k) < 5e-3f);
  VX_CUDA_CHECK(cudaFree(dq));
  VX_CUDA_CHECK(cudaFree(dk));
  std::cout << "[PASS] test_rms_norm_and_rope_gpu\n";
}

void test_q4_gemv_and_dense_gemm_gpu(CudaContext& ctx) {
  auto& dev = ctx.device(0);
  VX_CUDA_CHECK(cudaSetDevice(0));

  // Affine Q4 GEMV parity
  const int out_f = 16, in_f = 128, gs = 64;
  const int words_per_row = in_f / 8;
  const int groups_per_row = in_f / gs;
  std::vector<uint32_t> hw(out_f * words_per_row, 0);
  std::vector<float> hs(out_f * groups_per_row), hb(out_f * groups_per_row), hx(in_f), ref(out_f, 0.0f);

  for (int i = 0; i < in_f; ++i) hx[i] = 0.25f * std::sin(0.19f * i);
  for (int r = 0; r < out_f; ++r) {
    for (int g = 0; g < groups_per_row; ++g) {
      hs[r * groups_per_row + g] = 0.05f * (1 + ((r + g) % 4));
      hb[r * groups_per_row + g] = -0.2f + 0.05f * ((r * 3 + g) % 5);
    }
    float acc = 0.0f;
    for (int wi = 0; wi < words_per_row; ++wi) {
      uint32_t packed = 0;
      int k_base = wi * 8;
      int g = k_base / gs;
      float sc = hs[r * groups_per_row + g];
      float bz = hb[r * groups_per_row + g];
      for (int b = 0; b < 8; ++b) {
        uint32_t q = static_cast<uint32_t>((r * 7 + wi * 3 + b * 5) & 0xFu);
        packed |= (q << (b * 4));
        acc += (static_cast<float>(q) * sc + bz) * hx[k_base + b];
      }
      hw[r * words_per_row + wi] = packed;
    }
    ref[r] = acc;
  }

  auto fs = f32_to_f16(hs), fb = f32_to_f16(hb), fx = f32_to_f16(hx);
  auto* dw = dev_alloc_copy(hw);
  auto* ds = dev_alloc_copy(fs);
  auto* db = dev_alloc_copy(fb);
  auto* dx = dev_alloc_copy(fx);
  __half* dy = nullptr;
  VX_CUDA_CHECK(cudaMalloc(&dy, out_f * sizeof(__half)));

  K::launch_q4_gemv(dw, ds, db, dx, dy, out_f, in_f, gs, false, dev.compute_stream);
  VX_CUDA_CHECK(cudaStreamSynchronize(dev.compute_stream));
  assert(max_abs_diff(f16_to_f32(dev_copy_back(dy, out_f)), ref) < 2e-2f);
  VX_CUDA_CHECK(cudaFree(dw));
  VX_CUDA_CHECK(cudaFree(ds));
  VX_CUDA_CHECK(cudaFree(db));
  VX_CUDA_CHECK(cudaFree(dx));
  VX_CUDA_CHECK(cudaFree(dy));

  // cuBLASLt dense GEMM parity: C[m, n] (col-major) = A[k, m]^T * B[k, n]
  const int m = 8, n = 4, k = 32;
  const bool use_bf16 = dev.caps.native_bf16;
  std::vector<float> ha(k * m), hbm(k * n), hc_ref(m * n, 0.0f);
  for (size_t i = 0; i < ha.size(); ++i) ha[i] = 0.2f * std::cos(0.13f * i);
  for (size_t i = 0; i < hbm.size(); ++i) hbm[i] = 0.2f * std::sin(0.17f * i);
  for (int col = 0; col < n; ++col) {
    for (int row = 0; row < m; ++row) {
      float acc = 0.0f;
      for (int kk = 0; kk < k; ++kk) acc += ha[row * k + kk] * hbm[col * k + kk];
      hc_ref[col * m + row] = acc;
    }
  }

  void *da = nullptr, *dbm = nullptr, *dc = nullptr, *ws = nullptr;
  const size_t ws_bytes = 4 * 1024 * 1024;
  VX_CUDA_CHECK(cudaMalloc(&ws, ws_bytes));
  if (use_bf16) {
    auto ba = f32_to_bf16(ha), bb = f32_to_bf16(hbm);
    da = dev_alloc_copy(ba);
    dbm = dev_alloc_copy(bb);
    VX_CUDA_CHECK(cudaMalloc(&dc, hc_ref.size() * sizeof(__nv_bfloat16)));
  } else {
    auto fa = f32_to_f16(ha), fb2 = f32_to_f16(hbm);
    da = dev_alloc_copy(fa);
    dbm = dev_alloc_copy(fb2);
    VX_CUDA_CHECK(cudaMalloc(&dc, hc_ref.size() * sizeof(__half)));
  }
  K::launch_dense_gemm(dev.cublas_lt, ws, ws_bytes, da, dbm, dc, m, n, k, use_bf16, dev.compute_stream);
  VX_CUDA_CHECK(cudaStreamSynchronize(dev.compute_stream));
  auto got_c = use_bf16 ? bf16_to_f32(dev_copy_back(static_cast<__nv_bfloat16*>(dc), hc_ref.size()))
                        : f16_to_f32(dev_copy_back(static_cast<__half*>(dc), hc_ref.size()));
  assert(max_abs_diff(got_c, hc_ref) < (use_bf16 ? 2e-2f : 5e-3f));
  VX_CUDA_CHECK(cudaFree(ws));
  VX_CUDA_CHECK(cudaFree(da));
  VX_CUDA_CHECK(cudaFree(dbm));
  VX_CUDA_CHECK(cudaFree(dc));
  std::cout << "[PASS] test_q4_gemv_and_dense_gemm_gpu (dense_gemm="
            << (use_bf16 ? "bf16" : "fp16") << ")\n";
}

void test_rel_sink_and_quant_kv_attn_gpu(CudaContext& ctx) {
  auto& dev = ctx.device(0);
  VX_CUDA_CHECK(cudaSetDevice(0));

  // 1) rel_sink_attn parity (GQA 4:2, q_len=2, kv_len=5, rel_max=4, with sink)
  const int nqh = 4, nkvh = 2, hdim = 32, q_len = 2, kv_len = 5, rel_max = 4;
  const float scale = 1.0f / std::sqrt(static_cast<float>(hdim));
  std::vector<float> hq(q_len * nqh * hdim), hk(kv_len * nkvh * hdim), hv(kv_len * nkvh * hdim);
  std::vector<float> hrel(nqh * q_len * rel_max), hsink(nqh * q_len), ref(q_len * nqh * hdim, 0.0f);

  for (size_t i = 0; i < hq.size(); ++i) hq[i] = 0.3f * std::sin(0.11f * i);
  for (size_t i = 0; i < hk.size(); ++i) hk[i] = 0.3f * std::cos(0.13f * i);
  for (size_t i = 0; i < hv.size(); ++i) hv[i] = 0.4f * std::sin(0.17f * i);
  for (size_t i = 0; i < hrel.size(); ++i) hrel[i] = 0.1f * std::cos(0.23f * i);
  for (size_t i = 0; i < hsink.size(); ++i) hsink[i] = 0.25f * static_cast<float>(i % 3);

  for (int qi = 0; qi < q_len; ++qi) {
    int q_pos = (kv_len - q_len) + qi;
    for (int h = 0; h < nqh; ++h) {
      int kvh = h / (nqh / nkvh);
      float m = hsink[h * q_len + qi];
      std::vector<float> scores(q_pos + 1);
      for (int j = 0; j <= q_pos; ++j) {
        float dot = 0.0f;
        for (int d = 0; d < hdim; ++d) {
          dot += hq[(qi * nqh + h) * hdim + d] * hk[(j * nkvh + kvh) * hdim + d];
        }
        float s = dot * scale;
        int dist = q_pos - j;
        if (dist >= 0 && dist < rel_max) s += hrel[(h * q_len + qi) * rel_max + dist];
        scores[j] = s;
        m = std::max(m, s);
      }
      float denom = std::exp(hsink[h * q_len + qi] - m);
      for (int j = 0; j <= q_pos; ++j) denom += std::exp(scores[j] - m);
      for (int d = 0; d < hdim; ++d) {
        float acc = 0.0f;
        for (int j = 0; j <= q_pos; ++j) {
          float p = std::exp(scores[j] - m) / denom;
          acc += p * hv[(j * nkvh + kvh) * hdim + d];
        }
        ref[(qi * nqh + h) * hdim + d] = acc;
      }
    }
  }

  auto fq = f32_to_f16(hq), fk = f32_to_f16(hk), fv = f32_to_f16(hv);
  auto* dq = dev_alloc_copy(fq);
  auto* dk = dev_alloc_copy(fk);
  auto* dv = dev_alloc_copy(fv);
  auto* drel = dev_alloc_copy(hrel);
  auto* dsink = dev_alloc_copy(hsink);
  __half* dout = nullptr;
  VX_CUDA_CHECK(cudaMalloc(&dout, ref.size() * sizeof(__half)));

  K::launch_rel_sink_attn(dq, dk, dv, drel, dsink, dout,
                          nqh, nkvh, hdim, q_len, kv_len, rel_max, scale, false, dev.compute_stream);
  VX_CUDA_CHECK(cudaStreamSynchronize(dev.compute_stream));
  auto contig_out = dev_copy_back(dout, ref.size());
  assert(max_abs_diff(f16_to_f32(contig_out), ref) < 5e-3f);

  // Verify paged rel_sink_attn (page_tokens=2 across 3 pages for kv_len=5) is bit-exact vs contiguous
  {
    const int page_toks = 2;
    const int n_pages = (kv_len + page_toks - 1) / page_toks;
    const size_t tok_elems = static_cast<size_t>(nkvh * hdim);
    std::vector<__half*> k_pgs(n_pages, nullptr), v_pgs(n_pages, nullptr);
    for (int p = 0; p < n_pages; ++p) {
      int start = p * page_toks;
      int len = std::min(page_toks, kv_len - start);
      VX_CUDA_CHECK(cudaMalloc(&k_pgs[p], page_toks * tok_elems * sizeof(__half)));
      VX_CUDA_CHECK(cudaMalloc(&v_pgs[p], page_toks * tok_elems * sizeof(__half)));
      VX_CUDA_CHECK(cudaMemcpy(k_pgs[p], fk.data() + start * tok_elems,
                               len * tok_elems * sizeof(__half), cudaMemcpyHostToDevice));
      VX_CUDA_CHECK(cudaMemcpy(v_pgs[p], fv.data() + start * tok_elems,
                               len * tok_elems * sizeof(__half), cudaMemcpyHostToDevice));
    }
    void* d_k_ptrs = nullptr;
    void* d_v_ptrs = nullptr;
    VX_CUDA_CHECK(cudaMalloc(&d_k_ptrs, n_pages * sizeof(const void*)));
    VX_CUDA_CHECK(cudaMalloc(&d_v_ptrs, n_pages * sizeof(const void*)));
    std::vector<const void*> hk_ptrs(k_pgs.begin(), k_pgs.end());
    std::vector<const void*> hv_ptrs(v_pgs.begin(), v_pgs.end());
    VX_CUDA_CHECK(cudaMemcpy(d_k_ptrs, hk_ptrs.data(), n_pages * sizeof(const void*), cudaMemcpyHostToDevice));
    VX_CUDA_CHECK(cudaMemcpy(d_v_ptrs, hv_ptrs.data(), n_pages * sizeof(const void*), cudaMemcpyHostToDevice));
    VX_CUDA_CHECK(cudaMemset(dout, 0, ref.size() * sizeof(__half)));
    K::launch_rel_sink_attn_paged(dq,
                                  static_cast<const void* const*>(d_k_ptrs),
                                  static_cast<const void* const*>(d_v_ptrs),
                                  page_toks, drel, dsink, dout,
                                  nqh, nkvh, hdim, q_len, kv_len, rel_max, scale, false, dev.compute_stream);
    VX_CUDA_CHECK(cudaStreamSynchronize(dev.compute_stream));
    auto paged_out = dev_copy_back(dout, ref.size());
    for (size_t i = 0; i < contig_out.size(); ++i) {
      assert(std::memcmp(&contig_out[i], &paged_out[i], sizeof(__half)) == 0);
    }
    VX_CUDA_CHECK(cudaFree(d_k_ptrs));
    VX_CUDA_CHECK(cudaFree(d_v_ptrs));
    for (int p = 0; p < n_pages; ++p) {
      VX_CUDA_CHECK(cudaFree(k_pgs[p]));
      VX_CUDA_CHECK(cudaFree(v_pgs[p]));
    }
  }
  VX_CUDA_CHECK(cudaFree(dq));
  VX_CUDA_CHECK(cudaFree(dk));
  VX_CUDA_CHECK(cudaFree(dv));
  VX_CUDA_CHECK(cudaFree(drel));
  VX_CUDA_CHECK(cudaFree(dsink));
  VX_CUDA_CHECK(cudaFree(dout));

  // 2) Asymmetric quantized KV decode parity (k4v2, k3v2, int2)
  for (auto [kb, vb] : std::vector<std::pair<int, int>>{{4, 2}, {3, 2}, {2, 2}}) {
    std::vector<float> hq1(nqh * hdim);
    for (size_t i = 0; i < hq1.size(); ++i) hq1[i] = 0.3f * std::sin(0.09f * i);
    const int n_sb = kv_len * nkvh;
    std::vector<uint8_t> kq(n_sb * hdim), vq(n_sb * hdim);
    std::vector<float> ks(n_sb), kz(n_sb), vs(n_sb), vz(n_sb);
    uint8_t kmask = static_cast<uint8_t>((1u << kb) - 1u);
    uint8_t vmask = static_cast<uint8_t>((1u << vb) - 1u);
    for (int i = 0; i < n_sb; ++i) {
      ks[i] = 0.08f; kz[i] = -0.3f;
      vs[i] = 0.12f; vz[i] = -0.2f;
    }
    for (size_t i = 0; i < kq.size(); ++i) {
      kq[i] = static_cast<uint8_t>((i * 5 + 1) & kmask);
      vq[i] = static_cast<uint8_t>((i * 3 + 2) & vmask);
    }

    std::vector<float> qref(nqh * hdim, 0.0f);
    for (int h = 0; h < nqh; ++h) {
      int kvh = h / (nqh / nkvh);
      float m = -std::numeric_limits<float>::max();
      std::vector<float> sc(kv_len);
      for (int j = 0; j < kv_len; ++j) {
        int sb = j * nkvh + kvh;
        float dot = 0.0f;
        for (int d = 0; d < hdim; ++d) {
          dot += hq1[h * hdim + d] * (kq[sb * hdim + d] * ks[sb] + kz[sb]);
        }
        sc[j] = dot * scale;
        m = std::max(m, sc[j]);
      }
      float denom = 0.0f;
      for (int j = 0; j < kv_len; ++j) denom += std::exp(sc[j] - m);
      for (int d = 0; d < hdim; ++d) {
        float acc = 0.0f;
        for (int j = 0; j < kv_len; ++j) {
          int sb = j * nkvh + kvh;
          float p = std::exp(sc[j] - m) / denom;
          acc += p * (vq[sb * hdim + d] * vs[sb] + vz[sb]);
        }
        qref[h * hdim + d] = acc;
      }
    }

    std::vector<uint8_t> kp, vp;
    pack_nbits_host(kq, kb, kp);
    pack_nbits_host(vq, vb, vp);
    auto fq1 = f32_to_f16(hq1);
    auto* dq1 = dev_alloc_copy(fq1);
    auto* dkp = dev_alloc_copy(kp);
    auto* dks = dev_alloc_copy(ks);
    auto* dkz = dev_alloc_copy(kz);
    auto* dvp = dev_alloc_copy(vp);
    auto* dvs = dev_alloc_copy(vs);
    auto* dvz = dev_alloc_copy(vz);
    __half* do1 = nullptr;
    VX_CUDA_CHECK(cudaMalloc(&do1, qref.size() * sizeof(__half)));

    K::launch_quant_kv_attn_decode(dq1, dkp, dks, dkz, dvp, dvs, dvz, do1,
                                   nqh, nkvh, hdim, kv_len, kb, vb, scale, false, dev.compute_stream);
    VX_CUDA_CHECK(cudaStreamSynchronize(dev.compute_stream));
    assert(max_abs_diff(f16_to_f32(dev_copy_back(do1, qref.size())), qref) < 5e-3f);

    VX_CUDA_CHECK(cudaFree(dq1));
    VX_CUDA_CHECK(cudaFree(dkp));
    VX_CUDA_CHECK(cudaFree(dks));
    VX_CUDA_CHECK(cudaFree(dkz));
    VX_CUDA_CHECK(cudaFree(dvp));
    VX_CUDA_CHECK(cudaFree(dvs));
    VX_CUDA_CHECK(cudaFree(dvz));
    VX_CUDA_CHECK(cudaFree(do1));
  }
  std::cout << "[PASS] test_rel_sink_and_quant_kv_attn_gpu (rel_sink + k4v2/k3v2/int2)\n";
}

void test_inkling_ops_gpu(CudaContext& ctx) {
  auto& dev = ctx.device(0);
  VX_CUDA_CHECK(cudaSetDevice(0));

  // 4-tap causal short conv parity across 2 sequential chunks (prefill + decode step)
  const int slen = 5, hdim = 64;
  std::vector<float> hx(slen * hdim), hw(hdim * 4), hb(hdim), hst(3 * hdim, 0.0f), ref(slen * hdim);
  for (size_t i = 0; i < hx.size(); ++i) hx[i] = std::sin(0.13f * i);
  for (size_t i = 0; i < hw.size(); ++i) hw[i] = 0.25f * std::cos(0.19f * i);
  for (size_t i = 0; i < hb.size(); ++i) hb[i] = 0.05f * std::sin(0.29f * i);

  for (int c = 0; c < hdim; ++c) {
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f;
    for (int t = 0; t < slen; ++t) {
      float xt = hx[t * hdim + c];
      ref[t * hdim + c] = s0 * hw[c * 4 + 0] + s1 * hw[c * 4 + 1] +
                          s2 * hw[c * 4 + 2] + xt * hw[c * 4 + 3] + hb[c];
      s0 = s1; s1 = s2; s2 = xt;
    }
  }

  auto fx = f32_to_f16(hx), fw = f32_to_f16(hw), fb = f32_to_f16(hb), fst = f32_to_f16(hst);
  auto* dx = dev_alloc_copy(fx);
  auto* dw = dev_alloc_copy(fw);
  auto* db = dev_alloc_copy(fb);
  auto* dst = dev_alloc_copy(fst);
  __half* dout = nullptr;
  VX_CUDA_CHECK(cudaMalloc(&dout, ref.size() * sizeof(__half)));

  // Chunk 1: first 3 tokens; Chunk 2: last 2 tokens (verifies state carry-over)
  K::launch_short_conv4(dx, dw, db, dst, dout, 3, hdim, false, dev.compute_stream);
  K::launch_short_conv4(dx + 3 * hdim, dw, db, dst, dout + 3 * hdim, 2, hdim, false, dev.compute_stream);
  VX_CUDA_CHECK(cudaStreamSynchronize(dev.compute_stream));
  assert(max_abs_diff(f16_to_f32(dev_copy_back(dout, ref.size())), ref) < 5e-3f);

  // loop_msg_qkv parity
  std::vector<float> hmsg(hdim), hgate(hdim), ref_loop(hdim);
  for (int i = 0; i < hdim; ++i) {
    hmsg[i] = 0.5f * std::cos(0.11f * i);
    hgate[i] = -1.0f + 0.05f * i;
    ref_loop[i] = hx[i] + (1.0f / (1.0f + std::exp(-hgate[i]))) * hmsg[i];
  }
  auto fmsg = f32_to_f16(hmsg), fgate = f32_to_f16(hgate);
  auto* dmsg = dev_alloc_copy(fmsg);
  auto* dgate = dev_alloc_copy(fgate);
  __half* dloop = nullptr;
  VX_CUDA_CHECK(cudaMalloc(&dloop, hdim * sizeof(__half)));
  K::launch_loop_msg_qkv(dx, dmsg, dgate, dloop, hdim, false, dev.compute_stream);
  VX_CUDA_CHECK(cudaStreamSynchronize(dev.compute_stream));
  assert(max_abs_diff(f16_to_f32(dev_copy_back(dloop, hdim)), ref_loop) < 5e-3f);

  VX_CUDA_CHECK(cudaFree(dx));
  VX_CUDA_CHECK(cudaFree(dw));
  VX_CUDA_CHECK(cudaFree(db));
  VX_CUDA_CHECK(cudaFree(dst));
  VX_CUDA_CHECK(cudaFree(dout));
  VX_CUDA_CHECK(cudaFree(dmsg));
  VX_CUDA_CHECK(cudaFree(dgate));
  VX_CUDA_CHECK(cudaFree(dloop));
  std::cout << "[PASS] test_inkling_ops_gpu\n";
}

void test_moe_dispatch_gpu(CudaContext& ctx) {
  auto& dev = ctx.device(0);
  VX_CUDA_CHECK(cudaSetDevice(0));

  // topk_softmax parity
  const int n_tok = 2, n_exp = 8, top_k = 2;
  std::vector<float> hlog = {
      0.1f, 2.5f, -0.3f, 1.8f, 0.2f, -1.0f, 0.4f, 0.0f,
      -0.5f, 0.2f, 3.1f, 0.1f, 0.0f, 2.9f, -0.2f, 0.3f,
  };
  auto flog = f32_to_f16(hlog);
  auto* dlog = dev_alloc_copy(flog);
  int* dids = nullptr;
  float* dwts = nullptr;
  VX_CUDA_CHECK(cudaMalloc(&dids, n_tok * top_k * sizeof(int)));
  VX_CUDA_CHECK(cudaMalloc(&dwts, n_tok * top_k * sizeof(float)));

  K::launch_topk_softmax(dlog, dids, dwts, n_tok, n_exp, top_k, true, 1.0f, false, dev.compute_stream);
  VX_CUDA_CHECK(cudaStreamSynchronize(dev.compute_stream));
  auto ids = dev_copy_back(dids, n_tok * top_k);
  auto wts = dev_copy_back(dwts, n_tok * top_k);
  assert(ids[0] == 1 && ids[1] == 3);
  assert(ids[2] == 2 && ids[3] == 5);
  assert(std::fabs((wts[0] + wts[1]) - 1.0f) < 1e-4f);
  assert(std::fabs((wts[2] + wts[3]) - 1.0f) < 1e-4f);
  VX_CUDA_CHECK(cudaFree(dlog));
  VX_CUDA_CHECK(cudaFree(dids));
  VX_CUDA_CHECK(cudaFree(dwts));

  // swiglu + add_residual parity
  const int n = 64;
  std::vector<float> hg(n), hu(n), ref_s(n), ref_r(n);
  for (int i = 0; i < n; ++i) {
    hg[i] = -1.5f + 0.05f * i;
    hu[i] = 0.5f * std::cos(0.17f * i);
    float sig = 1.0f / (1.0f + std::exp(-hg[i]));
    ref_s[i] = (hg[i] * sig) * hu[i];
    ref_r[i] = ref_s[i] + hu[i];
  }
  auto fg = f32_to_f16(hg), fu = f32_to_f16(hu);
  auto* dg = dev_alloc_copy(fg);
  auto* du = dev_alloc_copy(fu);
  __half* do_s = nullptr;
  VX_CUDA_CHECK(cudaMalloc(&do_s, n * sizeof(__half)));
  K::launch_swiglu(dg, du, do_s, n, false, dev.compute_stream);
  VX_CUDA_CHECK(cudaStreamSynchronize(dev.compute_stream));
  assert(max_abs_diff(f16_to_f32(dev_copy_back(do_s, n)), ref_s) < 5e-3f);

  K::launch_add_residual(do_s, du, n, false, dev.compute_stream);
  VX_CUDA_CHECK(cudaStreamSynchronize(dev.compute_stream));
  assert(max_abs_diff(f16_to_f32(dev_copy_back(do_s, n)), ref_r) < 5e-3f);

  VX_CUDA_CHECK(cudaFree(dg));
  VX_CUDA_CHECK(cudaFree(du));
  VX_CUDA_CHECK(cudaFree(do_s));
  std::cout << "[PASS] test_moe_dispatch_gpu\n";
}

void test_layer_graph_capture_gpu(CudaContext& ctx) {
  auto& dev = ctx.device(0);
  VX_CUDA_CHECK(cudaSetDevice(0));

  const int hidden = 128;
  LayerGraphRunner runner;
  runner.init(2, hidden * sizeof(__half) * 4, 0);

  std::vector<float> hx(hidden), hw(hidden, 1.0f), hsrc(hidden, 0.25f);
  for (int i = 0; i < hidden; ++i) hx[i] = 0.5f * std::sin(0.13f * i);

  auto* d_base = static_cast<__half*>(runner.fixed_scratch(0));
  auto* d_x = d_base;
  auto* d_w = d_base + hidden;
  auto* d_src = d_base + 2 * hidden;
  auto* d_out = d_base + 3 * hidden;

  auto fx = f32_to_f16(hx), fw = f32_to_f16(hw), fsrc = f32_to_f16(hsrc);
  VX_CUDA_CHECK(cudaMemcpy(d_x, fx.data(), hidden * sizeof(__half), cudaMemcpyHostToDevice));
  VX_CUDA_CHECK(cudaMemcpy(d_w, fw.data(), hidden * sizeof(__half), cudaMemcpyHostToDevice));
  VX_CUDA_CHECK(cudaMemcpy(d_src, fsrc.data(), hidden * sizeof(__half), cudaMemcpyHostToDevice));

  auto body = [&]() {
    K::launch_rms_norm(d_x, d_w, d_out, 1, hidden, 1e-6f, false, dev.compute_stream);
    K::launch_add_residual(d_out, d_src, hidden, false, dev.compute_stream);
  };

  // Eager reference
  body();
  VX_CUDA_CHECK(cudaStreamSynchronize(dev.compute_stream));
  auto eager = dev_copy_back(d_out, hidden);

  // Capture & replay via CUDA Graph
  runner.capture_layer(0, dev.compute_stream, body);
  assert(runner.is_captured(0));
  VX_CUDA_CHECK(cudaMemset(d_out, 0, hidden * sizeof(__half)));
  runner.launch_layer(0, dev.compute_stream, body);
  VX_CUDA_CHECK(cudaStreamSynchronize(dev.compute_stream));
  auto graphed = dev_copy_back(d_out, hidden);

  for (int i = 0; i < hidden; ++i) {
    assert(std::memcmp(&eager[i], &graphed[i], sizeof(__half)) == 0);
  }
  runner.ring_doorbell(0);
  assert(runner.doorbell_seq(0) == 1);
  runner.shutdown();
  std::cout << "[PASS] test_layer_graph_capture_gpu (bit-exact vs eager)\n";
}

void test_capi_dlopen() {
  setenv("VEYSTRIX_C_CPP_FAKE", "1", 1);
  void* lib = dlopen("./libveystrix_c.so", RTLD_NOW);
  assert(lib != nullptr);

  auto fn_abi = reinterpret_cast<int (*)()>(dlsym(lib, "vx_abi_version"));
  auto fn_mode = reinterpret_cast<const char* (*)()>(dlsym(lib, "vx_mode"));
  auto fn_blocks = reinterpret_cast<int (*)(char*, int)>(dlsym(lib, "vx_generic_block_types"));
  auto fn_open = reinterpret_cast<vx_engine* (*)(const char*, const char*)>(dlsym(lib, "vx_engine_open"));
  auto fn_close = reinterpret_cast<void (*)(vx_engine*)>(dlsym(lib, "vx_engine_close"));
  auto fn_sopen = reinterpret_cast<vx_session* (*)(vx_engine*)>(dlsym(lib, "vx_session_open"));
  auto fn_sclose = reinterpret_cast<void (*)(vx_session*)>(dlsym(lib, "vx_session_close"));
  auto fn_prefill = reinterpret_cast<int (*)(vx_session*, const uint32_t*, int)>(dlsym(lib, "vx_session_prefill"));
  auto fn_step = reinterpret_cast<int (*)(vx_session*, const char*, uint32_t*)>(dlsym(lib, "vx_session_step"));

  assert(fn_abi && fn_abi() == 2);
  assert(fn_mode && std::string(fn_mode()) == "fake");

  char buf[512];
  assert(fn_blocks && fn_blocks(buf, sizeof(buf)) > 0);
  vx_engine* eng = fn_open("/nonexistent", "{}");
  assert(eng != nullptr);
  vx_session* sess = fn_sopen(eng);
  assert(sess != nullptr);
  uint32_t toks[2] = {1, 2};
  assert(fn_prefill(sess, toks, 2) == VX_OK);
  uint32_t out_tok = 0;
  assert(fn_step(sess, nullptr, &out_tok) == VX_OK);
  assert(out_tok == 100);
  fn_sclose(sess);
  fn_close(eng);
  dlclose(lib);
  unsetenv("VEYSTRIX_C_CPP_FAKE");
  std::cout << "[PASS] test_capi_dlopen (ABI v2 + fake lifecycle)\n";
}

void test_generic_model_e2e_gpu() {
  namespace fs = std::filesystem;
  const fs::path dir = fs::temp_directory_path() / "vx_cuda_e2e_test";
  fs::remove_all(dir);
  fs::create_directories(dir);

  // Build a real 2-layer safetensors checkpoint: layer 0 = dense SwiGLU, layer 1 = 4-expert Q4 MoE.
  // On 2x T4 Kaggle, layer 0 runs on cuda:0 and layer 1 runs on cuda:1 (multi-GPU layer split).
  const int V = 32, H = 64, I = 64, E = 4;
  struct Entry {
    std::string name, dtype;
    std::vector<int64_t> shape;
    std::vector<uint8_t> bytes;
  };
  std::vector<Entry> entries;

  auto add_bf16 = [&](const std::string& name, std::vector<int64_t> shape, float scale, int seed) {
    int64_t n = 1;
    for (auto d : shape) n *= d;
    std::vector<float> fv(static_cast<size_t>(n));
    for (int64_t i = 0; i < n; ++i) fv[static_cast<size_t>(i)] = scale * std::sin(0.11f * (i + seed));
    auto bv = f32_to_bf16(fv);
    std::vector<uint8_t> raw(bv.size() * 2);
    std::memcpy(raw.data(), bv.data(), raw.size());
    entries.push_back({name, "BF16", std::move(shape), std::move(raw)});
  };
  auto add_ones_bf16 = [&](const std::string& name, int64_t n) {
    std::vector<float> fv(static_cast<size_t>(n), 1.0f);
    auto bv = f32_to_bf16(fv);
    std::vector<uint8_t> raw(bv.size() * 2);
    std::memcpy(raw.data(), bv.data(), raw.size());
    entries.push_back({name, "BF16", {n}, std::move(raw)});
  };
  auto add_q4 = [&](const std::string& pfx, int out_f, int in_f, int seed) {
    int words = in_f / 8;
    std::vector<uint32_t> w(static_cast<size_t>(out_f * words));
    for (size_t i = 0; i < w.size(); ++i) w[i] = 0x12345678u ^ static_cast<uint32_t>((i + seed) * 2654435761u);
    std::vector<uint8_t> wb(w.size() * 4);
    std::memcpy(wb.data(), w.data(), wb.size());
    entries.push_back({pfx + ".weight", "U32", {out_f, words}, std::move(wb)});
    add_bf16(pfx + ".scales", {out_f, in_f / 64}, 0.02f, seed + 17);
    add_bf16(pfx + ".biases", {out_f, in_f / 64}, -0.05f, seed + 31);
  };

  add_bf16("model.embed_tokens.weight", {V, H}, 0.3f, 1);
  add_ones_bf16("model.norm.weight", H);
  add_bf16("lm_head.weight", {V, H}, 0.25f, 3);

  for (int l = 0; l < 2; ++l) {
    std::string lp = "model.layers." + std::to_string(l) + ".";
    add_ones_bf16(lp + "input_layernorm.weight", H);
    add_ones_bf16(lp + "post_attention_layernorm.weight", H);
    add_bf16(lp + "self_attn.q_proj.weight", {H, H}, 0.1f, l * 100 + 1);
    add_bf16(lp + "self_attn.k_proj.weight", {H, H}, 0.1f, l * 100 + 2);
    add_bf16(lp + "self_attn.v_proj.weight", {H, H}, 0.1f, l * 100 + 3);
    add_bf16(lp + "self_attn.o_proj.weight", {H, H}, 0.1f, l * 100 + 4);
    if (l == 0) {
      add_bf16(lp + "mlp.gate_proj.weight", {I, H}, 0.1f, 10);
      add_bf16(lp + "mlp.up_proj.weight", {I, H}, 0.1f, 11);
      add_bf16(lp + "mlp.down_proj.weight", {H, I}, 0.1f, 12);
    } else {
      add_bf16(lp + "mlp.gate.weight", {E, H}, 0.2f, 20);
      for (int e = 0; e < E; ++e) {
        std::string ep = lp + "mlp.experts." + std::to_string(e) + ".";
        add_q4(ep + "gate_proj", I, H, 100 + e * 10 + 1);
        add_q4(ep + "up_proj", I, H, 100 + e * 10 + 2);
        add_q4(ep + "down_proj", H, I, 100 + e * 10 + 3);
      }
    }
  }

  std::ostringstream hdr;
  hdr << "{";
  size_t off = 0;
  for (size_t i = 0; i < entries.size(); ++i) {
    if (i > 0) hdr << ",";
    hdr << "\"" << entries[i].name << "\":{\"dtype\":\"" << entries[i].dtype << "\",\"shape\":[";
    for (size_t d = 0; d < entries[i].shape.size(); ++d) {
      if (d > 0) hdr << ",";
      hdr << entries[i].shape[d];
    }
    size_t end = off + entries[i].bytes.size();
    hdr << "],\"data_offsets\":[" << off << "," << end << "]}";
    off = end;
  }
  hdr << "}";
  std::string hdr_str = hdr.str();
  uint64_t hdr_len = static_cast<uint64_t>(hdr_str.size());
  {
    std::ofstream sf(dir / "model.safetensors", std::ios::binary);
    sf.write(reinterpret_cast<const char*>(&hdr_len), 8);
    sf.write(hdr_str.data(), static_cast<std::streamsize>(hdr_str.size()));
    for (const auto& e : entries) {
      sf.write(reinterpret_cast<const char*>(e.bytes.data()), static_cast<std::streamsize>(e.bytes.size()));
    }
  }

  {
    std::ofstream rf(dir / "veystrix_recipe.json");
    rf << "{\n"
       << "  \"format\": \"veystrix-recipe/1\",\n"
       << "  \"model_type\": \"synthetic_moe\",\n"
       << "  \"hidden_size\": 64,\n"
       << "  \"vocab_size\": 32,\n"
       << "  \"rms_norm_eps\": 1e-6,\n"
       << "  \"embed\": \"model.embed_tokens\",\n"
       << "  \"final_norm\": \"model.norm\",\n"
       << "  \"head\": \"lm_head\",\n"
       << "  \"tie_word_embeddings\": false,\n"
       << "  \"quantization\": {\"group_size\": 64, \"bits\": 4, \"mode\": \"affine\"},\n"
       << "  \"layer_norms\": {\"input\": \"model.layers.{layer}.input_layernorm\", \"post\": \"model.layers.{layer}.post_attention_layernorm\"},\n"
       << "  \"blocks\": {\n"
       << "    \"attn\": {\"type\": \"attn.gated_gqa\", \"tensors\": \"model.layers.{layer}.self_attn.\", \"num_q_heads\": 2, \"num_kv_heads\": 2, \"head_dim\": 32, \"rotary_dim\": 32},\n"
       << "    \"dense\": {\"type\": \"mlp.swiglu\", \"tensors\": \"model.layers.{layer}.mlp.\"},\n"
       << "    \"moe\": {\"type\": \"moe.softmax_topk\", \"tensors\": \"model.layers.{layer}.mlp.\", \"num_experts\": 4, \"top_k\": 2, \"intermediate_size\": 64}\n"
       << "  },\n"
       << "  \"layers\": {\"count\": 2, \"pattern\": [{\"mixer\": \"attn\", \"mlp\": \"dense\"}, {\"mixer\": \"attn\", \"mlp\": \"moe\"}]}\n"
       << "}\n";
  }

  GenericModelCuda model;
  std::cout << "[INFO] e2e: open...\n";
  model.open(dir.string(), "{\"kv\":\"bf16\",\"digests\":true}");

  auto s1 = model.create_session();
  uint32_t prompt[3] = {1, 2, 3};
  std::cout << "[INFO] e2e: prefill...\n";
  model.prefill(*s1, prompt, 3, false);
  assert(s1->tokens == 3);

  std::cout << "[INFO] e2e: step...\n";
  uint32_t t0 = model.step(*s1, "{\"temperature\":0.0}");
  std::string digest0 = s1->last_logit_digest;
  assert(t0 < static_cast<uint32_t>(V));
  assert(digest0.size() == 64);

  uint32_t t1 = model.step(*s1, "{\"temperature\":0.0}");
  uint32_t t2 = model.step(*s1, "{\"temperature\":0.0}");
  assert(t1 < static_cast<uint32_t>(V) && t2 < static_cast<uint32_t>(V));
  assert(s1->tokens == 5);

  // Determinism check on a fresh session
  auto s2 = model.create_session();
  model.prefill(*s2, prompt, 3, false);
  uint32_t t0_check = model.step(*s2, "{\"temperature\":0.0}");
  assert(t0_check == t0);
  assert(s2->last_logit_digest == digest0);

  // VXKV2 snapshot save/restore + truncate check
  std::cout << "[INFO] e2e: snapshot...\n";
  const fs::path snap_dir = dir / "snap";
  model.save_snapshot(*s1, snap_dir.string());
  auto s3 = model.create_session();
  model.restore_snapshot(*s3, snap_dir.string());
  assert(s3->tokens == s1->tokens);
  assert(model.truncate(*s3, 3));
  assert(s3->tokens == 3);

  s3.reset();
  s2.reset();
  s1.reset();
  model.close();
  fs::remove_all(dir);
  std::cout << "[PASS] test_generic_model_e2e_gpu (2-layer dense+Q4-MoE, tokens="
            << t0 << "," << t1 << "," << t2 << ", digest=" << digest0.substr(0, 12) << "...)\n";
}

void test_inkling2_loop_e2e_gpu() {
  namespace fs = std::filesystem;
  const fs::path dir = fs::temp_directory_path() / "vx_cuda_inkling2_e2e_test";
  fs::remove_all(dir);
  fs::create_directories(dir);

  // Synthetic veystrix-recipe/3 Inkling 2 Mini checkpoint:
  // 4 physical layers (core 1..3 x 2 passes -> 6 visits), block_attn_res (block_size=2),
  // local (fused in_proj + static k/v conv) + full (separate Q/K/V + dynamic conv + log scaling),
  // loop_gates (rank 16), stacked Q4 w13/w2 moe.inkling2_sigmoid (4 experts, top-2),
  // final_logit_softcapping=30.0, unpadded_vocab_size=28 (of 32).
  const int V = 32, V_unpad = 28, H = 64, I = 64, E = 4, R = 16;
  const int Hq = 4, Hkv = 2, D = 16, d_rel = 8, rel_ext = 16;
  const int dq = Hq * D, dk = Hkv * D, dr = Hq * d_rel, dg = dq;

  struct Entry {
    std::string name, dtype;
    std::vector<int64_t> shape;
    std::vector<uint8_t> bytes;
  };
  std::vector<Entry> entries;

  auto add_bf16 = [&](const std::string& name, std::vector<int64_t> shape, float scale, int seed) {
    int64_t n = 1;
    for (auto d : shape) n *= d;
    std::vector<float> fv(static_cast<size_t>(n));
    for (int64_t i = 0; i < n; ++i) fv[static_cast<size_t>(i)] = scale * std::sin(0.11f * (i + seed));
    auto bv = f32_to_bf16(fv);
    std::vector<uint8_t> raw(bv.size() * 2);
    std::memcpy(raw.data(), bv.data(), raw.size());
    entries.push_back({name, "BF16", std::move(shape), std::move(raw)});
  };
  auto add_f32 = [&](const std::string& name, std::vector<int64_t> shape, float val, float amp, int seed) {
    int64_t n = 1;
    for (auto d : shape) n *= d;
    std::vector<float> fv(static_cast<size_t>(n));
    for (int64_t i = 0; i < n; ++i) fv[static_cast<size_t>(i)] = val + amp * std::cos(0.13f * (i + seed));
    std::vector<uint8_t> raw(fv.size() * 4);
    std::memcpy(raw.data(), fv.data(), raw.size());
    entries.push_back({name, "F32", std::move(shape), std::move(raw)});
  };
  auto add_ones_bf16 = [&](const std::string& name, int64_t n) {
    std::vector<float> fv(static_cast<size_t>(n), 1.0f);
    auto bv = f32_to_bf16(fv);
    std::vector<uint8_t> raw(bv.size() * 2);
    std::memcpy(raw.data(), bv.data(), raw.size());
    entries.push_back({name, "BF16", {n}, std::move(raw)});
  };
  auto add_stacked_q4 = [&](const std::string& pfx, int n_exp, int out_f, int in_f, int seed) {
    int words = in_f / 8;
    std::vector<uint32_t> w(static_cast<size_t>(n_exp * out_f * words));
    for (size_t i = 0; i < w.size(); ++i) w[i] = 0x13579BDFu ^ static_cast<uint32_t>((i + seed) * 2654435761u);
    std::vector<uint8_t> wb(w.size() * 4);
    std::memcpy(wb.data(), w.data(), wb.size());
    entries.push_back({pfx + ".weight", "U32", {n_exp, out_f, words}, std::move(wb)});
    add_bf16(pfx + ".scales", {n_exp, out_f, in_f / 64}, 0.02f, seed + 17);
    add_bf16(pfx + ".biases", {n_exp, out_f, in_f / 64}, -0.05f, seed + 31);
    add_f32(pfx + ".global_scale", {n_exp}, 1.0f, 0.05f, seed + 53);
  };

  add_bf16("model.embed.weight", {V, H}, 0.3f, 1);
  add_ones_bf16("model.embed_norm.weight", H);
  add_ones_bf16("model.norm.weight", H);
  add_f32("model.final_input.query", {H}, 0.0f, 0.1f, 7);
  add_bf16("lm_head.weight", {V, H}, 0.25f, 3);

  for (int l = 0; l < 4; ++l) {
    std::string lp = "model.layers." + std::to_string(l) + ".";
    const bool is_local = (l == 0 || l == 1);
    const bool is_core = (l == 1 || l == 2);

    add_ones_bf16(lp + "attn_norm.weight", H);
    add_ones_bf16(lp + "mlp_norm.weight", H);
    if (l == 1) {
      add_f32(lp + "attn_input.query", {3, H}, 0.0f, 0.1f, l * 50 + 1);
      add_ones_bf16(lp + "q_input_norm.weight", H);
      add_ones_bf16(lp + "k_input_norm.weight", H);
      add_ones_bf16(lp + "v_input_norm.weight", H);
    } else {
      add_f32(lp + "attn_input.query", {H}, 0.0f, 0.1f, l * 50 + 1);
    }
    add_f32(lp + "mlp_input.query", {H}, 0.0f, 0.1f, l * 50 + 2);
    add_f32(lp + "attn_conv", {H, 4}, 0.0f, 0.05f, l * 50 + 3);
    add_f32(lp + "mlp_conv", {H, 4}, 0.0f, 0.05f, l * 50 + 4);

    if (is_core) {
      add_f32(lp + "loop_message.query", {4, H}, 0.0f, 0.1f, l * 50 + 5);
      add_f32(lp + "loop_down", {4, 2, H, R}, 0.0f, 0.05f, l * 50 + 6);
      add_f32(lp + "loop_gain_forget", {4, R, 2 * H}, 0.0f, 0.05f, l * 50 + 7);
    }

    std::string ap = lp + "attn.";
    if (is_local) {
      int in_cols = dq + dk + dk + dr + dg + Hq;
      add_bf16(ap + "in_proj.weight", {in_cols, H}, 0.08f, l * 100 + 1);
      add_f32(ap + "k_conv", {dk, 4}, 0.0f, 0.05f, l * 100 + 2);
      add_f32(ap + "v_conv", {dk, 4}, 0.0f, 0.05f, l * 100 + 3);
    } else {
      int q_cols = dq + dr + dg + Hq;
      int kv_cols = dk + Hkv * 4;
      add_bf16(ap + "q_proj.weight", {q_cols, H}, 0.08f, l * 100 + 1);
      add_bf16(ap + "k_proj.weight", {kv_cols, H}, 0.08f, l * 100 + 2);
      add_bf16(ap + "v_proj.weight", {kv_cols, H}, 0.08f, l * 100 + 3);
      add_f32(ap + "k_static", {4, dk}, 0.0f, 0.05f, l * 100 + 4);
      add_f32(ap + "v_static", {4, dk}, 0.0f, 0.05f, l * 100 + 5);
    }
    add_bf16(ap + "o_proj.weight", {H, dq}, 0.08f, l * 100 + 6);
    add_f32(ap + "q_scale", {D}, 1.0f, 0.05f, l * 100 + 7);
    add_f32(ap + "r_scale", {d_rel}, 1.0f, 0.05f, l * 100 + 8);
    add_f32(ap + "rel_proj", {d_rel, rel_ext}, 0.0f, 0.05f, l * 100 + 9);

    std::string mp = lp + "mlp.";
    add_bf16(mp + "router_weight", {E, H}, 0.15f, l * 200 + 1);
    add_f32(mp + "router_bias", {E}, 0.0f, 0.05f, l * 200 + 2);
    add_stacked_q4(mp + "experts.w13", E, 2 * I, H, l * 200 + 10);
    add_stacked_q4(mp + "experts.w2", E, H, I, l * 200 + 30);
  }

  std::ostringstream hdr;
  hdr << "{";
  size_t off = 0;
  for (size_t i = 0; i < entries.size(); ++i) {
    if (i > 0) hdr << ",";
    hdr << "\"" << entries[i].name << "\":{\"dtype\":\"" << entries[i].dtype << "\",\"shape\":[";
    for (size_t d = 0; d < entries[i].shape.size(); ++d) {
      if (d > 0) hdr << ",";
      hdr << entries[i].shape[d];
    }
    size_t end = off + entries[i].bytes.size();
    hdr << "],\"data_offsets\":[" << off << "," << end << "]}";
    off = end;
  }
  hdr << "}";
  std::string hdr_str = hdr.str();
  uint64_t hdr_len = static_cast<uint64_t>(hdr_str.size());
  {
    std::ofstream sf(dir / "model.safetensors", std::ios::binary);
    sf.write(reinterpret_cast<const char*>(&hdr_len), 8);
    sf.write(hdr_str.data(), static_cast<std::streamsize>(hdr_str.size()));
    for (const auto& e : entries) {
      sf.write(reinterpret_cast<const char*>(e.bytes.data()), static_cast<std::streamsize>(e.bytes.size()));
    }
  }

  {
    std::ofstream rf(dir / "veystrix_recipe.json");
    rf << "{\n"
       << "  \"format\": \"veystrix-recipe/3\",\n"
       << "  \"model_type\": \"inkling2_loop\",\n"
       << "  \"hidden_size\": 64,\n"
       << "  \"vocab_size\": 32,\n"
       << "  \"unpadded_vocab_size\": 28,\n"
       << "  \"final_logit_softcapping\": 30.0,\n"
       << "  \"rms_norm_eps\": 1e-6,\n"
       << "  \"embed\": \"model.embed\",\n"
       << "  \"embed_norm\": \"model.embed_norm\",\n"
       << "  \"final_norm\": \"model.norm\",\n"
       << "  \"head\": \"lm_head\",\n"
       << "  \"tie_word_embeddings\": false,\n"
       << "  \"quant\": {\"default\": {\"group_size\": 64, \"bits\": 4, \"mode\": \"affine\"}, \"overrides\": {}},\n"
       << "  \"residual\": {\"type\": \"block_attn_res\", \"block_size\": 2, \"normalize_values\": true, \"final_query\": \"model.final_input.query\"},\n"
       << "  \"loop\": {\"core_start\": 1, \"core_end\": 3, \"passes\": 2, \"gate_rank\": 16, \"share_kv\": false},\n"
       << "  \"blocks\": {\n"
       << "    \"attn_local\": {\"type\": \"attn.inkling2_local\", \"tensors\": \"model.layers.{L}.\", \"num_heads\": 4, \"num_kv_heads\": 2, \"head_dim\": 16, \"d_rel\": 8, \"rel_extent\": 16, \"sliding_window\": 4},\n"
       << "    \"attn_full\": {\"type\": \"attn.inkling2_full\", \"tensors\": \"model.layers.{L}.\", \"num_heads\": 4, \"num_kv_heads\": 2, \"head_dim\": 16, \"d_rel\": 8, \"rel_extent\": 16, \"sliding_window\": 0, \"log_scaling_n_floor\": 2, \"log_scaling_alpha\": 0.1},\n"
       << "    \"moe\": {\"type\": \"moe.inkling2_sigmoid\", \"tensors\": \"model.layers.{L}.mlp\", \"num_experts\": 4, \"top_k\": 2, \"intermediate_size\": 64, \"route_scale\": 8.0, \"gate_softcap\": 4.0, \"up_softcap\": 25.0}\n"
       << "  },\n"
       << "  \"layers\": {\"count\": 4, \"pattern\": [\n"
       << "    {\"mixer\": \"attn_local\", \"mlp\": \"moe\"},\n"
       << "    {\"mixer\": \"attn_local\", \"mlp\": \"moe\"},\n"
       << "    {\"mixer\": \"attn_full\", \"mlp\": \"moe\"},\n"
       << "    {\"mixer\": \"attn_full\", \"mlp\": \"moe\"}\n"
       << "  ]}\n"
       << "}\n";
  }

  GenericModelCuda model;
  std::cout << "[INFO] inkling2 e2e: open...\n";
  model.open(dir.string(), "{\"kv\":\"bf16\",\"digests\":true}");

  auto s1 = model.create_session();
  assert(s1->kv_layers.size() == 6);
  uint32_t prompt[3] = {1, 2, 3};
  std::cout << "[INFO] inkling2 e2e: prefill...\n";
  model.prefill(*s1, prompt, 3, false);
  assert(s1->tokens == 3);

  std::cout << "[INFO] inkling2 e2e: step...\n";
  uint32_t t0 = model.step(*s1, "{\"temperature\":0.0}");
  std::string digest0 = s1->last_logit_digest;
  assert(t0 < static_cast<uint32_t>(V_unpad));
  assert(digest0.size() == 64);

  uint32_t t1 = model.step(*s1, "{\"temperature\":0.0}");
  uint32_t t2 = model.step(*s1, "{\"temperature\":0.0}");
  assert(t1 < static_cast<uint32_t>(V_unpad) && t2 < static_cast<uint32_t>(V_unpad));
  assert(s1->tokens == 5);

  auto s2 = model.create_session();
  model.prefill(*s2, prompt, 3, false);
  uint32_t t0_check = model.step(*s2, "{\"temperature\":0.0}");
  assert(t0_check == t0);
  assert(s2->last_logit_digest == digest0);

  std::cout << "[INFO] inkling2 e2e: snapshot...\n";
  const fs::path snap_dir = dir / "snap";
  model.save_snapshot(*s1, snap_dir.string());
  auto s3 = model.create_session();
  model.restore_snapshot(*s3, snap_dir.string());
  assert(s3->tokens == s1->tokens);
  assert(model.truncate(*s3, 3));
  assert(s3->tokens == 3);

  s3.reset();
  s2.reset();
  s1.reset();
  model.close();

  // Also verify Expert Parallelism (EP=2 on 2+ GPUs; safe fallback on 1 GPU) matches greedy output
  {
    GenericModelCuda ep_model;
    ep_model.open(dir.string(), "{\"kv\":\"bf16\",\"ep\":true,\"cuda_graphs\":true}");
    auto sep = ep_model.create_session();
    ep_model.prefill(*sep, prompt, 3, false);
    uint32_t t0_ep = ep_model.step(*sep, "{\"temperature\":0.0}");
    assert(t0_ep == t0);
    sep.reset();
    ep_model.close();
  }

  fs::remove_all(dir);
  std::cout << "[PASS] test_inkling2_loop_e2e_gpu (4-layer/6-visit recipe/3 + EP parity, tokens="
            << t0 << "," << t1 << "," << t2 << ", digest=" << digest0.substr(0, 12) << "...)\n";
}

void test_nvfp4_gemv_and_cpu_parity_gpu(CudaContext& ctx) {
  auto& dev = ctx.device(0);
  VX_CUDA_CHECK(cudaSetDevice(0));

  static constexpr float kE2M1[16] = {
      0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
     -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
  };
  auto decode_e4m3 = [](uint8_t bits) -> float {
    float sign = (bits & 0x80u) ? -1.0f : 1.0f;
    int exp = (bits >> 3) & 0xFu;
    int mant = bits & 0x7u;
    if (exp == 0) return sign * std::ldexp(static_cast<float>(mant), -9);
    if (exp == 15 && mant == 7) return 0.0f;
    return sign * std::ldexp(1.0f + static_cast<float>(mant) * 0.125f, exp - 7);
  };

  const int out_f = 16, in_f = 64, gs = 16;
  const int bytes_per_row = in_f / 2;
  const int groups_per_row = in_f / gs;
  const float gscale = 0.25f;

  std::vector<uint8_t> hw(static_cast<size_t>(out_f * bytes_per_row));
  std::vector<uint8_t> hs(static_cast<size_t>(out_f * groups_per_row));
  std::vector<float> hx(static_cast<size_t>(in_f));
  std::vector<float> ref(static_cast<size_t>(out_f), 0.0f);

  for (int i = 0; i < in_f; ++i) hx[static_cast<size_t>(i)] = 0.2f * std::sin(0.17f * i + 0.3f);
  for (int r = 0; r < out_f; ++r) {
    for (int g = 0; g < groups_per_row; ++g) {
      hs[static_cast<size_t>(r * groups_per_row + g)] = static_cast<uint8_t>(0x28u + ((r * 3 + g * 5) & 0x17u));
    }
    float acc = 0.0f;
    for (int bi = 0; bi < bytes_per_row; ++bi) {
      uint8_t c0 = static_cast<uint8_t>((r * 5 + bi * 3 + 1) & 0xFu);
      uint8_t c1 = static_cast<uint8_t>((r * 7 + bi * 5 + 2) & 0xFu);
      hw[static_cast<size_t>(r * bytes_per_row + bi)] = static_cast<uint8_t>(c0 | (c1 << 4));
      float sc = decode_e4m3(hs[static_cast<size_t>(r * groups_per_row + (bi * 2) / gs)]);
      acc += (kE2M1[c0] * sc) * hx[static_cast<size_t>(bi * 2)];
      acc += (kE2M1[c1] * sc) * hx[static_cast<size_t>(bi * 2 + 1)];
    }
    ref[static_cast<size_t>(r)] = acc * gscale;
  }

  auto fx = f32_to_f16(hx);
  auto* dw = dev_alloc_copy(hw);
  auto* ds = dev_alloc_copy(hs);
  auto* dx = dev_alloc_copy(fx);
  __half* dy = nullptr;
  VX_CUDA_CHECK(cudaMalloc(&dy, static_cast<size_t>(out_f) * sizeof(__half)));

  K::launch_nvfp4_gemv(dw, ds, dx, dy, out_f, in_f, gs, gscale, false, dev.compute_stream);
  VX_CUDA_CHECK(cudaStreamSynchronize(dev.compute_stream));
  assert(max_abs_diff(f16_to_f32(dev_copy_back(dy, out_f)), ref) < 2e-2f);

  VX_CUDA_CHECK(cudaFree(dw));
  VX_CUDA_CHECK(cudaFree(ds));
  VX_CUDA_CHECK(cudaFree(dx));
  VX_CUDA_CHECK(cudaFree(dy));

  // Affine Q8 (bits=8, g=64) GEMV + quantized embedding lookup parity
  {
    const int q8_out = 8, q8_in = 64, q8_gs = 64;
    const int words_per_row = q8_in / 4;
    std::vector<uint32_t> q8w(static_cast<size_t>(q8_out * words_per_row), 0);
    std::vector<float> q8s(static_cast<size_t>(q8_out)), q8b(static_cast<size_t>(q8_out));
    std::vector<float> q8_ref(static_cast<size_t>(q8_out), 0.0f);
    std::vector<float> emb_ref(static_cast<size_t>(q8_in), 0.0f);
    for (int r = 0; r < q8_out; ++r) {
      q8s[static_cast<size_t>(r)] = 0.005f * (1 + r);
      q8b[static_cast<size_t>(r)] = -0.3f + 0.05f * r;
      float acc = 0.0f;
      for (int wi = 0; wi < words_per_row; ++wi) {
        uint32_t packed = 0;
        for (int b = 0; b < 4; ++b) {
          uint32_t q = static_cast<uint32_t>((r * 23 + wi * 11 + b * 7) & 0xFFu);
          packed |= (q << (b * 8));
          float wv = static_cast<float>(q) * q8s[static_cast<size_t>(r)] + q8b[static_cast<size_t>(r)];
          acc += wv * hx[static_cast<size_t>(wi * 4 + b)];
          if (r == 3) emb_ref[static_cast<size_t>(wi * 4 + b)] = wv;
        }
        q8w[static_cast<size_t>(r * words_per_row + wi)] = packed;
      }
      q8_ref[static_cast<size_t>(r)] = acc;
    }
    auto fq8s = f32_to_f16(q8s), fq8b = f32_to_f16(q8b);
    auto* dq8w = dev_alloc_copy(q8w);
    auto* dq8s = dev_alloc_copy(fq8s);
    auto* dq8b = dev_alloc_copy(fq8b);
    auto* dq8x = dev_alloc_copy(fx);
    __half *dq8y = nullptr, *demb = nullptr;
    VX_CUDA_CHECK(cudaMalloc(&dq8y, static_cast<size_t>(q8_out) * sizeof(__half)));
    VX_CUDA_CHECK(cudaMalloc(&demb, static_cast<size_t>(q8_in) * sizeof(__half)));

    K::launch_q8_gemv(dq8w, dq8s, dq8b, dq8x, dq8y, q8_out, q8_in, q8_gs, false, dev.compute_stream);
    K::launch_quant_embed_lookup(dq8w, dq8s, dq8b, 3, demb, q8_in, 8, q8_gs, false, dev.compute_stream);
    VX_CUDA_CHECK(cudaStreamSynchronize(dev.compute_stream));
    assert(max_abs_diff(f16_to_f32(dev_copy_back(dq8y, q8_out)), q8_ref) < 2e-2f);
    assert(max_abs_diff(f16_to_f32(dev_copy_back(demb, q8_in)), emb_ref) < 5e-3f);

    VX_CUDA_CHECK(cudaFree(dq8w));
    VX_CUDA_CHECK(cudaFree(dq8s));
    VX_CUDA_CHECK(cudaFree(dq8b));
    VX_CUDA_CHECK(cudaFree(dq8x));
    VX_CUDA_CHECK(cudaFree(dq8y));
    VX_CUDA_CHECK(cudaFree(demb));
  }
  std::cout << "[PASS] test_nvfp4_gemv_and_cpu_parity_gpu (NVFP4 g=16 + Affine Q8 g=64 + Q8 embed)\n";
}

void test_dequant_and_moe_accum_gpu(CudaContext& ctx) {
  auto& dev = ctx.device(0);
  VX_CUDA_CHECK(cudaSetDevice(0));

  // 1) Q4 dequant -> cublasLt dense GEMM parity vs host reference (rows=4)
  const int out_f = 16, in_f = 64, gs = 64, rows = 4;
  const int words_per_row = in_f / 8;
  std::vector<uint32_t> hw(out_f * words_per_row, 0);
  std::vector<float> hs(out_f), hb(out_f), hx(rows * in_f), ref(rows * out_f, 0.0f);
  for (size_t i = 0; i < hx.size(); ++i) hx[i] = 0.2f * std::sin(0.11f * i);
  for (int r = 0; r < out_f; ++r) {
    hs[r] = 0.04f * (1 + (r % 3));
    hb[r] = -0.15f + 0.03f * (r % 4);
    for (int wi = 0; wi < words_per_row; ++wi) {
      uint32_t packed = 0;
      for (int b = 0; b < 8; ++b) {
        uint32_t q = static_cast<uint32_t>((r * 5 + wi * 3 + b * 7) & 0xFu);
        packed |= (q << (b * 4));
        float wv = static_cast<float>(q) * hs[r] + hb[r];
        for (int t = 0; t < rows; ++t) {
          ref[t * out_f + r] += wv * hx[t * in_f + wi * 8 + b];
        }
      }
      hw[r * words_per_row + wi] = packed;
    }
  }
  auto fs = f32_to_f16(hs), fb = f32_to_f16(hb), fx = f32_to_f16(hx);
  auto* dw = dev_alloc_copy(hw);
  auto* ds = dev_alloc_copy(fs);
  auto* db = dev_alloc_copy(fb);
  auto* dx = dev_alloc_copy(fx);
  __half *dw16 = nullptr, *dy = nullptr;
  VX_CUDA_CHECK(cudaMalloc(&dw16, out_f * in_f * sizeof(__half)));
  VX_CUDA_CHECK(cudaMalloc(&dy, rows * out_f * sizeof(__half)));

  K::launch_dequant_q4(dw, ds, db, dw16, out_f, in_f, gs, false, dev.compute_stream);
  K::launch_dense_gemm(dev.cublas_lt, dev.cublas_workspace, dev.cublas_workspace_bytes,
                       dw16, dx, dy, out_f, rows, in_f, false, dev.compute_stream);
  VX_CUDA_CHECK(cudaStreamSynchronize(dev.compute_stream));
  assert(max_abs_diff(f16_to_f32(dev_copy_back(dy, rows * out_f)), ref) < 3e-2f);
  VX_CUDA_CHECK(cudaFree(dw));
  VX_CUDA_CHECK(cudaFree(ds));
  VX_CUDA_CHECK(cudaFree(db));
  VX_CUDA_CHECK(cudaFree(dx));
  VX_CUDA_CHECK(cudaFree(dw16));
  VX_CUDA_CHECK(cudaFree(dy));

  // 2) GPU FP32 weighted_accum + gather/scatter + add_f32_inplace + f32_to_compute16 parity
  const int H = 32, T = 3;
  std::vector<float> hsrc(T * H), hacc_ref(T * H, 0.0f);
  for (int i = 0; i < T * H; ++i) hsrc[i] = 0.25f * std::cos(0.19f * i);
  auto fsrc = f32_to_f16(hsrc);
  auto* dsrc = dev_alloc_copy(fsrc);
  float* dacc = nullptr;
  __half *dgath = nullptr, *dout16 = nullptr;
  VX_CUDA_CHECK(cudaMalloc(&dacc, T * H * sizeof(float)));
  VX_CUDA_CHECK(cudaMemset(dacc, 0, T * H * sizeof(float)));
  VX_CUDA_CHECK(cudaMalloc(&dgath, 2 * H * sizeof(__half)));
  VX_CUDA_CHECK(cudaMalloc(&dout16, T * H * sizeof(__half)));

  std::vector<int> hidx = {2, 0};
  std::vector<float> hwts = {0.75f, 0.5f};
  auto* didx = dev_alloc_copy(hidx);
  auto* dwts = dev_alloc_copy(hwts);

  K::launch_gather_rows_16(dsrc, didx, dgath, 2, H, false, dev.compute_stream);
  K::launch_scatter_weighted_accum_f32(dacc, dgath, didx, dwts, 2, H, 2.0f, false, dev.compute_stream);
  K::launch_weighted_accum_f32(dacc + H, dsrc + H, 1.5f, H, false, dev.compute_stream);
  K::launch_f32_to_compute16(dacc, dout16, T * H, false, dev.compute_stream);
  VX_CUDA_CHECK(cudaStreamSynchronize(dev.compute_stream));

  for (int c = 0; c < H; ++c) {
    hacc_ref[0 * H + c] = 0.5f * 2.0f * hsrc[0 * H + c];
    hacc_ref[1 * H + c] = 1.5f * hsrc[1 * H + c];
    hacc_ref[2 * H + c] = 0.75f * 2.0f * hsrc[2 * H + c];
  }
  assert(max_abs_diff(f16_to_f32(dev_copy_back(dout16, T * H)), hacc_ref) < 5e-3f);

  VX_CUDA_CHECK(cudaFree(dsrc));
  VX_CUDA_CHECK(cudaFree(dacc));
  VX_CUDA_CHECK(cudaFree(dgath));
  VX_CUDA_CHECK(cudaFree(dout16));
  VX_CUDA_CHECK(cudaFree(didx));
  VX_CUDA_CHECK(cudaFree(dwts));
  std::cout << "[PASS] test_dequant_and_moe_accum_gpu (dequant+GEMM + GPU FP32 MoE accum)\n";
}

}  // namespace

int main() {
  std::cout << std::unitbuf;
  test_vram_slab_dry_run();
  test_expert_cache_cpu_q4();

  CudaContext ctx;
  ctx.init();
  test_kv_policy_and_cuda_device(ctx);
  test_rms_norm_and_rope_gpu(ctx);
  test_q4_gemv_and_dense_gemm_gpu(ctx);
  test_nvfp4_gemv_and_cpu_parity_gpu(ctx);
  test_dequant_and_moe_accum_gpu(ctx);
  test_rel_sink_and_quant_kv_attn_gpu(ctx);
  test_inkling_ops_gpu(ctx);
  test_moe_dispatch_gpu(ctx);
  test_layer_graph_capture_gpu(ctx);
  ctx.shutdown();

  test_generic_model_e2e_gpu();
  test_inkling2_loop_e2e_gpu();
  return 0;
}
