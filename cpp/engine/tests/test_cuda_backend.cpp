#include "cuda/cuda_context.hpp"
#include "cuda/dspark_cuda.hpp"
#include "cuda/expert_cache.hpp"
#include "cuda/kv_store_cuda.hpp"
#include "cuda/layer_graph.hpp"
#include "cuda/vram_slab.hpp"

#include <cassert>
#include <cmath>
#include <cstring>
#include <iostream>
#include <vector>

using namespace veystrix::engine::cuda;

namespace {

void test_vram_slab_dry_run() {
  VramSlab slab;
  // Simulate an 8 GB VRAM cap
  const size_t cap = 8ULL * 1024 * 1024 * 1024;
  slab.init(0, cap, /*dry_run=*/true);

  void* res = slab.alloc(SlabRegion::ResidentCore, 2ULL * 1024 * 1024 * 1024);
  assert(res != nullptr);

  void* scratch = slab.alloc(SlabRegion::PrefillScratch, 1ULL * 1024 * 1024 * 1024);
  assert(scratch != nullptr);
  assert(slab.stats().prefill_scratch_bytes == 1ULL * 1024 * 1024 * 1024);

  slab.reclaim_prefill_scratch();
  assert(slab.stats().prefill_scratch_bytes == 0);

  // Test expert -> KV slot yielding
  bool evicted = false;
  slab.set_expert_evict_callback([&](size_t min_bytes) -> size_t {
    evicted = true;
    (void)min_bytes;
    return 0;
  });

  // Allocate KV within remaining 6 GiB
  void* kv = slab.alloc(SlabRegion::KvPool, 1ULL * 1024 * 1024 * 1024);
  assert(kv != nullptr);
  assert(!evicted);

  // Requesting more than remaining triggers callback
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

  // Fill packed Q4 weights with 0 (8 nibbles/word -> 8 words/row)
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
  std::cout << "[PASS] test_expert_cache_cpu_q4\n";
}

void test_kv_policy_and_cuda_device() {
  auto p1 = KVPolicyCuda::from_mode("k4v2");
  assert(p1.hist_k_bits == 4 && p1.hist_v_bits == 2);
  auto p2 = KVPolicyCuda::from_mode("k3v2");
  assert(p2.hist_k_bits == 3 && p2.hist_v_bits == 2);
  auto p3 = KVPolicyCuda::from_mode("sparse-paged-k2v2");
  assert(p3.sparse_paged && p3.hist_k_bits == 2 && p3.hist_v_bits == 2);

  CudaContext ctx;
  ctx.init();
  assert(ctx.num_devices() >= 1);
  const auto& dev = ctx.device(0);
  std::cout << "[INFO] CUDA device 0: " << dev.caps.name
            << " sm_" << dev.caps.sm_arch
            << " native_bf16=" << dev.caps.native_bf16
            << " wsl2=" << ctx.is_wsl2() << "\n";
  auto splits = ctx.compute_layer_splits(24);
  assert(splits.front() == 0 && splits.back() == 24);
  ctx.shutdown();
  std::cout << "[PASS] test_kv_policy_and_cuda_device\n";
}

}  // namespace

int main() {
  test_vram_slab_dry_run();
  test_expert_cache_cpu_q4();
  test_kv_policy_and_cuda_device();
  return 0;
}
