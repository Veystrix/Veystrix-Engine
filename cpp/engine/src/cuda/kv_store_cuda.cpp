#include "cuda/kv_store_cuda.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace veystrix::engine::cuda {

KVPolicyCuda KVPolicyCuda::from_mode(const std::string& mode, int64_t window,
                                     int prefix, int hist_k, int hist_v) {
  KVPolicyCuda p;
  p.name = mode.empty() ? "bf16" : mode;
  if (mode == "bf16" || mode.empty()) {
    p.prefix_bits = 16; p.recent_bits = 16; p.hist_k_bits = 16; p.hist_v_bits = 16;
  } else if (mode == "int8") {
    p.prefix_bits = 8; p.recent_bits = 8; p.hist_k_bits = 8; p.hist_v_bits = 8;
  } else if (mode == "k8v4") {
    p.prefix_bits = 8; p.recent_bits = 8; p.hist_k_bits = 8; p.hist_v_bits = 4;
  } else if (mode == "int4") {
    p.prefix_bits = 4; p.recent_bits = 4; p.hist_k_bits = 4; p.hist_v_bits = 4;
  } else if (mode == "k4v2") {
    p.prefix_bits = 16; p.recent_bits = 16; p.hist_k_bits = 4; p.hist_v_bits = 2;
    p.prefix_tokens = 256; p.recent_tokens = 1024;
  } else if (mode == "k3v2") {
    p.prefix_bits = 16; p.recent_bits = 16; p.hist_k_bits = 3; p.hist_v_bits = 2;
    p.prefix_tokens = 256; p.recent_tokens = 1024;
  } else if (mode == "int2") {
    p.prefix_bits = 16; p.recent_bits = 16; p.hist_k_bits = 2; p.hist_v_bits = 2;
    p.prefix_tokens = 256; p.recent_tokens = 1024;
  } else if (mode == "sparse-paged" || mode == "sparse-paged-k4v2") {
    p.sparse_paged = true;
    p.prefix_tokens = 256; p.recent_tokens = 2048;
    p.prefix_bits = 16; p.recent_bits = 16; p.hist_k_bits = 4; p.hist_v_bits = 2;
  } else if (mode == "sparse-paged-k2v2") {
    p.sparse_paged = true;
    p.prefix_tokens = 256; p.recent_tokens = 2048;
    p.prefix_bits = 16; p.recent_bits = 16; p.hist_k_bits = 2; p.hist_v_bits = 2;
  }
  if (window >= -1) p.recent_tokens = window;
  if (prefix >= 0) p.prefix_tokens = prefix;
  if (hist_k > 0) p.hist_k_bits = hist_k;
  if (hist_v > 0) p.hist_v_bits = hist_v;
  return p;
}

KVStoreCuda::~KVStoreCuda() {
  reset();
}

void KVStoreCuda::init(CudaContext* ctx, VramSlab* slab, int device_idx,
                       int num_kv_heads, int head_dim, const KVPolicyCuda& policy) {
  reset();
  ctx_ = ctx;
  slab_ = slab;
  device_idx_ = device_idx;
  num_kv_heads_ = num_kv_heads;
  head_dim_ = head_dim;
  policy_ = policy;
}

void KVStoreCuda::free_page(KVPageCuda& p) {
  if (!slab_) return;
  if (p.d_k) slab_->free(SlabRegion::KvPool, p.d_k, p.k_bytes);
  if (p.d_v) slab_->free(SlabRegion::KvPool, p.d_v, p.v_bytes);
  if (p.d_k_scales) slab_->free(SlabRegion::KvPool, p.d_k_scales, 0);
  if (p.d_k_zeros) slab_->free(SlabRegion::KvPool, p.d_k_zeros, 0);
  if (p.d_v_scales) slab_->free(SlabRegion::KvPool, p.d_v_scales, 0);
  if (p.d_v_zeros) slab_->free(SlabRegion::KvPool, p.d_v_zeros, 0);
  p.d_k = p.d_v = p.d_k_scales = p.d_k_zeros = p.d_v_scales = p.d_v_zeros = nullptr;
}

void KVStoreCuda::free_ptr_tables() {
  if (slab_) {
    if (d_k_ptrs_) slab_->free(SlabRegion::KvPool, d_k_ptrs_, ptrs_cap_);
    if (d_v_ptrs_) slab_->free(SlabRegion::KvPool, d_v_ptrs_, ptrs_cap_);
  }
  d_k_ptrs_ = nullptr;
  d_v_ptrs_ = nullptr;
  ptrs_cap_ = 0;
  ptrs_dirty_ = true;
}

void KVStoreCuda::reset() {
  for (auto& p : pages_) free_page(p);
  pages_.clear();
  free_ptr_tables();
  n_ = 0;
}

void KVStoreCuda::get_device_page_ptrs(cudaStream_t stream,
                                       const void* const** out_k,
                                       const void* const** out_v) {
  const size_t npg = pages_.size();
  if (npg == 0) {
    *out_k = nullptr;
    *out_v = nullptr;
    return;
  }
  const size_t need = npg * sizeof(const void*);
  if (ptrs_dirty_ || !d_k_ptrs_ || !d_v_ptrs_ || ptrs_cap_ < need) {
    if (ptrs_cap_ < need || !d_k_ptrs_ || !d_v_ptrs_) {
      free_ptr_tables();
      const size_t alloc_sz = std::max<size_t>(need, 64 * sizeof(const void*));
      d_k_ptrs_ = slab_->alloc(SlabRegion::KvPool, alloc_sz);
      d_v_ptrs_ = slab_->alloc(SlabRegion::KvPool, alloc_sz);
      if (!d_k_ptrs_ || !d_v_ptrs_) {
        free_ptr_tables();
        throw std::runtime_error("KVStoreCuda: VRAM slab exhausted allocating page pointer table");
      }
      ptrs_cap_ = alloc_sz;
    }
    std::vector<const void*> hk(npg), hv(npg);
    for (size_t i = 0; i < npg; ++i) {
      hk[i] = pages_[i].d_k;
      hv[i] = pages_[i].d_v;
    }
    VX_CUDA_CHECK(cudaMemcpyAsync(d_k_ptrs_, hk.data(), need, cudaMemcpyHostToDevice, stream));
    VX_CUDA_CHECK(cudaMemcpyAsync(d_v_ptrs_, hv.data(), need, cudaMemcpyHostToDevice, stream));
    VX_CUDA_CHECK(cudaStreamSynchronize(stream));
    ptrs_dirty_ = false;
  }
  *out_k = static_cast<const void* const*>(d_k_ptrs_);
  *out_v = static_cast<const void* const*>(d_v_ptrs_);
}

KVPageCuda& KVStoreCuda::ensure_tail_page(int bits_k, int bits_v) {
  if (!pages_.empty() && pages_.back().len < policy_.page_tokens) {
    return pages_.back();
  }
  KVPageCuda page;
  page.start_pos = n_;
  page.len = 0;
  page.k_bits = bits_k;
  page.v_bits = bits_v;

  const size_t elems_per_page =
      static_cast<size_t>(policy_.page_tokens) * num_kv_heads_ * head_dim_;
  page.k_bytes = (elems_per_page * static_cast<size_t>(bits_k) + 7) / 8;
  page.v_bytes = (elems_per_page * static_cast<size_t>(bits_v) + 7) / 8;

  if (slab_) {
    page.d_k = slab_->alloc(SlabRegion::KvPool, page.k_bytes);
    page.d_v = slab_->alloc(SlabRegion::KvPool, page.v_bytes);
    if (!page.d_k || !page.d_v) {
      free_page(page);
      throw std::runtime_error("KVStoreCuda: VRAM slab exhausted while allocating KV page");
    }
    if (bits_k < 16) {
      size_t sb_bytes = static_cast<size_t>(policy_.page_tokens) * num_kv_heads_ * sizeof(float);
      page.d_k_scales = slab_->alloc(SlabRegion::KvPool, sb_bytes);
      page.d_k_zeros = slab_->alloc(SlabRegion::KvPool, sb_bytes);
    }
    if (bits_v < 16) {
      size_t sb_bytes = static_cast<size_t>(policy_.page_tokens) * num_kv_heads_ * sizeof(float);
      page.d_v_scales = slab_->alloc(SlabRegion::KvPool, sb_bytes);
      page.d_v_zeros = slab_->alloc(SlabRegion::KvPool, sb_bytes);
    }
  }
  if (policy_.sparse_paged) {
    size_t sum_elems = static_cast<size_t>(num_kv_heads_) * head_dim_;
    page.k_min.assign(sum_elems, std::numeric_limits<float>::infinity());
    page.k_max.assign(sum_elems, -std::numeric_limits<float>::infinity());
  }
  pages_.push_back(std::move(page));
  ptrs_dirty_ = true;
  return pages_.back();
}

void KVStoreCuda::append_kv(const void* d_k, const void* d_v, int seq_len, bool is_bf16,
                            cudaStream_t stream) {
  (void)is_bf16;
  const size_t tok_bytes_16 = static_cast<size_t>(num_kv_heads_) * head_dim_ * 2;
  int rem = seq_len;
  int src_tok = 0;

  while (rem > 0) {
    int bits_k = (n_ < policy_.prefix_tokens) ? policy_.prefix_bits : policy_.recent_bits;
    int bits_v = bits_k;
    KVPageCuda& pg = ensure_tail_page(bits_k, bits_v);
    int take = std::min(rem, policy_.page_tokens - pg.len);

    if (pg.k_bits == 16 && pg.d_k && d_k) {
      const uint8_t* src = static_cast<const uint8_t*>(d_k) + static_cast<size_t>(src_tok) * tok_bytes_16;
      uint8_t* dst = static_cast<uint8_t*>(pg.d_k) + static_cast<size_t>(pg.len) * tok_bytes_16;
      if (ctx_ && ctx_->is_initialized()) {
        VX_CUDA_CHECK(cudaMemcpyAsync(dst, src, static_cast<size_t>(take) * tok_bytes_16,
                                      cudaMemcpyDeviceToDevice, stream));
      }
    }
    if (pg.v_bits == 16 && pg.d_v && d_v) {
      const uint8_t* src = static_cast<const uint8_t*>(d_v) + static_cast<size_t>(src_tok) * tok_bytes_16;
      uint8_t* dst = static_cast<uint8_t*>(pg.d_v) + static_cast<size_t>(pg.len) * tok_bytes_16;
      if (ctx_ && ctx_->is_initialized()) {
        VX_CUDA_CHECK(cudaMemcpyAsync(dst, src, static_cast<size_t>(take) * tok_bytes_16,
                                      cudaMemcpyDeviceToDevice, stream));
      }
    }
    pg.len += take;
    n_ += take;
    src_tok += take;
    rem -= take;
  }
}

std::vector<int> KVStoreCuda::select_sparse_pages(const float* q_host, int num_q_heads) const {
  const int total = static_cast<int>(pages_.size());
  if (!policy_.sparse_paged || total <= policy_.sparse_top_pages) {
    std::vector<int> all(static_cast<size_t>(total));
    for (int i = 0; i < total; ++i) all[static_cast<size_t>(i)] = i;
    return all;
  }

  // Quest-style upper-bound score per page: sum_d max(q[d]*k_min[d], q[d]*k_max[d])
  const int gqa_ratio = std::max(1, num_q_heads / std::max(1, num_kv_heads_));
  std::vector<std::pair<float, int>> scored;
  scored.reserve(static_cast<size_t>(total));

  for (int pi = 0; pi < total; ++pi) {
    const auto& pg = pages_[static_cast<size_t>(pi)];
    // Always keep prefix and most recent page
    if (pg.start_pos < policy_.prefix_tokens || pi >= total - 2) {
      scored.push_back({std::numeric_limits<float>::infinity(), pi});
      continue;
    }
    float best = -std::numeric_limits<float>::infinity();
    for (int h = 0; h < num_q_heads; ++h) {
      int kvh = h / gqa_ratio;
      const float* qh = q_host + static_cast<size_t>(h) * head_dim_;
      const float* mn = pg.k_min.data() + static_cast<size_t>(kvh) * head_dim_;
      const float* mx = pg.k_max.data() + static_cast<size_t>(kvh) * head_dim_;
      float s = 0.0f;
      for (int d = 0; d < head_dim_; ++d) {
        s += std::max(qh[d] * mn[d], qh[d] * mx[d]);
      }
      best = std::max(best, s);
    }
    scored.push_back({best, pi});
  }

  const int keep = std::min(total, policy_.sparse_top_pages);
  std::partial_sort(scored.begin(), scored.begin() + keep, scored.end(),
                    [](const auto& a, const auto& b) { return a.first > b.first; });
  std::vector<int> out;
  out.reserve(static_cast<size_t>(keep));
  for (int i = 0; i < keep; ++i) out.push_back(scored[static_cast<size_t>(i)].second);
  std::sort(out.begin(), out.end());
  return out;
}

bool KVStoreCuda::truncate(int64_t new_n) {
  if (new_n < 0 || new_n > n_) return false;
  if (new_n == n_) return true;
  while (!pages_.empty() && pages_.back().start_pos >= new_n) {
    free_page(pages_.back());
    pages_.pop_back();
    ptrs_dirty_ = true;
  }
  if (!pages_.empty()) {
    pages_.back().len = static_cast<int>(new_n - pages_.back().start_pos);
  }
  n_ = new_n;
  return true;
}

std::vector<generic::HostTensor> KVStoreCuda::save(const std::string& prefix,
                                                   cudaStream_t stream) const {
  std::vector<generic::HostTensor> out;
  out.reserve(pages_.size() * 2);
  for (size_t i = 0; i < pages_.size(); ++i) {
    const auto& pg = pages_[i];
    if (pg.len <= 0) continue;

    generic::HostTensor kt;
    kt.name = prefix + ".p" + std::to_string(i) + ".k";
    kt.dtype = (pg.k_bits == 16) ? generic::WireDtype::BFloat16 : generic::WireDtype::UInt8;
    kt.shape = {1, num_kv_heads_, pg.len, head_dim_};
    size_t k_used = (static_cast<size_t>(pg.len) * num_kv_heads_ * head_dim_ * pg.k_bits + 7) / 8;
    kt.data.resize(k_used);
    if (pg.d_k && ctx_ && ctx_->is_initialized()) {
      VX_CUDA_CHECK(cudaMemcpyAsync(kt.data.data(), pg.d_k, k_used,
                                    cudaMemcpyDeviceToHost, stream));
    }

    generic::HostTensor vt;
    vt.name = prefix + ".p" + std::to_string(i) + ".v";
    vt.dtype = (pg.v_bits == 16) ? generic::WireDtype::BFloat16 : generic::WireDtype::UInt8;
    vt.shape = {1, num_kv_heads_, pg.len, head_dim_};
    size_t v_used = (static_cast<size_t>(pg.len) * num_kv_heads_ * head_dim_ * pg.v_bits + 7) / 8;
    vt.data.resize(v_used);
    if (pg.d_v && ctx_ && ctx_->is_initialized()) {
      VX_CUDA_CHECK(cudaMemcpyAsync(vt.data.data(), pg.d_v, v_used,
                                    cudaMemcpyDeviceToHost, stream));
    }

    out.push_back(std::move(kt));
    out.push_back(std::move(vt));
  }
  if (ctx_ && ctx_->is_initialized()) {
    VX_CUDA_CHECK(cudaStreamSynchronize(stream));
  }
  return out;
}

void KVStoreCuda::load(const std::string& prefix,
                       const std::vector<generic::HostTensor>& tensors,
                       int64_t n_tokens, cudaStream_t stream) {
  reset();
  std::unordered_map<std::string, const generic::HostTensor*> by_name;
  for (const auto& t : tensors) by_name[t.name] = &t;

  for (size_t i = 0;; ++i) {
    auto it_k = by_name.find(prefix + ".p" + std::to_string(i) + ".k");
    auto it_v = by_name.find(prefix + ".p" + std::to_string(i) + ".v");
    if (it_k == by_name.end() || it_v == by_name.end()) break;

    const auto* kt = it_k->second;
    const auto* vt = it_v->second;
    int len = kt->shape.size() >= 3 ? static_cast<int>(kt->shape[2]) : 0;
    int kb = (kt->dtype == generic::WireDtype::BFloat16 || kt->dtype == generic::WireDtype::Float16) ? 16 : policy_.hist_k_bits;
    int vb = (vt->dtype == generic::WireDtype::BFloat16 || vt->dtype == generic::WireDtype::Float16) ? 16 : policy_.hist_v_bits;

    KVPageCuda& pg = ensure_tail_page(kb, vb);
    pg.len = len;
    if (pg.d_k && !kt->data.empty() && ctx_ && ctx_->is_initialized()) {
      VX_CUDA_CHECK(cudaMemcpyAsync(pg.d_k, kt->data.data(), kt->data.size(),
                                    cudaMemcpyHostToDevice, stream));
    }
    if (pg.d_v && !vt->data.empty() && ctx_ && ctx_->is_initialized()) {
      VX_CUDA_CHECK(cudaMemcpyAsync(pg.d_v, vt->data.data(), vt->data.size(),
                                    cudaMemcpyHostToDevice, stream));
    }
    n_ += len;
  }
  n_ = n_tokens;
  if (ctx_ && ctx_->is_initialized()) {
    VX_CUDA_CHECK(cudaStreamSynchronize(stream));
  }
}

}  // namespace veystrix::engine::cuda
