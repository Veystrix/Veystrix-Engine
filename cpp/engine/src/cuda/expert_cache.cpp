#include "cuda/expert_cache.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

#if defined(__x86_64__) || defined(_M_X64)
#if defined(__AVX2__)
#include <immintrin.h>
#endif
#endif

namespace veystrix::engine::cuda {

namespace {

inline float bf16_to_f32(uint16_t b) {
  uint32_t u = static_cast<uint32_t>(b) << 16;
  float f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

inline float fp16_to_f32(uint16_t h) {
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

inline float read_scale_or_bias(const uint8_t* buf, int idx, bool is_bf16) {
  uint16_t v;
  std::memcpy(&v, buf + idx * 2, sizeof(v));
  return is_bf16 ? bf16_to_f32(v) : fp16_to_f32(v);
}

// 4-bit affine quantized matvec: y[out_dim] = W[out_dim, in_dim] * x[in_dim]
// Packed uint32 holds 8 x 4-bit nibbles (LSB-first), group_size=64.
void q4_matvec_cpu(const uint8_t* w_bytes, const uint8_t* s_bytes, const uint8_t* b_bytes,
                   const float* x, float* y, int out_dim, int in_dim,
                   int group_size, bool is_bf16) {
  const int words_per_row = in_dim / 8;
  const int groups_per_row = in_dim / group_size;
  const uint32_t* w32 = reinterpret_cast<const uint32_t*>(w_bytes);

  for (int r = 0; r < out_dim; ++r) {
    const uint32_t* row_w = w32 + static_cast<size_t>(r) * words_per_row;
    const int sb_base = r * groups_per_row;
    float acc = 0.0f;

    for (int g = 0; g < groups_per_row; ++g) {
      const float scale = read_scale_or_bias(s_bytes, sb_base + g, is_bf16);
      const float bias = b_bytes ? read_scale_or_bias(b_bytes, sb_base + g, is_bf16) : 0.0f;
      const int k_start = g * group_size;
      const int w_start = k_start / 8;
      const int w_count = group_size / 8;

#if defined(__AVX2__) && defined(__FMA__)
      __m256 vsum = _mm256_setzero_ps();
      __m256 vxsum = _mm256_setzero_ps();
      const __m256i mask4 = _mm256_set1_epi32(0xF);
      const __m256i shifts = _mm256_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28);
      for (int wi = 0; wi < w_count; ++wi) {
        uint32_t packed = row_w[w_start + wi];
        __m256i vp = _mm256_set1_epi32(static_cast<int>(packed));
        __m256i nibs = _mm256_and_si256(_mm256_srlv_epi32(vp, shifts), mask4);
        __m256 vf = _mm256_cvtepi32_ps(nibs);
        __m256 vx = _mm256_loadu_ps(x + k_start + wi * 8);
        vsum = _mm256_fmadd_ps(vf, vx, vsum);
        vxsum = _mm256_add_ps(vxsum, vx);
      }
      // Horizontal sum
      __m128 lo = _mm256_castps256_ps128(vsum);
      __m128 hi = _mm256_extractf128_ps(vsum, 1);
      __m128 s128 = _mm_add_ps(lo, hi);
      s128 = _mm_hadd_ps(s128, s128);
      s128 = _mm_hadd_ps(s128, s128);
      float dot_q = _mm_cvtss_f32(s128);

      __m128 xlo = _mm256_castps256_ps128(vxsum);
      __m128 xhi = _mm256_extractf128_ps(vxsum, 1);
      __m128 x128 = _mm_add_ps(xlo, xhi);
      x128 = _mm_hadd_ps(x128, x128);
      x128 = _mm_hadd_ps(x128, x128);
      float sum_x = _mm_cvtss_f32(x128);

      acc += scale * dot_q + bias * sum_x;
#else
      float dot_q = 0.0f;
      float sum_x = 0.0f;
      for (int wi = 0; wi < w_count; ++wi) {
        uint32_t packed = row_w[w_start + wi];
        const float* xp = x + k_start + wi * 8;
        for (int b = 0; b < 8; ++b) {
          float q = static_cast<float>((packed >> (b * 4)) & 0xFu);
          dot_q += q * xp[b];
          sum_x += xp[b];
        }
      }
      acc += scale * dot_q + bias * sum_x;
#endif
    }
    y[r] = acc;
  }
}

inline float decode_fp4_e2m1_cpu(uint8_t code) {
  static constexpr float kLut[16] = {
      0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
     -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
  };
  return kLut[code & 0xFu];
}

inline float decode_fp8_e4m3fn_cpu(uint8_t bits) {
  const float sign = (bits & 0x80u) ? -1.0f : 1.0f;
  const int exp = (bits >> 3) & 0xFu;
  const int mant = bits & 0x7u;
  if (exp == 0) return sign * std::ldexp(static_cast<float>(mant), -9);
  if (exp == 15 && mant == 7) return 0.0f;
  return sign * std::ldexp(1.0f + static_cast<float>(mant) * 0.125f, exp - 7);
}

void nvfp4_matvec_cpu(const uint8_t* w_u8, const uint8_t* s_e4m3,
                      const float* x, float* y, int out_dim, int in_dim,
                      int group_size) {
  const int bytes_per_row = in_dim / 2;
  const int groups_per_row = in_dim / group_size;
  for (int r = 0; r < out_dim; ++r) {
    const uint8_t* w_row = w_u8 + static_cast<size_t>(r) * bytes_per_row;
    const uint8_t* s_row = s_e4m3 + static_cast<size_t>(r) * groups_per_row;
    float acc = 0.0f;
    for (int g = 0; g < groups_per_row; ++g) {
      const float sc = decode_fp8_e4m3fn_cpu(s_row[g]);
      const int k_start = g * group_size;
      const int b_start = k_start / 2;
      const int b_count = group_size / 2;
      float gdot = 0.0f;
      for (int bi = 0; bi < b_count; ++bi) {
        uint8_t packed = w_row[b_start + bi];
        gdot += decode_fp4_e2m1_cpu(packed & 0xFu) * x[k_start + bi * 2];
        gdot += decode_fp4_e2m1_cpu(packed >> 4) * x[k_start + bi * 2 + 1];
      }
      acc += sc * gdot;
    }
    y[r] = acc;
  }
}

void dense_matvec_cpu(const uint8_t* w_bytes, const float* x, float* y,
                      int out_dim, int in_dim, bool is_bf16) {
  const uint16_t* w16 = reinterpret_cast<const uint16_t*>(w_bytes);
  for (int r = 0; r < out_dim; ++r) {
    const uint16_t* row = w16 + static_cast<size_t>(r) * in_dim;
    float acc = 0.0f;
    for (int c = 0; c < in_dim; ++c) {
      float w = is_bf16 ? bf16_to_f32(row[c]) : fp16_to_f32(row[c]);
      acc += w * x[c];
    }
    y[r] = acc;
  }
}

}  // namespace

ExpertCache::~ExpertCache() {
  shutdown();
}

void ExpertCache::init(CudaContext* ctx, VramSlab* slab, int device_idx,
                       size_t slot_bytes, int max_slots, int cpu_threads) {
  shutdown();
  ctx_ = ctx;
  slab_ = slab;
  device_idx_ = device_idx;
  slot_bytes_ = slot_bytes;
  max_slots_ = std::max(0, max_slots);
  gpu_hits_ = 0;
  cpu_misses_ = 0;
  promotions_ = 0;
  evictions_ = 0;
  lookup_tick_ = 0;

  if (slab_ && max_slots_ > 0 && slot_bytes_ > 0) {
    slots_.resize(static_cast<size_t>(max_slots_));
    for (int i = 0; i < max_slots_; ++i) {
      slots_[i].slot_id = i;
      slots_[i].d_blob = slab_->alloc(SlabRegion::ExpertCache, slot_bytes_);
      if (!slots_[i].d_blob) {
        slots_.resize(static_cast<size_t>(i));
        max_slots_ = i;
        break;
      }
      slots_[i].blob_bytes = slot_bytes_;
      slots_[i].alive = true;
    }
    slab_->set_expert_evict_callback(
        [this](size_t min_bytes) -> size_t { return this->evict_bytes(min_bytes); });
  }

  if (ctx_ && ctx_->is_initialized() && max_slots_ > 0 && slot_bytes_ > 0) {
    VX_CUDA_CHECK(cudaSetDevice(ctx_->device(device_idx_).caps.device_id));
    VX_CUDA_CHECK(cudaEventCreateWithFlags(&compute_done_event_, cudaEventDisableTiming));
    VX_CUDA_CHECK(cudaEventCreateWithFlags(&h2d_done_event_, cudaEventDisableTiming));
    for (int k = 0; k < 2; ++k) {
      VX_CUDA_CHECK(cudaEventCreateWithFlags(&staging_events_[k], cudaEventDisableTiming));
      staging_busy_[k] = false;
      staging_buf_[k] = ctx_->alloc_host_pinned(slot_bytes_, &staging_pinned_[k]);
    }
    staging_idx_ = 0;
  }

  if (cpu_threads <= 0) {
    unsigned hw = std::thread::hardware_concurrency();
    cpu_threads = hw > 2 ? static_cast<int>(std::min(hw / 2, 16u)) : 2;
  }
  start_workers(cpu_threads);
}

void ExpertCache::shutdown() {
  stop_workers();
  std::lock_guard<std::mutex> lock(mu_);
  if (ctx_ && ctx_->is_initialized()) {
    cudaSetDevice(ctx_->device(device_idx_).caps.device_id);
    for (int k = 0; k < 2; ++k) {
      if (staging_busy_[k] && staging_events_[k]) {
        cudaEventSynchronize(staging_events_[k]);
        staging_busy_[k] = false;
      }
      if (staging_events_[k]) {
        cudaEventDestroy(staging_events_[k]);
        staging_events_[k] = nullptr;
      }
      if (staging_buf_[k]) {
        ctx_->free_host_pinned(staging_buf_[k], slot_bytes_, staging_pinned_[k]);
        staging_buf_[k] = nullptr;
        staging_pinned_[k] = false;
      }
    }
    if (compute_done_event_) {
      cudaEventDestroy(compute_done_event_);
      compute_done_event_ = nullptr;
    }
    if (h2d_done_event_) {
      cudaEventDestroy(h2d_done_event_);
      h2d_done_event_ = nullptr;
    }
  }
  if (slab_) {
    for (auto& s : slots_) {
      if (s.d_blob) {
        slab_->free(SlabRegion::ExpertCache, s.d_blob, s.blob_bytes);
        s.d_blob = nullptr;
      }
      s.alive = false;
      s.occupied = false;
    }
  }
  slots_.clear();
  vram_map_.clear();
  pinned_keys_.clear();
  small_q_.clear();
  main_q_.clear();
  ghost_q_.clear();
  ema_scores_.clear();
  host_experts_.clear();
  lookup_tick_ = 0;
}

void ExpertCache::register_host_expert(HostExpertWeights expert) {
  std::lock_guard<std::mutex> lock(mu_);
  ExpertKey k = expert.key;
  host_experts_.insert_or_assign(k, std::move(expert));
}

const HostExpertWeights* ExpertCache::get_host_expert(const ExpertKey& key) const {
  std::lock_guard<std::mutex> lock(mu_);
  auto it = host_experts_.find(key);
  return (it == host_experts_.end()) ? nullptr : &it->second;
}

void ExpertCache::release_host_weights(const ExpertKey& key) {
  std::lock_guard<std::mutex> lock(mu_);
  auto it = host_experts_.find(key);
  if (it == host_experts_.end()) return;
  auto clear_vec = [](std::vector<uint8_t>& v) {
    v.clear();
    v.shrink_to_fit();
  };
  clear_vec(it->second.gate_w);
  clear_vec(it->second.gate_s);
  clear_vec(it->second.gate_b);
  clear_vec(it->second.up_w);
  clear_vec(it->second.up_s);
  clear_vec(it->second.up_b);
  clear_vec(it->second.down_w);
  clear_vec(it->second.down_s);
  clear_vec(it->second.down_b);
}

void ExpertCache::pin_keys(const std::vector<ExpertKey>& keys) {
  std::lock_guard<std::mutex> lock(mu_);
  for (const auto& k : keys) {
    ++pinned_keys_[k];
  }
}

void ExpertCache::unpin_keys(const std::vector<ExpertKey>& keys) {
  std::lock_guard<std::mutex> lock(mu_);
  for (const auto& k : keys) {
    auto it = pinned_keys_.find(k);
    if (it != pinned_keys_.end()) {
      if (--it->second <= 0) pinned_keys_.erase(it);
    }
  }
}

void ExpertCache::unpin_key(const ExpertKey& key) {
  std::lock_guard<std::mutex> lock(mu_);
  auto it = pinned_keys_.find(key);
  if (it != pinned_keys_.end()) {
    if (--it->second <= 0) pinned_keys_.erase(it);
  }
}

bool ExpertCache::is_pinned_locked(const ExpertKey& key) const {
  auto it = pinned_keys_.find(key);
  return it != pinned_keys_.end() && it->second > 0;
}

double ExpertCache::update_ema_locked(const ExpertKey& key, bool bump) {
  if (bump) ++lookup_tick_;
  auto& e = ema_scores_[key];
  if (lookup_tick_ > e.tick) {
    uint64_t dt = lookup_tick_ - e.tick;
    e.score = (dt > 2000) ? 0.0 : (e.score * std::pow(0.99, static_cast<double>(dt)));
    e.tick = lookup_tick_;
  }
  if (bump) e.score += 1.0;
  return e.score;
}

const VramExpertSlot* ExpertCache::lookup(const ExpertKey& key) {
  std::lock_guard<std::mutex> lock(mu_);
  const double score = update_ema_locked(key, /*bump=*/true);

  auto it = vram_map_.find(key);
  if (it == vram_map_.end()) {
    ++cpu_misses_;
    return nullptr;
  }
  auto& slot = slots_[static_cast<size_t>(it->second)];
  if (!slot.alive || !slot.occupied || !slot.d_blob) {
    vram_map_.erase(it);
    ++cpu_misses_;
    return nullptr;
  }
  ++gpu_hits_;
  if (slot.freq < 3) ++slot.freq;
  slot.ema_score = score;
  return &slot;
}

bool ExpertCache::lookup_batch(int layer, const int* eids, int count, BatchLookupResult* out) {
  std::lock_guard<std::mutex> lock(mu_);
  const bool fully_resident =
      (!host_experts_.empty() && vram_map_.size() >= host_experts_.size());
  bool all_hit = true;
  for (int i = 0; i < count; ++i) {
    ExpertKey key{layer, eids[i]};
    auto hit_hw = host_experts_.find(key);
    const HostExpertWeights* hw = (hit_hw == host_experts_.end()) ? nullptr : &hit_hw->second;
    out[i].hw = hw;
    if (!hw) {
      out[i].slot = nullptr;
      continue;
    }

    auto it = vram_map_.find(key);
    if (it == vram_map_.end()) {
      if (!fully_resident) update_ema_locked(key, /*bump=*/true);
      ++cpu_misses_;
      out[i].slot = nullptr;
      all_hit = false;
      continue;
    }
    auto& slot = slots_[static_cast<size_t>(it->second)];
    if (!slot.alive || !slot.occupied || !slot.d_blob) {
      vram_map_.erase(it);
      if (!fully_resident) update_ema_locked(key, /*bump=*/true);
      ++cpu_misses_;
      out[i].slot = nullptr;
      all_hit = false;
      continue;
    }
    ++gpu_hits_;
    if (!fully_resident) {
      if (slot.freq < 3) ++slot.freq;
      slot.ema_score = update_ema_locked(key, /*bump=*/true);
    }
    out[i].slot = &slot;
  }
  return all_hit;
}

int ExpertCache::evict_one_s3fifo_locked() {
  // S3-FIFO eviction: drain small_q_ first (promote if freq > 0, else evict to ghost_q_).
  // Bound iterations so pinned slots are rotated without infinite-looping.
  size_t small_budget = small_q_.size();
  while (small_budget > 0 && !small_q_.empty()) {
    --small_budget;
    int sid = small_q_.front();
    small_q_.pop_front();
    auto& s = slots_[static_cast<size_t>(sid)];
    if (!s.alive || !s.occupied || !s.d_blob) continue;
    if (is_pinned_locked(s.key)) {
      small_q_.push_back(sid);
      continue;
    }
    if (s.freq > 0) {
      s.in_main = true;
      s.freq = 0;
      main_q_.push_back(sid);
    } else {
      vram_map_.erase(s.key);
      ghost_q_.push_back(s.key);
      if (ghost_q_.size() > static_cast<size_t>(max_slots_ * 2 + 16)) {
        ghost_q_.pop_front();
      }
      s.occupied = false;
      ++evictions_;
      return sid;
    }
  }
  size_t main_budget = main_q_.size() * 4;
  while (main_budget > 0 && !main_q_.empty()) {
    --main_budget;
    int sid = main_q_.front();
    main_q_.pop_front();
    auto& s = slots_[static_cast<size_t>(sid)];
    if (!s.alive || !s.occupied || !s.d_blob) continue;
    if (is_pinned_locked(s.key)) {
      main_q_.push_back(sid);
      continue;
    }
    if (s.freq > 0) {
      --s.freq;
      main_q_.push_back(sid);
    } else {
      vram_map_.erase(s.key);
      s.occupied = false;
      s.in_main = false;
      ++evictions_;
      return sid;
    }
  }
  return -1;
}

const VramExpertSlot* ExpertCache::promote_async(const ExpertKey& key, cudaStream_t h2d_stream,
                                                 cudaStream_t compute_stream) {
  std::lock_guard<std::mutex> lock(mu_);
  if (slots_.empty()) return nullptr;
  if (auto it = vram_map_.find(key); it != vram_map_.end()) {
    auto& existing = slots_[static_cast<size_t>(it->second)];
    if (existing.alive && existing.occupied && existing.d_blob) {
      return &existing;
    }
    vram_map_.erase(it);
  }
  auto hit = host_experts_.find(key);
  if (hit == host_experts_.end()) return nullptr;
  const HostExpertWeights& hw = hit->second;
  if (hw.total_bytes() > slot_bytes_) return nullptr;

  // Compute aligned packed layout before allocating/evicting a slot
  size_t off = 0;
  auto next_off = [&](const std::vector<uint8_t>& src) -> size_t {
    size_t cur = off;
    if (!src.empty()) off += ((src.size() + 255) / 256) * 256;
    return cur;
  };
  const size_t gw_off = next_off(hw.gate_w);
  const size_t gs_off = next_off(hw.gate_s);
  const size_t gb_off = next_off(hw.gate_b);
  const size_t uw_off = next_off(hw.up_w);
  const size_t us_off = next_off(hw.up_s);
  const size_t ub_off = next_off(hw.up_b);
  const size_t dw_off = next_off(hw.down_w);
  const size_t ds_off = next_off(hw.down_s);
  const size_t db_off = next_off(hw.down_b);
  const size_t packed_bytes = off;
  if (packed_bytes > slot_bytes_) return nullptr;

  int target_sid = -1;
  for (int i = 0; i < static_cast<int>(slots_.size()); ++i) {
    if (slots_[i].alive && !slots_[i].occupied && slots_[i].d_blob != nullptr) {
      target_sid = i;
      break;
    }
  }
  bool evicted = false;
  if (target_sid < 0) {
    target_sid = evict_one_s3fifo_locked();
    evicted = (target_sid >= 0);
  }
  if (target_sid < 0) return nullptr;

  auto& slot = slots_[static_cast<size_t>(target_sid)];
  if (!slot.alive || !slot.d_blob || packed_bytes > slot.blob_bytes) {
    return nullptr;
  }
  bool in_ghost = std::find(ghost_q_.begin(), ghost_q_.end(), key) != ghost_q_.end();

  slot.gate_w_off = gw_off;
  slot.gate_s_off = gs_off;
  slot.gate_b_off = gb_off;
  slot.up_w_off = uw_off;
  slot.up_s_off = us_off;
  slot.up_b_off = ub_off;
  slot.down_w_off = dw_off;
  slot.down_s_off = ds_off;
  slot.down_b_off = db_off;
  slot.has_gate_b = !hw.gate_b.empty();
  slot.has_up_b = !hw.up_b.empty();
  slot.has_down_b = !hw.down_b.empty();

  if (ctx_ && ctx_->is_initialized() && packed_bytes > 0) {
    VX_CUDA_CHECK(cudaSetDevice(ctx_->device(device_idx_).caps.device_id));
    // If reusing an evicted slot, ensure prior compute_stream kernels finish reading it before H2D.
    if (evicted && compute_stream && compute_done_event_) {
      VX_CUDA_CHECK(cudaEventRecord(compute_done_event_, compute_stream));
      VX_CUDA_CHECK(cudaStreamWaitEvent(h2d_stream, compute_done_event_, 0));
    }

    if (staging_buf_[0] && staging_buf_[1]) {
      int sb = staging_idx_;
      staging_idx_ ^= 1;
      if (staging_busy_[sb]) {
        VX_CUDA_CHECK(cudaEventSynchronize(staging_events_[sb]));
        staging_busy_[sb] = false;
      }
      uint8_t* stage = static_cast<uint8_t*>(staging_buf_[sb]);
      auto pack_part = [&](const std::vector<uint8_t>& src, size_t part_off) {
        if (!src.empty()) {
          std::memcpy(stage + part_off, src.data(), src.size());
        }
      };
      pack_part(hw.gate_w, gw_off);
      pack_part(hw.gate_s, gs_off);
      pack_part(hw.gate_b, gb_off);
      pack_part(hw.up_w, uw_off);
      pack_part(hw.up_s, us_off);
      pack_part(hw.up_b, ub_off);
      pack_part(hw.down_w, dw_off);
      pack_part(hw.down_s, ds_off);
      pack_part(hw.down_b, db_off);

      VX_CUDA_CHECK(cudaMemcpyAsync(slot.d_blob, stage, packed_bytes,
                                    cudaMemcpyHostToDevice, h2d_stream));
      VX_CUDA_CHECK(cudaEventRecord(staging_events_[sb], h2d_stream));
      staging_busy_[sb] = true;
    } else {
      auto copy_part = [&](const std::vector<uint8_t>& src, size_t part_off) {
        if (!src.empty()) {
          uint8_t* dst = static_cast<uint8_t*>(slot.d_blob) + part_off;
          VX_CUDA_CHECK(cudaMemcpyAsync(dst, src.data(), src.size(),
                                        cudaMemcpyHostToDevice, h2d_stream));
        }
      };
      copy_part(hw.gate_w, gw_off);
      copy_part(hw.gate_s, gs_off);
      copy_part(hw.gate_b, gb_off);
      copy_part(hw.up_w, uw_off);
      copy_part(hw.up_s, us_off);
      copy_part(hw.up_b, ub_off);
      copy_part(hw.down_w, dw_off);
      copy_part(hw.down_s, ds_off);
      copy_part(hw.down_b, db_off);
    }

    // Order compute_stream after H2D completes so kernels see valid weights.
    if (compute_stream && h2d_done_event_) {
      VX_CUDA_CHECK(cudaEventRecord(h2d_done_event_, h2d_stream));
      VX_CUDA_CHECK(cudaStreamWaitEvent(compute_stream, h2d_done_event_, 0));
    }
  }

  slot.occupied = true;
  slot.key = key;
  slot.freq = 1;
  slot.ema_score = update_ema_locked(key, /*bump=*/false);
  slot.in_main = in_ghost;
  vram_map_[key] = target_sid;
  if (in_ghost) {
    main_q_.push_back(target_sid);
  } else {
    small_q_.push_back(target_sid);
  }
  ++promotions_;
  return &slot;
}

size_t ExpertCache::evict_bytes(size_t min_bytes) {
  std::lock_guard<std::mutex> lock(mu_);
  size_t freed = 0;
  auto erase_from_queues = [&](int sid) {
    small_q_.erase(std::remove(small_q_.begin(), small_q_.end(), sid), small_q_.end());
    main_q_.erase(std::remove(main_q_.begin(), main_q_.end(), sid), main_q_.end());
  };
  while (freed < min_bytes && !slots_.empty()) {
    int sid = -1;
    // Prefer reclaiming unoccupied alive slots before evicting occupied experts.
    for (int i = static_cast<int>(slots_.size()) - 1; i >= 0; --i) {
      if (slots_[i].alive && !slots_[i].occupied && slots_[i].d_blob) {
        sid = i;
        break;
      }
    }
    if (sid < 0) {
      sid = evict_one_s3fifo_locked();
    }
    if (sid < 0) break;

    auto& s = slots_[static_cast<size_t>(sid)];
    if (s.d_blob && slab_) {
      slab_->free(SlabRegion::ExpertCache, s.d_blob, s.blob_bytes);
      freed += s.blob_bytes;
    }
    s.d_blob = nullptr;
    s.blob_bytes = 0;
    s.occupied = false;
    s.alive = false;
    s.in_main = false;
    s.freq = 0;
    erase_from_queues(sid);
  }
  return freed;
}

void ExpertCache::compute_expert_cpu(const ExpertKey& key, const float* x_f32, float weight,
                                     float* out_f32) const {
  const HostExpertWeights* hw = get_host_expert(key);
  if (!hw) return;

  const int H = hw->hidden_size;
  const int M = hw->intermediate_size;
  std::vector<float> act(static_cast<size_t>(M), 0.0f);
  std::vector<float> out_tmp(static_cast<size_t>(H), 0.0f);

  const uint8_t* gb = hw->gate_b.empty() ? nullptr : hw->gate_b.data();
  const uint8_t* ub = hw->up_b.empty() ? nullptr : hw->up_b.data();
  const uint8_t* db = hw->down_b.empty() ? nullptr : hw->down_b.data();

  const bool is_nvfp4 = (hw->quant_mode == "nvfp4");
  if (hw->fused_w13) {
    std::vector<float> w13_out(static_cast<size_t>(2 * M), 0.0f);
    if (hw->quantized && is_nvfp4) {
      nvfp4_matvec_cpu(hw->gate_w.data(), hw->gate_s.data(),
                       x_f32, w13_out.data(), 2 * M, H, hw->group_size);
    } else if (hw->quantized) {
      q4_matvec_cpu(hw->gate_w.data(), hw->gate_s.data(), gb,
                    x_f32, w13_out.data(), 2 * M, H, hw->group_size, hw->is_bf16);
    } else {
      dense_matvec_cpu(hw->gate_w.data(), x_f32, w13_out.data(), 2 * M, H, hw->is_bf16);
    }
    for (int i = 0; i < M; ++i) {
      float g = w13_out[static_cast<size_t>(2 * i)] * hw->w13_global_scale;
      float u = w13_out[static_cast<size_t>(2 * i + 1)] * hw->w13_global_scale;
      float sig = 1.0f / (1.0f + std::exp(-g));
      float g_cap = (hw->gate_softcap > 0.0f)
                        ? (hw->gate_softcap * std::tanh(g / hw->gate_softcap))
                        : g;
      float u_cap = (hw->up_softcap > 0.0f)
                        ? (hw->up_softcap * std::tanh(u / hw->up_softcap))
                        : u;
      act[static_cast<size_t>(i)] = (g_cap * sig) * u_cap;
    }
  } else {
    std::vector<float> up(static_cast<size_t>(M), 0.0f);
    if (hw->quantized && is_nvfp4) {
      nvfp4_matvec_cpu(hw->gate_w.data(), hw->gate_s.data(),
                       x_f32, act.data(), M, H, hw->group_size);
      nvfp4_matvec_cpu(hw->up_w.data(), hw->up_s.data(),
                       x_f32, up.data(), M, H, hw->group_size);
    } else if (hw->quantized) {
      q4_matvec_cpu(hw->gate_w.data(), hw->gate_s.data(), gb,
                    x_f32, act.data(), M, H, hw->group_size, hw->is_bf16);
      q4_matvec_cpu(hw->up_w.data(), hw->up_s.data(), ub,
                    x_f32, up.data(), M, H, hw->group_size, hw->is_bf16);
    } else {
      dense_matvec_cpu(hw->gate_w.data(), x_f32, act.data(), M, H, hw->is_bf16);
      dense_matvec_cpu(hw->up_w.data(), x_f32, up.data(), M, H, hw->is_bf16);
    }
    for (int i = 0; i < M; ++i) {
      float g = act[static_cast<size_t>(i)];
      float sig = 1.0f / (1.0f + std::exp(-g));
      act[static_cast<size_t>(i)] = (g * sig) * up[static_cast<size_t>(i)];
    }
  }

  if (hw->quantized && is_nvfp4) {
    nvfp4_matvec_cpu(hw->down_w.data(), hw->down_s.data(),
                     act.data(), out_tmp.data(), H, M, hw->group_size);
  } else if (hw->quantized) {
    q4_matvec_cpu(hw->down_w.data(), hw->down_s.data(), db,
                  act.data(), out_tmp.data(), H, M, hw->group_size, hw->is_bf16);
  } else {
    dense_matvec_cpu(hw->down_w.data(), act.data(), out_tmp.data(), H, M, hw->is_bf16);
  }

  const float eff_w = weight * (hw->fused_w13 ? hw->w2_global_scale : 1.0f);
  for (int i = 0; i < H; ++i) {
    out_f32[i] = out_tmp[static_cast<size_t>(i)] * eff_w;
  }
}

void ExpertCache::start_workers(int num_threads) {
  stop_pool_ = false;
  for (int t = 0; t < num_threads; ++t) {
    workers_.emplace_back([this]() {
      for (;;) {
        CpuTask task;
        {
          std::unique_lock<std::mutex> lk(pool_mu_);
          pool_cv_.wait(lk, [this]() {
            return stop_pool_ || next_task_idx_ < pending_tasks_.size();
          });
          if (stop_pool_ && next_task_idx_ >= pending_tasks_.size()) return;
          task = pending_tasks_[next_task_idx_++];
          ++active_workers_;
        }
        compute_expert_cpu(task.key, task.x_f32, task.router_weight, task.out_f32);
        {
          std::lock_guard<std::mutex> lk(pool_mu_);
          --active_workers_;
          if (next_task_idx_ >= pending_tasks_.size() && active_workers_ == 0) {
            pool_done_cv_.notify_all();
          }
        }
      }
    });
  }
}

void ExpertCache::stop_workers() {
  {
    std::lock_guard<std::mutex> lk(pool_mu_);
    stop_pool_ = true;
  }
  pool_cv_.notify_all();
  for (auto& w : workers_) {
    if (w.joinable()) w.join();
  }
  workers_.clear();
}

void ExpertCache::run_cpu_misses(const std::vector<CpuTask>& tasks) {
  if (tasks.empty()) return;
  if (workers_.empty()) {
    for (const auto& t : tasks) {
      compute_expert_cpu(t.key, t.x_f32, t.router_weight, t.out_f32);
    }
    return;
  }
  {
    std::lock_guard<std::mutex> lk(pool_mu_);
    pending_tasks_ = tasks;
    next_task_idx_ = 0;
  }
  pool_cv_.notify_all();
  std::unique_lock<std::mutex> lk(pool_mu_);
  pool_done_cv_.wait(lk, [this]() {
    return next_task_idx_ >= pending_tasks_.size() && active_workers_ == 0;
  });
  pending_tasks_.clear();
}

ExpertCacheStats ExpertCache::stats() const {
  std::lock_guard<std::mutex> lock(mu_);
  int total_live = 0;
  int occ = 0;
  for (const auto& s : slots_) {
    if (s.alive && s.d_blob != nullptr) {
      ++total_live;
      if (s.occupied) ++occ;
    }
  }
  return ExpertCacheStats{gpu_hits_, cpu_misses_, promotions_, evictions_,
                          total_live, occ};
}

}  // namespace veystrix::engine::cuda
