#include "generic/expert_stream.hpp"

#include "generic/gguf_dequant.hpp"
#include "generic/st_index.hpp"
#include "memory_budget.hpp"

#include <dispatch/dispatch.h>
#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <list>
#include <stdexcept>
#include <unordered_map>

namespace veystrix::engine::generic {

int read_lanes() {
  static const int n = [] {
    const char* e = std::getenv("VEYSTRIX_GENERIC_READ_LANES");
    int v = e ? std::atoi(e) : 8;
    return v < 1 ? 1 : (v > 64 ? 64 : v);
  }();
  return n;
}

int prefill_read_lanes() {
  static const int n = [] {
    const char* ep = std::getenv("VEYSTRIX_GENERIC_PREFILL_READ_LANES");
    const char* e = (ep && *ep) ? ep : std::getenv("VEYSTRIX_GENERIC_READ_LANES");
    int v = (e && *e) ? std::atoi(e) : 16;
    return v < 1 ? 1 : (v > 64 ? 64 : v);
  }();
  return n;
}

// VEYSTRIX_GENERIC_ROW_ORDER=tensor (or 1; recipe knob "tensor_rows"): issue one-token decode expert rows
// tensor-major, the custom Qwen runtime's order (Flash-Next qo2: see ENGINE_AB_2026-11-20.md).
bool tensor_major_rows() {
  static const bool on = [] {
    const char* e = std::getenv("VEYSTRIX_GENERIC_ROW_ORDER");
    return e && (std::strcmp(e, "tensor") == 0 || std::strcmp(e, "1") == 0);
  }();
  return on;
}

bool rows_enabled() {
  // Default on (Ornith 12.11 -> 13.01 tok/s, identical text); VEYSTRIX_GENERIC_ROWS=0 restores pread runs.
  static const bool on = [] {
    const char* e = std::getenv("VEYSTRIX_GENERIC_ROWS");
    return !(e && std::strcmp(e, "0") == 0);
  }();
  return on;
}

namespace {

ExpertTensorLoc locate(const StIndex& idx, const std::string& name) {
  const TensorInfo& t = idx.at(name);
  if (t.shape.size() < 2) throw std::runtime_error("generic: expert tensor is not stacked: " + name);
  ExpertTensorLoc l;
  l.name = name;
  l.fd = t.fd;
  l.nocache_fd = t.nocache_fd >= 0 ? t.nocache_fd : t.fd;
  l.base = t.offset;
  l.experts = t.shape[0];
  l.row_bytes = t.nbytes / t.shape[0];
  if (l.row_bytes * t.shape[0] != t.nbytes)
    throw std::runtime_error("generic: uneven expert rows in " + name);
  for (size_t i = 1; i < t.shape.size(); ++i) l.row_shape.push_back(static_cast<int>(t.shape[i]));
  l.is_gguf = t.is_gguf;
  l.ggml_type = t.ggml_type;
  l.dtype = t.is_gguf ? mx::uint8 : dtype_from_st(t.dtype);
  return l;
}

struct ReadJob {
  int fd;
  int64_t off, len;
  uint8_t* dst;
};

// Direct zero-loss Metal GPU repacking from GGUF Q4_K / Q5_0 / Q8_0 raw bytes
// to native MLX affine quantization (group_size=32, bits=4/5/8).
// Mathematically identical to GGUF dequantization (zero quality loss) while
// avoiding BF16 materialization and enabling native Metal gather_qmm.
struct RepackedAffine {
  mx::array w, s, b;
  int bits;
  int group_size;
};

std::optional<RepackedAffine> try_repack_gguf_affine_metal(GgmlType gtype, const mx::array& raw,
                                                           int n_deq, int64_t out_dim, int64_t in_dim) {
  const int64_t total_elems = static_cast<int64_t>(n_deq) * out_dim * in_dim;
  if (total_elems <= 0) return std::nullopt;
  mx::array flat = mx::reshape(
      (n_deq < raw.shape(0)) ? mx::slice(raw, {0, 0}, {n_deq, raw.shape(1)}) : raw,
      {-1});
  try {
    if (gtype == GgmlType::Q4_K && (in_dim % 256) == 0) {
      static auto k_repack_q4k = mx::fast::metal_kernel(
          "gguf_repack_q4k_affine4_gs32", {"inp"}, {"w", "s", "b"},
          R"(
            uint sb = thread_position_in_grid.x;
            uint blk = sb >> 3;
            uint j = sb & 7;
            uint chunk = j >> 1;
            uint hi = j & 1;
            const device uchar* p = inp + blk * 144;
            float d = float(*(const device half*)(p));
            float dmin = float(*(const device half*)(p + 2));
            const device uchar* sc_ptr = p + 4;
            uchar sc = (j < 4) ? (sc_ptr[j] & 63) : ((sc_ptr[j + 4] & 0xF) | ((sc_ptr[j - 4] >> 6) << 4));
            uchar mn = (j < 4) ? (sc_ptr[j + 4] & 63) : ((sc_ptr[j + 4] >> 4) | ((sc_ptr[j] >> 6) << 4));
            s[sb] = bfloat16_t(d * float(sc));
            b[sb] = bfloat16_t(-(dmin * float(mn)));
            const device uchar* qs = p + 16 + chunk * 32;
            uint shift = hi * 4;
            uint out_w = sb * 4;
            for (uint k = 0; k < 4; ++k) {
              const device uchar* q8 = qs + k * 8;
              uint word = 0;
              for (uint i = 0; i < 8; ++i) {
                word |= (((uint(q8[i]) >> shift) & 0xFu) << (i * 4));
              }
              w[out_w + k] = word;
            }
          )");
      const int64_t n_groups = total_elems / 32;
      const int tg = static_cast<int>(std::min<int64_t>(256, n_groups));
      auto outs = k_repack_q4k(
          {flat},
          {mx::Shape{n_deq, static_cast<int>(out_dim), static_cast<int>(in_dim / 8)},
           mx::Shape{n_deq, static_cast<int>(out_dim), static_cast<int>(in_dim / 32)},
           mx::Shape{n_deq, static_cast<int>(out_dim), static_cast<int>(in_dim / 32)}},
          {mx::uint32, mx::bfloat16, mx::bfloat16},
          {static_cast<int>(n_groups), 1, 1}, {tg, 1, 1},
          {}, std::nullopt, false, mx::StreamOrDevice{});
      return RepackedAffine{std::move(outs[0]), std::move(outs[1]), std::move(outs[2]), 4, 32};
    }
    if (gtype == GgmlType::Q8_0 && (in_dim % 32) == 0) {
      static auto k_repack_q8 = mx::fast::metal_kernel(
          "gguf_repack_q8_0_affine8_gs32", {"inp"}, {"w", "s", "b"},
          R"(
            uint blk = thread_position_in_grid.x;
            const device uchar* p = inp + blk * 34;
            float d = float(*(const device half*)(p));
            s[blk] = bfloat16_t(d);
            b[blk] = bfloat16_t(-128.0f * d);
            const device uchar* qs = p + 2;
            uint out_w = blk * 8;
            for (uint k = 0; k < 8; ++k) {
              const device uchar* q4 = qs + k * 4;
              uint b0 = uint(q4[0] ^ 0x80u);
              uint b1 = uint(q4[1] ^ 0x80u);
              uint b2 = uint(q4[2] ^ 0x80u);
              uint b3 = uint(q4[3] ^ 0x80u);
              w[out_w + k] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
            }
          )");
      const int64_t n_groups = total_elems / 32;
      const int tg = static_cast<int>(std::min<int64_t>(256, n_groups));
      auto outs = k_repack_q8(
          {flat},
          {mx::Shape{n_deq, static_cast<int>(out_dim), static_cast<int>(in_dim / 4)},
           mx::Shape{n_deq, static_cast<int>(out_dim), static_cast<int>(in_dim / 32)},
           mx::Shape{n_deq, static_cast<int>(out_dim), static_cast<int>(in_dim / 32)}},
          {mx::uint32, mx::bfloat16, mx::bfloat16},
          {static_cast<int>(n_groups), 1, 1}, {tg, 1, 1},
          {}, std::nullopt, false, mx::StreamOrDevice{});
      return RepackedAffine{std::move(outs[0]), std::move(outs[1]), std::move(outs[2]), 8, 32};
    }
    if (gtype == GgmlType::Q5_0 && (in_dim % 32) == 0) {
      static auto k_repack_q5 = mx::fast::metal_kernel(
          "gguf_repack_q5_0_affine5_gs32", {"inp"}, {"w", "s", "b"},
          R"(
            uint blk = thread_position_in_grid.x;
            const device uchar* p = inp + blk * 22;
            float d = float(*(const device half*)(p));
            s[blk] = bfloat16_t(d);
            b[blk] = bfloat16_t(-16.0f * d);
            uint qh = uint(p[2]) | (uint(p[3]) << 8) | (uint(p[4]) << 16) | (uint(p[5]) << 24);
            const device uchar* qs = p + 6;
            uint q[32];
            for (uint j = 0; j < 16; ++j) {
              uchar byte = qs[j];
              q[j]      = (uint(byte & 0x0Fu)) | (((qh >> j) & 1u) << 4);
              q[j + 16] = (uint(byte >> 4))    | (((qh >> (j + 16)) & 1u) << 4);
            }
            uint words[5] = {0, 0, 0, 0, 0};
            for (uint i = 0; i < 32; ++i) {
              uint bp = i * 5;
              uint wi = bp >> 5;
              uint bo = bp & 31;
              words[wi] |= (q[i] << bo);
              if (bo > 27) words[wi + 1] |= (q[i] >> (32 - bo));
            }
            uint out_w = blk * 5;
            for (uint k = 0; k < 5; ++k) w[out_w + k] = words[k];
          )");
      const int64_t n_groups = total_elems / 32;
      const int tg = static_cast<int>(std::min<int64_t>(256, n_groups));
      auto outs = k_repack_q5(
          {flat},
          {mx::Shape{n_deq, static_cast<int>(out_dim), static_cast<int>((in_dim / 32) * 5)},
           mx::Shape{n_deq, static_cast<int>(out_dim), static_cast<int>(in_dim / 32)},
           mx::Shape{n_deq, static_cast<int>(out_dim), static_cast<int>(in_dim / 32)}},
          {mx::uint32, mx::bfloat16, mx::bfloat16},
          {static_cast<int>(n_groups), 1, 1}, {tg, 1, 1},
          {}, std::nullopt, false, mx::StreamOrDevice{});
      return RepackedAffine{std::move(outs[0]), std::move(outs[1]), std::move(outs[2]), 5, 32};
    }
  } catch (const std::exception&) {
    return std::nullopt;
  }
  return std::nullopt;
}

// Metal GPU dequantization for hot GGUF types (Q4_K, Q8_0, Q5_0).
// Returns std::nullopt for unsupported types or if Metal is unavailable.
std::optional<mx::array> try_dequantize_gguf_metal(GgmlType gtype, const mx::array& raw,
                                                   int n_deq, int64_t out_dim, int64_t in_dim) {
  const int64_t total_elems = static_cast<int64_t>(n_deq) * out_dim * in_dim;
  if (total_elems <= 0) return std::nullopt;
  mx::array flat = mx::reshape(
      (n_deq < raw.shape(0)) ? mx::slice(raw, {0, 0}, {n_deq, raw.shape(1)}) : raw,
      {-1});
  try {
    if (gtype == GgmlType::Q4_K && (in_dim % 256) == 0) {
      static auto k_q4k = mx::fast::metal_kernel(
          "gguf_dequant_q4k_bf16", {"inp"}, {"out"},
          R"(
            uint gid = thread_position_in_grid.x;
            uint b = gid >> 7;
            uint chunk = (gid >> 5) & 3;
            uint l = gid & 31;
            const device uchar* p = inp + b * 144;
            float d = float(*(const device half*)(p));
            float dmin = float(*(const device half*)(p + 2));
            const device uchar* scales = p + 4;
            uint is0 = chunk * 2;
            uint is1 = is0 + 1;
            uchar sc0 = (is0 < 4) ? (scales[is0] & 63) : ((scales[is0 + 4] & 0xF) | ((scales[is0 - 4] >> 6) << 4));
            uchar m0  = (is0 < 4) ? (scales[is0 + 4] & 63) : ((scales[is0 + 4] >> 4) | ((scales[is0] >> 6) << 4));
            uchar sc1 = (is1 < 4) ? (scales[is1] & 63) : ((scales[is1 + 4] & 0xF) | ((scales[is1 - 4] >> 6) << 4));
            uchar m1  = (is1 < 4) ? (scales[is1 + 4] & 63) : ((scales[is1 + 4] >> 4) | ((scales[is1] >> 6) << 4));
            float d1 = d * float(sc0);
            float mn1 = dmin * float(m0);
            float d2 = d * float(sc1);
            float mn2 = dmin * float(m1);
            uchar q = p[16 + chunk * 32 + l];
            uint out_base = b * 256 + chunk * 64 + l;
            out[out_base] = bfloat16_t(d1 * float(q & 0x0F) - mn1);
            out[out_base + 32] = bfloat16_t(d2 * float(q >> 4) - mn2);
          )");
      const int64_t n_blocks = total_elems / 256;
      return k_q4k({flat}, {mx::Shape{n_deq, static_cast<int>(out_dim), static_cast<int>(in_dim)}},
                   {mx::bfloat16}, {static_cast<int>(n_blocks * 128), 1, 1}, {256, 1, 1},
                   {}, std::nullopt, false, mx::StreamOrDevice{})[0];
    }
    if (gtype == GgmlType::Q8_0 && (in_dim % 32) == 0) {
      static auto k_q8 = mx::fast::metal_kernel(
          "gguf_dequant_q8_0_bf16", {"inp"}, {"out"},
          R"(
            uint gid = thread_position_in_grid.x;
            uint b = gid >> 5;
            uint l = gid & 31;
            const device uchar* p = inp + b * 34;
            float d = float(*(const device half*)(p));
            int8_t q = as_type<int8_t>(p[2 + l]);
            out[gid] = bfloat16_t(d * float(q));
          )");
      return k_q8({flat}, {mx::Shape{n_deq, static_cast<int>(out_dim), static_cast<int>(in_dim)}},
                  {mx::bfloat16}, {static_cast<int>(total_elems), 1, 1}, {256, 1, 1},
                  {}, std::nullopt, false, mx::StreamOrDevice{})[0];
    }
    if (gtype == GgmlType::Q5_0 && (in_dim % 32) == 0) {
      static auto k_q5 = mx::fast::metal_kernel(
          "gguf_dequant_q5_0_bf16", {"inp"}, {"out"},
          R"(
            uint gid = thread_position_in_grid.x;
            uint b = gid >> 4;
            uint j = gid & 15;
            const device uchar* p = inp + b * 22;
            float d = float(*(const device half*)(p));
            uint qh = uint(p[2]) | (uint(p[3]) << 8) | (uint(p[4]) << 16) | (uint(p[5]) << 24);
            uchar qs = p[6 + j];
            uint xh0 = ((qh >> j) << 4) & 0x10u;
            uint xh1 = (qh >> (j + 12)) & 0x10u;
            int x0 = int((qs & 0x0Fu) | xh0) - 16;
            int x1 = int((qs >> 4) | xh1) - 16;
            uint out_base = b * 32 + j;
            out[out_base] = bfloat16_t(float(x0) * d);
            out[out_base + 16] = bfloat16_t(float(x1) * d);
          )");
      const int64_t n_blocks = total_elems / 32;
      return k_q5({flat}, {mx::Shape{n_deq, static_cast<int>(out_dim), static_cast<int>(in_dim)}},
                  {mx::bfloat16}, {static_cast<int>(n_blocks * 16), 1, 1}, {256, 1, 1},
                  {}, std::nullopt, false, mx::StreamOrDevice{})[0];
    }
  } catch (const std::exception&) {
    return std::nullopt;
  }
  return std::nullopt;
}

// Global bounded LRU cache for hot streamed GGUF experts, stored repacked as
// MLX 4-bit/8-bit affine (w, s, b) so looped/repeated decode hits zero disk I/O
// and runs Metal gather_qmm instead of BF16 gather_mm.
struct CachedExpert {
  std::vector<mx::array> w, s, b;
  size_t bytes = 0;
};

class ExpertLruCache {
 public:
  static ExpertLruCache& instance() {
    static ExpertLruCache c;
    return c;
  }

  static size_t budget_bytes() {
    static const size_t cap = []() -> size_t {
      const char* e = std::getenv("VEYSTRIX_EXPERT_CACHE_MB");
      if (e && *e) {
        const long mb = std::atol(e);
        return mb <= 0 ? 0 : static_cast<size_t>(mb) << 20;
      }
      // Default off: OS page cache is the expert cache on 16 GB (avoids double-buffering & swap).
      return 0;
    }();
    return cap;
  }

  bool get(const void* layer, int expert_id, CachedExpert& out) {
    if (budget_bytes() == 0) return false;
    std::lock_guard<std::mutex> lk(mu_);
    auto it = map_.find(make_key(layer, expert_id));
    if (it == map_.end()) return false;
    lru_.splice(lru_.begin(), lru_, it->second);
    out = it->second->val;
    return true;
  }

  bool check_pressure_and_maybe_evict() {
    if (membudget::memory_pressure_level() >= 4 ||
        membudget::available_ram_bytes() < (size_t{1536} << 20)) {
      evict_to(total_bytes_ / 2);
      return false;
    }
    return true;
  }

  void put_unchecked(const void* layer, int expert_id, CachedExpert entry) {
    const size_t cap = budget_bytes();
    if (cap == 0 || entry.bytes > cap) return;
    std::lock_guard<std::mutex> lk(mu_);
    const uint64_t k = make_key(layer, expert_id);
    auto it = map_.find(k);
    if (it != map_.end()) {
      total_bytes_ -= it->second->val.bytes;
      it->second->val = std::move(entry);
      total_bytes_ += it->second->val.bytes;
      lru_.splice(lru_.begin(), lru_, it->second);
    } else {
      lru_.push_front(Node{k, layer, std::move(entry)});
      map_[k] = lru_.begin();
      total_bytes_ += lru_.front().val.bytes;
    }
    evict_to_locked(cap);
  }

  void put(const void* layer, int expert_id, CachedExpert entry) {
    if (!check_pressure_and_maybe_evict()) return;
    put_unchecked(layer, expert_id, std::move(entry));
  }

  void invalidate_layer(const void* layer) {
    std::lock_guard<std::mutex> lk(mu_);
    for (auto it = lru_.begin(); it != lru_.end();) {
      if (it->layer == layer) {
        total_bytes_ -= it->val.bytes;
        map_.erase(it->key);
        it = lru_.erase(it);
      } else {
        ++it;
      }
    }
  }

 private:
  struct Node {
    uint64_t key;
    const void* layer;
    CachedExpert val;
  };

  static uint64_t make_key(const void* layer, int expert_id) {
    const uint64_t h = reinterpret_cast<uintptr_t>(layer);
    return (h << 16) ^ static_cast<uint64_t>(static_cast<uint32_t>(expert_id));
  }

  void evict_to(size_t target) {
    std::lock_guard<std::mutex> lk(mu_);
    evict_to_locked(target);
  }

  void evict_to_locked(size_t target) {
    while (total_bytes_ > target && !lru_.empty()) {
      auto& back = lru_.back();
      total_bytes_ -= back.val.bytes;
      map_.erase(back.key);
      lru_.pop_back();
    }
  }

  std::mutex mu_;
  std::list<Node> lru_;
  std::unordered_map<uint64_t, std::list<Node>::iterator> map_;
  size_t total_bytes_ = 0;
};

}  // namespace

ExpertLayer::ExpertLayer(const StIndex& idx, const std::vector<std::string>& proj_paths,
                         const std::vector<std::pair<int, int>>& quant, bool resident,
                         const std::vector<std::string>& modes)
    : resident_(resident), initially_resident_(resident) {
  if (proj_paths.size() != quant.size()) throw std::runtime_error("generic: expert quant size");
  for (size_t p = 0; p < proj_paths.size(); ++p) {
    const std::string& path = proj_paths[p];
    ExpertProjLoc pl;
    pl.w = locate(idx, path + ".weight");
    pl.is_gguf = pl.w.is_gguf;
    pl.has_s = !pl.is_gguf;
    pl.group_size = quant[p].first;
    pl.bits = quant[p].second;
    pl.mode = (p < modes.size() && !modes[p].empty()) ? modes[p] : (pl.is_gguf ? "gguf" : "affine");
    if (pl.is_gguf) {
      is_gguf_ = true;
      pl.has_b = false;
      pl.has_gs = idx.has(path + ".global_scale");
      if (pl.has_gs) {
        // GGUF NVFP4 outer_scale is already amax / denominator (do not divide by 2688 again).
        pl.global_scale = mx::astype(idx.load(path + ".global_scale"), mx::float32);
        mx::eval(pl.global_scale);
      }
      if (pl.w.row_shape.size() != 2)
        throw std::runtime_error("generic: GGUF expert tensor must be 3-D [E, out, in]: " + path);
      if (experts_ == 0) experts_ = static_cast<int>(pl.w.experts);
      if (pl.w.experts != experts_)
        throw std::runtime_error("generic: expert count mismatch at " + path);
      projs_.push_back(pl);
      continue;
    }
    pl.s = locate(idx, path + ".scales");
    pl.has_b = idx.has(path + ".biases");
    if (pl.has_b) pl.b = locate(idx, path + ".biases");
    pl.has_gs = idx.has(path + ".global_scale");
    if (pl.has_gs) {
      // NVFP4 checkpoints store per-expert global_amax in global_scale; MLX's nvfp4
      // dequantize/gather_qmm produces e2m1 * e4m3fn (max 6 * 448 = 2688.0), so the
      // effective weight multiplier is global_scale / 2688.0.
      mx::array gs = mx::astype(idx.load(path + ".global_scale"), mx::float32);
      if (pl.mode == "nvfp4") gs = mx::divide(gs, mx::array(2688.0f, mx::float32));
      pl.global_scale = gs;
      mx::eval(pl.global_scale);
    }
    if (experts_ == 0) experts_ = static_cast<int>(pl.w.experts);
    if (pl.w.experts != experts_ || pl.s.experts != experts_ || (pl.has_b && pl.b.experts != experts_))
      throw std::runtime_error("generic: expert count mismatch at " + path);
    // Packed in-dim must agree with scales: w[-1]*elem_bits/bits == s[-1]*gs.
    const int elem_bits = static_cast<int>(mx::size_of(pl.w.dtype)) * 8;
    const int64_t in_w = static_cast<int64_t>(pl.w.row_shape.back()) * elem_bits / pl.bits;
    const int64_t in_s = static_cast<int64_t>(pl.s.row_shape.back()) * pl.group_size;
    if (in_w != in_s)
      throw std::runtime_error("generic: quantization of " + path + " does not match the recipe (" +
                               std::to_string(in_w) + " vs " + std::to_string(in_s) + ")");
    projs_.push_back(pl);
  }
  if (resident_) {
    if (is_gguf_) {
      resident_ = false;  // load_gguf_resident() will populate and flip to true
      load_gguf_resident();
    } else {
      for (const auto& pl : projs_) {
        res_w_.push_back(idx.load(pl.w.name));
        res_s_.push_back(idx.load(pl.s.name));
        if (pl.has_b) res_b_.push_back(idx.load(pl.b.name));
      }
      std::vector<mx::array> all(res_w_);
      all.insert(all.end(), res_s_.begin(), res_s_.end());
      all.insert(all.end(), res_b_.begin(), res_b_.end());
      mx::eval(all);
      mx::clear_cache();
    }
  }
}

void ExpertLayer::load_gguf_resident() {
  res_w_.clear();
  res_s_.clear();
  res_b_.clear();
  // Repack Q4_K/Q5_0/Q8_0 directly on Metal GPU to zero-loss MLX affine
  // (group_size=32, bits=4/5/8). Read with F_NOCACHE in parallel across
  // experts so we never pollute the OS page cache needed by streamed layers
  // and avoid redundant concatenate copies.
  constexpr int kBatch = 32;
  for (auto& pl : projs_) {
    const int64_t out_dim = pl.w.row_shape[0];
    const int64_t in_dim = pl.w.row_shape[1];
    const int64_t elems_per_expert = out_dim * in_dim;
    const GgmlType gtype = static_cast<GgmlType>(pl.w.ggml_type);
    const bool keep_bf16 = (pl.bits == 0);
    int bits = (pl.bits == 2 || pl.bits == 3 || pl.bits == 4 || pl.bits == 5 || pl.bits == 6 || pl.bits == 8)
                   ? pl.bits
                   : 4;
    int gs = pl.group_size > 0 ? pl.group_size : 64;
    const bool direct_metal =
        !keep_bf16 &&
        ((gtype == GgmlType::Q4_K && (in_dim % 256) == 0) ||
         ((gtype == GgmlType::Q8_0 || gtype == GgmlType::Q5_0) && (in_dim % 32) == 0));
    if (direct_metal) {
      const int64_t total_bytes = pl.w.row_bytes * experts_;
      mx::allocator::Buffer raw_buf = mx::allocator::malloc(static_cast<size_t>(total_bytes));
      auto* dst_base = static_cast<uint8_t*>(raw_buf.raw_ptr());
      const int fd = pl.w.nocache_fd;
      const int64_t base_off = pl.w.base;
      const int64_t rb = pl.w.row_bytes;
      const int lanes = std::min(prefill_read_lanes(), std::max(1, experts_));
      const int per_lane = (experts_ + lanes - 1) / lanes;
      std::atomic<bool> io_ok{true};
      std::atomic<bool>* io_ok_p = &io_ok;
      dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
      dispatch_apply(static_cast<size_t>(lanes), q, ^(size_t t) {
        const int e0 = static_cast<int>(t) * per_lane;
        const int e1 = std::min(experts_, e0 + per_lane);
        if (e0 >= e1) return;
        const int64_t len = static_cast<int64_t>(e1 - e0) * rb;
        const int64_t off = base_off + static_cast<int64_t>(e0) * rb;
        uint8_t* dst = dst_base + static_cast<int64_t>(e0) * rb;
        int64_t done = 0;
        while (done < len) {
          const ssize_t got = ::pread(fd, dst + done, static_cast<size_t>(len - done),
                                      static_cast<off_t>(off + done));
          if (got > 0) done += got;
          else if (got < 0 && errno == EINTR) continue;
          else {
            io_ok_p->store(false, std::memory_order_relaxed);
            return;
          }
        }
      });
      if (!io_ok.load(std::memory_order_relaxed)) {
        throw std::runtime_error("generic: parallel pread failed in load_gguf_resident (" + pl.w.name + ")");
      }
      mx::array raw(raw_buf, mx::Shape{experts_, static_cast<int>(rb)}, mx::uint8);
      if (auto rep = try_repack_gguf_affine_metal(gtype, raw, experts_, out_dim, in_dim)) {
        mx::eval(std::vector<mx::array>{rep->w, rep->s, rep->b});
        res_w_.push_back(std::move(rep->w));
        res_s_.push_back(std::move(rep->s));
        res_b_.push_back(std::move(rep->b));
        pl.group_size = rep->group_size;
        pl.bits = rep->bits;
        pl.mode = "affine";
        pl.has_s = true;
        pl.has_b = true;
        mx::clear_cache();
        continue;
      }
    }
    std::vector<mx::array> ws, ss, bs;
    for (int e0 = 0; e0 < experts_; e0 += kBatch) {
      const int cnt = std::min(kBatch, experts_ - e0);
      const int64_t read_bytes = pl.w.row_bytes * cnt;
      std::vector<uint8_t> raw_buf(static_cast<size_t>(read_bytes));
      pread_full(pl.w.nocache_fd, raw_buf.data(), read_bytes,
                 pl.w.base + static_cast<int64_t>(e0) * pl.w.row_bytes);
      mx::allocator::Buffer bf16_buf =
          mx::allocator::malloc(static_cast<size_t>(cnt * elems_per_expert) * sizeof(uint16_t));
      auto* dst16 = static_cast<uint16_t*>(bf16_buf.raw_ptr());
      const uint8_t* src_base = raw_buf.data();
      const int64_t rb = pl.w.row_bytes;
      dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
      dispatch_apply(static_cast<size_t>(cnt), q, ^(size_t j) {
        dequantize_rows_bf16(gtype, src_base + static_cast<int64_t>(j) * rb,
                             dst16 + static_cast<int64_t>(j) * elems_per_expert,
                             out_dim, in_dim);
      });
      mx::array bf16(bf16_buf, mx::Shape{cnt, static_cast<int>(out_dim), static_cast<int>(in_dim)}, mx::bfloat16);
      if (keep_bf16) {
        mx::eval(bf16);
        ws.push_back(std::move(bf16));
      } else {
        auto qs = mx::quantize(bf16, gs, bits, "affine");
        mx::eval(qs);
        ws.push_back(std::move(qs[0]));
        ss.push_back(std::move(qs[1]));
        bs.push_back(std::move(qs[2]));
      }
    }
    mx::array fw = ws.size() == 1 ? ws[0] : mx::concatenate(ws, 0);
    if (keep_bf16) {
      mx::eval(fw);
      res_w_.push_back(std::move(fw));
      pl.mode = "bf16";
      pl.has_s = false;
      pl.has_b = false;
    } else {
      mx::array fs = ss.size() == 1 ? ss[0] : mx::concatenate(ss, 0);
      mx::array fb = bs.size() == 1 ? bs[0] : mx::concatenate(bs, 0);
      mx::eval(std::vector<mx::array>{fw, fs, fb});
      res_w_.push_back(std::move(fw));
      res_s_.push_back(std::move(fs));
      res_b_.push_back(std::move(fb));
      pl.group_size = gs;
      pl.bits = bits;
      pl.mode = "affine";
      pl.has_s = true;
      pl.has_b = true;
    }
    mx::clear_cache();
  }
  resident_ = true;
}

std::vector<mx::array> ExpertLayer::dequantize_gguf_row(const ExpertSet& set, int row_idx) const {
  std::vector<mx::array> out;
  out.reserve(projs_.size());
  for (size_t p = 0; p < projs_.size(); ++p) {
    const auto& pl = projs_[p];
    const int64_t out_dim = pl.w.row_shape[0];
    const int64_t in_dim = pl.w.row_shape[1];
    mx::allocator::Buffer bf16_buf =
        mx::allocator::malloc(static_cast<size_t>(out_dim * in_dim) * sizeof(uint16_t));
    const uint8_t* src = set.w[p].data<uint8_t>() + static_cast<int64_t>(row_idx) * pl.w.row_bytes;
    dequantize_rows_bf16(static_cast<GgmlType>(pl.w.ggml_type), src,
                         static_cast<uint16_t*>(bf16_buf.raw_ptr()), out_dim, in_dim);
    out.push_back(mx::array(bf16_buf, mx::Shape{1, static_cast<int>(out_dim), static_cast<int>(in_dim)},
                            mx::bfloat16));
  }
  return out;
}

void ExpertLayer::dequantize_gguf_set(ExpertSet& set, int n_active) const {
  if (!is_gguf_ || !set.gguf_raw) return;
  const size_t n_projs = projs_.size();
  // Fast zero-loss path: repack Q4_K/Q5_0/Q8_0 directly to native MLX affine
  // (group_size=32, bits=4/5/8) on Metal GPU so callers run gather_qmm instead
  // of materializing BF16 weights.
  bool all_repacked = (n_projs > 0);
  std::vector<mx::array> rw, rs, rb;
  std::vector<int> q_bits, q_gs;
  rw.reserve(n_projs);
  rs.reserve(n_projs);
  rb.reserve(n_projs);
  q_bits.reserve(n_projs);
  q_gs.reserve(n_projs);
  for (size_t p = 0; p < n_projs; ++p) {
    const auto& pl = projs_[p];
    const mx::array& raw = set.w[p];
    const int n_total = raw.shape(0);
    const int n_deq = (n_active > 0 && n_active < n_total) ? n_active : n_total;
    const int64_t out_dim = pl.w.row_shape[0];
    const int64_t in_dim = pl.w.row_shape[1];
    const GgmlType gtype = static_cast<GgmlType>(pl.w.ggml_type);
    if (auto rep = try_repack_gguf_affine_metal(gtype, raw, n_deq, out_dim, in_dim)) {
      rw.push_back(std::move(rep->w));
      rs.push_back(std::move(rep->s));
      rb.push_back(std::move(rep->b));
      q_bits.push_back(rep->bits);
      q_gs.push_back(rep->group_size);
    } else {
      all_repacked = false;
      break;
    }
  }
  if (all_repacked) {
    set.w = std::move(rw);
    set.s = std::move(rs);
    set.b = std::move(rb);
    set.q_bits = std::move(q_bits);
    set.q_gs = std::move(q_gs);
    set.affine_override = true;
    set.gguf_raw = false;
    return;
  }
  for (size_t p = 0; p < n_projs; ++p) {
    const auto& pl = projs_[p];
    const mx::array& raw = set.w[p];
    const int n_total = raw.shape(0);
    const int n_deq = (n_active > 0 && n_active < n_total) ? n_active : n_total;
    const int64_t out_dim = pl.w.row_shape[0];
    const int64_t in_dim = pl.w.row_shape[1];
    const GgmlType gtype = static_cast<GgmlType>(pl.w.ggml_type);
    if (auto metal_out = try_dequantize_gguf_metal(gtype, raw, n_deq, out_dim, in_dim)) {
      set.w[p] = std::move(*metal_out);
      continue;
    }
    const int64_t elems_per_expert = out_dim * in_dim;
    mx::allocator::Buffer bf16_buf =
        mx::allocator::malloc(static_cast<size_t>(n_deq * elems_per_expert) * sizeof(uint16_t));
    auto* dst16 = static_cast<uint16_t*>(bf16_buf.raw_ptr());
    const uint8_t* src_base = raw.data<uint8_t>();
    const int64_t row_b = pl.w.row_bytes;
    if (n_deq == 1) {
      dequantize_rows_bf16(gtype, src_base, dst16, out_dim, in_dim);
    } else {
      dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
      dispatch_apply(static_cast<size_t>(n_deq), q, ^(size_t j) {
        dequantize_rows_bf16(gtype, src_base + static_cast<int64_t>(j) * row_b,
                             dst16 + static_cast<int64_t>(j) * elems_per_expert,
                             out_dim, in_dim);
      });
    }
    set.w[p] = mx::array(bf16_buf, mx::Shape{n_deq, static_cast<int>(out_dim), static_cast<int>(in_dim)}, mx::bfloat16);
  }
  set.s.clear();
  set.b.clear();
  set.affine_override = false;
  set.gguf_raw = false;
}

int64_t ExpertLayer::bytes_per_expert() const {
  if (resident_ && is_gguf_) {
    int64_t t = 0;
    for (size_t i = 0; i < res_w_.size(); ++i) {
      int64_t b = res_w_[i].nbytes();
      if (i < res_s_.size()) b += res_s_[i].nbytes();
      if (i < res_b_.size()) b += res_b_[i].nbytes();
      t += b / experts_;
    }
    return t;
  }
  int64_t t = 0;
  for (const auto& p : projs_) {
    t += p.w.row_bytes + (p.has_s ? p.s.row_bytes : 0) + ((!p.is_gguf && p.has_b) ? p.b.row_bytes : 0);
  }
  return t;
}

ExpertSet ExpertLayer::plan(const std::vector<int>& wanted, std::vector<rowfetch::Row>& rows, bool decode) const {
  if (resident_) throw std::runtime_error("generic: plan() on resident experts");
  if (wanted.empty()) throw std::runtime_error("generic: empty expert fetch");
  ExpertSet set;
  set.wanted = wanted;
  set.gguf_raw = is_gguf_;
  const int n = static_cast<int>(wanted.size());
  // Full-layer prefill reads (>=64 cold experts) bypass mmap and the OS page cache
  // via F_NOCACHE on every Mac tier so streaming multi-GiB cold weights never bloats
  // RAM or evicts hot decode/app pages into swap. Decode keeps mmap+memcpy speed.
  const bool nocache_prefill = !decode && n >= 64;
  const bool use_map = !nocache_prefill && rowfetch::mmap_enabled();
  std::vector<const ExpertTensorLoc*> locs;
  std::vector<uint8_t*> bases;
  auto alloc = [&](const ExpertTensorLoc& l) -> mx::array {
    const int64_t bytes = l.row_bytes * n;
    mx::allocator::Buffer buf = mx::allocator::malloc(static_cast<size_t>(bytes));
    locs.push_back(&l);
    bases.push_back(static_cast<uint8_t*>(buf.raw_ptr()));
    set.bytes += bytes;
    if (l.is_gguf) {
      return mx::array(buf, mx::Shape{n, static_cast<int>(l.row_bytes)}, mx::uint8);
    }
    mx::Shape shape{n};
    shape.insert(shape.end(), l.row_shape.begin(), l.row_shape.end());
    return mx::array(buf, shape, l.dtype);
  };
  for (const auto& p : projs_) {
    set.w.push_back(alloc(p.w));
    if (p.has_s) set.s.push_back(alloc(p.s));
    if (!p.is_gguf && p.has_b) set.b.push_back(alloc(p.b));
  }
  rows.reserve(rows.size() + locs.size() * static_cast<size_t>(n));
  for (int j = 0; j < n; ++j) {
    for (size_t t = 0; t < locs.size(); ++t) {
      const ExpertTensorLoc& l = *locs[t];
      rowfetch::Row r;
      r.fd = nocache_prefill ? l.nocache_fd : l.fd;
      r.map = use_map ? rowfetch::shard_map(l.fd) : nullptr;
      r.offset = l.base + static_cast<int64_t>(wanted[static_cast<size_t>(j)]) * l.row_bytes;
      r.length = l.row_bytes;
      r.dst = bases[t] + static_cast<int64_t>(j) * l.row_bytes;
      r.group = j;
      rows.push_back(r);
    }
  }
  if (decode && tensor_major_rows()) {
    const size_t T = locs.size(), first = rows.size() - T * static_cast<size_t>(n);
    std::vector<rowfetch::Row> tm;
    tm.reserve(T * static_cast<size_t>(n));
    for (size_t t = 0; t < T; ++t)
      for (int j = 0; j < n; ++j) tm.push_back(rows[first + static_cast<size_t>(j) * T + t]);
    std::copy(tm.begin(), tm.end(), rows.begin() + static_cast<std::ptrdiff_t>(first));
  }
  std::vector<uint32_t> remap(static_cast<size_t>(experts_), 0u);
  for (int i = 0; i < n; ++i) remap[static_cast<size_t>(wanted[i])] = static_cast<uint32_t>(i);
  set.remap = mx::array(remap.data(), mx::Shape{experts_}, mx::uint32);
  return set;
}

ExpertSet ExpertLayer::alloc_stacks(int capacity) const {
  if (resident_) throw std::runtime_error("generic: alloc_stacks() on resident experts");
  ExpertSet set;
  set.gguf_raw = is_gguf_;
  auto alloc = [&](const ExpertTensorLoc& l) -> mx::array {
    mx::allocator::Buffer buf = mx::allocator::malloc(static_cast<size_t>(l.row_bytes * capacity));
    set.bases.push_back(static_cast<uint8_t*>(buf.raw_ptr()));
    if (l.is_gguf) {
      return mx::array(buf, mx::Shape{capacity, static_cast<int>(l.row_bytes)}, mx::uint8);
    }
    mx::Shape shape{capacity};
    shape.insert(shape.end(), l.row_shape.begin(), l.row_shape.end());
    return mx::array(buf, shape, l.dtype);
  };
  for (const auto& p : projs_) {
    set.w.push_back(alloc(p.w));
    if (p.has_s) set.s.push_back(alloc(p.s));
    if (!p.is_gguf && p.has_b) set.b.push_back(alloc(p.b));
  }
  return set;
}

void ExpertLayer::add_rows(const ExpertSet& set, const std::vector<int>& experts, int first_row, int group_base,
                           std::vector<rowfetch::Row>& rows, bool nocache) const {
  const bool use_map = !nocache && rowfetch::mmap_enabled();
  size_t t = 0;
  auto one = [&](const ExpertTensorLoc& l) {
    uint8_t* base = set.bases.at(t++);
    const uint8_t* map = use_map ? rowfetch::shard_map(l.fd) : nullptr;
    for (size_t i = 0; i < experts.size(); ++i) {
      rowfetch::Row r;
      r.fd = nocache ? l.nocache_fd : l.fd;
      r.map = map;
      r.offset = l.base + static_cast<int64_t>(experts[i]) * l.row_bytes;
      r.length = l.row_bytes;
      r.dst = base + static_cast<int64_t>(first_row + static_cast<int>(i)) * l.row_bytes;
      r.group = group_base + static_cast<int>(i);
      rows.push_back(r);
    }
  };
  for (const auto& p : projs_) {
    one(p.w);
    if (p.has_s) one(p.s);
    if (!p.is_gguf && p.has_b) one(p.b);
  }
}

std::vector<rowfetch::Row> ExpertLayer::prefetch_rows(const std::vector<int>& experts) const {
  std::vector<rowfetch::Row> rows;
  if (resident_) return rows;
  for (const auto& p : projs_) {
    for (const ExpertTensorLoc* l : {&p.w, p.has_s ? &p.s : nullptr, (!p.is_gguf && p.has_b) ? &p.b : nullptr}) {
      if (!l) continue;
      const uint8_t* map = rowfetch::shard_map(l->fd);
      for (int e : experts) {
        rowfetch::Row r;
        r.fd = l->fd;
        r.map = map;
        r.offset = l->base + static_cast<int64_t>(e) * l->row_bytes;
        r.length = l->row_bytes;
        rows.push_back(r);
      }
    }
  }
  return rows;
}

bool ExpertLayer::supports_metal_repack() const {
  if (!is_gguf_ || projs_.empty()) return false;
  for (const auto& pl : projs_) {
    const GgmlType gt = static_cast<GgmlType>(pl.w.ggml_type);
    const int64_t in_dim = pl.w.row_shape[1];
    const bool ok =
        (gt == GgmlType::Q4_K && (in_dim % 256) == 0) ||
        ((gt == GgmlType::Q8_0 || gt == GgmlType::Q5_0) && (in_dim % 32) == 0);
    if (!ok) return false;
  }
  return true;
}

ExpertLayer::~ExpertLayer() {
  ExpertLruCache::instance().invalidate_layer(this);
}

ExpertSet ExpertLayer::fetch(const std::vector<int>& wanted, bool decode) const {
  ExpertSet set;
  if (resident_) {
    set.w = res_w_;
    set.s = res_s_;
    set.b = res_b_;
    return set;
  }
  if (wanted.empty()) throw std::runtime_error("generic: empty expert fetch");
  if (decode && is_gguf_ && rows_enabled() && ExpertLruCache::budget_bytes() > 0) {
    auto& cache = ExpertLruCache::instance();
    const size_t n = wanted.size();
    const size_t n_projs = projs_.size();
    bool can_affine = true;
    std::vector<int> q_bits(n_projs, 4);
    std::vector<int> q_gs(n_projs, 64);
    for (size_t p = 0; p < n_projs; ++p) {
      if (projs_[p].bits == 0) {
        can_affine = false;
        break;
      }
      const GgmlType gt = static_cast<GgmlType>(projs_[p].w.ggml_type);
      if (gt == GgmlType::Q4_K && (projs_[p].w.row_shape[1] % 256) == 0) {
        q_bits[p] = 4;
        q_gs[p] = 32;
      } else if (gt == GgmlType::Q5_0 && (projs_[p].w.row_shape[1] % 32) == 0) {
        q_bits[p] = 5;
        q_gs[p] = 32;
      } else if (gt == GgmlType::Q8_0 && (projs_[p].w.row_shape[1] % 32) == 0) {
        q_bits[p] = 8;
        q_gs[p] = 32;
      } else {
        const int b = projs_[p].bits;
        q_bits[p] = (b == 2 || b == 3 || b == 4 || b == 5 || b == 6 || b == 8) ? b : 4;
        q_gs[p] = projs_[p].group_size > 0 ? projs_[p].group_size : 64;
      }
    }
    if (can_affine) {
      std::vector<CachedExpert> hits(n);
      std::vector<bool> is_hit(n, false);
      std::vector<int> missing;
      std::vector<size_t> missing_pos;
      for (size_t i = 0; i < n; ++i) {
        if (cache.get(this, wanted[i], hits[i])) {
          is_hit[i] = true;
        } else {
          missing.push_back(wanted[i]);
          missing_pos.push_back(i);
        }
      }
      int rows_memcpy = 0, rows_pread = 0;
      int64_t read_bytes = 0;
      if (!missing.empty()) {
        std::vector<rowfetch::Row> rows;
        ExpertSet mset = plan(missing, rows, /*decode=*/true);
        rowfetch::Fetch f(std::move(rows), static_cast<int>(missing.size()), read_lanes());
        while (f.next_ready() >= 0) {
        }
        if (!f.ok()) {
          const std::string layer_name = projs_.empty() ? "unknown" : projs_[0].w.name;
          throw std::runtime_error("generic: expert read failed (" + layer_name + "): " + f.error_detail());
        }
        const rowfetch::Stats st = f.stats();
        rows_memcpy = st.memcpy_rows;
        rows_pread = st.pread_rows;
        read_bytes = mset.bytes;
        dequantize_gguf_set(mset);
        const int m_cnt = static_cast<int>(missing.size());
        std::vector<mx::array> qw, qs, qb;
        if (mset.affine_override) {
          qw = std::move(mset.w);
          qs = std::move(mset.s);
          qb = std::move(mset.b);
          q_bits = std::move(mset.q_bits);
          q_gs = std::move(mset.q_gs);
        } else {
          qw.reserve(n_projs);
          qs.reserve(n_projs);
          qb.reserve(n_projs);
          for (size_t p = 0; p < n_projs; ++p) {
            auto q = mx::quantize(mset.w[p], q_gs[p], q_bits[p], "affine");
            qw.push_back(std::move(q[0]));
            qs.push_back(std::move(q[1]));
            qb.push_back(std::move(q[2]));
          }
        }
        // Build all per-expert slices and evaluate in ONE batched Metal command buffer.
        std::vector<CachedExpert> built(static_cast<size_t>(m_cnt));
        std::vector<mx::array> eval_slices;
        eval_slices.reserve(static_cast<size_t>(m_cnt) * n_projs * 3);
        for (int mi = 0; mi < m_cnt; ++mi) {
          CachedExpert& ce = built[static_cast<size_t>(mi)];
          ce.w.reserve(n_projs);
          ce.s.reserve(n_projs);
          ce.b.reserve(n_projs);
          for (size_t p = 0; p < n_projs; ++p) {
            auto sl = [&](const mx::array& a) {
              if (m_cnt == 1) return a;
              mx::Shape start(a.ndim(), 0), stop(a.shape());
              start[0] = mi;
              stop[0] = mi + 1;
              return mx::contiguous(mx::slice(a, start, stop));
            };
            mx::array wi = sl(qw[p]), si = sl(qs[p]), bi = sl(qb[p]);
            ce.bytes += wi.nbytes() + si.nbytes() + bi.nbytes();
            eval_slices.push_back(wi);
            eval_slices.push_back(si);
            eval_slices.push_back(bi);
            ce.w.push_back(std::move(wi));
            ce.s.push_back(std::move(si));
            ce.b.push_back(std::move(bi));
          }
        }
        mx::eval(eval_slices);
        const bool can_insert = cache.check_pressure_and_maybe_evict();
        for (int mi = 0; mi < m_cnt; ++mi) {
          hits[missing_pos[static_cast<size_t>(mi)]] = built[static_cast<size_t>(mi)];
          if (can_insert) {
            cache.put_unchecked(this, missing[static_cast<size_t>(mi)],
                                std::move(built[static_cast<size_t>(mi)]));
          }
        }
      }
      set.wanted = wanted;
      set.gguf_raw = false;
      set.affine_override = true;
      set.q_bits = std::move(q_bits);
      set.q_gs = std::move(q_gs);
      set.bytes = read_bytes;
      set.rows_memcpy = rows_memcpy;
      set.rows_pread = rows_pread;
      set.w.reserve(n_projs);
      set.s.reserve(n_projs);
      set.b.reserve(n_projs);
      for (size_t p = 0; p < n_projs; ++p) {
        if (n == 1) {
          set.w.push_back(hits[0].w[p]);
          set.s.push_back(hits[0].s[p]);
          set.b.push_back(hits[0].b[p]);
        } else {
          std::vector<mx::array> ws, ss, bs;
          ws.reserve(n);
          ss.reserve(n);
          bs.reserve(n);
          for (size_t i = 0; i < n; ++i) {
            ws.push_back(hits[i].w[p]);
            ss.push_back(hits[i].s[p]);
            bs.push_back(hits[i].b[p]);
          }
          set.w.push_back(mx::concatenate(ws, 0));
          set.s.push_back(mx::concatenate(ss, 0));
          set.b.push_back(mx::concatenate(bs, 0));
        }
      }
      std::vector<uint32_t> remap(static_cast<size_t>(experts_), 0u);
      for (size_t i = 0; i < n; ++i) remap[static_cast<size_t>(wanted[i])] = static_cast<uint32_t>(i);
      set.remap = mx::array(remap.data(), mx::Shape{experts_}, mx::uint32);
      return set;
    }
  }
  if (rows_enabled()) {
    std::vector<rowfetch::Row> rows;
    set = plan(wanted, rows, decode);
    rowfetch::Fetch f(std::move(rows), static_cast<int>(wanted.size()), read_lanes());
    while (f.next_ready() >= 0) {
    }
    if (!f.ok()) {
      const std::string layer_name = projs_.empty() ? "unknown" : projs_[0].w.name;
      throw std::runtime_error("generic: expert read failed (" + layer_name + "): " + f.error_detail());
    }
    const rowfetch::Stats st = f.stats();
    set.rows_memcpy = st.memcpy_rows;
    set.rows_pread = st.pread_rows;
    if (is_gguf_) dequantize_gguf_set(set);
    return set;
  }
  set.wanted = wanted;
  set.gguf_raw = is_gguf_;
  const int n = static_cast<int>(wanted.size());
  // Runs of consecutive expert ids -> one read per tensor per run.
  std::vector<std::pair<int, int>> runs;  // (first expert, count) ; compact row = sum of previous counts
  for (int i = 0; i < n;) {
    int j = i + 1;
    while (j < n && wanted[j] == wanted[j - 1] + 1) ++j;
    runs.emplace_back(i, j - i);
    i = j;
  }
  std::vector<ReadJob> jobs;
  auto plan_one = [&](const ExpertTensorLoc& l) -> mx::array {
    const int64_t bytes = l.row_bytes * n;
    mx::allocator::Buffer buf = mx::allocator::malloc(static_cast<size_t>(bytes));
    auto* dst = static_cast<uint8_t*>(buf.raw_ptr());
    for (const auto& r : runs) {
      const int64_t first = wanted[r.first];
      // Split large runs so lanes share the work.
      const int64_t total = l.row_bytes * r.second;
      const int64_t chunk = std::max<int64_t>(l.row_bytes, 4 << 20);
      for (int64_t at = 0; at < total; at += chunk)
        jobs.push_back({l.fd, l.base + first * l.row_bytes + at, std::min(chunk, total - at),
                        dst + static_cast<int64_t>(r.first) * l.row_bytes + at});
    }
    set.bytes += bytes;
    if (l.is_gguf) {
      return mx::array(buf, mx::Shape{n, static_cast<int>(l.row_bytes)}, mx::uint8);
    }
    mx::Shape shape{n};
    shape.insert(shape.end(), l.row_shape.begin(), l.row_shape.end());
    return mx::array(buf, shape, l.dtype);
  };
  for (const auto& p : projs_) {
    set.w.push_back(plan_one(p.w));
    if (p.has_s) set.s.push_back(plan_one(p.s));
    if (!p.is_gguf && p.has_b) set.b.push_back(plan_one(p.b));
  }
  // Largest first, so the long reads start early.
  std::sort(jobs.begin(), jobs.end(), [](const ReadJob& a, const ReadJob& b) { return a.len > b.len; });
  std::atomic<size_t> next{0};
  std::atomic<bool> failed{false};
  std::mutex err_mu;
  std::string err_msg;
  const size_t lanes = std::min<size_t>(static_cast<size_t>(read_lanes()), jobs.size());
  dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
  std::atomic<size_t>* nextp = &next;
  std::atomic<bool>* failedp = &failed;
  std::mutex* err_mup = &err_mu;
  std::string* err_msgp = &err_msg;
  const ReadJob* jp = jobs.data();
  const size_t nj = jobs.size();
  dispatch_apply(lanes, q, ^(size_t) {
    for (;;) {
      size_t i = nextp->fetch_add(1);
      if (i >= nj) break;
      try {
        pread_full(jp[i].fd, jp[i].dst, jp[i].len, jp[i].off);
      } catch (const std::exception& e) {
        std::lock_guard<std::mutex> lk(*err_mup);
        if (err_msgp->empty()) {
          *err_msgp = std::string(e.what()) + " (fd=" + std::to_string(jp[i].fd) +
                      " off=" + std::to_string(jp[i].off) + " len=" + std::to_string(jp[i].len) + ")";
        }
        failedp->store(true);
      } catch (...) {
        failedp->store(true);
      }
    }
  });
  if (failed.load()) {
    const std::string layer_name = projs_.empty() ? "unknown" : projs_[0].w.name;
    throw std::runtime_error("generic: expert read failed (" + layer_name + "): " +
                             (err_msg.empty() ? "unknown I/O error" : err_msg));
  }
  // remap: expert id -> compact row.
  std::vector<uint32_t> remap(static_cast<size_t>(experts_), 0u);
  for (int i = 0; i < n; ++i) remap[static_cast<size_t>(wanted[i])] = static_cast<uint32_t>(i);
  set.remap = mx::array(remap.data(), mx::Shape{experts_}, mx::uint32);
  if (is_gguf_) dequantize_gguf_set(set);
  return set;
}

void ExpertLayer::advise_all() const {
  if (resident_) return;
  for (const auto& p : projs_) {
    for (const ExpertTensorLoc* l : {&p.w, p.has_s ? &p.s : nullptr, (!p.is_gguf && p.has_b) ? &p.b : nullptr}) {
      if (!l) continue;
      struct radvisory ra;
      ra.ra_offset = static_cast<off_t>(l->base);
      ra.ra_count = static_cast<int>(std::min<int64_t>(l->row_bytes * l->experts, INT32_MAX));
      (void)::fcntl(l->fd, F_RDADVISE, &ra);
    }
  }
}

void ExpertLayer::load_resident() {
  if (resident_) return;
  if (is_gguf_) {
    load_gguf_resident();
    return;
  }
  std::vector<int> all(static_cast<size_t>(experts_));
  for (int i = 0; i < experts_; ++i) all[static_cast<size_t>(i)] = i;
  ExpertSet set = fetch(all, false);
  res_w_ = std::move(set.w);
  res_s_ = std::move(set.s);
  res_b_ = std::move(set.b);
  resident_ = true;
  std::vector<mx::array> to_eval(res_w_);
  to_eval.insert(to_eval.end(), res_s_.begin(), res_s_.end());
  to_eval.insert(to_eval.end(), res_b_.begin(), res_b_.end());
  mx::eval(to_eval);
  mx::clear_cache();
}

void ExpertLayer::release_resident() {
  if (initially_resident_) return;
  res_w_.clear();
  res_s_.clear();
  res_b_.clear();
  if (is_gguf_) {
    for (auto& pl : projs_) {
      pl.mode = "gguf";
      pl.has_s = false;
      pl.has_b = false;
    }
  }
  resident_ = false;
  mx::clear_cache();
}

}  // namespace veystrix::engine::generic
