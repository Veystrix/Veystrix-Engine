#include "generic/kv_store.hpp"

#include "memory_budget.hpp"

#include <mlx/compile.h>
#include <mlx/fast.h>

#include <fcntl.h>
#include <unistd.h>
#ifdef __APPLE__
#include <dispatch/dispatch.h>
#endif

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <list>
#include <map>
#include <sstream>
#include <stdexcept>
#include <tuple>
#include <unordered_map>

namespace veystrix::engine::generic {

namespace {

constexpr int kStep = 256;           // capacity growth, same as mlx_lm KVCache.step
constexpr int kPageIndexStep = 256;  // page summary capacity growth (256 pages = 64K tokens)

bool pwrite_all(int fd, const uint8_t* src, size_t n, off_t off) {
  size_t done = 0;
  while (done < n) {
    const ssize_t w = ::pwrite(fd, src + done, n - done, off + static_cast<off_t>(done));
    if (w > 0) done += static_cast<size_t>(w);
    else if (w < 0 && errno == EINTR) continue;
    else return false;
  }
  return true;
}

bool pread_all(int fd, uint8_t* dst, size_t n, off_t off) {
  size_t done = 0;
  while (done < n) {
    const ssize_t r = ::pread(fd, dst + done, n - done, off + static_cast<off_t>(done));
    if (r > 0) done += static_cast<size_t>(r);
    else if (r < 0 && errno == EINTR) continue;
    else return false;
  }
  return true;
}

void extract_4d_slice(const uint8_t* base, int64_t bh, int64_t T, int64_t row_bytes,
                      int64_t t_lo, int64_t t_len, uint8_t* out) {
  const size_t slice_bytes = static_cast<size_t>(t_len * row_bytes);
  const size_t head_stride = static_cast<size_t>(T * row_bytes);
  const size_t t_off = static_cast<size_t>(t_lo * row_bytes);
  for (int64_t i = 0; i < bh; ++i) {
    std::memcpy(out + static_cast<size_t>(i) * slice_bytes,
                base + static_cast<size_t>(i) * head_stride + t_off, slice_bytes);
  }
}

void scatter_4d_slice(const uint8_t* in, int64_t bh, int64_t T, int64_t row_bytes,
                      int64_t t_lo, int64_t t_len, uint8_t* base) {
  const size_t slice_bytes = static_cast<size_t>(t_len * row_bytes);
  const size_t head_stride = static_cast<size_t>(T * row_bytes);
  const size_t t_off = static_cast<size_t>(t_lo * row_bytes);
  for (int64_t i = 0; i < bh; ++i) {
    std::memcpy(base + static_cast<size_t>(i) * head_stride + t_off,
                in + static_cast<size_t>(i) * slice_bytes, slice_bytes);
  }
}

size_t cold_lru_cap() {
  static const size_t cap = []() -> size_t {
    const char* e = std::getenv("VEYSTRIX_KV_COLD_LRU_PAGES");
    if (e && *e) {
      const long v = std::atol(e);
      if (v > 0) return static_cast<size_t>(v);
    }
    return 64;  // 64 pages = 16K cold tokens (~18 MiB per visit, ~144 MiB across 8 visits)
  }();
  return cap;
}

bool valid_bits(int b) { return b == 16 || b == 8 || b == 4 || b == 3 || b == 2; }

// The mlx_lm weak-scalar convention: a Python float multiplied into a bf16
// array is first converted to float32 then to the array dtype.
mx::array weak(double v, mx::Dtype dt) { return mx::array(static_cast<float>(v), dt); }

mx::array rows(const mx::array& a, int64_t from, int64_t to) {
  mx::Shape start(a.ndim(), 0);
  mx::Shape stop(a.shape());
  start[2] = static_cast<int>(from);
  stop[2] = static_cast<int>(to);
  return mx::slice(a, start, stop);
}

std::vector<mx::array> encode(const mx::array& x, int bits, int gs) {
  if (bits == 16) return {x};
  return mx::quantize(x, gs, bits, "affine");
}

// Zero buffers shaped like `enc` but with `cap` rows on axis 2.
std::vector<mx::array> zeros_like_rows(const std::vector<mx::array>& enc, int64_t cap) {
  std::vector<mx::array> out;
  for (const auto& e : enc) {
    mx::Shape s(e.shape());
    s[2] = static_cast<int>(cap);
    out.push_back(mx::zeros(s, e.dtype()));
  }
  return out;
}

}  // namespace

struct KVStore::ColdPageSpill {
  struct TensorSpec {
    int64_t B = 0, H = 0, D = 0;
    mx::Dtype dtype = mx::uint32;
    size_t elem_size = 0;
    size_t page_bytes = 0;  // B * H * pg * D * elem_size
  };

  int fd = -1;
  int64_t pg = 256;
  int nk = 0;
  int nv = 0;
  std::vector<TensorSpec> specs;  // [0..nk) = K, [nk..nk+nv) = V
  size_t total_page_bytes = 0;
  int64_t spilled_pages = 0;

  // Bounded RAM LRU cache of recently accessed cold pages (raw page bytes).
  size_t lru_max = 64;
  std::list<std::pair<int64_t, std::vector<uint8_t>>> lru;
  std::unordered_map<int64_t, std::list<std::pair<int64_t, std::vector<uint8_t>>>::iterator> lru_map;

  ColdPageSpill() : lru_max(cold_lru_cap()) {}
  ~ColdPageSpill() {
    if (fd >= 0) ::close(fd);
  }
  ColdPageSpill(const ColdPageSpill&) = delete;
  ColdPageSpill& operator=(const ColdPageSpill&) = delete;

  void ensure_open(const KVSeg& mid, int64_t page_toks) {
    if (fd >= 0) return;
    pg = page_toks;
    nk = static_cast<int>(mid.k.size());
    nv = static_cast<int>(mid.v.size());
    specs.clear();
    total_page_bytes = 0;
    auto add_spec = [&](const mx::array& a) {
      TensorSpec s;
      s.B = a.shape(0);
      s.H = a.shape(1);
      s.D = a.shape(3);
      s.dtype = a.dtype();
      s.elem_size = mx::size_of(a.dtype());
      s.page_bytes = static_cast<size_t>(s.B * s.H * pg * s.D) * s.elem_size;
      total_page_bytes += s.page_bytes;
      specs.push_back(s);
    };
    for (const auto& a : mid.k) add_spec(a);
    for (const auto& a : mid.v) add_spec(a);

    const char* tmpdir = std::getenv("VEYSTRIX_KV_SPILL_DIR");
    if (!tmpdir || !*tmpdir) tmpdir = std::getenv("TMPDIR");
    if (!tmpdir || !*tmpdir) tmpdir = "/tmp";
    std::string tmpl = std::string(tmpdir);
    if (!tmpl.empty() && tmpl.back() != '/') tmpl.push_back('/');
    tmpl += "veystrix_kv_spill_XXXXXX";
    std::vector<char> path(tmpl.begin(), tmpl.end());
    path.push_back('\0');
    fd = ::mkstemp(path.data());
    if (fd < 0) throw std::runtime_error("kv spill: mkstemp failed");
    // Unlink immediately so macOS reclaims SSD space even on unexpected termination.
    ::unlink(path.data());
#ifdef F_NOCACHE
    // Avoid polluting macOS OS page cache with cold KV pages.
    ::fcntl(fd, F_NOCACHE, 1);
#endif
  }

  void append_middle_pages(const KVSeg& mid, int64_t n_pages) {
    if (n_pages <= 0) return;
    ensure_open(mid, pg);
    const int64_t T = n_pages * pg;
    std::vector<mx::array> evals;
    evals.reserve(static_cast<size_t>(nk + nv));
    for (int i = 0; i < nk; ++i) evals.push_back(mx::contiguous(rows(mid.k[i], 0, T)));
    for (int i = 0; i < nv; ++i) evals.push_back(mx::contiguous(rows(mid.v[i], 0, T)));
    mx::eval(evals);

    std::vector<uint8_t> page_buf(total_page_bytes);
    for (int64_t p = 0; p < n_pages; ++p) {
      size_t off = 0;
      for (size_t si = 0; si < specs.size(); ++si) {
        const TensorSpec& s = specs[si];
        const auto* src = static_cast<const uint8_t*>(evals[si].data<void>());
        extract_4d_slice(src, s.B * s.H, T, s.D * static_cast<int64_t>(s.elem_size),
                         p * pg, pg, page_buf.data() + off);
        off += s.page_bytes;
      }
      const off_t foff = static_cast<off_t>(spilled_pages + p) * static_cast<off_t>(total_page_bytes);
      if (!pwrite_all(fd, page_buf.data(), total_page_bytes, foff)) {
        throw std::runtime_error("kv spill: pwrite failed");
      }
    }
    spilled_pages += n_pages;
  }

  const std::vector<uint8_t>& get_page_bytes(int64_t cold_p) {
    auto it = lru_map.find(cold_p);
    if (it != lru_map.end()) {
      lru.splice(lru.begin(), lru, it->second);
      return it->second->second;
    }
    std::vector<uint8_t> buf(total_page_bytes);
    const off_t foff = static_cast<off_t>(cold_p) * static_cast<off_t>(total_page_bytes);
    if (!pread_all(fd, buf.data(), total_page_bytes, foff)) {
      throw std::runtime_error("kv spill: pread failed");
    }
    lru.emplace_front(cold_p, std::move(buf));
    lru_map[cold_p] = lru.begin();
    while (lru.size() > lru_max) {
      lru_map.erase(lru.back().first);
      lru.pop_back();
    }
    return lru.front().second;
  }

  std::pair<std::vector<mx::array>, std::vector<mx::array>> fetch_pages(const std::vector<int64_t>& pids) {
    const int64_t np = static_cast<int64_t>(pids.size());
    const int64_t T = np * pg;
    // Prefetch all cache-missed cold pages in parallel across NVMe lanes before scattering.
    std::vector<int64_t> misses;
    misses.reserve(static_cast<size_t>(np));
    for (int64_t cp : pids) {
      if (lru_map.find(cp) == lru_map.end()) misses.push_back(cp);
    }
    if (misses.size() > 1) {
      std::vector<std::vector<uint8_t>> loaded(misses.size());
      std::atomic<bool> io_ok{true};
      const int f = fd;
      const size_t pbytes = total_page_bytes;
#ifdef __APPLE__
      dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
      std::atomic<bool>* ok_p = &io_ok;
      std::vector<std::vector<uint8_t>>* loaded_p = &loaded;
      const std::vector<int64_t>* misses_p = &misses;
      dispatch_apply(misses.size(), q, ^(size_t i) {
        std::vector<uint8_t> buf(pbytes);
        const off_t foff = static_cast<off_t>((*misses_p)[i]) * static_cast<off_t>(pbytes);
        if (!pread_all(f, buf.data(), pbytes, foff)) {
          ok_p->store(false, std::memory_order_relaxed);
          return;
        }
        (*loaded_p)[i] = std::move(buf);
      });
#else
      for (size_t i = 0; i < misses.size(); ++i) {
        loaded[i].resize(pbytes);
        const off_t foff = static_cast<off_t>(misses[i]) * static_cast<off_t>(pbytes);
        if (!pread_all(f, loaded[i].data(), pbytes, foff)) io_ok.store(false);
      }
#endif
      if (!io_ok.load(std::memory_order_relaxed)) {
        throw std::runtime_error("kv spill: parallel pread failed");
      }
      for (size_t i = 0; i < misses.size(); ++i) {
        const int64_t cp = misses[i];
        if (lru_map.find(cp) == lru_map.end()) {
          lru.emplace_front(cp, std::move(loaded[i]));
          lru_map[cp] = lru.begin();
          while (lru.size() > lru_max) {
            lru_map.erase(lru.back().first);
            lru.pop_back();
          }
        }
      }
    }

    std::vector<mx::allocator::Buffer> bufs;
    bufs.reserve(specs.size());
    std::vector<uint8_t*> ptrs;
    ptrs.reserve(specs.size());
    for (const TensorSpec& s : specs) {
      mx::allocator::Buffer b = mx::allocator::malloc(s.page_bytes * static_cast<size_t>(np));
      ptrs.push_back(static_cast<uint8_t*>(b.raw_ptr()));
      bufs.push_back(std::move(b));
    }
    for (int64_t idx = 0; idx < np; ++idx) {
      const std::vector<uint8_t>& pbuf = get_page_bytes(pids[static_cast<size_t>(idx)]);
      size_t off = 0;
      for (size_t si = 0; si < specs.size(); ++si) {
        const TensorSpec& s = specs[si];
        scatter_4d_slice(pbuf.data() + off, s.B * s.H, T, s.D * static_cast<int64_t>(s.elem_size),
                         idx * pg, pg, ptrs[si]);
        off += s.page_bytes;
      }
    }
    std::vector<mx::array> ks, vs;
    ks.reserve(static_cast<size_t>(nk));
    vs.reserve(static_cast<size_t>(nv));
    for (size_t si = 0; si < specs.size(); ++si) {
      const TensorSpec& s = specs[si];
      mx::array arr(bufs[si], mx::Shape{static_cast<int>(s.B), static_cast<int>(s.H),
                                        static_cast<int>(T), static_cast<int>(s.D)},
                    s.dtype);
      if (static_cast<int>(si) < nk) ks.push_back(std::move(arr));
      else vs.push_back(std::move(arr));
    }
    return {std::move(ks), std::move(vs)};
  }

  void truncate_pages(int64_t keep_pages) {
    if (keep_pages >= spilled_pages) return;
    spilled_pages = std::max<int64_t>(0, keep_pages);
    for (auto it = lru.begin(); it != lru.end();) {
      if (it->first >= spilled_pages) {
        lru_map.erase(it->first);
        it = lru.erase(it);
      } else {
        ++it;
      }
    }
  }

  int64_t ram_bytes() const {
    return static_cast<int64_t>(lru.size() * total_page_bytes);
  }

  int64_t disk_bytes() const {
    return spilled_pages * static_cast<int64_t>(total_page_bytes);
  }
};

KVPolicy KVPolicy::from_mode(const std::string& mode, int64_t window, int prefix,
                             int hist_k_bits, int hist_v_bits) {
  KVPolicy p;
  p.name = mode.empty() ? "bf16" : mode;
  const std::string& m = p.name;
  if (m == "bf16") {
  } else if (m == "int8") {
    p.recent_tokens = 0; p.hist_k_bits = 8; p.hist_v_bits = 8;
  } else if (m == "k8v4") {
    p.recent_tokens = 0; p.hist_k_bits = 8; p.hist_v_bits = 4;
  } else if (m == "int4") {
    p.recent_tokens = 0; p.hist_k_bits = 4; p.hist_v_bits = 4;
  } else if (m == "k4v2") {
    p.recent_tokens = 0; p.hist_k_bits = 4; p.hist_v_bits = 2;
  } else if (m == "k3v2") {
    p.recent_tokens = 0; p.hist_k_bits = 3; p.hist_v_bits = 2;
  } else if (m == "int2") {
    p.recent_tokens = 0; p.hist_k_bits = 2; p.hist_v_bits = 2;
  } else if (m == "tiered") {  // bf16 recent window + INT8 history
    p.recent_tokens = 8192; p.recent_bits = 16; p.hist_k_bits = 8; p.hist_v_bits = 8;
  } else if (m == "tiered4") {  // flashnext shape: INT8 recent + INT4 history
    p.recent_tokens = 8192; p.recent_bits = 8; p.hist_k_bits = 4; p.hist_v_bits = 4;
  } else if (m == "tiered4+" || m == "tiered4p") {  // + protected INT8 prefix
    p.name = "tiered4+";
    p.prefix_tokens = 1024; p.prefix_bits = 8;
    p.recent_tokens = 8192; p.recent_bits = 8; p.hist_k_bits = 4; p.hist_v_bits = 4;
  } else if (m == "tiered-k8v4") {
    p.prefix_tokens = 1024; p.prefix_bits = 8;
    p.recent_tokens = 8192; p.recent_bits = 8; p.hist_k_bits = 8; p.hist_v_bits = 4;
  } else if (m == "sparse-paged") {
    p.prefix_tokens = 1024; p.prefix_bits = 16;
    p.recent_tokens = 8192; p.recent_bits = 16; p.hist_k_bits = 4; p.hist_v_bits = 4;
    p.sparse_paged = true;
  } else if (m == "sparse-paged-k4v2") {
    p.prefix_tokens = 1024; p.prefix_bits = 16;
    p.recent_tokens = 8192; p.recent_bits = 16; p.hist_k_bits = 4; p.hist_v_bits = 2;
    p.sparse_paged = true;
  } else if (m == "sparse-paged-k2v2") {
    p.prefix_tokens = 1024; p.prefix_bits = 16;
    p.recent_tokens = 8192; p.recent_bits = 16; p.hist_k_bits = 2; p.hist_v_bits = 2;
    p.sparse_paged = true;
  } else {
    throw std::runtime_error("kv: unknown mode '" + m +
                             "' (bf16|int8|k8v4|int4|k4v2|k3v2|int2|tiered|tiered4|tiered4+|tiered-k8v4|sparse-paged|sparse-paged-k4v2|sparse-paged-k2v2)");
  }
  if (window >= -1) p.recent_tokens = window;
  if (prefix >= 0) p.prefix_tokens = prefix;
  if (hist_k_bits > 0) p.hist_k_bits = hist_k_bits;
  if (hist_v_bits > 0) p.hist_v_bits = hist_v_bits;
  if (!valid_bits(p.prefix_bits) || !valid_bits(p.recent_bits) || !valid_bits(p.hist_k_bits) ||
      !valid_bits(p.hist_v_bits))
    throw std::runtime_error("kv: bits must be 16, 8, 4, 3 or 2");
  if (p.prefix_tokens % p.page != 0)
    throw std::runtime_error("kv: protected prefix must be a multiple of the page (256)");
  if (p.prefix_tokens > 0 && p.prefix_bits == 16 && p.recent_tokens < 0)
    p.prefix_tokens = 0;  // everything bf16 anyway
  return p;
}

std::string KVPolicy::describe() const {
  std::ostringstream o;
  o << name << ":p" << prefix_tokens << "b" << prefix_bits << ":w" << recent_tokens << "b"
    << recent_bits << ":h" << hist_k_bits << "/" << hist_v_bits << ":g" << group_size;
  if (sliding_window > 0) o << ":sw" << sliding_window;
  if (sparse_paged) o << ":sp" << sparse_top_pages;
  return o.str();
}

static double bpv(int bits, int gs) {
  if (bits == 16) return 2.0;
  return bits / 8.0 + 4.0 / gs;  // bf16 scale + bias per group
}

double KVPolicy::bytes_per_value(int64_t tokens) const {
  if (tokens <= 0) return 2.0;
  const double t = static_cast<double>(tokens);
  const double pre = std::min<double>(t, prefix_tokens);
  double rest = t - pre;
  if (recent_tokens < 0) return (pre * bpv(prefix_bits, group_size) + rest * bpv(recent_bits, group_size)) / t;
  const double rec = std::min<double>(rest, recent_tokens == 0 ? 0 : recent_tokens + page);
  const double mid = rest;  // middle copies are written for every non-prefix token
  // K and V each use one value per element; report the per-value mean.
  const double hist = 0.5 * (bpv(hist_k_bits, group_size) + bpv(hist_v_bits, group_size));
  return (pre * bpv(prefix_bits, group_size) + rec * bpv(recent_bits, group_size) + mid * hist) / t;
}

void KVStore::append_seg(KVSeg& seg, const mx::array& k, const mx::array& v, int64_t first_pos) {
  const int gs = policy_.group_size;
  const int64_t S = k.shape(2);
  std::vector<mx::array> ek = encode(k, seg.kbits, gs);
  std::vector<mx::array> ev = encode(v, seg.vbits, gs);
  if (seg.cap == 0 || seg.len == 0) seg.start = first_pos;
  if (first_pos != seg.start + seg.len)
    throw std::runtime_error("kv: non-contiguous segment append");
  const int64_t prev = seg.len;
  if (seg.k.empty() || prev + S > seg.cap) {
    const int64_t n_steps = (kStep + S - 1) / kStep;
    const int64_t grow = n_steps * kStep;
    std::vector<mx::array> nk = zeros_like_rows(ek, grow);
    std::vector<mx::array> nv = zeros_like_rows(ev, grow);
    if (!seg.k.empty()) {
      for (size_t i = 0; i < seg.k.size(); ++i) {
        mx::array a = (prev % kStep != 0) ? rows(seg.k[i], 0, prev) : seg.k[i];
        seg.k[i] = mx::concatenate({a, nk[i]}, 2);
      }
      for (size_t i = 0; i < seg.v.size(); ++i) {
        mx::array a = (prev % kStep != 0) ? rows(seg.v[i], 0, prev) : seg.v[i];
        seg.v[i] = mx::concatenate({a, nv[i]}, 2);
      }
      seg.cap = (prev % kStep != 0 ? prev : seg.cap) + grow;
    } else {
      seg.k = std::move(nk);
      seg.v = std::move(nv);
      seg.cap = grow;
    }
  }
  auto put = [&](std::vector<mx::array>& buf, const std::vector<mx::array>& enc) {
    for (size_t i = 0; i < buf.size(); ++i) {
      mx::Shape start(buf[i].ndim(), 0);
      mx::Shape stop(buf[i].shape());
      start[2] = static_cast<int>(prev);
      stop[2] = static_cast<int>(prev + S);
      buf[i] = mx::slice_update(buf[i], enc[i], start, stop);
    }
  };
  put(seg.k, ek);
  put(seg.v, ev);
  seg.len = prev + S;
}

int64_t KVStore::history_end() const {
  const int64_t P = policy_.prefix_tokens;
  const int64_t W = policy_.recent_tokens;
  if (W < 0) return std::min<int64_t>(n_, P);
  if (W == 0) return n_;
  const int64_t page = policy_.page;
  int64_t h = n_ > W ? ((n_ - W) / page) * page : 0;
  return std::max<int64_t>(std::min<int64_t>(n_, P), h);
}

int64_t KVStore::max_cold_ram_pages(size_t page_bytes) const {
  if (const char* e = std::getenv("VEYSTRIX_KV_MAX_RAM_PAGES"); e && *e) {
    const long long v = std::atoll(e);
    if (v >= 0) return static_cast<int64_t>(v);
  }
  if (page_bytes == 0) return 1024;
  const size_t phys = membudget::physical_ram_bytes();
  // Estimate non-KV resident baseline (~7.5 GiB on 16 GB, else active memory).
  const size_t active = mx::get_active_memory();
  const size_t budget = membudget::kv_ram_budget_bytes(phys, std::min(active, phys / 2));
  // Divide across up to 8 full-attention visits (Inkling 2 Mini has 8).
  constexpr size_t kFullVisits = 8;
  size_t per_store = budget / kFullVisits;
  const int pressure = membudget::memory_pressure_level();
  const size_t avail = membudget::available_ram_bytes();
  if (pressure >= 4 || avail < (size_t{1} << 30)) {
    per_store = std::min<size_t>(per_store / 4, size_t{16} << 20);
  } else if (pressure >= 2 && avail < (size_t{2} << 30)) {
    per_store /= 2;
  }
  return std::max<int64_t>(policy_.sparse_top_pages, static_cast<int64_t>(per_store / page_bytes));
}

void KVStore::spill_cold_if_needed(bool force) {
  if (!policy_.sparse_paged || policy_.sliding_window > 0) return;
  if (middle_.k.empty() || middle_.len < policy_.page) return;
  const int64_t pg = policy_.page;
  const int64_t full_pages = middle_.len / pg;
  if (full_pages <= 0) return;
  // Estimate per-page byte size of middle_.
  size_t page_bytes = 0;
  for (const auto& a : middle_.k)
    page_bytes += static_cast<size_t>(a.shape(0) * a.shape(1) * pg * a.shape(3)) * mx::size_of(a.dtype());
  for (const auto& a : middle_.v)
    page_bytes += static_cast<size_t>(a.shape(0) * a.shape(1) * pg * a.shape(3)) * mx::size_of(a.dtype());

  const bool already_spilling = (spill_ != nullptr && spill_->spilled_pages > 0);
  const int64_t cap_pages = max_cold_ram_pages(page_bytes);
  if (!force && !already_spilling && full_pages <= cap_pages) return;

  if (!spill_) {
    spill_ = std::make_shared<ColdPageSpill>();
  } else if (spill_.use_count() > 1) {
    // Copy-on-write fork safety: keep original spill immutable if shared.
    auto fresh = std::make_shared<ColdPageSpill>();
    if (spill_->spilled_pages > 0) {
      std::vector<int64_t> all_ids(static_cast<size_t>(spill_->spilled_pages));
      for (int64_t i = 0; i < spill_->spilled_pages; ++i) all_ids[static_cast<size_t>(i)] = i;
      auto kv = spill_->fetch_pages(all_ids);
      KVSeg tmp;
      tmp.k = std::move(kv.first);
      tmp.v = std::move(kv.second);
      tmp.len = spill_->spilled_pages * pg;
      fresh->pg = pg;
      fresh->append_middle_pages(tmp, spill_->spilled_pages);
    }
    spill_ = std::move(fresh);
  }
  spill_->pg = pg;
  spill_->append_middle_pages(middle_, full_pages);
  const int64_t rem = middle_.len - full_pages * pg;
  if (rem == 0) {
    middle_.k.clear();
    middle_.v.clear();
    middle_.start += full_pages * pg;
    middle_.len = 0;
    middle_.cap = 0;
  } else {
    const int64_t drop = full_pages * pg;
    const int64_t new_cap = ((rem + kStep - 1) / kStep) * kStep;
    auto trim = [&](std::vector<mx::array>& buf) {
      for (auto& a : buf) {
        mx::array keep = mx::contiguous(rows(a, drop, middle_.len));
        if (new_cap > rem) {
          mx::Shape s(a.shape());
          s[2] = static_cast<int>(new_cap - rem);
          a = mx::concatenate({keep, mx::zeros(s, a.dtype())}, 2);
        } else {
          a = std::move(keep);
        }
      }
    };
    trim(middle_.k);
    trim(middle_.v);
    middle_.start += drop;
    middle_.len = rem;
    middle_.cap = new_cap;
  }
}

void KVStore::compact_recent(int64_t keep_from) {
  // Drop recent rows before `keep_from` once enough are dead (bounded copy).
  KVSeg& r = recent_;
  if (r.k.empty()) return;
  const int64_t dead = keep_from - r.start;
  if (dead < 4 * kStep) return;
  // In sparse-paged mode with BF16 recent window, quantize aged-out pages to INT4 middle_
  // lazily here (once per 1024 aged tokens, directly from exact BF16 rows) instead of on
  // every single decode step.
  const bool defer_middle = policy_.sparse_paged && policy_.sliding_window == 0 && r.kbits == 16 && r.vbits == 16;
  if (defer_middle && keep_from > r.start) {
    const int64_t spill_end = spill_ ? (policy_.prefix_tokens + spill_->spilled_pages * policy_.page) : policy_.prefix_tokens;
    const int64_t mid_written = middle_.cap > 0 ? (middle_.start + middle_.len) : spill_end;
    if (keep_from > mid_written) {
      const int64_t src_lo = std::max<int64_t>(0, mid_written - r.start);
      const int64_t src_hi = keep_from - r.start;
      if (src_hi > src_lo) {
        mx::array k_age = rows(r.k[0], src_lo, src_hi);
        mx::array v_age = rows(r.v[0], src_lo, src_hi);
        append_seg(middle_, k_age, v_age, r.start + src_lo);
        spill_cold_if_needed(false);
      }
    }
  }
  const int64_t live = r.len - dead;
  const int64_t cap = ((live + kStep - 1) / kStep + 1) * kStep;
  auto move = [&](std::vector<mx::array>& buf) {
    for (auto& a : buf) {
      mx::array keep = mx::contiguous(rows(a, dead, r.len));
      mx::Shape s(a.shape());
      s[2] = static_cast<int>(cap - live);
      a = mx::concatenate({keep, mx::zeros(s, a.dtype())}, 2);
    }
  };
  move(r.k);
  move(r.v);
  r.start = keep_from;
  r.len = live;
  r.cap = cap;
}

bool KVStore::use_dense_recent() const {
  return policy_.sparse_paged && policy_.sliding_window == 0 && policy_.recent_tokens > 0 &&
         policy_.prefix_tokens > 0 && policy_.prefix_bits == 16 && policy_.recent_bits == 16;
}

void KVStore::split_dense_prefix() {
  if (!dense_recent_) return;
  const int64_t P = policy_.prefix_tokens;
  const int64_t W = policy_.recent_tokens;
  if (n_ <= P + W) return;
  if (recent_.len >= P) {
    append_seg(prefix_, rows(recent_.k[0], 0, P), rows(recent_.v[0], 0, P), 0);
  }
  const int64_t keep_from = std::max<int64_t>(P, ((n_ - W) / policy_.page) * policy_.page);
  compact_recent(keep_from);
  dense_recent_ = false;
}

void KVStore::compact_if_needed() {
  if (dense_recent_) {
    if (n_ <= policy_.prefix_tokens + policy_.recent_tokens) return;
    split_dense_prefix();
  }
  const int64_t SW = policy_.sliding_window;
  const int64_t P = SW > 0 ? 0 : policy_.prefix_tokens;
  const int64_t W = SW > 0 ? SW : policy_.recent_tokens;
  const bool use_middle = SW == 0 && W >= 0;
  const bool use_recent = SW > 0 || W != 0;
  if (!use_recent || !(use_middle || SW > 0)) return;
  const int64_t H_compact = SW > 0 ? std::max<int64_t>(0, n_ - SW) : history_end();
  compact_recent(std::max(H_compact, P));
}

int attention_query_block(int L, int kL, int Hq) {
  // Dynamically size the attention score tile by RAM tier, live free RAM, and VM pressure
  // (VEYSTRIX_KV_SCORE_TILE overrides for tests / port_check).
  const int64_t tile = membudget::dynamic_score_tile(
      membudget::physical_ram_bytes(), membudget::available_ram_bytes(),
      membudget::memory_pressure_level());
  const int64_t per_row = static_cast<int64_t>(Hq) * std::max(kL, 1);
  int64_t qb = tile / per_row;
  if (qb >= L) return L;
  qb = std::max<int64_t>(16, (qb / 16) * 16);
  return static_cast<int>(std::min<int64_t>(qb, L));
}

std::vector<std::pair<int, int>> query_spans(int L, int qb) {
  std::vector<std::pair<int, int>> out;
  qb = std::max(qb, 1);
  for (int a = 0; a < L;) {
    int b = std::min(L, a + qb);
    if (L - b > 0 && L - b < 16) b = L;
    out.emplace_back(a, b);
    a = b;
  }
  return out;
}

mx::array KVStore::update_and_attend(const mx::array& queries, const mx::array& keys,
                                     const mx::array& values, float scale, bool causal_single,
                                     const std::optional<mx::array>& mask_arr) {
  if (!init_) {
    prefix_.kbits = prefix_.vbits = policy_.prefix_bits;
    middle_.kbits = policy_.hist_k_bits;
    middle_.vbits = policy_.hist_v_bits;
    recent_.kbits = recent_.vbits = policy_.recent_bits;
    dense_recent_ = use_dense_recent();
    init_ = true;
  }
  const int64_t S = keys.shape(2);
  const int64_t n0 = n_;
  const int64_t SW = policy_.sliding_window;
  const int64_t P = SW > 0 ? 0 : policy_.prefix_tokens;
  const int64_t W = SW > 0 ? SW : policy_.recent_tokens;
  const bool use_middle = SW == 0 && W >= 0;
  const bool use_recent = SW > 0 || W != 0;

  // ---- write: every token once into each format it will be read in ----
  const bool defer_middle = policy_.sparse_paged && SW == 0 && recent_.kbits == 16 && recent_.vbits == 16;
  const int64_t P_store = dense_recent_ ? 0 : P;
  const int64_t pre_end = std::clamp<int64_t>(P_store - n0, 0, S);  // rows [0, pre_end) -> prefix
  if (pre_end > 0)
    append_seg(prefix_, rows(keys, 0, pre_end), rows(values, 0, pre_end), n0);
  if (pre_end < S) {
    mx::array k = pre_end > 0 ? rows(keys, pre_end, S) : keys;
    mx::array v = pre_end > 0 ? rows(values, pre_end, S) : values;
    if (use_middle && !defer_middle) append_seg(middle_, k, v, n0 + pre_end);
    if (use_recent) append_seg(recent_, k, v, n0 + pre_end);
  }
  n_ = n0 + S;
  if (policy_.sparse_paged && SW == 0) update_page_index(keys, n0);
  if (dense_recent_) split_dense_prefix();

  // ---- regions for the read ----
  const int64_t H = SW > 0 ? std::max<int64_t>(0, n_ - SW) : history_end();
  const int64_t H_read = defer_middle ? (recent_.cap > 0 ? std::min<int64_t>(n_, recent_.start) : P) : H;
  const int64_t pre_n = std::min<int64_t>(n_, P);
  const int B = queries.shape(0), Hq = queries.shape(1), L = queries.shape(2), D = queries.shape(3);
  const int Hkv = keys.shape(1);
  const int rep = Hq / Hkv;

  auto view = [&](const std::vector<mx::array>& buf, int64_t a, int64_t b) {
    std::vector<mx::array> out;
    for (const auto& x : buf) out.push_back(rows(x, a, b));
    return out;
  };

  // Fast path: single exact BF16 region (dense_recent_, pure bf16, or tiered inside recent window).
  const bool single_bf16 =
      (dense_recent_ && recent_.kbits == 16 && recent_.vbits == 16) ||
      (!dense_recent_ && !(use_middle && H_read > P) && pre_n == 0 && use_recent && recent_.kbits == 16 &&
       recent_.vbits == 16);

  const int gs = policy_.group_size;
  const std::string mask = (L > 1 || causal_single) ? "causal" : "";

  mx::array result = [&]() -> mx::array {
    if (single_bf16) {
      const int64_t from = dense_recent_ ? 0 : (std::max(H_read, P) - recent_.start);
      const int64_t to = dense_recent_ ? n_ : (n_ - recent_.start);
      const auto k = view(recent_.k, from, to);
      const auto v = view(recent_.v, from, to);
      if (!mask_arr) return mx::fast::scaled_dot_product_attention(queries, k[0], v[0], scale, mask);
      const int kLm = static_cast<int>(k[0].shape(2));
      const int qbm = attention_query_block(L, kLm, queries.shape(1));
      if (qbm >= L) return mx::fast::scaled_dot_product_attention(queries, k[0], v[0], scale, "", *mask_arr);
      std::vector<mx::array> outs;
      for (const auto& [a, b] : query_spans(L, qbm)) {
        mx::array qa = mx::slice(queries, {0, 0, a, 0}, {queries.shape(0), queries.shape(1), b, queries.shape(3)});
        mx::array ma = mx::slice(*mask_arr, {0, 0, a, 0}, {mask_arr->shape(0), mask_arr->shape(1), b, kLm});
        if (!outs.empty()) mx::eval(outs.back());
        outs.push_back(mx::fast::scaled_dot_product_attention(qa, k[0], v[0], scale, "", ma));
      }
      return mx::concatenate(outs, 2);
    }

    struct Part {
      int kbits = 16;
      int vbits = 16;
      std::vector<mx::array> k;
      std::vector<mx::array> v;
      int len = 0;
    };
    std::vector<Part> parts;
    std::vector<mx::array> abs_pos_parts;

    auto push_seg = [&](const KVSeg& seg, int64_t from, int64_t to, int64_t abs_start) {
      if (to <= from) return;
      Part p;
      p.kbits = seg.kbits;
      p.vbits = seg.vbits;
      p.k = view(seg.k, from, to);
      p.v = view(seg.v, from, to);
      if (rep > 1) {
        for (auto& a : p.k) a = mx::expand_dims(a, -3);
        for (auto& a : p.v) a = mx::expand_dims(a, -3);
      }
      p.len = static_cast<int>(to - from);
      parts.push_back(std::move(p));
      abs_pos_parts.push_back(mx::arange(static_cast<int>(abs_start),
                                         static_cast<int>(abs_start + (to - from)), mx::int32));
    };

    if (pre_n > 0) push_seg(prefix_, 0, pre_n, 0);

    if (use_middle && H_read > P) {
      const int64_t pg = policy_.page;
      const int64_t p_start = P / pg;
      const int64_t p_end = H_read / pg;
      const int64_t n_cold = p_end - p_start;
      const int64_t n_spilled = spill_ ? spill_->spilled_pages : 0;
      auto push_direct = [&](std::vector<mx::array> ks, std::vector<mx::array> vs,
                             int len_toks, mx::array abs_pos) {
        Part p;
        p.kbits = middle_.kbits;
        p.vbits = middle_.vbits;
        p.k = std::move(ks);
        p.v = std::move(vs);
        if (rep > 1) {
          for (auto& a : p.k) a = mx::expand_dims(a, -3);
          for (auto& a : p.v) a = mx::expand_dims(a, -3);
        }
        p.len = len_toks;
        parts.push_back(std::move(p));
        abs_pos_parts.push_back(std::move(abs_pos));
      };
      if (policy_.sparse_paged && n_cold > policy_.sparse_top_pages &&
          page_k_min_buf_ && indexed_pages_ >= p_end) {
        mx::array kmin_all = rows(*page_k_min_buf_, p_start, p_end);
        mx::array kmax_all = rows(*page_k_max_buf_, p_start, p_end);
        mx::array q_sum = L == 1 ? queries : mx::mean(queries, 2, /*keepdims=*/true);
        if (rep > 1) {
          q_sum = mx::reshape(q_sum, {B, Hkv, rep, 1, D});
          kmin_all = mx::expand_dims(kmin_all, 2);
          kmax_all = mx::expand_dims(kmax_all, 2);
        }
        mx::array ub = mx::sum(mx::maximum(mx::multiply(q_sum, kmin_all),
                                           mx::multiply(q_sum, kmax_all)),
                               -1);
        std::vector<int> red_axes;
        for (int ax = 0; ax < ub.ndim() - 1; ++ax) red_axes.push_back(ax);
        mx::array pscores = mx::max(ub, red_axes);
        const int topk = policy_.sparse_top_pages;
        mx::array top_idx = mx::argpartition(pscores, static_cast<int>(n_cold - topk), 0);
        top_idx = mx::slice(top_idx, {static_cast<int>(n_cold - topk)}, {static_cast<int>(n_cold)});
        top_idx = mx::sort(top_idx, 0);

        if (n_spilled == 0 && (n_cold * pg == H_read - P) && !middle_.k.empty()) {
          auto gather_bufs = [&](const std::vector<mx::array>& bufs) {
            std::vector<mx::array> out;
            out.reserve(bufs.size());
            for (const auto& a : bufs) {
              mx::array sl = rows(a, 0, n_cold * pg);
              mx::array rs = mx::reshape(sl, {a.shape(0), a.shape(1), static_cast<int>(n_cold),
                                              static_cast<int>(pg), a.shape(3)});
              mx::array tk = mx::take(rs, top_idx, 2);
              out.push_back(mx::reshape(tk, {a.shape(0), a.shape(1), static_cast<int>(topk * pg), a.shape(3)}));
            }
            return out;
          };
          mx::array page_starts = mx::add(
              mx::multiply(mx::astype(top_idx, mx::int32), mx::array(static_cast<int>(pg), mx::int32)),
              mx::array(static_cast<int>(P), mx::int32));
          mx::array abs_pos = mx::reshape(
              mx::add(mx::expand_dims(page_starts, 1), mx::arange(static_cast<int>(pg), mx::int32)),
              {static_cast<int>(topk * pg)});
          push_direct(gather_bufs(middle_.k), gather_bufs(middle_.v), static_cast<int>(topk * pg), abs_pos);
        } else {
          mx::eval(top_idx);
          const uint32_t* pids = top_idx.data<uint32_t>();
          std::vector<int64_t> spill_pids, ram_pids;
          for (int i = 0; i < topk; ++i) {
            const int64_t cold_p = static_cast<int64_t>(pids[i]);
            if (cold_p < n_spilled) spill_pids.push_back(cold_p);
            else ram_pids.push_back(cold_p);
          }
          if (!spill_pids.empty()) {
            auto kv = spill_->fetch_pages(spill_pids);
            std::vector<int32_t> pos_vec;
            pos_vec.reserve(spill_pids.size() * static_cast<size_t>(pg));
            for (int64_t cp : spill_pids) {
              const int32_t base = static_cast<int32_t>(P + cp * pg);
              for (int64_t t = 0; t < pg; ++t) pos_vec.push_back(base + static_cast<int32_t>(t));
            }
            mx::array abs_pos(pos_vec.data(), mx::Shape{static_cast<int>(pos_vec.size())}, mx::int32);
            push_direct(std::move(kv.first), std::move(kv.second), static_cast<int>(pos_vec.size()), abs_pos);
          }
          for (int64_t cp : ram_pids) {
            const int64_t abs_lo = P + cp * pg;
            const int64_t mid_lo = abs_lo - middle_.start;
            const int64_t mid_hi = std::min<int64_t>(mid_lo + pg, H_read - middle_.start);
            if (mid_hi > mid_lo) push_seg(middle_, mid_lo, mid_hi, abs_lo);
          }
        }
      } else {
        if (n_spilled > 0) {
          const int64_t take_p = std::min(n_spilled, n_cold);
          if (take_p > 0) {
            std::vector<int64_t> spill_pids(static_cast<size_t>(take_p));
            for (int64_t i = 0; i < take_p; ++i) spill_pids[static_cast<size_t>(i)] = i;
            auto kv = spill_->fetch_pages(spill_pids);
            mx::array abs_pos = mx::arange(static_cast<int>(P), static_cast<int>(P + take_p * pg), mx::int32);
            push_direct(std::move(kv.first), std::move(kv.second), static_cast<int>(take_p * pg), abs_pos);
          }
        }
        const int64_t ram_abs_lo = P + n_spilled * pg;
        if (H_read > ram_abs_lo && !middle_.k.empty()) {
          push_seg(middle_, ram_abs_lo - middle_.start, H_read - middle_.start, ram_abs_lo);
        }
      }
    }

    if (use_recent && n_ > std::max(H_read, P)) {
      const int64_t abs_from = std::max<int64_t>(std::max(H_read, P), recent_.start);
      if (n_ > abs_from) {
        push_seg(recent_, abs_from - recent_.start, n_ - recent_.start, abs_from);
      }
    }
    if (parts.empty()) throw std::runtime_error("kv: empty attention");

    mx::array k_abs_pos = abs_pos_parts.size() == 1 ? abs_pos_parts[0]
                                                    : mx::concatenate(abs_pos_parts, 0);
    int kL = 0;
    for (const auto& p : parts) kL += p.len;

    mx::array q = mx::multiply(queries, weak(scale, queries.dtype()));
    if (rep > 1) q = mx::reshape(q, {B, Hkv, rep, L, D});

    const int qb = attention_query_block(L, kL, Hq);
    auto attend_rows = [&](int a, int b) -> mx::array {
      mx::array qa = q;
      if (b - a != L) {
        mx::Shape s0(q.ndim(), 0), s1(q.shape());
        s0[q.ndim() - 2] = a; s1[q.ndim() - 2] = b;
        qa = mx::slice(q, s0, s1);
      }
      std::vector<mx::array> blk;
      for (size_t i = 0; i < parts.size(); ++i) {
        const auto& k = parts[i].k;
        if (parts[i].kbits == 16)
          blk.push_back(mx::matmul(qa, mx::swapaxes(k[0], -1, -2)));
        else
          blk.push_back(mx::quantized_matmul(qa, k[0], k[1], k[2], true, gs, parts[i].kbits, "affine"));
      }
      mx::array sc = blk.size() == 1 ? blk[0] : mx::concatenate(blk, -1);
      if (mask_arr) {
        const int full_kL = mask_arr->shape(3);
        mx::array m = mx::slice(*mask_arr, {0, 0, a, 0}, {mask_arr->shape(0), 1, b, full_kL});
        if (kL != full_kL) m = mx::take(m, k_abs_pos, -1);
        if (rep > 1) m = mx::expand_dims(m, 2);
        sc = mx::where(m, sc, mx::array(mx::finfo(sc.dtype()).min, sc.dtype()));
      } else if (L > 1) {
        mx::array qi = mx::arange(static_cast<int>(n0 + a), static_cast<int>(n0 + b), mx::int32);
        mx::array m = mx::greater_equal(mx::expand_dims(qi, 1), mx::expand_dims(k_abs_pos, 0));
        sc = mx::where(m, sc, mx::array(mx::finfo(sc.dtype()).min, sc.dtype()));
      }
      sc = mx::softmax(sc, -1, /*precise=*/true);
      std::optional<mx::array> out;
      int at = 0;
      for (size_t i = 0; i < parts.size(); ++i) {
        mx::array pi = parts.size() == 1 ? sc : mx::slice(sc, [&] {
          mx::Shape s(sc.ndim(), 0); s.back() = at; return s; }(), [&] {
          mx::Shape s(sc.shape()); s.back() = at + parts[i].len; return s; }());
        at += parts[i].len;
        const auto& v = parts[i].v;
        mx::array o = parts[i].vbits == 16
                          ? mx::matmul(pi, v[0])
                          : mx::quantized_matmul(pi, v[0], v[1], v[2], false, gs, parts[i].vbits,
                                                 "affine");
        out = out ? mx::add(*out, o) : o;
      }
      return *out;
    };
    const auto spans = query_spans(L, qb);
    mx::array o = attend_rows(spans[0].first, spans[0].second);
    if (spans.size() > 1) {
      std::vector<mx::array> outs{o};
      for (size_t i = 1; i < spans.size(); ++i) {
        mx::eval(outs.back());  // bound the live score tiles to one block
        outs.push_back(attend_rows(spans[i].first, spans[i].second));
      }
      o = mx::concatenate(outs, -2);
    }
    if (rep > 1) o = mx::reshape(o, {B, Hq, L, D});
    return o;
  }();

  if (!dense_recent_ && use_recent && (use_middle || SW > 0)) compact_recent(std::max(H, P));
  return result;
}

void KVStore::update_page_index(const mx::array& k, int64_t first_pos) {
  if (!policy_.sparse_paged || policy_.sliding_window > 0) return;
  const int64_t pg = policy_.page;
  const int64_t S = k.shape(2);
  if (S <= 0 || pg <= 0) return;
  // Only index COMPLETED pages (p < (first_pos + S) / pg). Cold sparse selection only ever
  // reads completed pages (< H / pg, at least W=8192 tokens old), so skipping partial tail
  // pages eliminates per-token min/max graph chaining and truncate() recomputation.
  const int64_t new_n = first_pos + S;
  const int64_t complete_pages = new_n / pg;
  if (complete_pages <= indexed_pages_) return;
  const int64_t P = policy_.prefix_tokens;
  std::vector<mx::array> new_mins, new_maxs;
  int64_t p = indexed_pages_;
  // Fast batch path when multiple consecutive full pages lie inside `k` (prefill chunks).
  while (p < complete_pages) {
    const int64_t p_lo = p * pg;
    const int64_t p_hi = (p + 1) * pg;
    if (p_lo >= first_pos && p_hi <= new_n) {
      int64_t batch_end = complete_pages;
      while (batch_end > p && batch_end * pg > new_n) --batch_end;
      const int64_t n_batch = batch_end - p;
      mx::array sub = rows(k, p_lo - first_pos, batch_end * pg - first_pos);
      mx::array reshaped = mx::reshape(
          sub, {sub.shape(0), sub.shape(1), static_cast<int>(n_batch), static_cast<int>(pg), sub.shape(3)});
      new_mins.push_back(mx::min(reshaped, 3));
      new_maxs.push_back(mx::max(reshaped, 3));
      p = batch_end;
      continue;
    }
    mx::array sub = mx::array(0.0f);
    if (p_hi <= P && !prefix_.k.empty() && prefix_.kbits == 16 && p_hi <= prefix_.start + prefix_.len) {
      sub = rows(prefix_.k[0], p_lo - prefix_.start, p_hi - prefix_.start);
    } else if (!recent_.k.empty() && recent_.kbits == 16 && p_lo >= recent_.start && p_hi <= recent_.start + recent_.len) {
      sub = rows(recent_.k[0], p_lo - recent_.start, p_hi - recent_.start);
    } else {
      break;
    }
    new_mins.push_back(mx::min(sub, 2, /*keepdims=*/true));
    new_maxs.push_back(mx::max(sub, 2, /*keepdims=*/true));
    ++p;
  }
  const int64_t added = p - indexed_pages_;
  if (added <= 0) return;
  mx::array add_min = new_mins.size() == 1 ? new_mins[0] : mx::concatenate(new_mins, 2);
  mx::array add_max = new_maxs.size() == 1 ? new_maxs[0] : mx::concatenate(new_maxs, 2);

  if (!page_k_min_buf_ || indexed_pages_ + added > indexed_cap_) {
    const int64_t need = indexed_pages_ + added;
    const int64_t new_cap = ((need + kPageIndexStep - 1) / kPageIndexStep) * kPageIndexStep;
    const int64_t grow = new_cap - (page_k_min_buf_ ? indexed_cap_ : 0);
    mx::Shape zshape(add_min.shape());
    zshape[2] = static_cast<int>(grow);
    mx::array z = mx::zeros(zshape, add_min.dtype());
    if (page_k_min_buf_) {
      page_k_min_buf_ = mx::concatenate({*page_k_min_buf_, z}, 2);
      page_k_max_buf_ = mx::concatenate({*page_k_max_buf_, z}, 2);
    } else {
      page_k_min_buf_ = z;
      page_k_max_buf_ = mx::zeros(zshape, add_max.dtype());
    }
    indexed_cap_ = new_cap;
  }
  mx::Shape s0(page_k_min_buf_->ndim(), 0), s1(page_k_min_buf_->shape());
  s0[2] = static_cast<int>(indexed_pages_);
  s1[2] = static_cast<int>(indexed_pages_ + added);
  page_k_min_buf_ = mx::slice_update(*page_k_min_buf_, add_min, s0, s1);
  page_k_max_buf_ = mx::slice_update(*page_k_max_buf_, add_max, s0, s1);
  indexed_pages_ += added;
  indexed_to_ = indexed_pages_ * pg;
}

mx::array KVStore::update_and_attend_rel_sink(const mx::array& queries, const mx::array& keys,
                                              const mx::array& values, const mx::array& rel_logits,
                                              const mx::array& sink, float scale,
                                              const std::optional<mx::array>& rp_t_ed,
                                              bool defer_compact) {
  if (!init_) {
    prefix_.kbits = prefix_.vbits = policy_.prefix_bits;
    middle_.kbits = policy_.hist_k_bits;
    middle_.vbits = policy_.hist_v_bits;
    recent_.kbits = recent_.vbits = policy_.recent_bits;
    dense_recent_ = use_dense_recent();
    init_ = true;
  }
  const int64_t S = keys.shape(2);
  const int64_t n0 = n_;
  const int64_t SW = policy_.sliding_window;
  const int64_t P = SW > 0 ? 0 : policy_.prefix_tokens;
  const int64_t W = SW > 0 ? SW : policy_.recent_tokens;
  const bool use_middle = SW == 0 && W >= 0;
  const bool use_recent = SW > 0 || W != 0;
  const bool defer_middle = policy_.sparse_paged && SW == 0 && recent_.kbits == 16 && recent_.vbits == 16;

  const int64_t P_store = dense_recent_ ? 0 : P;
  const int64_t pre_end = std::clamp<int64_t>(P_store - n0, 0, S);
  if (pre_end > 0)
    append_seg(prefix_, rows(keys, 0, pre_end), rows(values, 0, pre_end), n0);
  if (pre_end < S) {
    mx::array k = pre_end > 0 ? rows(keys, pre_end, S) : keys;
    mx::array v = pre_end > 0 ? rows(values, pre_end, S) : values;
    if (use_middle && !defer_middle) append_seg(middle_, k, v, n0 + pre_end);
    if (use_recent) append_seg(recent_, k, v, n0 + pre_end);
  }
  if (policy_.sparse_paged && SW == 0) update_page_index(keys, n0);
  n_ = n0 + S;
  if (dense_recent_) split_dense_prefix();

  const int B = queries.shape(0), Hq = queries.shape(1), L = queries.shape(2), D = queries.shape(3);
  const int64_t H_compact = SW > 0 ? std::max<int64_t>(0, n_ - SW) : history_end();
  // During sliding-window prefill (L > SW), queries at [n_-L, n_) need keys back to n_-L-SW+1.
  const int64_t H = SW > 0 ? std::max<int64_t>(recent_.start, n_ - L - SW + 1) : H_compact;
  const int64_t pre_n = std::min<int64_t>(n_, P);
  const int Hkv = keys.shape(1);
  const int rep = Hq / Hkv;
  const int gs = policy_.group_size;
  const int E = rp_t_ed ? rp_t_ed->shape(0) : rel_logits.shape(3);

  auto view = [&](const std::vector<mx::array>& buf, int64_t a, int64_t b) {
    std::vector<mx::array> out;
    out.reserve(buf.size());
    for (const auto& x : buf) out.push_back(rows(x, a, b));
    return out;
  };

  struct Part {
    int kbits;
    int vbits;
    std::vector<mx::array> k;
    std::vector<mx::array> v;
    int len;
  };
  std::vector<Part> parts;
  std::vector<mx::array> abs_pos_parts;

  auto push_seg = [&](const KVSeg& seg, int64_t from, int64_t to, int64_t abs_start) {
    if (to <= from) return;
    Part p;
    p.kbits = seg.kbits;
    p.vbits = seg.vbits;
    p.k = view(seg.k, from, to);
    p.v = view(seg.v, from, to);
    if (rep > 1) {
      for (auto& a : p.k) a = mx::expand_dims(a, -3);
      for (auto& a : p.v) a = mx::expand_dims(a, -3);
    }
    p.len = static_cast<int>(to - from);
    parts.push_back(std::move(p));
    abs_pos_parts.push_back(mx::arange(static_cast<int>(abs_start),
                                       static_cast<int>(abs_start + (to - from)), mx::int32));
  };

  if (dense_recent_) {
    // One contiguous BF16 region [0, n): byte-for-byte the same SDPA input as
    // the [prefix, recent] layout the two-segment path used to concatenate.
    push_seg(recent_, 0, n_, 0);
  } else {
  if (pre_n > 0) push_seg(prefix_, 0, pre_n, 0);

  // Cold history: full dense scan when small, or Quest-style top-K page selection in sparse-paged mode.
  // In defer_middle mode, compact_recent() maintains the exact partition:
  //   [P, recent_.start) in middle_/spill_, and [recent_.start, n_) in recent_.
  // Using recent_.start directly keeps the partition gap-free even after truncate()
  // moves history_end() earlier than recent_.start.
  const int64_t H_read = defer_middle ? (recent_.cap > 0 ? std::min<int64_t>(n_, recent_.start) : P) : H;
  if (use_middle && H_read > P) {
    const int64_t pg = policy_.page;
    const int64_t p_start = P / pg;
    const int64_t p_end = H_read / pg;
    const int64_t n_cold = p_end - p_start;
    const int64_t n_spilled = spill_ ? spill_->spilled_pages : 0;
    auto push_direct = [&](std::vector<mx::array> ks, std::vector<mx::array> vs,
                           int len_toks, mx::array abs_pos) {
      Part p;
      p.kbits = middle_.kbits;
      p.vbits = middle_.vbits;
      p.k = std::move(ks);
      p.v = std::move(vs);
      if (rep > 1) {
        for (auto& a : p.k) a = mx::expand_dims(a, -3);
        for (auto& a : p.v) a = mx::expand_dims(a, -3);
      }
      p.len = len_toks;
      parts.push_back(std::move(p));
      abs_pos_parts.push_back(std::move(abs_pos));
    };
    if (policy_.sparse_paged && n_cold > policy_.sparse_top_pages &&
        page_k_min_buf_ && indexed_pages_ >= p_end) {
      // O(1) slice of contiguous page summary buffers (zero per-token concatenate).
      mx::array kmin_all = rows(*page_k_min_buf_, p_start, p_end);  // [B, Hkv, n_cold, D]
      mx::array kmax_all = rows(*page_k_max_buf_, p_start, p_end);  // [B, Hkv, n_cold, D]
      mx::array q_sum = L == 1 ? queries : mx::mean(queries, 2, /*keepdims=*/true);  // [B, Hq, 1, D]
      if (rep > 1) {
        q_sum = mx::reshape(q_sum, {B, Hkv, rep, 1, D});
        kmin_all = mx::expand_dims(kmin_all, 2);
        kmax_all = mx::expand_dims(kmax_all, 2);
      }
      mx::array ub = mx::sum(mx::maximum(mx::multiply(q_sum, kmin_all),
                                         mx::multiply(q_sum, kmax_all)),
                             -1);  // [B, Hkv, (rep,) n_cold]
      std::vector<int> red_axes;
      for (int ax = 0; ax < ub.ndim() - 1; ++ax) red_axes.push_back(ax);
      mx::array pscores = mx::max(ub, red_axes);  // [n_cold]
      const int topk = policy_.sparse_top_pages;
      mx::array top_idx = mx::argpartition(pscores, static_cast<int>(n_cold - topk), 0);
      top_idx = mx::slice(top_idx, {static_cast<int>(n_cold - topk)}, {static_cast<int>(n_cold)});
      top_idx = mx::sort(top_idx, 0);

      if (n_spilled == 0 && (n_cold * pg == H_read - P) && !middle_.k.empty()) {
        // Pure GPU batched gather of all top-K pages into ONE contiguous Part:
        // zero CPU sync stall and 2 quantized_matmul calls instead of 2*topk (64).
        auto gather_bufs = [&](const std::vector<mx::array>& bufs) {
          std::vector<mx::array> out;
          out.reserve(bufs.size());
          for (const auto& a : bufs) {
            mx::array sl = rows(a, 0, n_cold * pg);
            mx::array rs = mx::reshape(sl, {a.shape(0), a.shape(1), static_cast<int>(n_cold),
                                            static_cast<int>(pg), a.shape(3)});
            mx::array tk = mx::take(rs, top_idx, 2);
            out.push_back(mx::reshape(tk, {a.shape(0), a.shape(1), static_cast<int>(topk * pg), a.shape(3)}));
          }
          return out;
        };
        mx::array page_starts = mx::add(
            mx::multiply(mx::astype(top_idx, mx::int32), mx::array(static_cast<int>(pg), mx::int32)),
            mx::array(static_cast<int>(P), mx::int32));
        mx::array abs_pos = mx::reshape(
            mx::add(mx::expand_dims(page_starts, 1), mx::arange(static_cast<int>(pg), mx::int32)),
            {static_cast<int>(topk * pg)});
        push_direct(gather_bufs(middle_.k), gather_bufs(middle_.v), static_cast<int>(topk * pg), abs_pos);
      } else {
        mx::eval(top_idx);
        const uint32_t* pids = top_idx.data<uint32_t>();
        std::vector<int64_t> spill_pids;
        std::vector<int64_t> ram_pids;
        for (int i = 0; i < topk; ++i) {
          const int64_t cold_p = static_cast<int64_t>(pids[i]);
          if (cold_p < n_spilled) spill_pids.push_back(cold_p);
          else ram_pids.push_back(cold_p);
        }
        if (!spill_pids.empty()) {
          auto kv = spill_->fetch_pages(spill_pids);
          std::vector<int32_t> pos_vec;
          pos_vec.reserve(spill_pids.size() * static_cast<size_t>(pg));
          for (int64_t cp : spill_pids) {
            const int32_t base = static_cast<int32_t>(P + cp * pg);
            for (int64_t t = 0; t < pg; ++t) pos_vec.push_back(base + static_cast<int32_t>(t));
          }
          mx::array abs_pos(pos_vec.data(), mx::Shape{static_cast<int>(pos_vec.size())}, mx::int32);
          push_direct(std::move(kv.first), std::move(kv.second), static_cast<int>(pos_vec.size()), abs_pos);
        }
        for (int64_t cp : ram_pids) {
          const int64_t abs_lo = P + cp * pg;
          const int64_t mid_lo = abs_lo - middle_.start;
          const int64_t mid_hi = std::min<int64_t>(mid_lo + pg, H_read - middle_.start);
          if (mid_hi > mid_lo) push_seg(middle_, mid_lo, mid_hi, abs_lo);
        }
      }
    } else {
      if (n_spilled > 0) {
        const int64_t take_p = std::min(n_spilled, n_cold);
        if (take_p > 0) {
          std::vector<int64_t> spill_pids(static_cast<size_t>(take_p));
          for (int64_t i = 0; i < take_p; ++i) spill_pids[static_cast<size_t>(i)] = i;
          auto kv = spill_->fetch_pages(spill_pids);
          mx::array abs_pos = mx::arange(static_cast<int>(P), static_cast<int>(P + take_p * pg), mx::int32);
          push_direct(std::move(kv.first), std::move(kv.second), static_cast<int>(take_p * pg), abs_pos);
        }
      }
      const int64_t ram_abs_lo = P + n_spilled * pg;
      if (H_read > ram_abs_lo && !middle_.k.empty()) {
        push_seg(middle_, ram_abs_lo - middle_.start, H_read - middle_.start, ram_abs_lo);
      }
    }
  }

  if (use_recent && n_ > std::max(H_read, P)) {
    const int64_t abs_from = std::max<int64_t>(std::max(H_read, P), recent_.start);
    if (n_ > abs_from) {
      push_seg(recent_, abs_from - recent_.start, n_ - recent_.start, abs_from);
    }
  }
  }
  if (parts.empty()) throw std::runtime_error("kv: empty rel_sink attention");

  mx::array k_abs_pos = abs_pos_parts.size() == 1 ? abs_pos_parts[0]
                                                  : mx::concatenate(abs_pos_parts, 0);
  int kL = 0;
  for (const auto& p : parts) kL += p.len;

  bool all_bf16 = !parts.empty();
  for (const auto& p : parts)
    if (p.kbits != 16 || p.vbits != 16) all_bf16 = false;
  // Compute r @ rp_t^T per query tile inside attend_rows (12-24 MiB vs 96 MiB upfront) for ALL KV modes.
  const bool tile_rel_matmul = (L > 1 && rp_t_ed.has_value());
  mx::array rel_mat = (!tile_rel_matmul && rp_t_ed) ? mx::matmul(rel_logits, mx::transpose(*rp_t_ed)) : rel_logits;
  mx::array q = mx::multiply(queries, weak(scale, queries.dtype()));
  mx::array rel_q = rel_mat;
  mx::array sink_q = mx::expand_dims(sink, -1);  // [B, Hq, L, 1]
  if (rep > 1) {
    q = mx::reshape(q, {B, Hkv, rep, L, D});
    if (!tile_rel_matmul) rel_q = mx::reshape(rel_q, {B, Hkv, rep, L, E});
    sink_q = mx::reshape(sink_q, {B, Hkv, rep, L, 1});
  }

  const int qb_kL = (SW > 0 && L > 1) ? std::min(kL, static_cast<int>(SW) + 512) : kL;
  int qb = attention_query_block(L, qb_kL, Hq);
  const int max_qb = all_bf16 ? 512 : 256;
  if (L > max_qb) qb = std::min(qb, max_qb);
  auto attend_rows = [&](int a, int b) -> mx::array {
    const int curL = b - a;
    mx::array qa = q;
    mx::array rela = rel_q;
    mx::array sinka = sink_q;
    if (curL != L) {
      auto slice_q = [&](const mx::array& t) {
        mx::Shape s0(t.ndim(), 0), s1(t.shape());
        s0[t.ndim() - 2] = a;
        s1[t.ndim() - 2] = b;
        return mx::slice(t, s0, s1);
      };
      qa = slice_q(q);
      if (!tile_rel_matmul) rela = slice_q(rel_q);
      sinka = slice_q(sink_q);
    }

    // When sliding_window > 0 and L > 1 (single recent segment), restrict K/V to only the keys
    // reachable by query tile [a, b): [max(0, q_start - SW + 1), q_end). Cuts prefill FLOPs & RAM ~2x.
    const bool sw_tile_k = (SW > 0 && L > 1 && parts.size() == 1);
    int k_lo = 0, k_hi = kL;
    if (sw_tile_k) {
      const int q_start_abs = static_cast<int>(n_ - L + a);
      const int q_end_abs = static_cast<int>(n_ - L + b);
      const int k_base_abs = static_cast<int>(n_ - kL);
      k_lo = std::max(0, q_start_abs - static_cast<int>(SW) + 1 - k_base_abs);
      k_hi = std::max(k_lo, std::min(kL, q_end_abs - k_base_abs));
    }
    const int eff_kL = k_hi - k_lo;
    auto slice_kv = [&](const mx::array& t) {
      if (k_lo == 0 && k_hi == kL) return t;
      mx::Shape s0(t.ndim(), 0), s1(t.shape());
      s0[t.ndim() - 2] = k_lo;
      s1[t.ndim() - 2] = k_hi;
      return mx::slice(t, s0, s1);
    };

    // Fast fused FlashAttention path for BF16 prefill (L >= 16), including sparse-paged's [prefix(bf16), recent(bf16)]:
    // build [rel_bias | sink] in a single custom Metal pass (fusing r @ rp_t when rp_t_ed is supplied).
    // Small verify batches (L = 2..8, e.g. DSpark) use the zero-copy compiled sink_sm path below so they
    // never copy 436-704 MB of K/V across 48 visits just to append one zero sink row.
    if (L >= 16 && all_bf16) {
      mx::array k_pos_cur = (k_lo == 0 && k_hi == kL) ? k_abs_pos : mx::slice(k_abs_pos, {k_lo}, {k_hi});
      mx::array qa_raw = (curL == L) ? queries : mx::slice(queries, {0, 0, a, 0}, {B, Hq, b, D});
      mx::array sinka_hq = mx::astype((curL == L) ? sink : mx::slice(sink, {0, 0, a}, {B, Hq, b}), qa_raw.dtype());
      const int cols = eff_kL + 1;
      const int rows_tot = B * Hq * curL;
      mx::array mask_full = mx::array(0.0f);
      {
        mx::array rela_hq = mx::array(0.0f);
        if (tile_rel_matmul) {
          const int Drel = rel_logits.shape(3);
          mx::array ra_hq = (curL == L) ? rel_logits : mx::slice(rel_logits, {0, 0, a, 0}, {B, Hq, b, Drel});
          rela_hq = mx::astype(mx::matmul(ra_hq, mx::transpose(*rp_t_ed)), qa_raw.dtype());
        } else {
          rela_hq = mx::astype((curL == L) ? rel_mat : mx::slice(rel_mat, {0, 0, a, 0}, {B, Hq, b, E}),
                               qa_raw.dtype());
        }
        static auto rel_sink_k = mx::fast::metal_kernel(
            "inkling_rel_sink_mask",
            {"rel", "sink", "k_pos", "params"},
            {"out"},
            R"(
              uint j = thread_position_in_grid.x;
              uint row = thread_position_in_grid.y;
              int q0 = params[0];
              int curL = params[1];
              int eff_kL = params[2];
              int E = params[3];
              int SW = params[4];
              int cols = eff_kL + 1;
              if ((int)j >= cols) return;
              uint out_idx = row * (uint)cols + j;
              if ((int)j == eff_kL) {
                out[out_idx] = sink[row];
                return;
              }
              int i = (int)(row % (uint)curL);
              int d = (q0 + i) - k_pos[j];
              bool ok = (d >= 0) && (SW <= 0 || d < SW);
              if (!ok) {
                out[out_idx] = (T)(-1e9f);
              } else if (d < E) {
                out[out_idx] = rel[row * (uint)E + (uint)d];
              } else {
                out[out_idx] = (T)(0.0f);
              }
            )",
            "", /*ensure_row_contiguous=*/true);
        const int32_t pdata[5] = {static_cast<int32_t>(n_ - L + a), curL, eff_kL, E, static_cast<int32_t>(SW)};
        mx::array params_arr(pdata, mx::Shape{5}, mx::int32);
        mask_full = rel_sink_k(
            {rela_hq, sinka_hq, k_pos_cur, params_arr},
            {mx::Shape{B, Hq, curL, cols}},
            {qa_raw.dtype()},
            std::make_tuple(cols, rows_tot, 1),
            std::make_tuple(std::min(256, cols), 1, 1),
            {{"T", qa_raw.dtype()}},
            std::nullopt, false, mx::StreamOrDevice{})[0];
      }

      mx::array k_base = (rep > 1) ? mx::squeeze(parts[0].k[0], 2) : parts[0].k[0];
      mx::array v_base = (rep > 1) ? mx::squeeze(parts[0].v[0], 2) : parts[0].v[0];
      if (parts.size() > 1) {
        std::vector<mx::array> ks, vs;
        ks.reserve(parts.size());
        vs.reserve(parts.size());
        for (const auto& p : parts) {
          ks.push_back((rep > 1) ? mx::squeeze(p.k[0], 2) : p.k[0]);
          vs.push_back((rep > 1) ? mx::squeeze(p.v[0], 2) : p.v[0]);
        }
        k_base = mx::concatenate(ks, 2);
        v_base = mx::concatenate(vs, 2);
      }
      mx::array k_tile = (k_lo == 0 && k_hi == kL) ? k_base : mx::slice(k_base, {0, 0, k_lo, 0}, {B, Hkv, k_hi, D});
      mx::array v_tile = (k_lo == 0 && k_hi == kL) ? v_base : mx::slice(v_base, {0, 0, k_lo, 0}, {B, Hkv, k_hi, D});
      mx::array z1 = mx::zeros({B, Hkv, 1, D}, k_tile.dtype());
      mx::array k_pad = mx::concatenate({k_tile, z1}, 2);
      mx::array v_pad = mx::concatenate({v_tile, z1}, 2);
      mx::array out_hq = mx::fast::scaled_dot_product_attention(qa_raw, k_pad, v_pad, scale, "", mask_full);
      return (rep > 1) ? mx::reshape(out_hq, {B, Hkv, rep, curL, D}) : out_hq;
    }

    // Fast zero-copy decode (L == 1) and DSpark verify (2 <= L <= 8) path for ANY context length
    // and ANY number of segments whenever the trailing tail_m = min(kL, E + L - 1) keys are
    // contiguous up to n_-1 (true for 100% of sliding-window visits and 100% of full-attention
    // visits across bf16/int8/k8v4/int4/tiered/sparse-paged). Zero K/V copies, zero z1 concat,
    // and compiled sink-softmax without sc_sink concatenation.
    const int tail_m = std::min(kL, E + curL - 1);
    if (L >= 1 && L <= 8 && !parts.empty() &&
        (parts.back().len >= tail_m || kL == static_cast<int>(n_)) &&
        (SW == 0 || kL <= tail_m)) {
      std::vector<mx::array> blk;
      blk.reserve(parts.size());
      for (const auto& p : parts) {
        if (p.kbits == 16)
          blk.push_back(mx::matmul(qa, mx::swapaxes(p.k[0], -1, -2)));
        else
          blk.push_back(mx::quantized_matmul(qa, p.k[0], p.k[1], p.k[2], true, gs, p.kbits, "affine"));
      }
      mx::array sc = blk.size() == 1 ? blk[0] : mx::concatenate(blk, -1);
      static auto sink_sm_c = mx::compile(
          [](const std::vector<mx::array>& in) -> std::vector<mx::array> {
            mx::array s = mx::add(in[0], mx::astype(in[1], in[0].dtype()));
            mx::array s_f = mx::astype(s, mx::float32);
            mx::array lse = mx::logsumexp(s_f, -1, /*keepdims=*/true);
            mx::array p = mx::softmax(s_f, -1);
            mx::array scale_sink = mx::sigmoid(mx::subtract(lse, mx::astype(in[2], mx::float32)));
            return {mx::astype(mx::multiply(p, scale_sink), in[0].dtype())};
          },
          true);
      static auto sink_sm_only_c = mx::compile(
          [](const std::vector<mx::array>& in) -> std::vector<mx::array> {
            mx::array s_f = mx::astype(in[0], mx::float32);
            mx::array lse = mx::logsumexp(s_f, -1, /*keepdims=*/true);
            mx::array p = mx::softmax(s_f, -1);
            mx::array scale_sink = mx::sigmoid(mx::subtract(lse, mx::astype(in[1], mx::float32)));
            return {mx::astype(mx::multiply(p, scale_sink), in[0].dtype())};
          },
          true);
      static auto get_rev_idx = [](int m) -> mx::array {
        static std::map<int, mx::array> cache;
        auto it = cache.find(m);
        if (it != cache.end()) return it->second;
        mx::array arr = mx::arange(m - 1, -1, -1, mx::int32);
        mx::eval(arr);
        cache.emplace(m, arr);
        return arr;
      };

      struct VerifyIndexCache {
        mx::array safe_d;
        mx::array in_rel;
        mx::array causal_ok;
      };
      static auto get_verify_indices = [](int curL, int tail_m, int SW, int E) -> const VerifyIndexCache& {
        static std::map<std::tuple<int, int, int, int>, VerifyIndexCache> vcache;
        auto key = std::make_tuple(curL, tail_m, SW, E);
        auto it = vcache.find(key);
        if (it != vcache.end()) return it->second;
        mx::array q_rel = mx::arange(tail_m - curL, tail_m, mx::int32);
        mx::array k_rel = mx::arange(0, tail_m, mx::int32);
        mx::array dist = mx::subtract(mx::expand_dims(q_rel, 1), mx::expand_dims(k_rel, 0));
        mx::array causal_ok = mx::greater_equal(dist, mx::array(0, mx::int32));
        if (SW > 0)
          causal_ok = mx::logical_and(causal_ok, mx::less(dist, mx::array(SW, mx::int32)));
        mx::array in_rel = mx::logical_and(causal_ok, mx::less(dist, mx::array(E, mx::int32)));
        mx::array safe_d = mx::where(in_rel, dist, mx::array(0, mx::int32));
        mx::eval(std::vector<mx::array>{safe_d, in_rel, causal_ok});
        auto [ins, _] = vcache.emplace(key, VerifyIndexCache{safe_d, in_rel, causal_ok});
        return ins->second;
      };

      mx::array probs = mx::array(0.0f);
      if (curL == 1) {
        const int m = tail_m;
        mx::array rev_idx = get_rev_idx(m);
        mx::array rel_bias = mx::take(rela, rev_idx, -1);  // [B, Hkv, (rep,) 1, m]
        if (kL == m) {
          probs = sink_sm_c({sc, rel_bias, sinka})[0];
        } else {
          mx::Shape h0(sc.ndim(), 0), h1(sc.shape()), t0(sc.ndim(), 0), t1(sc.shape());
          h1.back() = kL - m;
          t0.back() = kL - m;
          mx::array sc_head = mx::slice(sc, h0, h1);
          mx::array sc_tail = mx::add(mx::slice(sc, t0, t1), mx::astype(rel_bias, sc.dtype()));
          probs = sink_sm_only_c({mx::concatenate({sc_head, sc_tail}, -1), sinka})[0];
        }
      } else {
        mx::array rela_use = rela;
        if (tile_rel_matmul) {
          const int Drel = rel_logits.shape(3);
          mx::array ra_hq = (curL == L) ? rel_logits : mx::slice(rel_logits, {0, 0, a, 0}, {B, Hq, b, Drel});
          mx::array rm = mx::matmul(ra_hq, mx::transpose(*rp_t_ed));
          rela_use = (rep > 1) ? mx::reshape(rm, {B, Hkv, rep, curL, E}) : rm;
        }
        const auto& vic = get_verify_indices(curL, tail_m, static_cast<int>(SW), E);
        mx::Shape lead_ones(sc.ndim(), 1);
        lead_ones[sc.ndim() - 2] = curL;
        lead_ones[sc.ndim() - 1] = tail_m;
        mx::Shape tail_sh(sc.shape());
        tail_sh.back() = tail_m;
        mx::array rel_bias = mx::take_along_axis(
            rela_use, mx::broadcast_to(mx::reshape(vic.safe_d, lead_ones), tail_sh), -1);
        rel_bias = mx::where(mx::reshape(vic.in_rel, lead_ones), rel_bias, mx::array(0.0f, rel_bias.dtype()));
        mx::array causal_nd = mx::reshape(vic.causal_ok, lead_ones);
        mx::array min_val(mx::finfo(sc.dtype()).min, sc.dtype());
        if (kL == tail_m) {
          mx::array sc_t = mx::where(causal_nd, mx::add(sc, mx::astype(rel_bias, sc.dtype())), min_val);
          probs = sink_sm_only_c({sc_t, sinka})[0];
        } else {
          mx::Shape h0(sc.ndim(), 0), h1(sc.shape()), t0(sc.ndim(), 0), t1(sc.shape());
          h1.back() = kL - tail_m;
          t0.back() = kL - tail_m;
          mx::array sc_head = mx::slice(sc, h0, h1);
          mx::array sc_tail = mx::where(causal_nd,
                                        mx::add(mx::slice(sc, t0, t1), mx::astype(rel_bias, sc.dtype())),
                                        min_val);
          probs = sink_sm_only_c({mx::concatenate({sc_head, sc_tail}, -1), sinka})[0];
        }
      }
      if (parts.size() == 1 && parts[0].vbits == 16) return mx::matmul(probs, parts[0].v[0]);
      std::optional<mx::array> out;
      int at = 0;
      for (const auto& p : parts) {
        mx::array pi = parts.size() == 1 ? probs : mx::slice(probs, [&] {
          mx::Shape s(probs.ndim(), 0); s.back() = at; return s; }(), [&] {
          mx::Shape s(probs.shape()); s.back() = at + p.len; return s; }());
        at += p.len;
        mx::array o = p.vbits == 16
                          ? mx::matmul(pi, p.v[0])
                          : mx::quantized_matmul(pi, p.v[0], p.v[1], p.v[2], false, gs, p.vbits, "affine");
        out = out ? mx::add(*out, o) : o;
      }
      return *out;
    }

    std::vector<mx::array> blk;
    blk.reserve(parts.size());
    for (const auto& p : parts) {
      if (p.kbits == 16)
        blk.push_back(mx::matmul(qa, mx::swapaxes(sw_tile_k ? slice_kv(p.k[0]) : p.k[0], -1, -2)));
      else
        blk.push_back(mx::quantized_matmul(qa, sw_tile_k ? slice_kv(p.k[0]) : p.k[0],
                                           sw_tile_k ? slice_kv(p.k[1]) : p.k[1],
                                           sw_tile_k ? slice_kv(p.k[2]) : p.k[2], true, gs, p.kbits, "affine"));
    }
    mx::array sc = blk.size() == 1 ? blk[0] : mx::concatenate(blk, -1);

    // Exact relative-position distance: dist[i, j] = pos(query i) - pos(key j).
    mx::array k_pos_cur = (k_lo == 0 && k_hi == kL) ? k_abs_pos : mx::slice(k_abs_pos, {k_lo}, {k_hi});
    mx::array q_abs = mx::arange(static_cast<int>(n_ - L + a), static_cast<int>(n_ - L + b), mx::int32);
    mx::array dist = mx::subtract(mx::expand_dims(q_abs, 1), mx::expand_dims(k_pos_cur, 0));  // [curL, eff_kL]
    mx::array causal_ok = mx::greater_equal(dist, mx::array(0, mx::int32));
    if (SW > 0 && L > 1)
      causal_ok = mx::logical_and(causal_ok, mx::less(dist, mx::array(static_cast<int>(SW), mx::int32)));
    mx::array in_rel = mx::logical_and(causal_ok, mx::less(dist, mx::array(E, mx::int32)));
    mx::array safe_d = mx::where(in_rel, dist, mx::array(0, mx::int32));

    mx::Shape lead_ones(sc.ndim(), 1);
    lead_ones[sc.ndim() - 2] = curL;
    lead_ones[sc.ndim() - 1] = eff_kL;
    mx::array in_rel_nd = mx::reshape(in_rel, lead_ones);
    mx::array rela_use = rela;
    if (tile_rel_matmul) {
      const int Drel = rel_logits.shape(3);
      mx::array ra_hq = (curL == L) ? rel_logits : mx::slice(rel_logits, {0, 0, a, 0}, {B, Hq, b, Drel});
      mx::array rm = mx::matmul(ra_hq, mx::transpose(*rp_t_ed));
      rela_use = (rep > 1) ? mx::reshape(rm, {B, Hkv, rep, curL, E}) : rm;
    }
    mx::array rel_bias = (curL == 1)
                             ? mx::take(rela_use, mx::reshape(safe_d, {eff_kL}), -1)
                             : mx::take_along_axis(
                                   rela_use, mx::broadcast_to(mx::reshape(safe_d, lead_ones), sc.shape()), -1);
    rel_bias = mx::where(in_rel_nd, rel_bias, mx::array(0.0f, rel_bias.dtype()));
    sc = mx::add(sc, mx::astype(rel_bias, sc.dtype()));

    if (L > 1) {
      mx::array causal_nd = mx::reshape(causal_ok, lead_ones);
      sc = mx::where(causal_nd, sc, mx::array(mx::finfo(sc.dtype()).min, sc.dtype()));
    }

    // Zero-value sink: append sink logit to softmax denominator, then drop the sink weight column.
    mx::array sc_sink = mx::concatenate({sc, mx::astype(sinka, sc.dtype())}, -1);
    mx::array probs_sink = mx::softmax(sc_sink, -1, /*precise=*/true);
    mx::Shape p0(probs_sink.ndim(), 0), p1(probs_sink.shape());
    p1.back() = eff_kL;
    mx::array probs = mx::slice(probs_sink, p0, p1);

    std::optional<mx::array> out;
    int at = 0;
    for (const auto& p : parts) {
      const int plen = sw_tile_k ? eff_kL : p.len;
      mx::array pi = parts.size() == 1 ? probs : mx::slice(probs, [&] {
        mx::Shape s(probs.ndim(), 0); s.back() = at; return s; }(), [&] {
        mx::Shape s(probs.shape()); s.back() = at + plen; return s; }());
      at += plen;
      mx::array o = p.vbits == 16
                        ? mx::matmul(pi, sw_tile_k ? slice_kv(p.v[0]) : p.v[0])
                        : mx::quantized_matmul(pi, sw_tile_k ? slice_kv(p.v[0]) : p.v[0],
                                               sw_tile_k ? slice_kv(p.v[1]) : p.v[1],
                                               sw_tile_k ? slice_kv(p.v[2]) : p.v[2], false, gs, p.vbits,
                                               "affine");
      out = out ? mx::add(*out, o) : o;
    }
    return *out;
  };

  const auto spans = query_spans(L, qb);
  mx::array o = attend_rows(spans[0].first, spans[0].second);
  if (spans.size() > 1) {
    std::vector<mx::array> outs{o};
    for (size_t i = 1; i < spans.size(); ++i) {
      mx::eval(outs.back());
      outs.push_back(attend_rows(spans[i].first, spans[i].second));
    }
    o = mx::concatenate(outs, -2);
  }
  if (rep > 1) o = mx::reshape(o, {B, Hq, L, D});

  if (!dense_recent_ && !defer_compact && use_recent && (use_middle || SW > 0))
    compact_recent(std::max(H_compact, P));
  return o;
}

bool KVStore::truncate(int64_t new_n) {
  if (new_n == n_) return true;
  if (new_n < 0 || new_n > n_) return false;
  if (new_n == 0) {
    dense_recent_ = use_dense_recent();
    prefix_.len = 0;
    prefix_.start = 0;
    middle_.len = 0;
    middle_.start = (policy_.sliding_window > 0 ? 0 : policy_.prefix_tokens);
    recent_.len = 0;
    recent_.start = (!dense_recent_ && policy_.sliding_window == 0 && policy_.prefix_tokens > 0 ? policy_.prefix_tokens : 0);
    n_ = 0;
    indexed_pages_ = 0;
    indexed_cap_ = 0;
    indexed_to_ = 0;
    page_k_min_buf_.reset();
    page_k_max_buf_.reset();
    spill_.reset();
    return true;
  }
  const int64_t SW = policy_.sliding_window;
  const int64_t P = SW > 0 ? 0 : policy_.prefix_tokens;
  const bool defer_middle = policy_.sparse_paged && SW == 0 && recent_.kbits == 16 && recent_.vbits == 16;

  int64_t pre_len_new = prefix_.len;
  int64_t mid_len_new = middle_.len;
  int64_t rec_len_new = recent_.len;

  if (!prefix_.k.empty()) {
    const int64_t want = std::min<int64_t>(new_n, P);
    if (want < prefix_.start || want > prefix_.start + prefix_.len) return false;
    pre_len_new = want - prefix_.start;
  }
  if (!middle_.k.empty()) {
    if (defer_middle) {
      // In deferred sparse-paged mode, middle_ only holds aged pages < recent_.start.
      if (new_n < middle_.start + middle_.len) {
        const int64_t want = std::max<int64_t>(0, new_n - middle_.start);
        if (want > middle_.len) return false;
        mid_len_new = want;
      }
    } else {
      const int64_t want = std::max<int64_t>(0, new_n - P);
      if (middle_.start != P || want > middle_.len) return false;
      mid_len_new = want;
    }
  }
  if (!recent_.k.empty()) {
    if (dense_recent_) {
      if (new_n < recent_.start || new_n > recent_.start + recent_.len) return false;
      rec_len_new = new_n - recent_.start;
    } else if (SW == 0 && new_n <= P) {
      rec_len_new = 0;
      recent_.start = P;
    } else {
      if (new_n < recent_.start || new_n > recent_.start + recent_.len) return false;
      rec_len_new = new_n - recent_.start;
    }
  }

  prefix_.len = pre_len_new;
  middle_.len = mid_len_new;
  recent_.len = rec_len_new;
  n_ = new_n;

  if (spill_ && SW == 0) {
    const int64_t pg = policy_.page;
    const int64_t max_spill_pages = std::max<int64_t>(0, (new_n - P) / pg);
    if (max_spill_pages < spill_->spilled_pages) {
      if (spill_.use_count() > 1) {
        auto fresh = std::make_shared<ColdPageSpill>();
        if (max_spill_pages > 0) {
          std::vector<int64_t> keep_ids(static_cast<size_t>(max_spill_pages));
          for (int64_t i = 0; i < max_spill_pages; ++i) keep_ids[static_cast<size_t>(i)] = i;
          auto kv = spill_->fetch_pages(keep_ids);
          KVSeg tmp;
          tmp.k = std::move(kv.first);
          tmp.v = std::move(kv.second);
          tmp.len = max_spill_pages * pg;
          fresh->pg = pg;
          fresh->append_middle_pages(tmp, max_spill_pages);
        }
        spill_ = std::move(fresh);
      } else {
        spill_->truncate_pages(max_spill_pages);
      }
      if (middle_.k.empty()) middle_.start = P + max_spill_pages * pg;
    }
  }

  if (policy_.sparse_paged && SW == 0 && new_n < indexed_to_) {
    const int64_t pg = policy_.page;
    const int64_t keep_pages = new_n / pg;
    if (keep_pages < indexed_pages_) {
      indexed_pages_ = keep_pages;
    }
    indexed_to_ = indexed_pages_ * pg;
  }
  return true;
}

int64_t KVStore::nbytes() const {
  int64_t t = 0;
  for (const KVSeg* s : {&prefix_, &middle_, &recent_}) {
    for (const auto& a : s->k) t += a.nbytes();
    for (const auto& a : s->v) t += a.nbytes();
  }
  if (page_k_min_buf_) t += page_k_min_buf_->nbytes();
  if (page_k_max_buf_) t += page_k_max_buf_->nbytes();
  if (spill_) t += spill_->ram_bytes();
  return t;
}

int64_t KVStore::ssd_bytes() const {
  return spill_ ? spill_->disk_bytes() : 0;
}

void KVStore::append_state_arrays(std::vector<mx::array>& out) const {
  for (const KVSeg* s : {&prefix_, &middle_, &recent_}) {
    for (const auto& a : s->k) out.push_back(a);
    for (const auto& a : s->v) out.push_back(a);
  }
  if (page_k_min_buf_) out.push_back(*page_k_min_buf_);
  if (page_k_max_buf_) out.push_back(*page_k_max_buf_);
}

std::vector<std::pair<std::string, mx::array>> KVStore::save(const std::string& pfx) const {
  std::vector<std::pair<std::string, mx::array>> out;
  const char* names[3] = {"prefix", "middle", "recent"};
  const KVSeg* segs[3] = {&prefix_, &middle_, &recent_};
  for (int s = 0; s < 3; ++s) {
    const KVSeg& g = *segs[s];
    const std::string base = pfx + "." + names[s];
    if (s == 1 && spill_ && spill_->spilled_pages > 0) {
      // Materialize spilled cold pages + any in-RAM middle tail into the snapshot.
      const int64_t sp = spill_->spilled_pages;
      std::vector<int64_t> all_ids(static_cast<size_t>(sp));
      for (int64_t i = 0; i < sp; ++i) all_ids[static_cast<size_t>(i)] = i;
      auto kv = spill_->fetch_pages(all_ids);
      const int64_t sp_toks = sp * policy_.page;
      const int64_t total_len = sp_toks + g.len;
      out.emplace_back(base + ".meta",
                       mx::array({static_cast<int64_t>(policy_.prefix_tokens), static_cast<int64_t>(total_len)},
                                 mx::Shape{2}, mx::int64));
      for (size_t i = 0; i < kv.first.size(); ++i) {
        mx::array arr = (!g.k.empty() && g.len > 0)
                            ? mx::contiguous(mx::concatenate({kv.first[i], rows(g.k[i], 0, g.len)}, 2))
                            : mx::contiguous(kv.first[i]);
        out.emplace_back(base + ".k" + std::to_string(i), std::move(arr));
      }
      for (size_t i = 0; i < kv.second.size(); ++i) {
        mx::array arr = (!g.v.empty() && g.len > 0)
                            ? mx::contiguous(mx::concatenate({kv.second[i], rows(g.v[i], 0, g.len)}, 2))
                            : mx::contiguous(kv.second[i]);
        out.emplace_back(base + ".v" + std::to_string(i), std::move(arr));
      }
      continue;
    }
    if (g.k.empty()) continue;
    out.emplace_back(base + ".meta",
                     mx::array({static_cast<int64_t>(g.start), static_cast<int64_t>(g.len)},
                               mx::Shape{2}, mx::int64));
    for (size_t i = 0; i < g.k.size(); ++i)
      out.emplace_back(base + ".k" + std::to_string(i), mx::contiguous(rows(g.k[i], 0, g.len)));
    for (size_t i = 0; i < g.v.size(); ++i)
      out.emplace_back(base + ".v" + std::to_string(i), mx::contiguous(rows(g.v[i], 0, g.len)));
  }
  if (page_k_min_buf_ && page_k_max_buf_ && indexed_pages_ > 0) {
    out.emplace_back(pfx + ".page_k_min", mx::contiguous(rows(*page_k_min_buf_, 0, indexed_pages_)));
    out.emplace_back(pfx + ".page_k_max", mx::contiguous(rows(*page_k_max_buf_, 0, indexed_pages_)));
  }
  return out;
}

void KVStore::load(const std::string& pfx,
                   const std::vector<std::pair<std::string, mx::array>>& arrays, int64_t n_tokens) {
  auto get = [&](const std::string& name) -> const mx::array* {
    for (const auto& kv : arrays)
      if (kv.first == name) return &kv.second;
    return nullptr;
  };
  prefix_ = KVSeg{}; middle_ = KVSeg{}; recent_ = KVSeg{};
  page_k_min_buf_.reset();
  page_k_max_buf_.reset();
  indexed_pages_ = 0;
  indexed_cap_ = 0;
  indexed_to_ = 0;
  spill_.reset();
  prefix_.kbits = prefix_.vbits = policy_.prefix_bits;
  middle_.kbits = policy_.hist_k_bits;
  middle_.vbits = policy_.hist_v_bits;
  recent_.kbits = recent_.vbits = policy_.recent_bits;
  init_ = true;
  const char* names[3] = {"prefix", "middle", "recent"};
  KVSeg* segs[3] = {&prefix_, &middle_, &recent_};
  for (int s = 0; s < 3; ++s) {
    KVSeg& g = *segs[s];
    const std::string base = pfx + "." + names[s];
    const mx::array* meta = get(base + ".meta");
    if (!meta) continue;
    mx::array m = mx::astype(*meta, mx::int64);
    mx::eval(m);
    g.start = m.data<int64_t>()[0];
    g.len = m.data<int64_t>()[1];
    g.cap = ((g.len + kStep - 1) / kStep) * kStep;
    const int nk = (g.kbits == 16) ? 1 : 3;
    const int nv = (g.vbits == 16) ? 1 : 3;
    for (int i = 0; i < nk; ++i) {
      const mx::array* a = get(base + ".k" + std::to_string(i));
      if (!a) throw std::runtime_error("kv: snapshot missing " + base + ".k" + std::to_string(i));
      g.k.push_back(*a);
    }
    for (int i = 0; i < nv; ++i) {
      const mx::array* a = get(base + ".v" + std::to_string(i));
      if (!a) throw std::runtime_error("kv: snapshot missing " + base + ".v" + std::to_string(i));
      g.v.push_back(*a);
    }
    if (g.cap > g.len) {
      for (auto* buf : {&g.k, &g.v})
        for (auto& a : *buf) {
          mx::Shape sh(a.shape());
          sh[2] = static_cast<int>(g.cap - g.len);
          a = mx::concatenate({a, mx::zeros(sh, a.dtype())}, 2);
        }
    }
  }
  if (const mx::array* pmin = get(pfx + ".page_k_min")) {
    if (const mx::array* pmax = get(pfx + ".page_k_max")) {
      indexed_pages_ = pmin->shape(2);
      indexed_cap_ = indexed_pages_;
      indexed_to_ = indexed_pages_ * policy_.page;
      page_k_min_buf_ = *pmin;
      page_k_max_buf_ = *pmax;
    }
  }
  n_ = n_tokens;
  // A restored snapshot that already split prefix_ (or has recent_.start > 0 or n_ > P+W)
  // must NOT re-enter dense_recent_ mode, otherwise the next append calls split_dense_prefix()
  // and tries to append pos 0 into a non-empty prefix_ (throwing non-contiguous segment append).
  dense_recent_ = use_dense_recent() && prefix_.k.empty() && recent_.start == 0 &&
                  n_ <= policy_.prefix_tokens + policy_.recent_tokens;
  spill_cold_if_needed(false);
}

}  // namespace veystrix::engine::generic
