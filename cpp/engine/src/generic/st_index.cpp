#include "generic/st_index.hpp"

#include "fd_hints.hpp"
#include "generic/gguf_dequant.hpp"
#include "generic/json_lite.hpp"

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <stdexcept>

namespace veystrix::engine::generic {

namespace {

bool parse_layer_suffix(const std::string& name, int& layer_out, std::string& suffix_out) {
  static constexpr const char* kPfx = "model.layers.";
  static constexpr size_t kPfxLen = 13;
  if (name.compare(0, kPfxLen, kPfx) != 0) return false;
  const size_t dot = name.find('.', kPfxLen);
  if (dot == std::string::npos || dot == kPfxLen) return false;
  int l = 0;
  for (size_t i = kPfxLen; i < dot; ++i) {
    if (name[i] < '0' || name[i] > '9') return false;
    l = l * 10 + (name[i] - '0');
  }
  layer_out = l;
  suffix_out = name.substr(dot + 1);
  return true;
}

}  // namespace

mx::Dtype dtype_from_st(const std::string& st) {
  if (st == "BF16") return mx::bfloat16;
  if (st == "F16") return mx::float16;
  if (st == "F32") return mx::float32;
  if (st == "U32") return mx::uint32;
  if (st == "I32") return mx::int32;
  if (st == "U8") return mx::uint8;
  if (st == "I8") return mx::int8;
  if (st == "U16") return mx::uint16;
  if (st == "I16") return mx::int16;
  if (st == "I64") return mx::int64;
  if (st == "U64") return mx::uint64;
  if (st == "BOOL") return mx::bool_;
  throw std::runtime_error("safetensors: unsupported dtype " + st);
}

void pread_full(int fd, void* dst, int64_t len, int64_t off) {
  auto* p = static_cast<uint8_t*>(dst);
  while (len > 0) {
    ssize_t got = ::pread(fd, p, static_cast<size_t>(len), static_cast<off_t>(off));
    if (got < 0) {
      if (errno == EINTR) continue;
      throw std::runtime_error(std::string("pread failed: ") + std::strerror(errno));
    }
    if (got == 0) throw std::runtime_error("pread: unexpected end of file");
    p += got;
    len -= got;
    off += got;
  }
}

StIndex::StIndex(const std::string& dir_or_file) {
  namespace fs = std::filesystem;
  std::error_code ec;
  fs::path p(dir_or_file);
  if (fs::is_regular_file(p, ec)) {
    if (GgufIndex::is_gguf_path(dir_or_file)) {
      init_gguf(dir_or_file);
      return;
    }
    throw std::runtime_error("generic: unsupported checkpoint file " + dir_or_file);
  }
  std::vector<std::string> st_files;
  bool has_primary_st = false;
  if (fs::is_directory(p, ec)) {
    for (const auto& e : fs::directory_iterator(p)) {
      if (!e.is_regular_file() && !e.is_symlink()) continue;
      const std::string n = e.path().filename().string();
      if (n.size() > 12 && n.compare(n.size() - 12, 12, ".safetensors") == 0 && n[0] != '.') {
        st_files.push_back(e.path().string());
        if (n != "mtp.safetensors") has_primary_st = true;
      }
    }
  }
  std::sort(st_files.begin(), st_files.end());
  if (has_primary_st) {
    init_safetensors(dir_or_file, st_files);
    return;
  }
  if (GgufIndex::is_gguf_path(dir_or_file)) {
    init_gguf(dir_or_file);
    return;
  }
  if (!st_files.empty()) {
    init_safetensors(dir_or_file, st_files);
    return;
  }
  throw std::runtime_error("generic: no *.safetensors or *.gguf in " + dir_or_file);
}

void StIndex::attach_safetensors_file(const std::string& path) {
  if (path.empty()) return;
  namespace fs = std::filesystem;
  std::error_code ec;
  fs::path p(path);
  if (fs::is_directory(p, ec)) p /= "mtp.safetensors";
  if (!fs::is_regular_file(p, ec)) return;
  const std::string resolved = fs::weakly_canonical(p, ec).string();
  const std::string final_path = resolved.empty() ? p.string() : resolved;
  for (const auto& existing : shard_paths_) {
    if (existing == final_path || existing == p.string()) return;
  }
  init_safetensors("", {final_path});
}

void StIndex::init_safetensors(const std::string& /*dir*/, const std::vector<std::string>& files) {
  for (const std::string& path : files) {
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) throw std::runtime_error("generic: cannot open " + path);
    apply_shard_read_hints(fd);
    int nfd = ::open(path.c_str(), O_RDONLY);
    if (nfd >= 0) {
#ifdef F_NOCACHE
      (void)::fcntl(nfd, F_NOCACHE, 1);
#endif
#ifdef F_RDAHEAD
      (void)::fcntl(nfd, F_RDAHEAD, 0);
#endif
    }
    const int shard = static_cast<int>(shard_paths_.size());
    shard_paths_.push_back(path);
    fds_.push_back(fd);
    nocache_fds_.push_back(nfd);
    const int hfd = nfd >= 0 ? nfd : fd;
    uint64_t hlen = 0;
    pread_full(hfd, &hlen, 8, 0);
    if (hlen == 0 || hlen > (512ull << 20)) throw std::runtime_error("generic: bad header in " + path);
    std::string header(static_cast<size_t>(hlen), '\0');
    pread_full(hfd, header.data(), static_cast<int64_t>(hlen), 8);
    Json h = Json::parse(header);
    const int64_t base = 8 + static_cast<int64_t>(hlen);
    for (const auto& kv : h.obj("safetensors header")) {
      if (kv.first == "__metadata__") continue;
      TensorInfo ti;
      ti.name = kv.first;
      ti.shard = shard;
      ti.fd = fd;
      ti.nocache_fd = nfd >= 0 ? nfd : fd;
      ti.dtype = kv.second.at("dtype").str("dtype");
      for (const Json& d : kv.second.at("shape").arr("shape")) ti.shape.push_back(d.i64("dim"));
      const auto& offs = kv.second.at("data_offsets").arr("data_offsets");
      ti.offset = base + offs.at(0).i64("offset");
      ti.nbytes = offs.at(1).i64("offset") - offs.at(0).i64("offset");
      tensors_[ti.name] = std::move(ti);
    }
  }
}

void StIndex::init_gguf(const std::string& path) {
  is_gguf_ = true;
  GgufIndex gguf(path);
  gguf_arch_ = gguf.architecture();
  for (const std::string& sp : gguf.shards()) {
    int fd = ::open(sp.c_str(), O_RDONLY);
    if (fd < 0) throw std::runtime_error("generic: cannot open gguf shard " + sp);
    apply_shard_read_hints(fd);
    int nfd = ::open(sp.c_str(), O_RDONLY);
    if (nfd >= 0) {
#ifdef F_NOCACHE
      (void)::fcntl(nfd, F_NOCACHE, 1);
#endif
#ifdef F_RDAHEAD
      (void)::fcntl(nfd, F_RDAHEAD, 0);
#endif
    }
    shard_paths_.push_back(sp);
    fds_.push_back(fd);
    nocache_fds_.push_back(nfd);
  }
  for (const auto& e : gguf.tensors()) {
    TensorInfo ti;
    ti.name = e.name;
    ti.shard = e.shard_idx;
    ti.fd = fds_[static_cast<size_t>(e.shard_idx)];
    ti.nocache_fd = nocache_fds_[static_cast<size_t>(e.shard_idx)] >= 0
                        ? nocache_fds_[static_cast<size_t>(e.shard_idx)]
                        : ti.fd;
    ti.dtype = ggml_type_name(e.type);
    ti.shape = e.shape;
    ti.offset = static_cast<int64_t>(e.file_offset);
    ti.nbytes = static_cast<int64_t>(e.nbytes);
    ti.is_gguf = true;
    ti.ggml_type = static_cast<uint32_t>(e.type);
    tensors_[ti.name] = std::move(ti);
  }
  if (gguf_arch_ == "inkling2_loop" || gguf_arch_ == "inkling2") {
    register_inkling2_gguf_aliases();
    // Auto-attach optional DSpark sidecar (VEYSTRIX_INKLING_DSPARK_PATH or sibling mtp.safetensors).
    if (const char* env_p = std::getenv("VEYSTRIX_INKLING_DSPARK_PATH"); env_p && *env_p) {
      attach_safetensors_file(env_p);
    }
    namespace fs = std::filesystem;
    std::error_code ec;
    fs::path base(path);
    fs::path dir = fs::is_directory(base, ec) ? base : base.parent_path();
    if (!dir.empty()) {
      attach_safetensors_file((dir / "mtp.safetensors").string());
    }
  }
}

void StIndex::register_inkling2_gguf_aliases() {
  auto add_alias = [&](const std::string& logical, const std::string& raw) {
    auto it = tensors_.find(raw);
    if (it == tensors_.end() || tensors_.count(logical) > 0) return;
    TensorInfo copy = it->second;
    copy.name = logical;
    tensors_[logical] = std::move(copy);
  };

  add_alias("model.embed.weight", "token_embd.weight");
  add_alias("model.embed_norm.weight", "token_embd_norm.weight");
  add_alias("model.norm.weight", "output_norm.weight");
  add_alias("model.final_input.query", "output_res_query.weight");
  add_alias("lm_head.weight", "output.weight");
  add_alias("model.lm_head.weight", "output.weight");

  // Discover all block indices present in blk.{L}.*
  int max_layer = -1;
  for (const auto& kv : tensors_) {
    if (kv.first.compare(0, 4, "blk.") != 0) continue;
    const size_t dot = kv.first.find('.', 4);
    if (dot == std::string::npos) continue;
    int l = std::atoi(kv.first.substr(4, dot - 4).c_str());
    if (l > max_layer) max_layer = l;
  }

  for (int l = 0; l <= max_layer; ++l) {
    const std::string bp = "blk." + std::to_string(l) + ".";
    const std::string lp = "model.layers." + std::to_string(l) + ".";
    const bool is_full = tensors_.count(bp + "attn_q_inp_norm.weight") > 0;

    add_alias(lp + "attn_norm.weight", bp + "attn_norm.weight");
    add_alias(lp + "q_input_norm.weight", bp + "attn_q_inp_norm.weight");
    add_alias(lp + "k_input_norm.weight", bp + "attn_k_inp_norm.weight");
    add_alias(lp + "v_input_norm.weight", bp + "attn_v_inp_norm.weight");
    add_alias(lp + "mlp_norm.weight", bp + "ffn_norm.weight");
    add_alias(lp + "attn_input.query", bp + "attn_res_query.weight");
    add_alias(lp + "mlp_input.query", bp + "ffn_res_query.weight");
    add_alias(lp + "attn_conv", bp + "attn_post_conv.weight");
    add_alias(lp + "mlp_conv", bp + "ffn_post_conv.weight");
    add_alias(lp + "loop_message.query", bp + "loop_msg_query.weight");

    add_alias(lp + "attn.o_proj.weight", bp + "attn_output.weight");
    add_alias(lp + "attn.q_scale", bp + "attn_q_clip.weight");
    add_alias(lp + "attn.r_scale", bp + "attn_rel_clip.weight");
    if (!is_full) {
      add_alias(lp + "attn.k_conv", bp + "attn_k_conv.weight");
      add_alias(lp + "attn.v_conv", bp + "attn_v_conv.weight");
    }

    add_alias(lp + "mlp.router_weight", bp + "ffn_gate_inp.weight");
    add_alias(lp + "mlp.router_bias", bp + "exp_probs_b.bias");
    add_alias(lp + "mlp.experts.w13.weight", bp + "ffn_gate_up_exps.weight");
    add_alias(lp + "mlp.experts.w13.global_scale", bp + "ffn_gate_up_exps.scale");
    add_alias(lp + "mlp.experts.w2.weight", bp + "ffn_down_exps.weight");
    add_alias(lp + "mlp.experts.w2.global_scale", bp + "ffn_down_exps.scale");
  }
}

bool StIndex::has_virtual_gguf(const std::string& name) const {
  if (!is_gguf_) return false;
  int l = -1;
  std::string suf;
  if (!parse_layer_suffix(name, l, suf)) return false;
  const std::string bp = "blk." + std::to_string(l) + ".";
  if (suf == "attn.in_proj.weight") {
    return tensors_.count(bp + "attn_q.weight") && tensors_.count(bp + "attn_k.weight") &&
           tensors_.count(bp + "attn_v.weight") && tensors_.count(bp + "attn_rel.weight") &&
           tensors_.count(bp + "attn_gate.weight") && tensors_.count(bp + "attn_sink_proj.weight");
  }
  if (suf == "attn.q_proj.weight") {
    return tensors_.count(bp + "attn_q.weight") && tensors_.count(bp + "attn_rel.weight") &&
           tensors_.count(bp + "attn_gate.weight") && tensors_.count(bp + "attn_sink_proj.weight");
  }
  if (suf == "attn.k_proj.weight") {
    return tensors_.count(bp + "attn_k.weight") && tensors_.count(bp + "attn_k_conv_proj.weight");
  }
  if (suf == "attn.v_proj.weight") {
    return tensors_.count(bp + "attn_v.weight") && tensors_.count(bp + "attn_v_conv_proj.weight");
  }
  if (suf == "attn.rel_proj") {
    return tensors_.count(bp + "attn_rel_bias.weight") > 0;
  }
  if (suf == "attn.k_static") {
    return tensors_.count(bp + "attn_k_conv.weight") > 0;
  }
  if (suf == "attn.v_static") {
    return tensors_.count(bp + "attn_v_conv.weight") > 0;
  }
  if (suf == "loop_down") {
    return tensors_.count(bp + "loop_q_ctrl_down.weight") &&
           tensors_.count(bp + "loop_k_ctrl_down.weight") &&
           tensors_.count(bp + "loop_v_ctrl_down.weight") &&
           tensors_.count(bp + "loop_ffn_ctrl_down.weight");
  }
  if (suf == "loop_gain_forget") {
    return tensors_.count(bp + "loop_q_ctrl_gain.weight") &&
           tensors_.count(bp + "loop_q_ctrl_forget.weight") &&
           tensors_.count(bp + "loop_ffn_ctrl_gain.weight") &&
           tensors_.count(bp + "loop_ffn_ctrl_forget.weight");
  }
  return false;
}

bool StIndex::has(const std::string& name) const {
  return find(name) != nullptr || has_virtual_gguf(name);
}

void StIndex::close_load_fds() {
  for (int& fd : nocache_fds_) {
    if (fd >= 0) {
      ::close(fd);
      fd = -1;
    }
  }
}

int StIndex::load_fd(int shard, int fallback_fd) const {
  if (shard >= 0 && static_cast<size_t>(shard) < nocache_fds_.size() &&
      nocache_fds_[static_cast<size_t>(shard)] >= 0) {
    return nocache_fds_[static_cast<size_t>(shard)];
  }
  return fallback_fd;
}

StIndex::~StIndex() {
  close_load_fds();
  for (int fd : fds_) ::close(fd);
}

const TensorInfo* StIndex::find(const std::string& name) const {
  auto it = tensors_.find(name);
  return it == tensors_.end() ? nullptr : &it->second;
}

const TensorInfo& StIndex::at(const std::string& name) const {
  const TensorInfo* t = find(name);
  if (!t) throw std::runtime_error("generic: tensor not in checkpoint: " + name);
  return *t;
}

mx::array StIndex::load_raw_tensor(const TensorInfo& t) const {
  mx::Shape shape;
  int64_t count = 1;
  for (int64_t d : t.shape) {
    shape.push_back(static_cast<int>(d));
    count *= d;
  }
  if (!t.is_gguf) {
    const mx::Dtype dt = dtype_from_st(t.dtype);
    if (count * static_cast<int64_t>(mx::size_of(dt)) != t.nbytes)
      throw std::runtime_error("generic: size mismatch for " + t.name);
    mx::allocator::Buffer b = mx::allocator::malloc(static_cast<size_t>(t.nbytes ? t.nbytes : 1));
    try {
      pread_full(load_fd(t.shard, t.fd), b.raw_ptr(), t.nbytes, t.offset);
    } catch (...) {
      mx::allocator::free(b);
      throw;
    }
    loaded_bytes_ += t.nbytes;
    return mx::array(b, std::move(shape), dt);
  }

  // GGUF tensor: read raw GGML bytes and dequantize into BF16 (weights) or F32 (F32 tensors).
  const auto gt = static_cast<GgmlType>(t.ggml_type);
  if (gt == GgmlType::F32) {
    const int64_t bytes = count * 4;
    if (bytes != t.nbytes) throw std::runtime_error("generic: gguf F32 size mismatch for " + t.name);
    mx::allocator::Buffer b = mx::allocator::malloc(static_cast<size_t>(bytes ? bytes : 1));
    try {
      pread_full(load_fd(t.shard, t.fd), b.raw_ptr(), bytes, t.offset);
    } catch (...) {
      mx::allocator::free(b);
      throw;
    }
    loaded_bytes_ += bytes;
    return mx::array(b, std::move(shape), mx::float32);
  }
  if (gt == GgmlType::BF16) {
    const int64_t bytes = count * 2;
    if (bytes != t.nbytes) throw std::runtime_error("generic: gguf BF16 size mismatch for " + t.name);
    mx::allocator::Buffer b = mx::allocator::malloc(static_cast<size_t>(bytes ? bytes : 1));
    try {
      pread_full(load_fd(t.shard, t.fd), b.raw_ptr(), bytes, t.offset);
    } catch (...) {
      mx::allocator::free(b);
      throw;
    }
    loaded_bytes_ += bytes;
    return mx::array(b, std::move(shape), mx::bfloat16);
  }

  // Quantized or F16 GGUF tensor -> dequantize into contiguous BF16 MLX buffer.
  std::vector<uint8_t> raw(static_cast<size_t>(t.nbytes));
  pread_full(load_fd(t.shard, t.fd), raw.data(), t.nbytes, t.offset);
  const int64_t ne0 = t.shape.empty() ? 0 : t.shape.back();
  const int64_t nrows = ne0 > 0 ? (count / ne0) : 0;
  const int64_t out_bytes = count * 2;
  mx::allocator::Buffer b = mx::allocator::malloc(static_cast<size_t>(out_bytes ? out_bytes : 1));
  try {
    dequantize_rows_bf16(gt, raw.data(), static_cast<uint16_t*>(b.raw_ptr()), nrows, ne0);
  } catch (...) {
    mx::allocator::free(b);
    throw;
  }
  loaded_bytes_ += out_bytes;
  return mx::array(b, std::move(shape), mx::bfloat16);
}

mx::array StIndex::load_virtual_gguf(const std::string& name) const {
  int l = -1;
  std::string suf;
  if (!parse_layer_suffix(name, l, suf)) {
    throw std::runtime_error("generic: tensor not in checkpoint: " + name);
  }
  const std::string bp = "blk." + std::to_string(l) + ".";
  auto ld = [&](const std::string& raw_name) { return load_raw_tensor(at(raw_name)); };

  if (suf == "attn.in_proj.weight") {
    // Official Inkling 2 in_proj order: [Q, K, V, R, Gate, Sink] along axis 0.
    return mx::contiguous(mx::concatenate(
        {ld(bp + "attn_q.weight"), ld(bp + "attn_k.weight"), ld(bp + "attn_v.weight"),
         ld(bp + "attn_rel.weight"), ld(bp + "attn_gate.weight"), ld(bp + "attn_sink_proj.weight")},
        0));
  }
  if (suf == "attn.q_proj.weight") {
    // Official Inkling 2 full-layer q_proj order: [Q, R, Gate, Sink] along axis 0.
    return mx::contiguous(mx::concatenate(
        {ld(bp + "attn_q.weight"), ld(bp + "attn_rel.weight"), ld(bp + "attn_gate.weight"),
         ld(bp + "attn_sink_proj.weight")},
        0));
  }
  if (suf == "attn.k_proj.weight") {
    return mx::contiguous(mx::concatenate({ld(bp + "attn_k.weight"), ld(bp + "attn_k_conv_proj.weight")}, 0));
  }
  if (suf == "attn.v_proj.weight") {
    return mx::contiguous(mx::concatenate({ld(bp + "attn_v.weight"), ld(bp + "attn_v_conv_proj.weight")}, 0));
  }
  if (suf == "attn.rel_proj") {
    // GGUF stores attn_rel_bias transposed as [rel_extent, d_rel]; transpose back to [d_rel, rel_extent].
    return mx::contiguous(mx::transpose(ld(bp + "attn_rel_bias.weight")));
  }
  if (suf == "attn.k_static" || suf == "attn.v_static") {
    // GGUF converted full-layer static_weight [W, dk] via flip(0).T -> [dk, W].
    // Invert: transpose to [W, dk] and reverse axis 0 so lag 0 is index 0.
    const std::string raw = (suf == "attn.k_static") ? (bp + "attn_k_conv.weight") : (bp + "attn_v_conv.weight");
    mx::array wt = mx::transpose(ld(raw));  // [W, dk]
    const int W = wt.shape(0);
    std::vector<int32_t> rev(static_cast<size_t>(W));
    for (int i = 0; i < W; ++i) rev[static_cast<size_t>(i)] = W - 1 - i;
    return mx::contiguous(mx::take(wt, mx::array(rev.data(), mx::Shape{W}, mx::int32), 0));
  }
  if (suf == "loop_down") {
    // GGUF stores blk.{L}.loop_{q,k,v,ffn}_ctrl_down.weight as [rank, 2*H] (GGML [2*H, rank]).
    // Veystrix expects [4, 2, H, rank] with [0]=x_rms weight, [1]=msg_rms weight.
    static const char* const ctrls[4] = {"q", "k", "v", "ffn"};
    std::vector<mx::array> parts;
    parts.reserve(4);
    for (const char* c : ctrls) {
      mx::array w = mx::transpose(ld(bp + "loop_" + c + "_ctrl_down.weight"));  // [2*H, R]
      const int h2 = w.shape(0), r = w.shape(1);
      parts.push_back(mx::reshape(mx::contiguous(w), {2, h2 / 2, r}));
    }
    return mx::contiguous(mx::stack(parts, 0));  // [4, 2, H, R]
  }
  if (suf == "loop_gain_forget") {
    // GGUF stores blk.{L}.loop_{q,k,v,ffn}_ctrl_{gain,forget}.weight as [H, rank].
    // Veystrix expects [4, rank, 2*H] with [..., 0:H]=gain, [..., H:2*H]=forget.
    static const char* const ctrls[4] = {"q", "k", "v", "ffn"};
    std::vector<mx::array> parts;
    parts.reserve(4);
    for (const char* c : ctrls) {
      mx::array wg = mx::transpose(ld(bp + "loop_" + c + "_ctrl_gain.weight"));    // [R, H]
      mx::array wf = mx::transpose(ld(bp + "loop_" + c + "_ctrl_forget.weight"));  // [R, H]
      parts.push_back(mx::concatenate({wg, wf}, 1));                                // [R, 2*H]
    }
    return mx::contiguous(mx::stack(parts, 0));  // [4, R, 2*H]
  }
  throw std::runtime_error("generic: tensor not in checkpoint: " + name);
}

mx::array StIndex::load(const std::string& name) const {
  if (const TensorInfo* t = find(name)) {
    return load_raw_tensor(*t);
  }
  if (has_virtual_gguf(name)) {
    return load_virtual_gguf(name);
  }
  throw std::runtime_error("generic: tensor not in checkpoint: " + name);
}

}  // namespace veystrix::engine::generic
