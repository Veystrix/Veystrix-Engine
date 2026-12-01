// Checkpoint tensor index for the generic runtime: supports both HuggingFace
// safetensors directories and GGUF v2/v3 single/split files, reading headers
// only (no payload at open).
//
// Used for (a) loading resident ("dense") tensors by name into MLX buffers with
// pread (and on-the-fly GGML dequantization for GGUF checkpoints), and (b)
// locating routed-expert rows (absolute file offset + per-expert row bytes) so
// the expert streamer can read single experts without loading the stacked tensor.
#pragma once

#include <cstdint>
#include <map>
#include <string>
#include <vector>

#include <mlx/mlx.h>

namespace veystrix::engine::generic {

namespace mx = mlx::core;

struct TensorInfo {
  std::string name;
  int shard = -1;            // index into StIndex::shards()
  int fd = -1;               // open read-only descriptor of the shard
  int nocache_fd = -1;       // F_NOCACHE descriptor for one-shot loads & 16 GB prefill
  std::string dtype;         // safetensors dtype ("BF16", "U32", ...) or GGML type ("Q4_K", "Q8_0", ...)
  std::vector<int64_t> shape;
  int64_t offset = 0;        // absolute file offset of the first byte
  int64_t nbytes = 0;
  bool is_gguf = false;
  uint32_t ggml_type = 0;    // GgmlType enum value when is_gguf == true
};

mx::Dtype dtype_from_st(const std::string& st);

class StIndex {
 public:
  explicit StIndex(const std::string& dir_or_file);
  ~StIndex();
  StIndex(const StIndex&) = delete;
  StIndex& operator=(const StIndex&) = delete;

  const TensorInfo* find(const std::string& name) const;
  const TensorInfo& at(const std::string& name) const;
  bool has(const std::string& name) const;
  bool is_gguf() const { return is_gguf_; }
  const std::string& gguf_arch() const { return gguf_arch_; }
  const std::map<std::string, TensorInfo>& all() const { return tensors_; }
  const std::vector<std::string>& shards() const { return shard_paths_; }

  // Attach an auxiliary safetensors file (e.g. DSpark mtp.safetensors sidecar for GGUF).
  void attach_safetensors_file(const std::string& path);

  // Read a whole tensor into a fresh MLX buffer (pread + GGML dequant if GGUF).
  mx::array load(const std::string& name) const;

  // Return the F_NOCACHE descriptor for a shard (falling back to the regular fd)
  // for one-shot resident loads so macOS does not duplicate weights in page cache.
  int load_fd(int shard, int fallback_fd) const;

  // Release one-shot F_NOCACHE load descriptors once resident loading finishes.
  void close_load_fds();

  // Bytes loaded so far through load() (resident dense accounting).
  int64_t loaded_bytes() const { return loaded_bytes_; }

 private:
  void init_safetensors(const std::string& dir, const std::vector<std::string>& files);
  void init_gguf(const std::string& path);
  void register_inkling2_gguf_aliases();
  bool has_virtual_gguf(const std::string& name) const;
  mx::array load_virtual_gguf(const std::string& name) const;
  mx::array load_raw_tensor(const TensorInfo& t) const;

  std::map<std::string, TensorInfo> tensors_;
  std::vector<std::string> shard_paths_;
  std::vector<int> fds_;
  std::vector<int> nocache_fds_;
  bool is_gguf_ = false;
  std::string gguf_arch_;
  mutable int64_t loaded_bytes_ = 0;
};

// pread the whole range [off, off+len) into dst (retrying short reads).
void pread_full(int fd, void* dst, int64_t len, int64_t off);

}  // namespace veystrix::engine::generic
