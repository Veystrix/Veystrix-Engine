#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <vector>

#include <cuda_runtime.h>

namespace veystrix::engine::cuda {

// Fixed-address per-layer scratch buffers + CUDA Graph capture/launch + host-device doorbell.
// Allows overlapping layer N's CPU cold expert execution with layer N-1's GPU execution.
class LayerGraphRunner {
 public:
  LayerGraphRunner() = default;
  ~LayerGraphRunner();

  LayerGraphRunner(const LayerGraphRunner&) = delete;
  LayerGraphRunner& operator=(const LayerGraphRunner&) = delete;

  void init(int num_layers, size_t scratch_bytes_per_layer, int device_id);
  void shutdown();

  void* fixed_scratch(int layer) const;
  bool is_captured(int layer) const;

  // Capture a layer's GPU kernel sequence into a CUDA Graph using fixed scratch addresses.
  void capture_layer(int layer, cudaStream_t stream, const std::function<void()>& fn);

  // Launch captured graph (or fallback to fn if not captured).
  void launch_layer(int layer, cudaStream_t stream, const std::function<void()>& fallback_fn);

  // Host-device doorbell: GPU signals `doorbell_flag` via cudaLaunchHostFunc / event
  // so CPU worker pool can start layer N cold experts while layer N-1 finishes.
  void ring_doorbell(int layer);
  uint64_t doorbell_seq(int layer) const;

 private:
  struct LayerSlot {
    void* d_scratch = nullptr;
    size_t scratch_bytes = 0;
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    bool captured = false;
    std::atomic<uint64_t> doorbell{0};
  };

  int device_id_ = 0;
  bool initialized_ = false;
  std::vector<LayerSlot> layers_;
};

}  // namespace veystrix::engine::cuda
