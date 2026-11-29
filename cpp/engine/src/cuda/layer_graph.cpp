#include "cuda/layer_graph.hpp"
#include "cuda/cuda_context.hpp"

namespace veystrix::engine::cuda {

LayerGraphRunner::~LayerGraphRunner() {
  shutdown();
}

void LayerGraphRunner::init(int num_layers, size_t scratch_bytes_per_layer, int device_id) {
  shutdown();
  device_id_ = device_id;
  layers_ = std::vector<LayerSlot>(static_cast<size_t>(num_layers));

  if (scratch_bytes_per_layer > 0) {
    VX_CUDA_CHECK(cudaSetDevice(device_id_));
    for (int i = 0; i < num_layers; ++i) {
      VX_CUDA_CHECK(cudaMalloc(&layers_[i].d_scratch, scratch_bytes_per_layer));
      layers_[i].scratch_bytes = scratch_bytes_per_layer;
    }
  }
  initialized_ = true;
}

void LayerGraphRunner::shutdown() {
  if (!initialized_) return;
  cudaSetDevice(device_id_);
  for (auto& l : layers_) {
    if (l.exec) cudaGraphExecDestroy(l.exec);
    if (l.graph) cudaGraphDestroy(l.graph);
    if (l.d_scratch) cudaFree(l.d_scratch);
  }
  layers_.clear();
  initialized_ = false;
}

void* LayerGraphRunner::fixed_scratch(int layer) const {
  if (layer < 0 || layer >= static_cast<int>(layers_.size())) return nullptr;
  return layers_[static_cast<size_t>(layer)].d_scratch;
}

bool LayerGraphRunner::is_captured(int layer) const {
  if (layer < 0 || layer >= static_cast<int>(layers_.size())) return false;
  return layers_[static_cast<size_t>(layer)].captured;
}

void LayerGraphRunner::capture_layer(int layer, cudaStream_t stream,
                                     const std::function<void()>& fn) {
  if (layer < 0 || layer >= static_cast<int>(layers_.size())) return;
  auto& slot = layers_[static_cast<size_t>(layer)];
  if (slot.captured) return;

  VX_CUDA_CHECK(cudaSetDevice(device_id_));
  VX_CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
  fn();
  VX_CUDA_CHECK(cudaStreamEndCapture(stream, &slot.graph));
  VX_CUDA_CHECK(cudaGraphInstantiate(&slot.exec, slot.graph, nullptr, nullptr, 0));
  slot.captured = true;
}

void LayerGraphRunner::launch_layer(int layer, cudaStream_t stream,
                                    const std::function<void()>& fallback_fn) {
  if (layer >= 0 && layer < static_cast<int>(layers_.size()) &&
      layers_[static_cast<size_t>(layer)].captured) {
    VX_CUDA_CHECK(cudaGraphLaunch(layers_[static_cast<size_t>(layer)].exec, stream));
  } else {
    fallback_fn();
  }
}

void LayerGraphRunner::ring_doorbell(int layer) {
  if (layer < 0 || layer >= static_cast<int>(layers_.size())) return;
  layers_[static_cast<size_t>(layer)].doorbell.fetch_add(1, std::memory_order_release);
}

uint64_t LayerGraphRunner::doorbell_seq(int layer) const {
  if (layer < 0 || layer >= static_cast<int>(layers_.size())) return 0;
  return layers_[static_cast<size_t>(layer)].doorbell.load(std::memory_order_acquire);
}

}  // namespace veystrix::engine::cuda
