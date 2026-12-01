#include "gpt2/kv_cache.hpp"

#include "gpt2/config.hpp"

#include <stdexcept>

namespace gpt2 {

std::int64_t KVCacheLayout::elements_per_buffer() const {
  return Shape({num_layers, batch_size, num_local_heads, max_seq_len, head_dim}).numel();
}

std::size_t KVCacheLayout::bytes_per_buffer() const {
  return static_cast<std::size_t>(elements_per_buffer()) * sizeof(float);
}

std::size_t KVCacheLayout::offset(int layer, int batch, int head, int token, int dim) const {
  if (layer < 0 || layer >= num_layers || batch < 0 || batch >= batch_size || head < 0 ||
      head >= num_local_heads || token < 0 || token >= max_seq_len || dim < 0 ||
      dim >= head_dim) {
    throw std::out_of_range("KV cache index out of range");
  }

  std::int64_t index = layer;
  index = index * batch_size + batch;
  index = index * num_local_heads + head;
  index = index * max_seq_len + token;
  index = index * head_dim + dim;
  return static_cast<std::size_t>(index);
}

KVCache::KVCache(const ModelConfig& config, int tensor_parallel_size, int batch_size) {
  if (batch_size < 1) {
    throw std::invalid_argument("batch_size must be >= 1");
  }
  config.validate(tensor_parallel_size);
  layout_.num_layers = config.num_layers;
  layout_.batch_size = batch_size;
  layout_.num_local_heads = config.local_num_heads(tensor_parallel_size);
  layout_.max_seq_len = config.max_seq_len;
  layout_.head_dim = config.head_dim;
}

void KVCache::allocate() {
  if (allocated_) {
    throw std::runtime_error("KVCache is already allocated");
  }
  const Shape shape{layout_.num_layers, layout_.batch_size, layout_.num_local_heads,
                    layout_.max_seq_len, layout_.head_dim};
  k_ = Tensor(shape, DType::FP32, Device::CUDA);
  v_ = Tensor(shape, DType::FP32, Device::CUDA);
  k_.zero();
  v_.zero();
  tokens_cached_ = 0;
  allocated_ = true;
}

void KVCache::reset() {
  tokens_cached_ = 0;
  if (!allocated_) {
    return;
  }
  k_.zero();
  v_.zero();
}

}  // namespace gpt2
