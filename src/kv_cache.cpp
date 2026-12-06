#include "gpt2/kv_cache.hpp"

#include "gpt2/checked_arith.hpp"
#include "gpt2/config.hpp"

#include <stdexcept>
#include <string>

namespace gpt2 {
namespace {

std::int64_t layer_elements(const KVCacheLayout& layout) {
  return checked_mul(checked_mul(layout.batch_size, layout.num_local_heads),
                     checked_mul(layout.max_seq_len, layout.head_dim));
}

}  // namespace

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

void KVCache::allocate() { allocate(Device::CUDA); }

void KVCache::allocate(Device device) {
  if (allocated_) {
    throw std::runtime_error("KVCache is already allocated");
  }
  const Shape shape{layout_.num_layers, layout_.batch_size, layout_.num_local_heads,
                    layout_.max_seq_len, layout_.head_dim};
  Tensor keys(shape, DType::FP32, device);
  Tensor values(shape, DType::FP32, device);
  keys.zero();
  values.zero();
  k_ = std::move(keys);
  v_ = std::move(values);
  tokens_cached_ = 0;
  allocated_ = true;
}

void KVCache::reset() {
  if (allocated_) {
    k_.zero();
    v_.zero();
  }
  tokens_cached_ = 0;
}

void KVCache::invalidate() noexcept { tokens_cached_ = -1; }

void KVCache::commit(int length) {
  if (!allocated_ || tokens_cached_ < 0) {
    throw std::logic_error("KV cache cannot commit");
  }
  if (length < tokens_cached_ || length > layout_.max_seq_len) {
    throw std::out_of_range("KV cache length is out of range");
  }
  tokens_cached_ = length;
}

void KVCache::require_compatible(const ModelConfig& config, Device device, int batch) const {
  if (!allocated_ || k_.data() == nullptr || v_.data() == nullptr) {
    throw std::invalid_argument("KV cache is not allocated");
  }
  if (tokens_cached_ < 0) {
    throw std::invalid_argument("KV cache was invalidated; call reset()");
  }
  if (layout_.num_layers != config.num_layers || layout_.head_dim != config.head_dim ||
      layout_.max_seq_len != config.max_seq_len ||
      layout_.num_local_heads != config.num_heads) {
    throw std::invalid_argument("KV cache does not match the model");
  }
  if (batch != layout_.batch_size) {
    throw std::invalid_argument("KV cache batch does not match the input");
  }
  if (k_.device() != device || v_.device() != device) {
    throw std::invalid_argument("KV cache is on the wrong device");
  }
}

float* KVCache::layer_pointer(Tensor& tensor, int layer) const {
  if (!allocated_ || tensor.data() == nullptr) {
    throw std::invalid_argument("KV cache is not allocated");
  }
  if (layer < 0 || layer >= layout_.num_layers) {
    throw std::out_of_range("KV cache layer is out of range");
  }
  const std::int64_t elements = layer_elements(layout_);
  return static_cast<float*>(tensor.data()) + static_cast<std::int64_t>(layer) * elements;
}

float* KVCache::k_layer(int layer) { return layer_pointer(k_, layer); }

const float* KVCache::k_layer(int layer) const {
  return layer_pointer(const_cast<Tensor&>(k_), layer);
}

float* KVCache::v_layer(int layer) { return layer_pointer(v_, layer); }

const float* KVCache::v_layer(int layer) const {
  return layer_pointer(const_cast<Tensor&>(v_), layer);
}

}  // namespace gpt2
