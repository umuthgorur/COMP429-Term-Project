#include "gpt2/transformer_block.hpp"

#include "gpt2/errors.hpp"
#include "gpt2/kv_cache.hpp"
#include "gpt2/parallel_context.hpp"
#include "gpt2/tensor.hpp"

#include <stdexcept>

namespace gpt2 {

TransformerBlock::TransformerBlock(const ModelConfig& config, int layer_index)
    : config_(config),
      layer_index_(layer_index),
      attention_(config, layer_index),
      feed_forward_(config) {
  if (layer_index_ < 0 || layer_index_ >= config_.num_layers) {
    throw std::invalid_argument("transformer layer index is out of range");
  }
}

void TransformerBlock::forward(const ParallelContext& parallel, const Tensor& x, KVCache* cache,
                               Tensor& y) const {
  (void)parallel;
  (void)x;
  (void)cache;
  (void)y;
  throw NotImplemented(3, "TransformerBlock::forward");
}

}  // namespace gpt2
