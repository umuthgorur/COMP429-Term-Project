#include "gpt2/transformer_block.hpp"

#include "gpt2/errors.hpp"
#include "gpt2/kv_cache.hpp"
#include "gpt2/parallel_context.hpp"
#include "gpt2/tensor.hpp"

#include <stdexcept>
#include <utility>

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

const TransformerBlockWeights& TransformerBlock::weights() const {
  if (!has_weights_) {
    throw std::runtime_error("transformer block " + std::to_string(layer_index_) +
                             " has no weights");
  }
  return weights_;
}

void TransformerBlock::set_weights(TransformerBlockWeights weights) {
  validate_block_weights(config_, weights, layer_index_);
  weights_ = std::move(weights);
  has_weights_ = true;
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
