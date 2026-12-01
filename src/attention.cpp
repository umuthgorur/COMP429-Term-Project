#include "gpt2/attention.hpp"

#include "gpt2/errors.hpp"
#include "gpt2/kv_cache.hpp"
#include "gpt2/parallel_context.hpp"
#include "gpt2/tensor.hpp"

#include <stdexcept>

namespace gpt2 {

Attention::Attention(const ModelConfig& config, int layer_index)
    : config_(config), layer_index_(layer_index) {
  if (layer_index_ < 0 || layer_index_ >= config_.num_layers) {
    throw std::invalid_argument("attention layer index is out of range");
  }
}

void Attention::forward(const ParallelContext& parallel, const Tensor& x, KVCache* cache,
                        Tensor& y) const {
  (void)parallel;
  (void)x;
  (void)cache;
  (void)y;
  throw NotImplemented(3, "Attention::forward");
}

}  // namespace gpt2
