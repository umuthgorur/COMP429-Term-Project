#include "gpt2/model.hpp"

#include "gpt2/errors.hpp"
#include "gpt2/kv_cache.hpp"
#include "gpt2/parallel_context.hpp"
#include "gpt2/tensor.hpp"

namespace gpt2 {

GPT2Model::GPT2Model(const ModelConfig& config) : config_(config) {
  config_.validate(1);
  blocks_.reserve(static_cast<std::size_t>(config_.num_layers));
  for (int layer = 0; layer < config_.num_layers; ++layer) {
    blocks_.emplace_back(config_, layer);
  }
}

void GPT2Model::forward(const ParallelContext& parallel, const Tensor& input_ids, KVCache* cache,
                        Tensor& logits) const {
  (void)parallel;
  (void)input_ids;
  (void)cache;
  (void)logits;
  throw NotImplemented(3, "GPT2Model::forward");
}

}  // namespace gpt2
