#include "gpt2/model.hpp"

#include "gpt2/errors.hpp"
#include "gpt2/kv_cache.hpp"
#include "gpt2/parallel_context.hpp"
#include "gpt2/tensor.hpp"

#include <stdexcept>
#include <utility>

namespace gpt2 {
namespace {

void push_weight(std::vector<NamedWeight>& out, std::string name, const Tensor& tensor) {
  NamedWeight item;
  item.name = std::move(name);
  item.tensor = &tensor;
  out.push_back(std::move(item));
}

}  // namespace

GPT2Model::GPT2Model(const ModelConfig& config) : config_(config) {
  config_.validate(1);
  blocks_.reserve(static_cast<std::size_t>(config_.num_layers));
  for (int layer = 0; layer < config_.num_layers; ++layer) {
    blocks_.emplace_back(config_, layer);
  }
}

const Tensor& GPT2Model::require_embedding(const Tensor& tensor, const char* name) const {
  if (!has_weights_ || tensor.data() == nullptr) {
    throw std::runtime_error(std::string(name) + " is not loaded");
  }
  return tensor;
}

const Tensor& GPT2Model::token_embedding() const {
  return require_embedding(token_embedding_, "token embedding");
}

const Tensor& GPT2Model::position_embedding() const {
  return require_embedding(position_embedding_, "position embedding");
}

const Tensor& GPT2Model::final_ln_weight() const {
  return require_embedding(final_ln_weight_, "final LayerNorm weight");
}

const Tensor& GPT2Model::final_ln_bias() const {
  return require_embedding(final_ln_bias_, "final LayerNorm bias");
}

std::vector<NamedWeight> GPT2Model::named_weights() const {
  if (!has_weights_) {
    throw std::runtime_error("model weights are not loaded");
  }
  std::vector<NamedWeight> named;
  push_weight(named, "wte", token_embedding_);
  push_weight(named, "wpe", position_embedding_);
  push_weight(named, "ln_f.weight", final_ln_weight_);
  push_weight(named, "ln_f.bias", final_ln_bias_);
  for (const TransformerBlock& block : blocks_) {
    const TransformerBlockWeights& weights = block.weights();
    const int layer = block.layer_index();
    push_weight(named, block_weight_name(layer, "ln_1.weight"), weights.ln1_weight);
    if (config_.use_bias) {
      push_weight(named, block_weight_name(layer, "ln_1.bias"), weights.ln1_bias);
    }
    push_weight(named, block_weight_name(layer, "q.weight"), weights.q_weight);
    if (config_.use_bias) {
      push_weight(named, block_weight_name(layer, "q.bias"), weights.q_bias);
    }
    push_weight(named, block_weight_name(layer, "k.weight"), weights.k_weight);
    if (config_.use_bias) {
      push_weight(named, block_weight_name(layer, "k.bias"), weights.k_bias);
    }
    push_weight(named, block_weight_name(layer, "v.weight"), weights.v_weight);
    if (config_.use_bias) {
      push_weight(named, block_weight_name(layer, "v.bias"), weights.v_bias);
    }
    push_weight(named, block_weight_name(layer, "attn_proj.weight"), weights.attn_proj_weight);
    if (config_.use_bias) {
      push_weight(named, block_weight_name(layer, "attn_proj.bias"), weights.attn_proj_bias);
    }
    push_weight(named, block_weight_name(layer, "ln_2.weight"), weights.ln2_weight);
    if (config_.use_bias) {
      push_weight(named, block_weight_name(layer, "ln_2.bias"), weights.ln2_bias);
    }
    push_weight(named, block_weight_name(layer, "fc.weight"), weights.fc_weight);
    if (config_.use_bias) {
      push_weight(named, block_weight_name(layer, "fc.bias"), weights.fc_bias);
    }
    push_weight(named, block_weight_name(layer, "proj.weight"), weights.proj_weight);
    if (config_.use_bias) {
      push_weight(named, block_weight_name(layer, "proj.bias"), weights.proj_bias);
    }
  }
  return named;
}

void GPT2Model::adopt_loaded_weights(ModelWeights weights) {
  validate_model_weights(config_, weights);
  token_embedding_ = std::move(weights.token_embedding);
  position_embedding_ = std::move(weights.position_embedding);
  final_ln_weight_ = std::move(weights.final_ln_weight);
  final_ln_bias_ = std::move(weights.final_ln_bias);
  for (int layer = 0; layer < config_.num_layers; ++layer) {
    blocks_[static_cast<std::size_t>(layer)].set_weights(
        std::move(weights.blocks[static_cast<std::size_t>(layer)]));
  }
  has_weights_ = true;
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
