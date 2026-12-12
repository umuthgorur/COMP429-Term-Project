#include "gpt2/model.hpp"

#include "gpt2/checked_arith.hpp"
#include "gpt2/errors.hpp"
#include "gpt2/kv_cache.hpp"
#include "gpt2/nvtx.hpp"
#include "gpt2/ops.hpp"
#include "gpt2/parallel_context.hpp"
#include "gpt2/tensor.hpp"

#include <cstring>
#include <stdexcept>
#include <utility>
#include <vector>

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

void GPT2Model::adopt_sharded_weights(ModelWeights weights, int tensor_parallel_size) {
  config_.validate(tensor_parallel_size);
  if (static_cast<int>(weights.blocks.size()) != config_.num_layers) {
    throw std::runtime_error("weights: block weight count does not match num_layers");
  }
  const Device device = weights.token_embedding.device();
  auto same_device = [&](const Tensor& tensor, const char* name) {
    if (tensor.data() == nullptr || tensor.device() != device) {
      throw std::runtime_error(std::string("weights: ") + name + " is missing or on another device");
    }
  };
  same_device(weights.token_embedding, "wte");
  same_device(weights.position_embedding, "wpe");
  same_device(weights.final_ln_weight, "ln_f.weight");
  same_device(weights.final_ln_bias, "ln_f.bias");
  for (int layer = 0; layer < config_.num_layers; ++layer) {
    validate_block_weights(config_, weights.blocks[static_cast<std::size_t>(layer)], layer,
                           tensor_parallel_size);
    const TransformerBlockWeights& block = weights.blocks[static_cast<std::size_t>(layer)];
    same_device(block.q_weight, "q.weight");
    same_device(block.attn_proj_weight, "attn_proj.weight");
    same_device(block.fc_weight, "fc.weight");
    same_device(block.proj_weight, "proj.weight");
  }
  token_embedding_ = std::move(weights.token_embedding);
  position_embedding_ = std::move(weights.position_embedding);
  final_ln_weight_ = std::move(weights.final_ln_weight);
  final_ln_bias_ = std::move(weights.final_ln_bias);
  for (int layer = 0; layer < config_.num_layers; ++layer) {
    blocks_[static_cast<std::size_t>(layer)].set_weights(
        std::move(weights.blocks[static_cast<std::size_t>(layer)]), tensor_parallel_size);
  }
  has_weights_ = true;
}

void GPT2Model::forward(const ParallelContext& parallel, const Tensor& input_ids, KVCache* cache,
                        Tensor& logits) const {
  forward(parallel, input_ids, ForwardRequest{}, cache, logits);
}

void GPT2Model::forward(const ParallelContext& parallel, const Tensor& input_ids,
                        const ForwardRequest& request, KVCache* cache, Tensor& logits) const {
  if (!has_weights_) {
    throw std::runtime_error("model weights are not loaded");
  }
  if (parallel.tensor_parallel_size() != 1) {
    throw NotImplemented(6, "GPT2Model::forward tensor parallel");
  }
  if (config_.gelu != GeluType::TanhApprox) {
    throw std::invalid_argument("forward requires gelu_new (tanh approximation)");
  }
  if (!config_.tie_word_embeddings) {
    throw std::invalid_argument("forward requires tied token embeddings");
  }
  if (input_ids.dtype() != DType::INT32 || input_ids.shape().rank() != 2) {
    throw std::invalid_argument("input ids must be INT32 [batch, seq]");
  }
  const std::int64_t batch = input_ids.shape()[0];
  const std::int64_t seq = input_ids.shape()[1];
  if (batch <= 0 || seq <= 0) {
    throw std::invalid_argument("batch and sequence length must be positive");
  }
  if (seq > config_.max_seq_len) {
    throw std::invalid_argument("sequence length exceeds max_seq_len");
  }
  const Device device = token_embedding_.device();
  if (input_ids.device() != Device::CPU && input_ids.device() != device) {
    throw std::invalid_argument("input ids must live on the host or on the weight device");
  }
  if (position_embedding_.device() != device || final_ln_weight_.device() != device ||
      final_ln_bias_.device() != device) {
    throw std::invalid_argument("model weights are not on one device");
  }
  const std::int64_t count = checked_mul(batch, seq);
  std::vector<std::int32_t> host_tokens(static_cast<std::size_t>(count));
  if (input_ids.device() == Device::CPU) {
    std::memcpy(host_tokens.data(), input_ids.data(), static_cast<std::size_t>(count) * sizeof(std::int32_t));
  } else {
    input_ids.copy_to_host(host_tokens.data(), static_cast<std::size_t>(count) * sizeof(std::int32_t));
  }
  const std::int32_t* position_ids = request.position_ids;
  int cache_length = 0;
  if (cache != nullptr) {
    cache->require_compatible(config_, device, static_cast<int>(batch));
    if (position_ids != nullptr) {
      throw std::invalid_argument("cached forward does not take explicit position ids");
    }
    cache_length = cache->tokens_cached();
    if (cache_length > 0 && seq != 1) {
      throw std::invalid_argument("a non-empty KV cache accepts one new token");
    }
    if (request.position_offset != 0 && request.position_offset != cache_length) {
      throw std::invalid_argument("cached position offset must be 0 or the cache length");
    }
    if (cache_length > config_.max_seq_len - seq) {
      throw std::invalid_argument("KV cache capacity exceeded");
    }
  }
  const std::int32_t offset =
      cache != nullptr ? cache_length
                       : (position_ids == nullptr ? request.position_offset : 0);
  if (cache == nullptr && position_ids == nullptr && request.position_offset < 0) {
    throw std::invalid_argument("position offset is negative");
  }
  validate_embedding_ids(host_tokens.data(), position_ids, offset, batch, seq, config_.vocab_size,
                         config_.max_seq_len);

  const bool last_only = request.last_token_only;
  if (logits.dtype() != DType::FP32 || logits.device() != device) {
    throw std::invalid_argument("logits must be FP32 on the weight device");
  }
  if (last_only) {
    if (logits.shape().rank() != 2 || logits.shape()[0] != batch ||
        logits.shape()[1] != config_.vocab_size) {
      throw std::invalid_argument("last-token logits must be FP32 [batch, vocab]");
    }
  } else if (logits.shape().rank() != 3 || logits.shape()[0] != batch || logits.shape()[1] != seq ||
             logits.shape()[2] != config_.vocab_size) {
    throw std::invalid_argument("logits must be FP32 [batch, seq, vocab]");
  }

  const std::int64_t score_columns =
      cache == nullptr ? static_cast<std::int64_t>(-1)
                       : (seq == 1 ? static_cast<std::int64_t>(config_.max_seq_len) : seq);
  try {
    workspace_.prepare(config_, batch, seq, device, last_only, score_columns);
    workspace_.set_stream(request.stream);
    const std::int32_t* token_pointer = host_tokens.data();
    const std::int32_t* position_pointer = position_ids;
    if (device == Device::CUDA) {
      workspace_.device_tokens.copy_from_host(
          host_tokens.data(), static_cast<std::size_t>(count) * sizeof(std::int32_t));
      token_pointer = static_cast<const std::int32_t*>(workspace_.device_tokens.data());
      if (position_ids != nullptr) {
        workspace_.device_positions.copy_from_host(
            position_ids, static_cast<std::size_t>(count) * sizeof(std::int32_t));
        position_pointer = static_cast<const std::int32_t*>(workspace_.device_positions.data());
      }
    }

    embedding(token_pointer, position_pointer, offset,
              static_cast<const float*>(token_embedding_.data()),
              static_cast<const float*>(position_embedding_.data()),
              static_cast<float*>(workspace_.state.data()), batch, seq, config_.hidden_size,
              config_.vocab_size, config_.max_seq_len, device, workspace_.stream());
    for (const TransformerBlock& block : blocks_) {
      block.forward(parallel, workspace_.state, cache, workspace_.state, workspace_);
    }
    const std::int64_t tokens = count;
    layer_norm(static_cast<const float*>(workspace_.state.data()),
               static_cast<const float*>(final_ln_weight_.data()),
               static_cast<const float*>(final_ln_bias_.data()),
               static_cast<float*>(workspace_.norm.data()), tokens, config_.hidden_size,
               config_.layer_norm_eps, device, workspace_.stream());

    const float* hidden = static_cast<const float*>(workspace_.norm.data());
    std::int64_t rows = tokens;
    if (last_only) {
      gather_token(hidden, static_cast<float*>(workspace_.gathered.data()), batch, seq,
                   config_.hidden_size, seq - 1, device, workspace_.stream());
      hidden = static_cast<const float*>(workspace_.gathered.data());
      rows = batch;
    }
    {
#if defined(GPT2_HAS_NVTX)
      NvtxRange lm_head_range("lm_head");
#endif
      linear(rows, config_.hidden_size, config_.vocab_size, hidden,
             static_cast<const float*>(token_embedding_.data()), static_cast<float*>(logits.data()),
             1.f, 0.f, device, workspace_.handle(), workspace_.stream());
    }
    if (cache != nullptr) {
      cache->commit(cache_length + static_cast<int>(seq));
    }
  } catch (...) {
    if (cache != nullptr) {
      cache->invalidate();
    }
    throw;
  }
}

}  // namespace gpt2
