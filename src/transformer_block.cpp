#include "gpt2/transformer_block.hpp"

#include "gpt2/checked_arith.hpp"
#include "gpt2/errors.hpp"
#include "gpt2/forward.hpp"
#include "gpt2/kv_cache.hpp"
#include "gpt2/nvtx.hpp"
#include "gpt2/ops.hpp"
#include "gpt2/parallel_context.hpp"
#include "gpt2/tensor.hpp"

#include <stdexcept>
#include <utility>

namespace gpt2 {
namespace {

const float* read_float(const Tensor& tensor) {
  return static_cast<const float*>(tensor.data());
}

float* write_float(Tensor& tensor) { return static_cast<float*>(tensor.data()); }

}  // namespace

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

void TransformerBlock::set_weights(TransformerBlockWeights weights, int tensor_parallel_size) {
  validate_block_weights(config_, weights, layer_index_, tensor_parallel_size);
  weights_ = std::move(weights);
  has_weights_ = true;
}

void TransformerBlock::forward(const ParallelContext& parallel, const Tensor& x, KVCache* cache,
                               Tensor& y, ForwardWorkspace& workspace) const {
  if (!has_weights_) {
    throw std::runtime_error("transformer block " + std::to_string(layer_index_) +
                             " has no weights");
  }
  if (parallel.tensor_parallel_size() != 1) {
    throw NotImplemented(6, "TransformerBlock::forward tensor parallel");
  }
  const Device device = x.device();
  const std::int64_t batch = x.shape().rank() == 3 ? x.shape()[0] : 0;
  const std::int64_t seq = x.shape().rank() == 3 ? x.shape()[1] : 0;
  const std::int64_t hidden = config_.hidden_size;
  require_hidden(x, batch, seq, hidden, device, "block input");
  require_hidden(y, batch, seq, hidden, device, "block output");
  if (weights_.ln1_weight.device() != device || weights_.ln2_weight.device() != device) {
    throw std::invalid_argument("block LayerNorm weights are on the wrong device");
  }

  if (weights_.ln1_bias.data() == nullptr || weights_.ln2_bias.data() == nullptr) {
    throw std::invalid_argument("LayerNorm bias is required");
  }
  const std::int64_t tokens = batch * seq;
  const std::int64_t hidden_count = checked_mul(tokens, hidden);
  // LayerNorm reads x before any write to y. The residual add may then alias y with x.
  layer_norm(read_float(x), read_float(weights_.ln1_weight), read_float(weights_.ln1_bias),
             write_float(workspace.norm), tokens, hidden, config_.layer_norm_eps, device,
             workspace.stream());
  {
#if defined(GPT2_HAS_NVTX)
    NvtxRange attention_range("attention");
#endif
    attention_.forward(parallel, workspace.norm, weights_, cache, workspace.proj, workspace);
  }
  add_residual(read_float(x), read_float(workspace.proj), write_float(y), hidden_count, device,
               workspace.stream());
  layer_norm(read_float(y), read_float(weights_.ln2_weight), read_float(weights_.ln2_bias),
             write_float(workspace.norm), tokens, hidden, config_.layer_norm_eps, device,
             workspace.stream());
  {
#if defined(GPT2_HAS_NVTX)
    NvtxRange feed_forward_range("feed_forward");
#endif
    feed_forward_.forward(parallel, workspace.norm, weights_, workspace.proj, workspace);
  }
  add_residual(read_float(y), read_float(workspace.proj), write_float(y), hidden_count, device,
               workspace.stream());
}

}  // namespace gpt2
