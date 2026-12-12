#pragma once

#include "gpt2/attention.hpp"
#include "gpt2/feed_forward.hpp"
#include "gpt2/weights.hpp"

namespace gpt2 {

class ParallelContext;
class Tensor;
class KVCache;
class ForwardWorkspace;

// Pre-norm GPT-2 block:
//   x = x + Attention(LayerNorm(x))
//   x = x + FeedForward(LayerNorm(x))
// LayerNorm kernels are Phase 2. The block forward is Phase 3.
class TransformerBlock {
 public:
  TransformerBlock(const ModelConfig& config, int layer_index);

  const ModelConfig& config() const { return config_; }
  int layer_index() const { return layer_index_; }
  const Attention& attention() const { return attention_; }
  const FeedForward& feed_forward() const { return feed_forward_; }
  bool has_weights() const { return has_weights_; }
  const TransformerBlockWeights& weights() const;

  // Replaces this block's parameters. The previous tensors are freed.
  // tensor_parallel_size 1 expects full matrices. 2 or 4 expect local shards.
  void set_weights(TransformerBlockWeights weights, int tensor_parallel_size = 1);

  // x and y are [batch, seq, hidden]. y is the block output, residual included.
  // y may alias x. A non-null cache updates that layer's keys and values.
  // Tensor-parallel size other than 1 throws phase 6.
  void forward(const ParallelContext& parallel, const Tensor& x, KVCache* cache, Tensor& y,
               ForwardWorkspace& workspace) const;

 private:
  ModelConfig config_;
  int layer_index_ = 0;
  Attention attention_;
  FeedForward feed_forward_;
  TransformerBlockWeights weights_;
  bool has_weights_ = false;
};

}  // namespace gpt2
