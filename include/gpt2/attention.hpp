#pragma once

#include "gpt2/config.hpp"

namespace gpt2 {

class ParallelContext;
class Tensor;
class KVCache;
class ForwardWorkspace;
struct TransformerBlockWeights;

// One transformer layer's causal self-attention.
// A null cache runs full-sequence attention. A cache stores this layer's K and V
// and attends over the logical prefix. Tensor-parallel size other than 1 throws
// phase 6. Phase 6 will keep only local heads on this rank.
class Attention {
 public:
  Attention(const ModelConfig& config, int layer_index);

  const ModelConfig& config() const { return config_; }
  int layer_index() const { return layer_index_; }

  // x and y are [batch, seq, hidden] FP32 activations on the weight device.
  // y receives the attention output before the residual add.
  // workspace supplies Q, K, V, scores, and the cuBLAS handle. It must already
  // be prepared for this batch, sequence, and device.
  void forward(const ParallelContext& parallel, const Tensor& x,
               const TransformerBlockWeights& weights, KVCache* cache, Tensor& y,
               ForwardWorkspace& workspace) const;

 private:
  ModelConfig config_;
  int layer_index_ = 0;
};

}  // namespace gpt2
