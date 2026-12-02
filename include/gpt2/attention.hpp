#pragma once

#include "gpt2/config.hpp"

namespace gpt2 {

class ParallelContext;
class Tensor;
class KVCache;
class ForwardWorkspace;
struct TransformerBlockWeights;

// One transformer layer's causal self-attention.
// Phase 3 computes full-sequence attention. A non-null KVCache throws phase 4.
// Phase 6 keeps only local heads on this rank. Tensor-parallel size other than
// 1 throws phase 6.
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
