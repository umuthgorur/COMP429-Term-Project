#pragma once

#include "gpt2/config.hpp"

namespace gpt2 {

class ParallelContext;
class Tensor;
class KVCache;

// One transformer layer's causal self-attention.
// Phase 3 computes full-sequence attention. Phase 4 reads and writes KVCache.
// Phase 6 keeps only local heads on this rank.
class Attention {
 public:
  Attention(const ModelConfig& config, int layer_index);

  const ModelConfig& config() const { return config_; }
  int layer_index() const { return layer_index_; }

  // x and y are [batch, seq, hidden] FP32 activations.
  // y receives the attention output before the residual add.
  // cache may be null until Phase 4. Phase 3 throws before using arguments.
  void forward(const ParallelContext& parallel, const Tensor& x, KVCache* cache,
               Tensor& y) const;

 private:
  ModelConfig config_;
  int layer_index_ = 0;
};

}  // namespace gpt2
