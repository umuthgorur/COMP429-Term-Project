#pragma once

#include "gpt2/config.hpp"

namespace gpt2 {

class ParallelContext;
class Tensor;

// GPT-2 MLP: Linear -> GELU -> Linear, with the intermediate width on ModelConfig.
// Phase 6 splits the first linear column-wise and the second row-wise.
class FeedForward {
 public:
  explicit FeedForward(const ModelConfig& config);

  const ModelConfig& config() const { return config_; }

  // x and y are [batch, seq, hidden] FP32. y is the MLP output before the residual add.
  void forward(const ParallelContext& parallel, const Tensor& x, Tensor& y) const;

 private:
  ModelConfig config_;
};

}  // namespace gpt2
