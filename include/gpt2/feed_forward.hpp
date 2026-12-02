#pragma once

#include "gpt2/config.hpp"

namespace gpt2 {

class ParallelContext;
class Tensor;
class ForwardWorkspace;
struct TransformerBlockWeights;

// GPT-2 MLP: Linear -> GELU -> Linear, with the intermediate width on ModelConfig.
// Phase 6 splits the first linear column-wise and the second row-wise.
// Tensor-parallel size other than 1 throws phase 6.
class FeedForward {
 public:
  explicit FeedForward(const ModelConfig& config);

  const ModelConfig& config() const { return config_; }

  // x and y are [batch, seq, hidden] FP32. y is the MLP output before the residual add.
  // The expansion activation lives in workspace.ff.
  void forward(const ParallelContext& parallel, const Tensor& x,
               const TransformerBlockWeights& weights, Tensor& y,
               ForwardWorkspace& workspace) const;

 private:
  ModelConfig config_;
};

}  // namespace gpt2
