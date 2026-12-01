#pragma once

#include "gpt2/transformer_block.hpp"

#include <vector>

namespace gpt2 {

class ParallelContext;
class Tensor;
class KVCache;

// GPT-2 stack: token embedding + position embedding, N pre-norm blocks,
// final LayerNorm, tied LM head. Forward is Phase 3.
class GPT2Model {
 public:
  explicit GPT2Model(const ModelConfig& config);

  const ModelConfig& config() const { return config_; }
  const std::vector<TransformerBlock>& blocks() const { return blocks_; }

  // input_ids: [batch, seq] INT32 token ids.
  // logits: [batch, seq, vocab] FP32. Not written until Phase 3.
  // cache: optional KV cache, used starting in Phase 4.
  void forward(const ParallelContext& parallel, const Tensor& input_ids,
               KVCache* cache, Tensor& logits) const;

 private:
  ModelConfig config_;
  std::vector<TransformerBlock> blocks_;
};

}  // namespace gpt2
