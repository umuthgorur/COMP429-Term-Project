#pragma once

#include "gpt2/transformer_block.hpp"
#include "gpt2/weights.hpp"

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
  bool has_weights() const { return has_weights_; }

  // Empty until WeightLoader::load succeeds. The LM head is token_embedding,
  // not a second matrix.
  const Tensor& token_embedding() const;
  const Tensor& position_embedding() const;
  const Tensor& final_ln_weight() const;
  const Tensor& final_ln_bias() const;
  const Tensor& lm_head_weight() const { return token_embedding(); }

  // Pointers remain valid until the next successful load on this model.
  std::vector<NamedWeight> named_weights() const;

  // Called by WeightLoader after every tensor has been read.
  // A throw leaves the previous weights in place.
  void adopt_loaded_weights(ModelWeights weights);

  // input_ids: [batch, seq] INT32 token ids.
  // logits: [batch, seq, vocab] FP32. Not written until Phase 3.
  // cache: optional KV cache, used starting in Phase 4.
  void forward(const ParallelContext& parallel, const Tensor& input_ids,
               KVCache* cache, Tensor& logits) const;

 private:
  const Tensor& require_embedding(const Tensor& tensor, const char* name) const;

  ModelConfig config_;
  std::vector<TransformerBlock> blocks_;
  Tensor token_embedding_;
  Tensor position_embedding_;
  Tensor final_ln_weight_;
  Tensor final_ln_bias_;
  bool has_weights_ = false;
};

}  // namespace gpt2
