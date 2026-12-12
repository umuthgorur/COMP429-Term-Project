#pragma once

#include "gpt2/forward.hpp"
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
  // Same ownership transfer for one tensor-parallel rank. Sharded Q, K, V,
  // attention projection, and feed-forward matrices use the local widths.
  // Embeddings, LayerNorms, and row-parallel biases stay full size.
  void adopt_sharded_weights(ModelWeights weights, int tensor_parallel_size);

  // input_ids: [batch, seq] INT32 token ids, on CPU or on the weight device.
  // Host ids are validated before any copy to CUDA. Device ids are copied back
  // and validated before the embedding kernel runs.
  // logits: [batch, seq, vocab] FP32 on the weight device, raw scores, no softmax.
  // cache null runs the uncached full sequence. A cache runs prefill when it is
  // empty and one-token decode when it is not. Tensor-parallel size other than
  // 1 throws phase 6.
  // Uses position ids 0 .. seq-1 when cache is null. Logits are the full sequence.
  void forward(const ParallelContext& parallel, const Tensor& input_ids, KVCache* cache,
               Tensor& logits) const;

  // request selects explicit host position ids, a position offset, last-token
  // logits [batch, vocab], and the CUDA stream. See ForwardRequest.
  // The workspace inside this model is reused and is not safe to share across
  // threads. Caller-owned logits stay valid across a later forward.
  void forward(const ParallelContext& parallel, const Tensor& input_ids,
               const ForwardRequest& request, KVCache* cache, Tensor& logits) const;

  std::size_t workspace_bytes() const { return workspace_.nbytes(); }

 private:
  const Tensor& require_embedding(const Tensor& tensor, const char* name) const;

  ModelConfig config_;
  std::vector<TransformerBlock> blocks_;
  Tensor token_embedding_;
  Tensor position_embedding_;
  Tensor final_ln_weight_;
  Tensor final_ln_bias_;
  bool has_weights_ = false;
  mutable ForwardWorkspace workspace_;
};

}  // namespace gpt2
