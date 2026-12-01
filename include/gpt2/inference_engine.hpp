#pragma once

#include "gpt2/model.hpp"
#include "gpt2/parallel_context.hpp"

#include <vector>

namespace gpt2 {

// Greedy generation request. Sampling kernels are a separate Phase 2/4 component.
// Initial Hugging Face checks use this deterministic path (argmax).
struct GenerateRequest {
  std::vector<int> prompt_token_ids;
  int max_new_tokens = 1;
};

// Phase 4 fills token_ids with the prompt followed by generated ids.
struct GenerateResult {
  std::vector<int> token_ids;
};

// Owns the model and the parallel context for one process.
// Does not load weights and does not allocate a KV cache in Phase 0.
class InferenceEngine {
 public:
  InferenceEngine(ModelConfig config, ParallelContext parallel);

  const ModelConfig& config() const { return config_; }
  const ParallelContext& parallel() const { return parallel_; }
  const GPT2Model& model() const { return model_; }

  // Validates the request, then throws NotImplemented (Phase 4).
  // An invalid request throws std::invalid_argument and does not report success.
  GenerateResult generate(const GenerateRequest& request);

 private:
  ModelConfig config_;
  ParallelContext parallel_;
  GPT2Model model_;
};

}  // namespace gpt2
