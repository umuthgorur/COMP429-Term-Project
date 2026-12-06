#pragma once

#include "gpt2/kv_cache.hpp"
#include "gpt2/model.hpp"
#include "gpt2/parallel_context.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace gpt2 {

// One generation request. prompt_token_ids is the batch-1 prompt.
// batch_prompts is an equal-length batch and must not be combined with
// prompt_token_ids. max_new_tokens 0 returns the prompt and runs no forward.
// greedy true uses argmax. Otherwise temperature must be finite and > 0.
// stop_on_eos stops a row when that row samples eos_token_id. An EOS inside
// the prompt does not stop the request. The default EOS id is GPT-2's 50256.
struct GenerateRequest {
  std::vector<int> prompt_token_ids;
  std::vector<std::vector<int>> batch_prompts;
  int max_new_tokens = 1;
  bool greedy = true;
  float temperature = 1.f;
  std::uint64_t seed = 0;
  int eos_token_id = 50256;
  bool stop_on_eos = true;
};

// token_ids is row 0, prompt followed by the tokens that row actually produced.
// sequences has every row in that same form. Finished rows do not contain the
// filler token used to keep the batch rectangular.
// cache_tokens is the logical length after the call. The last sampled token is
// not in the cache, because it has not been fed back through the model.
// prefill_ms and decode_ms are diagnostic clocks around the host-visible
// steps. They are not a benchmark.
struct GenerateResult {
  std::vector<int> token_ids;
  std::vector<std::vector<int>> sequences;
  std::vector<int> generated_counts;
  std::string stop_reason;
  int cache_capacity = 0;
  int cache_tokens = 0;
  double prefill_ms = 0.0;
  double decode_ms = 0.0;
};

// Owns the model, the parallel context, and the KV cache used by generate.
// Load weights through model() before a request with max_new_tokens > 0.
class InferenceEngine {
 public:
  InferenceEngine(ModelConfig config, ParallelContext parallel);

  const ModelConfig& config() const { return config_; }
  const ParallelContext& parallel() const { return parallel_; }
  GPT2Model& model() { return model_; }
  const GPT2Model& model() const { return model_; }

  // Validates the request. Tensor-parallel size other than 1 throws phase 6.
  // An invalid request throws std::invalid_argument and does not report success.
  GenerateResult generate(const GenerateRequest& request);

 private:
  void ensure_cache(int batch, Device device);

  ModelConfig config_;
  ParallelContext parallel_;
  GPT2Model model_;
  std::unique_ptr<KVCache> cache_;
};

}  // namespace gpt2
