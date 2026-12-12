#pragma once

#include "gpt2/kv_cache.hpp"
#include "gpt2/model.hpp"
#include "gpt2/parallel_context.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace gpt2 {
class TensorParallelSession;
}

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
// The single-context constructor is the TP=1 path. A context whose tensor
// parallel size is not 1 still rejects generate; that check stays so a lone
// rank cannot pretend to be a group.
// The device-list constructor with size 2 or 4 owns one sharded model per GPU
// and runs them in lockstep. Size 1 uses the same code as the single-context
// constructor. Load either path with load_weights.
class InferenceEngine {
 public:
  InferenceEngine(ModelConfig config, ParallelContext parallel);
  InferenceEngine(ModelConfig config, int tensor_parallel_size, std::vector<int> devices,
                  Device device);
  ~InferenceEngine();
  InferenceEngine(InferenceEngine&&) noexcept;
  InferenceEngine& operator=(InferenceEngine&&) noexcept;

  const ModelConfig& config() const { return config_; }
  const ParallelContext& parallel() const { return parallel_; }
  int tensor_parallel_size() const;
  GPT2Model& model();
  const GPT2Model& model() const;
  GPT2Model& model(int rank);
  const GPT2Model& model(int rank) const;

  // TP=1 loads the full matrices onto this context's device.
  // TP>1 loads on the host, then keeps only that rank's shards on each device.
  LoadReport load_weights(const std::string& directory, Device device);

  // Copies a full CPU or matching model. TP>1 shards it. Tests use this
  // instead of a weight directory.
  void copy_full_weights(const GPT2Model& full, Device device);

  // Validates the request. A single context with tensor parallel size other
  // than 1 throws phase 6. An invalid request throws std::invalid_argument.
  GenerateResult generate(const GenerateRequest& request);

  // Rank-0 logits. use_cache false is the uncached forward. use_cache true uses
  // the engine caches; call reset_cache first. TP=1 delegates to GPT2Model.
  void forward(const Tensor& input_ids, const ForwardRequest& request, bool use_cache,
               Tensor& logits);
  void reset_cache(int batch);
  int cache_tokens() const;
  std::uint64_t collective_count() const;
  void reset_collective_count();
  // Benchmark barrier. The normal forward and generate paths do not call this.
  // Multi-GPU: every rank's stream is synchronized only after this returns,
  // which is after those launches were submitted.
  void synchronize() const;
  const std::vector<int>& device_ids() const;
  std::size_t weight_bytes(int rank) const;
  std::size_t cache_bytes(int rank) const;
  std::size_t workspace_bytes(int rank) const;
  std::string device_name(int rank) const;

 private:
  void ensure_cache(int batch, Device device);
  GenerateResult generate_single(const GenerateRequest& request);
  GenerateResult generate_distributed(const GenerateRequest& request);

  ModelConfig config_;
  ParallelContext parallel_;
  GPT2Model model_;
  std::unique_ptr<KVCache> cache_;
  std::vector<int> device_ids_;
  Device weight_device_ = Device::CPU;
  std::unique_ptr<TensorParallelSession> session_;
};

}  // namespace gpt2
