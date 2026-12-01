#include "gpt2/inference_engine.hpp"

#include "gpt2/errors.hpp"

#include <cstddef>
#include <stdexcept>

namespace gpt2 {

InferenceEngine::InferenceEngine(ModelConfig config, ParallelContext parallel)
    : config_(std::move(config)), parallel_(std::move(parallel)), model_(config_) {
  config_.validate(parallel_.tensor_parallel_size());
}

GenerateResult InferenceEngine::generate(const GenerateRequest& request) {
  if (request.prompt_token_ids.empty()) {
    throw std::invalid_argument("prompt is empty");
  }
  if (request.max_new_tokens < 1) {
    throw std::invalid_argument("max_new_tokens must be >= 1");
  }
  if (request.prompt_token_ids.size() > static_cast<std::size_t>(config_.max_seq_len)) {
    throw std::invalid_argument("prompt plus new tokens exceeds max_seq_len");
  }
  const int prompt_length = static_cast<int>(request.prompt_token_ids.size());
  if (request.max_new_tokens > config_.max_seq_len - prompt_length) {
    throw std::invalid_argument("prompt plus new tokens exceeds max_seq_len");
  }
  for (int token_id : request.prompt_token_ids) {
    if (token_id < 0 || token_id >= config_.vocab_size) {
      throw std::invalid_argument("token id is outside the vocabulary");
    }
  }
  throw NotImplemented(4, "InferenceEngine::generate");
}

}  // namespace gpt2
