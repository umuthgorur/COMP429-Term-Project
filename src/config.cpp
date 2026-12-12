#include "gpt2/config.hpp"

#include "gpt2/checked_arith.hpp"

#include <cmath>
#include <stdexcept>
#include <string>

namespace gpt2 {
namespace {

std::int64_t dim(int value) { return static_cast<std::int64_t>(value); }

}  // namespace

ModelConfig ModelConfig::gpt2_small() { return ModelConfig{}; }

bool is_supported_tensor_parallel_size(int tensor_parallel_size) {
  return tensor_parallel_size == 1 || tensor_parallel_size == 2 ||
         tensor_parallel_size == 4;
}

void require_supported_tensor_parallel_size(int tensor_parallel_size) {
  if (!is_supported_tensor_parallel_size(tensor_parallel_size)) {
    throw std::invalid_argument(
        "tensor parallel size must be 1, 2, or 4, got " + std::to_string(tensor_parallel_size));
  }
}

int ModelConfig::local_num_heads(int tensor_parallel_size) const {
  require_supported_tensor_parallel_size(tensor_parallel_size);
  if (num_heads <= 0 || num_heads % tensor_parallel_size != 0) {
    throw std::invalid_argument(
        "num_heads must be positive and divisible by the tensor parallel size");
  }
  return num_heads / tensor_parallel_size;
}

int ModelConfig::local_hidden_size(int tensor_parallel_size) const {
  return local_num_heads(tensor_parallel_size) * head_dim;
}

int ModelConfig::local_intermediate_size(int tensor_parallel_size) const {
  require_supported_tensor_parallel_size(tensor_parallel_size);
  if (intermediate_size <= 0 || intermediate_size % tensor_parallel_size != 0) {
    throw std::invalid_argument(
        "intermediate_size must be positive and divisible by the tensor parallel size");
  }
  return intermediate_size / tensor_parallel_size;
}

void ModelConfig::validate(int tensor_parallel_size) const {
  if (vocab_size <= 0) {
    throw std::invalid_argument("vocab_size must be positive");
  }
  if (max_seq_len <= 0) {
    throw std::invalid_argument("max_seq_len must be positive");
  }
  if (hidden_size <= 0) {
    throw std::invalid_argument("hidden_size must be positive");
  }
  if (num_layers <= 0) {
    throw std::invalid_argument("num_layers must be positive");
  }
  if (num_heads <= 0) {
    throw std::invalid_argument("num_heads must be positive");
  }
  if (head_dim <= 0) {
    throw std::invalid_argument("head_dim must be positive");
  }
  if (checked_mul(dim(num_heads), dim(head_dim)) != hidden_size) {
    throw std::invalid_argument("hidden_size must equal num_heads * head_dim");
  }
  if (!(layer_norm_eps > 0.0f) || !std::isfinite(layer_norm_eps)) {
    throw std::invalid_argument("layer_norm_eps must be finite and > 0");
  }
  switch (gelu) {
    case GeluType::TanhApprox:
    case GeluType::ExactErf:
      break;
    default:
      throw std::invalid_argument("gelu type is invalid");
  }

  // Divisibility messages come from these helpers.
  (void)local_num_heads(tensor_parallel_size);
  (void)local_intermediate_size(tensor_parallel_size);
}

std::int64_t parameter_count(const ModelConfig& config) {
  config.validate(1);

  const std::int64_t hidden = config.hidden_size;
  const std::int64_t vocab = config.vocab_size;
  const std::int64_t positions = config.max_seq_len;
  const std::int64_t intermediate = config.intermediate_size;
  const std::int64_t layers = config.num_layers;

  std::int64_t total = checked_mul(vocab, hidden);       // token embeddings
  total += checked_mul(positions, hidden);               // position embeddings

  std::int64_t per_layer = 0;
  per_layer += checked_mul(2, hidden);                   // ln_1 weight + bias
  per_layer += checked_mul(3, checked_mul(hidden, hidden));  // Q, K, V
  if (config.use_bias) {
    per_layer += checked_mul(3, hidden);
  }
  per_layer += checked_mul(hidden, hidden);              // attention output
  if (config.use_bias) {
    per_layer += hidden;
  }
  per_layer += checked_mul(2, hidden);                   // ln_2 weight + bias
  per_layer += checked_mul(intermediate, hidden);        // feed-forward up
  if (config.use_bias) {
    per_layer += intermediate;
  }
  per_layer += checked_mul(hidden, intermediate);        // feed-forward down
  if (config.use_bias) {
    per_layer += hidden;
  }

  total += checked_mul(per_layer, layers);
  total += checked_mul(2, hidden);                       // final LayerNorm
  if (!config.tie_word_embeddings) {
    total += checked_mul(vocab, hidden);
  }
  return total;
}

const char* gelu_type_name(GeluType type) {
  switch (type) {
    case GeluType::TanhApprox:
      return "tanh_approx";
    case GeluType::ExactErf:
      return "exact_erf";
  }
  return "invalid";
}

}  // namespace gpt2
