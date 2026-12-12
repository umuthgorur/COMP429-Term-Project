#pragma once

#include <cstdint>

namespace gpt2 {

// Hugging Face GPT-2 uses the tanh approximation (gelu_new), which matches
// the original OpenAI GPT-2 GELU. ExactErf is kept so a numerical comparison
// can isolate activation error in Phase 2. Validation uses TanhApprox.
enum class GeluType {
  TanhApprox,
  ExactErf,
};

// GPT-2 Small hyperparameters. Fields are configurable; call validate() after
// changing them. Do not copy these numbers into kernels or layer code.
struct ModelConfig {
  int vocab_size = 50257;
  int max_seq_len = 1024;
  int hidden_size = 768;
  int num_layers = 12;
  int num_heads = 12;
  int head_dim = 64;
  int intermediate_size = 3072;
  float layer_norm_eps = 1e-5f;
  GeluType gelu = GeluType::TanhApprox;
  bool use_bias = true;
  // GPT-2 ties the LM head to the token embedding matrix.
  bool tie_word_embeddings = true;

  static ModelConfig gpt2_small();

  // tensor_parallel_size must be 1, 2, or 4. Also checks that heads and the
  // feed-forward width can be split across that many GPUs.
  void validate(int tensor_parallel_size = 1) const;

  int local_num_heads(int tensor_parallel_size) const;
  int local_intermediate_size(int tensor_parallel_size) const;
  // local_num_heads * head_dim. This is hidden_size / TP when the model is valid.
  int local_hidden_size(int tensor_parallel_size) const;
};

// Project requirement: only these widths are supported.
bool is_supported_tensor_parallel_size(int tensor_parallel_size);
void require_supported_tensor_parallel_size(int tensor_parallel_size);

// Counts parameters once when embeddings are tied. Used as a sanity check
// against the known GPT-2 Small size (124,439,808).
std::int64_t parameter_count(const ModelConfig& config);

const char* gelu_type_name(GeluType type);

}  // namespace gpt2
