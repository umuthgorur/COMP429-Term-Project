#pragma once

#include "gpt2/model.hpp"
#include "gpt2/weights.hpp"

#include <cmath>
#include <cstdint>
#include <vector>

namespace gpt2_test {
namespace {

inline gpt2::ModelConfig tiny_config() {
  gpt2::ModelConfig config;
  config.vocab_size = 32;
  config.max_seq_len = 8;
  config.hidden_size = 16;
  config.num_layers = 2;
  config.num_heads = 4;
  config.head_dim = 4;
  config.intermediate_size = 32;
  config.layer_norm_eps = 1e-5f;
  config.gelu = gpt2::GeluType::TanhApprox;
  config.use_bias = true;
  config.tie_word_embeddings = true;
  config.validate(1);
  return config;
}

inline gpt2::Tensor fp32_tensor(const std::vector<std::int64_t>& dimensions, gpt2::Device device,
                                const std::vector<float>& values) {
  gpt2::Tensor tensor(gpt2::Shape(dimensions), gpt2::DType::FP32, device);
  tensor.copy_from_host(values.data(), values.size() * sizeof(float));
  return tensor;
}

inline std::vector<float> wave(std::int64_t count, float scale, float phase) {
  std::vector<float> values(static_cast<std::size_t>(count));
  for (std::int64_t index = 0; index < count; ++index) {
    values[static_cast<std::size_t>(index)] =
        scale * std::sin(0.17f * static_cast<float>(index + 1) + phase);
  }
  return values;
}

inline std::vector<float> filled(std::int64_t count, float value) {
  return std::vector<float>(static_cast<std::size_t>(count), value);
}

inline gpt2::GPT2Model make_tiny_model(gpt2::Device device) {
  const gpt2::ModelConfig config = tiny_config();
  const std::int64_t hidden = config.hidden_size;
  const std::int64_t intermediate = config.intermediate_size;
  gpt2::ModelWeights weights;
  std::vector<float> tokens(static_cast<std::size_t>(config.vocab_size * hidden));
  for (std::size_t index = 0; index < tokens.size(); ++index) {
    tokens[index] = static_cast<float>(static_cast<int>(index % 7) - 3) * 0.25f;
  }
  weights.token_embedding = fp32_tensor({config.vocab_size, hidden}, device, tokens);
  weights.position_embedding =
      fp32_tensor({config.max_seq_len, hidden}, device, wave(config.max_seq_len * hidden, 0.01f, 0.3f));
  weights.final_ln_weight = fp32_tensor({hidden}, device, filled(hidden, 1.f));
  weights.final_ln_bias = fp32_tensor({hidden}, device, filled(hidden, 0.f));
  weights.blocks.resize(static_cast<std::size_t>(config.num_layers));
  for (int layer = 0; layer < config.num_layers; ++layer) {
    const float phase = static_cast<float>(layer + 1);
    gpt2::TransformerBlockWeights block;
    block.ln1_weight = fp32_tensor({hidden}, device, filled(hidden, 1.f));
    block.ln1_bias = fp32_tensor({hidden}, device, filled(hidden, 0.f));
    block.ln2_weight = fp32_tensor({hidden}, device, filled(hidden, 1.f));
    block.ln2_bias = fp32_tensor({hidden}, device, filled(hidden, 0.f));
    block.q_weight = fp32_tensor({hidden, hidden}, device, wave(hidden * hidden, 0.02f, phase));
    block.k_weight = fp32_tensor({hidden, hidden}, device, wave(hidden * hidden, 0.02f, phase + 0.4f));
    block.v_weight = fp32_tensor({hidden, hidden}, device, wave(hidden * hidden, 0.02f, phase + 0.8f));
    block.attn_proj_weight =
        fp32_tensor({hidden, hidden}, device, wave(hidden * hidden, 0.02f, phase + 1.2f));
    block.fc_weight =
        fp32_tensor({intermediate, hidden}, device, wave(intermediate * hidden, 0.02f, phase + 1.6f));
    block.proj_weight =
        fp32_tensor({hidden, intermediate}, device, wave(hidden * intermediate, 0.02f, phase + 2.0f));
    block.q_bias = fp32_tensor({hidden}, device, wave(hidden, 0.01f, phase));
    block.k_bias = fp32_tensor({hidden}, device, filled(hidden, 0.05f * phase));
    block.v_bias = fp32_tensor({hidden}, device, wave(hidden, 0.01f, phase + 0.2f));
    block.attn_proj_bias = fp32_tensor({hidden}, device, filled(hidden, 0.f));
    block.fc_bias = fp32_tensor({intermediate}, device, wave(intermediate, 0.01f, phase));
    block.proj_bias = fp32_tensor({hidden}, device, filled(hidden, 0.f));
    weights.blocks[static_cast<std::size_t>(layer)] = std::move(block);
  }
  gpt2::GPT2Model model(config);
  model.adopt_loaded_weights(std::move(weights));
  return model;
}

}  // namespace
}  // namespace gpt2_test
