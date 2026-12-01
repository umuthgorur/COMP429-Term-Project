#include "gpt2/model.hpp"
#include "gpt2/parallel_context.hpp"
#include "gpt2/weight_loader.hpp"
#include "gpt2/weights.hpp"

#include <iostream>
#include <stdexcept>

#ifndef GPT2_FIXTURE_DIR
#error "GPT2_FIXTURE_DIR must point at tests/fixtures/tiny"
#endif

namespace {

gpt2::ModelConfig tiny_config() {
  gpt2::ModelConfig config;
  config.vocab_size = 6;
  config.max_seq_len = 4;
  config.hidden_size = 4;
  config.num_layers = 2;
  config.num_heads = 2;
  config.head_dim = 2;
  config.intermediate_size = 8;
  config.layer_norm_eps = 1e-5f;
  config.gelu = gpt2::GeluType::TanhApprox;
  config.use_bias = true;
  config.tie_word_embeddings = true;
  return config;
}

}  // namespace

int main() {
  try {
    gpt2::GPT2Model model(tiny_config());
    gpt2::ParallelContext parallel(1, 0, 0);
    const gpt2::LoadReport report =
        gpt2::WeightLoader(GPT2_FIXTURE_DIR).load(model, parallel, gpt2::Device::CUDA);
    if (model.token_embedding().device() != gpt2::Device::CUDA) {
      throw std::runtime_error("token embedding was not allocated on CUDA");
    }
    gpt2::verify_tensor_checksums(model, report.tensors);
    float values[24] = {};
    model.token_embedding().copy_to_host(values, sizeof(values));
    if (values[0] != 1.f || values[1] != 2.f || values[4] != 5.f) {
      throw std::runtime_error("CUDA readback values do not match the fixture");
    }
    if (model.lm_head_weight().data() != model.token_embedding().data()) {
      throw std::runtime_error("LM head is not the token embedding allocation");
    }
  } catch (const std::exception& ex) {
    std::cerr << "gpt2_test_weights_cuda failed: " << ex.what() << '\n';
    return 1;
  }
  std::cout << "gpt2_test_weights_cuda passed\n";
  return 0;
}
