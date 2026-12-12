#include "gpt2/inference_engine.hpp"
#include "gpt2/tensor.hpp"
#include "gpt2/tensor_parallel.hpp"

#include "tiny_model.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <string>
#include <vector>

namespace {

int g_failures = 0;

#define CHECK(condition)                                                                 \
  do {                                                                                   \
    if (!(condition)) {                                                                  \
      std::cerr << "CHECK failed: " << #condition << " at " << __FILE__ << ":"         \
                << __LINE__ << '\n';                                                     \
      ++g_failures;                                                                      \
    }                                                                                    \
  } while (0)

gpt2::GPT2Model biased_model() {
  gpt2::GPT2Model model = gpt2_test::make_tiny_model(gpt2::Device::CPU);
  gpt2::ModelWeights weights;
  const gpt2::ModelConfig& config = model.config();
  auto clone = [](const gpt2::Tensor& tensor) {
    std::vector<float> values(static_cast<std::size_t>(tensor.numel()));
    tensor.copy_to_host(values.data(), tensor.nbytes());
    gpt2::Tensor copy(tensor.shape(), tensor.dtype(), gpt2::Device::CPU);
    copy.copy_from_host(values.data(), values.size() * sizeof(float));
    return copy;
  };
  weights.token_embedding = clone(model.token_embedding());
  weights.position_embedding = clone(model.position_embedding());
  weights.final_ln_weight = clone(model.final_ln_weight());
  weights.final_ln_bias = clone(model.final_ln_bias());
  weights.blocks.resize(static_cast<std::size_t>(config.num_layers));
  for (int layer = 0; layer < config.num_layers; ++layer) {
    const gpt2::TransformerBlockWeights& source = model.blocks()[static_cast<std::size_t>(layer)].weights();
    gpt2::TransformerBlockWeights block;
    block.ln1_weight = clone(source.ln1_weight);
    block.ln1_bias = clone(source.ln1_bias);
    block.q_weight = clone(source.q_weight);
    block.q_bias = clone(source.q_bias);
    block.k_weight = clone(source.k_weight);
    block.k_bias = clone(source.k_bias);
    block.v_weight = clone(source.v_weight);
    block.v_bias = clone(source.v_bias);
    block.attn_proj_weight = clone(source.attn_proj_weight);
    std::vector<float> attn_bias(static_cast<std::size_t>(config.hidden_size), 0.2f);
    block.attn_proj_bias = gpt2_test::fp32_tensor({config.hidden_size}, gpt2::Device::CPU, attn_bias);
    block.ln2_weight = clone(source.ln2_weight);
    block.ln2_bias = clone(source.ln2_bias);
    block.fc_weight = clone(source.fc_weight);
    block.fc_bias = clone(source.fc_bias);
    block.proj_weight = clone(source.proj_weight);
    std::vector<float> proj_bias(static_cast<std::size_t>(config.hidden_size), -0.3f);
    block.proj_bias = gpt2_test::fp32_tensor({config.hidden_size}, gpt2::Device::CPU, proj_bias);
    weights.blocks[static_cast<std::size_t>(layer)] = std::move(block);
  }
  gpt2::GPT2Model out(config);
  out.adopt_loaded_weights(std::move(weights));
  return out;
}

gpt2::InferenceEngine make_engine(const gpt2::ModelConfig& config, int tp, gpt2::Device device) {
  std::vector<int> devices(static_cast<std::size_t>(tp), 0);
  if (device == gpt2::Device::CUDA) {
    for (int rank = 0; rank < tp; ++rank) {
      devices[static_cast<std::size_t>(rank)] = rank;
    }
  }
  return gpt2::InferenceEngine(config, tp, devices, device);
}

std::vector<float> logits_of(gpt2::InferenceEngine& engine, const std::vector<std::int32_t>& ids, bool cache) {
  const gpt2::Device device = engine.model().token_embedding().device();
  gpt2::Tensor input(gpt2::Shape{1, static_cast<std::int64_t>(ids.size())}, gpt2::DType::INT32, gpt2::Device::CPU);
  input.copy_from_host(ids.data(), ids.size() * sizeof(std::int32_t));
  gpt2::Tensor logits(gpt2::Shape{1, engine.config().vocab_size}, gpt2::DType::FP32, device);
  gpt2::ForwardRequest request;
  request.last_token_only = true;
  engine.forward(input, request, cache, logits);
  std::vector<float> host(static_cast<std::size_t>(logits.numel()));
  logits.copy_to_host(host.data(), logits.nbytes());
  return host;
}

double max_abs(const std::vector<float>& left, const std::vector<float>& right) {
  double worst = 0.0;
  for (std::size_t index = 0; index < left.size(); ++index) {
    worst = std::max(worst, std::fabs(static_cast<double>(left[index]) - static_cast<double>(right[index])));
  }
  return worst;
}

}  // namespace

int main(int argc, char** argv) {
  gpt2::Device device = gpt2::Device::CPU;
  int max_tp = 4;
  for (int index = 1; index < argc; ++index) {
    const std::string argument = argv[index];
    if (argument == "--device" && index + 1 < argc) {
      const std::string value = argv[++index];
      if (value == "cuda") {
        device = gpt2::Device::CUDA;
      } else if (value != "cpu") {
        std::cerr << "device must be cpu or cuda\n";
        return 2;
      }
    } else if (argument == "--max-tp" && index + 1 < argc) {
      max_tp = std::stoi(argv[++index]);
    } else {
      std::cerr << "usage: gpt2_test_tensor_parallel [--device cpu|cuda] [--max-tp 1|2|4]\n";
      return 2;
    }
  }
  try {
    const gpt2::ModelConfig tiny = gpt2_test::make_tiny_model(gpt2::Device::CPU).config();
    const int session_widths[] = {2, 4};
    for (int tp : session_widths) {
      std::vector<int> devices(static_cast<std::size_t>(tp), 0);
      gpt2::TensorParallelSession session(tiny, devices, gpt2::Device::CPU);
      CHECK(session.size() == tp);
      CHECK(static_cast<int>(session.devices().size()) == tp);
      for (int rank = 0; rank < tp; ++rank) {
        CHECK(session.devices()[static_cast<std::size_t>(rank)] == devices[static_cast<std::size_t>(rank)]);
      }
    }

    const gpt2::GPT2Model full = biased_model();
    const gpt2::ModelConfig config = full.config();
    gpt2::InferenceEngine reference = make_engine(config, 1, device);
    reference.copy_full_weights(full, device);
    const std::vector<std::int32_t> prompt = {1, 4, 7};
    reference.reset_cache(1);
    const std::vector<float> reference_logits = logits_of(reference, prompt, true);
    reference.reset_collective_count();
    CHECK(reference.collective_count() == 0);

    // GCC 8 (bug 89957) destroys the temporary behind a braced range-for when
    // the loop is inside a try block. The second iteration then sees a garbage
    // size. A named array keeps the values alive.
    const int widths[] = {1, 2, 4};
    for (int tp : widths) {
      if (tp > max_tp) {
        continue;
      }
      gpt2::InferenceEngine engine = make_engine(config, tp, device);
      engine.copy_full_weights(full, device);
      const int local_hidden = config.local_hidden_size(tp);
      const int local_ff = config.local_intermediate_size(tp);
      CHECK(engine.model(0).blocks().front().weights().q_weight.shape()[0] == local_hidden);
      CHECK(engine.model(0).blocks().front().weights().fc_weight.shape()[0] == local_ff);
      CHECK(engine.model(0).blocks().front().weights().proj_weight.shape()[1] == local_ff);
      if (tp > 1) {
        const auto q0 = engine.model(0).blocks().front().weights().q_weight.nbytes();
        const auto q1 = engine.model(1).blocks().front().weights().q_weight.nbytes();
        CHECK(q0 == q1);
        CHECK(q0 * static_cast<std::size_t>(tp) ==
              static_cast<std::size_t>(config.hidden_size * config.hidden_size * static_cast<int>(sizeof(float))));
        CHECK(engine.weight_bytes(1) > 0);
      }
      engine.reset_collective_count();
      engine.reset_cache(1);
      const std::vector<float> cached = logits_of(engine, prompt, true);
      const double cached_error = max_abs(cached, reference_logits);
      std::cout << "tp " << tp << " prefill max_abs " << cached_error << '\n';
      CHECK(cached_error <= 1e-4);
      CHECK(engine.cache_tokens() == static_cast<int>(prompt.size()));
      if (tp > 1) {
        CHECK(engine.collective_count() == static_cast<std::uint64_t>(2 * config.num_layers));
      }
      const std::size_t expected_cache =
          static_cast<std::size_t>(2) * static_cast<std::size_t>(config.num_layers) *
          static_cast<std::size_t>(config.local_num_heads(tp)) * static_cast<std::size_t>(config.max_seq_len) *
          static_cast<std::size_t>(config.head_dim) * sizeof(float);
      CHECK(engine.cache_bytes(0) == expected_cache);
      if (tp > 1) {
        CHECK(engine.cache_bytes(1) == expected_cache);
      }

      gpt2::InferenceEngine plain = make_engine(config, tp, device);
      plain.copy_full_weights(full, device);
      const std::vector<float> uncached = logits_of(plain, prompt, false);
      std::cout << "tp " << tp << " cached_vs_uncached max_abs " << max_abs(cached, uncached) << '\n';
      CHECK(max_abs(cached, uncached) <= 1e-4);

      gpt2::Tensor next(gpt2::Shape{1, 1}, gpt2::DType::INT32, gpt2::Device::CPU);
      const std::int32_t next_id = 3;
      next.copy_from_host(&next_id, sizeof(next_id));
      gpt2::Tensor decode_logits(gpt2::Shape{1, config.vocab_size}, gpt2::DType::FP32, device);
      gpt2::ForwardRequest request;
      request.last_token_only = true;
      engine.forward(next, request, true, decode_logits);
      CHECK(engine.cache_tokens() == static_cast<int>(prompt.size()) + 1);

      gpt2::GenerateRequest generated;
      generated.eos_token_id = config.vocab_size - 1;
      generated.prompt_token_ids = {1, 4, 7};
      generated.max_new_tokens = 3;
      generated.greedy = true;
      const gpt2::GenerateResult first = engine.generate(generated);
      const gpt2::GenerateResult second = engine.generate(generated);
      CHECK(first.sequences == second.sequences);
      CHECK(first.stop_reason == "max_tokens");
      CHECK(first.cache_tokens == 5);
      gpt2::InferenceEngine baseline = make_engine(config, 1, device);
      baseline.copy_full_weights(full, device);
      const gpt2::GenerateResult expected = baseline.generate(generated);
      CHECK(first.sequences == expected.sequences);

      generated.batch_prompts = {{1, 4}, {2, 5}};
      generated.prompt_token_ids.clear();
      generated.max_new_tokens = 2;
      const gpt2::GenerateResult batch = engine.generate(generated);
      const gpt2::GenerateResult batch_expected = baseline.generate(generated);
      CHECK(batch.sequences == batch_expected.sequences);

      generated.batch_prompts.clear();
      generated.prompt_token_ids = {1, 2};
      generated.max_new_tokens = 0;
      const gpt2::GenerateResult none = engine.generate(generated);
      CHECK(none.token_ids.size() == 2);
      CHECK(none.cache_tokens == 0);

      bool overflow = false;
      try {
        std::vector<std::int32_t> full_prompt(static_cast<std::size_t>(config.max_seq_len), 1);
        gpt2::Tensor packed(gpt2::Shape{1, config.max_seq_len}, gpt2::DType::INT32, gpt2::Device::CPU);
        packed.copy_from_host(full_prompt.data(), full_prompt.size() * sizeof(std::int32_t));
        engine.reset_cache(1);
        gpt2::Tensor tail(gpt2::Shape{1, config.vocab_size}, gpt2::DType::FP32, device);
        engine.forward(packed, request, true, tail);
        const std::int32_t extra = 1;
        gpt2::Tensor one(gpt2::Shape{1, 1}, gpt2::DType::INT32, gpt2::Device::CPU);
        one.copy_from_host(&extra, sizeof(extra));
        engine.forward(one, request, true, tail);
      } catch (const std::invalid_argument&) {
        overflow = true;
      }
      CHECK(overflow);
      std::cout << "tp " << tp << " passed\n";
    }
  } catch (const std::exception& ex) {
    std::cerr << "gpt2_test_tensor_parallel: " << ex.what() << '\n';
    return 1;
  }
  if (g_failures != 0) {
    std::cerr << g_failures << " tensor-parallel checks failed\n";
    return 1;
  }
  std::cout << "gpt2_test_tensor_parallel passed\n";
  return 0;
}
