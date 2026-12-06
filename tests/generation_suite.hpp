#pragma once

#include "tiny_model.hpp"

#include "gpt2/inference_engine.hpp"
#include "gpt2/ops.hpp"
#include "gpt2/parallel_context.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace gpt2_generation_test {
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

struct ErrorStats {
  double max_abs = 0.0;
  double sum_abs = 0.0;
  double max_rel = 0.0;
  double sum_sq = 0.0;
  int count = 0;
  bool finite = true;
};

void observe(ErrorStats& stats, float got, float expected) {
  if (!std::isfinite(got) || !std::isfinite(expected)) {
    stats.finite = false;
    stats.max_abs = std::numeric_limits<double>::infinity();
    stats.max_rel = std::numeric_limits<double>::infinity();
    return;
  }
  const double absolute = std::fabs(static_cast<double>(got) - static_cast<double>(expected));
  const double denom = std::max(std::fabs(static_cast<double>(expected)), 1.0);
  stats.max_abs = std::max(stats.max_abs, absolute);
  stats.max_rel = std::max(stats.max_rel, absolute / denom);
  stats.sum_abs += absolute;
  stats.sum_sq += absolute * absolute;
  ++stats.count;
}

void require_close(const std::string& name, const std::vector<float>& got,
                   const std::vector<float>& expected, double atol, double rtol) {
  CHECK(got.size() == expected.size());
  ErrorStats stats;
  const std::size_t count = std::min(got.size(), expected.size());
  for (std::size_t index = 0; index < count; ++index) {
    observe(stats, got[index], expected[index]);
  }
  const double mean = stats.count == 0 ? 0.0 : stats.sum_abs / stats.count;
  std::cout << name << " max_abs " << stats.max_abs << " mean_abs " << mean << " max_rel "
            << stats.max_rel << '\n';
  CHECK(stats.finite);
  CHECK(stats.max_abs <= atol);
  CHECK(stats.max_rel <= rtol);
}

std::vector<float> copy_floats(const gpt2::Tensor& tensor) {
  std::vector<float> values(static_cast<std::size_t>(tensor.numel()));
  tensor.copy_to_host(values.data(), tensor.nbytes());
  return values;
}

std::vector<float> uncached_logits(gpt2::GPT2Model& model, const gpt2::ParallelContext& parallel,
                                   const std::vector<std::int32_t>& tokens, int batch, int seq,
                                   bool last_only) {
  gpt2::Tensor ids(gpt2::Shape{batch, seq}, gpt2::DType::INT32, gpt2::Device::CPU);
  ids.copy_from_host(tokens.data(), tokens.size() * sizeof(std::int32_t));
  const int vocab = model.config().vocab_size;
  gpt2::Tensor logits = last_only
                            ? gpt2::Tensor(gpt2::Shape{batch, vocab}, gpt2::DType::FP32,
                                           model.token_embedding().device())
                            : gpt2::Tensor(gpt2::Shape{batch, seq, vocab}, gpt2::DType::FP32,
                                           model.token_embedding().device());
  gpt2::ForwardRequest request;
  request.last_token_only = last_only;
  model.forward(parallel, ids, request, nullptr, logits);
  return copy_floats(logits);
}

std::vector<float> last_rows(const std::vector<float>& full, int batch, int seq, int vocab) {
  std::vector<float> rows(static_cast<std::size_t>(batch * vocab));
  for (int row = 0; row < batch; ++row) {
    const std::size_t source =
        static_cast<std::size_t>((row * seq + (seq - 1)) * vocab);
    for (int id = 0; id < vocab; ++id) {
      rows[static_cast<std::size_t>(row * vocab + id)] = full[source + static_cast<std::size_t>(id)];
    }
  }
  return rows;
}

void test_cached_matches_uncached(gpt2::Device device) {
  gpt2::GPT2Model model = gpt2_test::make_tiny_model(device);
  const gpt2::ModelConfig config = model.config();
  gpt2::ParallelContext parallel(1, 0, 0);
  const int batch = 2;
  const int prompt = 3;
  const int vocab = config.vocab_size;
  // Same-implementation comparison. CPU reductions match per output element.
  // CUDA may pick another cuBLAS kernel when the cached key length changes the
  // GEMM shape. 1e-4 is the synthetic forward ceiling and is not a Phase 3
  // Hugging Face tolerance.
  const double atol = 1e-4;
  const double rtol = 1e-4;
  std::vector<std::vector<std::int32_t>> rows = {{1, 2, 3}, {4, 5, 6}};
  const std::vector<std::int32_t> continuation = {7, 8};
  auto flatten = [](const std::vector<std::vector<std::int32_t>>& table) {
    std::vector<std::int32_t> flat;
    for (const std::vector<std::int32_t>& row : table) {
      flat.insert(flat.end(), row.begin(), row.end());
    }
    return flat;
  };
  std::vector<std::int32_t> tokens = flatten(rows);
  gpt2::KVCache cache(config, 1, batch);
  cache.allocate(device);
  gpt2::Tensor ids(gpt2::Shape{batch, prompt}, gpt2::DType::INT32, gpt2::Device::CPU);
  ids.copy_from_host(tokens.data(), tokens.size() * sizeof(std::int32_t));
  gpt2::Tensor prefill(gpt2::Shape{batch, prompt, vocab}, gpt2::DType::FP32, device);
  model.forward(parallel, ids, &cache, prefill);
  CHECK(cache.tokens_cached() == prompt);
  require_close("prefill", copy_floats(prefill),
                uncached_logits(model, parallel, tokens, batch, prompt, false), atol, rtol);

  for (std::size_t step_index = 0; step_index < continuation.size(); ++step_index) {
    rows[0].push_back(continuation[step_index]);
    rows[1].push_back(static_cast<std::int32_t>(continuation[step_index] + 3));
    const std::vector<std::int32_t> grown = flatten(rows);
    const int seq = static_cast<int>(rows[0].size());
    std::vector<std::int32_t> step_tokens = {rows[0].back(), rows[1].back()};
    gpt2::Tensor step(gpt2::Shape{batch, 1}, gpt2::DType::INT32, gpt2::Device::CPU);
    step.copy_from_host(step_tokens.data(), step_tokens.size() * sizeof(std::int32_t));
    gpt2::Tensor decoded(gpt2::Shape{batch, vocab}, gpt2::DType::FP32, device);
    gpt2::ForwardRequest request;
    request.last_token_only = true;
    model.forward(parallel, step, request, &cache, decoded);
    CHECK(cache.tokens_cached() == seq);
    CHECK(seq < config.max_seq_len);
    require_close("decode_" + std::to_string(seq), copy_floats(decoded),
                  last_rows(uncached_logits(model, parallel, grown, batch, seq, false), batch, seq,
                            vocab),
                  atol, rtol);
  }
  CHECK(cache.tokens_cached() == prompt + static_cast<int>(continuation.size()));

  const std::vector<float> first = copy_floats(prefill);
  cache.reset();
  model.forward(parallel, ids, &cache, prefill);
  require_close("reset_prefill", copy_floats(prefill), first, 0.0, 0.0);

  std::vector<std::int32_t> long_prompt(static_cast<std::size_t>(6), 2);
  long_prompt[1] = 5;
  long_prompt[4] = 7;
  gpt2::KVCache near(config, 1, 1);
  near.allocate(device);
  gpt2::Tensor long_ids(gpt2::Shape{1, 6}, gpt2::DType::INT32, gpt2::Device::CPU);
  long_ids.copy_from_host(long_prompt.data(), long_prompt.size() * sizeof(std::int32_t));
  gpt2::Tensor long_logits(gpt2::Shape{1, 6, vocab}, gpt2::DType::FP32, device);
  model.forward(parallel, long_ids, &near, long_logits);
  std::vector<std::int32_t> extended = long_prompt;
  for (int extra = 0; extra < 2; ++extra) {
    const std::int32_t token = static_cast<std::int32_t>(extra + 3);
    extended.push_back(token);
    gpt2::Tensor one(gpt2::Shape{1, 1}, gpt2::DType::INT32, gpt2::Device::CPU);
    one.copy_from_host(&token, sizeof(token));
    gpt2::Tensor one_logits(gpt2::Shape{1, vocab}, gpt2::DType::FP32, device);
    gpt2::ForwardRequest request;
    request.last_token_only = true;
    model.forward(parallel, one, request, &near, one_logits);
    require_close("near_capacity_" + std::to_string(extended.size()), copy_floats(one_logits),
                  last_rows(uncached_logits(model, parallel, extended, 1,
                                            static_cast<int>(extended.size()), false),
                            1, static_cast<int>(extended.size()), vocab),
                  atol, rtol);
  }
  CHECK(near.tokens_cached() == config.max_seq_len);
}

std::vector<int> uncached_greedy(gpt2::GPT2Model& model, const gpt2::ParallelContext& parallel,
                                 const std::vector<int>& prompt, int max_new, int eos,
                                 bool stop_on_eos) {
  std::vector<int> sequence = prompt;
  const gpt2::Device device = model.token_embedding().device();
  for (int step = 0; step < max_new; ++step) {
    std::vector<std::int32_t> tokens(sequence.begin(), sequence.end());
    const std::vector<float> logits =
        uncached_logits(model, parallel, tokens, 1, static_cast<int>(tokens.size()), true);
    gpt2::Tensor scores(gpt2::Shape{1, model.config().vocab_size}, gpt2::DType::FP32, device);
    scores.copy_from_host(logits.data(), logits.size() * sizeof(float));
    gpt2::Tensor picked(gpt2::Shape{1}, gpt2::DType::INT32, device);
    gpt2::greedy_sample(static_cast<const float*>(scores.data()),
                        static_cast<std::int32_t*>(picked.data()), 1, model.config().vocab_size,
                        device, nullptr);
    std::int32_t token = 0;
    picked.copy_to_host(&token, sizeof(token));
    sequence.push_back(token);
    if (stop_on_eos && token == eos) {
      break;
    }
  }
  return sequence;
}

gpt2::InferenceEngine engine_with(gpt2::Device device) {
  gpt2::InferenceEngine engine(gpt2_test::tiny_config(), gpt2::ParallelContext(1, 0, 0));
  gpt2::GPT2Model donor = gpt2_test::make_tiny_model(device);
  engine.model() = std::move(donor);
  return engine;
}

void test_generation(gpt2::Device device) {
  gpt2::InferenceEngine engine = engine_with(device);
  gpt2::ParallelContext parallel(1, 0, 0);
  gpt2::GenerateRequest request;
  request.prompt_token_ids = {1, 4, 6};
  request.max_new_tokens = 4;
  request.greedy = true;
  request.stop_on_eos = false;
  const gpt2::GenerateResult first = engine.generate(request);
  const gpt2::GenerateResult second = engine.generate(request);
  CHECK(first.generated_counts.size() == 1);
  CHECK(first.generated_counts[0] == 4);
  CHECK(static_cast<int>(first.token_ids.size()) == 7);
  CHECK(first.sequences[0] == first.token_ids);
  CHECK(first.stop_reason == "max_tokens");
  CHECK(first.cache_capacity == 8);
  CHECK(first.cache_tokens == 6);
  CHECK(second.token_ids == first.token_ids);
  const std::vector<int> reference =
      uncached_greedy(engine.model(), parallel, request.prompt_token_ids, 4, 0, false);
  CHECK(first.token_ids == reference);

  request.max_new_tokens = 1;
  const gpt2::GenerateResult one = engine.generate(request);
  CHECK(one.generated_counts[0] == 1);
  CHECK(one.cache_tokens == static_cast<int>(request.prompt_token_ids.size()));
  CHECK(one.token_ids.back() == first.token_ids[request.prompt_token_ids.size()]);

  request.max_new_tokens = 0;
  const gpt2::GenerateResult none = engine.generate(request);
  CHECK(none.generated_counts[0] == 0);
  CHECK(none.token_ids == request.prompt_token_ids);
  CHECK(none.cache_tokens == 0);
  CHECK(none.stop_reason == "max_tokens");

  request.max_new_tokens = 5;
  request.stop_on_eos = true;
  request.eos_token_id = first.token_ids[request.prompt_token_ids.size()];
  const gpt2::GenerateResult stopped = engine.generate(request);
  CHECK(stopped.generated_counts[0] == 1);
  CHECK(stopped.stop_reason == "eos");
  CHECK(stopped.cache_tokens == static_cast<int>(request.prompt_token_ids.size()));

  request.stop_on_eos = false;
  const gpt2::GenerateResult ignored = engine.generate(request);
  CHECK(ignored.generated_counts[0] == 5);
  CHECK(ignored.token_ids[request.prompt_token_ids.size()] == request.eos_token_id);

  request.greedy = false;
  request.temperature = 0.8f;
  request.seed = 11;
  request.max_new_tokens = 3;
  request.stop_on_eos = false;
  const gpt2::GenerateResult sample_a = engine.generate(request);
  const gpt2::GenerateResult sample_b = engine.generate(request);
  CHECK(sample_a.token_ids == sample_b.token_ids);
  bool seed_changes = false;
  const std::uint64_t seeds[] = {1ull, 2ull, 9ull, 27ull};
  for (std::uint64_t seed : seeds) {
    request.seed = seed;
    if (engine.generate(request).token_ids != sample_a.token_ids) {
      seed_changes = true;
    }
  }
  CHECK(seed_changes);

  gpt2::GenerateRequest batch_request;
  batch_request.batch_prompts = {{1, 2, 3}, {4, 5, 6}};
  batch_request.max_new_tokens = 1;
  batch_request.stop_on_eos = false;
  const gpt2::GenerateResult distinct = engine.generate(batch_request);
  CHECK(distinct.sequences.size() == 2);
  CHECK(distinct.sequences[0].back() != distinct.sequences[1].back());
  batch_request.max_new_tokens = 3;
  batch_request.stop_on_eos = true;
  batch_request.eos_token_id = distinct.sequences[0].back();
  const gpt2::GenerateResult mixed = engine.generate(batch_request);
  CHECK(mixed.generated_counts[0] == 1);
  CHECK(mixed.generated_counts[1] > 1);
  CHECK(static_cast<int>(mixed.sequences[0].size()) == 4);
  CHECK(mixed.sequences[0].back() == batch_request.eos_token_id);

  bool rejected = false;
  request = gpt2::GenerateRequest{};
  request.prompt_token_ids = {1, 99};
  request.max_new_tokens = 1;
  try {
    engine.generate(request);
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  CHECK(rejected);
  rejected = false;
  request.prompt_token_ids = {1, 2};
  request.greedy = false;
  request.temperature = 0.f;
  try {
    engine.generate(request);
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  CHECK(rejected);
  rejected = false;
  request.greedy = true;
  request.max_new_tokens = 8;
  try {
    engine.generate(request);
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  CHECK(rejected);
  rejected = false;
  batch_request.batch_prompts = {{1, 2}, {3}};
  try {
    engine.generate(batch_request);
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  CHECK(rejected);
}

}  // namespace

inline int run_generation_suite(gpt2::Device device) {
  try {
    test_cached_matches_uncached(device);
    test_cached_matches_uncached(device);
    test_generation(device);
  } catch (const std::exception& ex) {
    std::cerr << "generation suite exception: " << ex.what() << '\n';
    return 1;
  }
  if (g_failures != 0) {
    std::cerr << g_failures << " generation checks failed\n";
    return 1;
  }
  std::cout << "gpt2_test_generation passed on " << (device == gpt2::Device::CUDA ? "cuda" : "cpu")
            << '\n';
  return 0;
}

}  // namespace gpt2_generation_test
