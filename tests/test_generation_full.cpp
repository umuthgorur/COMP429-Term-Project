#include "gpt2/inference_engine.hpp"
#include "gpt2/ops.hpp"
#include "gpt2/parallel_context.hpp"
#include "gpt2/weight_loader.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(GPT2_HAS_CUDA)
#include "gpt2/cuda_check.hpp"
#endif

// Cached versus uncached on the real GPT-2 checkpoint.
// Limits were chosen before the VALAR run. They are tighter than the Phase 3
// Hugging Face logit limits (max abs 5e-3, max rel 1e-3) and only cover the
// difference between two calls of this implementation.

namespace {

constexpr double kAbsTol = 1e-3;
constexpr double kRelTol = 1e-4;
constexpr double kMeanTol = 2e-4;

int g_failures = 0;

#define CHECK(condition)                                                                 \
  do {                                                                                   \
    if (!(condition)) {                                                                  \
      std::cerr << "CHECK failed: " << #condition << " at " << __FILE__ << ":"         \
                << __LINE__ << '\n';                                                     \
      ++g_failures;                                                                      \
    }                                                                                    \
  } while (0)

void usage() {
  std::cerr << "usage: gpt2_test_generation_full --weights DIR [--device cpu|cuda] "
               "[--cuda-device N] [--hf-reference FILE]\n";
}

struct Stats {
  double max_abs = 0.0;
  double sum_abs = 0.0;
  double max_rel = 0.0;
  int count = 0;
  bool finite = true;
};

void observe(Stats& stats, float got, float expected) {
  if (!std::isfinite(got) || !std::isfinite(expected)) {
    stats.finite = false;
    stats.max_abs = std::numeric_limits<double>::infinity();
    stats.max_rel = std::numeric_limits<double>::infinity();
    return;
  }
  const double absolute = std::fabs(static_cast<double>(got) - static_cast<double>(expected));
  stats.max_abs = std::max(stats.max_abs, absolute);
  stats.max_rel = std::max(stats.max_rel, absolute / std::max(std::fabs(static_cast<double>(expected)), 1.0));
  stats.sum_abs += absolute;
  ++stats.count;
}

void require_close(const std::string& name, const std::vector<float>& got,
                   const std::vector<float>& expected) {
  CHECK(got.size() == expected.size());
  Stats stats;
  for (std::size_t index = 0; index < std::min(got.size(), expected.size()); ++index) {
    observe(stats, got[index], expected[index]);
  }
  const double mean = stats.count == 0 ? 0.0 : stats.sum_abs / stats.count;
  std::cout << name << " max_abs " << stats.max_abs << " mean_abs " << mean << " max_rel "
            << stats.max_rel << '\n';
  CHECK(stats.finite);
  CHECK(stats.max_abs <= kAbsTol);
  CHECK(stats.max_rel <= kRelTol);
  CHECK(mean <= kMeanTol);
}

std::vector<float> forward_last(gpt2::GPT2Model& model, const gpt2::ParallelContext& parallel,
                                const std::vector<std::int32_t>& tokens, gpt2::KVCache* cache) {
  const int seq = static_cast<int>(tokens.size());
  const int vocab = model.config().vocab_size;
  const gpt2::Device device = model.token_embedding().device();
  gpt2::Tensor ids(gpt2::Shape{1, seq}, gpt2::DType::INT32, gpt2::Device::CPU);
  ids.copy_from_host(tokens.data(), tokens.size() * sizeof(std::int32_t));
  gpt2::ForwardRequest request;
  request.last_token_only = cache == nullptr || seq == 1;
  gpt2::Tensor logits(gpt2::Shape{1, request.last_token_only ? 1 : seq, vocab}, gpt2::DType::FP32,
                      device);
  if (request.last_token_only) {
    logits = gpt2::Tensor(gpt2::Shape{1, vocab}, gpt2::DType::FP32, device);
  }
  model.forward(parallel, ids, request, cache, logits);
  std::vector<float> host(static_cast<std::size_t>(logits.numel()));
  logits.copy_to_host(host.data(), logits.nbytes());
  if (!request.last_token_only) {
    host.erase(host.begin(), host.end() - vocab);
  }
  return host;
}

int greedy_id(gpt2::Device device, const std::vector<float>& logits) {
  gpt2::Tensor scores(gpt2::Shape{1, static_cast<std::int64_t>(logits.size())}, gpt2::DType::FP32,
                      device);
  scores.copy_from_host(logits.data(), logits.size() * sizeof(float));
  gpt2::Tensor picked(gpt2::Shape{1}, gpt2::DType::INT32, device);
  gpt2::greedy_sample(static_cast<const float*>(scores.data()),
                      static_cast<std::int32_t*>(picked.data()), 1, static_cast<int>(logits.size()),
                      device, nullptr);
  std::int32_t token = 0;
  picked.copy_to_host(&token, sizeof(token));
  return token;
}

std::vector<int> read_hf_tokens(const std::string& path) {
  std::ifstream input(path);
  if (!input) {
    throw std::runtime_error("could not open " + path);
  }
  std::string line;
  std::vector<int> tokens;
  while (std::getline(input, line)) {
    std::stringstream row(line);
    std::string kind;
    row >> kind;
    if (kind != "generated") {
      continue;
    }
    int token = 0;
    while (row >> token) {
      tokens.push_back(token);
    }
  }
  if (tokens.empty()) {
    throw std::runtime_error("hugging face reference has no generated tokens");
  }
  return tokens;
}

}  // namespace

int main(int argc, char** argv) {
  std::string weights = "weights/gpt2";
  std::string device_text = "cpu";
  std::string hf_reference;
  int cuda_device = 0;
  try {
    for (int index = 1; index < argc; ++index) {
      const std::string argument = argv[index];
      auto value = [&]() {
        if (index + 1 >= argc) {
          throw std::invalid_argument("missing value");
        }
        return std::string(argv[++index]);
      };
      if (argument == "--weights") {
        weights = value();
      } else if (argument == "--device") {
        device_text = value();
      } else if (argument == "--cuda-device") {
        cuda_device = std::stoi(value());
      } else if (argument == "--hf-reference") {
        hf_reference = value();
      } else if (argument == "--help") {
        usage();
        return 0;
      } else {
        throw std::invalid_argument("unknown argument " + argument);
      }
    }
    if (device_text != "cpu" && device_text != "cuda") {
      usage();
      return 2;
    }
    const gpt2::Device device = device_text == "cuda" ? gpt2::Device::CUDA : gpt2::Device::CPU;
    gpt2::ParallelContext parallel(1, 0, cuda_device);
    if (device == gpt2::Device::CUDA) {
      parallel.bind_device();
    }
    gpt2::InferenceEngine engine(gpt2::ModelConfig::gpt2_small(), gpt2::ParallelContext(1, 0, cuda_device));
    const gpt2::LoadReport report =
        gpt2::WeightLoader(weights).load(engine.model(), parallel, device);
    std::cout << "source_revision " << report.source_revision << '\n';
    CHECK(report.source_revision == "607a30d783dfa663caf39e06633721c8d4cfcd7e");

    const std::vector<std::int32_t> prompt = {15496, 995};
    gpt2::KVCache cache(engine.model().config(), 1, 1);
    cache.allocate(device);
    const std::vector<float> cached_prefill = forward_last(engine.model(), parallel, prompt, &cache);
    const std::vector<float> plain_prefill = forward_last(engine.model(), parallel, prompt, nullptr);
    require_close("prefill", cached_prefill, plain_prefill);
    CHECK(cache.tokens_cached() == 2);

    std::vector<std::int32_t> sequence = prompt;
    for (int step = 0; step < 3; ++step) {
      const int token = greedy_id(device, forward_last(engine.model(), parallel, sequence, nullptr));
      sequence.push_back(static_cast<std::int32_t>(token));
      const std::vector<std::int32_t> one = {sequence.back()};
      gpt2::Tensor ids(gpt2::Shape{1, 1}, gpt2::DType::INT32, gpt2::Device::CPU);
      ids.copy_from_host(one.data(), sizeof(std::int32_t));
      gpt2::Tensor logits(gpt2::Shape{1, engine.model().config().vocab_size}, gpt2::DType::FP32,
                          device);
      gpt2::ForwardRequest request;
      request.last_token_only = true;
      engine.model().forward(parallel, ids, request, &cache, logits);
      std::vector<float> decoded(static_cast<std::size_t>(logits.numel()));
      logits.copy_to_host(decoded.data(), logits.nbytes());
      require_close("decode_" + std::to_string(step + 1), decoded,
                    forward_last(engine.model(), parallel, sequence, nullptr));
      CHECK(cache.tokens_cached() == static_cast<int>(sequence.size()));
    }

    gpt2::GenerateRequest request;
    request.prompt_token_ids = {15496, 995};
    request.max_new_tokens = 4;
    request.greedy = true;
    request.stop_on_eos = false;
    const gpt2::GenerateResult generated = engine.generate(request);
    CHECK(generated.generated_counts[0] == 4);
    CHECK(generated.cache_tokens == 5);
    CHECK(generated.stop_reason == "max_tokens");
    std::vector<int> manual = request.prompt_token_ids;
    for (int step = 0; step < 4; ++step) {
      std::vector<std::int32_t> tokens(manual.begin(), manual.end());
      manual.push_back(greedy_id(device, forward_last(engine.model(), parallel, tokens, nullptr)));
    }
    CHECK(generated.token_ids == manual);

    if (!hf_reference.empty()) {
      const std::vector<int> hf = read_hf_tokens(hf_reference);
      const std::size_t count = std::min(hf.size(), static_cast<std::size_t>(4));
      bool match = true;
      for (std::size_t index = 0; index < count; ++index) {
        const int got = generated.token_ids[request.prompt_token_ids.size() + index];
        std::cout << "hf_token " << index << " got " << got << " ref " << hf[index] << '\n';
        match = match && got == hf[index];
      }
      CHECK(match);
    }
  } catch (const std::exception& ex) {
    std::cerr << "gpt2_test_generation_full: " << ex.what() << '\n';
    return 1;
  }
  if (g_failures != 0) {
    std::cerr << g_failures << " generation full checks failed\n";
    return 1;
  }
  std::cout << "gpt2_test_generation_full passed\n";
  return 0;
}
