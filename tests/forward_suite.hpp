#pragma once

// Shared Phase 3 checks. The host test calls this on CPU. The CUDA test calls
// it on CUDA. Reference values come from scripts/generate_forward_reference.py.

#include "gpt2/errors.hpp"
#include "gpt2/forward.hpp"
#include "gpt2/kv_cache.hpp"
#include "gpt2/model.hpp"
#include "gpt2/ops.hpp"
#include "gpt2/parallel_context.hpp"
#include "gpt2/weights.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace gpt2_forward_test {
namespace {

int g_failures = 0;

void check(bool condition, const char* expression, const char* file, int line) {
  if (!condition) {
    std::cerr << "CHECK failed: " << expression << " at " << file << ":" << line << '\n';
    ++g_failures;
  }
}

#define CHECK(condition) check((condition), #condition, __FILE__, __LINE__)

struct ErrorStats {
  double max_abs = 0.0;
  double mean_abs = 0.0;
  double max_rel = 0.0;
  bool finite = true;
  std::size_t count = 0;
};

void observe(ErrorStats& stats, float got, float expected) {
  if (!std::isfinite(got) || !std::isfinite(expected)) {
    stats.finite = false;
    // std::max(0, NaN) stays 0, which would hide the bad value behind max_abs 0.
    stats.max_abs = std::numeric_limits<double>::infinity();
    stats.max_rel = std::numeric_limits<double>::infinity();
    return;
  }
  const double absolute = std::fabs(static_cast<double>(got) - static_cast<double>(expected));
  const double denom = std::max(1.0, std::fabs(static_cast<double>(expected)));
  stats.max_abs = std::max(stats.max_abs, absolute);
  stats.max_rel = std::max(stats.max_rel, absolute / denom);
  stats.mean_abs += absolute;
  ++stats.count;
}

void finish(ErrorStats& stats) {
  if (stats.count > 0) {
    stats.mean_abs /= static_cast<double>(stats.count);
  }
}

void report(const std::string& name, const ErrorStats& stats, double atol, double rtol) {
  std::cout << name << " max_abs " << stats.max_abs << " mean_abs " << stats.mean_abs
            << " max_rel " << stats.max_rel << '\n';
  CHECK(stats.finite);
  CHECK(stats.max_abs <= atol);
  CHECK(stats.max_rel <= rtol);
}

float hex_float(const std::string& text) {
  const unsigned long bits = std::stoul(text, nullptr, 16);
  float value = 0.f;
  const std::uint32_t pattern = static_cast<std::uint32_t>(bits);
  std::memcpy(&value, &pattern, sizeof(value));
  return value;
}

struct CaseData {
  std::string name;
  int batch = 0;
  int seq = 0;
  std::vector<int> token;
  std::vector<int> position;
  std::map<std::string, std::vector<float>> arrays;
};

struct Fixture {
  std::map<std::string, std::vector<float>> arrays;
  std::vector<CaseData> cases;
};

std::vector<float> parse_floats(std::istringstream& row) {
  std::vector<float> values;
  std::string token;
  while (row >> token) {
    values.push_back(hex_float(token));
  }
  return values;
}

Fixture load_fixture(const std::string& path) {
  std::ifstream input(path);
  if (!input) {
    throw std::runtime_error("could not open forward fixture " + path);
  }
  Fixture fixture;
  CaseData* current = nullptr;
  std::string line;
  while (std::getline(input, line)) {
    if (!line.empty() && line.back() == '\r') {
      line.pop_back();
    }
    if (line.empty() || line[0] == '#') {
      continue;
    }
    std::istringstream row(line);
    std::string kind;
    row >> kind;
    if (kind == "end") {
      if (current != nullptr) {
        fixture.cases.push_back(std::move(*current));
        delete current;
        current = nullptr;
      } else {
        break;
      }
      continue;
    }
    if (kind == "case") {
      current = new CaseData();
      row >> current->name;
      continue;
    }
    if (kind == "int") {
      std::string name;
      row >> name;
      std::vector<int> values;
      int value = 0;
      while (row >> value) {
        values.push_back(value);
      }
      if (current == nullptr) {
        continue;
      }
      if (name == "batch") {
        current->batch = values.at(0);
      } else if (name == "seq") {
        current->seq = values.at(0);
      } else if (name == "token") {
        current->token = values;
      } else if (name == "position") {
        current->position = values;
      }
      continue;
    }
    if (kind == "weight" || kind == "float") {
      std::string name;
      row >> name;
      std::vector<float> values = parse_floats(row);
      if (current != nullptr) {
        current->arrays[name] = std::move(values);
      } else {
        fixture.arrays[name] = std::move(values);
      }
    }
  }
  delete current;
  return fixture;
}

gpt2::Tensor fp32_tensor(const std::vector<float>& values, gpt2::Shape shape, gpt2::Device device) {
  if (values.size() != static_cast<std::size_t>(shape.numel())) {
    throw std::runtime_error("fixture tensor size does not match its shape");
  }
  gpt2::Tensor tensor(std::move(shape), gpt2::DType::FP32, device);
  tensor.copy_from_host(values.data(), values.size() * sizeof(float));
  return tensor;
}

gpt2::Tensor vector_tensor(const std::vector<float>& values, gpt2::Device device) {
  return fp32_tensor(values, gpt2::Shape{static_cast<std::int64_t>(values.size())}, device);
}

gpt2::ModelConfig synthetic_config() {
  gpt2::ModelConfig config;
  config.vocab_size = 7;
  config.max_seq_len = 6;
  config.hidden_size = 8;
  config.num_layers = 2;
  config.num_heads = 2;
  config.head_dim = 4;
  config.intermediate_size = 16;
  config.layer_norm_eps = hex_float("3727c5ac");
  config.gelu = gpt2::GeluType::TanhApprox;
  config.use_bias = true;
  config.tie_word_embeddings = true;
  config.validate(1);
  return config;
}

const std::vector<float>& need(const std::map<std::string, std::vector<float>>& arrays,
                               const std::string& name) {
  const auto found = arrays.find(name);
  if (found == arrays.end()) {
    throw std::runtime_error("missing fixture array " + name);
  }
  return found->second;
}

gpt2::GPT2Model make_model(const Fixture& fixture, gpt2::Device device) {
  const gpt2::ModelConfig config = synthetic_config();
  gpt2::GPT2Model model(config);
  gpt2::ModelWeights weights;
  weights.token_embedding =
      fp32_tensor(need(fixture.arrays, "wte"), gpt2::Shape{config.vocab_size, config.hidden_size}, device);
  weights.position_embedding = fp32_tensor(need(fixture.arrays, "wpe"),
                                           gpt2::Shape{config.max_seq_len, config.hidden_size}, device);
  weights.final_ln_weight = vector_tensor(need(fixture.arrays, "ln_f.weight"), device);
  weights.final_ln_bias = vector_tensor(need(fixture.arrays, "ln_f.bias"), device);
  weights.blocks.resize(static_cast<std::size_t>(config.num_layers));
  for (int layer = 0; layer < config.num_layers; ++layer) {
    const std::string prefix = "block.0" + std::to_string(layer) + ".";
    gpt2::TransformerBlockWeights& block = weights.blocks[static_cast<std::size_t>(layer)];
    block.ln1_weight = vector_tensor(need(fixture.arrays, prefix + "ln_1.weight"), device);
    block.ln1_bias = vector_tensor(need(fixture.arrays, prefix + "ln_1.bias"), device);
    block.q_weight = fp32_tensor(need(fixture.arrays, prefix + "q.weight"),
                                 gpt2::Shape{config.hidden_size, config.hidden_size}, device);
    block.q_bias = vector_tensor(need(fixture.arrays, prefix + "q.bias"), device);
    block.k_weight = fp32_tensor(need(fixture.arrays, prefix + "k.weight"),
                                 gpt2::Shape{config.hidden_size, config.hidden_size}, device);
    block.k_bias = vector_tensor(need(fixture.arrays, prefix + "k.bias"), device);
    block.v_weight = fp32_tensor(need(fixture.arrays, prefix + "v.weight"),
                                 gpt2::Shape{config.hidden_size, config.hidden_size}, device);
    block.v_bias = vector_tensor(need(fixture.arrays, prefix + "v.bias"), device);
    block.attn_proj_weight = fp32_tensor(need(fixture.arrays, prefix + "attn_proj.weight"),
                                         gpt2::Shape{config.hidden_size, config.hidden_size}, device);
    block.attn_proj_bias = vector_tensor(need(fixture.arrays, prefix + "attn_proj.bias"), device);
    block.ln2_weight = vector_tensor(need(fixture.arrays, prefix + "ln_2.weight"), device);
    block.ln2_bias = vector_tensor(need(fixture.arrays, prefix + "ln_2.bias"), device);
    block.fc_weight = fp32_tensor(need(fixture.arrays, prefix + "fc.weight"),
                                  gpt2::Shape{config.intermediate_size, config.hidden_size}, device);
    block.fc_bias = vector_tensor(need(fixture.arrays, prefix + "fc.bias"), device);
    block.proj_weight = fp32_tensor(need(fixture.arrays, prefix + "proj.weight"),
                                    gpt2::Shape{config.hidden_size, config.intermediate_size}, device);
    block.proj_bias = vector_tensor(need(fixture.arrays, prefix + "proj.bias"), device);
  }
  model.adopt_loaded_weights(std::move(weights));
  return model;
}

std::vector<float> to_host(const gpt2::Tensor& tensor) {
  std::vector<float> values(static_cast<std::size_t>(tensor.numel()));
  tensor.copy_to_host(values.data(), tensor.nbytes());
  return values;
}

void compare(const std::string& name, const std::vector<float>& got, const std::vector<float>& expected,
             double atol, double rtol) {
  CHECK(got.size() == expected.size());
  ErrorStats stats;
  const std::size_t count = std::min(got.size(), expected.size());
  for (std::size_t index = 0; index < count; ++index) {
    observe(stats, got[index], expected[index]);
  }
  finish(stats);
  report(name, stats, atol, rtol);
}

void test_layout(const Fixture& fixture, gpt2::Device device) {
  const std::vector<float>& input = need(fixture.arrays, "layout_in");
  const std::vector<float>& expected = need(fixture.arrays, "layout_heads");
  gpt2::Tensor token_major = fp32_tensor(input, gpt2::Shape{2, 3, 8}, device);
  gpt2::Tensor head_major(gpt2::Shape{2, 2, 3, 4}, gpt2::DType::FP32, device);
  gpt2::Tensor merged(gpt2::Shape{2, 3, 8}, gpt2::DType::FP32, device);
  gpt2::split_heads(static_cast<const float*>(token_major.data()),
                    static_cast<float*>(head_major.data()), 2, 3, 2, 4, device);
  compare("layout_split", to_host(head_major), expected, 0.0, 0.0);
  gpt2::merge_heads(static_cast<const float*>(head_major.data()), static_cast<float*>(merged.data()),
                    2, 3, 2, 4, device);
  compare("layout_roundtrip", to_host(merged), input, 0.0, 0.0);

  std::vector<float> rows(2 * 4 * 3);
  for (int b = 0; b < 2; ++b) {
    for (int s = 0; s < 4; ++s) {
      for (int h = 0; h < 3; ++h) {
        rows[static_cast<std::size_t>((b * 4 + s) * 3 + h)] =
            static_cast<float>(b * 100 + s * 10 + h);
      }
    }
  }
  gpt2::Tensor gathered_src = fp32_tensor(rows, gpt2::Shape{2, 4, 3}, device);
  gpt2::Tensor gathered(gpt2::Shape{2, 3}, gpt2::DType::FP32, device);
  const int gather_tokens[] = {0, 2, 3};
  for (int token : gather_tokens) {
    gpt2::gather_token(static_cast<const float*>(gathered_src.data()),
                       static_cast<float*>(gathered.data()), 2, 4, 3, token, device);
    const std::vector<float> got = to_host(gathered);
    for (int b = 0; b < 2; ++b) {
      for (int h = 0; h < 3; ++h) {
        CHECK(got[static_cast<std::size_t>(b * 3 + h)] ==
              static_cast<float>(b * 100 + token * 10 + h));
      }
    }
  }

  std::vector<float> distinct(2 * 3 * 2 * 4);
  for (int b = 0; b < 2; ++b) {
    for (int s = 0; s < 3; ++s) {
      for (int head = 0; head < 2; ++head) {
        for (int dim = 0; dim < 4; ++dim) {
          const int hidden = head * 4 + dim;
          distinct[static_cast<std::size_t>((b * 3 + s) * 8 + hidden)] =
              static_cast<float>(b * 1000 + s * 100 + head * 10 + dim);
        }
      }
    }
  }
  gpt2::Tensor source = fp32_tensor(distinct, gpt2::Shape{2, 3, 8}, device);
  gpt2::Tensor split(gpt2::Shape{2, 2, 3, 4}, gpt2::DType::FP32, device);
  gpt2::split_heads(static_cast<const float*>(source.data()), static_cast<float*>(split.data()), 2, 3,
                    2, 4, device);
  const std::vector<float> got = to_host(split);
  for (int b = 0; b < 2; ++b) {
    for (int head = 0; head < 2; ++head) {
      for (int s = 0; s < 3; ++s) {
        for (int dim = 0; dim < 4; ++dim) {
          const std::size_t index =
              static_cast<std::size_t>(((b * 2 + head) * 3 + s) * 4 + dim);
          CHECK(got[index] == static_cast<float>(b * 1000 + s * 100 + head * 10 + dim));
        }
      }
    }
  }
}

void test_batched_gemm(gpt2::Device device) {
  const float a_values[] = {1.f, 2.f, 3.f, 4.f, 5.f, 6.f, -1.f, 0.5f, 2.f, 0.f, 1.f, 3.f};
  const float b_values[] = {1.f, 0.f, -1.f, 2.f, 0.5f, 4.f, 3.f, 1.f, 0.f, -2.f, 1.f, 0.25f};
  gpt2::Tensor a = fp32_tensor(std::vector<float>(a_values, a_values + 12), gpt2::Shape{2, 2, 3}, device);
  gpt2::Tensor b = fp32_tensor(std::vector<float>(b_values, b_values + 12), gpt2::Shape{2, 2, 3}, device);
  gpt2::Tensor c(gpt2::Shape{2, 2, 2}, gpt2::DType::FP32, device);
  gpt2::CublasHandle* handle = nullptr;
  std::unique_ptr<gpt2::CublasHandle> owned;
  if (device == gpt2::Device::CUDA) {
    owned.reset(new gpt2::CublasHandle());
    handle = owned.get();
  }
  gpt2::gemm_strided_batched(2, 2, 2, 3, static_cast<const float*>(a.data()), gpt2::Transpose::No, 6,
                            static_cast<const float*>(b.data()), gpt2::Transpose::Yes, 6,
                            static_cast<float*>(c.data()), 4, 1.f, 0.f, device, handle);
  const float* a_host = a_values;
  const float* b_host = b_values;
  float single[8];
  for (int index = 0; index < 2; ++index) {
    gpt2::gemm(2, 2, 3, a_host + index * 6, gpt2::Transpose::No, b_host + index * 6,
               gpt2::Transpose::Yes, single + index * 4, 1.f, 0.f, gpt2::Device::CPU, nullptr);
  }
  const double tol = device == gpt2::Device::CPU ? 0.0 : 1e-5;
  compare("gemm_strided", to_host(c), std::vector<float>(single, single + 8), tol, tol);
}

std::vector<float> attention_reference_probs(const gpt2::TransformerBlockWeights& weights,
                                            const std::vector<float>& activation, gpt2::Device device) {
  const int batch = 2;
  const int seq = 3;
  const int hidden = 8;
  const int heads = 2;
  const int dim = 4;
  gpt2::ForwardWorkspace workspace;
  workspace.prepare(synthetic_config(), batch, seq, device, false);
  gpt2::Tensor x = fp32_tensor(activation, gpt2::Shape{batch, seq, hidden}, device);
  gpt2::Tensor norm(gpt2::Shape{batch, seq, hidden}, gpt2::DType::FP32, device);
  gpt2::layer_norm(static_cast<const float*>(x.data()), static_cast<const float*>(weights.ln1_weight.data()),
                   static_cast<const float*>(weights.ln1_bias.data()), static_cast<float*>(norm.data()),
                   batch * seq, hidden, synthetic_config().layer_norm_eps, device);
  const std::int64_t tokens = batch * seq;
  auto project = [&](const gpt2::Tensor& weight, const gpt2::Tensor& bias, gpt2::Tensor& y) {
    gpt2::linear(tokens, hidden, hidden, static_cast<const float*>(norm.data()),
                 static_cast<const float*>(weight.data()), static_cast<float*>(y.data()), 1.f, 0.f,
                 device, workspace.handle());
    gpt2::add_bias(static_cast<float*>(y.data()), static_cast<const float*>(bias.data()),
                   static_cast<float*>(y.data()), tokens, hidden, device);
  };
  project(weights.q_weight, weights.q_bias, workspace.q);
  project(weights.k_weight, weights.k_bias, workspace.k);
  project(weights.v_weight, weights.v_bias, workspace.v);
  gpt2::split_heads(static_cast<const float*>(workspace.q.data()),
                    static_cast<float*>(workspace.q_heads.data()), batch, seq, heads, dim, device);
  gpt2::split_heads(static_cast<const float*>(workspace.k.data()),
                    static_cast<float*>(workspace.k_heads.data()), batch, seq, heads, dim, device);
  gpt2::gemm_strided_batched(batch * heads, seq, seq, dim, static_cast<const float*>(workspace.q_heads.data()),
                            gpt2::Transpose::No, seq * dim, static_cast<const float*>(workspace.k_heads.data()),
                            gpt2::Transpose::Yes, seq * dim, static_cast<float*>(workspace.scores.data()),
                            seq * seq, 1.f, 0.f, device, workspace.handle());
  gpt2::causal_softmax(static_cast<const float*>(workspace.scores.data()),
                       static_cast<float*>(workspace.scores.data()), batch, heads, seq, seq, 0, 0,
                       gpt2::attention_scale(dim), device);
  const std::vector<float> probs = to_host(workspace.scores);
  for (int b = 0; b < batch; ++b) {
    for (int head = 0; head < heads; ++head) {
      for (int query = 0; query < seq; ++query) {
        double sum = 0.0;
        for (int key = 0; key < seq; ++key) {
          const std::size_t index =
              static_cast<std::size_t>(((b * heads + head) * seq + query) * seq + key);
          if (key > query) {
            CHECK(probs[index] == 0.f);
          }
          sum += probs[index];
        }
        CHECK(std::fabs(sum - 1.0) < 1e-5);
      }
    }
  }
  return probs;
}

void test_components(gpt2::GPT2Model& model, const Fixture& fixture, gpt2::Device device) {
  const gpt2::ModelConfig config = synthetic_config();
  const std::vector<float>& activation = need(fixture.arrays, "component_in");
  gpt2::Tensor x = fp32_tensor(activation, gpt2::Shape{2, 3, config.hidden_size}, device);
  gpt2::Tensor norm(gpt2::Shape{2, 3, config.hidden_size}, gpt2::DType::FP32, device);
  gpt2::Tensor y(gpt2::Shape{2, 3, config.hidden_size}, gpt2::DType::FP32, device);
  gpt2::ForwardWorkspace workspace;
  workspace.prepare(config, 2, 3, device, false);
  gpt2::ParallelContext parallel(1, 0, 0);
  const gpt2::TransformerBlock& block = model.blocks()[0];
  gpt2::layer_norm(static_cast<const float*>(x.data()),
                   static_cast<const float*>(block.weights().ln1_weight.data()),
                   static_cast<const float*>(block.weights().ln1_bias.data()),
                   static_cast<float*>(norm.data()), 2 * 3, config.hidden_size, config.layer_norm_eps,
                   device);
  block.attention().forward(parallel, norm, block.weights(), nullptr, y, workspace);
  compare("attention", to_host(y), need(fixture.arrays, "attn_out"), 1e-4, 1e-4);
  const std::vector<float> probs = attention_reference_probs(block.weights(), activation, device);
  compare("attention_probs", probs, need(fixture.arrays, "attn_probs"), 1e-4, 1e-4);

  gpt2::layer_norm(static_cast<const float*>(x.data()),
                   static_cast<const float*>(block.weights().ln2_weight.data()),
                   static_cast<const float*>(block.weights().ln2_bias.data()),
                   static_cast<float*>(norm.data()), 2 * 3, config.hidden_size, config.layer_norm_eps,
                   device);
  block.feed_forward().forward(parallel, norm, block.weights(), y, workspace);
  compare("feed_forward", to_host(y), need(fixture.arrays, "ff_out"), 1e-4, 1e-4);
  block.forward(parallel, x, nullptr, y, workspace);
  compare("transformer_block", to_host(y), need(fixture.arrays, "block_out"), 1e-4, 1e-4);

  std::vector<float> changed = activation;
  const std::size_t future = static_cast<std::size_t>(2 * config.hidden_size);
  for (int h = 0; h < config.hidden_size; ++h) {
    changed[future + static_cast<std::size_t>(h)] += 3.f;
  }
  gpt2::Tensor x2 = fp32_tensor(changed, gpt2::Shape{2, 3, config.hidden_size}, device);
  gpt2::Tensor y2(gpt2::Shape{2, 3, config.hidden_size}, gpt2::DType::FP32, device);
  block.forward(parallel, x, nullptr, y, workspace);
  block.forward(parallel, x2, nullptr, y2, workspace);
  const std::vector<float> first = to_host(y);
  const std::vector<float> second = to_host(y2);
  for (int b = 0; b < 2; ++b) {
    for (int token = 0; token < 3; ++token) {
      if (b == 0 && token == 2) {
        continue;
      }
      for (int h = 0; h < config.hidden_size; ++h) {
        const std::size_t index =
            static_cast<std::size_t>((b * 3 + token) * config.hidden_size + h);
        CHECK(first[index] == second[index]);
      }
    }
  }
  bool future_moved = false;
  for (int h = 0; h < config.hidden_size; ++h) {
    if (first[future + static_cast<std::size_t>(h)] != second[future + static_cast<std::size_t>(h)]) {
      future_moved = true;
    }
  }
  CHECK(future_moved);
}

void test_model_cases(gpt2::GPT2Model& model, const Fixture& fixture, gpt2::Device device) {
  const gpt2::ModelConfig config = model.config();
  gpt2::ParallelContext parallel(1, 0, 0);
  CHECK(model.lm_head_weight().data() == model.token_embedding().data());
  for (const CaseData& item : fixture.cases) {
    gpt2::Tensor ids(gpt2::Shape{item.batch, item.seq}, gpt2::DType::INT32, gpt2::Device::CPU);
    std::vector<std::int32_t> tokens(item.token.begin(), item.token.end());
    std::vector<std::int32_t> positions(item.position.begin(), item.position.end());
    ids.copy_from_host(tokens.data(), tokens.size() * sizeof(std::int32_t));
    gpt2::Tensor logits(gpt2::Shape{item.batch, item.seq, config.vocab_size}, gpt2::DType::FP32, device);
    gpt2::ForwardRequest request;
    request.position_ids = positions.data();
    model.forward(parallel, ids, request, nullptr, logits);
    compare(item.name + "_logits", to_host(logits), need(item.arrays, "logits"), 1e-4, 1e-4);
    CHECK(to_host(logits).size() == static_cast<std::size_t>(item.batch * item.seq * config.vocab_size));

    std::vector<float> saved = to_host(logits);
    model.forward(parallel, ids, request, nullptr, logits);
    compare(item.name + "_repeat", to_host(logits), saved, 0.0, 0.0);

    if (item.seq > 1 && item.position == std::vector<int>(item.position.size(), 0)) {
      continue;
    }
  }

  const CaseData* offset = nullptr;
  const CaseData* wide = nullptr;
  for (const CaseData& item : fixture.cases) {
    if (item.name == "offset") {
      offset = &item;
    }
    if (item.name == "components") {
      wide = &item;
    }
  }
  CHECK(offset != nullptr);
  CHECK(wide != nullptr);
  if (offset != nullptr) {
    gpt2::Tensor ids(gpt2::Shape{1, 2}, gpt2::DType::INT32, gpt2::Device::CPU);
    std::vector<std::int32_t> tokens(offset->token.begin(), offset->token.end());
    ids.copy_from_host(tokens.data(), tokens.size() * sizeof(std::int32_t));
    gpt2::Tensor logits(gpt2::Shape{1, 2, config.vocab_size}, gpt2::DType::FP32, device);
    gpt2::ForwardRequest request;
    request.position_offset = 1;
    model.forward(parallel, ids, request, nullptr, logits);
    compare("offset_implicit", to_host(logits), need(offset->arrays, "logits"), 1e-4, 1e-4);
    gpt2::Tensor last(gpt2::Shape{1, config.vocab_size}, gpt2::DType::FP32, device);
    request.last_token_only = true;
    model.forward(parallel, ids, request, nullptr, last);
    const std::vector<float> full = to_host(logits);
    const std::vector<float> tail(full.end() - config.vocab_size, full.end());
    // The full-sequence LM head has M = B*S. The last-token call has M = B.
    // CPU loops match exactly. cuBLAS may pick a different kernel, which moved
    // the synthetic logits by 2.98e-8 on the T4. 1e-6 accepts that rounding
    // and stays well inside the 1e-4 reference tolerance.
    compare("last_token", to_host(last), tail, 1e-6, 1e-6);
  }
  if (wide != nullptr) {
    gpt2::Tensor both(gpt2::Shape{wide->batch, wide->seq}, gpt2::DType::INT32, gpt2::Device::CPU);
    std::vector<std::int32_t> tokens(wide->token.begin(), wide->token.end());
    std::vector<std::int32_t> positions(wide->position.begin(), wide->position.end());
    both.copy_from_host(tokens.data(), tokens.size() * sizeof(std::int32_t));
    gpt2::Tensor logits(gpt2::Shape{wide->batch, wide->seq, config.vocab_size}, gpt2::DType::FP32, device);
    gpt2::ForwardRequest request;
    request.position_ids = positions.data();
    model.forward(parallel, both, request, nullptr, logits);
    const std::vector<float> joined = to_host(logits);
    for (int row = 0; row < wide->batch; ++row) {
      gpt2::Tensor one(gpt2::Shape{1, wide->seq}, gpt2::DType::INT32, gpt2::Device::CPU);
      one.copy_from_host(tokens.data() + static_cast<std::size_t>(row * wide->seq),
                         static_cast<std::size_t>(wide->seq) * sizeof(std::int32_t));
      gpt2::Tensor row_logits(gpt2::Shape{1, wide->seq, config.vocab_size}, gpt2::DType::FP32, device);
      gpt2::ForwardRequest row_request;
      row_request.position_ids = positions.data() + static_cast<std::size_t>(row * wide->seq);
      model.forward(parallel, one, row_request, nullptr, row_logits);
      const std::vector<float> alone = to_host(row_logits);
      const std::size_t row_count = static_cast<std::size_t>(wide->seq * config.vocab_size);
      compare("batch_row_" + std::to_string(row), alone,
              std::vector<float>(joined.begin() + static_cast<std::ptrdiff_t>(row * row_count),
                                 joined.begin() + static_cast<std::ptrdiff_t>((row + 1) * row_count)),
              0.0, 0.0);
    }
    gpt2::Tensor last_rows(gpt2::Shape{wide->batch, config.vocab_size}, gpt2::DType::FP32, device);
    request.last_token_only = true;
    model.forward(parallel, both, request, nullptr, last_rows);
    const std::vector<float> last_host = to_host(last_rows);
    const std::size_t row_count = static_cast<std::size_t>(wide->seq * config.vocab_size);
    for (int row = 0; row < wide->batch; ++row) {
      const std::size_t last_token =
          static_cast<std::size_t>(row * row_count + (wide->seq - 1) * config.vocab_size);
      compare("last_token_batch_" + std::to_string(row),
              std::vector<float>(last_host.begin() + static_cast<std::ptrdiff_t>(row * config.vocab_size),
                                 last_host.begin() +
                                     static_cast<std::ptrdiff_t>((row + 1) * config.vocab_size)),
              std::vector<float>(joined.begin() + static_cast<std::ptrdiff_t>(last_token),
                                 joined.begin() +
                                     static_cast<std::ptrdiff_t>(last_token + config.vocab_size)),
              1e-6, 1e-6);
    }
  }
}

void test_rejections(gpt2::GPT2Model& model) {
  gpt2::ParallelContext parallel(1, 0, 0);
  gpt2::Tensor ids(gpt2::Shape{1, 2}, gpt2::DType::INT32, gpt2::Device::CPU);
  const std::int32_t tokens[] = {1, 2};
  ids.copy_from_host(tokens, sizeof(tokens));
  gpt2::Tensor logits(gpt2::Shape{1, 2, model.config().vocab_size}, gpt2::DType::FP32,
                      model.token_embedding().device());
  const std::int32_t bad_token[] = {1, 99};
  gpt2::Tensor bad_ids(gpt2::Shape{1, 2}, gpt2::DType::INT32, gpt2::Device::CPU);
  bad_ids.copy_from_host(bad_token, sizeof(bad_token));
  bool rejected = false;
  try {
    model.forward(parallel, bad_ids, nullptr, logits);
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  CHECK(rejected);

  const std::int32_t bad_position[] = {0, 6};
  rejected = false;
  try {
    gpt2::ForwardRequest request;
    request.position_ids = bad_position;
    model.forward(parallel, ids, request, nullptr, logits);
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  CHECK(rejected);

  rejected = false;
  try {
    gpt2::ForwardRequest request;
    request.position_offset = 5;
    model.forward(parallel, ids, request, nullptr, logits);
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  CHECK(rejected);

  gpt2::Tensor long_ids(gpt2::Shape{1, 7}, gpt2::DType::INT32, gpt2::Device::CPU);
  rejected = false;
  try {
    model.forward(parallel, long_ids, nullptr, logits);
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  CHECK(rejected);

  gpt2::KVCache cache(model.config(), 1, 1);
  rejected = false;
  try {
    model.forward(parallel, ids, &cache, logits);
  } catch (const gpt2::NotImplemented& ex) {
    rejected = ex.phase() == 4;
  }
  CHECK(rejected);

  gpt2::ParallelContext multi(2, 0, 0);
  rejected = false;
  try {
    model.forward(multi, ids, nullptr, logits);
  } catch (const gpt2::NotImplemented& ex) {
    rejected = ex.phase() == 6;
  }
  CHECK(rejected);

  gpt2::GPT2Model empty(synthetic_config());
  rejected = false;
  try {
    empty.forward(parallel, ids, nullptr, logits);
  } catch (const std::runtime_error&) {
    rejected = true;
  }
  CHECK(rejected);
}

}  // namespace

inline int run_forward_suite(gpt2::Device device, const std::string& fixture_path) {
  try {
    const Fixture fixture = load_fixture(fixture_path);
    test_layout(fixture, device);
    test_batched_gemm(device);
    gpt2::GPT2Model model = make_model(fixture, device);
    test_components(model, fixture, device);
    test_model_cases(model, fixture, device);
    test_rejections(model);
  } catch (const std::exception& ex) {
    std::cerr << "forward suite aborted: " << ex.what() << '\n';
    return 1;
  }
  if (g_failures != 0) {
    std::cerr << g_failures << " checks failed\n";
    return 1;
  }
  std::cout << "gpt2_test_forward passed on "
            << (device == gpt2::Device::CUDA ? "cuda" : "cpu") << '\n';
  return 0;
}

#undef CHECK

}  // namespace gpt2_forward_test
