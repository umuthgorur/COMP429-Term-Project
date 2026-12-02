#include "gpt2/detail/rng.hpp"
#include "gpt2/ops.hpp"

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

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
  double max_rel = 0.0;
  bool finite = true;
};

void observe(ErrorStats& stats, float got, double expected) {
  if (!std::isfinite(got)) {
    stats.finite = false;
  }
  const double absolute = std::fabs(static_cast<double>(got) - expected);
  const double scale = std::max(1e-3, std::fabs(expected));
  const double relative = absolute / scale;
  stats.max_abs = std::max(stats.max_abs, absolute);
  stats.max_rel = std::max(stats.max_rel, relative);
}

void report(const char* name, const ErrorStats& stats, double atol, double rtol) {
  std::cout << name << " max_abs " << stats.max_abs << " max_rel " << stats.max_rel << '\n';
  CHECK(stats.finite);
  CHECK(stats.max_abs <= atol + rtol);
}

float det_float(int index) {
  std::uint32_t value = static_cast<std::uint32_t>(index + 1) * 0x9E3779B1u;
  value ^= value >> 16;
  value *= 0x7FEB352Du;
  value ^= value >> 15;
  return (static_cast<float>(value) / 4294967296.f) * 4.f - 2.f;
}

float bits_to_float(std::uint32_t bits) {
  float value = 0.f;
  std::memcpy(&value, &bits, sizeof(value));
  return value;
}

struct FixtureCase {
  std::string kind;
  std::map<std::string, std::vector<std::int64_t>> ints;
  std::map<std::string, std::vector<float>> floats;
};

std::vector<FixtureCase> load_fixture(const std::string& path) {
  std::ifstream input(path);
  if (!input) {
    throw std::runtime_error("could not open " + path);
  }
  std::vector<FixtureCase> cases;
  FixtureCase current;
  bool inside = false;
  std::string line;
  while (std::getline(input, line)) {
    if (line.empty() || line[0] == '#') {
      continue;
    }
    std::istringstream stream(line);
    std::string tag;
    stream >> tag;
    if (tag == "format" || tag == "format_version" || tag == "endfile") {
      continue;
    }
    if (tag == "case") {
      current = FixtureCase{};
      inside = true;
      continue;
    }
    if (tag == "kind") {
      stream >> current.kind;
      continue;
    }
    if (tag == "end") {
      cases.push_back(current);
      inside = false;
      continue;
    }
    if (!inside) {
      continue;
    }
    if (tag == "int") {
      std::string name;
      stream >> name;
      std::vector<std::int64_t> values;
      std::int64_t value = 0;
      while (stream >> value) {
        values.push_back(value);
      }
      current.ints[name] = values;
      continue;
    }
    if (tag == "float") {
      std::string name;
      stream >> name;
      std::vector<float> values;
      std::string word;
      while (stream >> word) {
        values.push_back(bits_to_float(static_cast<std::uint32_t>(std::stoul(word, nullptr, 16))));
      }
      current.floats[name] = values;
    }
  }
  return cases;
}

const FixtureCase& find_case(const std::vector<FixtureCase>& cases, const std::string& kind,
                             int match_width) {
  for (const FixtureCase& item : cases) {
    if (item.kind != kind) {
      continue;
    }
    if (match_width < 0) {
      return item;
    }
    const auto found = item.ints.find("width");
    if (found != item.ints.end() && found->second.at(0) == match_width) {
      return item;
    }
  }
  throw std::runtime_error("missing fixture case " + kind);
}

void test_embedding() {
  const float wte[] = {0.5f, -1.f, 2.f, 4.f, -3.f, 0.25f};
  const float wpe[] = {0.25f, 0.5f, 1.f, -2.f, 0.f, 3.f};
  const std::int32_t tokens[] = {1, 0, 1};
  const std::int32_t positions[] = {0, 2, 1};
  float output[6] = {};
  gpt2::embedding(tokens, positions, 0, wte, wpe, output, 1, 3, 2, 3, 3, gpt2::Device::CPU);
  const float expected[] = {2.25f, 4.5f, 0.5f, 2.f, 3.f, 2.f};
  for (int i = 0; i < 6; ++i) {
    CHECK(output[i] == expected[i]);
  }

  const std::int32_t repeated[] = {2, 2};
  float decoded[2] = {9.f, 9.f};
  // Position 4 is past max_positions 3, so the valid token is not added either.
  gpt2::embedding(repeated, nullptr, 4, wte, wpe, decoded, 1, 1, 2, 3, 3, gpt2::Device::CPU);
  CHECK(decoded[0] == 0.f);
  CHECK(decoded[1] == 0.f);
  float with_position[2] = {};
  const float wpe_long[] = {0, 0, 0, 0, 0, 0, 0, 0, 0.5f, -0.5f};
  gpt2::embedding(repeated, nullptr, 4, wte, wpe_long, with_position, 1, 1, 2, 3, 5,
                  gpt2::Device::CPU);
  CHECK(with_position[0] == -2.5f);
  CHECK(with_position[1] == -0.25f);

  const std::int32_t bad_token[] = {9};
  const std::int32_t bad_position[] = {9};
  float zeros[2] = {1.f, 1.f};
  gpt2::embedding(bad_token, bad_position, 0, wte, wpe, zeros, 1, 1, 2, 3, 3, gpt2::Device::CPU);
  CHECK(zeros[0] == 0.f);
  CHECK(zeros[1] == 0.f);
  bool rejected = false;
  try {
    gpt2::validate_embedding_ids(bad_token, bad_position, 0, 1, 1, 3, 3);
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  CHECK(rejected);
}

void expect_row(const float* output, int row, int hidden, float first, float second) {
  CHECK(output[row * hidden] == first);
  CHECK(output[row * hidden + 1] == second);
}

void expect_zero_row(const float* output, int row, int hidden) {
  for (int h = 0; h < hidden; ++h) {
    CHECK(output[row * hidden + h] == 0.f);
  }
}

void test_embedding_invalid_ids() {
  const int hidden = 2;
  const float wte[] = {1.f, 2.f, 3.f, 4.f, 5.f, 6.f};
  const float wpe[] = {0.25f, -0.5f, 1.f, 0.f, -2.f, 3.f};
  const std::int32_t tokens[] = {1, 0};
  const std::int32_t positions[] = {0, 2};
  float valid[4] = {};
  gpt2::embedding(tokens, positions, 99, wte, wpe, valid, 1, 2, hidden, 3, 3, gpt2::Device::CPU);
  expect_row(valid, 0, hidden, 3.25f, 3.5f);
  expect_row(valid, 1, hidden, -1.f, 5.f);

  float offset_out[4] = {};
  const std::int32_t offset_tokens[] = {1, 0};
  gpt2::embedding(offset_tokens, nullptr, 0, wte, wpe, offset_out, 1, 2, hidden, 3, 3,
                  gpt2::Device::CPU);
  expect_row(offset_out, 0, hidden, 3.25f, 3.5f);
  expect_row(offset_out, 1, hidden, 2.f, 2.f);

  float shifted[4] = {7.f, 7.f, 7.f, 7.f};
  gpt2::embedding(offset_tokens, nullptr, 2, wte, wpe, shifted, 1, 2, hidden, 3, 3,
                  gpt2::Device::CPU);
  expect_row(shifted, 0, hidden, 1.f, 7.f);
  expect_zero_row(shifted, 1, hidden);

  const std::int32_t mixed_tokens[] = {0, -1, 1, 3, 1, 0};
  const std::int32_t mixed_positions[] = {1, 0, -5, 2, 3, 0};
  float mixed[12];
  for (float& value : mixed) {
    value = 8.f;
  }
  gpt2::embedding(mixed_tokens, mixed_positions, 0, wte, wpe, mixed, 2, 3, hidden, 3, 3,
                  gpt2::Device::CPU);
  expect_row(mixed, 0, hidden, 2.f, 2.f);
  expect_zero_row(mixed, 1, hidden);
  expect_zero_row(mixed, 2, hidden);
  expect_zero_row(mixed, 3, hidden);
  expect_zero_row(mixed, 4, hidden);
  expect_row(mixed, 5, hidden, 1.25f, 1.5f);

  const std::int32_t edge_tokens[] = {-1, 3, 9, 0, 1};
  const std::int32_t edge_positions[] = {0, 0, 1, -1, 3};
  float edges[10];
  for (float& value : edges) {
    value = 4.f;
  }
  gpt2::embedding(edge_tokens, edge_positions, 0, wte, wpe, edges, 1, 5, hidden, 3, 3,
                  gpt2::Device::CPU);
  for (int row = 0; row < 5; ++row) {
    expect_zero_row(edges, row, hidden);
  }
}

void test_layer_norm() {
  const float input[] = {1.f, 1.f, 1.f, 1.f, 2.f, 0.f, 2.f, 0.f};
  const float gamma[] = {1.f, 2.f, 3.f, 4.f};
  const float beta[] = {0.5f, -1.f, 0.f, 1.f};
  float output[8] = {};
  gpt2::layer_norm(input, gamma, beta, output, 2, 4, 1e-5f, gpt2::Device::CPU);
  for (int h = 0; h < 4; ++h) {
    CHECK(std::fabs(output[h] - beta[h]) < 1e-5);
  }
  const double mean = 1.0;
  const double variance = (1.0 + 1.0 + 1.0 + 1.0) / 4.0;
  const double inv = 1.0 / std::sqrt(variance + 1e-5);
  ErrorStats stats;
  for (int h = 0; h < 4; ++h) {
    const double expected = ((input[4 + h] - mean) * inv) * gamma[h] + beta[h];
    observe(stats, output[4 + h], expected);
  }
  report("layernorm_constant_and_spread", stats, 1e-6, 1e-6);

  std::vector<float> wide(768);
  std::vector<float> gamma_w(768, 1.f);
  std::vector<float> beta_w(768, 0.f);
  for (int i = 0; i < 768; ++i) {
    wide[static_cast<std::size_t>(i)] = det_float(i) * 20.f;
    gamma_w[static_cast<std::size_t>(i)] = 0.5f + 0.01f * static_cast<float>(i % 7);
  }
  std::vector<float> wide_out(768);
  gpt2::layer_norm(wide.data(), gamma_w.data(), beta_w.data(), wide_out.data(), 1, 768, 1e-5f,
                   gpt2::Device::CPU);
  double sum = 0.0;
  for (float value : wide) {
    sum += value;
  }
  const double wide_mean = sum / 768.0;
  double squares = 0.0;
  for (float value : wide) {
    const double delta = static_cast<double>(value) - wide_mean;
    squares += delta * delta;
  }
  const double wide_inv = 1.0 / std::sqrt(squares / 768.0 + 1e-5);
  ErrorStats wide_stats;
  for (int i = 0; i < 768; ++i) {
    const double expected =
        (static_cast<double>(wide[static_cast<std::size_t>(i)]) - wide_mean) * wide_inv *
            gamma_w[static_cast<std::size_t>(i)];
    observe(wide_stats, wide_out[static_cast<std::size_t>(i)], expected);
  }
  report("layernorm_hidden_768", wide_stats, 1e-5, 1e-5);

  float inplace[4] = {1.f, 2.f, 3.f, 4.f};
  const float gamma_one[] = {1.f, 1.f, 1.f, 1.f};
  const float beta_zero[] = {0.f, 0.f, 0.f, 0.f};
  float separate[4];
  std::memcpy(separate, inplace, sizeof(inplace));
  gpt2::layer_norm(separate, gamma_one, beta_zero, separate, 1, 4, 1e-5f, gpt2::Device::CPU);
  gpt2::layer_norm(inplace, gamma_one, beta_zero, inplace, 1, 4, 1e-5f, gpt2::Device::CPU);
  for (int i = 0; i < 4; ++i) {
    CHECK(inplace[i] == separate[i]);
  }
}

void test_softmax() {
  const int widths[] = {1, 4, 31, 32, 33, 127, 128, 129, 768, 1024, 50257};
  for (int width : widths) {
    std::vector<float> input(static_cast<std::size_t>(width));
    for (int i = 0; i < width; ++i) {
      input[static_cast<std::size_t>(i)] = det_float(width * 17 + i);
    }
    if (width > 8) {
      input[0] = 80.f;
      input[static_cast<std::size_t>(width / 2)] = -80.f;
    }
    std::vector<float> output(input.size());
    gpt2::softmax(input.data(), output.data(), 1, width, gpt2::Device::CPU);
    float max_value = input[0];
    for (float value : input) {
      max_value = std::max(max_value, value);
    }
    double sum = 0.0;
    for (float value : input) {
      sum += std::exp(static_cast<double>(value) - static_cast<double>(max_value));
    }
    ErrorStats stats;
    double total = 0.0;
    for (int i = 0; i < width; ++i) {
      const double expected =
          std::exp(static_cast<double>(input[static_cast<std::size_t>(i)]) - max_value) / sum;
      observe(stats, output[static_cast<std::size_t>(i)], expected);
      total += output[static_cast<std::size_t>(i)];
    }
    const double sum_tolerance = width >= 1024 ? 1e-4 : 1e-5;
    CHECK(std::fabs(total - 1.0) <= sum_tolerance);
    report(("softmax_" + std::to_string(width)).c_str(), stats, 1e-6, 1e-6);
  }
  const float equal[] = {3.f, 3.f, 3.f, 3.f};
  float probs[4] = {};
  gpt2::softmax(equal, probs, 1, 4, gpt2::Device::CPU);
  for (float value : probs) {
    CHECK(std::fabs(value - 0.25f) < 1e-6f);
  }
}

void test_causal() {
  const float scale = gpt2::attention_scale(64);
  CHECK(std::fabs(scale - 0.125f) < 1e-6f);
  float scores[16];
  for (int i = 0; i < 16; ++i) {
    scores[i] = det_float(i);
  }
  float output[16] = {};
  gpt2::causal_softmax(scores, output, 1, 1, 4, 4, 0, 0, 1.f, gpt2::Device::CPU);
  CHECK(output[3] == 0.f);
  CHECK(output[4 + 2] == 0.f);
  CHECK(output[4 + 3] == 0.f);
  CHECK(output[0] == 1.f);
  double row_sum = output[8] + output[9] + output[10];
  CHECK(output[11] == 0.f);
  CHECK(std::fabs(row_sum - 1.0) < 1e-5);

  float decode_scores[6];
  for (int i = 0; i < 6; ++i) {
    decode_scores[i] = 0.1f * static_cast<float>(i + 1);
  }
  float decode[6] = {};
  gpt2::causal_softmax(decode_scores, decode, 1, 1, 1, 6, 10, 0, scale, gpt2::Device::CPU);
  for (float value : decode) {
    CHECK(value > 0.f);
  }
  float future[3] = {1.f, 2.f, 3.f};
  float masked[3] = {5.f, 5.f, 5.f};
  gpt2::causal_softmax(future, masked, 1, 1, 1, 3, 0, 5, 1.f, gpt2::Device::CPU);
  CHECK(masked[0] == 0.f);
  CHECK(masked[1] == 0.f);
  CHECK(masked[2] == 0.f);

  float local_trap[4] = {1.f, 1.f, 1.f, 1.f};
  float rectangular[4] = {};
  gpt2::causal_softmax(local_trap, rectangular, 1, 1, 1, 4, 3, 0, 1.f, gpt2::Device::CPU);
  for (float value : rectangular) {
    CHECK(std::fabs(value - 0.25f) < 1e-6f);
  }
}

void test_gelu() {
  const float inputs[] = {0.f, 1.f, -1.f, 0.0001f, -4.f, 8.f};
  float output[6] = {};
  gpt2::gelu(inputs, output, 6, gpt2::Device::CPU);
  CHECK(output[0] == 0.f);
  ErrorStats stats;
  for (int i = 0; i < 6; ++i) {
    const double x = inputs[i];
    const double inner = 0.7978845608028654 * (x + 0.044715 * x * x * x);
    const double expected = 0.5 * x * (1.0 + std::tanh(inner));
    observe(stats, output[i], expected);
  }
  report("gelu_formula", stats, 1e-6, 1e-6);
  std::vector<float> wide(3072);
  for (int i = 0; i < 3072; ++i) {
    wide[static_cast<std::size_t>(i)] = det_float(i);
  }
  std::vector<float> wide_out(3072);
  gpt2::gelu(wide.data(), wide_out.data(), 3072, gpt2::Device::CPU);
  float inplace = 1.5f;
  float copy = inplace;
  gpt2::gelu(&inplace, &inplace, 1, gpt2::Device::CPU);
  float separate = 0.f;
  gpt2::gelu(&copy, &separate, 1, gpt2::Device::CPU);
  CHECK(inplace == separate);
  CHECK(std::isfinite(wide_out[0]));
  CHECK(std::isfinite(wide_out[3071]));
}

void test_sampling() {
  const float ties[] = {1.f, 4.f, 4.f, -3.f};
  std::int32_t id = -1;
  gpt2::greedy_sample(ties, &id, 1, 4, gpt2::Device::CPU);
  CHECK(id == 1);
  const float batch[] = {-2.f, -1.f, -3.f, 0.5f, 0.25f, 0.125f};
  std::int32_t ids[2] = {};
  gpt2::greedy_sample(batch, ids, 2, 3, gpt2::Device::CPU);
  CHECK(ids[0] == 1);
  CHECK(ids[1] == 0);

  std::vector<float> vocab(50257, -1.f);
  vocab[40000] = 2.f;
  vocab[10] = 2.f;
  std::int32_t large = -1;
  gpt2::greedy_sample(vocab.data(), &large, 1, 50257, gpt2::Device::CPU);
  CHECK(large == 10);

  int counts[3] = {};
  const float uniform[] = {0.f, 0.f, 0.f};
  for (std::uint64_t step = 0; step < 300; ++step) {
    std::int32_t draw = -1;
    gpt2::categorical_sample(uniform, &draw, 1, 3, 1.f, 42, step, gpt2::Device::CPU);
    CHECK(draw >= 0 && draw < 3);
    ++counts[draw];
  }
  std::cout << "categorical_uniform_counts " << counts[0] << " " << counts[1] << " " << counts[2]
            << '\n';
  for (int count : counts) {
    CHECK(count >= 50);
    CHECK(count <= 160);
  }
  std::int32_t again = -1;
  std::int32_t first = -1;
  gpt2::categorical_sample(uniform, &first, 1, 3, 1.f, 42, 7, gpt2::Device::CPU);
  gpt2::categorical_sample(uniform, &again, 1, 3, 1.f, 42, 7, gpt2::Device::CPU);
  CHECK(first == again);
  const float peaked[] = {20.f, 0.f, 0.f};
  for (std::uint64_t step = 0; step < 20; ++step) {
    std::int32_t draw = -1;
    gpt2::categorical_sample(peaked, &draw, 1, 3, 1.f, 7, step, gpt2::Device::CPU);
    CHECK(draw == 0);
  }
  bool bad_temperature = false;
  try {
    gpt2::categorical_sample(uniform, &first, 1, 3, 0.f, 1, 0, gpt2::Device::CPU);
  } catch (const std::invalid_argument&) {
    bad_temperature = true;
  }
  CHECK(bad_temperature);
  CHECK(gpt2::sample_uniform(1, 0, 0) != gpt2::sample_uniform(1, 1, 0));
  CHECK(gpt2::sample_uniform(1, 0, 0) != gpt2::sample_uniform(1, 0, 1));
}

void expect_finite_equal(const float* got, const float* expected, int count) {
  for (int index = 0; index < count; ++index) {
    CHECK(std::isfinite(got[index]));
    CHECK(got[index] == expected[index]);
  }
}

void test_gemm_ignores_output_when_beta_is_zero() {
  const float a[] = {1.f, 2.f, 3.f, 4.f};
  const float b[] = {5.f, 6.f, 7.f, 8.f};
  const float product[] = {19.f, 22.f, 43.f, 50.f};
  float nan_out[] = {std::nanf(""), std::nanf(""), std::nanf(""), std::nanf("")};
  gpt2::gemm(2, 2, 2, a, gpt2::Transpose::No, b, gpt2::Transpose::No, nan_out, 1.f, 0.f,
             gpt2::Device::CPU, nullptr);
  expect_finite_equal(nan_out, product, 4);

  float stale[] = {123.f, -9.f, 4.f, 8.f};
  gpt2::gemm(2, 2, 2, a, gpt2::Transpose::No, b, gpt2::Transpose::No, stale, 1.f, 0.f,
             gpt2::Device::CPU, nullptr);
  expect_finite_equal(stale, product, 4);

  float accumulated[] = {1.f, 2.f, 3.f, 4.f};
  const float plus[] = {20.f, 24.f, 46.f, 54.f};
  gpt2::gemm(2, 2, 2, a, gpt2::Transpose::No, b, gpt2::Transpose::No, accumulated, 1.f, 1.f,
             gpt2::Device::CPU, nullptr);
  expect_finite_equal(accumulated, plus, 4);

  float scaled[] = {10.f, 10.f, 10.f, 10.f};
  const float mixed[] = {43.f, 49.f, 91.f, 105.f};
  gpt2::gemm(2, 2, 2, a, gpt2::Transpose::No, b, gpt2::Transpose::No, scaled, 2.f, 0.5f,
             gpt2::Device::CPU, nullptr);
  expect_finite_equal(scaled, mixed, 4);

  const float trans_a[] = {26.f, 30.f, 38.f, 44.f};
  float trans_out[] = {std::nanf(""), std::nanf(""), std::nanf(""), std::nanf("")};
  gpt2::gemm(2, 2, 2, a, gpt2::Transpose::Yes, b, gpt2::Transpose::No, trans_out, 1.f, 0.f,
             gpt2::Device::CPU, nullptr);
  expect_finite_equal(trans_out, trans_a, 4);

  const float trans_b[] = {17.f, 23.f, 39.f, 53.f};
  gpt2::gemm(2, 2, 2, a, gpt2::Transpose::No, b, gpt2::Transpose::Yes, trans_out, 1.f, 0.f,
             gpt2::Device::CPU, nullptr);
  expect_finite_equal(trans_out, trans_b, 4);

  const float trans_both[] = {23.f, 31.f, 34.f, 46.f};
  gpt2::gemm(2, 2, 2, a, gpt2::Transpose::Yes, b, gpt2::Transpose::Yes, trans_out, 1.f, 0.f,
             gpt2::Device::CPU, nullptr);
  expect_finite_equal(trans_out, trans_both, 4);

  float empty[2] = {std::nanf(""), std::nanf("")};
  gpt2::gemm(1, 2, 0, nullptr, gpt2::Transpose::No, nullptr, gpt2::Transpose::No, empty, 1.f, 0.f,
             gpt2::Device::CPU, nullptr);
  CHECK(empty[0] == 0.f);
  CHECK(empty[1] == 0.f);
  empty[0] = 3.f;
  empty[1] = -4.f;
  gpt2::gemm(1, 2, 0, nullptr, gpt2::Transpose::No, nullptr, gpt2::Transpose::No, empty, 0.f, 2.f,
             gpt2::Device::CPU, nullptr);
  CHECK(empty[0] == 6.f);
  CHECK(empty[1] == -8.f);

  float batch_a[8];
  float batch_b[8];
  float batch_c[12];
  for (int index = 0; index < 8; ++index) {
    batch_a[index] = a[index % 4] + static_cast<float>(index / 4);
    batch_b[index] = b[index % 4];
  }
  for (float& value : batch_c) {
    value = std::nanf("");
  }
  const float padding = 7.f;
  batch_c[4] = padding;
  batch_c[5] = padding;
  gpt2::gemm_strided_batched(2, 2, 2, 2, batch_a, gpt2::Transpose::No, 4, batch_b,
                            gpt2::Transpose::No, 4, batch_c, 6, 1.f, 0.f, gpt2::Device::CPU,
                            nullptr);
  const float first[] = {19.f, 22.f, 43.f, 50.f};
  const float second[] = {31.f, 36.f, 55.f, 64.f};
  expect_finite_equal(batch_c, first, 4);
  CHECK(batch_c[4] == padding);
  CHECK(batch_c[5] == padding);
  expect_finite_equal(batch_c + 6, second, 4);
}

void test_elementwise_and_gemm() {
  const float input[] = {1.f, 2.f, 3.f, 4.f};
  const float bias[] = {0.5f, -1.f};
  float output[4] = {};
  gpt2::add_bias(input, bias, output, 2, 2, gpt2::Device::CPU);
  CHECK(output[0] == 1.5f);
  CHECK(output[1] == 1.f);
  CHECK(output[2] == 3.5f);
  CHECK(output[3] == 3.f);
  float residual[2] = {};
  gpt2::add_residual(input, input + 2, residual, 2, gpt2::Device::CPU);
  CHECK(residual[0] == 4.f);
  CHECK(residual[1] == 6.f);

  const float x[] = {1.f, 2.f, 3.f, 4.f, 0.f, -1.f};
  const float weight[] = {1.f, 0.f, 1.f, 0.f, 1.f, -1.f, 2.f, 2.f, 2.f, 0.5f, 0.f, 0.f};
  float y[8] = {};
  gpt2::linear(2, 3, 4, x, weight, y, 1.f, 0.f, gpt2::Device::CPU, nullptr);
  const float expected[] = {4.f, -1.f, 12.f, 0.5f, 3.f, 1.f, 6.f, 2.f};
  for (int i = 0; i < 8; ++i) {
    CHECK(y[i] == expected[i]);
  }
  float beta_y[8];
  for (int i = 0; i < 8; ++i) {
    beta_y[i] = 1.f;
  }
  gpt2::linear(2, 3, 4, x, weight, beta_y, 2.f, 3.f, gpt2::Device::CPU, nullptr);
  for (int i = 0; i < 8; ++i) {
    CHECK(beta_y[i] == 2.f * expected[i] + 3.f);
  }

  const float a[] = {1.f, 2.f, 3.f, 4.f};
  const float b[] = {5.f, 6.f, 7.f, 8.f};
  float c[4] = {};
  gpt2::gemm(2, 2, 2, a, gpt2::Transpose::Yes, b, gpt2::Transpose::No, c, 1.f, 0.f,
             gpt2::Device::CPU, nullptr);
  CHECK(c[0] == 1.f * 5.f + 3.f * 7.f);
  CHECK(c[1] == 1.f * 6.f + 3.f * 8.f);
  CHECK(c[2] == 2.f * 5.f + 4.f * 7.f);
  CHECK(c[3] == 2.f * 6.f + 4.f * 8.f);
  test_gemm_ignores_output_when_beta_is_zero();

  std::vector<float> hidden(2 * 768);
  std::vector<float> projection(3072 * 768);
  std::vector<float> produced(2 * 3072);
  for (std::size_t i = 0; i < hidden.size(); ++i) {
    hidden[i] = det_float(static_cast<int>(i % 10007));
  }
  for (std::size_t i = 0; i < projection.size(); ++i) {
    projection[i] = det_float(static_cast<int>((i * 3) % 10007)) * 0.01f;
  }
  gpt2::linear(2, 768, 3072, hidden.data(), projection.data(), produced.data(), 1.f, 0.f,
               gpt2::Device::CPU, nullptr);
  ErrorStats stats;
  for (int row = 0; row < 2; ++row) {
    for (int col = 0; col < 4; ++col) {
      double sum = 0.0;
      for (int k = 0; k < 768; ++k) {
        sum += static_cast<double>(hidden[static_cast<std::size_t>(row * 768 + k)]) *
               static_cast<double>(projection[static_cast<std::size_t>(col * 768 + k)]);
      }
      observe(stats, produced[static_cast<std::size_t>(row * 3072 + col)], sum);
    }
  }
  report("linear_768_to_3072_samples", stats, 1e-4, 1e-5);
  CHECK(std::isfinite(produced[2 * 3072 - 1]));
}

void compare_fixture(const std::vector<float>& got, const std::vector<float>& expected,
                     const char* name, double atol, double rtol) {
  CHECK(got.size() == expected.size());
  ErrorStats stats;
  const std::size_t count = std::min(got.size(), expected.size());
  for (std::size_t i = 0; i < count; ++i) {
    observe(stats, got[i], expected[i]);
  }
  report(name, stats, atol, rtol);
}

void test_fixture() {
  const std::vector<FixtureCase> cases = load_fixture(GPT2_OPS_FIXTURE);
  const FixtureCase& embedding = find_case(cases, "embedding", -1);
  std::vector<std::int32_t> tokens;
  std::vector<std::int32_t> positions;
  for (std::int64_t value : embedding.ints.at("token")) {
    tokens.push_back(static_cast<std::int32_t>(value));
  }
  for (std::int64_t value : embedding.ints.at("position")) {
    positions.push_back(static_cast<std::int32_t>(value));
  }
  std::vector<float> output(embedding.floats.at("out").size());
  gpt2::embedding(tokens.data(), positions.data(), 0, embedding.floats.at("wte").data(),
                  embedding.floats.at("wpe").data(), output.data(), embedding.ints.at("batch")[0],
                  embedding.ints.at("seq")[0], embedding.ints.at("hidden")[0],
                  embedding.ints.at("vocab")[0], embedding.ints.at("positions")[0],
                  gpt2::Device::CPU);
  compare_fixture(output, embedding.floats.at("out"), "fixture_embedding", 0.0, 0.0);

  for (const FixtureCase& item : cases) {
    if (item.kind == "layernorm") {
      const auto& input = item.floats.at("input");
      std::vector<float> output_values(input.size());
      gpt2::layer_norm(input.data(), item.floats.at("gamma").data(), item.floats.at("beta").data(),
                       output_values.data(), item.ints.at("rows")[0], item.ints.at("hidden")[0],
                       item.floats.at("eps")[0], gpt2::Device::CPU);
      const std::string name = "fixture_layernorm_" + std::to_string(item.ints.at("hidden")[0]);
      compare_fixture(output_values, item.floats.at("out"), name.c_str(), 1e-5, 1e-5);
    } else if (item.kind == "softmax") {
      std::vector<float> output_values(item.floats.at("input").size());
      gpt2::softmax(item.floats.at("input").data(), output_values.data(), 1,
                    item.ints.at("width")[0], gpt2::Device::CPU);
      const std::string name = "fixture_softmax_" + std::to_string(item.ints.at("width")[0]);
      compare_fixture(output_values, item.floats.at("out"), name.c_str(), 1e-5, 1e-5);
    } else if (item.kind == "causal") {
      std::vector<float> output_values(item.floats.at("input").size());
      gpt2::causal_softmax(item.floats.at("input").data(), output_values.data(),
                           item.ints.at("batch")[0], item.ints.at("heads")[0],
                           item.ints.at("query")[0], item.ints.at("key")[0],
                           static_cast<std::int32_t>(item.ints.at("query_offset")[0]),
                           static_cast<std::int32_t>(item.ints.at("key_offset")[0]),
                           item.floats.at("scale")[0], gpt2::Device::CPU);
      compare_fixture(output_values, item.floats.at("out"), "fixture_causal", 1e-5, 1e-5);
    } else if (item.kind == "gelu") {
      std::vector<float> output_values(item.floats.at("input").size());
      gpt2::gelu(item.floats.at("input").data(), output_values.data(),
                 static_cast<std::int64_t>(output_values.size()), gpt2::Device::CPU);
      compare_fixture(output_values, item.floats.at("out"), "fixture_gelu", 1e-6, 1e-6);
    } else if (item.kind == "argmax") {
      std::int32_t id = -1;
      gpt2::greedy_sample(item.floats.at("input").data(), &id, 1, item.ints.at("vocab")[0],
                          gpt2::Device::CPU);
      CHECK(id == item.ints.at("token")[0]);
    } else if (item.kind == "linear") {
      std::vector<float> y(item.floats.at("y").size(), 0.f);
      gpt2::linear(item.ints.at("tokens")[0], item.ints.at("in")[0], item.ints.at("out")[0],
                   item.floats.at("x").data(), item.floats.at("weight").data(), y.data(),
                   item.floats.at("alpha")[0], item.floats.at("beta")[0], gpt2::Device::CPU,
                   nullptr);
      compare_fixture(y, item.floats.at("y"), "fixture_linear", 1e-5, 1e-5);
    }
  }
}

void test_invalid() {
  bool rejected = false;
  try {
    gpt2::softmax(nullptr, nullptr, 1, 0, gpt2::Device::CPU);
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  CHECK(rejected);
  rejected = false;
  try {
    gpt2::add_bias(nullptr, nullptr, nullptr, -1, 2, gpt2::Device::CPU);
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  CHECK(rejected);
  rejected = false;
  try {
    gpt2::attention_scale(0);
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  CHECK(rejected);
  float value = 1.f;
  float bias = 2.f;
  rejected = false;
  try {
    gpt2::add_bias(&value, &bias, &bias, 1, 1, gpt2::Device::CPU);
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  CHECK(rejected);
}

}  // namespace

int main() {
  try {
    test_embedding();
    test_embedding_invalid_ids();
    test_layer_norm();
    test_softmax();
    test_causal();
    test_gelu();
    test_sampling();
    test_elementwise_and_gemm();
    test_fixture();
    test_invalid();
  } catch (const std::exception& ex) {
    std::cerr << "ops host test aborted: " << ex.what() << '\n';
    return 1;
  }
  if (g_failures != 0) {
    std::cerr << g_failures << " checks failed\n";
    return 1;
  }
  std::cout << "gpt2_test_ops_host passed\n";
  return 0;
}
