#pragma once

#include "tiny_model.hpp"

#include "gpt2/kv_cache.hpp"
#include "gpt2/ops.hpp"
#include "gpt2/parallel_context.hpp"

#include <cmath>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace gpt2_kv_test {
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

std::vector<float> host_copy(const gpt2::Tensor& tensor) {
  std::vector<float> values(static_cast<std::size_t>(tensor.numel()));
  if (!values.empty()) {
    tensor.copy_to_host(values.data(), tensor.nbytes());
  }
  return values;
}

void test_layout_and_strides(gpt2::Device device) {
  const gpt2::ModelConfig config = gpt2_test::tiny_config();
  gpt2::KVCache cache(config, 1, 2);
  CHECK(cache.tokens_cached() == 0);
  CHECK(!cache.allocated());
  CHECK(cache.layout().num_layers == 2);
  CHECK(cache.layout().batch_size == 2);
  CHECK(cache.layout().num_local_heads == 4);
  CHECK(cache.layout().max_seq_len == 8);
  CHECK(cache.layout().head_dim == 4);
  CHECK(cache.layout().bytes_per_buffer() ==
        static_cast<std::size_t>(cache.layout().elements_per_buffer()) * sizeof(float));
  cache.allocate(device);
  CHECK(cache.allocated());
  CHECK(cache.tokens_cached() == 0);
  CHECK(cache.k().device() == device);

  const int batch = 2;
  const int heads = 3;
  const int query = 3;
  const int capacity = 8;
  const int dim = 4;
  const int position = 2;
  std::vector<float> source(static_cast<std::size_t>(batch * heads * query * dim));
  std::vector<float> destination(static_cast<std::size_t>(batch * heads * capacity * dim), 9.f);
  for (int b = 0; b < batch; ++b) {
    for (int h = 0; h < heads; ++h) {
      for (int q = 0; q < query; ++q) {
        for (int d = 0; d < dim; ++d) {
          source[static_cast<std::size_t>(((b * heads + h) * query + q) * dim + d)] =
              static_cast<float>(b * 1000 + h * 100 + q * 10 + d);
        }
      }
    }
  }
  gpt2::Tensor src(gpt2::Shape{batch, heads, query, dim}, gpt2::DType::FP32, device);
  gpt2::Tensor dst(gpt2::Shape{batch, heads, capacity, dim}, gpt2::DType::FP32, device);
  src.copy_from_host(source.data(), source.size() * sizeof(float));
  dst.copy_from_host(destination.data(), destination.size() * sizeof(float));
  gpt2::write_cached_heads(static_cast<const float*>(src.data()), static_cast<float*>(dst.data()),
                           batch, heads, query, capacity, dim, position, device, nullptr);
  const std::vector<float> got = host_copy(dst);
  for (int b = 0; b < batch; ++b) {
    for (int h = 0; h < heads; ++h) {
      for (int token = 0; token < capacity; ++token) {
        for (int d = 0; d < dim; ++d) {
          const float actual =
              got[static_cast<std::size_t>(((b * heads + h) * capacity + token) * dim + d)];
          if (token < position || token >= position + query) {
            CHECK(actual == 9.f);
          } else {
            const int q = token - position;
            CHECK(actual == static_cast<float>(b * 1000 + h * 100 + q * 10 + d));
          }
        }
      }
    }
  }

  bool rejected = false;
  try {
    (void)cache.layout().offset(0, 0, 0, config.max_seq_len, 0);
  } catch (const std::out_of_range&) {
    rejected = true;
  }
  CHECK(rejected);
  rejected = false;
  try {
    (void)cache.k_layer(config.num_layers);
  } catch (const std::out_of_range&) {
    rejected = true;
  }
  CHECK(rejected);
  rejected = false;
  try {
    cache.allocate(device);
  } catch (const std::runtime_error&) {
    rejected = true;
  }
  CHECK(rejected);
}

void test_model_cache(gpt2::Device device) {
  gpt2::GPT2Model model = gpt2_test::make_tiny_model(device);
  const gpt2::ModelConfig config = model.config();
  gpt2::ParallelContext parallel(1, 0, 0);
  const int batch = 2;
  const int prompt = 3;
  std::vector<std::int32_t> tokens(static_cast<std::size_t>(batch * prompt));
  for (int row = 0; row < batch; ++row) {
    for (int column = 0; column < prompt; ++column) {
      tokens[static_cast<std::size_t>(row * prompt + column)] =
          static_cast<std::int32_t>(row * 5 + column + 1);
    }
  }
  gpt2::Tensor ids(gpt2::Shape{batch, prompt}, gpt2::DType::INT32, gpt2::Device::CPU);
  ids.copy_from_host(tokens.data(), tokens.size() * sizeof(std::int32_t));
  gpt2::KVCache cache(config, 1, batch);
  cache.allocate(device);
  gpt2::Tensor logits(gpt2::Shape{batch, prompt, config.vocab_size}, gpt2::DType::FP32, device);
  model.forward(parallel, ids, &cache, logits);
  CHECK(cache.tokens_cached() == prompt);
  std::vector<float> keys = host_copy(cache.k());
  std::vector<float> values = host_copy(cache.v());
  const std::size_t layer_stride = static_cast<std::size_t>(cache.layout().elements_per_buffer() /
                                                           config.num_layers);
  bool layers_differ = false;
  bool prefix_nonzero = false;
  for (std::size_t index = 0; index < layer_stride; ++index) {
    if (keys[index] != keys[layer_stride + index] || values[index] != values[layer_stride + index]) {
      layers_differ = true;
    }
  }
  for (int layer = 0; layer < config.num_layers; ++layer) {
    for (int row = 0; row < batch; ++row) {
      for (int head = 0; head < config.num_heads; ++head) {
        for (int token = 0; token < config.max_seq_len; ++token) {
          for (int dim = 0; dim < config.head_dim; ++dim) {
            const float key = keys[cache.layout().offset(layer, row, head, token, dim)];
            const float value = values[cache.layout().offset(layer, row, head, token, dim)];
            CHECK(std::isfinite(key));
            CHECK(std::isfinite(value));
            if (token < prompt) {
              if (key != 0.f || value != 0.f) {
                prefix_nonzero = true;
              }
            } else {
              CHECK(key == 0.f);
              CHECK(value == 0.f);
            }
          }
        }
      }
    }
  }
  CHECK(layers_differ);
  CHECK(prefix_nonzero);

  const std::vector<float> keys_before = keys;
  bool appended = false;
  const std::int32_t extra[] = {4, 6};
  gpt2::Tensor step(gpt2::Shape{batch, 1}, gpt2::DType::INT32, gpt2::Device::CPU);
  step.copy_from_host(extra, sizeof(extra));
  gpt2::Tensor step_logits(gpt2::Shape{batch, config.vocab_size}, gpt2::DType::FP32, device);
  gpt2::ForwardRequest request;
  request.last_token_only = true;
  model.forward(parallel, step, request, &cache, step_logits);
  CHECK(cache.tokens_cached() == prompt + 1);
  keys = host_copy(cache.k());
  values = host_copy(cache.v());
  for (int layer = 0; layer < config.num_layers; ++layer) {
    for (int row = 0; row < batch; ++row) {
      for (int head = 0; head < config.num_heads; ++head) {
        for (int dim = 0; dim < config.head_dim; ++dim) {
          for (int token = 0; token < prompt; ++token) {
            CHECK(keys[cache.layout().offset(layer, row, head, token, dim)] ==
                  keys_before[cache.layout().offset(layer, row, head, token, dim)]);
          }
          if (keys[cache.layout().offset(layer, row, head, prompt, dim)] != 0.f ||
              values[cache.layout().offset(layer, row, head, prompt, dim)] != 0.f) {
            appended = true;
          }
          for (int token = prompt + 1; token < config.max_seq_len; ++token) {
            CHECK(keys[cache.layout().offset(layer, row, head, token, dim)] == 0.f);
          }
        }
      }
    }
  }
  CHECK(appended);

  cache.reset();
  CHECK(cache.tokens_cached() == 0);
  keys = host_copy(cache.k());
  for (float value : keys) {
    CHECK(value == 0.f);
  }
  model.forward(parallel, ids, &cache, logits);
  CHECK(cache.tokens_cached() == prompt);
  keys = host_copy(cache.k());
  for (int layer = 0; layer < config.num_layers; ++layer) {
    for (int row = 0; row < batch; ++row) {
      for (int head = 0; head < config.num_heads; ++head) {
        for (int dim = 0; dim < config.head_dim; ++dim) {
          for (int token = prompt; token < config.max_seq_len; ++token) {
            CHECK(keys[cache.layout().offset(layer, row, head, token, dim)] == 0.f);
          }
        }
      }
    }
  }

  std::vector<std::int32_t> full_prompt(static_cast<std::size_t>(config.max_seq_len), 1);
  gpt2::Tensor full_ids(gpt2::Shape{1, config.max_seq_len}, gpt2::DType::INT32, gpt2::Device::CPU);
  full_ids.copy_from_host(full_prompt.data(), full_prompt.size() * sizeof(std::int32_t));
  gpt2::KVCache full_cache(config, 1, 1);
  full_cache.allocate(device);
  gpt2::Tensor full_logits(gpt2::Shape{1, config.max_seq_len, config.vocab_size}, gpt2::DType::FP32,
                           device);
  model.forward(parallel, full_ids, &full_cache, full_logits);
  CHECK(full_cache.tokens_cached() == config.max_seq_len);
  const std::int32_t overflow_token = 2;
  gpt2::Tensor overflow(gpt2::Shape{1, 1}, gpt2::DType::INT32, gpt2::Device::CPU);
  overflow.copy_from_host(&overflow_token, sizeof(overflow_token));
  bool rejected = false;
  try {
    model.forward(parallel, overflow, request, &full_cache, step_logits);
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  CHECK(rejected);
  CHECK(full_cache.tokens_cached() == config.max_seq_len);

  gpt2::ModelConfig other = config;
  other.num_layers = 1;
  other.validate(1);
  gpt2::KVCache mismatched(other, 1, batch);
  mismatched.allocate(device);
  rejected = false;
  try {
    model.forward(parallel, ids, &mismatched, logits);
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  CHECK(rejected);

  gpt2::KVCache wrong_batch(config, 1, 1);
  wrong_batch.allocate(device);
  rejected = false;
  try {
    model.forward(parallel, ids, &wrong_batch, logits);
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  CHECK(rejected);

  gpt2::KVCache bare(config, 1, 1);
  rejected = false;
  try {
    model.forward(parallel, full_ids, &bare, full_logits);
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  CHECK(rejected);
}

}  // namespace

inline int run_kv_cache_suite(gpt2::Device device) {
  try {
    test_layout_and_strides(device);
    test_model_cache(device);
  } catch (const std::exception& ex) {
    std::cerr << "kv cache suite exception: " << ex.what() << '\n';
    return 1;
  }
  if (g_failures != 0) {
    std::cerr << g_failures << " kv cache checks failed\n";
    return 1;
  }
  std::cout << "gpt2_test_kv_cache passed on " << (device == gpt2::Device::CUDA ? "cuda" : "cpu")
            << '\n';
  return 0;
}

}  // namespace gpt2_kv_test
