#include "gpt2/ops.hpp"
#include "gpt2/shard.hpp"
#include "gpt2/tensor_parallel.hpp"

#include "tiny_model.hpp"

#include <cmath>
#include <iostream>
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

bool exact(const std::vector<float>& left, const std::vector<float>& right) {
  if (left.size() != right.size()) {
    return false;
  }
  for (std::size_t index = 0; index < left.size(); ++index) {
    if (left[index] != right[index]) {
      return false;
    }
  }
  return true;
}

std::vector<float> host_of(const gpt2::Tensor& tensor) {
  std::vector<float> values(static_cast<std::size_t>(tensor.numel()));
  tensor.copy_to_host(values.data(), tensor.nbytes());
  return values;
}

void test_slices_reconstruct() {
  const std::int64_t rows = 8;
  const std::int64_t cols = 8;
  std::vector<float> matrix(static_cast<std::size_t>(rows * cols));
  for (std::size_t index = 0; index < matrix.size(); ++index) {
    matrix[index] = static_cast<float>(index) - 10.f;
  }
  for (int tp : {1, 2, 4}) {
    std::vector<float> rows_back;
    std::vector<float> cols_back(matrix.size(), -12345.f);
    const std::int64_t row_count = rows / tp;
    const std::int64_t col_count = cols / tp;
    for (int rank = 0; rank < tp; ++rank) {
      const std::vector<float> row_shard =
          gpt2::slice_rows(matrix, rows, cols, rank * row_count, row_count);
      rows_back.insert(rows_back.end(), row_shard.begin(), row_shard.end());
      const std::vector<float> col_shard =
          gpt2::slice_cols(matrix, rows, cols, rank * col_count, col_count);
      for (std::int64_t row = 0; row < rows; ++row) {
        for (std::int64_t col = 0; col < col_count; ++col) {
          cols_back[static_cast<std::size_t>(row * cols + rank * col_count + col)] =
              col_shard[static_cast<std::size_t>(row * col_count + col)];
        }
      }
    }
    CHECK(exact(rows_back, matrix));
    CHECK(exact(cols_back, matrix));
  }
  bool bad_row = false;
  try {
    gpt2::slice_rows(matrix, rows, cols, 6, 4);
  } catch (const std::invalid_argument&) {
    bad_row = true;
  }
  CHECK(bad_row);
}

void test_model_shards() {
  const gpt2::GPT2Model full = gpt2_test::make_tiny_model(gpt2::Device::CPU);
  const gpt2::ModelConfig& config = full.config();
  for (int tp : {1, 2, 4}) {
    std::vector<float> q_back;
    std::vector<float> proj_back(static_cast<std::size_t>(config.hidden_size * config.hidden_size), 0.f);
    const int local_hidden = config.local_hidden_size(tp);
    const int local_ff = config.local_intermediate_size(tp);
    for (int rank = 0; rank < tp; ++rank) {
      const gpt2::ModelWeights shard = gpt2::shard_weights(full, tp, rank, gpt2::Device::CPU);
      const gpt2::TransformerBlockWeights& block = shard.blocks.front();
      CHECK(block.q_weight.shape()[0] == local_hidden);
      CHECK(block.q_weight.shape()[1] == config.hidden_size);
      CHECK(block.attn_proj_weight.shape()[0] == config.hidden_size);
      CHECK(block.attn_proj_weight.shape()[1] == local_hidden);
      CHECK(block.fc_weight.shape()[0] == local_ff);
      CHECK(block.proj_weight.shape()[1] == local_ff);
      CHECK(block.attn_proj_bias.shape()[0] == config.hidden_size);
      CHECK(block.proj_bias.shape()[0] == config.hidden_size);
      CHECK(block.q_bias.shape()[0] == local_hidden);
      CHECK(shard.token_embedding.shape()[0] == config.vocab_size);
      const std::vector<float> q = host_of(block.q_weight);
      q_back.insert(q_back.end(), q.begin(), q.end());
      const std::vector<float> proj = host_of(block.attn_proj_weight);
      for (int row = 0; row < config.hidden_size; ++row) {
        for (int col = 0; col < local_hidden; ++col) {
          proj_back[static_cast<std::size_t>(row * config.hidden_size + rank * local_hidden + col)] =
              proj[static_cast<std::size_t>(row * local_hidden + col)];
        }
      }
    }
    CHECK(exact(q_back, host_of(full.blocks().front().weights().q_weight)));
    CHECK(exact(proj_back, host_of(full.blocks().front().weights().attn_proj_weight)));
  }
  bool bad_rank = false;
  try {
    gpt2::shard_weights(full, 2, 2, gpt2::Device::CPU);
  } catch (const std::invalid_argument&) {
    bad_rank = true;
  }
  CHECK(bad_rank);
  gpt2::ModelConfig odd = config;
  odd.num_heads = 6;
  odd.head_dim = 4;
  odd.hidden_size = 24;
  bool bad_tp = false;
  try {
    odd.validate(4);
  } catch (const std::invalid_argument&) {
    bad_tp = true;
  }
  CHECK(bad_tp);
}

void test_row_parallel_bias_once() {
  const std::int64_t out = 2;
  const std::int64_t in = 4;
  const std::vector<float> weight = {1.f, 2.f, 3.f, 4.f, 0.5f, -1.f, 1.5f, -2.f};
  const std::vector<float> input = {0.25f, -0.5f, 1.f, 0.5f};
  const std::vector<float> bias = {0.5f, -0.25f};
  std::vector<float> full(static_cast<std::size_t>(out), 0.f);
  gpt2::linear(1, in, out, input.data(), weight.data(), full.data(), 1.f, 0.f, gpt2::Device::CPU, nullptr);
  full[0] += bias[0];
  full[1] += bias[1];

  std::vector<float> partial(static_cast<std::size_t>(out), 0.f);
  for (int rank = 0; rank < 2; ++rank) {
    const std::vector<float> local_w = gpt2::slice_cols(weight, out, in, rank * 2, 2);
    const std::vector<float> local_x = {input[static_cast<std::size_t>(rank * 2)],
                                        input[static_cast<std::size_t>(rank * 2 + 1)]};
    std::vector<float> piece(static_cast<std::size_t>(out), 0.f);
    gpt2::linear(1, 2, out, local_x.data(), local_w.data(), piece.data(), 1.f, 0.f, gpt2::Device::CPU,
                 nullptr);
    partial[0] += piece[0];
    partial[1] += piece[1];
  }
  const std::vector<float> wrong = {partial[0] + 2.f * bias[0], partial[1] + 2.f * bias[1]};
  partial[0] += bias[0];
  partial[1] += bias[1];
  CHECK(exact(partial, full));
  CHECK(!exact(wrong, full));
}

void test_cpu_allreduce() {
  gpt2::TensorParallelGroup group(2, {0, 0});
  float left[3] = {1.f, 2.f, 3.f};
  float right[3] = {4.f, 5.f, 6.f};
  std::vector<float*> buffers = {left, right};
  group.allreduce_sum(buffers, 3, gpt2::Device::CPU);
  CHECK(left[0] == 5.f && left[1] == 7.f && left[2] == 9.f);
  CHECK(right[0] == 5.f && right[2] == 9.f);
  CHECK(group.collective_count() == 1);
  group.allreduce_sum(buffers, 3, gpt2::Device::CPU);
  CHECK(left[0] == 10.f);
  CHECK(group.collective_count() == 2);
  gpt2::TensorParallelGroup single(1, {0});
  float value = 3.f;
  std::vector<float*> one = {&value};
  single.allreduce_sum(one, 1, gpt2::Device::CPU);
  CHECK(value == 3.f);
  CHECK(single.collective_count() == 0);
}

}  // namespace

int main() {
  try {
    test_slices_reconstruct();
    test_model_shards();
    test_row_parallel_bias_once();
    test_cpu_allreduce();
  } catch (const std::exception& ex) {
    std::cerr << "gpt2_test_shard: " << ex.what() << '\n';
    return 1;
  }
  if (g_failures != 0) {
    std::cerr << g_failures << " shard checks failed\n";
    return 1;
  }
  std::cout << "gpt2_test_shard passed\n";
  return 0;
}
