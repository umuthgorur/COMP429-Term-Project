#include "gpt2/ops.hpp"

#include "gpt2/checked_arith.hpp"
#include "gpt2/detail/ops_launch.hpp"
#include "gpt2/detail/rng.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

namespace gpt2 {
namespace {

void ops_error(const std::string& message) { throw std::invalid_argument("ops: " + message); }

int as_int(std::int64_t value, const char* name) {
  if (value < 0) {
    ops_error(std::string(name) + " is negative");
  }
  if (value > static_cast<std::int64_t>(std::numeric_limits<int>::max())) {
    ops_error(std::string(name) + " does not fit in int");
  }
  return static_cast<int>(value);
}

void require_pointer(const void* pointer, std::int64_t elements, const char* name) {
  if (elements > 0 && pointer == nullptr) {
    ops_error(std::string(name) + " is null");
  }
}

void require_finite(float value, const char* name) {
  if (!std::isfinite(value)) {
    ops_error(std::string(name) + " is not finite");
  }
}

void check_offset(std::int32_t offset, std::int64_t length, const char* name) {
  if (offset < 0) {
    ops_error(std::string(name) + " is negative");
  }
  if (length > 0 &&
      static_cast<std::int64_t>(offset) > static_cast<std::int64_t>(std::numeric_limits<int>::max()) -
                                              (length - 1)) {
    ops_error(std::string(name) + " overflows int");
  }
}

void require_cpu_or_cuda(Device device) {
  if (device != Device::CPU && device != Device::CUDA) {
    ops_error("unknown device");
  }
}

bool empty_embedding(std::int64_t batch, std::int64_t seq, std::int64_t hidden) {
  return batch == 0 || seq == 0 || hidden == 0;
}

void embedding_cpu(const std::int32_t* token_ids, const std::int32_t* position_ids,
                   std::int32_t position_offset, const float* token_embeddings,
                   const float* position_embeddings, float* output, int batch, int seq, int hidden,
                   int vocab, int max_positions) {
  for (int b = 0; b < batch; ++b) {
    for (int s = 0; s < seq; ++s) {
      const std::int64_t row = static_cast<std::int64_t>(b) * seq + s;
      const std::int32_t token = token_ids[row];
      const std::int32_t position =
          position_ids != nullptr ? position_ids[row] : position_offset + s;
      float* dst = output + row * hidden;
      const bool token_ok = token >= 0 && token < vocab;
      const bool position_ok = position >= 0 && position < max_positions;
      for (int h = 0; h < hidden; ++h) {
        if (!token_ok || !position_ok) {
          dst[h] = 0.f;
          continue;
        }
        dst[h] = token_embeddings[static_cast<std::int64_t>(token) * hidden + h] +
                 position_embeddings[static_cast<std::int64_t>(position) * hidden + h];
      }
    }
  }
}

void layer_norm_cpu(const float* input, const float* gamma, const float* beta, float* output,
                    int rows, int hidden, float epsilon) {
  for (int row = 0; row < rows; ++row) {
    const float* src = input + static_cast<std::int64_t>(row) * hidden;
    float* dst = output + static_cast<std::int64_t>(row) * hidden;
    double sum = 0.0;
    for (int h = 0; h < hidden; ++h) {
      sum += static_cast<double>(src[h]);
    }
    const double mean = sum / static_cast<double>(hidden);
    double squares = 0.0;
    for (int h = 0; h < hidden; ++h) {
      const double delta = static_cast<double>(src[h]) - mean;
      squares += delta * delta;
    }
    const double variance = std::max(0.0, squares / static_cast<double>(hidden));
    const double inv = 1.0 / std::sqrt(variance + static_cast<double>(epsilon));
    for (int h = 0; h < hidden; ++h) {
      const double norm = (static_cast<double>(src[h]) - mean) * inv;
      dst[h] = static_cast<float>(norm * static_cast<double>(gamma[h]) +
                                  static_cast<double>(beta[h]));
    }
  }
}

void softmax_cpu(const float* input, float* output, int rows, int width) {
  for (int row = 0; row < rows; ++row) {
    const float* src = input + static_cast<std::int64_t>(row) * width;
    float* dst = output + static_cast<std::int64_t>(row) * width;
    float max_value = -std::numeric_limits<float>::infinity();
    for (int i = 0; i < width; ++i) {
      max_value = std::max(max_value, src[i]);
    }
    double sum = 0.0;
    for (int i = 0; i < width; ++i) {
      sum += std::exp(static_cast<double>(src[i]) - static_cast<double>(max_value));
    }
    const double inv = 1.0 / sum;
    for (int i = 0; i < width; ++i) {
      dst[i] = static_cast<float>(
          std::exp(static_cast<double>(src[i]) - static_cast<double>(max_value)) * inv);
    }
  }
}

void causal_softmax_cpu(const float* scores, float* output, int batch, int heads, int query_len,
                        int key_len, std::int32_t query_offset, std::int32_t key_offset,
                        float scale, int row_stride) {
  const int rows = batch * heads * query_len;
  for (int row = 0; row < rows; ++row) {
    const int query = row % query_len;
    const std::int32_t query_position = query_offset + query;
    const float* src = scores + static_cast<std::int64_t>(row) * row_stride;
    float* dst = output + static_cast<std::int64_t>(row) * row_stride;
    bool any = false;
    double max_value = 0.0;
    for (int key = 0; key < key_len; ++key) {
      const std::int32_t key_position = key_offset + key;
      if (key_position > query_position) {
        continue;
      }
      const double value = static_cast<double>(src[key]) * static_cast<double>(scale);
      if (!any || value > max_value) {
        max_value = value;
        any = true;
      }
    }
    if (!any) {
      for (int key = 0; key < key_len; ++key) {
        dst[key] = 0.f;
      }
      continue;
    }
    double sum = 0.0;
    for (int key = 0; key < key_len; ++key) {
      if (key_offset + key > query_position) {
        continue;
      }
      sum += std::exp(static_cast<double>(src[key]) * static_cast<double>(scale) - max_value);
    }
    const double inv = 1.0 / sum;
    for (int key = 0; key < key_len; ++key) {
      if (key_offset + key > query_position) {
        dst[key] = 0.f;
      } else {
        dst[key] = static_cast<float>(
            std::exp(static_cast<double>(src[key]) * static_cast<double>(scale) - max_value) * inv);
      }
    }
  }
}

void greedy_cpu(const float* logits, std::int32_t* token_ids, int batch, int vocab) {
  for (int b = 0; b < batch; ++b) {
    const float* row = logits + static_cast<std::int64_t>(b) * vocab;
    int best = 0;
    float best_value = row[0];
    for (int token = 1; token < vocab; ++token) {
      if (row[token] > best_value) {
        best_value = row[token];
        best = token;
      }
    }
    token_ids[b] = best;
  }
}

void categorical_cpu(const float* logits, std::int32_t* token_ids, int batch, int vocab,
                     float temperature, std::uint64_t seed, std::uint64_t step) {
  for (int b = 0; b < batch; ++b) {
    const float* row = logits + static_cast<std::int64_t>(b) * vocab;
    float max_value = row[0];
    for (int token = 1; token < vocab; ++token) {
      max_value = std::max(max_value, row[token]);
    }
    float sum = 0.f;
    for (int token = 0; token < vocab; ++token) {
      sum += std::exp((row[token] - max_value) / temperature);
    }
    const float draw = sample_uniform(seed, step, b);
    float cdf = 0.f;
    int choice = vocab - 1;
    for (int token = 0; token < vocab; ++token) {
      cdf += std::exp((row[token] - max_value) / temperature) / sum;
      if (cdf >= draw) {
        choice = token;
        break;
      }
    }
    token_ids[b] = choice;
  }
}

float at(const float* matrix, Transpose trans, int row, int col, int logical_rows,
          int logical_cols) {
  if (trans == Transpose::No) {
    return matrix[static_cast<std::int64_t>(row) * logical_cols + col];
  }
  return matrix[static_cast<std::int64_t>(col) * logical_rows + row];
}

void gemm_cpu(int m, int n, int k, const float* a, Transpose trans_a, const float* b,
              Transpose trans_b, float* c, float alpha, float beta) {
  // beta == 0 must not read C. 0 * NaN is NaN, and a fresh allocation can
  // contain either zeros or leftover bits.
  const bool accumulate = beta != 0.f;
  for (int i = 0; i < m; ++i) {
    for (int j = 0; j < n; ++j) {
      double sum = 0.0;
      for (int t = 0; t < k; ++t) {
        sum += static_cast<double>(at(a, trans_a, i, t, m, k)) *
               static_cast<double>(at(b, trans_b, t, j, k, n));
      }
      const std::int64_t index = static_cast<std::int64_t>(i) * n + j;
      const double product = static_cast<double>(alpha) * sum;
      if (!accumulate) {
        c[index] = static_cast<float>(product);
      } else {
        c[index] = static_cast<float>(product + static_cast<double>(beta) *
                                                    static_cast<double>(c[index]));
      }
    }
  }
}

}  // namespace

void embedding(const std::int32_t* token_ids, const std::int32_t* position_ids,
               std::int32_t position_offset, const float* token_embeddings,
               const float* position_embeddings, float* output, std::int64_t batch,
               std::int64_t seq, std::int64_t hidden, std::int64_t vocab,
               std::int64_t max_positions, Device device, void* stream) {
  require_cpu_or_cuda(device);
  const int batch_i = as_int(batch, "batch");
  const int seq_i = as_int(seq, "seq");
  const int hidden_i = as_int(hidden, "hidden");
  const int vocab_i = as_int(vocab, "vocab");
  const int positions_i = as_int(max_positions, "max_positions");
  if (empty_embedding(batch, seq, hidden)) {
    return;
  }
  if (vocab_i <= 0 || positions_i <= 0) {
    ops_error("embedding tables must be non-empty");
  }
  check_offset(position_offset, seq, "position_offset");
  const std::int64_t rows = checked_mul(batch, seq);
  const std::int64_t outputs = checked_mul(rows, hidden);
  require_pointer(token_ids, rows, "token_ids");
  require_pointer(token_embeddings, checked_mul(vocab, hidden), "token_embeddings");
  require_pointer(position_embeddings, checked_mul(max_positions, hidden), "position_embeddings");
  require_pointer(output, outputs, "output");
  if (output == token_embeddings || output == position_embeddings) {
    ops_error("embedding output aliases a table");
  }
  if (device == Device::CPU) {
    embedding_cpu(token_ids, position_ids, position_offset, token_embeddings, position_embeddings,
                  output, batch_i, seq_i, hidden_i, vocab_i, positions_i);
    return;
  }
  detail::embedding_cuda(token_ids, position_ids, position_offset, token_embeddings,
                         position_embeddings, output, batch_i, seq_i, hidden_i, vocab_i,
                         positions_i, stream);
}

void validate_embedding_ids(const std::int32_t* token_ids, const std::int32_t* position_ids,
                            std::int32_t position_offset, std::int64_t batch, std::int64_t seq,
                            std::int64_t vocab, std::int64_t max_positions) {
  const int batch_i = as_int(batch, "batch");
  const int seq_i = as_int(seq, "seq");
  const int vocab_i = as_int(vocab, "vocab");
  const int positions_i = as_int(max_positions, "max_positions");
  if (batch_i == 0 || seq_i == 0) {
    return;
  }
  check_offset(position_offset, seq, "position_offset");
  require_pointer(token_ids, checked_mul(batch, seq), "token_ids");
  for (int b = 0; b < batch_i; ++b) {
    for (int s = 0; s < seq_i; ++s) {
      const std::int64_t row = static_cast<std::int64_t>(b) * seq_i + s;
      const std::int32_t token = token_ids[row];
      const std::int32_t position =
          position_ids != nullptr ? position_ids[row] : position_offset + s;
      if (token < 0 || token >= vocab_i) {
        ops_error("token id is out of range");
      }
      if (position < 0 || position >= positions_i) {
        ops_error("position id is out of range");
      }
    }
  }
}

void layer_norm(const float* input, const float* gamma, const float* beta, float* output,
                std::int64_t rows, std::int64_t hidden, float epsilon, Device device,
                void* stream) {
  require_cpu_or_cuda(device);
  const int rows_i = as_int(rows, "rows");
  const int hidden_i = as_int(hidden, "hidden");
  require_finite(epsilon, "epsilon");
  if (epsilon < 0.f) {
    ops_error("epsilon is negative");
  }
  if (rows_i == 0 || hidden_i == 0) {
    return;
  }
  const std::int64_t count = checked_mul(rows, hidden);
  require_pointer(input, count, "input");
  require_pointer(output, count, "output");
  require_pointer(gamma, hidden, "gamma");
  require_pointer(beta, hidden, "beta");
  if (output == gamma || output == beta) {
    ops_error("layer norm output aliases gamma or beta");
  }
  if (device == Device::CPU) {
    layer_norm_cpu(input, gamma, beta, output, rows_i, hidden_i, epsilon);
    return;
  }
  detail::layer_norm_cuda(input, gamma, beta, output, rows_i, hidden_i, epsilon, stream);
}

void softmax(const float* input, float* output, std::int64_t rows, std::int64_t width,
             Device device, void* stream) {
  require_cpu_or_cuda(device);
  const int rows_i = as_int(rows, "rows");
  const int width_i = as_int(width, "width");
  if (width_i == 0 && rows_i != 0) {
    ops_error("softmax width is zero");
  }
  if (rows_i == 0 || width_i == 0) {
    return;
  }
  const std::int64_t count = checked_mul(rows, width);
  require_pointer(input, count, "input");
  require_pointer(output, count, "output");
  if (device == Device::CPU) {
    softmax_cpu(input, output, rows_i, width_i);
    return;
  }
  detail::softmax_cuda(input, output, rows_i, width_i, stream);
}

void causal_softmax(const float* scores, float* output, std::int64_t batch, std::int64_t heads,
                    std::int64_t query_len, std::int64_t key_len, std::int32_t query_offset,
                    std::int32_t key_offset, float scale, Device device, void* stream,
                    std::int64_t row_stride) {
  require_cpu_or_cuda(device);
  const int batch_i = as_int(batch, "batch");
  const int heads_i = as_int(heads, "heads");
  const int query_i = as_int(query_len, "query_len");
  const int key_i = as_int(key_len, "key_len");
  require_finite(scale, "scale");
  check_offset(query_offset, query_len, "query_offset");
  check_offset(key_offset, key_len, "key_offset");
  int stride_i = key_i;
  if (row_stride != 0) {
    stride_i = as_int(row_stride, "row_stride");
    if (stride_i < key_i) {
      ops_error("causal softmax row stride is smaller than key_len");
    }
  }
  if (batch_i == 0 || heads_i == 0 || query_i == 0 || key_i == 0) {
    return;
  }
  const std::int64_t rows = checked_mul(checked_mul(batch, heads), query_len);
  const std::int64_t count = checked_mul(rows, stride_i);
  require_pointer(scores, count, "scores");
  require_pointer(output, count, "output");
  if (device == Device::CPU) {
    causal_softmax_cpu(scores, output, batch_i, heads_i, query_i, key_i, query_offset, key_offset,
                       scale, stride_i);
    return;
  }
  detail::causal_softmax_cuda(scores, output, batch_i, heads_i, query_i, key_i, query_offset,
                              key_offset, scale, stride_i, stream);
}

float attention_scale(int head_dim) {
  if (head_dim <= 0) {
    ops_error("head_dim must be positive");
  }
  return 1.f / std::sqrt(static_cast<float>(head_dim));
}

void gelu(const float* input, float* output, std::int64_t count, Device device, void* stream) {
  require_cpu_or_cuda(device);
  if (count < 0) {
    ops_error("count is negative");
  }
  if (count == 0) {
    return;
  }
  if (count > static_cast<std::int64_t>(std::numeric_limits<int>::max()) * 65535LL) {
    ops_error("gelu count is too large");
  }
  require_pointer(input, count, "input");
  require_pointer(output, count, "output");
  if (device == Device::CPU) {
    for (std::int64_t i = 0; i < count; ++i) {
      output[i] = gelu_tanh(input[i]);
    }
    return;
  }
  detail::gelu_cuda(input, output, count, stream);
}

void add_bias(const float* input, const float* bias, float* output, std::int64_t rows,
              std::int64_t columns, Device device, void* stream) {
  require_cpu_or_cuda(device);
  const int rows_i = as_int(rows, "rows");
  const int columns_i = as_int(columns, "columns");
  if (rows_i == 0 || columns_i == 0) {
    return;
  }
  const std::int64_t count = checked_mul(rows, columns);
  require_pointer(input, count, "input");
  require_pointer(bias, columns, "bias");
  require_pointer(output, count, "output");
  if (output == bias) {
    ops_error("bias output aliases the bias vector");
  }
  if (device == Device::CPU) {
    for (int row = 0; row < rows_i; ++row) {
      for (int col = 0; col < columns_i; ++col) {
        const std::int64_t index = static_cast<std::int64_t>(row) * columns_i + col;
        output[index] = input[index] + bias[col];
      }
    }
    return;
  }
  detail::add_bias_cuda(input, bias, output, rows_i, columns_i, stream);
}

void add_residual(const float* left, const float* right, float* output, std::int64_t count,
                  Device device, void* stream) {
  require_cpu_or_cuda(device);
  if (count < 0) {
    ops_error("count is negative");
  }
  if (count == 0) {
    return;
  }
  require_pointer(left, count, "left");
  require_pointer(right, count, "right");
  require_pointer(output, count, "output");
  if (device == Device::CPU) {
    for (std::int64_t i = 0; i < count; ++i) {
      output[i] = left[i] + right[i];
    }
    return;
  }
  detail::add_residual_cuda(left, right, output, count, stream);
}

void greedy_sample(const float* logits, std::int32_t* token_ids, std::int64_t batch,
                   std::int64_t vocab, Device device, void* stream) {
  require_cpu_or_cuda(device);
  const int batch_i = as_int(batch, "batch");
  const int vocab_i = as_int(vocab, "vocab");
  if (batch_i == 0) {
    return;
  }
  if (vocab_i <= 0) {
    ops_error("vocab is empty");
  }
  require_pointer(logits, checked_mul(batch, vocab), "logits");
  require_pointer(token_ids, batch, "token_ids");
  if (device == Device::CPU) {
    greedy_cpu(logits, token_ids, batch_i, vocab_i);
    return;
  }
  detail::greedy_sample_cuda(logits, token_ids, batch_i, vocab_i, stream);
}

void categorical_sample(const float* logits, std::int32_t* token_ids, std::int64_t batch,
                        std::int64_t vocab, float temperature, std::uint64_t seed,
                        std::uint64_t step, Device device, void* stream) {
  require_cpu_or_cuda(device);
  const int batch_i = as_int(batch, "batch");
  const int vocab_i = as_int(vocab, "vocab");
  if (!(temperature > 0.f) || !std::isfinite(temperature)) {
    ops_error("temperature must be finite and positive");
  }
  if (batch_i == 0) {
    return;
  }
  if (vocab_i <= 0) {
    ops_error("vocab is empty");
  }
  require_pointer(logits, checked_mul(batch, vocab), "logits");
  require_pointer(token_ids, batch, "token_ids");
  if (device == Device::CPU) {
    categorical_cpu(logits, token_ids, batch_i, vocab_i, temperature, seed, step);
    return;
  }
  detail::categorical_sample_cuda(logits, token_ids, batch_i, vocab_i, temperature, seed, step,
                                  stream);
}

void gemm(std::int64_t m, std::int64_t n, std::int64_t k, const float* a, Transpose trans_a,
          const float* b, Transpose trans_b, float* c, float alpha, float beta, Device device,
          CublasHandle* handle, void* stream) {
  require_cpu_or_cuda(device);
  const int m_i = as_int(m, "m");
  const int n_i = as_int(n, "n");
  const int k_i = as_int(k, "k");
  require_finite(alpha, "alpha");
  require_finite(beta, "beta");
  if (m_i == 0 || n_i == 0) {
    return;
  }
  const std::int64_t a_count = checked_mul(trans_a == Transpose::No ? m : k,
                                           trans_a == Transpose::No ? k : m);
  const std::int64_t b_count = checked_mul(trans_b == Transpose::No ? k : n,
                                           trans_b == Transpose::No ? n : k);
  const std::int64_t c_count = checked_mul(m, n);
  if (k_i > 0) {
    require_pointer(a, a_count, "A");
    require_pointer(b, b_count, "B");
  }
  require_pointer(c, c_count, "C");
  if (device == Device::CUDA && handle == nullptr) {
    ops_error("CUDA gemm requires a CublasHandle");
  }
  if (device == Device::CPU) {
    gemm_cpu(m_i, n_i, k_i, a, trans_a, b, trans_b, c, alpha, beta);
    return;
  }
  detail::gemm_cuda(handle->get(), m_i, n_i, k_i, a, trans_a, b, trans_b, c, alpha, beta, stream);
}

void linear(std::int64_t tokens, std::int64_t in_features, std::int64_t out_features, const float* x,
            const float* weight, float* y, float alpha, float beta, Device device,
            CublasHandle* handle, void* stream) {
  gemm(tokens, out_features, in_features, x, Transpose::No, weight, Transpose::Yes, y, alpha, beta,
       device, handle, stream);
}

void gemm_strided_batched(std::int64_t batch, std::int64_t m, std::int64_t n, std::int64_t k,
                          const float* a, Transpose trans_a, std::int64_t stride_a, const float* b,
                          Transpose trans_b, std::int64_t stride_b, float* c, std::int64_t stride_c,
                          float alpha, float beta, Device device, CublasHandle* handle,
                          void* stream) {
  require_cpu_or_cuda(device);
  const int batch_i = as_int(batch, "batch");
  const int m_i = as_int(m, "m");
  const int n_i = as_int(n, "n");
  const int k_i = as_int(k, "k");
  require_finite(alpha, "alpha");
  require_finite(beta, "beta");
  if (batch_i == 0 || m_i == 0 || n_i == 0) {
    return;
  }
  const std::int64_t a_count = checked_mul(m, k);
  const std::int64_t b_count = checked_mul(n, k);
  const std::int64_t c_count = checked_mul(m, n);
  if (batch_i > 1 && (stride_a < a_count || stride_b < b_count || stride_c < c_count)) {
    ops_error("batched GEMM stride is smaller than one matrix");
  }
  if (stride_a < 0 || stride_b < 0 || stride_c < 0) {
    ops_error("batched GEMM stride is negative");
  }
  if (k_i > 0) {
    require_pointer(a, a_count, "A");
    require_pointer(b, b_count, "B");
  }
  require_pointer(c, c_count, "C");
  if (device == Device::CUDA && handle == nullptr) {
    ops_error("CUDA gemm requires a CublasHandle");
  }
  if (device == Device::CPU) {
    for (int index = 0; index < batch_i; ++index) {
      const std::int64_t step = index;
      gemm(m, n, k, a + step * stride_a, trans_a, b + step * stride_b, trans_b, c + step * stride_c,
           alpha, beta, Device::CPU, nullptr, nullptr);
    }
    return;
  }
  detail::gemm_strided_batched_cuda(handle->get(), batch_i, m_i, n_i, k_i, a, trans_a, stride_a, b,
                                    trans_b, stride_b, c, stride_c, alpha, beta, stream);
}

namespace {

std::int64_t token_major_index(int batch_index, int seq_index, int head, int dim, int seq,
                               int heads, int head_dim) {
  const int hidden = heads * head_dim;
  return (static_cast<std::int64_t>(batch_index) * seq + seq_index) * hidden +
         static_cast<std::int64_t>(head) * head_dim + dim;
}

std::int64_t head_major_index(int batch_index, int seq_index, int head, int dim, int seq, int heads,
                              int head_dim) {
  return ((static_cast<std::int64_t>(batch_index) * heads + head) * seq + seq_index) * head_dim +
         dim;
}

void check_head_layout(std::int64_t batch, std::int64_t seq, std::int64_t heads,
                       std::int64_t head_dim, const float* token_major, const float* head_major) {
  const int batch_i = as_int(batch, "batch");
  const int seq_i = as_int(seq, "seq");
  const int heads_i = as_int(heads, "heads");
  const int dim_i = as_int(head_dim, "head_dim");
  if (batch_i == 0 || seq_i == 0 || heads_i == 0 || dim_i == 0) {
    return;
  }
  const std::int64_t count = checked_mul(checked_mul(batch, seq), checked_mul(heads, head_dim));
  require_pointer(token_major, count, "token_major");
  require_pointer(head_major, count, "head_major");
  (void)batch_i;
  (void)seq_i;
  (void)heads_i;
  (void)dim_i;
}

}  // namespace

void split_heads(const float* token_major, float* head_major, std::int64_t batch, std::int64_t seq,
                 std::int64_t heads, std::int64_t head_dim, Device device, void* stream) {
  require_cpu_or_cuda(device);
  const int batch_i = as_int(batch, "batch");
  const int seq_i = as_int(seq, "seq");
  const int heads_i = as_int(heads, "heads");
  const int dim_i = as_int(head_dim, "head_dim");
  if (batch_i == 0 || seq_i == 0 || heads_i == 0 || dim_i == 0) {
    return;
  }
  check_head_layout(batch, seq, heads, head_dim, token_major, head_major);
  if (device == Device::CPU) {
    for (int b = 0; b < batch_i; ++b) {
      for (int h = 0; h < heads_i; ++h) {
        for (int s = 0; s < seq_i; ++s) {
          for (int d = 0; d < dim_i; ++d) {
            head_major[head_major_index(b, s, h, d, seq_i, heads_i, dim_i)] =
                token_major[token_major_index(b, s, h, d, seq_i, heads_i, dim_i)];
          }
        }
      }
    }
    return;
  }
  detail::split_heads_cuda(token_major, head_major, batch_i, seq_i, heads_i, dim_i, stream);
}

void merge_heads(const float* head_major, float* token_major, std::int64_t batch, std::int64_t seq,
                 std::int64_t heads, std::int64_t head_dim, Device device, void* stream) {
  require_cpu_or_cuda(device);
  const int batch_i = as_int(batch, "batch");
  const int seq_i = as_int(seq, "seq");
  const int heads_i = as_int(heads, "heads");
  const int dim_i = as_int(head_dim, "head_dim");
  if (batch_i == 0 || seq_i == 0 || heads_i == 0 || dim_i == 0) {
    return;
  }
  check_head_layout(batch, seq, heads, head_dim, token_major, head_major);
  if (device == Device::CPU) {
    for (int b = 0; b < batch_i; ++b) {
      for (int h = 0; h < heads_i; ++h) {
        for (int s = 0; s < seq_i; ++s) {
          for (int d = 0; d < dim_i; ++d) {
            token_major[token_major_index(b, s, h, d, seq_i, heads_i, dim_i)] =
                head_major[head_major_index(b, s, h, d, seq_i, heads_i, dim_i)];
          }
        }
      }
    }
    return;
  }
  detail::merge_heads_cuda(head_major, token_major, batch_i, seq_i, heads_i, dim_i, stream);
}

void gather_token(const float* src, float* dst, std::int64_t batch, std::int64_t seq,
                  std::int64_t hidden, std::int64_t token_index, Device device, void* stream) {
  require_cpu_or_cuda(device);
  const int batch_i = as_int(batch, "batch");
  const int seq_i = as_int(seq, "seq");
  const int hidden_i = as_int(hidden, "hidden");
  const int token_i = as_int(token_index, "token_index");
  if (batch_i == 0 || hidden_i == 0) {
    return;
  }
  if (seq_i <= 0 || token_i >= seq_i) {
    ops_error("gather token index is out of range");
  }
  require_pointer(src, checked_mul(checked_mul(batch, seq), hidden), "src");
  require_pointer(dst, checked_mul(batch, hidden), "dst");
  if (device == Device::CPU) {
    for (int b = 0; b < batch_i; ++b) {
      const float* row = src + (static_cast<std::int64_t>(b) * seq_i + token_i) * hidden_i;
      float* out = dst + static_cast<std::int64_t>(b) * hidden_i;
      for (int h = 0; h < hidden_i; ++h) {
        out[h] = row[h];
      }
    }
    return;
  }
  detail::gather_token_cuda(src, dst, batch_i, seq_i, hidden_i, token_i, stream);
}

void write_cached_heads(const float* src, float* dst, std::int64_t batch, std::int64_t heads,
                        std::int64_t query_len, std::int64_t capacity, std::int64_t head_dim,
                        std::int64_t position, Device device, void* stream) {
  require_cpu_or_cuda(device);
  const int batch_i = as_int(batch, "batch");
  const int heads_i = as_int(heads, "heads");
  const int query_i = as_int(query_len, "query_len");
  const int capacity_i = as_int(capacity, "capacity");
  const int dim_i = as_int(head_dim, "head_dim");
  const int position_i = as_int(position, "position");
  if (batch_i == 0 || heads_i == 0 || query_i == 0 || dim_i == 0) {
    return;
  }
  if (capacity_i <= 0 || position_i < 0 || position_i > capacity_i - query_i) {
    ops_error("KV cache write is outside the allocated capacity");
  }
  require_pointer(src, checked_mul(checked_mul(batch, heads), checked_mul(query_len, head_dim)),
                  "src");
  require_pointer(dst, checked_mul(checked_mul(batch, heads), checked_mul(capacity, head_dim)),
                  "dst");
  if (device == Device::CPU) {
    for (int b = 0; b < batch_i; ++b) {
      for (int h = 0; h < heads_i; ++h) {
        const std::int64_t head_index = static_cast<std::int64_t>(b) * heads_i + h;
        const float* from = src + head_index * query_i * dim_i;
        float* to = dst + (head_index * capacity_i + position_i) * dim_i;
        for (int element = 0; element < query_i * dim_i; ++element) {
          to[element] = from[element];
        }
      }
    }
    return;
  }
  detail::write_cached_heads_cuda(src, dst, batch_i, heads_i, query_i, capacity_i, dim_i,
                                  position_i, stream);
}

}  // namespace gpt2
