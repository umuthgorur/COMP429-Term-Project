#include "gpt2/shard.hpp"

#include <stdexcept>
#include <string>

namespace gpt2 {
namespace {

std::vector<float> host_floats(const Tensor& tensor) {
  if (tensor.data() == nullptr || tensor.dtype() != DType::FP32) {
    throw std::invalid_argument("shard source tensor is missing");
  }
  std::vector<float> values(static_cast<std::size_t>(tensor.numel()));
  tensor.copy_to_host(values.data(), tensor.nbytes());
  return values;
}

Tensor device_tensor(const std::vector<std::int64_t>& shape, const std::vector<float>& values,
                     Device device) {
  Tensor tensor(Shape(shape), DType::FP32, device);
  tensor.copy_from_host(values.data(), values.size() * sizeof(float));
  return tensor;
}

Tensor copy_tensor(const Tensor& source, Device device) {
  return device_tensor(source.shape().dimensions(), host_floats(source), device);
}

Tensor shard_rows(const Tensor& source, std::int64_t row_begin, std::int64_t row_count, Device device) {
  if (source.shape().rank() != 2) {
    throw std::invalid_argument("row shard expects a matrix");
  }
  const std::int64_t rows = source.shape()[0];
  const std::int64_t cols = source.shape()[1];
  const std::vector<float> values =
      slice_rows(host_floats(source), rows, cols, row_begin, row_count);
  return device_tensor({row_count, cols}, values, device);
}

Tensor shard_cols(const Tensor& source, std::int64_t col_begin, std::int64_t col_count, Device device) {
  if (source.shape().rank() != 2) {
    throw std::invalid_argument("column shard expects a matrix");
  }
  const std::int64_t rows = source.shape()[0];
  const std::int64_t cols = source.shape()[1];
  const std::vector<float> values =
      slice_cols(host_floats(source), rows, cols, col_begin, col_count);
  return device_tensor({rows, col_count}, values, device);
}

Tensor shard_vector(const Tensor& source, std::int64_t begin, std::int64_t count, Device device) {
  if (source.shape().rank() != 1) {
    throw std::invalid_argument("bias shard expects a vector");
  }
  const std::vector<float> full = host_floats(source);
  if (begin < 0 || count < 0 || begin + count > source.shape()[0]) {
    throw std::invalid_argument("bias shard is outside the vector");
  }
  std::vector<float> values(full.begin() + static_cast<std::ptrdiff_t>(begin),
                            full.begin() + static_cast<std::ptrdiff_t>(begin + count));
  return device_tensor({count}, values, device);
}

}  // namespace

std::vector<float> slice_rows(const std::vector<float>& matrix, std::int64_t rows, std::int64_t cols,
                              std::int64_t row_begin, std::int64_t row_count) {
  if (rows <= 0 || cols <= 0 || row_count <= 0 || row_begin < 0 || row_begin + row_count > rows ||
      static_cast<std::int64_t>(matrix.size()) != rows * cols) {
    throw std::invalid_argument("row slice is outside the matrix");
  }
  std::vector<float> out(static_cast<std::size_t>(row_count * cols));
  for (std::int64_t row = 0; row < row_count; ++row) {
    const std::int64_t src = (row_begin + row) * cols;
    for (std::int64_t col = 0; col < cols; ++col) {
      out[static_cast<std::size_t>(row * cols + col)] = matrix[static_cast<std::size_t>(src + col)];
    }
  }
  return out;
}

std::vector<float> slice_cols(const std::vector<float>& matrix, std::int64_t rows, std::int64_t cols,
                              std::int64_t col_begin, std::int64_t col_count) {
  if (rows <= 0 || cols <= 0 || col_count <= 0 || col_begin < 0 || col_begin + col_count > cols ||
      static_cast<std::int64_t>(matrix.size()) != rows * cols) {
    throw std::invalid_argument("column slice is outside the matrix");
  }
  std::vector<float> out(static_cast<std::size_t>(rows * col_count));
  for (std::int64_t row = 0; row < rows; ++row) {
    for (std::int64_t col = 0; col < col_count; ++col) {
      out[static_cast<std::size_t>(row * col_count + col)] =
          matrix[static_cast<std::size_t>(row * cols + col_begin + col)];
    }
  }
  return out;
}

ModelWeights shard_weights(const GPT2Model& full, int tensor_parallel_size, int rank, Device device) {
  require_supported_tensor_parallel_size(tensor_parallel_size);
  if (rank < 0 || rank >= tensor_parallel_size) {
    throw std::invalid_argument("shard rank is outside the tensor-parallel group");
  }
  if (!full.has_weights()) {
    throw std::runtime_error("cannot shard a model that has no weights");
  }
  const ModelConfig& config = full.config();
  config.validate(tensor_parallel_size);
  const std::int64_t hidden = config.hidden_size;
  const std::int64_t local_hidden = config.local_hidden_size(tensor_parallel_size);
  const std::int64_t local_ff = config.local_intermediate_size(tensor_parallel_size);
  const std::int64_t q_rows = full.blocks().front().weights().q_weight.shape()[0];
  if (q_rows != hidden) {
    throw std::invalid_argument("shard source is already partitioned");
  }
  const std::int64_t row0 = static_cast<std::int64_t>(rank) * local_hidden;
  const std::int64_t ff0 = static_cast<std::int64_t>(rank) * local_ff;

  ModelWeights weights;
  weights.token_embedding = copy_tensor(full.token_embedding(), device);
  weights.position_embedding = copy_tensor(full.position_embedding(), device);
  weights.final_ln_weight = copy_tensor(full.final_ln_weight(), device);
  weights.final_ln_bias = copy_tensor(full.final_ln_bias(), device);
  weights.blocks.resize(static_cast<std::size_t>(config.num_layers));
  for (int layer = 0; layer < config.num_layers; ++layer) {
    const TransformerBlockWeights& source = full.blocks()[static_cast<std::size_t>(layer)].weights();
    TransformerBlockWeights block;
    block.ln1_weight = copy_tensor(source.ln1_weight, device);
    block.ln1_bias = copy_tensor(source.ln1_bias, device);
    block.q_weight = shard_rows(source.q_weight, row0, local_hidden, device);
    block.k_weight = shard_rows(source.k_weight, row0, local_hidden, device);
    block.v_weight = shard_rows(source.v_weight, row0, local_hidden, device);
    block.attn_proj_weight = shard_cols(source.attn_proj_weight, row0, local_hidden, device);
    block.ln2_weight = copy_tensor(source.ln2_weight, device);
    block.ln2_bias = copy_tensor(source.ln2_bias, device);
    block.fc_weight = shard_rows(source.fc_weight, ff0, local_ff, device);
    block.proj_weight = shard_cols(source.proj_weight, ff0, local_ff, device);
    if (config.use_bias) {
      block.q_bias = shard_vector(source.q_bias, row0, local_hidden, device);
      block.k_bias = shard_vector(source.k_bias, row0, local_hidden, device);
      block.v_bias = shard_vector(source.v_bias, row0, local_hidden, device);
      block.attn_proj_bias = copy_tensor(source.attn_proj_bias, device);
      block.fc_bias = shard_vector(source.fc_bias, ff0, local_ff, device);
      block.proj_bias = copy_tensor(source.proj_bias, device);
    }
    weights.blocks[static_cast<std::size_t>(layer)] = std::move(block);
  }
  return weights;
}

std::size_t resident_weight_bytes(const GPT2Model& model) {
  std::size_t bytes = 0;
  for (const NamedWeight& named : model.named_weights()) {
    if (named.tensor != nullptr) {
      bytes += named.tensor->nbytes();
    }
  }
  return bytes;
}

}  // namespace gpt2
