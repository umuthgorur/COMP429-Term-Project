#pragma once

#include "gpt2/model.hpp"
#include "gpt2/weights.hpp"

#include <cstdint>
#include <vector>

namespace gpt2 {

// Host copies of row-major matrices. Column-parallel shards are contiguous
// output rows. Row-parallel shards are a column range of the input axis.
// Both slices are exact. They do not scale or cast values.
std::vector<float> slice_rows(const std::vector<float>& matrix, std::int64_t rows, std::int64_t cols,
                              std::int64_t row_begin, std::int64_t row_count);
std::vector<float> slice_cols(const std::vector<float>& matrix, std::int64_t rows, std::int64_t cols,
                              std::int64_t col_begin, std::int64_t col_count);

// Copies one full GPT-2 model onto one rank. Q, K, and V are split by head
// along output rows. The attention output projection and the feed-forward
// contraction are split along input columns. Embeddings, LayerNorms, and the
// two row-parallel biases are copied whole. The LM head is not a second copy
// of the token embedding.
ModelWeights shard_weights(const GPT2Model& full, int tensor_parallel_size, int rank, Device device);

std::size_t resident_weight_bytes(const GPT2Model& model);

}  // namespace gpt2
