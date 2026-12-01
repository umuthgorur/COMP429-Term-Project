#include "gpt2/cuda_check.hpp"
#include "gpt2/detail/ops_launch.hpp"

#include "reduce.cuh"

namespace gpt2 {
namespace detail {
namespace {

__global__ void embedding_kernel(const int* token_ids, const int* position_ids, int position_offset,
                                 const float* token_embeddings, const float* position_embeddings,
                                 float* output, int seq, int hidden, int vocab, int max_positions,
                                 std::int64_t rows) {
  const std::int64_t index =
      static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
  const std::int64_t count = rows * hidden;
  for (std::int64_t linear = index; linear < count; linear += stride) {
    const std::int64_t row = linear / hidden;
    const int h = static_cast<int>(linear - row * hidden);
    const int token = token_ids[row];
    const int position = position_ids != nullptr ? position_ids[row] : position_offset +
                                                                             static_cast<int>(row % seq);
    const bool token_ok = token >= 0 && token < vocab;
    const bool position_ok = position >= 0 && position < max_positions;
    const float token_value =
        token_ok ? token_embeddings[static_cast<std::int64_t>(token) * hidden + h] : 0.f;
    const float position_value =
        position_ok ? position_embeddings[static_cast<std::int64_t>(position) * hidden + h] : 0.f;
    output[linear] = token_value + position_value;
  }
}

}  // namespace

void embedding_cuda(const std::int32_t* token_ids, const std::int32_t* position_ids,
                    std::int32_t position_offset, const float* token_embeddings,
                    const float* position_embeddings, float* output, int batch, int seq,
                    int hidden, int vocab, int max_positions, void* stream) {
  const std::int64_t rows = static_cast<std::int64_t>(batch) * seq;
  constexpr int threads = 256;
  const int blocks = element_grid(rows * hidden, threads);
  embedding_kernel<<<blocks, threads, 0, static_cast<cudaStream_t>(stream)>>>(
      token_ids, position_ids, position_offset, token_embeddings, position_embeddings, output, seq,
      hidden, vocab, max_positions, rows);
  GPT2_CUDA_CHECK(cudaGetLastError());
}

}  // namespace detail
}  // namespace gpt2
