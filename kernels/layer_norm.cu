#include "gpt2/cuda_check.hpp"
#include "gpt2/detail/ops_launch.hpp"

#include "reduce.cuh"

namespace gpt2 {
namespace detail {
namespace {

// One block owns one row. Threads stride across H, including H = 768.
// Two passes: mean, then population variance. The row is written only after
// both reductions, so output may alias input.
__global__ void layer_norm_kernel(const float* input, const float* gamma, const float* beta,
                                  float* output, int rows, int hidden, float epsilon) {
  __shared__ double scratch[32];
  for (int row = blockIdx.x; row < rows; row += gridDim.x) {
    const float* src = input + static_cast<std::int64_t>(row) * hidden;
    float* dst = output + static_cast<std::int64_t>(row) * hidden;
    double sum = 0.0;
    for (int h = threadIdx.x; h < hidden; h += blockDim.x) {
      sum += static_cast<double>(src[h]);
    }
    sum = block_sum_double(sum, scratch);
    const double mean = sum / static_cast<double>(hidden);
    double squares = 0.0;
    for (int h = threadIdx.x; h < hidden; h += blockDim.x) {
      const double delta = static_cast<double>(src[h]) - mean;
      squares += delta * delta;
    }
    squares = block_sum_double(squares, scratch);
    const double variance = squares > 0.0 ? squares / static_cast<double>(hidden) : 0.0;
    const double inv = 1.0 / sqrt(variance + static_cast<double>(epsilon));
    for (int h = threadIdx.x; h < hidden; h += blockDim.x) {
      const double norm = (static_cast<double>(src[h]) - mean) * inv;
      dst[h] = static_cast<float>(norm * static_cast<double>(gamma[h]) + static_cast<double>(beta[h]));
    }
    __syncthreads();
  }
}

}  // namespace

void layer_norm_cuda(const float* input, const float* gamma, const float* beta, float* output,
                     int rows, int hidden, float epsilon, void* stream) {
  constexpr int threads = 256;
  layer_norm_kernel<<<row_grid(rows), threads, 0, static_cast<cudaStream_t>(stream)>>>(
      input, gamma, beta, output, rows, hidden, epsilon);
  GPT2_CUDA_CHECK(cudaGetLastError());
}

}  // namespace detail
}  // namespace gpt2
