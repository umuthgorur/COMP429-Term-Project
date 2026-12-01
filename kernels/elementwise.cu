#include "gpt2/cuda_check.hpp"
#include "gpt2/detail/ops_launch.hpp"

#include "reduce.cuh"

namespace gpt2 {
namespace detail {
namespace {

__global__ void bias_kernel(const float* input, const float* bias, float* output, int columns,
                            std::int64_t count) {
  const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
  for (std::int64_t index = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       index < count; index += stride) {
    output[index] = input[index] + bias[index % columns];
  }
}

__global__ void residual_kernel(const float* left, const float* right, float* output,
                                std::int64_t count) {
  const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
  for (std::int64_t index = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       index < count; index += stride) {
    output[index] = left[index] + right[index];
  }
}

}  // namespace

void add_bias_cuda(const float* input, const float* bias, float* output, int rows, int columns,
                   void* stream) {
  const std::int64_t count = static_cast<std::int64_t>(rows) * columns;
  constexpr int threads = 256;
  bias_kernel<<<element_grid(count, threads), threads, 0, static_cast<cudaStream_t>(stream)>>>(
      input, bias, output, columns, count);
  GPT2_CUDA_CHECK(cudaGetLastError());
}

void add_residual_cuda(const float* left, const float* right, float* output, std::int64_t count,
                       void* stream) {
  constexpr int threads = 256;
  residual_kernel<<<element_grid(count, threads), threads, 0, static_cast<cudaStream_t>(stream)>>>(
      left, right, output, count);
  GPT2_CUDA_CHECK(cudaGetLastError());
}

}  // namespace detail
}  // namespace gpt2
