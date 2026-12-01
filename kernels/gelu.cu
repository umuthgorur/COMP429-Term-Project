#include "gpt2/cuda_check.hpp"
#include "gpt2/detail/ops_launch.hpp"
#include "gpt2/detail/rng.hpp"

#include "reduce.cuh"

namespace gpt2 {
namespace detail {
namespace {

__global__ void gelu_kernel(const float* input, float* output, std::int64_t count) {
  const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
  for (std::int64_t index = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       index < count; index += stride) {
    output[index] = gelu_tanh(input[index]);
  }
}

}  // namespace

void gelu_cuda(const float* input, float* output, std::int64_t count, void* stream) {
  constexpr int threads = 256;
  gelu_kernel<<<element_grid(count, threads), threads, 0, static_cast<cudaStream_t>(stream)>>>(
      input, output, count);
  GPT2_CUDA_CHECK(cudaGetLastError());
}

}  // namespace detail
}  // namespace gpt2
