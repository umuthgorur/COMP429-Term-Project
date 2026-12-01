#ifndef GPT2_HAS_CUDA
#error "kernels/smoke.cu is part of the CUDA build. Configure with GPT2_ENABLE_CUDA=ON."
#endif

#include "gpt2/smoke.hpp"

#include "gpt2/cuda_check.hpp"
#include "gpt2/tensor.hpp"

#include <stdexcept>
#include <string>
#include <vector>

namespace gpt2 {
namespace {

__global__ void write_index_kernel(float* values, int count) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index < count) {
    values[index] = static_cast<float>(index);
  }
}

}  // namespace

int run_cuda_smoke_test() {
  int device_count = 0;
  GPT2_CUDA_CHECK(cudaGetDeviceCount(&device_count));
  if (device_count < 1) {
    throw std::runtime_error(
        "CUDA smoke test found no device. Run it on a GPU compute node.");
  }
  GPT2_CUDA_CHECK(cudaSetDevice(0));

  constexpr int count = 256;
  Tensor values(Shape{count}, DType::FP32, Device::CUDA);

  constexpr int threads = 128;
  const int blocks = (count + threads - 1) / threads;
  write_index_kernel<<<blocks, threads>>>(static_cast<float*>(values.data()), count);
  GPT2_CUDA_CHECK(cudaGetLastError());
  GPT2_CUDA_CHECK(cudaDeviceSynchronize());

  std::vector<float> host(static_cast<std::size_t>(count));
  values.copy_to_host(host.data(), host.size() * sizeof(float));
  for (int index = 0; index < count; ++index) {
    if (host[static_cast<std::size_t>(index)] != static_cast<float>(index)) {
      throw std::runtime_error("CUDA smoke test value mismatch at index " +
                               std::to_string(index));
    }
  }
  return 0;
}

}  // namespace gpt2
