#include "forward_suite.hpp"

#include <cuda_runtime.h>

#include <iostream>
#include <stdexcept>

#ifndef GPT2_FORWARD_FIXTURE
#error "GPT2_FORWARD_FIXTURE must point at tests/fixtures/forward/synthetic.txt"
#endif

int main() {
  int devices = 0;
  if (cudaGetDeviceCount(&devices) != cudaSuccess || devices < 1) {
    std::cerr << "forward CUDA test found no device\n";
    return 1;
  }
  try {
    return gpt2_forward_test::run_forward_suite(gpt2::Device::CUDA, GPT2_FORWARD_FIXTURE);
  } catch (const std::exception& ex) {
    std::cerr << "forward CUDA test aborted: " << ex.what() << '\n';
    return 1;
  }
}
