#include "gpt2/tensor_parallel.hpp"

#include <iostream>
#include <string>
#include <vector>

#if defined(GPT2_HAS_CUDA)
#include "gpt2/cuda_check.hpp"
#endif

namespace {

int fail(const std::string& message) {
  std::cerr << "gpt2_test_nccl: " << message << '\n';
  return 1;
}

}  // namespace

int main(int argc, char** argv) {
#if !defined(GPT2_HAS_NCCL)
  (void)argc;
  (void)argv;
  return fail("this binary was built without NCCL");
#else
  int gpus = 0;
  for (int index = 1; index < argc; ++index) {
    const std::string argument = argv[index];
    if (argument == "--gpus" && index + 1 < argc) {
      gpus = std::stoi(argv[++index]);
    } else {
      return fail("usage: gpt2_test_nccl --gpus 2|4");
    }
  }
  if (gpus != 2 && gpus != 4) {
    return fail("usage: gpt2_test_nccl --gpus 2|4");
  }
  int visible = 0;
  GPT2_CUDA_CHECK(cudaGetDeviceCount(&visible));
  if (visible < gpus) {
    return fail("need " + std::to_string(gpus) + " visible CUDA devices, found " + std::to_string(visible));
  }
  try {
    std::vector<int> devices(static_cast<std::size_t>(gpus));
    for (int rank = 0; rank < gpus; ++rank) {
      devices[static_cast<std::size_t>(rank)] = rank;
    }
    gpt2::TensorParallelGroup group(gpus, devices);
    group.initialize_cuda();
    constexpr int kCount = 128;
    std::vector<gpt2::Tensor> buffers;
    buffers.reserve(static_cast<std::size_t>(gpus));
    for (int rank = 0; rank < gpus; ++rank) {
      group.bind(rank);
      std::vector<float> host(kCount, static_cast<float>(rank + 1));
      gpt2::Tensor tensor(gpt2::Shape{kCount}, gpt2::DType::FP32, gpt2::Device::CUDA);
      tensor.copy_from_host(host.data(), host.size() * sizeof(float));
      buffers.push_back(std::move(tensor));
    }
    std::vector<float*> pointers(static_cast<std::size_t>(gpus));
    for (int rank = 0; rank < gpus; ++rank) {
      pointers[static_cast<std::size_t>(rank)] = static_cast<float*>(buffers[static_cast<std::size_t>(rank)].data());
    }
    const float once = static_cast<float>(gpus * (gpus + 1) / 2);
    group.allreduce_sum(pointers, kCount, gpt2::Device::CUDA);
    for (int rank = 0; rank < gpus; ++rank) {
      group.bind(rank);
      std::vector<float> host(kCount);
      buffers[static_cast<std::size_t>(rank)].copy_to_host(host.data(), host.size() * sizeof(float));
      for (float value : host) {
        if (value != once) {
          return fail("first all-reduce produced " + std::to_string(value) + " on rank " + std::to_string(rank));
        }
      }
    }
    group.allreduce_sum(pointers, kCount, gpt2::Device::CUDA);
    const float twice = once * static_cast<float>(gpus);
    for (int rank = 0; rank < gpus; ++rank) {
      group.bind(rank);
      std::vector<float> host(kCount);
      buffers[static_cast<std::size_t>(rank)].copy_to_host(host.data(), host.size() * sizeof(float));
      for (float value : host) {
        if (value != twice) {
          return fail("second all-reduce produced " + std::to_string(value) + " on rank " + std::to_string(rank));
        }
      }
    }
    if (group.collective_count() != 2) {
      return fail("collective count is not 2");
    }
  } catch (const std::exception& ex) {
    return fail(ex.what());
  }
  std::cout << "gpt2_test_nccl passed gpus " << gpus << '\n';
  return 0;
#endif
}
