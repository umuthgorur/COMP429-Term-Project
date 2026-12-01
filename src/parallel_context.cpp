#include "gpt2/parallel_context.hpp"

#include "gpt2/config.hpp"
#include "gpt2/errors.hpp"

#if defined(GPT2_HAS_CUDA)
#include "gpt2/cuda_check.hpp"
#endif

#include <stdexcept>

namespace gpt2 {

ParallelContext::ParallelContext(int tensor_parallel_size, int rank, int device_id)
    : tensor_parallel_size_(tensor_parallel_size), rank_(rank), device_id_(device_id) {
  require_supported_tensor_parallel_size(tensor_parallel_size_);
  if (rank_ < 0 || rank_ >= tensor_parallel_size_) {
    throw std::invalid_argument("rank is outside [0, tensor_parallel_size)");
  }
  if (device_id_ < 0) {
    throw std::invalid_argument("device_id must be >= 0");
  }
}

void ParallelContext::bind_device() const {
#if defined(GPT2_HAS_CUDA)
  GPT2_CUDA_CHECK(cudaSetDevice(device_id_));
#else
  throw std::runtime_error(
      "ParallelContext::bind_device requires a build with GPT2_ENABLE_CUDA=ON");
#endif
}

void ParallelContext::allreduce_fp32(float* data, std::size_t count) const {
  if (count > 0 && data == nullptr) {
    throw std::invalid_argument("allreduce data is null");
  }
  if (tensor_parallel_size_ == 1) {
    return;
  }
  throw NotImplemented(6, "ParallelContext::allreduce_fp32");
}

}  // namespace gpt2
