#pragma once

// CUDA runtime checks for library code. Include this only from .cpp/.cu files.
// Every CUDA call in the engine should go through GPT2_CUDA_CHECK so failures
// surface as exceptions instead of being ignored.

#include "gpt2/build_info.hpp"

#if defined(GPT2_HAS_CUDA)

#include <cuda_runtime.h>

#include <sstream>
#include <stdexcept>
#include <string>

namespace gpt2 {

inline void cuda_check(cudaError_t error, const char* expression, const char* file,
                       int line) {
  if (error == cudaSuccess) {
    return;
  }
  std::ostringstream message;
  message << "CUDA error: " << cudaGetErrorString(error) << " ("
          << static_cast<int>(error) << ") at " << file << ":" << line
          << " while calling " << expression;
  throw std::runtime_error(message.str());
}

}  // namespace gpt2

#define GPT2_CUDA_CHECK(expression) \
  ::gpt2::cuda_check((expression), #expression, __FILE__, __LINE__)

#endif  // GPT2_HAS_CUDA
