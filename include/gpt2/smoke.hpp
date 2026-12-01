#pragma once

#include "gpt2/build_info.hpp"

#if defined(GPT2_HAS_CUDA)

namespace gpt2 {

// Allocates device memory, launches a tiny kernel, copies the buffer back,
// and checks the values. This validates the toolchain, not the model.
// Returns 0 on success. Throws std::runtime_error when CUDA reports an error
// or no device is visible.
int run_cuda_smoke_test();

}  // namespace gpt2

#endif
