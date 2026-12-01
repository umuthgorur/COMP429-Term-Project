#pragma once

namespace gpt2 {

inline bool cuda_enabled_in_build() {
#if defined(GPT2_HAS_CUDA)
  return true;
#else
  return false;
#endif
}

inline bool nccl_enabled_in_build() {
#if defined(GPT2_HAS_NCCL)
  return true;
#else
  return false;
#endif
}

}  // namespace gpt2
