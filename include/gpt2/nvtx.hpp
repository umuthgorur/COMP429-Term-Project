#pragma once

// Host-side NVTX ranges for Nsight Systems. A host-only build, and a CUDA
// build configured without GPT2_ENABLE_NVTX, compiles these to nothing.
// A push marks when the host submitted the region. It is not the GPU duration.

namespace gpt2 {

class NvtxRange {
 public:
  explicit NvtxRange(const char* name);
  ~NvtxRange();

  NvtxRange(const NvtxRange&) = delete;
  NvtxRange& operator=(const NvtxRange&) = delete;

 private:
#if defined(GPT2_HAS_NVTX)
  bool active_ = false;
#endif
};

}  // namespace gpt2
