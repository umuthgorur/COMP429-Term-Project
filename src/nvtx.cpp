#include "gpt2/nvtx.hpp"

#if defined(GPT2_HAS_NVTX)
#if defined(__has_include)
#if __has_include(<nvtx3/nvToolsExt.h>)
#include <nvtx3/nvToolsExt.h>
#else
#include <nvToolsExt.h>
#endif
#else
#include <nvToolsExt.h>
#endif
#endif

namespace gpt2 {

NvtxRange::NvtxRange(const char* name) {
#if defined(GPT2_HAS_NVTX)
  nvtxRangePushA(name == nullptr ? "" : name);
  active_ = true;
#else
  (void)name;
#endif
}

NvtxRange::~NvtxRange() {
#if defined(GPT2_HAS_NVTX)
  if (active_) {
    nvtxRangePop();
  }
#endif
}

}  // namespace gpt2
