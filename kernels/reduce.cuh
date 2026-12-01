#pragma once

// Block reductions for one warp-aligned power-of-two block size.
// shared must hold blockDim.x floats and is undefined on return except
// where a function documents that shared[0] holds the result.

#include <cuda_runtime.h>

namespace gpt2 {
namespace detail {

// Device-only helpers. static keeps the NVCC host stub inside this
// translation unit; inline lets a TU include the header without using
// every helper. __forceinline__ is the device call convention.
#define GPT2_DEVICE_FN static inline __device__ __forceinline__

GPT2_DEVICE_FN float warp_sum(float value) {
  for (int offset = 16; offset > 0; offset >>= 1) {
    value += __shfl_down_sync(0xffffffff, value, offset);
  }
  return value;
}

GPT2_DEVICE_FN double warp_sum_double(double value) {
  for (int offset = 16; offset > 0; offset >>= 1) {
    value += __shfl_down_sync(0xffffffff, value, offset);
  }
  return value;
}

GPT2_DEVICE_FN double block_sum_double(double value, double* shared) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  value = warp_sum_double(value);
  if (lane == 0) {
    shared[warp] = value;
  }
  __syncthreads();
  const int warps = blockDim.x >> 5;
  value = (threadIdx.x < warps) ? shared[lane] : 0.0;
  if (warp == 0) {
    value = warp_sum_double(value);
    if (lane == 0) {
      shared[0] = value;
    }
  }
  __syncthreads();
  return shared[0];
}

GPT2_DEVICE_FN float block_sum(float value, float* shared) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  value = warp_sum(value);
  if (lane == 0) {
    shared[warp] = value;
  }
  __syncthreads();
  const int warps = blockDim.x >> 5;
  value = (threadIdx.x < warps) ? shared[lane] : 0.f;
  if (warp == 0) {
    value = warp_sum(value);
    if (lane == 0) {
      shared[0] = value;
    }
  }
  __syncthreads();
  return shared[0];
}

struct MaxSeen {
  float value;
  int seen;
};

GPT2_DEVICE_FN MaxSeen better_max(MaxSeen left, MaxSeen right) {
  if (!right.seen) {
    return left;
  }
  if (!left.seen || right.value > left.value) {
    return right;
  }
  return left;
}

GPT2_DEVICE_FN MaxSeen warp_max(MaxSeen value) {
  for (int offset = 16; offset > 0; offset >>= 1) {
    MaxSeen other;
    other.value = __shfl_down_sync(0xffffffff, value.value, offset);
    other.seen = __shfl_down_sync(0xffffffff, value.seen, offset);
    value = better_max(value, other);
  }
  return value;
}

GPT2_DEVICE_FN MaxSeen block_max(MaxSeen value, float* shared_values, int* shared_seen) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  value = warp_max(value);
  if (lane == 0) {
    shared_values[warp] = value.value;
    shared_seen[warp] = value.seen;
  }
  __syncthreads();
  const int warps = blockDim.x >> 5;
  MaxSeen gathered;
  gathered.value = 0.f;
  gathered.seen = 0;
  if (threadIdx.x < warps) {
    gathered.value = shared_values[lane];
    gathered.seen = shared_seen[lane];
  }
  if (warp == 0) {
    gathered = warp_max(gathered);
    if (lane == 0) {
      shared_values[0] = gathered.value;
      shared_seen[0] = gathered.seen;
    }
  }
  __syncthreads();
  gathered.value = shared_values[0];
  gathered.seen = shared_seen[0];
  return gathered;
}

struct ArgMax {
  float value;
  int index;
};

GPT2_DEVICE_FN ArgMax better_arg(ArgMax left, ArgMax right) {
  if (right.index < 0) {
    return left;
  }
  if (left.index < 0 || right.value > left.value ||
      (right.value == left.value && right.index < left.index)) {
    return right;
  }
  return left;
}

GPT2_DEVICE_FN ArgMax warp_arg(ArgMax value) {
  for (int offset = 16; offset > 0; offset >>= 1) {
    ArgMax other;
    other.value = __shfl_down_sync(0xffffffff, value.value, offset);
    other.index = __shfl_down_sync(0xffffffff, value.index, offset);
    value = better_arg(value, other);
  }
  return value;
}

GPT2_DEVICE_FN ArgMax block_arg(ArgMax value, float* shared_values, int* shared_index) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  value = warp_arg(value);
  if (lane == 0) {
    shared_values[warp] = value.value;
    shared_index[warp] = value.index;
  }
  __syncthreads();
  const int warps = blockDim.x >> 5;
  ArgMax gathered;
  gathered.value = 0.f;
  gathered.index = -1;
  if (threadIdx.x < warps) {
    gathered.value = shared_values[lane];
    gathered.index = shared_index[lane];
  }
  if (warp == 0) {
    gathered = warp_arg(gathered);
    if (lane == 0) {
      shared_values[0] = gathered.value;
      shared_index[0] = gathered.index;
    }
  }
  __syncthreads();
  gathered.value = shared_values[0];
  gathered.index = shared_index[0];
  return gathered;
}

#undef GPT2_DEVICE_FN

inline int row_grid(int rows) {
  if (rows < 1) {
    return 1;
  }
  return rows > 65535 ? 65535 : rows;
}

inline int element_grid(std::int64_t count, int threads) {
  const std::int64_t blocks = (count + threads - 1) / threads;
  if (blocks < 1) {
    return 1;
  }
  if (blocks > 65535) {
    return 65535;
  }
  return static_cast<int>(blocks);
}

}  // namespace detail
}  // namespace gpt2
