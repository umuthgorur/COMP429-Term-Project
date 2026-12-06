#include "gpt2/cuda_check.hpp"
#include "gpt2/detail/ops_launch.hpp"

#include "reduce.cuh"

namespace gpt2 {
namespace detail {
namespace {

__device__ float negative_infinity() { return __int_as_float(0xFF800000); }

__device__ float warp_max(float value) {
  for (int offset = 16; offset > 0; offset >>= 1) {
    value = fmaxf(value, __shfl_down_sync(0xffffffff, value, offset));
  }
  return value;
}

__device__ float block_maximum(float value, float* shared) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  value = warp_max(value);
  if (lane == 0) {
    shared[warp] = value;
  }
  __syncthreads();
  const int warps = blockDim.x >> 5;
  value = (threadIdx.x < warps) ? shared[lane] : negative_infinity();
  if (warp == 0) {
    value = warp_max(value);
    if (lane == 0) {
      shared[0] = value;
    }
  }
  __syncthreads();
  return shared[0];
}

__global__ void softmax_kernel(const float* input, float* output, int rows, int width) {
  __shared__ float max_scratch[32];
  __shared__ double sum_scratch[32];
  for (int row = blockIdx.x; row < rows; row += gridDim.x) {
    const float* src = input + static_cast<std::int64_t>(row) * width;
    float* dst = output + static_cast<std::int64_t>(row) * width;
    float local_max = negative_infinity();
    for (int i = threadIdx.x; i < width; i += blockDim.x) {
      local_max = fmaxf(local_max, src[i]);
    }
    const float max_value = block_maximum(local_max, max_scratch);
    double local_sum = 0.0;
    for (int i = threadIdx.x; i < width; i += blockDim.x) {
      local_sum += exp(static_cast<double>(src[i]) - static_cast<double>(max_value));
    }
    const double sum = block_sum_double(local_sum, sum_scratch);
    const double inv = 1.0 / sum;
    for (int i = threadIdx.x; i < width; i += blockDim.x) {
      dst[i] = static_cast<float>(
          exp(static_cast<double>(src[i]) - static_cast<double>(max_value)) * inv);
    }
    __syncthreads();
  }
}

__global__ void causal_softmax_kernel(const float* scores, float* output, int rows, int query_len,
                                     int key_len, int query_offset, int key_offset, float scale,
                                     int row_stride) {
  __shared__ float max_values[32];
  __shared__ int max_seen[32];
  __shared__ double sum_scratch[32];
  for (int row = blockIdx.x; row < rows; row += gridDim.x) {
    const int query = row % query_len;
    const int query_position = query_offset + query;
    const float* src = scores + static_cast<std::int64_t>(row) * row_stride;
    float* dst = output + static_cast<std::int64_t>(row) * row_stride;
    MaxSeen local;
    local.value = 0.f;
    local.seen = 0;
    for (int key = threadIdx.x; key < key_len; key += blockDim.x) {
      if (key_offset + key > query_position) {
        continue;
      }
      const float value = src[key] * scale;
      if (!local.seen || value > local.value) {
        local.value = value;
        local.seen = 1;
      }
    }
    const MaxSeen reduced = block_max(local, max_values, max_seen);
    if (!reduced.seen) {
      for (int key = threadIdx.x; key < key_len; key += blockDim.x) {
        dst[key] = 0.f;
      }
      __syncthreads();
      continue;
    }
    double local_sum = 0.0;
    for (int key = threadIdx.x; key < key_len; key += blockDim.x) {
      if (key_offset + key > query_position) {
        continue;
      }
      local_sum += exp(static_cast<double>(src[key]) * static_cast<double>(scale) -
                       static_cast<double>(reduced.value));
    }
    const double sum = block_sum_double(local_sum, sum_scratch);
    const double inv = 1.0 / sum;
    for (int key = threadIdx.x; key < key_len; key += blockDim.x) {
      if (key_offset + key > query_position) {
        dst[key] = 0.f;
      } else {
        dst[key] = static_cast<float>(exp(static_cast<double>(src[key]) * static_cast<double>(scale) -
                                          static_cast<double>(reduced.value)) *
                                     inv);
      }
    }
    __syncthreads();
  }
}

}  // namespace

void softmax_cuda(const float* input, float* output, int rows, int width, void* stream) {
  constexpr int threads = 256;
  softmax_kernel<<<row_grid(rows), threads, 0, static_cast<cudaStream_t>(stream)>>>(input, output,
                                                                                    rows, width);
  GPT2_CUDA_CHECK(cudaGetLastError());
}

void causal_softmax_cuda(const float* scores, float* output, int batch, int heads, int query_len,
                         int key_len, std::int32_t query_offset, std::int32_t key_offset,
                         float scale, int row_stride, void* stream) {
  const int rows = batch * heads * query_len;
  constexpr int threads = 256;
  causal_softmax_kernel<<<row_grid(rows), threads, 0, static_cast<cudaStream_t>(stream)>>>(
      scores, output, rows, query_len, key_len, query_offset, key_offset, scale, row_stride);
  GPT2_CUDA_CHECK(cudaGetLastError());
}

}  // namespace detail
}  // namespace gpt2
