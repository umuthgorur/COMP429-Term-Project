#include "gpt2/cuda_check.hpp"
#include "gpt2/detail/ops_launch.hpp"

#include "reduce.cuh"

namespace gpt2 {
namespace detail {
namespace {

__global__ void split_heads_kernel(const float* token_major, float* head_major, int seq, int heads,
                                   int head_dim, std::int64_t count) {
  const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
  const int hidden = heads * head_dim;
  for (std::int64_t index = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       index < count; index += stride) {
    const int dim = static_cast<int>(index % head_dim);
    std::int64_t rest = index / head_dim;
    const int position = static_cast<int>(rest % seq);
    rest /= seq;
    const int head = static_cast<int>(rest % heads);
    const int batch = static_cast<int>(rest / heads);
    const std::int64_t source =
        (static_cast<std::int64_t>(batch) * seq + position) * hidden +
        static_cast<std::int64_t>(head) * head_dim + dim;
    head_major[index] = token_major[source];
  }
}

__global__ void merge_heads_kernel(const float* head_major, float* token_major, int seq, int heads,
                                   int head_dim, std::int64_t count) {
  const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
  const int hidden = heads * head_dim;
  for (std::int64_t index = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       index < count; index += stride) {
    const int dim = static_cast<int>(index % hidden);
    const std::int64_t token = index / hidden;
    const int head = dim / head_dim;
    const int within = dim - head * head_dim;
    const int position = static_cast<int>(token % seq);
    const int batch = static_cast<int>(token / seq);
    const std::int64_t source =
        ((static_cast<std::int64_t>(batch) * heads + head) * seq + position) * head_dim + within;
    token_major[index] = head_major[source];
  }
}

__global__ void gather_token_kernel(const float* src, float* dst, int seq, int hidden,
                                    int token_index, std::int64_t count) {
  const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
  for (std::int64_t index = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       index < count; index += stride) {
    const int column = static_cast<int>(index % hidden);
    const int batch = static_cast<int>(index / hidden);
    const std::int64_t source =
        (static_cast<std::int64_t>(batch) * seq + token_index) * hidden + column;
    dst[index] = src[source];
  }
}

}  // namespace

void split_heads_cuda(const float* token_major, float* head_major, int batch, int seq, int heads,
                      int head_dim, void* stream) {
  const std::int64_t count =
      static_cast<std::int64_t>(batch) * seq * heads * head_dim;
  constexpr int threads = 256;
  split_heads_kernel<<<element_grid(count, threads), threads, 0, static_cast<cudaStream_t>(stream)>>>(
      token_major, head_major, seq, heads, head_dim, count);
  GPT2_CUDA_CHECK(cudaGetLastError());
}

void merge_heads_cuda(const float* head_major, float* token_major, int batch, int seq, int heads,
                      int head_dim, void* stream) {
  const std::int64_t count =
      static_cast<std::int64_t>(batch) * seq * heads * head_dim;
  constexpr int threads = 256;
  merge_heads_kernel<<<element_grid(count, threads), threads, 0, static_cast<cudaStream_t>(stream)>>>(
      head_major, token_major, seq, heads, head_dim, count);
  GPT2_CUDA_CHECK(cudaGetLastError());
}

__global__ void write_cached_heads_kernel(const float* src, float* dst, int heads, int query_len,
                                         int capacity, int head_dim, int position,
                                         std::int64_t count) {
  const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
  for (std::int64_t index = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       index < count; index += stride) {
    const int dim = static_cast<int>(index % head_dim);
    std::int64_t rest = index / head_dim;
    const int query = static_cast<int>(rest % query_len);
    rest /= query_len;
    const int head = static_cast<int>(rest % heads);
    const int batch = static_cast<int>(rest / heads);
    const std::int64_t head_index = static_cast<std::int64_t>(batch) * heads + head;
    const std::int64_t source =
        (head_index * query_len + query) * head_dim + dim;
    const std::int64_t destination =
        (head_index * capacity + position + query) * head_dim + dim;
    dst[destination] = src[source];
  }
}

void gather_token_cuda(const float* src, float* dst, int batch, int seq, int hidden, int token_index,
                       void* stream) {
  const std::int64_t count = static_cast<std::int64_t>(batch) * hidden;
  constexpr int threads = 256;
  gather_token_kernel<<<element_grid(count, threads), threads, 0, static_cast<cudaStream_t>(stream)>>>(
      src, dst, seq, hidden, token_index, count);
  GPT2_CUDA_CHECK(cudaGetLastError());
}

void write_cached_heads_cuda(const float* src, float* dst, int batch, int heads, int query_len,
                             int capacity, int head_dim, int position, void* stream) {
  const std::int64_t count =
      static_cast<std::int64_t>(batch) * heads * query_len * head_dim;
  constexpr int threads = 256;
  write_cached_heads_kernel<<<element_grid(count, threads), threads, 0,
                              static_cast<cudaStream_t>(stream)>>>(
      src, dst, heads, query_len, capacity, head_dim, position, count);
  GPT2_CUDA_CHECK(cudaGetLastError());
}

}  // namespace detail
}  // namespace gpt2
