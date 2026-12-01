#include "gpt2/cuda_check.hpp"
#include "gpt2/detail/ops_launch.hpp"
#include "gpt2/detail/rng.hpp"

#include "reduce.cuh"

namespace gpt2 {
namespace detail {
namespace {

__global__ void greedy_kernel(const float* logits, int* token_ids, int vocab) {
  __shared__ float values[32];
  __shared__ int indices[32];
  const float* row = logits + static_cast<std::int64_t>(blockIdx.x) * vocab;
  ArgMax best;
  best.value = 0.f;
  best.index = -1;
  for (int token = threadIdx.x; token < vocab; token += blockDim.x) {
    ArgMax candidate;
    candidate.value = row[token];
    candidate.index = token;
    best = better_arg(best, candidate);
  }
  best = block_arg(best, values, indices);
  if (threadIdx.x == 0) {
    token_ids[blockIdx.x] = best.index;
  }
}

__global__ void categorical_kernel(const float* logits, int* token_ids, int vocab,
                                   float temperature, std::uint64_t seed, std::uint64_t step) {
  __shared__ float max_scratch[32];
  __shared__ double sum_scratch[32];
  __shared__ float prefix[256];
  __shared__ float chunk_mass[256];
  const int batch = blockIdx.x;
  const float* row = logits + static_cast<std::int64_t>(batch) * vocab;
  float local_max = __int_as_float(0xFF800000);
  for (int token = threadIdx.x; token < vocab; token += blockDim.x) {
    local_max = fmaxf(local_max, row[token]);
  }
  for (int offset = 16; offset > 0; offset >>= 1) {
    local_max = fmaxf(local_max, __shfl_down_sync(0xffffffff, local_max, offset));
  }
  if ((threadIdx.x & 31) == 0) {
    max_scratch[threadIdx.x >> 5] = local_max;
  }
  __syncthreads();
  if (threadIdx.x < (blockDim.x >> 5)) {
    local_max = max_scratch[threadIdx.x];
  } else {
    local_max = __int_as_float(0xFF800000);
  }
  if ((threadIdx.x >> 5) == 0) {
    for (int offset = 16; offset > 0; offset >>= 1) {
      local_max = fmaxf(local_max, __shfl_down_sync(0xffffffff, local_max, offset));
    }
    if (threadIdx.x == 0) {
      max_scratch[0] = local_max;
    }
  }
  __syncthreads();
  const float max_value = max_scratch[0];

  const int chunk = (vocab + blockDim.x - 1) / blockDim.x;
  const int begin = threadIdx.x * chunk;
  const int end = begin + chunk < vocab ? begin + chunk : vocab;
  double local_sum = 0.0;
  for (int token = begin; token < end; ++token) {
    local_sum += exp((static_cast<double>(row[token]) - static_cast<double>(max_value)) /
                     static_cast<double>(temperature));
  }
  const double total = block_sum_double(local_sum, sum_scratch);
  chunk_mass[threadIdx.x] = static_cast<float>(local_sum / total);
  __syncthreads();

  prefix[threadIdx.x] = chunk_mass[threadIdx.x];
  __syncthreads();
  for (int offset = 1; offset < blockDim.x; offset <<= 1) {
    float add = 0.f;
    if (threadIdx.x >= offset) {
      add = prefix[threadIdx.x - offset];
    }
    __syncthreads();
    if (threadIdx.x >= offset) {
      prefix[threadIdx.x] += add;
    }
    __syncthreads();
  }
  const float draw = sample_uniform(seed, step, batch);
  const float inclusive = prefix[threadIdx.x];
  const float exclusive = inclusive - chunk_mass[threadIdx.x];
  const bool nonempty = begin < vocab;
  const int next_begin = (threadIdx.x + 1) * chunk;
  const bool last_nonempty = nonempty && next_begin >= vocab;
  const bool mine =
      nonempty && draw >= exclusive && (draw < inclusive || last_nonempty);
  if (mine) {
    float cdf = exclusive;
    int choice = end - 1;
    for (int token = begin; token < end; ++token) {
      cdf += static_cast<float>(exp((static_cast<double>(row[token]) - max_value) / temperature) /
                               total);
      if (cdf >= draw) {
        choice = token;
        break;
      }
    }
    token_ids[batch] = choice;
  }
}

}  // namespace

void greedy_sample_cuda(const float* logits, std::int32_t* token_ids, int batch, int vocab,
                        void* stream) {
  constexpr int threads = 256;
  greedy_kernel<<<batch, threads, 0, static_cast<cudaStream_t>(stream)>>>(logits, token_ids, vocab);
  GPT2_CUDA_CHECK(cudaGetLastError());
}

void categorical_sample_cuda(const float* logits, std::int32_t* token_ids, int batch, int vocab,
                             float temperature, std::uint64_t seed, std::uint64_t step,
                             void* stream) {
  constexpr int threads = 256;
  categorical_kernel<<<batch, threads, 0, static_cast<cudaStream_t>(stream)>>>(
      logits, token_ids, vocab, temperature, seed, step);
  GPT2_CUDA_CHECK(cudaGetLastError());
}

}  // namespace detail
}  // namespace gpt2
