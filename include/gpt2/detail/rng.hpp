#pragma once

#include <cmath>
#include <cstdint>

// Host and device. SplitMix64 keyed by seed, step, and batch index.
// The uniform draw is in (0, 1]. Sampling uses it as an inverse-CDF threshold.
#if defined(__CUDACC__)
#define GPT2_HOST_DEVICE __host__ __device__
#else
#define GPT2_HOST_DEVICE
#endif

namespace gpt2 {

GPT2_HOST_DEVICE inline std::uint32_t sample_bits(std::uint64_t seed, std::uint64_t step,
                                                   int batch) {
  std::uint64_t x = seed;
  x ^= static_cast<std::uint64_t>(static_cast<std::uint32_t>(batch)) * 0x9E3779B97F4A7C15ULL;
  x ^= (step + 1ULL) * 0xD1B54A32D192ED03ULL;
  x += 0x9E3779B97F4A7C15ULL;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
  x ^= x >> 31;
  return static_cast<std::uint32_t>(x);
}

GPT2_HOST_DEVICE inline float sample_uniform(std::uint64_t seed, std::uint64_t step, int batch) {
  return (static_cast<float>(sample_bits(seed, step, batch)) + 1.f) * (1.f / 4294967296.f);
}

// sqrt(2/pi), the GPT-2 gelu_new coefficient. The cubic term is 0.044715.
GPT2_HOST_DEVICE inline float gelu_tanh(float x) {
  const float cube = x * x * x;
  const float inner = 0.7978845608028654f * (x + 0.044715f * cube);
  return 0.5f * x * (1.f + tanhf(inner));
}

}  // namespace gpt2

#undef GPT2_HOST_DEVICE
