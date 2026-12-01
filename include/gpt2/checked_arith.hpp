#pragma once

#include <cstdint>
#include <limits>
#include <stdexcept>

namespace gpt2 {

// Multiplies two non-negative sizes and rejects wraparound.
inline std::int64_t checked_mul(std::int64_t a, std::int64_t b) {
  if (a < 0 || b < 0) {
    throw std::invalid_argument("size is negative");
  }
  if (a != 0 && b > std::numeric_limits<std::int64_t>::max() / a) {
    throw std::overflow_error("size overflows int64");
  }
  return a * b;
}

inline std::int64_t checked_add(std::int64_t a, std::int64_t b) {
  if (a < 0 || b < 0) {
    throw std::invalid_argument("size is negative");
  }
  if (a > std::numeric_limits<std::int64_t>::max() - b) {
    throw std::overflow_error("size overflows int64");
  }
  return a + b;
}

}  // namespace gpt2
