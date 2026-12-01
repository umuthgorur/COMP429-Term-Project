#pragma once

#include "gpt2/tensor.hpp"

#include <cstddef>
#include <cstdint>

namespace gpt2 {

struct ModelConfig;

// K and V for every layer, holding only this rank's attention heads.
//
// Layout of each buffer, row-major:
//   [num_layers, batch, num_local_heads, max_seq_len, head_dim]
//
// offset(layer, batch, head, token, dim) =
//   ((((layer * batch_size + batch) * num_local_heads + head) * max_seq_len
//     + token) * head_dim + dim
//
// Phase 4 fills these buffers during prefill and decode. Phase 0 can describe
// the layout and, on a CUDA build, allocate it. Allocation is explicit so host
// tests do not need a GPU.
struct KVCacheLayout {
  int num_layers = 0;
  int batch_size = 0;
  int num_local_heads = 0;
  int max_seq_len = 0;
  int head_dim = 0;

  std::int64_t elements_per_buffer() const;
  std::size_t bytes_per_buffer() const;
  std::size_t offset(int layer, int batch, int head, int token, int dim) const;
};

class KVCache {
 public:
  KVCache(const ModelConfig& config, int tensor_parallel_size, int batch_size);

  const KVCacheLayout& layout() const { return layout_; }
  int tokens_cached() const { return tokens_cached_; }
  bool allocated() const { return allocated_; }

  // Allocates K and V on the current CUDA device and zeroes them.
  // The current device must already be the rank's device (see ParallelContext::bind_device).
  void allocate();

  // Drops the cached token count and zeroes device memory when allocated.
  // Does not free the buffers.
  void reset();

  Tensor& k() { return k_; }
  const Tensor& k() const { return k_; }
  Tensor& v() { return v_; }
  const Tensor& v() const { return v_; }

 private:
  KVCacheLayout layout_{};
  int tokens_cached_ = 0;
  bool allocated_ = false;
  Tensor k_;
  Tensor v_;
};

}  // namespace gpt2
