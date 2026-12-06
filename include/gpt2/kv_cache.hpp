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
// Phase 4 writes projected keys and values here during prefill and decode.
// Allocation is explicit so a host test can choose CPU without a GPU.
//
// Physical capacity is max_seq_len. The logical length is tokens_cached(),
// which may be shorter. A prefix of length T is not a packed [T, head_dim]
// tensor: the next head still begins max_seq_len * head_dim elements later.
// Bytes for one GPT-2 Small cache (K and V, TP=1, batch 1, capacity 1024):
//   2 * 12 * 1 * 12 * 1024 * 64 * 4 = 75,497,472.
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
  // Logical length shared by every layer. Negative means a failed cached
  // forward invalidated the cache; call reset() before using it again.
  int tokens_cached() const { return tokens_cached_; }
  bool allocated() const { return allocated_; }

  // Allocates K and V on the current CUDA device and zeroes them.
  // The current device must already be the rank's device (see ParallelContext::bind_device).
  void allocate();
  // Same buffers on CPU or CUDA. Zeroes both. Throws if this cache is already allocated.
  void allocate(Device device);

  // Drops the cached token count and zeroes memory when allocated.
  // Does not free the buffers. After reset, old positions are not readable:
  // the logical length is 0 and the bytes are 0.
  void reset();

  // A failed launch leaves the logical length unusable. The next require_compatible
  // throws until reset(). Physical bytes are not trusted after this call.
  void invalidate() noexcept;

  // Called once after every layer of a cached forward has been submitted.
  // Rejects a length outside [tokens_cached, max_seq_len].
  void commit(int length);

  // Throws unless the cache is allocated, valid, and matches this model,
  // batch, and device. tensor_parallel_size other than 1 is rejected by the model.
  void require_compatible(const ModelConfig& config, Device device, int batch) const;

  // Pointer to layer's [batch, local_heads, max_seq_len, head_dim] block.
  float* k_layer(int layer);
  const float* k_layer(int layer) const;
  float* v_layer(int layer);
  const float* v_layer(int layer) const;

  Tensor& k() { return k_; }
  const Tensor& k() const { return k_; }
  Tensor& v() { return v_; }
  const Tensor& v() const { return v_; }

 private:
  float* layer_pointer(Tensor& tensor, int layer) const;

  KVCacheLayout layout_{};
  int tokens_cached_ = 0;
  bool allocated_ = false;
  Tensor k_;
  Tensor v_;
};

}  // namespace gpt2
