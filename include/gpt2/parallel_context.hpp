#pragma once

#include <cstddef>

namespace gpt2 {

// One rank's view of tensor parallelism: size, rank, and CUDA device id.
// This project does not use data parallelism or pipeline parallelism.
// NCCL communicators live in TensorParallelGroup, one per device, not here.
// allreduce_fp32 stays a no-op at size 1 and rejects every other size, because
// one buffer cannot take part in a multi-GPU collective.
class ParallelContext {
 public:
  ParallelContext(int tensor_parallel_size, int rank, int device_id);

  ParallelContext(const ParallelContext&) = delete;
  ParallelContext& operator=(const ParallelContext&) = delete;
  ParallelContext(ParallelContext&&) noexcept = default;
  ParallelContext& operator=(ParallelContext&&) noexcept = default;

  int tensor_parallel_size() const { return tensor_parallel_size_; }
  int rank() const { return rank_; }
  int device_id() const { return device_id_; }
  bool multi_gpu() const { return tensor_parallel_size_ > 1; }

  // Selects this rank's CUDA device. Requires a CUDA build.
  void bind_device() const;

  // Size 1 returns without touching the buffer. Any other size throws
  // NotImplemented. The real sum is TensorParallelGroup::allreduce_sum.
  void allreduce_fp32(float* data, std::size_t count) const;

 private:
  int tensor_parallel_size_ = 1;
  int rank_ = 0;
  int device_id_ = 0;
};

}  // namespace gpt2
