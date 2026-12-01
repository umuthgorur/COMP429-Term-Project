#pragma once

#include <cstddef>

namespace gpt2 {

// One rank's view of tensor parallelism. This project does not use data
// parallelism or pipeline parallelism, so the NCCL world size is the tensor
// parallel size.
//
// The context is move-only. Phase 6 will store an NCCL communicator here, and
// that communicator must have a single owner. Phase 0 stores only integers and
// does not create a communicator.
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

  // Sums an FP32 buffer across ranks.
  // Tensor parallel size 1 is a no-op (the sum is the local value).
  // Tensor parallel size 2 or 4 is Phase 6 and throws NotImplemented.
  // Single-GPU inference must not require NCCL.
  void allreduce_fp32(float* data, std::size_t count) const;

 private:
  int tensor_parallel_size_ = 1;
  int rank_ = 0;
  int device_id_ = 0;
};

}  // namespace gpt2
