#pragma once

#include "gpt2/model.hpp"
#include "gpt2/weights.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace gpt2 {

class KVCache;
struct ForwardRequest;

// One process, one communicator per visible GPU. Ranks are indexes into the
// CUDA_VISIBLE_DEVICES namespace, not physical PCI ids. TP=1 never creates
// NCCL. A CUDA group with TP>1 calls initialize_cuda, which fails if NCCL is
// missing or fewer devices are visible. It does not drop down to one GPU.
class TensorParallelGroup {
 public:
  TensorParallelGroup(int tensor_parallel_size, std::vector<int> devices);
  ~TensorParallelGroup();

  TensorParallelGroup(const TensorParallelGroup&) = delete;
  TensorParallelGroup& operator=(const TensorParallelGroup&) = delete;
  TensorParallelGroup(TensorParallelGroup&&) = delete;
  TensorParallelGroup& operator=(TensorParallelGroup&&) = delete;

  int size() const { return size_; }
  const std::vector<int>& devices() const { return devices_; }
  void bind(int rank) const;
  void* stream(int rank) const;
  void initialize_cuda();
  bool cuda_ready() const { return cuda_ready_; }

  // In-place SUM across every rank buffer. CPU adds the buffers in this thread.
  // CUDA enqueues one grouped NCCL all-reduce on the rank streams. Call it only
  // after every rank has enqueued the writes that produced those buffers.
  // TP=1 returns without counting a collective.
  void allreduce_sum(const std::vector<float*>& buffers, std::size_t count, Device device);
  std::uint64_t collective_count() const { return collectives_; }
  void reset_collective_count() { collectives_ = 0; }

 private:
  void shutdown() noexcept;

  int size_ = 1;
  std::vector<int> devices_;
  std::vector<void*> comms_;
  std::vector<void*> streams_;
  bool cuda_ready_ = false;
  std::uint64_t collectives_ = 0;
};

// Owns one sharded model, workspace, and KV cache per rank, and runs layers
// in lockstep so every all-reduce is grouped. This is the multi-GPU controller.
// GPT2Model::forward remains the single-rank path and still rejects TP>1.
class TensorParallelSession {
 public:
  TensorParallelSession(const ModelConfig& config, std::vector<int> devices, Device device);
  ~TensorParallelSession();

  TensorParallelSession(const TensorParallelSession&) = delete;
  TensorParallelSession& operator=(const TensorParallelSession&) = delete;

  int size() const;
  Device device() const;
  const std::vector<int>& devices() const;
  GPT2Model& model(int rank);
  const GPT2Model& model(int rank) const;

  void copy_full_weights(const GPT2Model& full);
  LoadReport load_weights(const std::string& directory);
  void reset_cache(int batch);
  int cache_tokens() const;
  int cache_capacity() const;

  // use_cache false leaves every rank cache untouched. use_cache true requires
  // reset_cache. Logits are written only on rank 0. Sampling stays on rank 0;
  // the caller copies the chosen token ids back as the next input.
  void forward(const Tensor& input_ids, const ForwardRequest& request, bool use_cache,
               Tensor& logits);

  std::uint64_t collective_count() const;
  void reset_collective_count();
  // Waits until work already submitted on every rank has finished.
  // Call it only after the launching thread has returned from forward.
  void synchronize() const;
  std::size_t weight_bytes(int rank) const;
  std::size_t cache_bytes(int rank) const;
  std::size_t workspace_bytes(int rank) const;
  std::string device_name(int rank) const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace gpt2
