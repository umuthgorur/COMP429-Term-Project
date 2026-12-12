#pragma once

#include "gpt2/config.hpp"
#include "gpt2/tensor.hpp"

#include <cstdint>
#include <memory>

namespace gpt2 {

class CublasHandle;

// Host-side options for one forward call.
// position_ids is a host pointer of length batch * seq, or null.
// Null positions mean position_offset + 0 .. seq-1. The offset only changes
// the position embedding. It does not read a KV cache.
// stream is a cudaStream_t, or null for the default stream. CPU ignores it.
// The model forward does not synchronize. The caller synchronizes before
// reading device logits.
struct ForwardRequest {
  const std::int32_t* position_ids = nullptr;
  std::int32_t position_offset = 0;
  bool last_token_only = false;
  void* stream = nullptr;
};

// Scratch buffers for one model. Reused across layers and later forward calls
// with the same shape and device. Not safe for two threads to share.
// The next forward overwrites every buffer. Caller-owned logits are not part
// of this workspace and stay valid until the caller reuses that tensor.
class ForwardWorkspace {
 public:
  ForwardWorkspace() = default;
  ~ForwardWorkspace();
  ForwardWorkspace(const ForwardWorkspace&) = delete;
  ForwardWorkspace& operator=(const ForwardWorkspace&) = delete;
  ForwardWorkspace(ForwardWorkspace&&) noexcept;
  ForwardWorkspace& operator=(ForwardWorkspace&&) noexcept;

  // score_columns < 0 sizes the score buffer as [batch, heads, seq, seq].
  // A positive value sizes it as [batch, heads, seq, score_columns] so a
  // one-token decode can reuse a capacity-wide row across growing cache lengths.
  // local_heads and local_intermediate below 0 mean the full model widths.
  // Tensor-parallel ranks pass the sharded widths. Q, K, V, and the merged
  // heads then use local_heads * head_dim, not the residual hidden size.
  void prepare(const ModelConfig& config, std::int64_t batch, std::int64_t seq, Device device,
               bool last_token_only, std::int64_t score_columns = -1, int local_heads = -1,
               int local_intermediate = -1);
  void set_stream(void* stream) { stream_ = stream; }
  void* stream() const { return stream_; }
  CublasHandle* handle();

  // Sum of the scratch tensors currently allocated. Zero before prepare.
  std::size_t nbytes() const;

  Device device() const { return device_; }
  std::int64_t batch() const { return batch_; }
  std::int64_t seq() const { return seq_; }
  bool last_token_only() const { return last_token_only_; }
  std::int64_t score_columns() const { return score_columns_; }

  Tensor state;
  Tensor norm;
  Tensor q;
  Tensor k;
  Tensor v;
  Tensor q_heads;
  Tensor k_heads;
  Tensor v_heads;
  Tensor scores;
  Tensor context;
  Tensor merged;
  Tensor proj;
  Tensor ff;
  Tensor gathered;
  Tensor device_tokens;
  Tensor device_positions;

 private:
  Device device_ = Device::CPU;
  std::int64_t batch_ = 0;
  std::int64_t seq_ = 0;
  bool last_token_only_ = false;
  std::int64_t score_columns_ = 0;
  int local_heads_ = 0;
  int local_intermediate_ = 0;
  void* stream_ = nullptr;
  std::unique_ptr<CublasHandle> cublas_;
};

void require_hidden(const Tensor& tensor, std::int64_t batch, std::int64_t seq, std::int64_t hidden,
                    Device device, const char* name);

}  // namespace gpt2
