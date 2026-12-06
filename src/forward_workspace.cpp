#include "gpt2/forward.hpp"

#include "gpt2/ops.hpp"

#include <stdexcept>
#include <string>
#include <utility>

namespace gpt2 {
namespace {

bool same_shape(const Tensor& tensor, const Shape& shape, DType dtype, Device device) {
  if (tensor.dtype() != dtype || tensor.device() != device || tensor.data() == nullptr) {
    return false;
  }
  if (tensor.shape().rank() != shape.rank()) {
    return false;
  }
  for (int index = 0; index < shape.rank(); ++index) {
    if (tensor.shape()[index] != shape[index]) {
      return false;
    }
  }
  return true;
}

void assign_tensor(Tensor& tensor, Shape shape, DType dtype, Device device) {
  if (same_shape(tensor, shape, dtype, device)) {
    return;
  }
  tensor = Tensor(std::move(shape), dtype, device);
}

}  // namespace

ForwardWorkspace::~ForwardWorkspace() = default;

ForwardWorkspace::ForwardWorkspace(ForwardWorkspace&&) noexcept = default;

ForwardWorkspace& ForwardWorkspace::operator=(ForwardWorkspace&&) noexcept = default;

CublasHandle* ForwardWorkspace::handle() {
  if (device_ != Device::CUDA) {
    return nullptr;
  }
  if (!cublas_) {
    cublas_.reset(new CublasHandle());
  }
  return cublas_.get();
}

void ForwardWorkspace::prepare(const ModelConfig& config, std::int64_t batch, std::int64_t seq,
                               Device device, bool last_token_only, std::int64_t score_columns) {
  if (batch <= 0 || seq <= 0) {
    throw std::invalid_argument("forward batch and sequence must be positive");
  }
  if (score_columns < 0) {
    score_columns = seq;
  }
  if (score_columns < seq) {
    throw std::invalid_argument("score columns are shorter than the query length");
  }
  const bool reuse = device_ == device && batch_ == batch && seq_ == seq &&
                     last_token_only_ == last_token_only && score_columns_ == score_columns &&
                     state.data() != nullptr;
  device_ = device;
  batch_ = batch;
  seq_ = seq;
  last_token_only_ = last_token_only;
  score_columns_ = score_columns;
  if (reuse) {
    return;
  }

  const std::int64_t hidden = config.hidden_size;
  const std::int64_t heads = config.num_heads;
  const std::int64_t head_dim = config.head_dim;
  const std::int64_t intermediate = config.intermediate_size;
  assign_tensor(state, Shape{batch, seq, hidden}, DType::FP32, device);
  assign_tensor(norm, Shape{batch, seq, hidden}, DType::FP32, device);
  assign_tensor(q, Shape{batch, seq, hidden}, DType::FP32, device);
  assign_tensor(k, Shape{batch, seq, hidden}, DType::FP32, device);
  assign_tensor(v, Shape{batch, seq, hidden}, DType::FP32, device);
  assign_tensor(q_heads, Shape{batch, heads, seq, head_dim}, DType::FP32, device);
  assign_tensor(k_heads, Shape{batch, heads, seq, head_dim}, DType::FP32, device);
  assign_tensor(v_heads, Shape{batch, heads, seq, head_dim}, DType::FP32, device);
  assign_tensor(scores, Shape{batch, heads, seq, score_columns}, DType::FP32, device);
  assign_tensor(context, Shape{batch, heads, seq, head_dim}, DType::FP32, device);
  assign_tensor(merged, Shape{batch, seq, hidden}, DType::FP32, device);
  assign_tensor(proj, Shape{batch, seq, hidden}, DType::FP32, device);
  assign_tensor(ff, Shape{batch, seq, intermediate}, DType::FP32, device);
  if (last_token_only) {
    assign_tensor(gathered, Shape{batch, hidden}, DType::FP32, device);
  } else {
    gathered = Tensor();
  }
  assign_tensor(device_tokens, Shape{batch, seq}, DType::INT32, device);
  assign_tensor(device_positions, Shape{batch, seq}, DType::INT32, device);
}

void require_hidden(const Tensor& tensor, std::int64_t batch, std::int64_t seq, std::int64_t hidden,
                    Device device, const char* name) {
  if (tensor.dtype() != DType::FP32 || tensor.device() != device || tensor.shape().rank() != 3 ||
      tensor.shape()[0] != batch || tensor.shape()[1] != seq || tensor.shape()[2] != hidden) {
    throw std::invalid_argument(std::string(name) + " must be FP32 [batch, seq, hidden] on the weight device");
  }
}

}  // namespace gpt2
