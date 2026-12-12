#include "gpt2/feed_forward.hpp"

#include "gpt2/checked_arith.hpp"
#include "gpt2/forward.hpp"
#include "gpt2/ops.hpp"
#include "gpt2/parallel_context.hpp"
#include "gpt2/tensor.hpp"
#include "gpt2/weights.hpp"

#include <stdexcept>

namespace gpt2 {
namespace {

const float* read_float(const Tensor& tensor) {
  return static_cast<const float*>(tensor.data());
}

float* write_float(Tensor& tensor) { return static_cast<float*>(tensor.data()); }

}  // namespace

FeedForward::FeedForward(const ModelConfig& config) : config_(config) {}

void FeedForward::forward(const ParallelContext& parallel, const Tensor& x,
                          const TransformerBlockWeights& weights, Tensor& y,
                          ForwardWorkspace& workspace) const {
  if (config_.gelu != GeluType::TanhApprox) {
    throw std::invalid_argument("feed-forward requires gelu_new (tanh approximation)");
  }
  const Device device = x.device();
  const std::int64_t batch = x.shape().rank() == 3 ? x.shape()[0] : 0;
  const std::int64_t seq = x.shape().rank() == 3 ? x.shape()[1] : 0;
  const std::int64_t hidden = config_.hidden_size;
  const int tensor_parallel_size = parallel.tensor_parallel_size();
  const std::int64_t intermediate = config_.local_intermediate_size(tensor_parallel_size);
  require_hidden(x, batch, seq, hidden, device, "feed-forward input");
  require_hidden(y, batch, seq, hidden, device, "feed-forward output");
  if (weights.fc_weight.dtype() != DType::FP32 || weights.fc_weight.shape().rank() != 2 ||
      weights.fc_weight.shape()[0] != intermediate || weights.fc_weight.shape()[1] != hidden ||
      weights.proj_weight.dtype() != DType::FP32 || weights.proj_weight.shape().rank() != 2 ||
      weights.proj_weight.shape()[0] != hidden || weights.proj_weight.shape()[1] != intermediate) {
    throw std::invalid_argument("feed-forward weight shard has the wrong shape");
  }
  if (weights.fc_weight.device() != device || weights.proj_weight.device() != device) {
    throw std::invalid_argument("feed-forward weights are on the wrong device");
  }
  if (workspace.device() != device || workspace.batch() != batch || workspace.seq() != seq) {
    throw std::invalid_argument("feed-forward workspace does not match the activation");
  }

  const std::int64_t tokens = batch * seq;
  linear(tokens, hidden, intermediate, read_float(x), read_float(weights.fc_weight),
         write_float(workspace.ff), 1.f, 0.f, device, workspace.handle(), workspace.stream());
  if (config_.use_bias) {
    if (weights.fc_bias.shape().rank() != 1 || weights.fc_bias.shape()[0] != intermediate ||
        weights.proj_bias.shape().rank() != 1 || weights.proj_bias.shape()[0] != hidden) {
      throw std::invalid_argument("feed-forward bias shard has the wrong shape");
    }
    add_bias(write_float(workspace.ff), read_float(weights.fc_bias), write_float(workspace.ff),
             tokens, intermediate, device, workspace.stream());
  }
  gelu(write_float(workspace.ff), write_float(workspace.ff), checked_mul(tokens, intermediate),
       device, workspace.stream());
  linear(tokens, intermediate, hidden, read_float(workspace.ff), read_float(weights.proj_weight),
         write_float(y), 1.f, 0.f, device, workspace.handle(), workspace.stream());
  // Same rule as the attention output projection: one full bias after the sum.
  if (config_.use_bias && tensor_parallel_size == 1) {
    add_bias(write_float(y), read_float(weights.proj_bias), write_float(y), tokens, hidden, device,
             workspace.stream());
  }
}

}  // namespace gpt2
