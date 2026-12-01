#include "gpt2/feed_forward.hpp"

#include "gpt2/errors.hpp"
#include "gpt2/parallel_context.hpp"
#include "gpt2/tensor.hpp"

namespace gpt2 {

FeedForward::FeedForward(const ModelConfig& config) : config_(config) {}

void FeedForward::forward(const ParallelContext& parallel, const Tensor& x, Tensor& y) const {
  (void)parallel;
  (void)x;
  (void)y;
  throw NotImplemented(3, "FeedForward::forward");
}

}  // namespace gpt2
