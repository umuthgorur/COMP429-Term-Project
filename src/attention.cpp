#include "gpt2/attention.hpp"

#include "gpt2/forward.hpp"
#include "gpt2/kv_cache.hpp"
#include "gpt2/ops.hpp"
#include "gpt2/parallel_context.hpp"
#include "gpt2/tensor.hpp"
#include "gpt2/weights.hpp"

#include <stdexcept>
#include <string>

namespace gpt2 {
namespace {

const float* read_float(const Tensor& tensor) {
  return static_cast<const float*>(tensor.data());
}

float* write_float(Tensor& tensor) { return static_cast<float*>(tensor.data()); }

void require_matrix(const Tensor& tensor, std::int64_t rows, std::int64_t cols, Device device,
                    const char* name) {
  if (tensor.dtype() != DType::FP32 || tensor.device() != device || tensor.shape().rank() != 2 ||
      tensor.shape()[0] != rows || tensor.shape()[1] != cols || tensor.data() == nullptr) {
    throw std::invalid_argument(std::string(name) + " weight has the wrong shape or device");
  }
}

void require_vector(const Tensor& tensor, std::int64_t length, Device device, const char* name) {
  if (tensor.dtype() != DType::FP32 || tensor.device() != device || tensor.shape().rank() != 1 ||
      tensor.shape()[0] != length || tensor.data() == nullptr) {
    throw std::invalid_argument(std::string(name) + " bias has the wrong shape or device");
  }
}

void project(const Tensor& x, const Tensor& weight, const Tensor* bias, Tensor& y,
             std::int64_t tokens, std::int64_t in_features, std::int64_t out_features,
             ForwardWorkspace& workspace) {
  linear(tokens, in_features, out_features, read_float(x), read_float(weight), write_float(y), 1.f,
         0.f, x.device(), workspace.handle(), workspace.stream());
  if (bias != nullptr) {
    add_bias(write_float(y), read_float(*bias), write_float(y), tokens, out_features, x.device(),
             workspace.stream());
  }
}

void attend_cached(const Tensor& x, const TransformerBlockWeights& weights, KVCache& cache,
                   Tensor& y, ForwardWorkspace& workspace, const Tensor* q_bias,
                   const Tensor* k_bias, const Tensor* v_bias, const Tensor* proj_bias,
                   int layer, std::int64_t batch, std::int64_t seq, std::int64_t hidden,
                   std::int64_t qkv_width, std::int64_t heads, std::int64_t head_dim) {
  if (cache.tokens_cached() < 0 || !cache.allocated()) {
    throw std::invalid_argument("KV cache is not ready");
  }
  if (cache.layout().batch_size != batch || cache.layout().num_local_heads != heads ||
      cache.layout().head_dim != head_dim) {
    throw std::invalid_argument("KV cache layout does not match attention");
  }
  const int cached = cache.tokens_cached();
  if (cached > 0 && seq != 1) {
    throw std::invalid_argument("a non-empty KV cache accepts one new token");
  }
  const std::int64_t key_len = static_cast<std::int64_t>(cached) + seq;
  const std::int64_t capacity = cache.layout().max_seq_len;
  if (key_len > capacity) {
    throw std::invalid_argument("KV cache capacity exceeded");
  }
  if (workspace.score_columns() < key_len) {
    throw std::invalid_argument("attention scores are narrower than the cache length");
  }
  const Device device = x.device();
  const std::int64_t tokens = batch * seq;
  project(x, weights.q_weight, q_bias, workspace.q, tokens, hidden, qkv_width, workspace);
  project(x, weights.k_weight, k_bias, workspace.k, tokens, hidden, qkv_width, workspace);
  project(x, weights.v_weight, v_bias, workspace.v, tokens, hidden, qkv_width, workspace);
  split_heads(read_float(workspace.q), write_float(workspace.q_heads), batch, seq, heads, head_dim,
              device, workspace.stream());
  split_heads(read_float(workspace.k), write_float(workspace.k_heads), batch, seq, heads, head_dim,
              device, workspace.stream());
  split_heads(read_float(workspace.v), write_float(workspace.v_heads), batch, seq, heads, head_dim,
              device, workspace.stream());
  write_cached_heads(read_float(workspace.k_heads), cache.k_layer(layer), batch, heads, seq,
                     capacity, head_dim, cached, device, workspace.stream());
  write_cached_heads(read_float(workspace.v_heads), cache.v_layer(layer), batch, heads, seq,
                     capacity, head_dim, cached, device, workspace.stream());

  const std::int64_t groups = batch * heads;
  const std::int64_t query_stride = seq * head_dim;
  const std::int64_t cache_stride = capacity * head_dim;
  const std::int64_t score_columns = workspace.score_columns();
  const std::int64_t score_stride = seq * score_columns;
  gemm_strided_batched(groups, seq, key_len, head_dim, read_float(workspace.q_heads),
                       Transpose::No, query_stride, cache.k_layer(layer), Transpose::Yes,
                       cache_stride, write_float(workspace.scores), score_stride, 1.f, 0.f, device,
                       workspace.handle(), workspace.stream());
  causal_softmax(read_float(workspace.scores), write_float(workspace.scores), batch, heads, seq,
                 key_len, cached, 0, attention_scale(static_cast<int>(head_dim)), device,
                 workspace.stream(), score_columns);
  gemm_strided_batched(groups, seq, head_dim, key_len, read_float(workspace.scores), Transpose::No,
                       score_stride, cache.v_layer(layer), Transpose::No, cache_stride,
                       write_float(workspace.context), query_stride, 1.f, 0.f, device,
                       workspace.handle(), workspace.stream());
  merge_heads(read_float(workspace.context), write_float(workspace.merged), batch, seq, heads,
              head_dim, device, workspace.stream());
  project(workspace.merged, weights.attn_proj_weight, proj_bias, y, tokens, qkv_width, hidden,
          workspace);
}

}  // namespace

Attention::Attention(const ModelConfig& config, int layer_index)
    : config_(config), layer_index_(layer_index) {
  if (layer_index_ < 0 || layer_index_ >= config_.num_layers) {
    throw std::invalid_argument("attention layer index is out of range");
  }
}

void Attention::forward(const ParallelContext& parallel, const Tensor& x,
                        const TransformerBlockWeights& weights, KVCache* cache, Tensor& y,
                        ForwardWorkspace& workspace) const {
  const Device device = x.device();
  const std::int64_t batch = x.shape().rank() == 3 ? x.shape()[0] : 0;
  const std::int64_t seq = x.shape().rank() == 3 ? x.shape()[1] : 0;
  const std::int64_t hidden = config_.hidden_size;
  const int tensor_parallel_size = parallel.tensor_parallel_size();
  const std::int64_t heads = config_.local_num_heads(tensor_parallel_size);
  const std::int64_t head_dim = config_.head_dim;
  const std::int64_t qkv_width = heads * head_dim;
  require_hidden(x, batch, seq, hidden, device, "attention input");
  require_hidden(y, batch, seq, hidden, device, "attention output");
  require_matrix(weights.q_weight, qkv_width, hidden, device, "q");
  require_matrix(weights.k_weight, qkv_width, hidden, device, "k");
  require_matrix(weights.v_weight, qkv_width, hidden, device, "v");
  require_matrix(weights.attn_proj_weight, hidden, qkv_width, device, "attn_proj");
  const Tensor* q_bias = nullptr;
  const Tensor* k_bias = nullptr;
  const Tensor* v_bias = nullptr;
  // The output projection is row-parallel. Its bias is the full hidden vector
  // and is added once, after the all-reduce, when more than one rank participates.
  // Adding it here on every rank would scale the bias by the tensor-parallel size.
  const Tensor* proj_bias = nullptr;
  if (config_.use_bias) {
    require_vector(weights.q_bias, qkv_width, device, "q");
    require_vector(weights.k_bias, qkv_width, device, "k");
    require_vector(weights.v_bias, qkv_width, device, "v");
    require_vector(weights.attn_proj_bias, hidden, device, "attn_proj");
    q_bias = &weights.q_bias;
    k_bias = &weights.k_bias;
    v_bias = &weights.v_bias;
    if (tensor_parallel_size == 1) {
      proj_bias = &weights.attn_proj_bias;
    }
  }
  if (workspace.device() != device || workspace.batch() != batch || workspace.seq() != seq) {
    throw std::invalid_argument("attention workspace does not match the activation");
  }
  if (cache != nullptr) {
    attend_cached(x, weights, *cache, y, workspace, q_bias, k_bias, v_bias, proj_bias,
                  layer_index_, batch, seq, hidden, qkv_width, heads, head_dim);
    return;
  }

  const std::int64_t tokens = batch * seq;
  project(x, weights.q_weight, q_bias, workspace.q, tokens, hidden, qkv_width, workspace);
  project(x, weights.k_weight, k_bias, workspace.k, tokens, hidden, qkv_width, workspace);
  project(x, weights.v_weight, v_bias, workspace.v, tokens, hidden, qkv_width, workspace);
  split_heads(read_float(workspace.q), write_float(workspace.q_heads), batch, seq, heads, head_dim,
              device, workspace.stream());
  split_heads(read_float(workspace.k), write_float(workspace.k_heads), batch, seq, heads, head_dim,
              device, workspace.stream());
  split_heads(read_float(workspace.v), write_float(workspace.v_heads), batch, seq, heads, head_dim,
              device, workspace.stream());

  const std::int64_t groups = batch * heads;
  const std::int64_t head_stride = seq * head_dim;
  gemm_strided_batched(groups, seq, seq, head_dim, read_float(workspace.q_heads), Transpose::No,
                       head_stride, read_float(workspace.k_heads), Transpose::Yes, head_stride,
                       write_float(workspace.scores), seq * seq, 1.f, 0.f, device,
                       workspace.handle(), workspace.stream());
  // Scale is applied once, inside causal_softmax. GEMM uses alpha 1.
  // Query and key offsets are both 0: this pass attends only inside the
  // supplied sequence, so an embedding position offset does not change the mask.
  causal_softmax(read_float(workspace.scores), write_float(workspace.scores), batch, heads, seq,
                 seq, 0, 0, attention_scale(static_cast<int>(head_dim)), device,
                 workspace.stream());
  gemm_strided_batched(groups, seq, head_dim, seq, read_float(workspace.scores), Transpose::No,
                       seq * seq, read_float(workspace.v_heads), Transpose::No, head_stride,
                       write_float(workspace.context), head_stride, 1.f, 0.f, device,
                       workspace.handle(), workspace.stream());
  merge_heads(read_float(workspace.context), write_float(workspace.merged), batch, seq, heads,
              head_dim, device, workspace.stream());
  project(workspace.merged, weights.attn_proj_weight, proj_bias, y, tokens, qkv_width, hidden,
          workspace);
}

}  // namespace gpt2
