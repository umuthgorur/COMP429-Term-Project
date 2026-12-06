#pragma once

// Internal launchers. The public entry points in ops.hpp validate arguments
// and then call these. A host-only build provides stubs that throw.

#include "gpt2/ops.hpp"

#include <cstdint>

namespace gpt2 {
namespace detail {

void embedding_cuda(const std::int32_t* token_ids, const std::int32_t* position_ids,
                    std::int32_t position_offset, const float* token_embeddings,
                    const float* position_embeddings, float* output, int batch, int seq,
                    int hidden, int vocab, int max_positions, void* stream);

void layer_norm_cuda(const float* input, const float* gamma, const float* beta, float* output,
                     int rows, int hidden, float epsilon, void* stream);

void softmax_cuda(const float* input, float* output, int rows, int width, void* stream);

void causal_softmax_cuda(const float* scores, float* output, int batch, int heads, int query_len,
                         int key_len, std::int32_t query_offset, std::int32_t key_offset,
                         float scale, int row_stride, void* stream);

void gelu_cuda(const float* input, float* output, std::int64_t count, void* stream);

void add_bias_cuda(const float* input, const float* bias, float* output, int rows, int columns,
                   void* stream);

void add_residual_cuda(const float* left, const float* right, float* output, std::int64_t count,
                       void* stream);

void greedy_sample_cuda(const float* logits, std::int32_t* token_ids, int batch, int vocab,
                        void* stream);

void categorical_sample_cuda(const float* logits, std::int32_t* token_ids, int batch, int vocab,
                             float temperature, std::uint64_t seed, std::uint64_t step,
                             void* stream);

void cublas_create(void** handle);
void cublas_destroy(void* handle);
void cublas_set_stream(void* handle, void* stream);
void gemm_cuda(void* handle, int m, int n, int k, const float* a, Transpose trans_a,
               const float* b, Transpose trans_b, float* c, float alpha, float beta,
               void* stream);

void gemm_strided_batched_cuda(void* handle, int batch, int m, int n, int k, const float* a,
                               Transpose trans_a, long long stride_a, const float* b,
                               Transpose trans_b, long long stride_b, float* c, long long stride_c,
                               float alpha, float beta, void* stream);

void split_heads_cuda(const float* token_major, float* head_major, int batch, int seq, int heads,
                      int head_dim, void* stream);
void merge_heads_cuda(const float* head_major, float* token_major, int batch, int seq, int heads,
                      int head_dim, void* stream);
void gather_token_cuda(const float* src, float* dst, int batch, int seq, int hidden, int token_index,
                       void* stream);
void write_cached_heads_cuda(const float* src, float* dst, int batch, int heads, int query_len,
                             int capacity, int head_dim, int position, void* stream);

}  // namespace detail
}  // namespace gpt2
