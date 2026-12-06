#pragma once

#include "gpt2/tensor.hpp"

#include <cstdint>

namespace gpt2 {

// Row-major GPT-2 primitives. CPU code always runs in this build.
// Device::CUDA calls the CUDA implementation and throws if this binary was
// built with GPT2_ENABLE_CUDA=OFF. stream is a cudaStream_t, or null for the
// default stream. Host execution ignores stream. Kernels return without
// synchronizing; tests synchronize before reading device memory.
//
// Index checks for embedding ids happen on the device during the normal call.
// If the token id or the position id is out of range, every element of that
// output row is 0 and neither table is read for that row. A valid id is not
// added on its own. validate_embedding_ids() is the separate host check.
// It reads host pointers and throws. Do not pass it device pointers.

enum class Transpose { No, Yes };

// output[b, s, h] = wte[token_ids[b, s], h] + wpe[position, h]
// position = position_ids[b, s] when position_ids != null.
// Otherwise position = position_offset + s. Decode passes the absolute start
// position as position_offset and a sequence length of 1.
void embedding(const std::int32_t* token_ids, const std::int32_t* position_ids,
               std::int32_t position_offset, const float* token_embeddings,
               const float* position_embeddings, float* output, std::int64_t batch,
               std::int64_t seq, std::int64_t hidden, std::int64_t vocab,
               std::int64_t max_positions, Device device, void* stream = nullptr);

void validate_embedding_ids(const std::int32_t* token_ids, const std::int32_t* position_ids,
                            std::int32_t position_offset, std::int64_t batch, std::int64_t seq,
                            std::int64_t vocab, std::int64_t max_positions);

// GPT-2 layer norm over the last dimension. Variance divides by H.
// gamma and beta have length hidden. epsilon for GPT-2 Small is 1e-5.
// output may alias input: the kernel reads the whole row before writing it.
// gamma and beta must not alias output.
void layer_norm(const float* input, const float* gamma, const float* beta, float* output,
                std::int64_t rows, std::int64_t hidden, float epsilon, Device device,
                void* stream = nullptr);

// Row-wise softmax. output may alias input.
// A non-finite input is not a supported row and may produce non-finite output.
// width 0 throws. There is no masked row here; use causal_softmax for that.
void softmax(const float* input, float* output, std::int64_t rows, std::int64_t width,
             Device device, void* stream = nullptr);

// scores and output: [batch, heads, query_len, key_len], row-major, unless
// row_stride is larger than key_len. row_stride 0 means packed rows of key_len.
// A decode step may store one query row in a capacity-wide buffer; only the
// first key_len entries of each row are read or written.
// Absolute positions are query_offset + q and key_offset + k.
// A key is valid when its absolute position is <= the query's absolute position.
// scale is applied inside this function, once. GPT-2 passes attention_scale(head_dim),
// which is 1/sqrt(head_dim). Do not also scale the scores before the call.
// Masked outputs are exactly 0. A row with no valid keys is all zeros.
// output may alias scores. Non-finite scores are not supported.
void causal_softmax(const float* scores, float* output, std::int64_t batch, std::int64_t heads,
                    std::int64_t query_len, std::int64_t key_len, std::int32_t query_offset,
                    std::int32_t key_offset, float scale, Device device, void* stream = nullptr,
                    std::int64_t row_stride = 0);

float attention_scale(int head_dim);

// GPT-2 gelu_new. output may alias input. count 0 is a no-op.
void gelu(const float* input, float* output, std::int64_t count, Device device,
          void* stream = nullptr);

// output[row, column] = input[row, column] + bias[column]
// output may alias input. It must not alias bias.
// The bias is the full row. A later tensor-parallel rank adds a row-parallel
// bias once, after all-reduce, by calling this on the full hidden vector.
void add_bias(const float* input, const float* bias, float* output, std::int64_t rows,
              std::int64_t columns, Device device, void* stream = nullptr);

// output[i] = left[i] + right[i]. output may alias either input.
void add_residual(const float* left, const float* right, float* output, std::int64_t count,
                  Device device, void* stream = nullptr);

// Lowest index wins ties. logits: [batch, vocab]. token_ids: [batch].
void greedy_sample(const float* logits, std::int32_t* token_ids, std::int64_t batch,
                   std::int64_t vocab, Device device, void* stream = nullptr);

// Inverse-CDF sample of softmax(logits / temperature).
// temperature must be finite and > 0. seed and step select the draw.
// Batch elements use different draws. The uniform generator is sample_uniform()
// in detail/rng.hpp. CPU and CUDA may pick different ids for the same draw
// because the scan order is not required to match; both implement the inverse CDF.
void categorical_sample(const float* logits, std::int32_t* token_ids, std::int64_t batch,
                        std::int64_t vocab, float temperature, std::uint64_t seed,
                        std::uint64_t step, Device device, void* stream = nullptr);

// One cuBLAS handle. Create it once and reuse it. The constructor throws when
// CUDA was not compiled in. gemm() calls set_stream on every multiplication.
class CublasHandle {
 public:
  CublasHandle();
  ~CublasHandle();
  CublasHandle(const CublasHandle&) = delete;
  CublasHandle& operator=(const CublasHandle&) = delete;
  CublasHandle(CublasHandle&& other) noexcept;
  CublasHandle& operator=(CublasHandle&& other) noexcept;

  void set_stream(void* stream);
  void* get() const { return handle_; }

 private:
  void* handle_ = nullptr;
};

// C = alpha * op(A) * op(B) + beta * C, all row-major.
// trans No:  A is [m, k], B is [k, n]
// trans Yes: A is [k, m], B is [n, k]
// C is [m, n]
// On CUDA, handle must be non-null. On CPU, handle is ignored.
// A zero m or n returns. beta == 0 does not read C, including when k is 0.
// A zero k with a nonzero beta writes beta * C and does not read A or B.
void gemm(std::int64_t m, std::int64_t n, std::int64_t k, const float* a, Transpose trans_a,
          const float* b, Transpose trans_b, float* c, float alpha, float beta, Device device,
          CublasHandle* handle, void* stream = nullptr);

// Y = alpha * X * W^T + beta * Y.
// X is [tokens, in_features], W is [out_features, in_features], Y is [tokens, out_features].
void linear(std::int64_t tokens, std::int64_t in_features, std::int64_t out_features, const float* x,
            const float* weight, float* y, float alpha, float beta, Device device,
            CublasHandle* handle, void* stream = nullptr);

// batch independent row-major products, same transpose rules as gemm.
// Matrix i starts at element i * stride. A stride smaller than one matrix is rejected
// when batch > 1. The CUDA path is one cublasSgemmStridedBatched call.
void gemm_strided_batched(std::int64_t batch, std::int64_t m, std::int64_t n, std::int64_t k,
                          const float* a, Transpose trans_a, std::int64_t stride_a, const float* b,
                          Transpose trans_b, std::int64_t stride_b, float* c, std::int64_t stride_c,
                          float alpha, float beta, Device device, CublasHandle* handle,
                          void* stream = nullptr);

// Token-major [batch, seq, heads * head_dim] <-> head-major [batch, heads, seq, head_dim].
// These are copies. The two layouts are not the same memory order.
// head_dim * heads must equal the token-major hidden size.
void split_heads(const float* token_major, float* head_major, std::int64_t batch, std::int64_t seq,
                 std::int64_t heads, std::int64_t head_dim, Device device, void* stream = nullptr);
void merge_heads(const float* head_major, float* token_major, std::int64_t batch, std::int64_t seq,
                 std::int64_t heads, std::int64_t head_dim, Device device, void* stream = nullptr);

// Copies token_index from each batch row. src is [batch, seq, hidden], dst is [batch, hidden].
void gather_token(const float* src, float* dst, std::int64_t batch, std::int64_t seq,
                  std::int64_t hidden, std::int64_t token_index, Device device,
                  void* stream = nullptr);

// Copies packed head-major rows into one cache layer.
// src is [batch, heads, query_len, head_dim].
// dst is [batch, heads, capacity, head_dim].
// Rows land at positions [position, position + query_len). The gap between
// heads stays capacity * head_dim, so a short prefix is not packed.
void write_cached_heads(const float* src, float* dst, std::int64_t batch, std::int64_t heads,
                        std::int64_t query_len, std::int64_t capacity, std::int64_t head_dim,
                        std::int64_t position, Device device, void* stream = nullptr);

}  // namespace gpt2
