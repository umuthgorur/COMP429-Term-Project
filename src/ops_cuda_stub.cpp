#include "gpt2/detail/ops_launch.hpp"

#include <stdexcept>

namespace gpt2 {
namespace {

void missing() {
  throw std::runtime_error("ops: CUDA implementation is not in this build");
}

}  // namespace

CublasHandle::CublasHandle() { missing(); }
CublasHandle::~CublasHandle() = default;
CublasHandle::CublasHandle(CublasHandle&& other) noexcept : handle_(other.handle_) {
  other.handle_ = nullptr;
}
CublasHandle& CublasHandle::operator=(CublasHandle&& other) noexcept {
  if (this != &other) {
    handle_ = other.handle_;
    other.handle_ = nullptr;
  }
  return *this;
}
void CublasHandle::set_stream(void*) { missing(); }

namespace detail {

void embedding_cuda(const std::int32_t*, const std::int32_t*, std::int32_t, const float*,
                    const float*, float*, int, int, int, int, int, void*) {
  missing();
}
void layer_norm_cuda(const float*, const float*, const float*, float*, int, int, float, void*) {
  missing();
}
void softmax_cuda(const float*, float*, int, int, void*) { missing(); }
void causal_softmax_cuda(const float*, float*, int, int, int, int, std::int32_t, std::int32_t,
                         float, int, void*) {
  missing();
}
void gelu_cuda(const float*, float*, std::int64_t, void*) { missing(); }
void add_bias_cuda(const float*, const float*, float*, int, int, void*) { missing(); }
void add_residual_cuda(const float*, const float*, float*, std::int64_t, void*) { missing(); }
void greedy_sample_cuda(const float*, std::int32_t*, int, int, void*) { missing(); }
void categorical_sample_cuda(const float*, std::int32_t*, int, int, float, std::uint64_t,
                             std::uint64_t, void*) {
  missing();
}
void cublas_create(void**) { missing(); }
void cublas_destroy(void*) { missing(); }
void cublas_set_stream(void*, void*) { missing(); }
void gemm_cuda(void*, int, int, int, const float*, Transpose, const float*, Transpose, float*,
               float, float, void*) {
  missing();
}
void gemm_strided_batched_cuda(void*, int, int, int, int, const float*, Transpose, long long,
                               const float*, Transpose, long long, float*, long long, float, float,
                               void*) {
  missing();
}
void split_heads_cuda(const float*, float*, int, int, int, int, void*) { missing(); }
void merge_heads_cuda(const float*, float*, int, int, int, int, void*) { missing(); }
void gather_token_cuda(const float*, float*, int, int, int, int, void*) { missing(); }
void write_cached_heads_cuda(const float*, float*, int, int, int, int, int, int, void*) {
  missing();
}

}  // namespace detail
}  // namespace gpt2
