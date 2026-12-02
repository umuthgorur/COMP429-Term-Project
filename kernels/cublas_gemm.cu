#include "gpt2/cuda_check.hpp"
#include "gpt2/detail/ops_launch.hpp"
#include "gpt2/ops.hpp"

#include <cublas_v2.h>

#include <stdexcept>
#include <string>

namespace gpt2 {
namespace {

void check_cublas(cublasStatus_t status, const char* call) {
  if (status == CUBLAS_STATUS_SUCCESS) {
    return;
  }
  throw std::runtime_error(std::string("ops: cuBLAS ") + call + " failed with status " +
                           std::to_string(static_cast<int>(status)));
}

}  // namespace

CublasHandle::CublasHandle() {
  cublasHandle_t created = nullptr;
  check_cublas(cublasCreate(&created), "cublasCreate");
  handle_ = created;
  check_cublas(cublasSetMathMode(created, CUBLAS_DEFAULT_MATH), "cublasSetMathMode");
}

CublasHandle::~CublasHandle() {
  if (handle_ != nullptr) {
    cublasDestroy(static_cast<cublasHandle_t>(handle_));
    handle_ = nullptr;
  }
}

CublasHandle::CublasHandle(CublasHandle&& other) noexcept : handle_(other.handle_) {
  other.handle_ = nullptr;
}

CublasHandle& CublasHandle::operator=(CublasHandle&& other) noexcept {
  if (this != &other) {
    if (handle_ != nullptr) {
      cublasDestroy(static_cast<cublasHandle_t>(handle_));
    }
    handle_ = other.handle_;
    other.handle_ = nullptr;
  }
  return *this;
}

void CublasHandle::set_stream(void* stream) {
  check_cublas(cublasSetStream(static_cast<cublasHandle_t>(handle_), static_cast<cudaStream_t>(stream)),
               "cublasSetStream");
}

namespace detail {

void cublas_create(void** handle) {
  cublasHandle_t created = nullptr;
  check_cublas(cublasCreate(&created), "cublasCreate");
  *handle = created;
}

void cublas_destroy(void* handle) {
  if (handle != nullptr) {
    cublasDestroy(static_cast<cublasHandle_t>(handle));
  }
}

void cublas_set_stream(void* handle, void* stream) {
  check_cublas(
      cublasSetStream(static_cast<cublasHandle_t>(handle), static_cast<cudaStream_t>(stream)),
      "cublasSetStream");
}

void gemm_cuda(void* handle, int m, int n, int k, const float* a, Transpose trans_a,
               const float* b, Transpose trans_b, float* c, float alpha, float beta, void* stream) {
  // Row-major C[m, n] = op(A) * op(B) is the column-major product of the
  // transposed views, with the operands swapped. See docs/cuda_kernels.md.
  cublas_set_stream(handle, stream);
  const cublasOperation_t op_b = trans_b == Transpose::Yes ? CUBLAS_OP_T : CUBLAS_OP_N;
  const cublasOperation_t op_a = trans_a == Transpose::Yes ? CUBLAS_OP_T : CUBLAS_OP_N;
  const int leading_b = trans_b == Transpose::Yes ? k : n;
  const int leading_a = trans_a == Transpose::Yes ? m : k;
  check_cublas(cublasSgemm(static_cast<cublasHandle_t>(handle), op_b, op_a, n, m, k, &alpha, b,
                           leading_b, a, leading_a, &beta, c, n),
               "cublasSgemm");
}

void gemm_strided_batched_cuda(void* handle, int batch, int m, int n, int k, const float* a,
                               Transpose trans_a, long long stride_a, const float* b,
                               Transpose trans_b, long long stride_b, float* c, long long stride_c,
                               float alpha, float beta, void* stream) {
  cublas_set_stream(handle, stream);
  const cublasOperation_t op_b = trans_b == Transpose::Yes ? CUBLAS_OP_T : CUBLAS_OP_N;
  const cublasOperation_t op_a = trans_a == Transpose::Yes ? CUBLAS_OP_T : CUBLAS_OP_N;
  const int leading_b = trans_b == Transpose::Yes ? k : n;
  const int leading_a = trans_a == Transpose::Yes ? m : k;
  check_cublas(cublasSgemmStridedBatched(static_cast<cublasHandle_t>(handle), op_b, op_a, n, m, k,
                                         &alpha, b, leading_b, stride_b, a, leading_a, stride_a,
                                         &beta, c, n, stride_c, batch),
               "cublasSgemmStridedBatched");
}

}  // namespace detail
}  // namespace gpt2
