#include "gpt2/tensor.hpp"

#include "gpt2/checked_arith.hpp"

#if defined(GPT2_HAS_CUDA)
#include "gpt2/cuda_check.hpp"
#endif

#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace gpt2 {
namespace {

void require_copy_size(std::size_t actual, std::size_t expected) {
  if (actual != expected) {
    throw std::invalid_argument("copy size does not match the tensor");
  }
}

}  // namespace

std::size_t dtype_size(DType dtype) {
  switch (dtype) {
    case DType::FP32:
    case DType::INT32:
      return 4;
  }
  throw std::invalid_argument("unsupported dtype");
}

namespace {

void validate_shape(const std::vector<std::int64_t>& dimensions) {
  if (dimensions.size() > 8) {
    throw std::invalid_argument("shape rank must be <= 8");
  }
  for (std::int64_t dimension : dimensions) {
    if (dimension < 0) {
      throw std::invalid_argument("shape dimensions must be >= 0");
    }
  }
}

}  // namespace

Shape::Shape(std::initializer_list<std::int64_t> dimensions) : dimensions_(dimensions) {
  validate_shape(dimensions_);
}

Shape::Shape(std::vector<std::int64_t> dimensions) : dimensions_(std::move(dimensions)) {
  validate_shape(dimensions_);
}

std::int64_t Shape::operator[](int index) const {
  if (index < 0 || index >= rank()) {
    throw std::out_of_range("shape index out of range");
  }
  return dimensions_[static_cast<std::size_t>(index)];
}

std::int64_t Shape::numel() const {
  std::int64_t count = 1;
  if (dimensions_.empty()) {
    return 0;
  }
  for (std::int64_t dimension : dimensions_) {
    count = checked_mul(count, dimension);
  }
  return count;
}

Tensor::Tensor(Shape shape, DType dtype, Device device)
    : shape_(std::move(shape)), dtype_(dtype), device_(device) {
  allocate();
}

Tensor::~Tensor() { release(); }

Tensor::Tensor(Tensor&& other) noexcept
    : shape_(std::move(other.shape_)),
      dtype_(other.dtype_),
      device_(other.device_),
      data_(other.data_) {
  other.data_ = nullptr;
  other.shape_ = Shape{};
  other.dtype_ = DType::FP32;
  other.device_ = Device::CPU;
}

Tensor& Tensor::operator=(Tensor&& other) noexcept {
  if (this == &other) {
    return *this;
  }
  release();
  shape_ = std::move(other.shape_);
  dtype_ = other.dtype_;
  device_ = other.device_;
  data_ = other.data_;
  other.data_ = nullptr;
  other.shape_ = Shape{};
  other.dtype_ = DType::FP32;
  other.device_ = Device::CPU;
  return *this;
}

std::size_t Tensor::nbytes() const {
  static_assert(sizeof(std::size_t) >= 8, "a 64-bit size_t is required");
  const std::int64_t elements = shape_.numel();
  const std::int64_t bytes = checked_mul(elements, static_cast<std::int64_t>(dtype_size(dtype_)));
  return static_cast<std::size_t>(bytes);
}

void Tensor::allocate() {
  const std::size_t bytes = nbytes();
  if (bytes == 0) {
    return;
  }
  if (device_ == Device::CPU) {
    data_ = std::malloc(bytes);
    if (data_ == nullptr) {
      throw std::bad_alloc();
    }
    return;
  }

#if defined(GPT2_HAS_CUDA)
  GPT2_CUDA_CHECK(cudaMalloc(&data_, bytes));
#else
  throw std::runtime_error(
      "Tensor device CUDA requires a build with GPT2_ENABLE_CUDA=ON");
#endif
}

void Tensor::release() noexcept {
  if (data_ == nullptr) {
    return;
  }
  if (device_ == Device::CUDA) {
#if defined(GPT2_HAS_CUDA)
    cudaFree(data_);
#endif
  } else {
    std::free(data_);
  }
  data_ = nullptr;
}

void Tensor::copy_from_host(const void* source, std::size_t bytes) {
  require_copy_size(bytes, nbytes());
  if (bytes == 0) {
    return;
  }
  if (source == nullptr) {
    throw std::invalid_argument("copy source is null");
  }
  if (device_ == Device::CPU) {
    std::memcpy(data_, source, bytes);
    return;
  }
#if defined(GPT2_HAS_CUDA)
  GPT2_CUDA_CHECK(cudaMemcpy(data_, source, bytes, cudaMemcpyHostToDevice));
#else
  throw std::runtime_error("CUDA tensor copy requires a CUDA build");
#endif
}

void Tensor::copy_to_host(void* destination, std::size_t bytes) const {
  require_copy_size(bytes, nbytes());
  if (bytes == 0) {
    return;
  }
  if (destination == nullptr) {
    throw std::invalid_argument("copy destination is null");
  }
  if (device_ == Device::CPU) {
    std::memcpy(destination, data_, bytes);
    return;
  }
#if defined(GPT2_HAS_CUDA)
  GPT2_CUDA_CHECK(cudaMemcpy(destination, data_, bytes, cudaMemcpyDeviceToHost));
#else
  throw std::runtime_error("CUDA tensor copy requires a CUDA build");
#endif
}

void Tensor::zero() {
  const std::size_t bytes = nbytes();
  if (bytes == 0) {
    return;
  }
  if (device_ == Device::CPU) {
    std::memset(data_, 0, bytes);
    return;
  }
#if defined(GPT2_HAS_CUDA)
  GPT2_CUDA_CHECK(cudaMemset(data_, 0, bytes));
#else
  throw std::runtime_error("CUDA tensor zero requires a CUDA build");
#endif
}

}  // namespace gpt2
