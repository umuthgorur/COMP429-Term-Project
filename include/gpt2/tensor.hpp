#pragma once

#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <vector>

namespace gpt2 {

// FP32 is the project default until token-level correctness is established.
// INT32 is for token ids. Activations and weights stay FP32.
enum class DType {
  FP32,
  INT32,
};

enum class Device {
  CPU,
  CUDA,
};

std::size_t dtype_size(DType dtype);

// Row-major shape. The last dimension is contiguous.
// Rank 0 is an empty tensor (numel 0), not a scalar. Use Shape{1} for one value.
// Maximum rank is 8. The KV cache uses rank 5.
class Shape {
 public:
  Shape() = default;
  Shape(std::initializer_list<std::int64_t> dimensions);
  explicit Shape(std::vector<std::int64_t> dimensions);

  int rank() const { return static_cast<int>(dimensions_.size()); }
  std::int64_t operator[](int index) const;
  std::int64_t numel() const;
  const std::vector<std::int64_t>& dimensions() const { return dimensions_; }

 private:
  std::vector<std::int64_t> dimensions_;
};

// Owns one contiguous buffer. Copying is disabled so device memory cannot be
// freed twice. Move transfers ownership. CUDA buffers are released with
// cudaFree in the destructor.
class Tensor {
 public:
  Tensor() = default;
  Tensor(Shape shape, DType dtype, Device device);
  ~Tensor();

  Tensor(const Tensor&) = delete;
  Tensor& operator=(const Tensor&) = delete;
  Tensor(Tensor&& other) noexcept;
  Tensor& operator=(Tensor&& other) noexcept;

  const Shape& shape() const { return shape_; }
  DType dtype() const { return dtype_; }
  Device device() const { return device_; }
  std::int64_t numel() const { return shape_.numel(); }
  std::size_t nbytes() const;
  void* data() { return data_; }
  const void* data() const { return data_; }

  void copy_from_host(const void* source, std::size_t bytes);
  void copy_to_host(void* destination, std::size_t bytes) const;
  void zero();

 private:
  void allocate();
  void release() noexcept;

  Shape shape_{};
  DType dtype_ = DType::FP32;
  Device device_ = Device::CPU;
  void* data_ = nullptr;
};

}  // namespace gpt2
