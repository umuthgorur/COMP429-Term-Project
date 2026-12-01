#include "gpt2/device_info.hpp"

#include <cstddef>
#include <sstream>
#include <string>

#if defined(GPT2_HAS_CUDA)
#include <cublas_v2.h>
#include <cuda_runtime.h>
#endif

namespace gpt2 {
namespace {

#if defined(GPT2_HAS_CUDA)
std::string cublas_status_string(cublasStatus_t status) {
  switch (status) {
    case CUBLAS_STATUS_SUCCESS:
      return "CUBLAS_STATUS_SUCCESS";
    case CUBLAS_STATUS_NOT_INITIALIZED:
      return "CUBLAS_STATUS_NOT_INITIALIZED";
    case CUBLAS_STATUS_ALLOC_FAILED:
      return "CUBLAS_STATUS_ALLOC_FAILED";
    case CUBLAS_STATUS_INVALID_VALUE:
      return "CUBLAS_STATUS_INVALID_VALUE";
    case CUBLAS_STATUS_ARCH_MISMATCH:
      return "CUBLAS_STATUS_ARCH_MISMATCH";
    case CUBLAS_STATUS_MAPPING_ERROR:
      return "CUBLAS_STATUS_MAPPING_ERROR";
    case CUBLAS_STATUS_EXECUTION_FAILED:
      return "CUBLAS_STATUS_EXECUTION_FAILED";
    case CUBLAS_STATUS_INTERNAL_ERROR:
      return "CUBLAS_STATUS_INTERNAL_ERROR";
    case CUBLAS_STATUS_NOT_SUPPORTED:
      return "CUBLAS_STATUS_NOT_SUPPORTED";
    case CUBLAS_STATUS_LICENSE_ERROR:
      return "CUBLAS_STATUS_LICENSE_ERROR";
    default:
      return "cublas status " + std::to_string(static_cast<int>(status));
  }
}
#endif

}  // namespace

CudaRuntimeInfo query_cuda_runtime() {
  CudaRuntimeInfo info;
#if !defined(GPT2_HAS_CUDA)
  info.cuda_enabled_in_build = false;
  info.device_query_ok = false;
  info.device_query_message =
      "This binary was built with GPT2_ENABLE_CUDA=OFF. Device query was not run.";
  info.cublas_checked = false;
  info.cublas_ok = false;
  info.cublas_message = "cuBLAS was not linked";
  return info;
#else
  info.cuda_enabled_in_build = true;

  int runtime_version = 0;
  if (cudaRuntimeGetVersion(&runtime_version) == cudaSuccess) {
    info.runtime_version = runtime_version;
  }
  int driver_version = 0;
  if (cudaDriverGetVersion(&driver_version) == cudaSuccess) {
    info.driver_version = driver_version;
  }

  int device_count = 0;
  const cudaError_t count_error = cudaGetDeviceCount(&device_count);
  if (count_error == cudaErrorNoDevice) {
    info.device_query_ok = true;
    info.device_count = 0;
    info.device_query_message = "no CUDA device is visible";
    cudaGetLastError();
    return info;
  }
  if (count_error != cudaSuccess) {
    info.device_query_ok = false;
    info.device_query_message = cudaGetErrorString(count_error);
    cudaGetLastError();
    return info;
  }

  info.device_query_ok = true;
  info.device_count = device_count;
  info.devices.reserve(static_cast<std::size_t>(device_count));
  for (int device = 0; device < device_count; ++device) {
    cudaDeviceProp properties{};
    const cudaError_t properties_error = cudaGetDeviceProperties(&properties, device);
    if (properties_error != cudaSuccess) {
      info.device_query_ok = false;
      info.device_query_message = cudaGetErrorString(properties_error);
      cudaGetLastError();
      return info;
    }

    CudaDeviceInfo description;
    description.id = device;
    description.name = properties.name;
    description.total_memory_bytes = static_cast<std::size_t>(properties.totalGlobalMem);
    description.compute_major = properties.major;
    description.compute_minor = properties.minor;
    description.multiprocessor_count = properties.multiProcessorCount;

    char pci_bus_id[32] = {};
    if (cudaDeviceGetPCIBusId(pci_bus_id, static_cast<int>(sizeof(pci_bus_id)), device) ==
        cudaSuccess) {
      description.pci_bus_id = pci_bus_id;
    }
    info.devices.push_back(description);
  }

  if (device_count == 0) {
    info.device_query_message = "no CUDA device is visible";
    return info;
  }

  if (cudaSetDevice(0) != cudaSuccess) {
    info.cublas_checked = true;
    info.cublas_ok = false;
    info.cublas_message = "cudaSetDevice(0) failed before cublasCreate";
    cudaGetLastError();
    return info;
  }

  cublasHandle_t handle = nullptr;
  const cublasStatus_t status = cublasCreate(&handle);
  info.cublas_checked = true;
  if (status != CUBLAS_STATUS_SUCCESS) {
    info.cublas_ok = false;
    info.cublas_message = cublas_status_string(status);
    return info;
  }
  cublasDestroy(handle);
  info.cublas_ok = true;
  info.cublas_message = "cublasCreate succeeded";
  return info;
#endif
}

}  // namespace gpt2
