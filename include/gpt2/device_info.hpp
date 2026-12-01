#pragma once

#include <cstddef>
#include <string>
#include <vector>

namespace gpt2 {

struct CudaDeviceInfo {
  int id = -1;
  std::string name;
  std::string pci_bus_id;
  std::size_t total_memory_bytes = 0;
  int compute_major = 0;
  int compute_minor = 0;
  int multiprocessor_count = 0;
};

// Result of an environment probe. A missing GPU is reported here; it is not
// turned into a fake device list.
struct CudaRuntimeInfo {
  bool cuda_enabled_in_build = false;
  bool device_query_ok = false;
  int device_count = 0;
  std::string device_query_message;
  int runtime_version = 0;  // CUDA runtime, encoded as major * 1000 + minor * 10
  int driver_version = 0;
  bool cublas_checked = false;
  bool cublas_ok = false;
  std::string cublas_message;
  std::vector<CudaDeviceInfo> devices;
};

CudaRuntimeInfo query_cuda_runtime();

}  // namespace gpt2
