#include "gpt2/build_info.hpp"
#include "gpt2/config.hpp"
#include "gpt2/device_info.hpp"

#include <exception>
#include <iomanip>
#include <iostream>
#include <string>

namespace {

void print_int(const char* name, long long value) {
  std::cout << "  " << std::left << std::setw(28) << name << value << '\n';
}

void print_text(const char* name, const std::string& value) {
  std::cout << "  " << std::left << std::setw(28) << name << value << '\n';
}

std::string yes_no(bool value) { return value ? "yes" : "no"; }

std::string cuda_version_string(int encoded) {
  if (encoded <= 0) {
    return "n/a";
  }
  const int major = encoded / 1000;
  const int minor = (encoded % 1000) / 10;
  return std::to_string(major) + "." + std::to_string(minor);
}

void print_config(const gpt2::ModelConfig& config) {
  print_int("vocab_size", config.vocab_size);
  print_int("max_seq_len", config.max_seq_len);
  print_int("hidden_size", config.hidden_size);
  print_int("num_layers", config.num_layers);
  print_int("num_heads", config.num_heads);
  print_int("head_dim", config.head_dim);
  print_int("intermediate_size", config.intermediate_size);
  std::cout << "  " << std::left << std::setw(28) << "layer_norm_eps" << config.layer_norm_eps
            << '\n';
  std::string gelu_name = gpt2::gelu_type_name(config.gelu);
  if (config.gelu == gpt2::GeluType::TanhApprox) {
    gelu_name += " (Hugging Face gelu_new)";
  }
  print_text("gelu", gelu_name);
  print_text("use_bias", yes_no(config.use_bias));
  print_text("tie_word_embeddings", yes_no(config.tie_word_embeddings));
  print_int("parameter_count", gpt2::parameter_count(config));
}

int print_cuda(const gpt2::CudaRuntimeInfo& info) {
  if (!info.cuda_enabled_in_build) {
    std::cout << info.device_query_message << '\n';
    std::cout << info.cublas_message << '\n';
    return 0;
  }

  print_text("cuda_runtime", cuda_version_string(info.runtime_version));
  print_text("cuda_driver", cuda_version_string(info.driver_version));

  if (!info.device_query_ok) {
    std::cerr << "CUDA device query failed: " << info.device_query_message << '\n';
    return 1;
  }

  print_int("device_count", info.device_count);
  if (info.device_count == 0) {
    std::cerr << "WARNING: " << info.device_query_message
              << ". Compile can succeed on a login node; run GPU jobs on a compute node.\n";
    return 2;
  }

  for (const gpt2::CudaDeviceInfo& device : info.devices) {
    const int architecture = device.compute_major * 10 + device.compute_minor;
    std::cout << "  device " << device.id << ": " << device.name << '\n';
    std::cout << "    memory_mib:              "
              << (device.total_memory_bytes / (1024ull * 1024ull)) << '\n';
    std::cout << "    compute_capability:      " << device.compute_major << "."
              << device.compute_minor << " (CMAKE_CUDA_ARCHITECTURES=" << architecture << ")\n";
    std::cout << "    multiprocessors:         " << device.multiprocessor_count << '\n';
    if (!device.pci_bus_id.empty()) {
      std::cout << "    pci_bus_id:              " << device.pci_bus_id << '\n';
    }
  }

  if (!info.cublas_ok) {
    std::cerr << "cuBLAS check failed: " << info.cublas_message << '\n';
    return 1;
  }
  std::cout << "  cuBLAS:                    " << info.cublas_message << '\n';
  return 0;
}

}  // namespace

int main() {
  try {
    std::cout << "P4 - Mini Multi-GPU AI Inference\n";
    std::cout << "COMP429 - Parallel Programming, Fall 2026, Koc University\n\n";

    std::cout << "Build\n";
    print_text("CUDA compiled in", yes_no(gpt2::cuda_enabled_in_build()));
    print_text("NCCL compiled in", yes_no(gpt2::nccl_enabled_in_build()));
    std::cout << '\n';

    const gpt2::ModelConfig config = gpt2::ModelConfig::gpt2_small();
    std::cout << "GPT-2 Small\n";
    print_config(config);
    std::cout << '\n';

    std::cout << "Tensor parallel check\n";
    // Same GCC 8 braced range-for bug as tests/test_tensor_parallel.cpp.
    const int widths[] = {1, 2, 4};
    for (int tensor_parallel_size : widths) {
      config.validate(tensor_parallel_size);
      std::cout << "  tp=" << tensor_parallel_size
                << "  local_heads=" << config.local_num_heads(tensor_parallel_size)
                << "  local_intermediate="
                << config.local_intermediate_size(tensor_parallel_size) << '\n';
    }
    std::cout << '\n';

    std::cout << "CUDA\n";
    const int cuda_status = print_cuda(gpt2::query_cuda_runtime());
    std::cout << '\n';
    std::cout << "Status\n";
    std::cout << "  Single-GPU inference is implemented. Tensor-parallel sizes 2 and 4\n";
    std::cout << "  are implemented. Their VALAR runtime checks are still pending.\n";
    std::cout << "  This program prints the configuration and, on a CUDA build, the\n";
    std::cout << "  visible GPUs and cuBLAS.\n";
    return cuda_status;
  } catch (const std::exception& ex) {
    std::cerr << "gpt2_info failed: " << ex.what() << '\n';
    return 1;
  }
}
