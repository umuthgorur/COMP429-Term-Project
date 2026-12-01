#include "gpt2/model.hpp"
#include "gpt2/parallel_context.hpp"
#include "gpt2/weight_loader.hpp"
#include "gpt2/weights.hpp"

#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>

int main() {
  try {
    const char* directory = std::getenv("GPT2_WEIGHTS_DIR");
    if (directory == nullptr || directory[0] == '\0') {
      throw std::runtime_error("set GPT2_WEIGHTS_DIR to an exported GPT-2 Small directory");
    }
    const char* device_text = std::getenv("GPT2_WEIGHTS_DEVICE");
    const std::string device_name = device_text == nullptr ? "cpu" : device_text;
    gpt2::Device device = gpt2::Device::CPU;
    if (device_name == "cuda") {
      device = gpt2::Device::CUDA;
    } else if (device_name != "cpu") {
      throw std::runtime_error("GPT2_WEIGHTS_DEVICE must be cpu or cuda");
    }

    gpt2::GPT2Model model(gpt2::ModelConfig::gpt2_small());
    gpt2::ParallelContext parallel(1, 0, 0);
    const gpt2::LoadReport report = gpt2::WeightLoader(directory).load(model, parallel, device);
    if (report.parameter_count != 124439808 || report.tensor_count != 196) {
      throw std::runtime_error("full checkpoint does not contain 124439808 parameters in 196 tensors");
    }
    if (report.weight_bytes != 124439808LL * 4) {
      throw std::runtime_error("full checkpoint byte size is not 497759232");
    }
    if (model.lm_head_weight().data() != model.token_embedding().data()) {
      throw std::runtime_error("LM head is not the token embedding allocation");
    }
    const std::filesystem::path samples = std::filesystem::path(directory) / "samples.txt";
    gpt2::verify_weight_samples(model, gpt2::read_weight_samples(samples.string()));
    if (device == gpt2::Device::CUDA) {
      if (model.token_embedding().device() != gpt2::Device::CUDA) {
        throw std::runtime_error("full checkpoint was not allocated on CUDA");
      }
      gpt2::verify_tensor_checksums(model, report.tensors);
    }
    std::cout << "gpt2_test_weights_full passed on " << device_name << "\n";
    std::cout << "parameter_count " << report.parameter_count << "\n";
    std::cout << "weight_bytes " << report.weight_bytes << "\n";
    return 0;
  } catch (const std::exception& ex) {
    std::cerr << "gpt2_test_weights_full failed: " << ex.what() << '\n';
    return 1;
  }
}
