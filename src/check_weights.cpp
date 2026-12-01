#include "gpt2/model.hpp"
#include "gpt2/parallel_context.hpp"
#include "gpt2/weight_loader.hpp"
#include "gpt2/weights.hpp"

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void usage() {
  std::cerr << "usage: gpt2_check_weights --weights DIR --device cpu|cuda "
               "[--cuda-device N] [--skip-samples]\n";
}

std::string shape_text(const std::vector<std::int64_t>& shape) {
  std::string text = "[";
  for (std::size_t index = 0; index < shape.size(); ++index) {
    if (index != 0) {
      text += ", ";
    }
    text += std::to_string(shape[index]);
  }
  text += "]";
  return text;
}

const gpt2::Tensor* find_tensor(const gpt2::GPT2Model& model, const std::string& name) {
  for (const gpt2::NamedWeight& item : model.named_weights()) {
    if (item.name == name) {
      return item.tensor;
    }
  }
  return nullptr;
}

void print_prefix(const gpt2::GPT2Model& model, const std::string& name, int count) {
  const gpt2::Tensor* tensor = find_tensor(model, name);
  if (tensor == nullptr) {
    throw std::runtime_error("missing tensor " + name);
  }
  const int limit = std::min(count, static_cast<int>(tensor->numel()));
  std::vector<float> host(static_cast<std::size_t>(tensor->numel()));
  tensor->copy_to_host(host.data(), tensor->nbytes());
  std::cout << "  " << name << " values:";
  for (int index = 0; index < limit; ++index) {
    std::cout << " " << std::hex << gpt2::float_bits(host[static_cast<std::size_t>(index)]);
  }
  std::cout << std::dec << '\n';
}

}  // namespace

int main(int argc, char** argv) {
  std::string weights;
  std::string device_text;
  int cuda_device = 0;
  bool skip_samples = false;
  for (int index = 1; index < argc; ++index) {
    const std::string argument = argv[index];
    auto need_value = [&](const std::string& flag) {
      if (index + 1 >= argc) {
        throw std::invalid_argument("missing value for " + flag);
      }
      return std::string(argv[++index]);
    };
    try {
      if (argument == "--weights") {
        weights = need_value(argument);
      } else if (argument == "--device") {
        device_text = need_value(argument);
      } else if (argument == "--cuda-device") {
        cuda_device = std::stoi(need_value(argument));
      } else if (argument == "--skip-samples") {
        skip_samples = true;
      } else if (argument == "--help") {
        usage();
        return 0;
      } else {
        usage();
        std::cerr << "unknown argument " << argument << '\n';
        return 1;
      }
    } catch (const std::exception& ex) {
      usage();
      std::cerr << ex.what() << '\n';
      return 1;
    }
  }
  if (weights.empty() || (device_text != "cpu" && device_text != "cuda")) {
    usage();
    return 1;
  }

  try {
    const gpt2::Device device = device_text == "cuda" ? gpt2::Device::CUDA : gpt2::Device::CPU;
    gpt2::GPT2Model model(gpt2::ModelConfig::gpt2_small());
    gpt2::ParallelContext parallel(1, 0, cuda_device);
    gpt2::WeightLoader loader(weights);
    const gpt2::LoadReport report = loader.load(model, parallel, device);

    const gpt2::ModelConfig& config = model.config();
    std::cout << "gpt2_check_weights\n";
    std::cout << "device: " << device_text << '\n';
    if (device == gpt2::Device::CUDA) {
      std::cout << "cuda_device: " << cuda_device << '\n';
    }
    std::cout << "source_model: " << report.source_model << '\n';
    std::cout << "source_revision: " << report.source_revision << '\n';
    std::cout << "tensors: " << report.tensor_count << '\n';
    std::cout << "parameter_count: " << report.parameter_count << '\n';
    std::cout << "weight_bytes: " << report.weight_bytes << '\n';
    std::cout << "vocab_size: " << config.vocab_size << '\n';
    std::cout << "max_seq_len: " << config.max_seq_len << '\n';
    std::cout << "hidden_size: " << config.hidden_size << '\n';
    std::cout << "num_layers: " << config.num_layers << '\n';
    std::cout << "num_heads: " << config.num_heads << '\n';
    std::cout << "head_dim: " << config.head_dim << '\n';
    std::cout << "intermediate_size: " << config.intermediate_size << '\n';
    std::cout << "lm_head_alias: "
              << (model.lm_head_weight().data() == model.token_embedding().data() ? "yes" : "no")
              << '\n';

    if (model.lm_head_weight().data() != model.token_embedding().data()) {
      throw std::runtime_error("LM head is not the token embedding allocation");
    }
    if (report.parameter_count != gpt2::parameter_count(config)) {
      throw std::runtime_error("parameter count does not match ModelConfig");
    }

    for (const gpt2::LoadedTensorInfo& info : report.tensors) {
      std::cout << "  " << info.name << " " << shape_text(info.shape) << " numel=" << info.numel
                << " fnv1a=" << std::hex << std::setw(8) << std::setfill('0') << info.checksum
                << std::dec << '\n';
    }
    print_prefix(model, "wte", 4);
    print_prefix(model, "wpe", 4);
    print_prefix(model, "block.00.q.weight", 4);
    print_prefix(model, "block.00.fc.weight", 4);
    print_prefix(model, "ln_f.weight", 4);

    namespace fs = std::filesystem;
    const fs::path root = fs::is_regular_file(weights) ? fs::path(weights).parent_path()
                                                       : fs::path(weights);
    const fs::path samples = root / "samples.txt";
    if (!skip_samples) {
      if (!fs::is_regular_file(samples)) {
        throw std::runtime_error(
            "samples.txt is missing. The load was not compared with exporter reference values.");
      }
      gpt2::verify_weight_samples(model, gpt2::read_weight_samples(samples.string()));
      std::cout << "samples: checked\n";
    } else {
      std::cout << "samples: skipped\n";
    }

    if (device == gpt2::Device::CUDA) {
      gpt2::verify_tensor_checksums(model, report.tensors);
      std::cout << "readback: checked\n";
    } else {
      std::cout << "readback: cpu load compared the host bytes with the file checksums\n";
    }
    return 0;
  } catch (const std::exception& ex) {
    std::cerr << "gpt2_check_weights failed: " << ex.what() << '\n';
    return 1;
  }
}
