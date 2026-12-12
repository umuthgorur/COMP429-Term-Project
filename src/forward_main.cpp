#include "gpt2/inference_engine.hpp"
#include "gpt2/model.hpp"
#include "gpt2/parallel_context.hpp"
#include "gpt2/weight_loader.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(GPT2_HAS_CUDA)
#include "gpt2/cuda_check.hpp"
#endif

namespace {

void usage() {
  std::cerr << "usage: gpt2_forward --weights DIR --device cpu|cuda --tokens ID,ID "
               "[--topk N] [--time] [--last-token] [--cuda-device N] [--tp 1|2|4]\n";
}

std::vector<std::int32_t> parse_tokens(const std::string& text) {
  std::vector<std::int32_t> tokens;
  std::stringstream stream(text);
  std::string item;
  while (std::getline(stream, item, ',')) {
    if (item.empty()) {
      throw std::invalid_argument("empty token id");
    }
    std::size_t used = 0;
    const int value = std::stoi(item, &used);
    if (used != item.size()) {
      throw std::invalid_argument("token id is not an integer");
    }
    tokens.push_back(value);
  }
  if (tokens.empty()) {
    throw std::invalid_argument("token list is empty");
  }
  return tokens;
}

void synchronize(gpt2::Device device) {
#if defined(GPT2_HAS_CUDA)
  if (device == gpt2::Device::CUDA) {
    GPT2_CUDA_CHECK(cudaDeviceSynchronize());
  }
#else
  (void)device;
#endif
}

}  // namespace

int main(int argc, char** argv) {
  std::string weights;
  std::string device_text;
  std::string token_text;
  int topk = 5;
  int cuda_device = 0;
  int tensor_parallel = 1;
  bool time = false;
  bool last_token = false;
  try {
    for (int index = 1; index < argc; ++index) {
      const std::string argument = argv[index];
      auto value = [&](const std::string& flag) {
        if (index + 1 >= argc) {
          throw std::invalid_argument("missing value for " + flag);
        }
        return std::string(argv[++index]);
      };
      if (argument == "--weights") {
        weights = value(argument);
      } else if (argument == "--device") {
        device_text = value(argument);
      } else if (argument == "--tokens") {
        token_text = value(argument);
      } else if (argument == "--topk") {
        topk = std::stoi(value(argument));
      } else if (argument == "--cuda-device") {
        cuda_device = std::stoi(value(argument));
      } else if (argument == "--tp") {
        tensor_parallel = std::stoi(value(argument));
      } else if (argument == "--time") {
        time = true;
      } else if (argument == "--last-token") {
        last_token = true;
      } else if (argument == "--help") {
        usage();
        return 0;
      } else {
        throw std::invalid_argument("unknown argument " + argument);
      }
    }
    if (weights.empty() || token_text.empty() || (device_text != "cpu" && device_text != "cuda")) {
      usage();
      return 2;
    }
    if (topk < 1) {
      throw std::invalid_argument("topk must be positive");
    }
    const gpt2::Device device = device_text == "cuda" ? gpt2::Device::CUDA : gpt2::Device::CPU;
    if (tensor_parallel != 1 && tensor_parallel != 2 && tensor_parallel != 4) {
      throw std::invalid_argument("tensor parallel size must be 1, 2, or 4, got " +
                                  std::to_string(tensor_parallel));
    }
    if (tensor_parallel > 1) {
      std::vector<int> devices(static_cast<std::size_t>(tensor_parallel));
      for (int rank = 0; rank < tensor_parallel; ++rank) {
        devices[static_cast<std::size_t>(rank)] = rank;
      }
      gpt2::ModelConfig config = gpt2::ModelConfig::gpt2_small();
      gpt2::InferenceEngine engine(config, tensor_parallel, devices, device);
      const gpt2::LoadReport report = engine.load_weights(weights, device);
      const std::vector<std::int32_t> tokens = parse_tokens(token_text);
      gpt2::Tensor input(gpt2::Shape{1, static_cast<std::int64_t>(tokens.size())}, gpt2::DType::INT32,
                         gpt2::Device::CPU);
      input.copy_from_host(tokens.data(), tokens.size() * sizeof(std::int32_t));
      gpt2::ForwardRequest request;
      request.last_token_only = last_token;
      gpt2::Tensor logits =
          last_token ? gpt2::Tensor(gpt2::Shape{1, config.vocab_size}, gpt2::DType::FP32, device)
                     : gpt2::Tensor(gpt2::Shape{1, static_cast<std::int64_t>(tokens.size()), config.vocab_size},
                                    gpt2::DType::FP32, device);
      engine.forward(input, request, false, logits);
      std::vector<float> host(static_cast<std::size_t>(logits.numel()));
      logits.copy_to_host(host.data(), logits.nbytes());
      const std::vector<float> last(host.end() - config.vocab_size, host.end());
      std::vector<int> order(static_cast<std::size_t>(config.vocab_size));
      for (int id = 0; id < config.vocab_size; ++id) {
        order[static_cast<std::size_t>(id)] = id;
      }
      const int shown = std::min(topk, config.vocab_size);
      std::partial_sort(order.begin(), order.begin() + shown, order.end(), [&](int left, int right) {
        const float a = last[static_cast<std::size_t>(left)];
        const float b = last[static_cast<std::size_t>(right)];
        if (a != b) {
          return a > b;
        }
        return left < right;
      });
      std::cout << "source_revision " << report.source_revision << '\n';
      std::cout << "tensor_parallel " << tensor_parallel << " local_heads "
                << config.local_num_heads(tensor_parallel) << " local_hidden "
                << config.local_hidden_size(tensor_parallel) << " local_intermediate "
                << config.local_intermediate_size(tensor_parallel) << '\n';
      std::cout << "devices";
      for (int rank = 0; rank < tensor_parallel; ++rank) {
        std::cout << ' ' << devices[static_cast<std::size_t>(rank)] << ':' << engine.device_name(rank);
      }
      std::cout << "\nweight_bytes";
      for (int rank = 0; rank < tensor_parallel; ++rank) {
        std::cout << ' ' << engine.weight_bytes(rank);
      }
      std::cout << "\ncollectives " << engine.collective_count() << '\n';
      for (int rank = 0; rank < shown; ++rank) {
        const int id = order[static_cast<std::size_t>(rank)];
        std::cout << "top " << rank << " id " << id << " logit " << last[static_cast<std::size_t>(id)] << '\n';
      }
      return 0;
    }
    gpt2::ParallelContext parallel(1, 0, cuda_device);
    if (device == gpt2::Device::CUDA) {
      parallel.bind_device();
    }
    gpt2::ModelConfig config = gpt2::ModelConfig::gpt2_small();
    gpt2::GPT2Model model(config);
    const gpt2::LoadReport report =
        gpt2::WeightLoader(weights).load(model, parallel, device);
    const std::vector<std::int32_t> tokens = parse_tokens(token_text);
    gpt2::Tensor input(gpt2::Shape{1, static_cast<std::int64_t>(tokens.size())}, gpt2::DType::INT32,
                       gpt2::Device::CPU);
    input.copy_from_host(tokens.data(), tokens.size() * sizeof(std::int32_t));
    gpt2::ForwardRequest request;
    request.last_token_only = last_token;
    gpt2::Tensor logits = last_token
                              ? gpt2::Tensor(gpt2::Shape{1, config.vocab_size}, gpt2::DType::FP32, device)
                              : gpt2::Tensor(gpt2::Shape{1, static_cast<std::int64_t>(tokens.size()),
                                                        config.vocab_size},
                                            gpt2::DType::FP32, device);
    synchronize(device);
    const auto start = std::chrono::steady_clock::now();
    model.forward(parallel, input, request, nullptr, logits);
    synchronize(device);
    const auto stop = std::chrono::steady_clock::now();
    std::vector<float> host(static_cast<std::size_t>(logits.numel()));
    logits.copy_to_host(host.data(), logits.nbytes());
    const int positions = last_token ? 1 : static_cast<int>(tokens.size());
    const std::vector<float> last(host.end() - config.vocab_size, host.end());
    bool finite = true;
    for (float value : host) {
      if (!std::isfinite(value)) {
        finite = false;
        break;
      }
    }
    std::vector<int> order(static_cast<std::size_t>(config.vocab_size));
    for (int id = 0; id < config.vocab_size; ++id) {
      order[static_cast<std::size_t>(id)] = id;
    }
    const int shown = std::min(topk, config.vocab_size);
    std::partial_sort(order.begin(), order.begin() + shown, order.end(), [&](int left, int right) {
      const float a = last[static_cast<std::size_t>(left)];
      const float b = last[static_cast<std::size_t>(right)];
      if (a != b) {
        return a > b;
      }
      return left < right;
    });
    std::cout << "source_revision " << report.source_revision << '\n';
    std::cout << "parameter_count " << report.parameter_count << '\n';
    std::cout << "device " << device_text << '\n';
    std::cout << "shape [" << 1;
    if (!last_token) {
      std::cout << ", " << tokens.size();
    }
    std::cout << ", " << config.vocab_size << "]\n";
    std::cout << "finite " << (finite ? "yes" : "no") << '\n';
    std::cout << "positions_scored " << positions << '\n';
    for (int rank = 0; rank < shown; ++rank) {
      const int id = order[static_cast<std::size_t>(rank)];
      std::cout << "top " << rank << " id " << id << " logit " << last[static_cast<std::size_t>(id)]
                << '\n';
    }
    if (time) {
      const double ms = std::chrono::duration<double, std::milli>(stop - start).count();
      std::cout << "forward_ms " << ms << '\n';
    }
  } catch (const std::exception& ex) {
    std::cerr << "gpt2_forward: " << ex.what() << '\n';
    return 1;
  }
  return 0;
}
