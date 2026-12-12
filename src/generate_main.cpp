#include "gpt2/inference_engine.hpp"
#include "gpt2/parallel_context.hpp"
#include "gpt2/weight_loader.hpp"

#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void usage() {
  std::cerr
      << "usage: gpt2_generate --weights DIR --device cpu|cuda --tokens ID,ID "
         "[--max-new-tokens N] [--greedy | --temperature T] [--seed N] "
         "[--eos ID] [--no-eos] [--time] [--cuda-device N] [--tp 1|2|4]\n";
}

std::vector<int> parse_tokens(const std::string& text) {
  std::vector<int> tokens;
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

}  // namespace

int main(int argc, char** argv) {
  std::string weights;
  std::string device_text;
  std::string token_text;
  int max_new = 20;
  int cuda_device = 0;
  int tensor_parallel = 1;
  int eos = 50256;
  bool greedy = true;
  bool saw_temperature = false;
  float temperature = 1.f;
  std::uint64_t seed = 0;
  bool stop_on_eos = true;
  bool time = false;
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
      } else if (argument == "--max-new-tokens") {
        max_new = std::stoi(value(argument));
      } else if (argument == "--greedy") {
        greedy = true;
      } else if (argument == "--temperature") {
        temperature = std::stof(value(argument));
        saw_temperature = true;
        greedy = false;
      } else if (argument == "--seed") {
        seed = std::stoull(value(argument));
      } else if (argument == "--eos") {
        eos = std::stoi(value(argument));
      } else if (argument == "--no-eos") {
        stop_on_eos = false;
      } else if (argument == "--time") {
        time = true;
      } else if (argument == "--cuda-device") {
        cuda_device = std::stoi(value(argument));
      } else if (argument == "--tp") {
        tensor_parallel = std::stoi(value(argument));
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
    const gpt2::Device device = device_text == "cuda" ? gpt2::Device::CUDA : gpt2::Device::CPU;
    if (tensor_parallel != 1 && tensor_parallel != 2 && tensor_parallel != 4) {
      throw std::invalid_argument("tensor parallel size must be 1, 2, or 4, got " +
                                  std::to_string(tensor_parallel));
    }
    std::vector<int> devices(static_cast<std::size_t>(tensor_parallel));
    for (int rank = 0; rank < tensor_parallel; ++rank) {
      devices[static_cast<std::size_t>(rank)] = tensor_parallel == 1 ? cuda_device : rank;
    }
    if (tensor_parallel == 1 && device == gpt2::Device::CUDA) {
      gpt2::ParallelContext binder(1, 0, cuda_device);
      binder.bind_device();
    }
    const gpt2::ModelConfig config = gpt2::ModelConfig::gpt2_small();
    gpt2::InferenceEngine engine =
        tensor_parallel == 1
            ? gpt2::InferenceEngine(config, gpt2::ParallelContext(1, 0, cuda_device))
            : gpt2::InferenceEngine(config, tensor_parallel, devices, device);
    const gpt2::LoadReport report = tensor_parallel == 1
                                        ? gpt2::WeightLoader(weights).load(engine.model(), engine.parallel(), device)
                                        : engine.load_weights(weights, device);
    gpt2::GenerateRequest request;
    request.prompt_token_ids = parse_tokens(token_text);
    request.max_new_tokens = max_new;
    request.greedy = greedy;
    request.temperature = temperature;
    request.seed = seed;
    request.eos_token_id = eos;
    request.stop_on_eos = stop_on_eos;
    const gpt2::GenerateResult result = engine.generate(request);
    std::cout << "source_revision " << report.source_revision << '\n';
    std::cout << "device " << device_text << '\n';
    std::cout << "tensor_parallel " << tensor_parallel << " local_heads "
              << config.local_num_heads(tensor_parallel) << " local_hidden "
              << config.local_hidden_size(tensor_parallel) << " local_intermediate "
              << config.local_intermediate_size(tensor_parallel) << '\n';
    std::cout << "devices";
    for (int rank = 0; rank < tensor_parallel; ++rank) {
      std::cout << ' ' << engine.device_ids()[static_cast<std::size_t>(rank)] << ':'
                << engine.device_name(rank);
    }
    std::cout << '\n';
    std::cout << "weight_bytes";
    for (int rank = 0; rank < tensor_parallel; ++rank) {
      std::cout << ' ' << engine.weight_bytes(rank);
    }
    std::cout << '\n';
    std::cout << "prompt";
    for (int token : request.prompt_token_ids) {
      std::cout << ' ' << token;
    }
    std::cout << '\n';
    std::cout << "generated";
    const std::size_t prompt_length = request.prompt_token_ids.size();
    for (std::size_t index = prompt_length; index < result.token_ids.size(); ++index) {
      std::cout << ' ' << result.token_ids[index];
    }
    std::cout << '\n';
    std::cout << "generated_count " << result.generated_counts.front() << '\n';
    std::cout << "stop_reason " << result.stop_reason << '\n';
    std::cout << "cache_capacity " << result.cache_capacity << '\n';
    std::cout << "cache_tokens " << result.cache_tokens << '\n';
    std::cout << "collectives " << engine.collective_count() << '\n';
    if (result.cache_tokens > 0) {
      std::cout << "cache_bytes";
      for (int rank = 0; rank < tensor_parallel; ++rank) {
        std::cout << ' ' << engine.cache_bytes(rank);
      }
      std::cout << '\n';
    }
    if (saw_temperature) {
      std::cout << "temperature " << temperature << '\n';
      std::cout << "seed " << seed << '\n';
    }
    if (time) {
      std::cout << "diagnostic_prefill_ms " << result.prefill_ms << '\n';
      std::cout << "diagnostic_decode_ms " << result.decode_ms << '\n';
    }
  } catch (const std::exception& ex) {
    std::cerr << "gpt2_generate: " << ex.what() << '\n';
    return 1;
  }
  return 0;
}
