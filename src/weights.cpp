#include "gpt2/weights.hpp"

#include "gpt2/checked_arith.hpp"
#include "gpt2/model.hpp"

#include <cstring>
#include <fstream>
#include <iomanip>
#include <map>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace gpt2 {
namespace {

[[noreturn]] void weight_error(const std::string& message) {
  throw std::runtime_error("weights: " + message);
}

void add_spec(std::vector<WeightSpec>& specs, std::string name,
              std::vector<std::int64_t> shape) {
  WeightSpec spec;
  spec.name = std::move(name);
  spec.shape = std::move(shape);
  specs.push_back(std::move(spec));
}

void require_tensor(const char* label, const Tensor& tensor,
                    std::initializer_list<std::int64_t> shape) {
  if (tensor.data() == nullptr) {
    weight_error(std::string(label) + " is missing");
  }
  if (tensor.dtype() != DType::FP32) {
    weight_error(std::string(label) + " is not FP32");
  }
  const std::vector<std::int64_t> expected(shape);
  if (tensor.shape().dimensions() != expected) {
    weight_error(std::string(label) + " has the wrong shape");
  }
}

std::uint32_t parse_hex_u32(const std::string& token) {
  if (token.size() != 8) {
    weight_error("expected 8 hex digits, got '" + token + "'");
  }
  for (char character : token) {
    const bool hex = (character >= '0' && character <= '9') ||
                     (character >= 'a' && character <= 'f') ||
                     (character >= 'A' && character <= 'F');
    if (!hex) {
      weight_error("checksum is not hexadecimal: " + token);
    }
  }
  std::uint32_t value = 0;
  std::istringstream input(token);
  input >> std::hex >> value;
  if (!input || !input.eof()) {
    weight_error("could not parse hex value " + token);
  }
  return value;
}

}  // namespace

std::string block_weight_name(int layer, const char* suffix) {
  std::ostringstream name;
  name << "block." << std::setw(2) << std::setfill('0') << layer << '.' << suffix;
  return name.str();
}

std::vector<WeightSpec> expected_weight_specs(const ModelConfig& config) {
  config.validate(1);
  if (config.num_layers > 100) {
    throw std::invalid_argument("weight names use two digits and need num_layers <= 100");
  }
  if (!config.tie_word_embeddings) {
    throw std::invalid_argument("weight export stores tied embeddings only");
  }

  const std::int64_t hidden = config.hidden_size;
  const std::int64_t intermediate = config.intermediate_size;
  std::vector<WeightSpec> specs;
  add_spec(specs, "wte", {config.vocab_size, hidden});
  add_spec(specs, "wpe", {config.max_seq_len, hidden});
  add_spec(specs, "ln_f.weight", {hidden});
  add_spec(specs, "ln_f.bias", {hidden});

  const char* suffixes[] = {
      "ln_1.weight",     "ln_1.bias",      "q.weight",  "q.bias",
      "k.weight",        "k.bias",         "v.weight",  "v.bias",
      "attn_proj.weight","attn_proj.bias", "ln_2.weight","ln_2.bias",
      "fc.weight",       "fc.bias",        "proj.weight","proj.bias",
  };
  for (int layer = 0; layer < config.num_layers; ++layer) {
    for (const char* suffix : suffixes) {
      const std::string suffix_text(suffix);
      const bool bias = suffix_text.find(".bias") != std::string::npos;
      if (bias && !config.use_bias) {
        continue;
      }
      std::vector<std::int64_t> shape{hidden};
      if (suffix_text == "q.weight" || suffix_text == "k.weight" || suffix_text == "v.weight" ||
          suffix_text == "attn_proj.weight") {
        shape = {hidden, hidden};
      } else if (suffix_text == "fc.weight") {
        shape = {intermediate, hidden};
      } else if (suffix_text == "fc.bias") {
        shape = {intermediate};
      } else if (suffix_text == "proj.weight") {
        shape = {hidden, intermediate};
      }
      add_spec(specs, block_weight_name(layer, suffix), std::move(shape));
    }
  }
  return specs;
}

std::int64_t spec_parameter_count(const std::vector<WeightSpec>& specs) {
  std::int64_t total = 0;
  for (const WeightSpec& spec : specs) {
    std::int64_t count = 1;
    if (spec.shape.empty()) {
      count = 0;
    }
    for (std::int64_t dimension : spec.shape) {
      count = checked_mul(count, dimension);
    }
    total = checked_add(total, count);
  }
  return total;
}

std::uint32_t fnv1a32(const void* data, std::size_t size) {
  std::uint32_t hash = 2166136261u;
  const auto* bytes = static_cast<const unsigned char*>(data);
  for (std::size_t index = 0; index < size; ++index) {
    hash ^= bytes[index];
    hash *= 16777619u;
  }
  return hash;
}

std::uint32_t float_bits(float value) {
  static_assert(sizeof(float) == 4, "FP32 weights require a 32-bit float");
  std::uint32_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  return bits;
}

bool host_is_little_endian() {
  const std::uint16_t value = 1;
  return *reinterpret_cast<const unsigned char*>(&value) == 1;
}

void validate_block_weights(const ModelConfig& config, const TransformerBlockWeights& weights,
                            int layer, int tensor_parallel_size) {
  const std::int64_t hidden = config.hidden_size;
  const std::int64_t local_hidden = config.local_hidden_size(tensor_parallel_size);
  const std::int64_t intermediate = config.local_intermediate_size(tensor_parallel_size);
  const std::string prefix = "block." + std::to_string(layer) + " ";
  require_tensor((prefix + "ln_1.weight").c_str(), weights.ln1_weight, {hidden});
  require_tensor((prefix + "q.weight").c_str(), weights.q_weight, {local_hidden, hidden});
  require_tensor((prefix + "k.weight").c_str(), weights.k_weight, {local_hidden, hidden});
  require_tensor((prefix + "v.weight").c_str(), weights.v_weight, {local_hidden, hidden});
  require_tensor((prefix + "attn_proj.weight").c_str(), weights.attn_proj_weight,
                 {hidden, local_hidden});
  require_tensor((prefix + "ln_2.weight").c_str(), weights.ln2_weight, {hidden});
  require_tensor((prefix + "fc.weight").c_str(), weights.fc_weight, {intermediate, hidden});
  require_tensor((prefix + "proj.weight").c_str(), weights.proj_weight, {hidden, intermediate});
  if (config.use_bias) {
    require_tensor((prefix + "ln_1.bias").c_str(), weights.ln1_bias, {hidden});
    require_tensor((prefix + "q.bias").c_str(), weights.q_bias, {local_hidden});
    require_tensor((prefix + "k.bias").c_str(), weights.k_bias, {local_hidden});
    require_tensor((prefix + "v.bias").c_str(), weights.v_bias, {local_hidden});
    require_tensor((prefix + "attn_proj.bias").c_str(), weights.attn_proj_bias, {hidden});
    require_tensor((prefix + "ln_2.bias").c_str(), weights.ln2_bias, {hidden});
    require_tensor((prefix + "fc.bias").c_str(), weights.fc_bias, {intermediate});
    require_tensor((prefix + "proj.bias").c_str(), weights.proj_bias, {hidden});
  }
}

void validate_model_weights(const ModelConfig& config, const ModelWeights& weights) {
  if (static_cast<int>(weights.blocks.size()) != config.num_layers) {
    weight_error("block weight count does not match num_layers");
  }
  require_tensor("wte", weights.token_embedding, {config.vocab_size, config.hidden_size});
  require_tensor("wpe", weights.position_embedding, {config.max_seq_len, config.hidden_size});
  require_tensor("ln_f.weight", weights.final_ln_weight, {config.hidden_size});
  require_tensor("ln_f.bias", weights.final_ln_bias, {config.hidden_size});
  for (int layer = 0; layer < config.num_layers; ++layer) {
    validate_block_weights(config, weights.blocks[static_cast<std::size_t>(layer)], layer);
  }
}

std::vector<WeightSample> read_weight_samples(const std::string& path) {
  std::ifstream input(path);
  if (!input) {
    weight_error("could not open samples file " + path);
  }
  std::vector<WeightSample> samples;
  bool saw_format = false;
  bool saw_version = false;
  bool saw_end = false;
  std::string line;
  int line_number = 0;
  while (std::getline(input, line)) {
    ++line_number;
    if (!line.empty() && line.back() == '\r') {
      line.pop_back();
    }
    if (line.empty() || line[0] == '#') {
      continue;
    }
    if (saw_end) {
      weight_error("trailing data in samples file at line " + std::to_string(line_number));
    }
    std::istringstream row(line);
    std::string kind;
    row >> kind;
    if (kind == "format") {
      std::string value;
      row >> value;
      if (value != "gpt2-samples" || saw_format) {
        weight_error("samples format is invalid");
      }
      saw_format = true;
    } else if (kind == "format_version") {
      std::string value;
      row >> value;
      if (value != "1" || saw_version) {
        weight_error("samples format version is unsupported");
      }
      saw_version = true;
    } else if (kind == "sample") {
      WeightSample sample;
      std::string bits;
      row >> sample.name >> sample.index >> bits;
      if (!row || sample.index < 0) {
        weight_error("malformed sample at line " + std::to_string(line_number));
      }
      std::string extra;
      if (row >> extra) {
        weight_error("malformed sample at line " + std::to_string(line_number));
      }
      sample.bits = parse_hex_u32(bits);
      samples.push_back(std::move(sample));
    } else if (kind == "end") {
      saw_end = true;
    } else {
      weight_error("unknown samples record '" + kind + "'");
    }
  }
  if (!saw_format || !saw_version || !saw_end) {
    weight_error("samples file is missing format, version, or end");
  }
  if (samples.empty()) {
    weight_error("samples file has no values");
  }
  return samples;
}

void verify_tensor_checksums(const GPT2Model& model, const std::vector<LoadedTensorInfo>& tensors) {
  std::map<std::string, const Tensor*> by_name;
  for (const NamedWeight& item : model.named_weights()) {
    by_name.emplace(item.name, item.tensor);
  }
  if (by_name.size() != tensors.size()) {
    weight_error("loaded tensor count does not match the report");
  }
  for (const LoadedTensorInfo& info : tensors) {
    const auto found = by_name.find(info.name);
    if (found == by_name.end() || found->second == nullptr) {
      weight_error("checksum check is missing tensor " + info.name);
    }
    const Tensor& tensor = *found->second;
    if (tensor.shape().dimensions() != info.shape) {
      weight_error("checksum check shape mismatch for " + info.name);
    }
    std::vector<unsigned char> host(static_cast<std::size_t>(tensor.nbytes()));
    tensor.copy_to_host(host.data(), host.size());
    if (fnv1a32(host.data(), host.size()) != info.checksum) {
      weight_error("device readback checksum mismatch for " + info.name);
    }
  }
}

void verify_weight_samples(const GPT2Model& model, const std::vector<WeightSample>& samples) {
  std::map<std::string, const Tensor*> by_name;
  for (const NamedWeight& item : model.named_weights()) {
    by_name.emplace(item.name, item.tensor);
  }
  std::map<std::string, std::vector<float>> host_cache;
  for (const WeightSample& sample : samples) {
    const auto found = by_name.find(sample.name);
    if (found == by_name.end() || found->second == nullptr) {
      weight_error("sample refers to unknown tensor " + sample.name);
    }
    const Tensor& tensor = *found->second;
    if (sample.index >= tensor.numel()) {
      weight_error("sample index is out of range for " + sample.name);
    }
    std::vector<float>& host = host_cache[sample.name];
    if (host.empty()) {
      host.resize(static_cast<std::size_t>(tensor.numel()));
      tensor.copy_to_host(host.data(), tensor.nbytes());
    }
    if (float_bits(host[static_cast<std::size_t>(sample.index)]) != sample.bits) {
      weight_error("sample mismatch for " + sample.name + " index " +
                    std::to_string(sample.index));
    }
  }
}

}  // namespace gpt2
