#include "gpt2/weight_loader.hpp"

#include "gpt2/build_info.hpp"
#include "gpt2/checked_arith.hpp"
#include "gpt2/errors.hpp"
#include "gpt2/model.hpp"
#include "gpt2/parallel_context.hpp"

#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <utility>
#include <vector>

#include <filesystem>

namespace gpt2 {
namespace {

namespace fs = std::filesystem;

[[noreturn]] void weight_error(const std::string& message) {
  throw std::runtime_error("weights: " + message);
}

std::int64_t parse_i64(const std::string& token, const std::string& label) {
  if (token.empty() || token[0] == '-' || token[0] == '+') {
    weight_error(label + " must be an unsigned integer");
  }
  for (char character : token) {
    if (character < '0' || character > '9') {
      weight_error(label + " must be an unsigned integer");
    }
  }
  try {
    const unsigned long long value = std::stoull(token);
    if (value > static_cast<unsigned long long>(std::numeric_limits<std::int64_t>::max())) {
      throw std::out_of_range("overflow");
    }
    return static_cast<std::int64_t>(value);
  } catch (const std::exception&) {
    weight_error(label + " does not fit in int64");
  }
}

struct TensorRecord {
  std::string name;
  std::int64_t offset = 0;
  std::int64_t nbytes = 0;
  std::vector<std::int64_t> shape;
  std::uint32_t checksum = 0;
};

struct Manifest {
  std::string source_model;
  std::string source_revision;
  std::string data_file;
  ModelConfig config;
  std::int64_t parameter_count = 0;
  std::int64_t data_nbytes = 0;
  int tensor_count = 0;
  std::vector<TensorRecord> tensors;
};

std::uint32_t parse_hex8(const std::string& token) {
  if (token.size() != 8) {
    weight_error("expected 8 hex digits");
  }
  std::uint32_t value = 0;
  std::istringstream input(token);
  input >> std::hex >> value;
  if (!input || input.peek() != std::char_traits<char>::eof()) {
    weight_error("invalid hex value " + token);
  }
  return value;
}

bool same_config(const ModelConfig& file_config, const ModelConfig& model_config) {
  return file_config.vocab_size == model_config.vocab_size &&
         file_config.max_seq_len == model_config.max_seq_len &&
         file_config.hidden_size == model_config.hidden_size &&
         file_config.num_layers == model_config.num_layers &&
         file_config.num_heads == model_config.num_heads &&
         file_config.head_dim == model_config.head_dim &&
         file_config.intermediate_size == model_config.intermediate_size &&
         float_bits(file_config.layer_norm_eps) == float_bits(model_config.layer_norm_eps) &&
         file_config.gelu == model_config.gelu && file_config.use_bias == model_config.use_bias &&
         file_config.tie_word_embeddings == model_config.tie_word_embeddings;
}

Tensor* block_slot(TransformerBlockWeights& block, const std::string& suffix) {
  if (suffix == "ln_1.weight") return &block.ln1_weight;
  if (suffix == "ln_1.bias") return &block.ln1_bias;
  if (suffix == "q.weight") return &block.q_weight;
  if (suffix == "q.bias") return &block.q_bias;
  if (suffix == "k.weight") return &block.k_weight;
  if (suffix == "k.bias") return &block.k_bias;
  if (suffix == "v.weight") return &block.v_weight;
  if (suffix == "v.bias") return &block.v_bias;
  if (suffix == "attn_proj.weight") return &block.attn_proj_weight;
  if (suffix == "attn_proj.bias") return &block.attn_proj_bias;
  if (suffix == "ln_2.weight") return &block.ln2_weight;
  if (suffix == "ln_2.bias") return &block.ln2_bias;
  if (suffix == "fc.weight") return &block.fc_weight;
  if (suffix == "fc.bias") return &block.fc_bias;
  if (suffix == "proj.weight") return &block.proj_weight;
  if (suffix == "proj.bias") return &block.proj_bias;
  return nullptr;
}

void place_tensor(ModelWeights& weights, int num_layers, const std::string& name, Tensor tensor) {
  if (name == "wte") {
    weights.token_embedding = std::move(tensor);
    return;
  }
  if (name == "wpe") {
    weights.position_embedding = std::move(tensor);
    return;
  }
  if (name == "ln_f.weight") {
    weights.final_ln_weight = std::move(tensor);
    return;
  }
  if (name == "ln_f.bias") {
    weights.final_ln_bias = std::move(tensor);
    return;
  }
  if (name.size() < 10 || name.compare(0, 6, "block.") != 0 || name[8] != '.') {
    weight_error("unexpected tensor name " + name);
  }
  if (name[6] < '0' || name[6] > '9' || name[7] < '0' || name[7] > '9') {
    weight_error("unexpected tensor name " + name);
  }
  const int layer = (name[6] - '0') * 10 + (name[7] - '0');
  if (layer >= num_layers) {
    weight_error("tensor layer is out of range: " + name);
  }
  if (weights.blocks.empty()) {
    weights.blocks.resize(static_cast<std::size_t>(num_layers));
  }
  Tensor* slot = block_slot(weights.blocks[static_cast<std::size_t>(layer)], name.substr(9));
  if (slot == nullptr) {
    weight_error("unexpected tensor name " + name);
  }
  *slot = std::move(tensor);
}

Manifest parse_manifest(const fs::path& path) {
  std::ifstream input(path);
  if (!input) {
    weight_error("could not open " + path.string());
  }
  std::map<std::string, std::string> fields;
  std::vector<TensorRecord> tensors;
  bool saw_end = false;
  std::string line;
  int line_number = 0;
  while (std::getline(input, line)) {
    ++line_number;
    if (line.size() > 4096) {
      weight_error("manifest line " + std::to_string(line_number) + " is too long");
    }
    if (!line.empty() && line.back() == '\r') {
      line.pop_back();
    }
    if (line.empty() || line[0] == '#') {
      continue;
    }
    if (saw_end) {
      weight_error("unexpected trailing manifest data at line " + std::to_string(line_number));
    }
    std::istringstream row(line);
    std::string key;
    row >> key;
    if (key == "tensor") {
      TensorRecord record;
      std::string dtype;
      std::string checksum;
      int rank = 0;
      std::int64_t offset = 0;
      std::int64_t nbytes = 0;
      std::string offset_text;
      std::string nbytes_text;
      std::string rank_text;
      row >> record.name >> dtype >> offset_text >> nbytes_text >> rank_text;
      if (!row) {
        weight_error("malformed tensor record at line " + std::to_string(line_number));
      }
      if (dtype != "fp32") {
        weight_error("unsupported tensor dtype for " + record.name);
      }
      offset = parse_i64(offset_text, "offset");
      nbytes = parse_i64(nbytes_text, "nbytes");
      rank = static_cast<int>(parse_i64(rank_text, "rank"));
      if (rank < 1 || rank > 2) {
        weight_error("tensor rank must be 1 or 2 for " + record.name);
      }
      for (int dimension = 0; dimension < rank; ++dimension) {
        std::string text;
        row >> text;
        if (!row) {
          weight_error("tensor shape is truncated for " + record.name);
        }
        const std::int64_t size = parse_i64(text, "dimension");
        if (size <= 0) {
          weight_error("tensor dimension must be positive for " + record.name);
        }
        record.shape.push_back(size);
      }
      row >> checksum;
      if (!row) {
        weight_error("tensor checksum is missing for " + record.name);
      }
      std::string extra;
      if (row >> extra) {
        weight_error("tensor record has extra fields for " + record.name);
      }
      record.offset = offset;
      record.nbytes = nbytes;
      record.checksum = parse_hex8(checksum);
      tensors.push_back(std::move(record));
    } else if (key == "end") {
      std::string extra;
      if (row >> extra) {
        weight_error("end record has extra fields");
      }
      saw_end = true;
    } else {
      std::string value;
      row >> value;
      if (!row || value.empty()) {
        weight_error("missing value for " + key);
      }
      std::string extra;
      if (row >> extra) {
        weight_error("too many values for " + key);
      }
      if (!fields.emplace(key, value).second) {
        weight_error("duplicate manifest field " + key);
      }
    }
  }
  if (!saw_end) {
    weight_error("manifest is missing the end record");
  }

  const char* required[] = {
      "format",         "format_version", "endian",
      "dtype",          "source_model",   "source_revision",
      "parameter_count","vocab_size",     "max_seq_len",
      "hidden_size",    "num_layers",     "num_heads",
      "head_dim",       "intermediate_size", "layer_norm_eps_bits",
      "gelu",           "use_bias",       "tie_word_embeddings",
      "data_file",      "data_nbytes",    "tensor_count",
  };
  for (const char* key : required) {
    if (fields.find(key) == fields.end()) {
      weight_error(std::string("manifest is missing ") + key);
    }
  }
  if (fields.size() != sizeof(required) / sizeof(required[0])) {
    weight_error("manifest has an unknown field");
  }
  if (fields["format"] != "gpt2-weights" || fields["format_version"] != "1") {
    weight_error("unsupported weight format version");
  }
  if (fields["endian"] != "little" || fields["dtype"] != "fp32") {
    weight_error("only little-endian FP32 weights are supported");
  }
  if (fields["tie_word_embeddings"] != "1") {
    weight_error("untied LM head storage is not supported");
  }
  if (fields["use_bias"] != "0" && fields["use_bias"] != "1") {
    weight_error("use_bias must be 0 or 1");
  }

  Manifest manifest;
  manifest.source_model = fields["source_model"];
  manifest.source_revision = fields["source_revision"];
  manifest.data_file = fields["data_file"];
  manifest.parameter_count = parse_i64(fields["parameter_count"], "parameter_count");
  manifest.data_nbytes = parse_i64(fields["data_nbytes"], "data_nbytes");
  manifest.tensor_count = static_cast<int>(parse_i64(fields["tensor_count"], "tensor_count"));
  manifest.config.vocab_size = static_cast<int>(parse_i64(fields["vocab_size"], "vocab_size"));
  manifest.config.max_seq_len = static_cast<int>(parse_i64(fields["max_seq_len"], "max_seq_len"));
  manifest.config.hidden_size = static_cast<int>(parse_i64(fields["hidden_size"], "hidden_size"));
  manifest.config.num_layers = static_cast<int>(parse_i64(fields["num_layers"], "num_layers"));
  manifest.config.num_heads = static_cast<int>(parse_i64(fields["num_heads"], "num_heads"));
  manifest.config.head_dim = static_cast<int>(parse_i64(fields["head_dim"], "head_dim"));
  manifest.config.intermediate_size =
      static_cast<int>(parse_i64(fields["intermediate_size"], "intermediate_size"));
  const std::uint32_t eps_bits = parse_hex8(fields["layer_norm_eps_bits"]);
  std::memcpy(&manifest.config.layer_norm_eps, &eps_bits, sizeof(eps_bits));
  if (fields["gelu"] == "tanh_approx") {
    manifest.config.gelu = GeluType::TanhApprox;
  } else if (fields["gelu"] == "exact_erf") {
    manifest.config.gelu = GeluType::ExactErf;
  } else {
    weight_error("unsupported gelu value");
  }
  manifest.config.use_bias = fields["use_bias"] == "1";
  manifest.config.tie_word_embeddings = true;
  manifest.tensors = std::move(tensors);
  if (static_cast<int>(manifest.tensors.size()) != manifest.tensor_count) {
    weight_error("tensor_count does not match the tensor records");
  }
  if (manifest.data_file.empty() || manifest.data_file == "." || manifest.data_file == ".." ||
      manifest.data_file.find('/') != std::string::npos ||
      manifest.data_file.find('\\') != std::string::npos) {
    weight_error("data_file must be a file name inside the weight directory");
  }
  return manifest;
}

std::int64_t tensor_numel(const TensorRecord& record) {
  std::int64_t count = 1;
  for (std::int64_t dimension : record.shape) {
    count = checked_mul(count, dimension);
  }
  return count;
}

void validate_records(const Manifest& manifest, const std::vector<WeightSpec>& specs) {
  std::set<std::string> seen;
  std::set<std::string> expected_names;
  for (const WeightSpec& spec : specs) {
    expected_names.insert(spec.name);
  }
  for (const TensorRecord& record : manifest.tensors) {
    if (!seen.insert(record.name).second) {
      weight_error("duplicate tensor " + record.name);
    }
  }
  for (const std::string& name : expected_names) {
    if (seen.count(name) == 0) {
      weight_error("missing tensor " + name);
    }
  }
  for (const std::string& name : seen) {
    if (expected_names.count(name) == 0) {
      weight_error("unexpected tensor " + name);
    }
  }
  std::int64_t cursor = 0;
  std::int64_t parameters = 0;
  for (std::size_t index = 0; index < manifest.tensors.size(); ++index) {
    const TensorRecord& record = manifest.tensors[index];
    const WeightSpec& spec = specs[index];
    if (record.name != spec.name) {
      weight_error("tensors are out of order at " + record.name + ", expected " + spec.name);
    }
    if (record.shape != spec.shape) {
      weight_error("shape mismatch for " + record.name);
    }
    const std::int64_t elements = tensor_numel(record);
    const std::int64_t bytes = checked_mul(elements, 4);
    if (record.nbytes != bytes) {
      weight_error("byte length does not match the shape of " + record.name);
    }
    if (record.offset != cursor) {
      weight_error("tensor ranges overlap, leave a gap, or are out of order at " + record.name);
    }
    cursor = checked_add(cursor, record.nbytes);
    parameters = checked_add(parameters, elements);
  }
  if (cursor != manifest.data_nbytes) {
    weight_error("weight file size does not match the tensor ranges");
  }
  if (parameters != manifest.parameter_count) {
    weight_error("parameter_count does not match the tensors");
  }
}

fs::path weight_directory(const std::string& directory) {
  const fs::path input(directory);
  std::error_code error;
  if (fs::is_regular_file(input, error) && input.filename() == "manifest.txt") {
    return input.parent_path();
  }
  if (!fs::is_directory(input, error)) {
    weight_error("weight directory does not exist: " + directory);
  }
  return input;
}

}  // namespace

WeightLoader::WeightLoader(std::string directory) : directory_(std::move(directory)) {
  if (directory_.empty()) {
    throw std::invalid_argument("weights directory is empty");
  }
}

LoadReport WeightLoader::load(GPT2Model& model, const ParallelContext& parallel,
                              Device device) const {
  if (!host_is_little_endian()) {
    weight_error("this loader reads little-endian FP32 and the host is not little-endian");
  }
  if (parallel.tensor_parallel_size() != 1) {
    throw NotImplemented(6, "WeightLoader::load");
  }
  if (device == Device::CUDA) {
    if (!cuda_enabled_in_build()) {
      weight_error("CUDA weight loading requires a build with GPT2_ENABLE_CUDA=ON");
    }
    parallel.bind_device();
  } else if (device != Device::CPU) {
    weight_error("unknown weight device");
  }

  const fs::path root = weight_directory(directory_);
  const Manifest manifest = parse_manifest(root / "manifest.txt");
  try {
    manifest.config.validate(1);
  } catch (const std::exception& ex) {
    weight_error(std::string("checkpoint configuration is incompatible: ") + ex.what());
  }
  if (!same_config(manifest.config, model.config())) {
    weight_error("checkpoint configuration does not match the model");
  }
  const std::vector<WeightSpec> specs = expected_weight_specs(model.config());
  if (spec_parameter_count(specs) != parameter_count(model.config()) ||
      manifest.parameter_count != parameter_count(model.config())) {
    weight_error("parameter count does not match ModelConfig");
  }
  validate_records(manifest, specs);

  const fs::path data_path = root / manifest.data_file;
  std::ifstream data(data_path, std::ios::binary);
  if (!data) {
    weight_error("could not open " + data_path.string());
  }
  data.seekg(0, std::ios::end);
  if (!data) {
    weight_error("could not read the weight file size");
  }
  const std::streamoff file_size = data.tellg();
  if (file_size < 0 || static_cast<std::int64_t>(file_size) != manifest.data_nbytes) {
    weight_error("weight file size does not match data_nbytes");
  }

  std::map<std::string, Tensor> loaded;
  LoadReport report;
  report.source_model = manifest.source_model;
  report.source_revision = manifest.source_revision;
  report.parameter_count = manifest.parameter_count;
  report.weight_bytes = manifest.data_nbytes;
  report.tensor_count = manifest.tensor_count;
  report.device = device;

  for (const TensorRecord& record : manifest.tensors) {
    std::vector<unsigned char> bytes(static_cast<std::size_t>(record.nbytes));
    data.seekg(record.offset, std::ios::beg);
    data.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    if (data.gcount() != static_cast<std::streamsize>(bytes.size())) {
      weight_error("truncated weight data for " + record.name);
    }
    const std::uint32_t checksum = fnv1a32(bytes.data(), bytes.size());
    if (checksum != record.checksum) {
      weight_error("checksum mismatch for " + record.name);
    }
    Tensor tensor(Shape(record.shape), DType::FP32, device);
    tensor.copy_from_host(bytes.data(), bytes.size());
    LoadedTensorInfo info;
    info.name = record.name;
    info.shape = record.shape;
    info.checksum = checksum;
    info.numel = tensor.numel();
    report.tensors.push_back(std::move(info));
    loaded.emplace(record.name, std::move(tensor));
  }

  ModelWeights weights;
  for (const WeightSpec& spec : specs) {
    auto found = loaded.find(spec.name);
    if (found == loaded.end()) {
      weight_error("missing tensor " + spec.name);
    }
    place_tensor(weights, model.config().num_layers, spec.name, std::move(found->second));
  }
  model.adopt_loaded_weights(std::move(weights));
  return report;
}

}  // namespace gpt2
