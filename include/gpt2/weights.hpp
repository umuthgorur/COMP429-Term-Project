#pragma once

#include "gpt2/config.hpp"
#include "gpt2/tensor.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace gpt2 {

// One tensor the loader expects for a model configuration.
// Names and order are the on-disk order. See docs/weight_format.md.
struct WeightSpec {
  std::string name;
  std::vector<std::int64_t> shape;
};

struct TransformerBlockWeights {
  Tensor ln1_weight;
  Tensor ln1_bias;
  Tensor q_weight;
  Tensor q_bias;
  Tensor k_weight;
  Tensor k_bias;
  Tensor v_weight;
  Tensor v_bias;
  Tensor attn_proj_weight;
  Tensor attn_proj_bias;
  Tensor ln2_weight;
  Tensor ln2_bias;
  Tensor fc_weight;
  Tensor fc_bias;
  Tensor proj_weight;
  Tensor proj_bias;
};

// Transfer object. WeightLoader fills this, then GPT2Model takes ownership.
// The LM head is not stored here. It is the token embedding matrix.
struct ModelWeights {
  Tensor token_embedding;
  Tensor position_embedding;
  Tensor final_ln_weight;
  Tensor final_ln_bias;
  std::vector<TransformerBlockWeights> blocks;
};

struct NamedWeight {
  std::string name;
  const Tensor* tensor = nullptr;
};

struct LoadedTensorInfo {
  std::string name;
  std::vector<std::int64_t> shape;
  std::uint32_t checksum = 0;
  std::int64_t numel = 0;
};

struct LoadReport {
  std::string source_model;
  std::string source_revision;
  std::int64_t parameter_count = 0;
  std::int64_t weight_bytes = 0;
  int tensor_count = 0;
  Device device = Device::CPU;
  std::vector<LoadedTensorInfo> tensors;
};

struct WeightSample {
  std::string name;
  std::int64_t index = 0;
  std::uint32_t bits = 0;
};

std::vector<WeightSpec> expected_weight_specs(const ModelConfig& config);
std::int64_t spec_parameter_count(const std::vector<WeightSpec>& specs);

// FNV-1a 32-bit over raw bytes. The exporter uses the same function.
std::uint32_t fnv1a32(const void* data, std::size_t size);

std::uint32_t float_bits(float value);
bool host_is_little_endian();

std::string block_weight_name(int layer, const char* suffix);

void validate_block_weights(const ModelConfig& config, const TransformerBlockWeights& weights,
                            int layer, int tensor_parallel_size = 1);
void validate_model_weights(const ModelConfig& config, const ModelWeights& weights);

class GPT2Model;

std::vector<WeightSample> read_weight_samples(const std::string& path);
void verify_weight_samples(const GPT2Model& model, const std::vector<WeightSample>& samples);
void verify_tensor_checksums(const GPT2Model& model, const std::vector<LoadedTensorInfo>& tensors);

}  // namespace gpt2
