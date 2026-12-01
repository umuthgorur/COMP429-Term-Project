#include "gpt2/config.hpp"
#include "gpt2/errors.hpp"
#include "gpt2/model.hpp"
#include "gpt2/parallel_context.hpp"
#include "gpt2/weight_loader.hpp"
#include "gpt2/weights.hpp"

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>

#ifndef GPT2_FIXTURE_DIR
#error "GPT2_FIXTURE_DIR must point at tests/fixtures/tiny"
#endif

namespace {

int g_failures = 0;

void check(bool condition, const char* expression, const char* file, int line) {
  if (!condition) {
    std::cerr << "CHECK failed: " << expression << " at " << file << ":" << line << '\n';
    ++g_failures;
  }
}

#define CHECK(condition) check((condition), #condition, __FILE__, __LINE__)

namespace fs = std::filesystem;

gpt2::ModelConfig tiny_config() {
  gpt2::ModelConfig config;
  config.vocab_size = 6;
  config.max_seq_len = 4;
  config.hidden_size = 4;
  config.num_layers = 2;
  config.num_heads = 2;
  config.head_dim = 2;
  config.intermediate_size = 8;
  config.layer_norm_eps = 1e-5f;
  config.gelu = gpt2::GeluType::TanhApprox;
  config.use_bias = true;
  config.tie_word_embeddings = true;
  config.validate(1);
  return config;
}

class TempDir {
 public:
  explicit TempDir(const std::string& name) {
    path_ = fs::temp_directory_path() / name;
    fs::remove_all(path_);
    fs::create_directories(path_);
  }
  ~TempDir() {
    std::error_code error;
    fs::remove_all(path_, error);
  }
  const fs::path& path() const { return path_; }

 private:
  fs::path path_;
};

fs::path copy_fixture(const TempDir& dir) {
  for (const fs::directory_entry& entry : fs::directory_iterator(GPT2_FIXTURE_DIR)) {
    fs::copy(entry.path(), dir.path() / entry.path().filename());
  }
  return dir.path();
}

std::string read_text(const fs::path& path) {
  std::ifstream input(path);
  return std::string(std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>());
}

void write_text(const fs::path& path, const std::string& text) {
  std::ofstream output(path, std::ios::trunc);
  output << text;
}

bool load_fails(const fs::path& dir, gpt2::GPT2Model& model, const std::string& fragment) {
  try {
    gpt2::WeightLoader(dir.string()).load(model, gpt2::ParallelContext(1, 0, 0));
  } catch (const std::runtime_error& ex) {
    const std::string message = ex.what();
    return message.find(fragment) != std::string::npos;
  } catch (const std::exception&) {
    return false;
  }
  return false;
}

void test_specification_matches_gpt2_small() {
  CHECK(gpt2::float_bits(1e-5f) == 0x3727c5acu);
  CHECK(gpt2::fnv1a32("a", 1) == 0xe40c292cu);
  const auto specs = gpt2::expected_weight_specs(gpt2::ModelConfig::gpt2_small());
  CHECK(specs.size() == 196);
  CHECK(specs.front().name == "wte");
  CHECK(specs.front().shape.size() == 2);
  CHECK(specs.front().shape[0] == 50257);
  CHECK(specs.front().shape[1] == 768);
  CHECK(specs.back().name == "block.11.proj.bias");
  CHECK(gpt2::spec_parameter_count(specs) == 124439808);
  CHECK(gpt2::spec_parameter_count(specs) == gpt2::parameter_count(gpt2::ModelConfig::gpt2_small()));
}

void test_tiny_fixture_round_trip() {
  gpt2::GPT2Model model(tiny_config());
  const gpt2::LoadReport report =
      gpt2::WeightLoader(GPT2_FIXTURE_DIR).load(model, gpt2::ParallelContext(1, 0, 0));
  CHECK(report.parameter_count == 392);
  CHECK(report.tensor_count == 36);
  CHECK(report.weight_bytes == 1568);
  CHECK(report.source_model == "synthetic");
  CHECK(model.has_weights());
  CHECK(model.blocks()[0].has_weights());
  CHECK(model.lm_head_weight().data() == model.token_embedding().data());
  CHECK(model.token_embedding().shape().dimensions()[0] == 6);
  CHECK(model.blocks()[0].weights().q_weight.shape().dimensions()[0] == 4);
  CHECK(model.blocks()[0].weights().fc_weight.shape().dimensions()[0] == 8);
  CHECK(model.blocks()[0].weights().proj_weight.shape().dimensions()[1] == 8);
  CHECK(model.named_weights().size() == 36);

  float token_values[24] = {};
  model.token_embedding().copy_to_host(token_values, sizeof(token_values));
  CHECK(token_values[0] == 1.f);
  CHECK(token_values[1] == 2.f);
  CHECK(token_values[4] == 5.f);

  float query[16] = {};
  model.blocks()[0].weights().q_weight.copy_to_host(query, sizeof(query));
  CHECK(query[1] == 2.f);
  CHECK(query[4] == 5.f);

  const fs::path samples = fs::path(GPT2_FIXTURE_DIR) / "samples.txt";
  gpt2::verify_weight_samples(model, gpt2::read_weight_samples(samples.string()));
  gpt2::verify_tensor_checksums(model, report.tensors);
}

void test_failed_load_keeps_previous_weights() {
  TempDir dir("gpt2-weight-keep");
  const fs::path copy = copy_fixture(dir);
  gpt2::GPT2Model model(tiny_config());
  gpt2::WeightLoader(copy.string()).load(model, gpt2::ParallelContext(1, 0, 0));

  std::fstream data(copy / "weights.bin", std::ios::binary | std::ios::in | std::ios::out);
  char byte = 0;
  data.read(&byte, 1);
  byte = static_cast<char>(byte ^ 0x1);
  data.seekp(0);
  data.write(&byte, 1);
  data.close();

  CHECK(load_fails(copy, model, "checksum mismatch"));
  CHECK(model.has_weights());
  float token_values[24] = {};
  model.token_embedding().copy_to_host(token_values, sizeof(token_values));
  CHECK(token_values[0] == 1.f);
}

void test_rejected_files() {
  gpt2::GPT2Model model(tiny_config());
  {
    TempDir dir("gpt2-weight-missing");
    CHECK(load_fails(dir.path(), model, "could not open"));
    CHECK(!model.has_weights());
  }
  {
    TempDir dir("gpt2-weight-trunc");
    const fs::path copy = copy_fixture(dir);
    fs::resize_file(copy / "weights.bin", 10);
    CHECK(load_fails(copy, model, "weight file size"));
    CHECK(!model.has_weights());
  }
  {
    TempDir dir("gpt2-weight-shape");
    const fs::path copy = copy_fixture(dir);
    std::string manifest = read_text(copy / "manifest.txt");
    const std::string original = "tensor wte fp32 0 96 2 6 4 ";
    CHECK(manifest.find(original) != std::string::npos);
    manifest.replace(manifest.find(original), original.size(), "tensor wte fp32 0 96 2 5 4 ");
    write_text(copy / "manifest.txt", manifest);
    CHECK(load_fails(copy, model, "shape mismatch"));
  }
  {
    TempDir dir("gpt2-weight-dup");
    const fs::path copy = copy_fixture(dir);
    std::string manifest = read_text(copy / "manifest.txt");
    const std::string line = "tensor wte fp32 0 96 2 6 4 3e64d3eb\n";
    manifest.insert(manifest.find("tensor wpe"), line);
    const std::string count = "tensor_count 36";
    manifest.replace(manifest.find(count), count.size(), "tensor_count 37");
    write_text(copy / "manifest.txt", manifest);
    CHECK(load_fails(copy, model, "duplicate tensor wte"));
  }
  {
    TempDir dir("gpt2-weight-missing-tensor");
    const fs::path copy = copy_fixture(dir);
    std::string manifest = read_text(copy / "manifest.txt");
    const std::string line = "tensor wpe fp32 96 64 2 4 4 7899f32b\n";
    CHECK(manifest.find(line) != std::string::npos);
    manifest.erase(manifest.find(line), line.size());
    const std::string count = "tensor_count 36";
    manifest.replace(manifest.find(count), count.size(), "tensor_count 35");
    write_text(copy / "manifest.txt", manifest);
    CHECK(load_fails(copy, model, "missing tensor wpe"));
  }
  {
    TempDir dir("gpt2-weight-extra");
    const fs::path copy = copy_fixture(dir);
    std::string manifest = read_text(copy / "manifest.txt");
    manifest.insert(manifest.find("\nend\n"),
                    "\ntensor extra fp32 0 4 1 1 00000000");
    const std::string count = "tensor_count 36";
    manifest.replace(manifest.find(count), count.size(), "tensor_count 37");
    write_text(copy / "manifest.txt", manifest);
    CHECK(load_fails(copy, model, "unexpected tensor extra"));
  }
  {
    TempDir dir("gpt2-weight-overlap");
    const fs::path copy = copy_fixture(dir);
    std::string manifest = read_text(copy / "manifest.txt");
    const std::string original = "tensor wpe fp32 96 64 ";
    manifest.replace(manifest.find(original), original.size(), "tensor wpe fp32 0 64 ");
    write_text(copy / "manifest.txt", manifest);
    CHECK(load_fails(copy, model, "overlap"));
  }
  {
    TempDir dir("gpt2-weight-version");
    const fs::path copy = copy_fixture(dir);
    std::string manifest = read_text(copy / "manifest.txt");
    manifest.replace(manifest.find("format_version 1"), std::string("format_version 1").size(),
                     "format_version 99");
    write_text(copy / "manifest.txt", manifest);
    CHECK(load_fails(copy, model, "unsupported weight format"));
  }
  {
    TempDir dir("gpt2-weight-config");
    const fs::path copy = copy_fixture(dir);
    std::string manifest = read_text(copy / "manifest.txt");
    manifest.replace(manifest.find("vocab_size 6"), std::string("vocab_size 6").size(),
                     "vocab_size 7");
    write_text(copy / "manifest.txt", manifest);
    CHECK(load_fails(copy, model, "does not match the model"));
  }
  {
    TempDir dir("gpt2-weight-path");
    const fs::path copy = copy_fixture(dir);
    std::string manifest = read_text(copy / "manifest.txt");
    manifest.replace(manifest.find("data_file weights.bin"),
                     std::string("data_file weights.bin").size(), "data_file ../weights.bin");
    write_text(copy / "manifest.txt", manifest);
    CHECK(load_fails(copy, model, "data_file"));
  }
  {
    TempDir dir("gpt2-weight-tail");
    const fs::path copy = copy_fixture(dir);
    std::string manifest = read_text(copy / "manifest.txt");
    manifest += "trailing\n";
    write_text(copy / "manifest.txt", manifest);
    CHECK(load_fails(copy, model, "trailing"));
  }
}

void test_parallel_size_is_rejected() {
  gpt2::GPT2Model model(tiny_config());
  bool rejected = false;
  try {
    gpt2::WeightLoader(GPT2_FIXTURE_DIR)
        .load(model, gpt2::ParallelContext(2, 0, 0));
  } catch (const gpt2::NotImplemented& ex) {
    rejected = ex.phase() == 6;
  }
  CHECK(rejected);
  CHECK(!model.has_weights());
}

}  // namespace

int main() {
  try {
    test_specification_matches_gpt2_small();
    test_tiny_fixture_round_trip();
    test_failed_load_keeps_previous_weights();
    test_rejected_files();
    test_parallel_size_is_rejected();
  } catch (const std::exception& ex) {
    std::cerr << "weight test aborted: " << ex.what() << '\n';
    return 1;
  }
  if (g_failures != 0) {
    std::cerr << g_failures << " checks failed\n";
    return 1;
  }
  std::cout << "gpt2_test_weights passed\n";
  return 0;
}
