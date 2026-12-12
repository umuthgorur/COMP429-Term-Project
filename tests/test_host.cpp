#include "gpt2/build_info.hpp"
#include "gpt2/config.hpp"
#include "gpt2/device_info.hpp"
#include "gpt2/errors.hpp"
#include "gpt2/inference_engine.hpp"
#include "gpt2/kv_cache.hpp"
#include "gpt2/model.hpp"
#include "gpt2/parallel_context.hpp"
#include "gpt2/tensor.hpp"
#include "gpt2/weight_loader.hpp"

#include <iostream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace {

int g_failures = 0;

void check(bool condition, const char* expression, const char* file, int line) {
  if (!condition) {
    std::cerr << "CHECK failed: " << expression << " at " << file << ":" << line << '\n';
    ++g_failures;
  }
}

#define CHECK(condition) check((condition), #condition, __FILE__, __LINE__)

void test_gpt2_small_config() {
  const gpt2::ModelConfig config = gpt2::ModelConfig::gpt2_small();
  config.validate(1);
  config.validate(2);
  config.validate(4);
  CHECK(config.local_num_heads(1) == 12);
  CHECK(config.local_num_heads(2) == 6);
  CHECK(config.local_num_heads(4) == 3);
  CHECK(config.local_intermediate_size(1) == 3072);
  CHECK(config.local_intermediate_size(2) == 1536);
  CHECK(config.local_intermediate_size(4) == 768);
  CHECK(config.hidden_size == config.num_heads * config.head_dim);
  CHECK(std::string(gpt2::gelu_type_name(config.gelu)) == "tanh_approx");
}

void test_rejected_parallel_sizes() {
  const gpt2::ModelConfig config = gpt2::ModelConfig::gpt2_small();
  for (int tensor_parallel_size : {0, 3, 8}) {
    bool threw = false;
    try {
      config.validate(tensor_parallel_size);
    } catch (const std::invalid_argument& ex) {
      const std::string message = ex.what();
      threw = message.find("1, 2, or 4") != std::string::npos &&
              message.find(std::to_string(tensor_parallel_size)) != std::string::npos;
    }
    CHECK(threw);
  }

  gpt2::ModelConfig broken = config;
  broken.head_dim = 32;
  bool mismatch = false;
  try {
    broken.validate(1);
  } catch (const std::invalid_argument&) {
    mismatch = true;
  }
  CHECK(mismatch);

  gpt2::ModelConfig indivisible = config;
  indivisible.intermediate_size = 3070;
  indivisible.validate(1);
  bool rejected = false;
  try {
    indivisible.validate(4);
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  CHECK(rejected);
}

void test_parameter_count() {
  const gpt2::ModelConfig config = gpt2::ModelConfig::gpt2_small();
  CHECK(gpt2::parameter_count(config) == 124439808);

  gpt2::ModelConfig untied = config;
  untied.tie_word_embeddings = false;
  CHECK(gpt2::parameter_count(untied) == 124439808 + static_cast<long long>(config.vocab_size) *
                                                         config.hidden_size);
}

void test_cpu_tensor() {
  static_assert(!std::is_copy_constructible<gpt2::Tensor>::value,
                "Tensor copies would alias a CUDA allocation");
  static_assert(std::is_move_constructible<gpt2::Tensor>::value, "Tensor must be movable");

  gpt2::Tensor tensor(gpt2::Shape{2, 3}, gpt2::DType::FP32, gpt2::Device::CPU);
  CHECK(tensor.numel() == 6);
  CHECK(tensor.nbytes() == 24);
  CHECK(tensor.shape()[1] == 3);

  const float input[] = {1.f, 2.f, 3.f, 4.f, 5.f, 6.f};
  tensor.copy_from_host(input, sizeof(input));
  float output[6] = {};
  tensor.copy_to_host(output, sizeof(output));
  CHECK(output[5] == 6.f);

  tensor.zero();
  tensor.copy_to_host(output, sizeof(output));
  CHECK(output[0] == 0.f);
  CHECK(output[5] == 0.f);

  bool bad_size = false;
  try {
    tensor.copy_from_host(input, 4);
  } catch (const std::invalid_argument&) {
    bad_size = true;
  }
  CHECK(bad_size);

  gpt2::Tensor moved(std::move(tensor));
  CHECK(tensor.data() == nullptr);
  CHECK(moved.numel() == 6);

  bool negative = false;
  try {
    gpt2::Shape shape{-1, 2};
    (void)shape;
  } catch (const std::invalid_argument&) {
    negative = true;
  }
  CHECK(negative);

  if (!gpt2::cuda_enabled_in_build()) {
    bool cuda_rejected = false;
    try {
      gpt2::Tensor device_tensor(gpt2::Shape{4}, gpt2::DType::FP32, gpt2::Device::CUDA);
      (void)device_tensor;
    } catch (const std::runtime_error&) {
      cuda_rejected = true;
    }
    CHECK(cuda_rejected);
  }
}

void test_kv_cache_layout() {
  const gpt2::ModelConfig small = gpt2::ModelConfig::gpt2_small();
  gpt2::KVCache full(small, 4, 2);
  CHECK(full.layout().num_local_heads == 3);
  CHECK(full.layout().elements_per_buffer() ==
        static_cast<long long>(12) * 2 * 3 * 1024 * 64);
  CHECK(full.tokens_cached() == 0);
  CHECK(!full.allocated());

  gpt2::ModelConfig tiny;
  tiny.vocab_size = 100;
  tiny.max_seq_len = 6;
  tiny.hidden_size = 16;
  tiny.num_layers = 2;
  tiny.num_heads = 4;
  tiny.head_dim = 4;
  tiny.intermediate_size = 20;
  tiny.layer_norm_eps = 1e-5f;
  tiny.validate(4);

  gpt2::KVCache cache(tiny, 4, 3);
  CHECK(cache.layout().num_local_heads == 1);
  CHECK(cache.layout().elements_per_buffer() == 144);
  CHECK(cache.layout().bytes_per_buffer() == 144 * sizeof(float));
  // ((((1 * 3 + 2) * 1 + 0) * 6 + 5) * 4 + 3) = 143
  CHECK(cache.layout().offset(1, 2, 0, 5, 3) == 143);

  bool out_of_range = false;
  try {
    (void)cache.layout().offset(1, 2, 1, 0, 0);
  } catch (const std::out_of_range&) {
    out_of_range = true;
  }
  CHECK(out_of_range);

  if (!gpt2::cuda_enabled_in_build()) {
    bool allocate_rejected = false;
    try {
      cache.allocate();
    } catch (const std::runtime_error&) {
      allocate_rejected = true;
    }
    CHECK(allocate_rejected);
    CHECK(!cache.allocated());
  }
  cache.reset();
  CHECK(cache.tokens_cached() == 0);
}

void test_parallel_context() {
  static_assert(!std::is_copy_constructible<gpt2::ParallelContext>::value,
                "ParallelContext will own the NCCL communicator");
  static_assert(std::is_move_constructible<gpt2::ParallelContext>::value,
                "ParallelContext must be movable");

  gpt2::ParallelContext parallel(4, 2, 1);
  CHECK(parallel.tensor_parallel_size() == 4);
  CHECK(parallel.rank() == 2);
  CHECK(parallel.device_id() == 1);
  CHECK(parallel.multi_gpu());

  bool bad_rank = false;
  try {
    gpt2::ParallelContext invalid(4, 4, 0);
    (void)invalid;
  } catch (const std::invalid_argument&) {
    bad_rank = true;
  }
  CHECK(bad_rank);

  float value = 3.5f;
  gpt2::ParallelContext single(1, 0, 0);
  single.allreduce_fp32(&value, 1);
  CHECK(value == 3.5f);

  bool not_implemented = false;
  try {
    parallel.allreduce_fp32(&value, 1);
  } catch (const gpt2::NotImplemented& ex) {
    not_implemented = ex.phase() == 6;
  }
  CHECK(not_implemented);

  if (!gpt2::cuda_enabled_in_build()) {
    bool bind_rejected = false;
    try {
      single.bind_device();
    } catch (const std::runtime_error&) {
      bind_rejected = true;
    }
    CHECK(bind_rejected);
  }
}

void test_reserved_phases() {
  gpt2::GPT2Model model(gpt2::ModelConfig::gpt2_small());
  CHECK(model.blocks().size() == 12);
  CHECK(model.blocks().front().layer_index() == 0);
  CHECK(model.blocks().back().layer_index() == 11);
  CHECK(model.blocks().front().attention().layer_index() == 0);

  gpt2::ParallelContext parallel(1, 0, 0);
  bool loader_rejected = false;
  try {
    gpt2::WeightLoader loader("");
    (void)loader;
  } catch (const std::invalid_argument&) {
    loader_rejected = true;
  }
  CHECK(loader_rejected);

  gpt2::WeightLoader loader("weights/missing-phase1-fixture");
  bool missing_weights = false;
  try {
    loader.load(model, parallel);
  } catch (const std::runtime_error&) {
    missing_weights = true;
  }
  CHECK(missing_weights);

  gpt2::Tensor input_ids(gpt2::Shape{1, 1}, gpt2::DType::INT32, gpt2::Device::CPU);
  gpt2::Tensor logits;
  bool unloaded = false;
  try {
    model.forward(parallel, input_ids, nullptr, logits);
  } catch (const std::runtime_error& ex) {
    unloaded = std::string(ex.what()).find("not loaded") != std::string::npos;
  }
  CHECK(unloaded);

  gpt2::InferenceEngine engine(gpt2::ModelConfig::gpt2_small(), gpt2::ParallelContext(4, 0, 0));
  CHECK(engine.parallel().tensor_parallel_size() == 4);
  CHECK(engine.model().blocks().size() == 12);

  bool empty_prompt = false;
  try {
    engine.generate(gpt2::GenerateRequest{});
  } catch (const std::invalid_argument&) {
    empty_prompt = true;
  }
  CHECK(empty_prompt);

  gpt2::GenerateRequest request;
  request.prompt_token_ids = {1, 2, 3};
  request.max_new_tokens = 4;
  bool phase6 = false;
  try {
    engine.generate(request);
  } catch (const gpt2::NotImplemented& ex) {
    phase6 = ex.phase() == 6;
  }
  CHECK(phase6);

  gpt2::InferenceEngine single(gpt2::ModelConfig::gpt2_small(), gpt2::ParallelContext(1, 0, 0));
  bool engine_unloaded = false;
  try {
    single.generate(request);
  } catch (const std::runtime_error& ex) {
    engine_unloaded = std::string(ex.what()).find("not loaded") != std::string::npos;
  }
  CHECK(engine_unloaded);

  request.prompt_token_ids = {50257};
  bool bad_token = false;
  try {
    engine.generate(request);
  } catch (const std::invalid_argument&) {
    bad_token = true;
  }
  CHECK(bad_token);
}

void test_cuda_probe_matches_build() {
  const gpt2::CudaRuntimeInfo info = gpt2::query_cuda_runtime();
  CHECK(info.cuda_enabled_in_build == gpt2::cuda_enabled_in_build());
  if (!gpt2::cuda_enabled_in_build()) {
    CHECK(!info.device_query_ok);
    CHECK(!info.cublas_ok);
    CHECK(!info.device_query_message.empty());
  }
}

}  // namespace

int main() {
  try {
    test_gpt2_small_config();
    test_rejected_parallel_sizes();
    test_parameter_count();
    test_cpu_tensor();
    test_kv_cache_layout();
    test_parallel_context();
    test_reserved_phases();
    test_cuda_probe_matches_build();
  } catch (const std::exception& ex) {
    std::cerr << "host test aborted: " << ex.what() << '\n';
    return 1;
  }

  if (g_failures != 0) {
    std::cerr << g_failures << " checks failed\n";
    return 1;
  }
  std::cout << "gpt2_test_host passed\n";
  return 0;
}
