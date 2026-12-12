#include "gpt2/generation_reference.hpp"
#include "gpt2/inference_engine.hpp"
#include "gpt2/kv_cache.hpp"
#include "gpt2/parallel_context.hpp"
#include "gpt2/weight_loader.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace {

constexpr char kRevision[] = "607a30d783dfa663caf39e06633721c8d4cfcd7e";
// Same limits as the Phase 3 Hugging Face logit comparison. Fixed before the
// Phase 5 VALAR run. A small top-1 margin does not waive a mismatch.
constexpr double kAbsTol = 5e-3;
constexpr double kMeanTol = 2e-3;
constexpr double kRelTol = 1e-3;
constexpr double kRmseTol = 2e-3;
// Existing cached-versus-uncached limits from Phase 4. Used only as a spot
// check of this implementation against itself, not against Hugging Face.
constexpr double kCacheAbsTol = 1e-3;
constexpr double kCacheRelTol = 1e-4;
constexpr double kCacheMeanTol = 2e-4;

void usage() {
  std::cerr << "usage: gpt2_validate_generation --weights DIR --reference FILE "
               "[--device cpu|cuda] [--cuda-device N] [--tp 1|2|4] [--quick] [--results FILE]\n";
}

std::vector<std::int32_t> row_tokens(const std::vector<std::int32_t>& packed, int row, int length) {
  return std::vector<std::int32_t>(packed.begin() + static_cast<std::ptrdiff_t>(row * length),
                                   packed.begin() + static_cast<std::ptrdiff_t>((row + 1) * length));
}

std::vector<float> run_engine_logits(gpt2::InferenceEngine& engine,
                                    const std::vector<std::vector<std::int32_t>>& rows, bool decode_one,
                                    bool use_cache) {
  const int batch = static_cast<int>(rows.size());
  const int seq = decode_one ? 1 : static_cast<int>(rows[0].size());
  const int vocab = engine.config().vocab_size;
  std::vector<std::int32_t> packed(static_cast<std::size_t>(batch * seq));
  for (int row = 0; row < batch; ++row) {
    const std::vector<std::int32_t>& source = rows[static_cast<std::size_t>(row)];
    const int offset = decode_one ? static_cast<int>(source.size()) - 1 : 0;
    for (int column = 0; column < seq; ++column) {
      packed[static_cast<std::size_t>(row * seq + column)] = source[static_cast<std::size_t>(offset + column)];
    }
  }
  gpt2::Tensor ids(gpt2::Shape{batch, seq}, gpt2::DType::INT32, gpt2::Device::CPU);
  ids.copy_from_host(packed.data(), packed.size() * sizeof(std::int32_t));
  gpt2::Tensor logits(gpt2::Shape{batch, vocab}, gpt2::DType::FP32, engine.model().token_embedding().device());
  gpt2::ForwardRequest request;
  request.last_token_only = true;
  engine.forward(ids, request, use_cache, logits);
  std::vector<float> host(static_cast<std::size_t>(logits.numel()));
  logits.copy_to_host(host.data(), logits.nbytes());
  return host;
}

std::vector<float> run_logits(gpt2::GPT2Model& model, const gpt2::ParallelContext& parallel,
                              const std::vector<std::vector<std::int32_t>>& rows, gpt2::KVCache* cache,
                              bool decode_one) {
  const int batch = static_cast<int>(rows.size());
  const int seq = decode_one ? 1 : static_cast<int>(rows[0].size());
  const int vocab = model.config().vocab_size;
  std::vector<std::int32_t> packed(static_cast<std::size_t>(batch * seq));
  for (int row = 0; row < batch; ++row) {
    const std::vector<std::int32_t>& source = rows[static_cast<std::size_t>(row)];
    const int offset = decode_one ? static_cast<int>(source.size()) - 1 : 0;
    for (int column = 0; column < seq; ++column) {
      packed[static_cast<std::size_t>(row * seq + column)] = source[static_cast<std::size_t>(offset + column)];
    }
  }
  gpt2::Tensor ids(gpt2::Shape{batch, seq}, gpt2::DType::INT32, gpt2::Device::CPU);
  ids.copy_from_host(packed.data(), packed.size() * sizeof(std::int32_t));
  gpt2::Tensor logits(gpt2::Shape{batch, vocab}, gpt2::DType::FP32, model.token_embedding().device());
  gpt2::ForwardRequest request;
  request.last_token_only = true;
  model.forward(parallel, ids, request, cache, logits);
  std::vector<float> host(static_cast<std::size_t>(logits.numel()));
  logits.copy_to_host(host.data(), logits.nbytes());
  return host;
}

}  // namespace

int main(int argc, char** argv) {
  std::string weights;
  std::string reference_path;
  std::string device_text = "cpu";
  std::string results_path;
  int cuda_device = 0;
  int tensor_parallel = 1;
  bool quick = false;
  try {
    for (int index = 1; index < argc; ++index) {
      const std::string argument = argv[index];
      auto value = [&]() {
        if (index + 1 >= argc) {
          throw std::invalid_argument("missing value");
        }
        return std::string(argv[++index]);
      };
      if (argument == "--weights") {
        weights = value();
      } else if (argument == "--reference") {
        reference_path = value();
      } else if (argument == "--device") {
        device_text = value();
      } else if (argument == "--cuda-device") {
        cuda_device = std::stoi(value());
      } else if (argument == "--results") {
        results_path = value();
      } else if (argument == "--tp") {
        tensor_parallel = std::stoi(value());
      } else if (argument == "--quick") {
        quick = true;
      } else if (argument == "--help") {
        usage();
        return 0;
      } else {
        throw std::invalid_argument("unknown argument " + argument);
      }
    }
    if (weights.empty() || reference_path.empty() ||
        (device_text != "cpu" && device_text != "cuda")) {
      usage();
      return 2;
    }
    const gpt2::GenerationReference reference = gpt2::load_generation_reference(reference_path);
    if (reference.revision != kRevision || reference.vocab != 50257) {
      throw std::runtime_error("generation reference revision or vocabulary does not match GPT-2 Small");
    }
    const gpt2::Device device = device_text == "cuda" ? gpt2::Device::CUDA : gpt2::Device::CPU;
    if (tensor_parallel != 1 && tensor_parallel != 2 && tensor_parallel != 4) {
      throw std::invalid_argument("tensor parallel size must be 1, 2, or 4, got " +
                                  std::to_string(tensor_parallel));
    }
    std::vector<int> devices;
    if (tensor_parallel == 1) {
      devices.push_back(cuda_device);
      if (device == gpt2::Device::CUDA) {
        gpt2::ParallelContext binder(1, 0, cuda_device);
        binder.bind_device();
      }
    } else {
      for (int rank = 0; rank < tensor_parallel; ++rank) {
        devices.push_back(rank);
      }
    }
    const gpt2::ModelConfig config = gpt2::ModelConfig::gpt2_small();
    gpt2::InferenceEngine engine =
        tensor_parallel == 1
            ? gpt2::InferenceEngine(config, gpt2::ParallelContext(1, 0, cuda_device))
            : gpt2::InferenceEngine(config, tensor_parallel, devices, device);
    const gpt2::LoadReport report =
        tensor_parallel == 1 ? gpt2::WeightLoader(weights).load(engine.model(), engine.parallel(), device)
                             : engine.load_weights(weights, device);
    if (report.source_revision != reference.revision) {
      throw std::runtime_error("weight revision does not match the generation reference");
    }
    std::cout << "source_revision " << report.source_revision << '\n';
    std::cout << "reference_model " << reference.model_id << '\n';
    std::cout << "python " << reference.python_version << " torch " << reference.torch_version
              << " transformers " << reference.transformers_version << '\n';
    std::cout << "hf_uncached_checks " << reference.hf_uncached_checks << " hf_uncached_max_abs "
              << reference.hf_uncached_max_abs << '\n';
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

    std::ofstream results;
    if (!results_path.empty()) {
      results.open(results_path);
      if (!results) {
        throw std::runtime_error("could not write " + results_path);
      }
      results << "case_id,device,batch_size,prompt_length,generation_step,batch_row,"
                 "expected_token,actual_token,token_match,max_abs_error,mean_abs_error,"
                 "max_rel_error,rmse,finite,top1_margin,validation_status\n";
    }

    int cases_run = 0;
    int tokens_compared = 0;
    int sequences_exact = 0;
    int failed = 0;
    double worst_abs = 0.0;
    double worst_mean = 0.0;
    double worst_rel = 0.0;
    double worst_rmse = 0.0;

    for (const gpt2::GenerationCase& item : reference.cases) {
      if (quick && item.quick == 0) {
        continue;
      }
      ++cases_run;
      std::vector<std::vector<int>> prompts(static_cast<std::size_t>(item.batch));
      for (int row = 0; row < item.batch; ++row) {
        const std::vector<std::int32_t> ids = row_tokens(item.prompt, row, item.prompt_len);
        prompts[static_cast<std::size_t>(row)].assign(ids.begin(), ids.end());
      }
      gpt2::GenerateRequest request;
      request.max_new_tokens = item.max_new;
      request.greedy = true;
      request.stop_on_eos = item.stop_on_eos != 0;
      request.eos_token_id = item.eos_id;
      if (item.batch == 1) {
        request.prompt_token_ids = prompts[0];
      } else {
        request.batch_prompts = prompts;
      }
      const gpt2::GenerateResult first = engine.generate(request);
      const gpt2::GenerateResult second = engine.generate(request);
      bool sequence_ok = first.stop_reason == item.stop_reason && second.sequences == first.sequences;
      const int expected_cache = item.gen_len == 0 ? 0 : item.prompt_len + item.gen_len - 1;
      if (first.cache_tokens != expected_cache || first.cache_capacity != 1024) {
        sequence_ok = false;
      }
      int case_failures = sequence_ok ? 0 : 1;
      if (!sequence_ok) {
        std::cout << item.id << " stop or cache mismatch got " << first.stop_reason << " cache "
                  << first.cache_tokens << " expected " << item.stop_reason << " " << expected_cache
                  << '\n';
      }
      for (int row = 0; row < item.batch; ++row) {
        const std::vector<int>& produced = first.sequences[static_cast<std::size_t>(row)];
        const int got_count = static_cast<int>(produced.size()) - item.prompt_len;
        const std::vector<std::int32_t> expected = row_tokens(item.generated, row, item.gen_len);
        if (got_count != item.gen_len) {
          sequence_ok = false;
          ++case_failures;
        }
        const int compared = got_count < item.gen_len ? got_count : item.gen_len;
        for (int step = 0; step < compared; ++step) {
          const int actual = produced[static_cast<std::size_t>(item.prompt_len + step)];
          const int wanted = expected[static_cast<std::size_t>(step)];
          const bool match = actual == wanted;
          ++tokens_compared;
          if (!match) {
            sequence_ok = false;
            ++case_failures;
            std::cout << item.id << " first_divergence row " << row << " step " << step
                      << " expected " << wanted << " actual " << actual << '\n';
            break;
          }
        }
      }
      if (sequence_ok) {
        ++sequences_exact;
      }

      std::vector<std::vector<std::int32_t>> history = prompts;
      gpt2::KVCache cache(engine.model().config(), 1, item.batch);
      if (tensor_parallel == 1 && item.gen_len > 0) {
        cache.allocate(device);
      }
      if (tensor_parallel > 1 && item.gen_len > 0) {
        engine.reset_cache(item.batch);
      }
      for (int step = 0; step < item.gen_len; ++step) {
        const std::vector<float> got =
            tensor_parallel == 1 ? run_logits(engine.model(), engine.parallel(), history, &cache, step > 0)
                                 : run_engine_logits(engine, history, step > 0, true);
        if (step == 0 && item.quick != 0) {
          const std::vector<float> uncached =
              tensor_parallel == 1 ? run_logits(engine.model(), engine.parallel(), history, nullptr, false)
                                   : run_engine_logits(engine, history, false, false);
          const gpt2::LogitStats self =
              gpt2::compare_logits(got.data(), uncached.data(), reference.vocab);
          std::cout << item.id << " cached_vs_uncached max_abs " << self.max_abs << " mean_abs "
                    << self.mean_abs << " max_rel " << self.max_rel << '\n';
          if (!self.finite || self.max_abs > kCacheAbsTol || self.mean_abs > kCacheMeanTol ||
              self.max_rel > kCacheRelTol) {
            ++case_failures;
          }
        }
        for (int row = 0; row < item.batch; ++row) {
          const float* reference_row =
              item.logits.data() +
              (static_cast<std::int64_t>(step) * item.batch + row) * reference.vocab;
          const gpt2::LogitStats stats =
              gpt2::compare_logits(got.data() + static_cast<std::int64_t>(row) * reference.vocab,
                                   reference_row, reference.vocab);
          const int expected = item.generated[static_cast<std::size_t>(row * item.gen_len + step)];
          const bool numeric = stats.finite && stats.max_abs <= kAbsTol && stats.mean_abs <= kMeanTol &&
                               stats.max_rel <= kRelTol && stats.rmse <= kRmseTol && stats.top1_match &&
                               stats.top1_ref == expected;
          worst_abs = std::max(worst_abs, stats.max_abs);
          worst_mean = std::max(worst_mean, stats.mean_abs);
          worst_rel = std::max(worst_rel, stats.max_rel);
          worst_rmse = std::max(worst_rmse, stats.rmse);
          if (!numeric) {
            ++case_failures;
          }
          std::cout << item.id << " step " << step << " row " << row << " expected " << expected
                    << " actual " << stats.top1_got << " match " << (stats.top1_match ? 1 : 0)
                    << " max_abs " << stats.max_abs << " mean_abs " << stats.mean_abs << " max_rel "
                    << stats.max_rel << " rmse " << stats.rmse << " finite " << (stats.finite ? 1 : 0)
                    << " margin " << stats.top1_margin << " top5 " << stats.top5_overlap << '\n';
          if (results) {
            results << item.id << ',' << device_text << ',' << item.batch << ',' << item.prompt_len
                    << ',' << step << ',' << row << ',' << expected << ',' << stats.top1_got << ','
                    << (stats.top1_got == expected ? 1 : 0) << ',' << stats.max_abs << ','
                    << stats.mean_abs << ',' << stats.max_rel << ',' << stats.rmse << ','
                    << (stats.finite ? 1 : 0) << ',' << stats.top1_margin << ','
                    << (numeric ? "pass" : "fail") << '\n';
          }
          history[static_cast<std::size_t>(row)].push_back(expected);
        }
        const int cached_tokens =
            tensor_parallel == 1 ? cache.tokens_cached() : engine.cache_tokens();
        if (cached_tokens != item.prompt_len + step) {
          ++case_failures;
          std::cout << item.id << " cache length " << cached_tokens << " after step " << step << '\n';
        }
      }
      if (case_failures != 0) {
        ++failed;
        std::cout << item.id << " failed\n";
      } else {
        std::cout << item.id << " passed\n";
      }
    }

    std::cout << "summary cases " << cases_run << " tokens " << tokens_compared << " exact_sequences "
              << sequences_exact << " failed " << failed << '\n';
    std::cout << "summary max_abs " << worst_abs << " max_mean_abs " << worst_mean << " max_rel "
              << worst_rel << " max_rmse " << worst_rmse << '\n';
    std::cout << "summary revision " << reference.revision << " device " << device_text
              << " tensor_parallel " << tensor_parallel << " collectives " << engine.collective_count()
              << '\n';
    if (cases_run == 0 || failed != 0 || sequences_exact != cases_run) {
      return 1;
    }
  } catch (const std::exception& ex) {
    std::cerr << "gpt2_validate_generation: " << ex.what() << '\n';
    return 1;
  }
  std::cout << "gpt2_validate_generation passed\n";
  return 0;
}
