#include "gpt2/benchmark.hpp"
#include "gpt2/build_info.hpp"
#include "gpt2/config.hpp"
#include "gpt2/inference_engine.hpp"
#include "gpt2/nvtx.hpp"

#include <chrono>
#include <cmath>
#include <ctime>
#include <fstream>
#include <iostream>
#include <unistd.h>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#if defined(GPT2_HAS_CUDA)
#include "gpt2/cuda_check.hpp"
#include <cuda_runtime.h>
#endif

namespace {

std::string utc_timestamp() {
  const std::time_t now = std::time(nullptr);
  std::tm broken{};
#if defined(_WIN32)
  gmtime_s(&broken, &now);
#else
  gmtime_r(&now, &broken);
#endif
  char buffer[32];
  if (std::strftime(buffer, sizeof(buffer), "%Y-%m-%dT%H:%M:%SZ", &broken) == 0) {
    return "";
  }
  return buffer;
}

std::string hostname_of() {
  char buffer[256] = {};
#if !defined(_WIN32)
  if (gethostname(buffer, sizeof(buffer) - 1) != 0) {
    return "";
  }
#endif
  return buffer;
}

std::string gpu_name_of(const gpt2::InferenceEngine& engine) {
  return engine.device_name(0);
}

int visible_cuda_devices() {
#if defined(GPT2_HAS_CUDA)
  int count = 0;
  GPT2_CUDA_CHECK(cudaGetDeviceCount(&count));
  return count;
#else
  return 0;
#endif
}

struct IterationRecord {
  gpt2::Workload workload;
  int iteration = 0;
  bool prefill_ok = false;
  double prefill_ms = 0.0;
  double prefill_tokens_per_sec = 0.0;
  bool decode_ok = false;
  double decode_total_ms = 0.0;
  double decode_latency_ms = 0.0;
  double decode_tokens_per_sec = 0.0;
  bool generation_ok = false;
  double generation_total_ms = 0.0;
  int generated_tokens = 0;
  double generation_tokens_per_sec = 0.0;
  std::string stop_reason;
  bool collectives_ok = false;
  std::uint64_t prefill_collectives = 0;
  std::uint64_t decode_collectives = 0;
  std::uint64_t generation_collectives = 0;
  std::string status = "ok";
  std::string error;
  std::vector<std::size_t> weight_bytes;
  std::vector<std::size_t> kv_cache_bytes;
  std::vector<std::size_t> workspace_bytes;
};

std::uint64_t expected_collectives(int tp, int layers, int forwards) {
  if (tp == 1 || forwards <= 0) {
    return 0;
  }
  return static_cast<std::uint64_t>(2 * layers * forwards);
}

template <typename Function>
double timed_call(gpt2::InferenceEngine& engine, Function&& function) {
  engine.synchronize();
  const auto start = std::chrono::steady_clock::now();
  function();
  engine.synchronize();
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
}

IterationRecord run_iteration(gpt2::InferenceEngine& engine, const gpt2::Workload& workload, int iteration,
                              int layers, int vocab, int eos) {
  IterationRecord record;
  record.workload = workload;
  record.iteration = iteration;
  const gpt2::Device device = engine.model().token_embedding().device();
  const int batch = workload.batch_size;
  const int prompt = workload.prompt_length;
  const int steps = workload.decode_steps;
  try {
    engine.reset_cache(batch);
    engine.reset_collective_count();
    const std::vector<std::int32_t> prompt_ids =
        gpt2::deterministic_token_ids(batch, prompt, workload.seed, vocab, eos);
    gpt2::Tensor input(gpt2::Shape{batch, prompt}, gpt2::DType::INT32, gpt2::Device::CPU);
    input.copy_from_host(prompt_ids.data(), prompt_ids.size() * sizeof(std::int32_t));
    gpt2::Tensor logits(gpt2::Shape{batch, vocab}, gpt2::DType::FP32, device);
    gpt2::ForwardRequest request;
    request.last_token_only = true;
    {
#if defined(GPT2_HAS_NVTX)
      gpt2::NvtxRange prefill_range("prefill");
#endif
      record.prefill_ms = timed_call(engine, [&] { engine.forward(input, request, true, logits); });
    }
    record.prefill_collectives = engine.collective_count();
    record.prefill_tokens_per_sec =
        gpt2::prefill_tokens_per_second(batch, prompt, record.prefill_ms);
    record.prefill_ok = true;
    if (engine.cache_tokens() != prompt) {
      throw std::runtime_error("prefill cache length is not the prompt length");
    }
    record.weight_bytes.resize(static_cast<std::size_t>(workload.tensor_parallel_size));
    record.kv_cache_bytes.resize(static_cast<std::size_t>(workload.tensor_parallel_size));
    record.workspace_bytes.resize(static_cast<std::size_t>(workload.tensor_parallel_size));
    for (int rank = 0; rank < workload.tensor_parallel_size; ++rank) {
      record.weight_bytes[static_cast<std::size_t>(rank)] = engine.weight_bytes(rank);
      record.kv_cache_bytes[static_cast<std::size_t>(rank)] = engine.cache_bytes(rank);
      record.workspace_bytes[static_cast<std::size_t>(rank)] = engine.workspace_bytes(rank);
    }
    if (record.prefill_collectives != expected_collectives(workload.tensor_parallel_size, layers, 1)) {
      throw std::runtime_error("prefill collective count is " + std::to_string(record.prefill_collectives) +
                               ", expected " +
                               std::to_string(expected_collectives(workload.tensor_parallel_size, layers, 1)));
    }

    engine.reset_collective_count();
    {
#if defined(GPT2_HAS_NVTX)
      gpt2::NvtxRange decode_range("decode");
#endif
      record.decode_total_ms = timed_call(engine, [&] {
        for (int step = 0; step < steps; ++step) {
          const std::vector<std::int32_t> next = gpt2::deterministic_token_ids(
              batch, 1, workload.seed + 1000ull + static_cast<std::uint64_t>(step), vocab, eos);
          gpt2::Tensor token(gpt2::Shape{batch, 1}, gpt2::DType::INT32, gpt2::Device::CPU);
          token.copy_from_host(next.data(), next.size() * sizeof(std::int32_t));
          engine.forward(token, request, true, logits);
        }
      });
    }
    record.decode_collectives = engine.collective_count();
    record.decode_latency_ms = gpt2::decode_step_latency_ms(record.decode_total_ms, steps);
    record.decode_tokens_per_sec = gpt2::decode_tokens_per_second(batch, steps, record.decode_total_ms);
    record.decode_ok = true;
    if (engine.cache_tokens() != prompt + steps) {
      throw std::runtime_error("decode cache length is not prompt plus decode steps");
    }
    if (record.decode_collectives != expected_collectives(workload.tensor_parallel_size, layers, steps)) {
      throw std::runtime_error("decode collective count is " + std::to_string(record.decode_collectives));
    }

    engine.reset_collective_count();
    gpt2::GenerateRequest generated;
    generated.greedy = true;
    generated.stop_on_eos = true;
    generated.eos_token_id = eos;
    generated.max_new_tokens = steps;
    generated.seed = workload.seed;
    if (batch == 1) {
      generated.prompt_token_ids.assign(prompt_ids.begin(), prompt_ids.end());
    } else {
      generated.batch_prompts.resize(static_cast<std::size_t>(batch));
      for (int row = 0; row < batch; ++row) {
        generated.batch_prompts[static_cast<std::size_t>(row)].assign(
            prompt_ids.begin() + static_cast<std::ptrdiff_t>(row * prompt),
            prompt_ids.begin() + static_cast<std::ptrdiff_t>((row + 1) * prompt));
      }
    }
    gpt2::GenerateResult result;
    {
#if defined(GPT2_HAS_NVTX)
      gpt2::NvtxRange generation_range("generation");
#endif
      record.generation_total_ms = timed_call(engine, [&] { result = engine.generate(generated); });
    }
    record.generation_collectives = engine.collective_count();
    record.generated_tokens = 0;
    for (int count : result.generated_counts) {
      record.generated_tokens += count;
    }
    record.stop_reason = result.stop_reason;
    record.generation_ok = record.generated_tokens > 0;
    if (record.generation_ok) {
      record.generation_tokens_per_sec =
          gpt2::generation_tokens_per_second(record.generated_tokens, record.generation_total_ms);
    }
    int longest = 0;
    for (int count : result.generated_counts) {
      if (count > longest) {
        longest = count;
      }
    }
    const int forwards = longest;
    if (record.generation_collectives !=
        expected_collectives(workload.tensor_parallel_size, layers, forwards)) {
      throw std::runtime_error("generation collective count is " +
                               std::to_string(record.generation_collectives));
    }
    record.collectives_ok = true;
  } catch (const std::exception& ex) {
    record.status = "error";
    record.error = ex.what();
  }
  return record;
}

std::string run_id_of(const gpt2::Workload& workload) {
  return "tp" + std::to_string(workload.tensor_parallel_size) + "_b" + std::to_string(workload.batch_size) +
         "_p" + std::to_string(workload.prompt_length) + "_d" + std::to_string(workload.decode_steps);
}

void write_raw(std::ostream& output, const IterationRecord& record, const std::string& timestamp,
               const std::string& hostname, const std::string& gpu, const std::string& revision,
               const std::string& device, const std::string& correctness, const std::string& git_commit) {
  const auto number = [](bool present, double value) { return gpt2::format_measurement(present, value); };
  gpt2::write_csv_row(
      output, {run_id_of(record.workload), timestamp, hostname, gpu, revision, device,
               std::to_string(record.workload.tensor_parallel_size),
               std::to_string(record.workload.batch_size), std::to_string(record.workload.prompt_length),
               std::to_string(record.workload.decode_steps), std::to_string(record.iteration),
               std::to_string(record.workload.seed), number(record.prefill_ok, record.prefill_ms),
               number(record.prefill_ok, record.prefill_tokens_per_sec),
               number(record.decode_ok, record.decode_total_ms),
               number(record.decode_ok, record.decode_latency_ms),
               number(record.decode_ok, record.decode_tokens_per_sec),
               number(record.generation_ok, record.generation_total_ms),
               record.generation_ok ? std::to_string(record.generated_tokens) : "",
               number(record.generation_ok, record.generation_tokens_per_sec), record.stop_reason,
               record.prefill_ok ? std::to_string(record.prefill_collectives) : "",
               record.decode_ok ? std::to_string(record.decode_collectives) : "",
               record.collectives_ok ? std::to_string(record.generation_collectives) : "", correctness,
               record.status, record.error, git_commit, "measured"});
}

struct GroupKey {
  int tp = 1;
  int batch = 1;
  int prompt = 1;
  int steps = 1;
  bool operator<(const GroupKey& other) const {
    if (tp != other.tp) {
      return tp < other.tp;
    }
    if (batch != other.batch) {
      return batch < other.batch;
    }
    if (prompt != other.prompt) {
      return prompt < other.prompt;
    }
    return steps < other.steps;
  }
};

void write_summary(std::ostream& output, const std::vector<IterationRecord>& records,
                   const std::string& device, const std::string& correctness) {
  std::map<GroupKey, std::vector<const IterationRecord*>> groups;
  for (const IterationRecord& record : records) {
    GroupKey key{record.workload.tensor_parallel_size, record.workload.batch_size,
                 record.workload.prompt_length, record.workload.decode_steps};
    groups[key].push_back(&record);
  }
  const auto median_of = [](const std::vector<double>& values) {
    return gpt2::summarize_samples(values).median;
  };
  for (const auto& entry : groups) {
    const GroupKey& key = entry.first;
    std::vector<double> prefill;
    std::vector<double> prefill_rate;
    std::vector<double> decode_latency;
    std::vector<double> decode_rate;
    std::vector<double> generation;
    std::vector<double> generation_rate;
    int generated = -1;
    std::string stop;
    bool uniform = true;
    bool all_ok = true;
    for (const IterationRecord* record : entry.second) {
      if (record->status != "ok" || !record->collectives_ok) {
        all_ok = false;
        continue;
      }
      prefill.push_back(record->prefill_ms);
      prefill_rate.push_back(record->prefill_tokens_per_sec);
      decode_latency.push_back(record->decode_latency_ms);
      decode_rate.push_back(record->decode_tokens_per_sec);
      generation.push_back(record->generation_total_ms);
      generation_rate.push_back(record->generation_tokens_per_sec);
      if (generated < 0) {
        generated = record->generated_tokens;
        stop = record->stop_reason;
      } else if (generated != record->generated_tokens || stop != record->stop_reason) {
        uniform = false;
      }
    }
    const GroupKey baseline_key{1, key.batch, key.prompt, key.steps};
    const bool have_numbers = all_ok && uniform && !prefill.empty();
    std::string comparison = "ok";
    if (!all_ok) {
      comparison = "failed";
    } else if (!uniform) {
      comparison = "invalid_output";
    } else if (correctness != "passed") {
      comparison = "not_accepted";
    }
    double prefill_speedup = 0.0;
    double decode_speedup = 0.0;
    double generation_speedup = 0.0;
    bool speedup_ok = false;
    if (comparison == "ok" && key.tp != 1) {
      const auto baseline = groups.find(baseline_key);
      if (baseline == groups.end()) {
        comparison = "missing_baseline";
      } else {
        std::vector<double> base_prefill;
        std::vector<double> base_decode;
        std::vector<double> base_generation;
        int base_generated = -1;
        std::string base_stop;
        bool base_uniform = true;
        for (const IterationRecord* record : baseline->second) {
          if (record->status != "ok") {
            base_uniform = false;
            break;
          }
          base_prefill.push_back(record->prefill_ms);
          base_decode.push_back(record->decode_latency_ms);
          base_generation.push_back(record->generation_total_ms);
          if (base_generated < 0) {
            base_generated = record->generated_tokens;
            base_stop = record->stop_reason;
          } else if (base_generated != record->generated_tokens || base_stop != record->stop_reason) {
            base_uniform = false;
          }
        }
        if (!base_uniform || base_prefill.empty() || base_generated != generated || base_stop != stop) {
          comparison = "invalid_output";
        } else {
          prefill_speedup = gpt2::speedup_from_latency(median_of(base_prefill), median_of(prefill));
          decode_speedup = gpt2::speedup_from_latency(median_of(base_decode), median_of(decode_latency));
          generation_speedup =
              gpt2::speedup_from_latency(median_of(base_generation), median_of(generation));
          speedup_ok = true;
        }
      }
    } else if (comparison == "ok" && key.tp == 1) {
      prefill_speedup = 1.0;
      decode_speedup = 1.0;
      generation_speedup = 1.0;
      speedup_ok = true;
    }
    const auto maybe = [&](bool present, double value) { return gpt2::format_measurement(present, value); };
    const bool numbers = have_numbers;
    gpt2::write_csv_row(
        output,
        {run_id_of(entry.second.front()->workload), device, std::to_string(key.tp), std::to_string(key.batch),
         std::to_string(key.prompt), std::to_string(key.steps), std::to_string(static_cast<int>(prefill.size())),
         maybe(numbers, numbers ? median_of(prefill) : 0.0),
         maybe(numbers, numbers ? median_of(prefill_rate) : 0.0),
         maybe(numbers, numbers ? median_of(decode_latency) : 0.0),
         maybe(numbers, numbers ? median_of(decode_rate) : 0.0),
         maybe(numbers, numbers ? median_of(generation) : 0.0),
         maybe(numbers, numbers ? median_of(generation_rate) : 0.0),
         numbers ? std::to_string(generated) : "", numbers ? stop : "",
         maybe(speedup_ok, prefill_speedup), maybe(speedup_ok, decode_speedup),
         maybe(speedup_ok, generation_speedup),
         maybe(speedup_ok, gpt2::parallel_efficiency_percent(prefill_speedup, key.tp)),
         maybe(speedup_ok, gpt2::parallel_efficiency_percent(decode_speedup, key.tp)),
         maybe(speedup_ok, gpt2::parallel_efficiency_percent(generation_speedup, key.tp)), comparison,
         correctness, "nearest_rank_ceil", "measured"});
  }
}

}  // namespace

int main(int argc, char** argv) {
  const char* usage =
      "usage: gpt2_benchmark --weights DIR --output FILE [--device cpu|cuda]\n"
      "         [--tp 1|2|4 | --tp-list 1,2,4] [--suite single|quick|full|extended]\n"
      "         [--batch-size N] [--prompt-length N] [--decode-steps N]\n"
      "         [--warmup N] [--iterations N] [--seed N]\n"
      "         [--summary FILE] [--memory-output FILE]\n"
      "         [--correctness-status unchecked|passed|failed] [--git-commit HASH]\n";
  try {
    const gpt2::BenchmarkConfig config = gpt2::parse_benchmark_args(argc, argv);
    if (config.help) {
      std::cout << usage;
      return 0;
    }
    const gpt2::Device device = config.device == "cuda" ? gpt2::Device::CUDA : gpt2::Device::CPU;
    if (device == gpt2::Device::CUDA && !gpt2::cuda_enabled_in_build()) {
      throw std::runtime_error("this binary was built without CUDA");
    }
    const std::string timestamp = utc_timestamp();
    const std::string hostname = hostname_of();
    std::ofstream raw(config.output);
    if (!raw) {
      throw std::runtime_error("could not open " + config.output);
    }
    raw << gpt2::benchmark_raw_header() << '\n';
    std::ofstream memory;
    if (!config.memory_output.empty()) {
      memory.open(config.memory_output);
      if (!memory) {
        throw std::runtime_error("could not open " + config.memory_output);
      }
      memory << gpt2::benchmark_memory_header() << '\n';
    }
    const std::vector<gpt2::Workload> workloads = gpt2::expand_workloads(config);
    std::vector<IterationRecord> records;
    int failures = 0;
    std::string revision;
    for (const gpt2::Workload& workload : workloads) {
      std::cout << "workload tp " << workload.tensor_parallel_size << " batch " << workload.batch_size
                << " prompt " << workload.prompt_length << " decode " << workload.decode_steps
                << " teacher_forced_decode\n";
      try {
        gpt2::validate_workload(workload, gpt2::ModelConfig::gpt2_small().max_seq_len,
                                gpt2::ModelConfig::gpt2_small().vocab_size);
        if (device == gpt2::Device::CUDA) {
          const int visible = visible_cuda_devices();
          if (visible < workload.tensor_parallel_size) {
            throw std::runtime_error("need " + std::to_string(workload.tensor_parallel_size) +
                                     " visible CUDA devices, found " + std::to_string(visible));
          }
        }
        if (device == gpt2::Device::CUDA && workload.tensor_parallel_size > 1 &&
            !gpt2::nccl_enabled_in_build()) {
          throw std::runtime_error("tensor-parallel CUDA requires GPT2_ENABLE_NCCL=ON");
        }
        std::vector<int> devices(static_cast<std::size_t>(workload.tensor_parallel_size));
        for (int rank = 0; rank < workload.tensor_parallel_size; ++rank) {
          devices[static_cast<std::size_t>(rank)] = device == gpt2::Device::CUDA ? rank : 0;
        }
        gpt2::ModelConfig model_config = gpt2::ModelConfig::gpt2_small();
        gpt2::InferenceEngine engine(model_config, workload.tensor_parallel_size, devices, device);
        const gpt2::LoadReport report = engine.load_weights(config.weights, device);
        revision = report.source_revision;
        const std::string gpu = gpu_name_of(engine);
        bool failed = false;
        for (int warm = 0; warm < workload.warmup; ++warm) {
          IterationRecord discarded = run_iteration(engine, workload, -1, model_config.num_layers,
                                                       model_config.vocab_size, 50256);
          if (discarded.status != "ok") {
            discarded.iteration = 0;
            discarded.error = "warmup failed: " + discarded.error;
            write_raw(raw, discarded, timestamp, hostname, gpu, revision, config.device,
                      config.correctness_status, config.git_commit);
            records.push_back(discarded);
            failed = true;
            break;
          }
        }
        if (failed) {
          ++failures;
          continue;
        }
        for (int iteration = 0; iteration < workload.iterations; ++iteration) {
          IterationRecord record =
              run_iteration(engine, workload, iteration, model_config.num_layers, model_config.vocab_size,
                            50256);
          write_raw(raw, record, timestamp, hostname, gpu, revision, config.device, config.correctness_status,
                    config.git_commit);
          records.push_back(record);
          if (iteration == 0 && memory && record.prefill_ok) {
            const int capacity = model_config.max_seq_len;
            const std::size_t theoretical =
                static_cast<std::size_t>(2) * static_cast<std::size_t>(model_config.num_layers) *
                static_cast<std::size_t>(model_config.local_num_heads(workload.tensor_parallel_size)) *
                static_cast<std::size_t>(capacity) * static_cast<std::size_t>(model_config.head_dim) *
                sizeof(float) * static_cast<std::size_t>(workload.batch_size);
            for (int rank = 0; rank < workload.tensor_parallel_size; ++rank) {
              const std::size_t weights = record.weight_bytes[static_cast<std::size_t>(rank)];
              const std::size_t cache = record.kv_cache_bytes[static_cast<std::size_t>(rank)];
              const std::size_t workspace = record.workspace_bytes[static_cast<std::size_t>(rank)];
              gpt2::write_csv_row(
                  memory, {timestamp, hostname, engine.device_name(rank), config.device,
                           std::to_string(workload.tensor_parallel_size), std::to_string(rank),
                           std::to_string(workload.batch_size), std::to_string(workload.prompt_length),
                           std::to_string(weights), std::to_string(cache), std::to_string(workspace),
                           std::to_string(weights + cache + workspace), std::to_string(theoretical),
                           std::to_string(capacity), "measured"});
            }
          }
          if (record.status != "ok") {
            failed = true;
            std::cout << "  iteration " << iteration << " error " << record.error << '\n';
            break;
          }
          std::cout << "  iteration " << iteration << " prefill_ms " << record.prefill_ms << " decode_latency_ms "
                    << record.decode_latency_ms << " generation_total_ms " << record.generation_total_ms
                    << " generated_tokens " << record.generated_tokens << " stop " << record.stop_reason
                    << " prefill_collectives " << record.prefill_collectives << '\n';
        }
        if (failed) {
          ++failures;
        }
      } catch (const std::exception& ex) {
        ++failures;
        IterationRecord record;
        record.workload = workload;
        record.status = "error";
        record.error = ex.what();
        write_raw(raw, record, timestamp, hostname, "", revision, config.device, config.correctness_status,
                  config.git_commit);
        records.push_back(record);
        std::cout << "  error " << ex.what() << '\n';
      }
    }
    if (!config.summary.empty()) {
      std::ofstream summary(config.summary);
      if (!summary) {
        throw std::runtime_error("could not open " + config.summary);
      }
      summary << gpt2::benchmark_summary_header() << '\n';
      write_summary(summary, records, config.device, config.correctness_status);
    }
    std::cout << "failed_workloads " << failures << '\n';
    std::cout << "correctness_status " << config.correctness_status << '\n';
    std::cout << "raw " << config.output << '\n';
    return failures == 0 ? 0 : 1;
  } catch (const std::exception& ex) {
    std::cerr << "gpt2_benchmark: " << ex.what() << '\n' << usage;
    return 2;
  }
}
