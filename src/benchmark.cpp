#include "gpt2/benchmark.hpp"

#include "gpt2/config.hpp"

#include <algorithm>
#include <cmath>
#include <ostream>
#include <sstream>
#include <stdexcept>

namespace gpt2 {
namespace {

void require_positive(int value, const char* name) {
  if (value <= 0) {
    throw std::invalid_argument(std::string(name) + " must be positive");
  }
}

void require_finite_positive(double value, const char* name) {
  if (!std::isfinite(value) || !(value > 0.0)) {
    throw std::invalid_argument(std::string(name) + " must be finite and > 0");
  }
}

std::string require_value(int& index, int argc, char** argv, const std::string& flag) {
  if (index + 1 >= argc) {
    throw std::invalid_argument("missing value for " + flag);
  }
  ++index;
  return argv[index];
}

}  // namespace

SampleSummary summarize_samples(const std::vector<double>& samples) {
  if (samples.empty()) {
    throw std::invalid_argument("sample list is empty");
  }
  std::vector<double> ordered = samples;
  for (double value : ordered) {
    if (!std::isfinite(value)) {
      throw std::invalid_argument("sample is not finite");
    }
  }
  std::sort(ordered.begin(), ordered.end());
  SampleSummary summary;
  summary.count = static_cast<int>(ordered.size());
  summary.minimum = ordered.front();
  summary.maximum = ordered.back();
  double total = 0.0;
  for (double value : ordered) {
    total += value;
  }
  summary.mean = total / static_cast<double>(summary.count);
  if (summary.count % 2 == 1) {
    summary.median = ordered[static_cast<std::size_t>(summary.count / 2)];
  } else {
    const std::size_t upper = static_cast<std::size_t>(summary.count / 2);
    summary.median = 0.5 * (ordered[upper - 1] + ordered[upper]);
  }
  const int rank = static_cast<int>(std::ceil(0.95 * static_cast<double>(summary.count)));
  const int index = std::max(0, rank - 1);
  summary.p95 = ordered[static_cast<std::size_t>(index)];
  if (summary.count >= 2) {
    double square = 0.0;
    for (double value : ordered) {
      const double delta = value - summary.mean;
      square += delta * delta;
    }
    summary.stddev = std::sqrt(square / static_cast<double>(summary.count - 1));
    summary.stddev_defined = true;
  }
  return summary;
}

double prefill_tokens_per_second(int batch_size, int prompt_length, double prefill_ms) {
  require_positive(batch_size, "batch_size");
  require_positive(prompt_length, "prompt_length");
  require_finite_positive(prefill_ms, "prefill_ms");
  return (static_cast<double>(batch_size) * static_cast<double>(prompt_length)) / (prefill_ms / 1000.0);
}

double decode_step_latency_ms(double decode_total_ms, int decode_steps) {
  require_positive(decode_steps, "decode_steps");
  require_finite_positive(decode_total_ms, "decode_total_ms");
  return decode_total_ms / static_cast<double>(decode_steps);
}

double decode_tokens_per_second(int batch_size, int decode_steps, double decode_total_ms) {
  require_positive(batch_size, "batch_size");
  require_positive(decode_steps, "decode_steps");
  require_finite_positive(decode_total_ms, "decode_total_ms");
  return (static_cast<double>(batch_size) * static_cast<double>(decode_steps)) / (decode_total_ms / 1000.0);
}

double generation_tokens_per_second(int generated_tokens, double generation_total_ms) {
  require_positive(generated_tokens, "generated_tokens");
  require_finite_positive(generation_total_ms, "generation_total_ms");
  return static_cast<double>(generated_tokens) / (generation_total_ms / 1000.0);
}

double speedup_from_latency(double baseline_ms, double measured_ms) {
  require_finite_positive(baseline_ms, "baseline_ms");
  require_finite_positive(measured_ms, "measured_ms");
  return baseline_ms / measured_ms;
}

double parallel_efficiency(double speedup, int device_count) {
  if (!std::isfinite(speedup)) {
    throw std::invalid_argument("speedup is not finite");
  }
  if (device_count < 1) {
    throw std::invalid_argument("device_count must be >= 1");
  }
  return speedup / static_cast<double>(device_count);
}

double parallel_efficiency_percent(double speedup, int device_count) {
  return 100.0 * parallel_efficiency(speedup, device_count);
}

std::vector<std::int32_t> deterministic_token_ids(int batch_size, int length, std::uint64_t seed,
                                                  int vocab_size, int eos_token_id) {
  require_positive(batch_size, "batch_size");
  require_positive(length, "length");
  if (vocab_size <= 1) {
    throw std::invalid_argument("vocab_size must be > 1");
  }
  if (eos_token_id < 0 || eos_token_id >= vocab_size) {
    throw std::invalid_argument("eos token id is outside the vocabulary");
  }
  const std::uint64_t span = static_cast<std::uint64_t>(vocab_size - 1);
  std::vector<std::int32_t> ids(static_cast<std::size_t>(batch_size * length));
  for (int row = 0; row < batch_size; ++row) {
    for (int column = 0; column < length; ++column) {
      std::uint64_t mixed = seed * 10007ull + static_cast<std::uint64_t>(row) * 97ull +
                            static_cast<std::uint64_t>(column) * 13ull + 1ull;
      std::int32_t token = static_cast<std::int32_t>(mixed % span);
      if (token >= eos_token_id) {
        ++token;
      }
      ids[static_cast<std::size_t>(row * length + column)] = token;
    }
  }
  return ids;
}

void validate_workload(const Workload& workload, int max_seq_len, int vocab_size) {
  require_supported_tensor_parallel_size(workload.tensor_parallel_size);
  require_positive(workload.batch_size, "batch_size");
  require_positive(workload.prompt_length, "prompt_length");
  require_positive(workload.decode_steps, "decode_steps");
  if (workload.warmup < 0) {
    throw std::invalid_argument("warmup must be >= 0");
  }
  require_positive(workload.iterations, "iterations");
  if (vocab_size <= 1) {
    throw std::invalid_argument("vocab_size must be > 1");
  }
  if (workload.prompt_length > max_seq_len ||
      workload.decode_steps > max_seq_len - workload.prompt_length) {
    throw std::invalid_argument("prompt plus decode steps exceeds max_seq_len");
  }
}

std::string csv_escape(const std::string& field) {
  if (field.find_first_of(",\"\n\r") == std::string::npos) {
    return field;
  }
  std::string escaped = "\"";
  for (char character : field) {
    if (character == '"') {
      escaped += "\"\"";
    } else {
      escaped += character;
    }
  }
  escaped += '"';
  return escaped;
}

std::string format_measurement(bool present, double value) {
  if (!present) {
    return "";
  }
  if (!std::isfinite(value)) {
    throw std::invalid_argument("measurement is not finite");
  }
  std::ostringstream stream;
  stream.setf(std::ios::fmtflags(0), std::ios::floatfield);
  stream.precision(17);
  stream << value;
  return stream.str();
}

void write_csv_row(std::ostream& output, const std::vector<std::string>& fields) {
  for (std::size_t index = 0; index < fields.size(); ++index) {
    if (index != 0) {
      output << ',';
    }
    output << csv_escape(fields[index]);
  }
  output << '\n';
}

const char* benchmark_raw_header() {
  return "run_id,timestamp,hostname,gpu_name,model_revision,device,tp_size,batch_size,"
         "prompt_length,decode_steps,iteration,seed,prefill_ms,prefill_tokens_per_sec,"
         "decode_total_ms,decode_latency_ms,decode_tokens_per_sec,generation_total_ms,"
         "generated_tokens,generation_tokens_per_sec,stop_reason,collective_count,"
         "decode_collective_count,generation_collective_count,correctness_status,status,"
         "error_message,git_commit,dataset";
}

const char* benchmark_summary_header() {
  return "run_id,device,tp_size,batch_size,prompt_length,decode_steps,sample_count,"
         "prefill_ms_median,prefill_tokens_per_sec_median,decode_latency_ms_median,"
         "decode_tokens_per_sec_median,generation_total_ms_median,generation_tokens_per_sec_median,"
         "generated_tokens,stop_reason,prefill_speedup,decode_speedup,generation_speedup,"
         "prefill_efficiency_percent,decode_efficiency_percent,generation_efficiency_percent,"
         "comparison,correctness_status,percentile_method,dataset";
}

const char* benchmark_memory_header() {
  return "timestamp,hostname,gpu_name,device,tp_size,rank,batch_size,prompt_length,"
         "weight_bytes,kv_cache_bytes,workspace_bytes,tracked_bytes,theoretical_kv_bytes,"
         "cache_capacity,dataset";
}

BenchmarkConfig parse_benchmark_args(int argc, char** argv) {
  BenchmarkConfig config;
  bool saw_batch = false;
  bool saw_prompt = false;
  bool saw_decode = false;
  bool saw_warmup = false;
  bool saw_iterations = false;
  bool saw_tp = false;
  for (int index = 1; index < argc; ++index) {
    const std::string argument = argv[index];
    if (argument == "--help") {
      config.help = true;
      return config;
    } else if (argument == "--weights") {
      config.weights = require_value(index, argc, argv, argument);
    } else if (argument == "--device") {
      config.device = require_value(index, argc, argv, argument);
    } else if (argument == "--tp") {
      config.tp_list.push_back(std::stoi(require_value(index, argc, argv, argument)));
      saw_tp = true;
    } else if (argument == "--tp-list") {
      std::stringstream list(require_value(index, argc, argv, argument));
      std::string item;
      while (std::getline(list, item, ',')) {
        if (!item.empty()) {
          config.tp_list.push_back(std::stoi(item));
        }
      }
      saw_tp = true;
    } else if (argument == "--suite") {
      config.suite = require_value(index, argc, argv, argument);
    } else if (argument == "--batch-size") {
      config.workload.batch_size = std::stoi(require_value(index, argc, argv, argument));
      saw_batch = true;
    } else if (argument == "--prompt-length") {
      config.workload.prompt_length = std::stoi(require_value(index, argc, argv, argument));
      saw_prompt = true;
    } else if (argument == "--decode-steps") {
      config.workload.decode_steps = std::stoi(require_value(index, argc, argv, argument));
      saw_decode = true;
    } else if (argument == "--warmup") {
      config.workload.warmup = std::stoi(require_value(index, argc, argv, argument));
      saw_warmup = true;
    } else if (argument == "--iterations") {
      config.workload.iterations = std::stoi(require_value(index, argc, argv, argument));
      saw_iterations = true;
    } else if (argument == "--seed") {
      config.workload.seed = static_cast<std::uint64_t>(std::stoull(require_value(index, argc, argv, argument)));
    } else if (argument == "--output") {
      config.output = require_value(index, argc, argv, argument);
    } else if (argument == "--summary") {
      config.summary = require_value(index, argc, argv, argument);
    } else if (argument == "--memory-output") {
      config.memory_output = require_value(index, argc, argv, argument);
    } else if (argument == "--correctness-status") {
      config.correctness_status = require_value(index, argc, argv, argument);
    } else if (argument == "--git-commit") {
      config.git_commit = require_value(index, argc, argv, argument);
    } else {
      throw std::invalid_argument("unknown argument " + argument);
    }
  }
  if (config.help) {
    return config;
  }
  if (config.suite != "single" && config.suite != "quick" && config.suite != "full" &&
      config.suite != "extended") {
    throw std::invalid_argument("suite must be single, quick, full, or extended");
  }
  if (config.device != "cpu" && config.device != "cuda") {
    throw std::invalid_argument("device must be cpu or cuda");
  }
  if (config.correctness_status != "unchecked" && config.correctness_status != "passed" &&
      config.correctness_status != "failed") {
    throw std::invalid_argument("correctness-status must be unchecked, passed, or failed");
  }
  if (config.weights.empty() || config.output.empty()) {
    throw std::invalid_argument("weights and output are required");
  }
  if (!saw_tp) {
    config.tp_list.push_back(1);
  }
  for (int tp : config.tp_list) {
    require_supported_tensor_parallel_size(tp);
  }
  if (config.suite == "quick") {
    if (!saw_batch) {
      config.workload.batch_size = 1;
    }
    if (!saw_prompt) {
      config.workload.prompt_length = 16;
    }
    if (!saw_decode) {
      config.workload.decode_steps = 4;
    }
    if (!saw_warmup) {
      config.workload.warmup = 1;
    }
    if (!saw_iterations) {
      config.workload.iterations = 2;
    }
  } else if (config.suite == "full" || config.suite == "extended") {
    if (!saw_warmup) {
      config.workload.warmup = 2;
    }
    if (!saw_iterations) {
      config.workload.iterations = 5;
    }
  } else {
    if (!saw_batch) {
      config.workload.batch_size = 1;
    }
    if (!saw_prompt) {
      config.workload.prompt_length = 16;
    }
    if (!saw_decode) {
      config.workload.decode_steps = 4;
    }
    if (!saw_warmup) {
      config.workload.warmup = 1;
    }
    if (!saw_iterations) {
      config.workload.iterations = 1;
    }
  }
  require_positive(config.workload.batch_size, "batch_size");
  require_positive(config.workload.prompt_length, "prompt_length");
  require_positive(config.workload.decode_steps, "decode_steps");
  if (config.workload.warmup < 0) {
    throw std::invalid_argument("warmup must be >= 0");
  }
  require_positive(config.workload.iterations, "iterations");
  return config;
}

std::vector<Workload> expand_workloads(const BenchmarkConfig& config) {
  std::vector<Workload> workloads;
  const auto add = [&](int tp, int batch, int prompt, int steps) {
    Workload workload = config.workload;
    workload.tensor_parallel_size = tp;
    workload.batch_size = batch;
    workload.prompt_length = prompt;
    workload.decode_steps = steps;
    workload.seed = config.workload.seed;
    workloads.push_back(workload);
  };
  if (config.suite == "single" || config.suite == "quick") {
    for (int tp : config.tp_list) {
      add(tp, config.workload.batch_size, config.workload.prompt_length, config.workload.decode_steps);
    }
    return workloads;
  }
  const int batches[] = {1, 2, 4};
  const int prompts[] = {16, 64, 256};
  for (int tp : config.tp_list) {
    for (int batch : batches) {
      for (int prompt : prompts) {
        add(tp, batch, prompt, 32);
      }
    }
    if (config.suite == "extended") {
      add(tp, 8, 64, 32);
      add(tp, 1, 512, 32);
      add(tp, 1, 64, 64);
    }
  }
  return workloads;
}

}  // namespace gpt2
