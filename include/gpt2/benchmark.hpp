#pragma once

#include <cstdint>
#include <iosfwd>
#include <string>
#include <vector>

namespace gpt2 {

// Nearest-rank P95: sort ascending, index = ceil(0.95 * n) - 1.
// With a handful of repetitions this is descriptive, not a tail-latency estimate.
// Standard deviation is the sample statistic (divisor n - 1) and is undefined for n < 2.
struct SampleSummary {
  int count = 0;
  double mean = 0.0;
  double median = 0.0;
  double minimum = 0.0;
  double maximum = 0.0;
  double stddev = 0.0;
  bool stddev_defined = false;
  double p95 = 0.0;
};

struct Workload {
  int tensor_parallel_size = 1;
  int batch_size = 1;
  int prompt_length = 1;
  int decode_steps = 1;
  int warmup = 0;
  int iterations = 1;
  std::uint64_t seed = 1;
};

struct BenchmarkConfig {
  std::string weights;
  std::string device = "cpu";
  std::string suite = "single";
  std::vector<int> tp_list;
  Workload workload;
  std::string output;
  std::string summary;
  std::string memory_output;
  std::string correctness_status = "unchecked";
  std::string git_commit;
  bool help = false;
};

SampleSummary summarize_samples(const std::vector<double>& samples);

double prefill_tokens_per_second(int batch_size, int prompt_length, double prefill_ms);
double decode_step_latency_ms(double decode_total_ms, int decode_steps);
double decode_tokens_per_second(int batch_size, int decode_steps, double decode_total_ms);
double generation_tokens_per_second(int generated_tokens, double generation_total_ms);
double speedup_from_latency(double baseline_ms, double measured_ms);
double parallel_efficiency(double speedup, int device_count);
double parallel_efficiency_percent(double speedup, int device_count);

// Token ids in [0, vocab_size), never equal to eos_token_id. Same seed and shape
// produce the same ids on every tensor-parallel size.
std::vector<std::int32_t> deterministic_token_ids(int batch_size, int length, std::uint64_t seed,
                                                  int vocab_size, int eos_token_id);

void validate_workload(const Workload& workload, int max_seq_len, int vocab_size);

std::string csv_escape(const std::string& field);
std::string format_measurement(bool present, double value);
void write_csv_row(std::ostream& output, const std::vector<std::string>& fields);

BenchmarkConfig parse_benchmark_args(int argc, char** argv);
std::vector<Workload> expand_workloads(const BenchmarkConfig& config);

const char* benchmark_raw_header();
const char* benchmark_summary_header();
const char* benchmark_memory_header();

}  // namespace gpt2
