#include "gpt2/benchmark.hpp"

#include <cmath>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

int g_failures = 0;

#define CHECK(condition)                                                                 \
  do {                                                                                   \
    if (!(condition)) {                                                                  \
      std::cerr << "CHECK failed: " << #condition << " at " << __FILE__ << ":"         \
                << __LINE__ << '\n';                                                     \
      ++g_failures;                                                                      \
    }                                                                                    \
  } while (0)

bool near(double value, double expected) { return std::fabs(value - expected) <= 1e-9; }

void test_statistics() {
  const gpt2::SampleSummary summary = gpt2::summarize_samples({10.0, 30.0, 20.0, 40.0, 50.0});
  CHECK(summary.count == 5);
  CHECK(near(summary.minimum, 10.0));
  CHECK(near(summary.maximum, 50.0));
  CHECK(near(summary.median, 30.0));
  CHECK(near(summary.mean, 30.0));
  CHECK(summary.stddev_defined);
  CHECK(near(summary.p95, 50.0));
  const gpt2::SampleSummary even = gpt2::summarize_samples({1.0, 3.0});
  CHECK(near(even.median, 2.0));
  bool nonfinite = false;
  try {
    gpt2::summarize_samples({1.0, std::nan("")});
  } catch (const std::invalid_argument&) {
    nonfinite = true;
  }
  CHECK(nonfinite);
  const gpt2::SampleSummary one = gpt2::summarize_samples({4.0});
  CHECK(!one.stddev_defined);
  CHECK(near(one.p95, 4.0));
}

void test_rates_and_speedup() {
  CHECK(near(gpt2::prefill_tokens_per_second(2, 16, 1000.0), 32.0));
  CHECK(near(gpt2::decode_step_latency_ms(320.0, 32), 10.0));
  CHECK(near(gpt2::decode_tokens_per_second(2, 32, 1000.0), 64.0));
  CHECK(near(gpt2::generation_tokens_per_second(8, 2000.0), 4.0));
  const double speedup = gpt2::speedup_from_latency(100.0, 60.0);
  CHECK(near(speedup, 100.0 / 60.0));
  CHECK(near(gpt2::parallel_efficiency(speedup, 2), (100.0 / 60.0) / 2.0));
  CHECK(near(gpt2::parallel_efficiency_percent(speedup, 2), 100.0 * (100.0 / 60.0) / 2.0));
  bool bad = false;
  try {
    gpt2::speedup_from_latency(0.0, 60.0);
  } catch (const std::invalid_argument&) {
    bad = true;
  }
  CHECK(bad);
}

void test_tokens_and_workload() {
  const std::vector<std::int32_t> first = gpt2::deterministic_token_ids(2, 4, 7, 50257, 50256);
  const std::vector<std::int32_t> second = gpt2::deterministic_token_ids(2, 4, 7, 50257, 50256);
  CHECK(first == second);
  CHECK(first.size() == 8);
  for (std::int32_t token : first) {
    CHECK(token >= 0);
    CHECK(token < 50257);
    CHECK(token != 50256);
  }
  gpt2::Workload workload;
  workload.tensor_parallel_size = 2;
  workload.batch_size = 1;
  workload.prompt_length = 1024;
  workload.decode_steps = 1;
  workload.iterations = 1;
  bool overflow = false;
  try {
    gpt2::validate_workload(workload, 1024, 50257);
  } catch (const std::invalid_argument&) {
    overflow = true;
  }
  CHECK(overflow);
  workload.prompt_length = 16;
  workload.decode_steps = 4;
  gpt2::validate_workload(workload, 1024, 50257);
  workload.tensor_parallel_size = 3;
  bool bad_tp = false;
  try {
    gpt2::validate_workload(workload, 1024, 50257);
  } catch (const std::invalid_argument& ex) {
    bad_tp = std::string(ex.what()).find("got 3") != std::string::npos;
  }
  CHECK(bad_tp);
  workload.tensor_parallel_size = 1;
  workload.batch_size = 0;
  bool bad_batch = false;
  try {
    gpt2::validate_workload(workload, 1024, 50257);
  } catch (const std::invalid_argument&) {
    bad_batch = true;
  }
  CHECK(bad_batch);
  workload.batch_size = 1;
  workload.iterations = 0;
  bool bad_iterations = false;
  try {
    gpt2::validate_workload(workload, 1024, 50257);
  } catch (const std::invalid_argument&) {
    bad_iterations = true;
  }
  CHECK(bad_iterations);
}

void test_csv_and_args() {
  std::ostringstream stream;
  gpt2::write_csv_row(stream, {"a", "b,c", "", "4.5"});
  CHECK(stream.str() == "a,\"b,c\",,4.5\n");
  CHECK(gpt2::format_measurement(false, 0.0).empty());
  bool missing = false;
  try {
    gpt2::format_measurement(true, std::numeric_limits<double>::infinity());
  } catch (const std::invalid_argument&) {
    missing = true;
  }
  CHECK(missing);

  const char* argv[] = {"gpt2_benchmark", "--weights", "weights/gpt2", "--output", "out.csv",
                        "--tp",          "3",          "--batch-size", "0",         "--iterations", "0"};
  bool rejected = false;
  try {
    gpt2::parse_benchmark_args(11, const_cast<char**>(argv));
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  CHECK(rejected);

  const char* good[] = {"gpt2_benchmark", "--weights", "weights/gpt2", "--output", "out.csv",
                        "--suite",        "quick",     "--tp-list",    "1,2,4"};
  const gpt2::BenchmarkConfig config = gpt2::parse_benchmark_args(9, const_cast<char**>(good));
  CHECK(config.tp_list.size() == 3);
  CHECK(config.workload.prompt_length == 16);
  CHECK(config.workload.decode_steps == 4);
  CHECK(config.workload.warmup == 1);
  CHECK(config.workload.iterations == 2);
  const std::vector<gpt2::Workload> workloads = gpt2::expand_workloads(config);
  CHECK(workloads.size() == 3);
  CHECK(workloads[2].tensor_parallel_size == 4);
}

}  // namespace

int main() {
  try {
    test_statistics();
    test_rates_and_speedup();
    test_tokens_and_workload();
    test_csv_and_args();
  } catch (const std::exception& ex) {
    std::cerr << "benchmark test aborted: " << ex.what() << '\n';
    return 1;
  }
  if (g_failures != 0) {
    std::cerr << g_failures << " benchmark checks failed\n";
    return 1;
  }
  std::cout << "gpt2_test_benchmark passed\n";
  return 0;
}
