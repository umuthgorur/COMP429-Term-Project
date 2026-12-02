#include "gpt2/ops.hpp"
#include "gpt2/tensor.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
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

struct ErrorStats {
  double max_abs = 0.0;
  double max_rel = 0.0;
};

void observe(ErrorStats& stats, float got, float expected) {
  CHECK(std::isfinite(got));
  const double absolute = std::fabs(static_cast<double>(got) - static_cast<double>(expected));
  const double relative = absolute / std::max(1e-12, std::fabs(static_cast<double>(expected)));
  stats.max_abs = std::max(stats.max_abs, absolute);
  stats.max_rel = std::max(stats.max_rel, relative);
}

void report(const std::string& name, const ErrorStats& stats, double atol, double rtol) {
  std::cout << name << " max_abs " << stats.max_abs << " max_rel " << stats.max_rel << '\n';
  CHECK(stats.max_abs <= atol + rtol * std::max(1.0, stats.max_rel));
  CHECK(stats.max_abs <= atol || stats.max_rel <= rtol);
}

float det_float(int index) {
  std::uint32_t value = static_cast<std::uint32_t>(index + 1) * 0x9E3779B1u;
  value ^= value >> 16;
  value *= 0x7FEB352Du;
  value ^= value >> 15;
  return (static_cast<float>(value) / 4294967296.f) * 4.f - 2.f;
}

class Stream {
 public:
  Stream() {
    if (cudaStreamCreate(&stream_) != cudaSuccess) {
      throw std::runtime_error("cudaStreamCreate failed");
    }
  }
  ~Stream() { cudaStreamDestroy(stream_); }
  Stream(const Stream&) = delete;
  Stream& operator=(const Stream&) = delete;
  cudaStream_t get() const { return stream_; }

 private:
  cudaStream_t stream_ = nullptr;
};

template <typename T>
std::vector<T> device_result(const gpt2::Tensor& tensor) {
  std::vector<T> host(static_cast<std::size_t>(tensor.numel()));
  tensor.copy_to_host(host.data(), host.size() * sizeof(T));
  return host;
}

void test_embedding(cudaStream_t stream) {
  const int batch = 2;
  const int seq = 5;
  const int hidden = 768;
  const int vocab = 50;
  const int positions = 16;
  std::vector<std::int32_t> tokens(static_cast<std::size_t>(batch * seq));
  std::vector<float> wte(static_cast<std::size_t>(vocab * hidden));
  std::vector<float> wpe(static_cast<std::size_t>(positions * hidden));
  for (std::size_t i = 0; i < tokens.size(); ++i) {
    tokens[i] = static_cast<std::int32_t>(i % 7);
  }
  tokens[0] = 99;
  for (std::size_t i = 0; i < wte.size(); ++i) {
    wte[i] = det_float(static_cast<int>(i % 1000));
  }
  for (std::size_t i = 0; i < wpe.size(); ++i) {
    wpe[i] = det_float(static_cast<int>(i % 1000 + 3));
  }
  std::vector<float> cpu(static_cast<std::size_t>(batch * seq * hidden));
  gpt2::embedding(tokens.data(), nullptr, 10, wte.data(), wpe.data(), cpu.data(), batch, seq,
                  hidden, vocab, positions, gpt2::Device::CPU);
  gpt2::Tensor token_tensor(gpt2::Shape{batch, seq}, gpt2::DType::INT32, gpt2::Device::CUDA);
  gpt2::Tensor wte_tensor(gpt2::Shape{vocab, hidden}, gpt2::DType::FP32, gpt2::Device::CUDA);
  gpt2::Tensor wpe_tensor(gpt2::Shape{positions, hidden}, gpt2::DType::FP32, gpt2::Device::CUDA);
  gpt2::Tensor out_tensor(gpt2::Shape{batch, seq, hidden}, gpt2::DType::FP32, gpt2::Device::CUDA);
  token_tensor.copy_from_host(tokens.data(), tokens.size() * sizeof(std::int32_t));
  wte_tensor.copy_from_host(wte.data(), wte.size() * sizeof(float));
  wpe_tensor.copy_from_host(wpe.data(), wpe.size() * sizeof(float));
  gpt2::embedding(static_cast<const std::int32_t*>(token_tensor.data()), nullptr, 10,
                  static_cast<const float*>(wte_tensor.data()),
                  static_cast<const float*>(wpe_tensor.data()),
                  static_cast<float*>(out_tensor.data()), batch, seq, hidden, vocab, positions,
                  gpt2::Device::CUDA, stream);
  if (cudaStreamSynchronize(stream) != cudaSuccess) {
    throw std::runtime_error("embedding stream synchronize failed");
  }
  const std::vector<float> gpu = device_result<float>(out_tensor);
  ErrorStats stats;
  for (std::size_t i = 0; i < gpu.size(); ++i) {
    observe(stats, gpu[i], cpu[i]);
  }
  report("cuda_embedding", stats, 0.0, 0.0);
  // Token 99 is outside vocab 50. Position 10 is inside max_positions 16.
  // Either invalid id zeros the whole row, so the position vector is not added.
  for (int h = 0; h < hidden; ++h) {
    CHECK(gpu[static_cast<std::size_t>(h)] == 0.f);
    CHECK(cpu[static_cast<std::size_t>(h)] == 0.f);
  }
  const int neighbor = hidden;
  const float neighbor_expected = wte[static_cast<std::size_t>(1 * hidden)] +
                                  wpe[static_cast<std::size_t>(11 * hidden)];
  CHECK(neighbor_expected != 0.f);
  CHECK(gpu[static_cast<std::size_t>(neighbor)] == neighbor_expected);
  CHECK(cpu[static_cast<std::size_t>(neighbor)] == neighbor_expected);
}

void test_embedding_invalid_ids(cudaStream_t stream) {
  const int batch = 2;
  const int seq = 3;
  const int hidden = 2;
  const int vocab = 3;
  const int positions = 3;
  const std::int32_t tokens[] = {0, -1, 1, 3, 1, 0};
  const std::int32_t position_ids[] = {1, 0, -5, 2, 3, 0};
  const float wte[] = {1.f, 2.f, 3.f, 4.f, 5.f, 6.f};
  const float wpe[] = {0.25f, -0.5f, 1.f, 0.f, -2.f, 3.f};
  const float expected_valid[] = {2.f, 2.f, 1.25f, 1.5f};
  std::vector<float> cpu(static_cast<std::size_t>(batch * seq * hidden), 8.f);
  gpt2::embedding(tokens, position_ids, 0, wte, wpe, cpu.data(), batch, seq, hidden, vocab,
                  positions, gpt2::Device::CPU);
  gpt2::Tensor token_tensor(gpt2::Shape{batch, seq}, gpt2::DType::INT32, gpt2::Device::CUDA);
  gpt2::Tensor position_tensor(gpt2::Shape{batch, seq}, gpt2::DType::INT32, gpt2::Device::CUDA);
  gpt2::Tensor wte_tensor(gpt2::Shape{vocab, hidden}, gpt2::DType::FP32, gpt2::Device::CUDA);
  gpt2::Tensor wpe_tensor(gpt2::Shape{positions, hidden}, gpt2::DType::FP32, gpt2::Device::CUDA);
  gpt2::Tensor out_tensor(gpt2::Shape{batch, seq, hidden}, gpt2::DType::FP32, gpt2::Device::CUDA);
  token_tensor.copy_from_host(tokens, sizeof(tokens));
  position_tensor.copy_from_host(position_ids, sizeof(position_ids));
  wte_tensor.copy_from_host(wte, sizeof(wte));
  wpe_tensor.copy_from_host(wpe, sizeof(wpe));
  gpt2::embedding(static_cast<const std::int32_t*>(token_tensor.data()),
                  static_cast<const std::int32_t*>(position_tensor.data()), 0,
                  static_cast<const float*>(wte_tensor.data()),
                  static_cast<const float*>(wpe_tensor.data()),
                  static_cast<float*>(out_tensor.data()), batch, seq, hidden, vocab, positions,
                  gpt2::Device::CUDA, stream);
  if (cudaStreamSynchronize(stream) != cudaSuccess) {
    throw std::runtime_error("embedding invalid-id stream synchronize failed");
  }
  const std::vector<float> gpu = device_result<float>(out_tensor);
  const int zero_rows[] = {1, 2, 3, 4};
  for (int row : zero_rows) {
    for (int h = 0; h < hidden; ++h) {
      const std::size_t index = static_cast<std::size_t>(row * hidden + h);
      CHECK(cpu[index] == 0.f);
      CHECK(gpu[index] == 0.f);
    }
  }
  CHECK(gpu[0] == expected_valid[0]);
  CHECK(gpu[1] == expected_valid[1]);
  CHECK(gpu[10] == expected_valid[2]);
  CHECK(gpu[11] == expected_valid[3]);
  CHECK(cpu[0] == expected_valid[0]);
  CHECK(cpu[11] == expected_valid[3]);

  const std::int32_t offset_tokens[] = {1, 0};
  std::vector<float> offset_cpu(4, 7.f);
  gpt2::embedding(offset_tokens, nullptr, 2, wte, wpe, offset_cpu.data(), 1, 2, hidden, vocab,
                  positions, gpt2::Device::CPU);
  gpt2::Tensor offset_token_tensor(gpt2::Shape{1, 2}, gpt2::DType::INT32, gpt2::Device::CUDA);
  gpt2::Tensor offset_out(gpt2::Shape{1, 2, hidden}, gpt2::DType::FP32, gpt2::Device::CUDA);
  offset_token_tensor.copy_from_host(offset_tokens, sizeof(offset_tokens));
  gpt2::embedding(static_cast<const std::int32_t*>(offset_token_tensor.data()), nullptr, 2,
                  static_cast<const float*>(wte_tensor.data()),
                  static_cast<const float*>(wpe_tensor.data()),
                  static_cast<float*>(offset_out.data()), 1, 2, hidden, vocab, positions,
                  gpt2::Device::CUDA, stream);
  if (cudaStreamSynchronize(stream) != cudaSuccess) {
    throw std::runtime_error("embedding offset stream synchronize failed");
  }
  const std::vector<float> offset_gpu = device_result<float>(offset_out);
  CHECK(offset_gpu[0] == 1.f);
  CHECK(offset_gpu[1] == 7.f);
  CHECK(offset_gpu[2] == 0.f);
  CHECK(offset_gpu[3] == 0.f);
  CHECK(offset_cpu[0] == 1.f);
  CHECK(offset_cpu[2] == 0.f);
}

void test_numeric(cudaStream_t stream, gpt2::CublasHandle& handle) {
  const int rows = 4;
  const int hidden = 768;
  std::vector<float> input(static_cast<std::size_t>(rows * hidden));
  std::vector<float> gamma(static_cast<std::size_t>(hidden));
  std::vector<float> beta(static_cast<std::size_t>(hidden));
  for (std::size_t i = 0; i < input.size(); ++i) {
    input[i] = det_float(static_cast<int>(i % 5000)) * 10.f;
  }
  for (int i = 0; i < hidden; ++i) {
    gamma[static_cast<std::size_t>(i)] = 0.25f * static_cast<float>(1 + (i % 5));
    beta[static_cast<std::size_t>(i)] = det_float(i);
  }
  std::vector<float> cpu(input.size());
  gpt2::layer_norm(input.data(), gamma.data(), beta.data(), cpu.data(), rows, hidden, 1e-5f,
                   gpt2::Device::CPU);
  gpt2::Tensor in_tensor(gpt2::Shape{rows, hidden}, gpt2::DType::FP32, gpt2::Device::CUDA);
  gpt2::Tensor gamma_tensor(gpt2::Shape{hidden}, gpt2::DType::FP32, gpt2::Device::CUDA);
  gpt2::Tensor beta_tensor(gpt2::Shape{hidden}, gpt2::DType::FP32, gpt2::Device::CUDA);
  gpt2::Tensor out_tensor(gpt2::Shape{rows, hidden}, gpt2::DType::FP32, gpt2::Device::CUDA);
  in_tensor.copy_from_host(input.data(), input.size() * sizeof(float));
  gamma_tensor.copy_from_host(gamma.data(), gamma.size() * sizeof(float));
  beta_tensor.copy_from_host(beta.data(), beta.size() * sizeof(float));
  gpt2::layer_norm(static_cast<const float*>(in_tensor.data()),
                   static_cast<const float*>(gamma_tensor.data()),
                   static_cast<const float*>(beta_tensor.data()),
                   static_cast<float*>(out_tensor.data()), rows, hidden, 1e-5f, gpt2::Device::CUDA,
                   stream);
  if (cudaStreamSynchronize(stream) != cudaSuccess) {
    throw std::runtime_error("layer norm synchronize failed");
  }
  const std::vector<float> gpu = device_result<float>(out_tensor);
  ErrorStats stats;
  for (std::size_t i = 0; i < gpu.size(); ++i) {
    observe(stats, gpu[i], cpu[i]);
  }
  report("cuda_layernorm_768", stats, 1e-5, 1e-5);

  const int widths[] = {31, 32, 33, 127, 128, 129, 768, 1024, 50257};
  for (int width : widths) {
    std::vector<float> logits(static_cast<std::size_t>(width));
    for (int i = 0; i < width; ++i) {
      logits[static_cast<std::size_t>(i)] = det_float(width + i);
    }
    logits[0] = 40.f;
    std::vector<float> cpu_probs(logits.size());
    gpt2::softmax(logits.data(), cpu_probs.data(), 1, width, gpt2::Device::CPU);
    gpt2::Tensor logits_tensor(gpt2::Shape{width}, gpt2::DType::FP32, gpt2::Device::CUDA);
    gpt2::Tensor probs_tensor(gpt2::Shape{width}, gpt2::DType::FP32, gpt2::Device::CUDA);
    logits_tensor.copy_from_host(logits.data(), logits.size() * sizeof(float));
    gpt2::softmax(static_cast<const float*>(logits_tensor.data()),
                  static_cast<float*>(probs_tensor.data()), 1, width, gpt2::Device::CUDA, stream);
    if (cudaStreamSynchronize(stream) != cudaSuccess) {
      throw std::runtime_error("softmax synchronize failed");
    }
    const std::vector<float> gpu_probs = device_result<float>(probs_tensor);
    ErrorStats prob_stats;
    double total = 0.0;
    for (int i = 0; i < width; ++i) {
      observe(prob_stats, gpu_probs[static_cast<std::size_t>(i)],
              cpu_probs[static_cast<std::size_t>(i)]);
      total += gpu_probs[static_cast<std::size_t>(i)];
    }
    CHECK(std::fabs(total - 1.0) <= (width >= 1024 ? 1e-4 : 1e-5));
    report("cuda_softmax_" + std::to_string(width), prob_stats, 1e-5, 1e-5);
  }

  const int batch = 2;
  const int heads = 3;
  const int query = 1;
  const int key = 8;
  std::vector<float> scores(static_cast<std::size_t>(batch * heads * query * key));
  for (std::size_t i = 0; i < scores.size(); ++i) {
    scores[i] = det_float(static_cast<int>(i));
  }
  std::vector<float> cpu_causal(scores.size());
  const float scale = gpt2::attention_scale(64);
  gpt2::causal_softmax(scores.data(), cpu_causal.data(), batch, heads, query, key, 10, 0, scale,
                       gpt2::Device::CPU);
  gpt2::Tensor score_tensor(gpt2::Shape{batch, heads, query, key}, gpt2::DType::FP32,
                            gpt2::Device::CUDA);
  gpt2::Tensor causal_tensor(gpt2::Shape{batch, heads, query, key}, gpt2::DType::FP32,
                             gpt2::Device::CUDA);
  score_tensor.copy_from_host(scores.data(), scores.size() * sizeof(float));
  gpt2::causal_softmax(static_cast<const float*>(score_tensor.data()),
                       static_cast<float*>(causal_tensor.data()), batch, heads, query, key, 10, 0,
                       scale, gpt2::Device::CUDA, stream);
  if (cudaStreamSynchronize(stream) != cudaSuccess) {
    throw std::runtime_error("causal synchronize failed");
  }
  const std::vector<float> gpu_causal = device_result<float>(causal_tensor);
  ErrorStats causal_stats;
  for (std::size_t i = 0; i < gpu_causal.size(); ++i) {
    observe(causal_stats, gpu_causal[i], cpu_causal[i]);
    CHECK(gpu_causal[i] > 0.f);
  }
  report("cuda_causal_decode", causal_stats, 1e-5, 1e-5);

  std::vector<float> gelu_in(3072);
  for (std::size_t i = 0; i < gelu_in.size(); ++i) {
    gelu_in[i] = det_float(static_cast<int>(i % 2000));
  }
  std::vector<float> gelu_cpu(gelu_in.size());
  gpt2::gelu(gelu_in.data(), gelu_cpu.data(), static_cast<std::int64_t>(gelu_in.size()),
             gpt2::Device::CPU);
  gpt2::Tensor gelu_tensor(gpt2::Shape{3072}, gpt2::DType::FP32, gpt2::Device::CUDA);
  gelu_tensor.copy_from_host(gelu_in.data(), gelu_in.size() * sizeof(float));
  gpt2::gelu(static_cast<const float*>(gelu_tensor.data()), static_cast<float*>(gelu_tensor.data()),
             3072, gpt2::Device::CUDA, stream);
  if (cudaStreamSynchronize(stream) != cudaSuccess) {
    throw std::runtime_error("gelu synchronize failed");
  }
  const std::vector<float> gelu_gpu = device_result<float>(gelu_tensor);
  ErrorStats gelu_stats;
  for (std::size_t i = 0; i < gelu_gpu.size(); ++i) {
    observe(gelu_stats, gelu_gpu[i], gelu_cpu[i]);
  }
  report("cuda_gelu_3072", gelu_stats, 1e-6, 1e-6);

  const int tokens = 2;
  const int in_features = 768;
  const int out_features = 3072;
  std::vector<float> x(static_cast<std::size_t>(tokens * in_features));
  std::vector<float> weight(static_cast<std::size_t>(out_features * in_features));
  for (std::size_t i = 0; i < x.size(); ++i) {
    x[i] = det_float(static_cast<int>(i % 3000)) * 0.1f;
  }
  for (std::size_t i = 0; i < weight.size(); ++i) {
    weight[i] = det_float(static_cast<int>((i * 5) % 3000)) * 0.02f;
  }
  std::vector<float> y_cpu(static_cast<std::size_t>(tokens * out_features), 1.f);
  std::vector<float> y_init = y_cpu;
  gpt2::linear(tokens, in_features, out_features, x.data(), weight.data(), y_cpu.data(), 1.5f, 0.25f,
               gpt2::Device::CPU, nullptr);
  gpt2::Tensor x_tensor(gpt2::Shape{tokens, in_features}, gpt2::DType::FP32, gpt2::Device::CUDA);
  gpt2::Tensor w_tensor(gpt2::Shape{out_features, in_features}, gpt2::DType::FP32, gpt2::Device::CUDA);
  gpt2::Tensor y_tensor(gpt2::Shape{tokens, out_features}, gpt2::DType::FP32, gpt2::Device::CUDA);
  x_tensor.copy_from_host(x.data(), x.size() * sizeof(float));
  w_tensor.copy_from_host(weight.data(), weight.size() * sizeof(float));
  y_tensor.copy_from_host(y_init.data(), y_init.size() * sizeof(float));
  handle.set_stream(stream);
  gpt2::linear(tokens, in_features, out_features, static_cast<const float*>(x_tensor.data()),
               static_cast<const float*>(w_tensor.data()), static_cast<float*>(y_tensor.data()),
               1.5f, 0.25f, gpt2::Device::CUDA, &handle, stream);
  if (cudaStreamSynchronize(stream) != cudaSuccess) {
    throw std::runtime_error("gemm synchronize failed");
  }
  const std::vector<float> y_gpu = device_result<float>(y_tensor);
  ErrorStats gemm_stats;
  for (std::size_t i = 0; i < y_gpu.size(); ++i) {
    observe(gemm_stats, y_gpu[i], y_cpu[i]);
  }
  report("cuda_linear_768_3072", gemm_stats, 2e-3, 2e-3);
}

void test_sampling(cudaStream_t stream) {
  const float ties[] = {-5.f, 2.f, 2.f, 1.f};
  std::int32_t cpu_id = -1;
  gpt2::greedy_sample(ties, &cpu_id, 1, 4, gpt2::Device::CPU);
  gpt2::Tensor logits(gpt2::Shape{1, 4}, gpt2::DType::FP32, gpt2::Device::CUDA);
  gpt2::Tensor ids(gpt2::Shape{1}, gpt2::DType::INT32, gpt2::Device::CUDA);
  logits.copy_from_host(ties, sizeof(ties));
  gpt2::greedy_sample(static_cast<const float*>(logits.data()), static_cast<std::int32_t*>(ids.data()),
                      1, 4, gpt2::Device::CUDA, stream);
  if (cudaStreamSynchronize(stream) != cudaSuccess) {
    throw std::runtime_error("greedy synchronize failed");
  }
  const std::vector<std::int32_t> gpu_ids = device_result<std::int32_t>(ids);
  CHECK(gpu_ids[0] == cpu_id);
  CHECK(gpu_ids[0] == 1);

  std::vector<float> vocab(50257, -2.f);
  vocab[123] = 3.f;
  vocab[400] = 3.f;
  std::int32_t cpu_large = -1;
  gpt2::greedy_sample(vocab.data(), &cpu_large, 1, 50257, gpt2::Device::CPU);
  gpt2::Tensor big_logits(gpt2::Shape{1, 50257}, gpt2::DType::FP32, gpt2::Device::CUDA);
  gpt2::Tensor big_ids(gpt2::Shape{1}, gpt2::DType::INT32, gpt2::Device::CUDA);
  big_logits.copy_from_host(vocab.data(), vocab.size() * sizeof(float));
  gpt2::greedy_sample(static_cast<const float*>(big_logits.data()),
                      static_cast<std::int32_t*>(big_ids.data()), 1, 50257, gpt2::Device::CUDA,
                      stream);
  if (cudaStreamSynchronize(stream) != cudaSuccess) {
    throw std::runtime_error("large greedy synchronize failed");
  }
  CHECK(device_result<std::int32_t>(big_ids)[0] == 123);
  CHECK(cpu_large == 123);

  const float uniform[] = {0.f, 0.f, 0.f};
  int counts[3] = {};
  gpt2::Tensor uni(gpt2::Shape{1, 3}, gpt2::DType::FP32, gpt2::Device::CUDA);
  gpt2::Tensor draw(gpt2::Shape{1}, gpt2::DType::INT32, gpt2::Device::CUDA);
  uni.copy_from_host(uniform, sizeof(uniform));
  std::int32_t first = -1;
  std::int32_t second = -2;
  for (std::uint64_t step = 0; step < 300; ++step) {
    gpt2::categorical_sample(static_cast<const float*>(uni.data()),
                             static_cast<std::int32_t*>(draw.data()), 1, 3, 1.f, 99, step,
                             gpt2::Device::CUDA, stream);
    if (cudaStreamSynchronize(stream) != cudaSuccess) {
      throw std::runtime_error("sample synchronize failed");
    }
    const int id = device_result<std::int32_t>(draw)[0];
    CHECK(id >= 0 && id < 3);
    ++counts[id];
    if (step == 4) {
      first = id;
    }
  }
  gpt2::categorical_sample(static_cast<const float*>(uni.data()),
                           static_cast<std::int32_t*>(draw.data()), 1, 3, 1.f, 99, 4,
                           gpt2::Device::CUDA, stream);
  if (cudaStreamSynchronize(stream) != cudaSuccess) {
    throw std::runtime_error("repeat sample synchronize failed");
  }
  second = device_result<std::int32_t>(draw)[0];
  CHECK(first == second);
  std::cout << "cuda_categorical_uniform_counts " << counts[0] << " " << counts[1] << " "
            << counts[2] << '\n';
  for (int count : counts) {
    CHECK(count >= 50);
    CHECK(count <= 160);
  }
}

}  // namespace

int main() {
  try {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices < 1) {
      throw std::runtime_error("CUDA ops test found no device");
    }
    Stream stream;
    gpt2::CublasHandle handle;
    test_embedding(stream.get());
    test_embedding_invalid_ids(stream.get());
    test_numeric(stream.get(), handle);
    test_sampling(stream.get());
  } catch (const std::exception& ex) {
    std::cerr << "ops cuda test aborted: " << ex.what() << '\n';
    return 1;
  }
  if (g_failures != 0) {
    std::cerr << g_failures << " checks failed\n";
    return 1;
  }
  std::cout << "gpt2_test_ops_cuda passed\n";
  return 0;
}
