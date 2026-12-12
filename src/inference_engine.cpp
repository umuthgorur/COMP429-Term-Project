#include "gpt2/inference_engine.hpp"

#include "gpt2/errors.hpp"
#include "gpt2/forward.hpp"
#include "gpt2/nvtx.hpp"
#include "gpt2/ops.hpp"
#include "gpt2/shard.hpp"
#include "gpt2/tensor.hpp"
#include "gpt2/tensor_parallel.hpp"
#include "gpt2/weight_loader.hpp"

#if defined(GPT2_HAS_CUDA)
#include "gpt2/cuda_check.hpp"
#endif

#include <chrono>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace gpt2 {
namespace {

std::vector<std::vector<int>> prompts_of(const GenerateRequest& request) {
  if (!request.batch_prompts.empty() && !request.prompt_token_ids.empty()) {
    throw std::invalid_argument("set prompt_token_ids or batch_prompts, not both");
  }
  if (!request.batch_prompts.empty()) {
    return request.batch_prompts;
  }
  return {request.prompt_token_ids};
}

}  // namespace

InferenceEngine::InferenceEngine(ModelConfig config, ParallelContext parallel)
    : config_(std::move(config)),
      parallel_(std::move(parallel)),
      model_(config_),
      device_ids_{parallel_.device_id()} {
  config_.validate(parallel_.tensor_parallel_size());
}

InferenceEngine::InferenceEngine(ModelConfig config, int tensor_parallel_size,
                                 std::vector<int> devices, Device device)
    : config_(std::move(config)),
      parallel_(tensor_parallel_size, devices.empty() ? 0 : devices.front(),
                devices.empty() ? 0 : devices.front()),
      model_(config_),
      device_ids_(std::move(devices)),
      weight_device_(device) {
  if (static_cast<int>(device_ids_.size()) != tensor_parallel_size) {
    throw std::invalid_argument("device list length must equal the tensor-parallel size");
  }
  config_.validate(tensor_parallel_size);
  if (tensor_parallel_size > 1) {
    session_.reset(new TensorParallelSession(config_, device_ids_, device));
  }
}

InferenceEngine::~InferenceEngine() = default;

InferenceEngine::InferenceEngine(InferenceEngine&&) noexcept = default;

InferenceEngine& InferenceEngine::operator=(InferenceEngine&&) noexcept = default;

int InferenceEngine::tensor_parallel_size() const {
  return session_ ? session_->size() : parallel_.tensor_parallel_size();
}

GPT2Model& InferenceEngine::model() { return session_ ? session_->model(0) : model_; }

const GPT2Model& InferenceEngine::model() const { return session_ ? session_->model(0) : model_; }

GPT2Model& InferenceEngine::model(int rank) {
  if (!session_) {
    if (rank != 0) {
      throw std::invalid_argument("this engine has only rank 0");
    }
    return model_;
  }
  return session_->model(rank);
}

const GPT2Model& InferenceEngine::model(int rank) const {
  if (!session_) {
    if (rank != 0) {
      throw std::invalid_argument("this engine has only rank 0");
    }
    return model_;
  }
  return session_->model(rank);
}

LoadReport InferenceEngine::load_weights(const std::string& directory, Device device) {
  weight_device_ = device;
  if (session_) {
    if (device != session_->device()) {
      throw std::invalid_argument("load device does not match the tensor-parallel session");
    }
    return session_->load_weights(directory);
  }
  if (parallel_.tensor_parallel_size() != 1) {
    throw NotImplemented(6, "WeightLoader::load");
  }
  if (device == Device::CUDA) {
    parallel_.bind_device();
  }
  return WeightLoader(directory).load(model_, parallel_, device);
}

void InferenceEngine::copy_full_weights(const GPT2Model& full, Device device) {
  weight_device_ = device;
  if (session_) {
    if (device != session_->device()) {
      throw std::invalid_argument("copy device does not match the tensor-parallel session");
    }
    session_->copy_full_weights(full);
    return;
  }
  if (device == Device::CUDA) {
    parallel_.bind_device();
  }
  model_.adopt_loaded_weights(shard_weights(full, 1, 0, device));
}

void InferenceEngine::ensure_cache(int batch, Device device) {
  if (cache_ && cache_->allocated() && cache_->layout().batch_size == batch &&
      cache_->k().device() == device && cache_->layout().num_layers == config_.num_layers &&
      cache_->layout().num_local_heads == config_.num_heads) {
    cache_->reset();
    return;
  }
  cache_.reset(new KVCache(config_, parallel_.tensor_parallel_size(), batch));
  cache_->allocate(device);
}

GenerateResult InferenceEngine::generate(const GenerateRequest& request) {
  if (session_) {
    return generate_distributed(request);
  }
  return generate_single(request);
}

GenerateResult InferenceEngine::generate_single(const GenerateRequest& request) {
  const std::vector<std::vector<int>> prompts = prompts_of(request);
  if (prompts.empty() || prompts.front().empty()) {
    throw std::invalid_argument("prompt is empty");
  }
  if (request.max_new_tokens < 0) {
    throw std::invalid_argument("max_new_tokens must be >= 0");
  }
  const int prompt_length = static_cast<int>(prompts.front().size());
  if (static_cast<std::size_t>(prompt_length) != prompts.front().size() ||
      prompt_length > config_.max_seq_len) {
    throw std::invalid_argument("prompt plus new tokens exceeds max_seq_len");
  }
  if (request.max_new_tokens > config_.max_seq_len - prompt_length) {
    throw std::invalid_argument("prompt plus new tokens exceeds max_seq_len");
  }
  for (const std::vector<int>& prompt : prompts) {
    if (static_cast<int>(prompt.size()) != prompt_length) {
      throw std::invalid_argument("batch prompts must have equal length");
    }
    for (int token_id : prompt) {
      if (token_id < 0 || token_id >= config_.vocab_size) {
        throw std::invalid_argument("token id is outside the vocabulary");
      }
    }
  }
  if (request.stop_on_eos &&
      (request.eos_token_id < 0 || request.eos_token_id >= config_.vocab_size)) {
    throw std::invalid_argument("eos token id is outside the vocabulary");
  }
  if (!request.greedy &&
      !(request.temperature > 0.f && std::isfinite(request.temperature))) {
    throw std::invalid_argument("temperature must be finite and > 0");
  }
  if (parallel_.tensor_parallel_size() != 1) {
    throw NotImplemented(6, "InferenceEngine::generate tensor parallel");
  }
  GenerateResult result;
  result.cache_capacity = config_.max_seq_len;
  result.sequences.resize(prompts.size());
  result.generated_counts.assign(prompts.size(), 0);
  for (std::size_t row = 0; row < prompts.size(); ++row) {
    result.sequences[row] = prompts[row];
  }
  if (request.max_new_tokens == 0) {
    result.token_ids = result.sequences.front();
    result.stop_reason = "max_tokens";
    result.cache_tokens = 0;
    return result;
  }

  const Device device = model_.token_embedding().device();
  if (device == Device::CUDA) {
    parallel_.bind_device();
  }
  const int batch = static_cast<int>(prompts.size());
  ensure_cache(batch, device);

  std::vector<std::int32_t> prompt_tokens(static_cast<std::size_t>(batch * prompt_length));
  for (int row = 0; row < batch; ++row) {
    for (int column = 0; column < prompt_length; ++column) {
      prompt_tokens[static_cast<std::size_t>(row * prompt_length + column)] =
          prompts[static_cast<std::size_t>(row)][static_cast<std::size_t>(column)];
    }
  }
  Tensor prompt_ids(Shape{batch, prompt_length}, DType::INT32, Device::CPU);
  prompt_ids.copy_from_host(prompt_tokens.data(), prompt_tokens.size() * sizeof(std::int32_t));
  Tensor logits(Shape{batch, config_.vocab_size}, DType::FP32, device);
  Tensor sampled(Shape{batch}, DType::INT32, device);
  ForwardRequest forward;
  forward.last_token_only = true;

  const auto prefill_start = std::chrono::steady_clock::now();
  model_.forward(parallel_, prompt_ids, forward, cache_.get(), logits);
  const auto sample_one = [&](std::uint64_t step) {
#if defined(GPT2_HAS_NVTX)
    NvtxRange sampling_range("sampling");
#endif
    if (request.greedy) {
      greedy_sample(static_cast<const float*>(logits.data()),
                    static_cast<std::int32_t*>(sampled.data()), batch, config_.vocab_size, device,
                    nullptr);
    } else {
      categorical_sample(static_cast<const float*>(logits.data()),
                         static_cast<std::int32_t*>(sampled.data()), batch, config_.vocab_size,
                         request.temperature, request.seed, step, device, nullptr);
    }
    std::vector<std::int32_t> host(static_cast<std::size_t>(batch));
    sampled.copy_to_host(host.data(), host.size() * sizeof(std::int32_t));
    return host;
  };
  std::vector<std::int32_t> chosen = sample_one(0);
  result.prefill_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - prefill_start)
          .count();

  std::vector<char> finished(static_cast<std::size_t>(batch), 0);
  const auto decode_start = std::chrono::steady_clock::now();
  for (int step = 0; step < request.max_new_tokens; ++step) {
    bool all_finished = true;
    for (int row = 0; row < batch; ++row) {
      if (finished[static_cast<std::size_t>(row)]) {
        continue;
      }
      const int token = chosen[static_cast<std::size_t>(row)];
      result.sequences[static_cast<std::size_t>(row)].push_back(token);
      result.generated_counts[static_cast<std::size_t>(row)] += 1;
      if (request.stop_on_eos && token == request.eos_token_id) {
        finished[static_cast<std::size_t>(row)] = 1;
      }
      if (!finished[static_cast<std::size_t>(row)]) {
        all_finished = false;
      }
    }
    if (all_finished || step + 1 == request.max_new_tokens) {
      result.stop_reason = all_finished ? "eos" : "max_tokens";
      break;
    }
    std::vector<std::int32_t> next(static_cast<std::size_t>(batch), 0);
    for (int row = 0; row < batch; ++row) {
      if (!finished[static_cast<std::size_t>(row)]) {
        next[static_cast<std::size_t>(row)] = chosen[static_cast<std::size_t>(row)];
      }
    }
    Tensor next_ids(Shape{batch, 1}, DType::INT32, Device::CPU);
    next_ids.copy_from_host(next.data(), next.size() * sizeof(std::int32_t));
    model_.forward(parallel_, next_ids, forward, cache_.get(), logits);
    chosen = sample_one(static_cast<std::uint64_t>(step) + 1);
  }
  result.decode_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - decode_start)
          .count();
  result.token_ids = result.sequences.front();
  result.cache_tokens = cache_->tokens_cached();
  return result;
}

GenerateResult InferenceEngine::generate_distributed(const GenerateRequest& request) {
  const std::vector<std::vector<int>> prompts = prompts_of(request);
  if (prompts.empty() || prompts.front().empty()) {
    throw std::invalid_argument("prompt is empty");
  }
  if (request.max_new_tokens < 0) {
    throw std::invalid_argument("max_new_tokens must be >= 0");
  }
  const int prompt_length = static_cast<int>(prompts.front().size());
  if (prompt_length > config_.max_seq_len ||
      request.max_new_tokens > config_.max_seq_len - prompt_length) {
    throw std::invalid_argument("prompt plus new tokens exceeds max_seq_len");
  }
  for (const std::vector<int>& prompt : prompts) {
    if (static_cast<int>(prompt.size()) != prompt_length) {
      throw std::invalid_argument("batch prompts must have equal length");
    }
    for (int token_id : prompt) {
      if (token_id < 0 || token_id >= config_.vocab_size) {
        throw std::invalid_argument("token id is outside the vocabulary");
      }
    }
  }
  if (request.stop_on_eos &&
      (request.eos_token_id < 0 || request.eos_token_id >= config_.vocab_size)) {
    throw std::invalid_argument("eos token id is outside the vocabulary");
  }
  if (!request.greedy && !(request.temperature > 0.f && std::isfinite(request.temperature))) {
    throw std::invalid_argument("temperature must be finite and > 0");
  }

  GenerateResult result;
  result.cache_capacity = config_.max_seq_len;
  result.sequences.resize(prompts.size());
  result.generated_counts.assign(prompts.size(), 0);
  for (std::size_t row = 0; row < prompts.size(); ++row) {
    result.sequences[row] = prompts[row];
  }
  if (request.max_new_tokens == 0) {
    result.token_ids = result.sequences.front();
    result.stop_reason = "max_tokens";
    result.cache_tokens = 0;
    return result;
  }

  const Device device = session_->device();
  const int batch = static_cast<int>(prompts.size());
  session_->reset_cache(batch);
  std::vector<std::int32_t> prompt_tokens(static_cast<std::size_t>(batch * prompt_length));
  for (int row = 0; row < batch; ++row) {
    for (int column = 0; column < prompt_length; ++column) {
      prompt_tokens[static_cast<std::size_t>(row * prompt_length + column)] =
          prompts[static_cast<std::size_t>(row)][static_cast<std::size_t>(column)];
    }
  }
  Tensor prompt_ids(Shape{batch, prompt_length}, DType::INT32, Device::CPU);
  prompt_ids.copy_from_host(prompt_tokens.data(), prompt_tokens.size() * sizeof(std::int32_t));
  Tensor logits(Shape{batch, config_.vocab_size}, DType::FP32, device);
  Tensor sampled(Shape{batch}, DType::INT32, device);
  ForwardRequest forward;
  forward.last_token_only = true;
  const auto prefill_start = std::chrono::steady_clock::now();
  session_->forward(prompt_ids, forward, true, logits);
  const auto sample_one = [&](std::uint64_t step) {
#if defined(GPT2_HAS_NVTX)
    NvtxRange sampling_range("sampling");
#endif
    if (request.greedy) {
      greedy_sample(static_cast<const float*>(logits.data()), static_cast<std::int32_t*>(sampled.data()),
                    batch, config_.vocab_size, device, nullptr);
    } else {
      categorical_sample(static_cast<const float*>(logits.data()),
                         static_cast<std::int32_t*>(sampled.data()), batch, config_.vocab_size,
                         request.temperature, request.seed, step, device, nullptr);
    }
    std::vector<std::int32_t> host(static_cast<std::size_t>(batch));
    sampled.copy_to_host(host.data(), host.size() * sizeof(std::int32_t));
    return host;
  };
  std::vector<std::int32_t> chosen = sample_one(0);
  result.prefill_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - prefill_start).count();
  std::vector<char> finished(static_cast<std::size_t>(batch), 0);
  const auto decode_start = std::chrono::steady_clock::now();
  for (int step = 0; step < request.max_new_tokens; ++step) {
    bool all_finished = true;
    for (int row = 0; row < batch; ++row) {
      if (finished[static_cast<std::size_t>(row)]) {
        continue;
      }
      const int token = chosen[static_cast<std::size_t>(row)];
      result.sequences[static_cast<std::size_t>(row)].push_back(token);
      result.generated_counts[static_cast<std::size_t>(row)] += 1;
      if (request.stop_on_eos && token == request.eos_token_id) {
        finished[static_cast<std::size_t>(row)] = 1;
      }
      if (!finished[static_cast<std::size_t>(row)]) {
        all_finished = false;
      }
    }
    if (all_finished || step + 1 == request.max_new_tokens) {
      result.stop_reason = all_finished ? "eos" : "max_tokens";
      break;
    }
    std::vector<std::int32_t> next(static_cast<std::size_t>(batch), 0);
    for (int row = 0; row < batch; ++row) {
      if (!finished[static_cast<std::size_t>(row)]) {
        next[static_cast<std::size_t>(row)] = chosen[static_cast<std::size_t>(row)];
      }
    }
    Tensor next_ids(Shape{batch, 1}, DType::INT32, Device::CPU);
    next_ids.copy_from_host(next.data(), next.size() * sizeof(std::int32_t));
    session_->forward(next_ids, forward, true, logits);
    chosen = sample_one(static_cast<std::uint64_t>(step) + 1);
  }
  result.decode_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - decode_start).count();
  result.token_ids = result.sequences.front();
  result.cache_tokens = session_->cache_tokens();
  return result;
}

void InferenceEngine::forward(const Tensor& input_ids, const ForwardRequest& request, bool use_cache,
                              Tensor& logits) {
  if (session_) {
    session_->forward(input_ids, request, use_cache, logits);
    return;
  }
  if (parallel_.tensor_parallel_size() != 1) {
    throw NotImplemented(6, "InferenceEngine::forward tensor parallel");
  }
  KVCache* cache = nullptr;
  if (use_cache) {
    if (!cache_ || !cache_->allocated()) {
      throw std::invalid_argument("call reset_cache before a cached forward");
    }
    cache = cache_.get();
  }
  model_.forward(parallel_, input_ids, request, cache, logits);
}

void InferenceEngine::reset_cache(int batch) {
  if (session_) {
    session_->reset_cache(batch);
    return;
  }
  const Device device = model_.has_weights() ? model_.token_embedding().device() : weight_device_;
  ensure_cache(batch, device);
}

int InferenceEngine::cache_tokens() const {
  if (session_) {
    return session_->cache_tokens();
  }
  return cache_ ? cache_->tokens_cached() : 0;
}

std::uint64_t InferenceEngine::collective_count() const {
  return session_ ? session_->collective_count() : 0;
}

void InferenceEngine::reset_collective_count() {
  if (session_) {
    session_->reset_collective_count();
  }
}

void InferenceEngine::synchronize() const {
#if defined(GPT2_HAS_NVTX)
  NvtxRange synchronization_range("synchronization");
#endif
  if (session_) {
    session_->synchronize();
    return;
  }
#if defined(GPT2_HAS_CUDA)
  if (model_.has_weights() && model_.token_embedding().device() == Device::CUDA) {
    parallel_.bind_device();
    GPT2_CUDA_CHECK(cudaDeviceSynchronize());
  }
#endif
}

std::size_t InferenceEngine::workspace_bytes(int rank) const {
  if (session_) {
    return session_->workspace_bytes(rank);
  }
  if (rank != 0) {
    throw std::invalid_argument("this engine has only rank 0");
  }
  return model_.workspace_bytes();
}

const std::vector<int>& InferenceEngine::device_ids() const { return device_ids_; }

std::size_t InferenceEngine::weight_bytes(int rank) const {
  if (session_) {
    return session_->weight_bytes(rank);
  }
  if (rank != 0 || !model_.has_weights()) {
    return rank == 0 && model_.has_weights() ? resident_weight_bytes(model_) : 0;
  }
  return resident_weight_bytes(model_);
}

std::size_t InferenceEngine::cache_bytes(int rank) const {
  if (session_) {
    return session_->cache_bytes(rank);
  }
  if (rank != 0 || !cache_ || !cache_->allocated()) {
    return 0;
  }
  return cache_->k().nbytes() + cache_->v().nbytes();
}

std::string InferenceEngine::device_name(int rank) const {
  if (session_) {
    return session_->device_name(rank);
  }
  if (rank != 0) {
    throw std::invalid_argument("this engine has only rank 0");
  }
  if (model_.has_weights() && model_.token_embedding().device() == Device::CUDA) {
    return "cuda";
  }
  return "cpu";
}

}  // namespace gpt2
