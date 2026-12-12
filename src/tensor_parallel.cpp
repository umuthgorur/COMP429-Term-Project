#include "gpt2/tensor_parallel.hpp"

#include "gpt2/checked_arith.hpp"
#include "gpt2/forward.hpp"
#include "gpt2/kv_cache.hpp"
#include "gpt2/ops.hpp"
#include "gpt2/nvtx.hpp"
#include "gpt2/parallel_context.hpp"
#include "gpt2/shard.hpp"
#include "gpt2/weight_loader.hpp"

#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <utility>

#if defined(GPT2_HAS_CUDA)
#include "gpt2/cuda_check.hpp"
#endif
#if defined(GPT2_HAS_NCCL)
#include <nccl.h>
#endif

namespace gpt2 {
namespace {

struct RankSlot {
  RankSlot(const ModelConfig& config, int tensor_parallel_size, int rank, int device_id)
      : context(tensor_parallel_size, rank, device_id), model(config) {}

  ParallelContext context;
  GPT2Model model;
  ForwardWorkspace workspace;
  std::unique_ptr<KVCache> cache;
};

const float* read_float(const Tensor& tensor) { return static_cast<const float*>(tensor.data()); }

float* write_float(Tensor& tensor) { return static_cast<float*>(tensor.data()); }

void check_rank(int rank, int size) {
  if (rank < 0 || rank >= size) {
    throw std::invalid_argument("tensor-parallel rank is out of range");
  }
}

}  // namespace

TensorParallelGroup::TensorParallelGroup(int tensor_parallel_size, std::vector<int> devices)
    : size_(tensor_parallel_size), devices_(std::move(devices)) {
  require_supported_tensor_parallel_size(size_);
  if (static_cast<int>(devices_.size()) != size_) {
    throw std::invalid_argument("device list length must equal the tensor-parallel size");
  }
  for (int device_id : devices_) {
    if (device_id < 0) {
      throw std::invalid_argument("CUDA device id must be >= 0");
    }
  }
}

TensorParallelGroup::~TensorParallelGroup() { shutdown(); }

void TensorParallelGroup::shutdown() noexcept {
#if defined(GPT2_HAS_NCCL)
  for (int rank = 0; rank < static_cast<int>(comms_.size()); ++rank) {
    if (comms_[static_cast<std::size_t>(rank)] != nullptr) {
      cudaSetDevice(devices_[static_cast<std::size_t>(rank)]);
      ncclCommDestroy(static_cast<ncclComm_t>(comms_[static_cast<std::size_t>(rank)]));
      comms_[static_cast<std::size_t>(rank)] = nullptr;
    }
  }
#endif
#if defined(GPT2_HAS_CUDA)
  for (int rank = 0; rank < static_cast<int>(streams_.size()); ++rank) {
    if (streams_[static_cast<std::size_t>(rank)] != nullptr) {
      cudaSetDevice(devices_[static_cast<std::size_t>(rank)]);
      cudaStreamDestroy(static_cast<cudaStream_t>(streams_[static_cast<std::size_t>(rank)]));
      streams_[static_cast<std::size_t>(rank)] = nullptr;
    }
  }
#endif
  cuda_ready_ = false;
}

void TensorParallelGroup::initialize_cuda() {
#if defined(GPT2_HAS_NCCL)
  if (cuda_ready_) {
    return;
  }
  int visible = 0;
  GPT2_CUDA_CHECK(cudaGetDeviceCount(&visible));
  if (visible < size_) {
    throw std::runtime_error(
        "need " + std::to_string(size_) + " visible CUDA devices for tensor parallelism, found " +
        std::to_string(visible) + ". Refusing to fall back to one GPU.");
  }
  for (int left = 0; left < size_; ++left) {
    for (int right = left + 1; right < size_; ++right) {
      if (devices_[static_cast<std::size_t>(left)] == devices_[static_cast<std::size_t>(right)]) {
        throw std::invalid_argument("tensor-parallel CUDA device ids must be unique");
      }
    }
  }
  streams_.assign(static_cast<std::size_t>(size_), nullptr);
  try {
    for (int rank = 0; rank < size_; ++rank) {
      GPT2_CUDA_CHECK(cudaSetDevice(devices_[static_cast<std::size_t>(rank)]));
      cudaStream_t stream = nullptr;
      GPT2_CUDA_CHECK(cudaStreamCreate(&stream));
      streams_[static_cast<std::size_t>(rank)] = stream;
    }
    std::vector<ncclComm_t> created(static_cast<std::size_t>(size_), nullptr);
    const ncclResult_t result = ncclCommInitAll(created.data(), size_, devices_.data());
    if (result != ncclSuccess) {
      for (ncclComm_t comm : created) {
        if (comm != nullptr) {
          ncclCommDestroy(comm);
        }
      }
      throw std::runtime_error(std::string("ncclCommInitAll failed: ") + ncclGetErrorString(result));
    }
    comms_.assign(static_cast<std::size_t>(size_), nullptr);
    for (int rank = 0; rank < size_; ++rank) {
      comms_[static_cast<std::size_t>(rank)] = created[static_cast<std::size_t>(rank)];
    }
    cuda_ready_ = true;
  } catch (...) {
    shutdown();
    throw;
  }
#elif defined(GPT2_HAS_CUDA)
  throw std::runtime_error("tensor-parallel CUDA requires GPT2_ENABLE_NCCL=ON");
#else
  throw std::runtime_error("tensor-parallel CUDA requires a CUDA and NCCL build");
#endif
}

void TensorParallelGroup::bind(int rank) const {
  check_rank(rank, size_);
#if defined(GPT2_HAS_CUDA)
  if (cuda_ready_) {
    GPT2_CUDA_CHECK(cudaSetDevice(devices_[static_cast<std::size_t>(rank)]));
  }
#else
  (void)rank;
#endif
}

void* TensorParallelGroup::stream(int rank) const {
  check_rank(rank, size_);
  if (!cuda_ready_ || streams_.empty()) {
    return nullptr;
  }
  return streams_[static_cast<std::size_t>(rank)];
}

void TensorParallelGroup::allreduce_sum(const std::vector<float*>& buffers, std::size_t count,
                                       Device device) {
  if (static_cast<int>(buffers.size()) != size_) {
    throw std::invalid_argument("all-reduce needs one buffer per rank");
  }
  if (count == 0 || size_ == 1) {
    return;
  }
  for (float* buffer : buffers) {
    if (buffer == nullptr) {
      throw std::invalid_argument("all-reduce buffer is null");
    }
  }
  if (device == Device::CPU) {
    std::vector<float> sum(count, 0.f);
    for (float* buffer : buffers) {
      for (std::size_t index = 0; index < count; ++index) {
        sum[index] += buffer[index];
      }
    }
    for (float* buffer : buffers) {
      std::memcpy(buffer, sum.data(), count * sizeof(float));
    }
    ++collectives_;
    return;
  }
  if (device != Device::CUDA || !cuda_ready_) {
    throw std::runtime_error("CUDA all-reduce requires an initialized NCCL group");
  }
#if defined(GPT2_HAS_NCCL)
  // One thread owns every device. The group API enqueues the collective on
  // each stream before any rank waits, so the launches cannot deadlock.
  // Compute that produced these buffers was queued earlier on the same streams.
  const ncclResult_t started = ncclGroupStart();
  ncclResult_t operation = ncclSuccess;
  if (started == ncclSuccess) {
    for (int rank = 0; rank < size_; ++rank) {
      GPT2_CUDA_CHECK(cudaSetDevice(devices_[static_cast<std::size_t>(rank)]));
      const ncclResult_t one = ncclAllReduce(
          buffers[static_cast<std::size_t>(rank)], buffers[static_cast<std::size_t>(rank)], count,
          ncclFloat, ncclSum, static_cast<ncclComm_t>(comms_[static_cast<std::size_t>(rank)]),
          static_cast<cudaStream_t>(streams_[static_cast<std::size_t>(rank)]));
      if (one != ncclSuccess) {
        operation = one;
      }
    }
  }
  const ncclResult_t ended = ncclGroupEnd();
  if (started != ncclSuccess || operation != ncclSuccess || ended != ncclSuccess) {
    const ncclResult_t failed = started != ncclSuccess ? started : operation != ncclSuccess ? operation : ended;
    throw std::runtime_error(std::string("NCCL all-reduce failed: ") + ncclGetErrorString(failed));
  }
  ++collectives_;
#else
  throw std::runtime_error("CUDA all-reduce requires GPT2_ENABLE_NCCL=ON");
#endif
}

struct TensorParallelSession::Impl {
  Impl(ModelConfig config_in, std::vector<int> devices, Device device_in)
      : config(std::move(config_in)),
        device(device_in),
        group(static_cast<int>(devices.size()), devices) {}

  ModelConfig config;
  Device device = Device::CPU;
  TensorParallelGroup group;
  std::vector<RankSlot> ranks;
};

TensorParallelSession::TensorParallelSession(const ModelConfig& config, std::vector<int> devices,
                                             Device device)
    : impl_(new Impl(config, std::move(devices), device)) {
  impl_->config.validate(impl_->group.size());
  if (device == Device::CUDA) {
    impl_->group.initialize_cuda();
  } else if (device != Device::CPU) {
    throw std::invalid_argument("tensor-parallel device must be cpu or cuda");
  }
  impl_->ranks.reserve(static_cast<std::size_t>(impl_->group.size()));
  for (int rank = 0; rank < impl_->group.size(); ++rank) {
    impl_->ranks.emplace_back(impl_->config, impl_->group.size(), rank,
                              impl_->group.devices()[static_cast<std::size_t>(rank)]);
  }
}

TensorParallelSession::~TensorParallelSession() = default;

int TensorParallelSession::size() const { return impl_->group.size(); }

Device TensorParallelSession::device() const { return impl_->device; }

const std::vector<int>& TensorParallelSession::devices() const { return impl_->group.devices(); }

GPT2Model& TensorParallelSession::model(int rank) {
  check_rank(rank, size());
  return impl_->ranks[static_cast<std::size_t>(rank)].model;
}

const GPT2Model& TensorParallelSession::model(int rank) const {
  check_rank(rank, size());
  return impl_->ranks[static_cast<std::size_t>(rank)].model;
}

void TensorParallelSession::copy_full_weights(const GPT2Model& full) {
  if (full.config().hidden_size != impl_->config.hidden_size ||
      full.config().num_layers != impl_->config.num_layers ||
      full.config().vocab_size != impl_->config.vocab_size) {
    throw std::invalid_argument("source model configuration does not match the session");
  }
  for (int rank = 0; rank < size(); ++rank) {
    impl_->group.bind(rank);
    impl_->ranks[static_cast<std::size_t>(rank)].model.adopt_sharded_weights(
        shard_weights(full, size(), rank, impl_->device), size());
  }
}

LoadReport TensorParallelSession::load_weights(const std::string& directory) {
  GPT2Model full(impl_->config);
  LoadReport report = WeightLoader(directory).load(full, ParallelContext(1, 0, 0), Device::CPU);
  copy_full_weights(full);
  report.device = impl_->device;
  return report;
}

void TensorParallelSession::reset_cache(int batch) {
  if (batch <= 0) {
    throw std::invalid_argument("cache batch must be positive");
  }
  for (int rank = 0; rank < size(); ++rank) {
    impl_->group.bind(rank);
    RankSlot& slot = impl_->ranks[static_cast<std::size_t>(rank)];
    if (slot.cache && slot.cache->allocated() && slot.cache->layout().batch_size == batch &&
        slot.cache->k().device() == impl_->device) {
      slot.cache->reset();
      continue;
    }
    slot.cache.reset(new KVCache(impl_->config, size(), batch));
    slot.cache->allocate(impl_->device);
  }
}

int TensorParallelSession::cache_tokens() const {
  if (impl_->ranks.empty() || !impl_->ranks.front().cache) {
    return 0;
  }
  return impl_->ranks.front().cache->tokens_cached();
}

int TensorParallelSession::cache_capacity() const { return impl_->config.max_seq_len; }

void TensorParallelSession::forward(const Tensor& input_ids, const ForwardRequest& request,
                                    bool use_cache, Tensor& logits) {
  if (!impl_->ranks.front().model.has_weights()) {
    throw std::runtime_error("model weights are not loaded");
  }
  if (input_ids.dtype() != DType::INT32 || input_ids.shape().rank() != 2) {
    throw std::invalid_argument("input ids must be INT32 [batch, seq]");
  }
  const std::int64_t batch = input_ids.shape()[0];
  const std::int64_t seq = input_ids.shape()[1];
  const ModelConfig& config = impl_->config;
  if (batch <= 0 || seq <= 0 || seq > config.max_seq_len) {
    throw std::invalid_argument("batch or sequence length is invalid");
  }
  const int tp = size();
  const Device device = impl_->device;
  const std::int64_t count = checked_mul(batch, seq);
  std::vector<std::int32_t> host_tokens(static_cast<std::size_t>(count));
  if (input_ids.device() == Device::CPU) {
    std::memcpy(host_tokens.data(), input_ids.data(), static_cast<std::size_t>(count) * sizeof(std::int32_t));
  } else {
    input_ids.copy_to_host(host_tokens.data(), static_cast<std::size_t>(count) * sizeof(std::int32_t));
  }
  int cache_length = 0;
  if (use_cache) {
    for (int rank = 0; rank < tp; ++rank) {
      KVCache* cache = impl_->ranks[static_cast<std::size_t>(rank)].cache.get();
      if (cache == nullptr || !cache->allocated() || cache->layout().batch_size != batch) {
        throw std::invalid_argument("call reset_cache before a cached tensor-parallel forward");
      }
      if (rank == 0) {
        cache_length = cache->tokens_cached();
      } else if (cache->tokens_cached() != cache_length) {
        throw std::runtime_error("tensor-parallel caches have different lengths");
      }
    }
    if (request.position_ids != nullptr) {
      throw std::invalid_argument("cached forward does not take explicit position ids");
    }
    if (cache_length < 0) {
      throw std::invalid_argument("KV cache was invalidated; call reset_cache");
    }
    if (cache_length > 0 && seq != 1) {
      throw std::invalid_argument("a non-empty KV cache accepts one new token");
    }
    if (cache_length > config.max_seq_len - seq) {
      throw std::invalid_argument("KV cache capacity exceeded");
    }
  }
  const std::int32_t offset = use_cache ? cache_length : request.position_offset;
  validate_embedding_ids(host_tokens.data(), request.position_ids, offset, batch, seq, config.vocab_size,
                         config.max_seq_len);
  const bool last_only = request.last_token_only;
  if (logits.dtype() != DType::FP32 || logits.device() != device) {
    throw std::invalid_argument("logits must be FP32 on the weight device");
  }
  if (last_only) {
    if (logits.shape().rank() != 2 || logits.shape()[0] != batch || logits.shape()[1] != config.vocab_size) {
      throw std::invalid_argument("last-token logits must be FP32 [batch, vocab]");
    }
  } else if (logits.shape().rank() != 3 || logits.shape()[0] != batch || logits.shape()[1] != seq ||
             logits.shape()[2] != config.vocab_size) {
    throw std::invalid_argument("logits must be FP32 [batch, seq, vocab]");
  }

  const std::int64_t score_columns =
      !use_cache ? static_cast<std::int64_t>(-1)
                 : (seq == 1 ? static_cast<std::int64_t>(config.max_seq_len) : seq);
  const int local_heads = config.local_num_heads(tp);
  const int local_ff = config.local_intermediate_size(tp);
  const std::int64_t hidden = config.hidden_size;
  const std::int64_t tokens = count;
  const std::int64_t hidden_count = checked_mul(tokens, hidden);

  try {
    for (int rank = 0; rank < tp; ++rank) {
      impl_->group.bind(rank);
      RankSlot& slot = impl_->ranks[static_cast<std::size_t>(rank)];
      slot.workspace.prepare(config, batch, seq, device, last_only, score_columns, local_heads, local_ff);
      slot.workspace.set_stream(impl_->group.stream(rank));
      const std::int32_t* token_pointer = host_tokens.data();
      const std::int32_t* position_pointer = request.position_ids;
      if (device == Device::CUDA) {
        slot.workspace.device_tokens.copy_from_host(
            host_tokens.data(), static_cast<std::size_t>(count) * sizeof(std::int32_t));
        token_pointer = static_cast<const std::int32_t*>(slot.workspace.device_tokens.data());
        if (request.position_ids != nullptr) {
          slot.workspace.device_positions.copy_from_host(
              request.position_ids, static_cast<std::size_t>(count) * sizeof(std::int32_t));
          position_pointer = static_cast<const std::int32_t*>(slot.workspace.device_positions.data());
        }
      }
      embedding(token_pointer, position_pointer, offset,
                static_cast<const float*>(slot.model.token_embedding().data()),
                static_cast<const float*>(slot.model.position_embedding().data()),
                write_float(slot.workspace.state), batch, seq, hidden, config.vocab_size,
                config.max_seq_len, device, slot.workspace.stream());
    }

    for (int layer = 0; layer < config.num_layers; ++layer) {
#if defined(GPT2_HAS_NVTX)
      char layer_label[64];
      std::snprintf(layer_label, sizeof(layer_label), "transformer_layer_%d", layer);
      NvtxRange layer_range(layer_label);
#endif
      {
#if defined(GPT2_HAS_NVTX)
        NvtxRange attention_range("attention");
#endif
        for (int rank = 0; rank < tp; ++rank) {
          impl_->group.bind(rank);
          RankSlot& slot = impl_->ranks[static_cast<std::size_t>(rank)];
          const TransformerBlock& block = slot.model.blocks()[static_cast<std::size_t>(layer)];
          KVCache* cache = use_cache ? slot.cache.get() : nullptr;
          layer_norm(read_float(slot.workspace.state), read_float(block.weights().ln1_weight),
                     read_float(block.weights().ln1_bias), write_float(slot.workspace.norm), tokens, hidden,
                     config.layer_norm_eps, device, slot.workspace.stream());
          block.attention().forward(slot.context, slot.workspace.norm, block.weights(), cache,
                                    slot.workspace.proj, slot.workspace);
        }
      }
      std::vector<float*> partials(static_cast<std::size_t>(tp));
      {
#if defined(GPT2_HAS_NVTX)
        NvtxRange attention_reduce("attention_allreduce");
#endif
        for (int rank = 0; rank < tp; ++rank) {
          partials[static_cast<std::size_t>(rank)] =
              write_float(impl_->ranks[static_cast<std::size_t>(rank)].workspace.proj);
        }
        impl_->group.allreduce_sum(partials, static_cast<std::size_t>(hidden_count), device);
      }
      for (int rank = 0; rank < tp; ++rank) {
        impl_->group.bind(rank);
        RankSlot& slot = impl_->ranks[static_cast<std::size_t>(rank)];
        const TransformerBlockWeights& weights =
            slot.model.blocks()[static_cast<std::size_t>(layer)].weights();
        if (tp > 1 && config.use_bias) {
          add_bias(read_float(slot.workspace.proj), read_float(weights.attn_proj_bias),
                   write_float(slot.workspace.proj), tokens, hidden, device, slot.workspace.stream());
        }
        add_residual(read_float(slot.workspace.state), read_float(slot.workspace.proj),
                     write_float(slot.workspace.state), hidden_count, device, slot.workspace.stream());
        layer_norm(read_float(slot.workspace.state), read_float(weights.ln2_weight),
                   read_float(weights.ln2_bias), write_float(slot.workspace.norm), tokens, hidden,
                   config.layer_norm_eps, device, slot.workspace.stream());
        {
#if defined(GPT2_HAS_NVTX)
          NvtxRange feed_forward_range("feed_forward");
#endif
          slot.model.blocks()[static_cast<std::size_t>(layer)].feed_forward().forward(
              slot.context, slot.workspace.norm, weights, slot.workspace.proj, slot.workspace);
        }
      }
      {
#if defined(GPT2_HAS_NVTX)
        NvtxRange ffn_reduce("ffn_allreduce");
#endif
        for (int rank = 0; rank < tp; ++rank) {
          partials[static_cast<std::size_t>(rank)] =
              write_float(impl_->ranks[static_cast<std::size_t>(rank)].workspace.proj);
        }
        impl_->group.allreduce_sum(partials, static_cast<std::size_t>(hidden_count), device);
      }
      for (int rank = 0; rank < tp; ++rank) {
        impl_->group.bind(rank);
        RankSlot& slot = impl_->ranks[static_cast<std::size_t>(rank)];
        const TransformerBlockWeights& weights =
            slot.model.blocks()[static_cast<std::size_t>(layer)].weights();
        if (tp > 1 && config.use_bias) {
          add_bias(read_float(slot.workspace.proj), read_float(weights.proj_bias),
                   write_float(slot.workspace.proj), tokens, hidden, device, slot.workspace.stream());
        }
        add_residual(read_float(slot.workspace.state), read_float(slot.workspace.proj),
                     write_float(slot.workspace.state), hidden_count, device, slot.workspace.stream());
      }
    }

    RankSlot& root = impl_->ranks.front();
    impl_->group.bind(0);
    layer_norm(read_float(root.workspace.state), read_float(root.model.final_ln_weight()),
               read_float(root.model.final_ln_bias()), write_float(root.workspace.norm), tokens, hidden,
               config.layer_norm_eps, device, root.workspace.stream());
    const float* hidden_state = read_float(root.workspace.norm);
    std::int64_t rows = tokens;
    if (last_only) {
      gather_token(hidden_state, write_float(root.workspace.gathered), batch, seq, hidden, seq - 1, device,
                   root.workspace.stream());
      hidden_state = read_float(root.workspace.gathered);
      rows = batch;
    }
    {
#if defined(GPT2_HAS_NVTX)
      NvtxRange lm_head_range("lm_head");
#endif
      linear(rows, hidden, config.vocab_size, hidden_state, read_float(root.model.token_embedding()),
             write_float(logits), 1.f, 0.f, device, root.workspace.handle(), root.workspace.stream());
    }
    if (use_cache) {
      const int committed = cache_length + static_cast<int>(seq);
      for (RankSlot& slot : impl_->ranks) {
        slot.cache->commit(committed);
      }
    }
  } catch (...) {
    if (use_cache) {
      for (RankSlot& slot : impl_->ranks) {
        if (slot.cache) {
          slot.cache->invalidate();
        }
      }
    }
    throw;
  }
}

std::uint64_t TensorParallelSession::collective_count() const { return impl_->group.collective_count(); }

void TensorParallelSession::reset_collective_count() { impl_->group.reset_collective_count(); }

void TensorParallelSession::synchronize() const {
#if defined(GPT2_HAS_CUDA)
  if (impl_->device != Device::CUDA) {
    return;
  }
  for (int rank = 0; rank < size(); ++rank) {
    impl_->group.bind(rank);
    void* stream = impl_->group.stream(rank);
    if (stream == nullptr) {
      GPT2_CUDA_CHECK(cudaDeviceSynchronize());
    } else {
      GPT2_CUDA_CHECK(cudaStreamSynchronize(static_cast<cudaStream_t>(stream)));
    }
  }
#endif
}

std::size_t TensorParallelSession::workspace_bytes(int rank) const {
  check_rank(rank, size());
  return impl_->ranks[static_cast<std::size_t>(rank)].workspace.nbytes();
}

std::size_t TensorParallelSession::weight_bytes(int rank) const {
  const GPT2Model& ranked = model(rank);
  if (!ranked.has_weights()) {
    return 0;
  }
  return resident_weight_bytes(ranked);
}

std::size_t TensorParallelSession::cache_bytes(int rank) const {
  check_rank(rank, size());
  const KVCache* cache = impl_->ranks[static_cast<std::size_t>(rank)].cache.get();
  if (cache == nullptr || !cache->allocated()) {
    return 0;
  }
  return cache->k().nbytes() + cache->v().nbytes();
}

std::string TensorParallelSession::device_name(int rank) const {
  check_rank(rank, size());
#if defined(GPT2_HAS_CUDA)
  if (impl_->device == Device::CUDA) {
    cudaDeviceProp properties;
    std::memset(&properties, 0, sizeof(properties));
    GPT2_CUDA_CHECK(cudaGetDeviceProperties(&properties, devices()[static_cast<std::size_t>(rank)]));
    return properties.name;
  }
#endif
  return "cpu";
}

}  // namespace gpt2
