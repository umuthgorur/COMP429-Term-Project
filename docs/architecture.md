# Architecture

Phase 0 records the component boundaries and the tensor rules the three of us will share. It does not run GPT-2. Sections below say whether a behavior exists now or is planned.

## Implemented in Phase 0

- `ModelConfig` holds GPT-2 Small hyperparameters, checks them, and checks tensor-parallel sizes 1, 2, and 4.
- `Tensor` owns one contiguous CPU or CUDA buffer. Copies are disabled. The destructor frees the buffer.
- `ParallelContext` stores the tensor-parallel size, rank, and CUDA device id. A one-GPU all-reduce is a no-op. A multi-GPU all-reduce throws `NotImplemented`.
- `KVCache` describes the per-rank cache shape and can allocate it on a CUDA build. It does not fill the cache.
- `WeightLoader`, `Attention`, `FeedForward`, `TransformerBlock`, `GPT2Model`, and `InferenceEngine` construct real objects. Their compute entry points throw `NotImplemented` with a phase number. `InferenceEngine::generate` checks the request before throwing.
- `gpt2_info` prints the configuration and, on a CUDA build, queries devices and creates a cuBLAS handle.
- `gpt2_smoke` allocates a device buffer, writes it from a kernel, and checks the copy back to the host.

## Planned

| Phase | Work |
| --- | --- |
| 1 | Export Hugging Face GPT-2 weights to raw FP32 files and load them. |
| 2 | Kernels for embedding, layer norm, causal softmax, GELU, and sampling, with unit tests. |
| 3 | Single-GPU forward pass over a full sequence. |
| 4 | Prefill, autoregressive decode, KV cache updates. Greedy argmax for the first correctness checks. |
| 5 | Token-by-token comparison with Hugging Face. |
| 6 | Megatron-style tensor parallelism and NCCL. |
| 7 | Prefill throughput, decode latency, and an Nsight Systems trace of all-reduce. |
| 8 | Report and final cleanup. |

PyTorch and Hugging Face stay outside the inference binary. They are for weight export, tokenization, reference tokens, and comparison scripts.

## Components

`ModelConfig` is a plain value. Kernels and layers should read widths from it instead of repeating `768` or `3072`. `gpt2_small()` returns the defaults. `validate(tp)` is required after any edit. `parameter_count` counts tied embeddings once and is a guard against a silent shape mistake: GPT-2 Small is 124,439,808 parameters under the rules in `src/config.cpp`.

`Tensor` is a buffer, not a math library. There is no slicing, broadcasting, or operator overloading. Rank is at most 8. A default `Shape` has rank 0 and zero elements; a scalar is `Shape{1}`.

`ParallelContext` is move-only so that Phase 6 can store one NCCL communicator without copying it. The model does not store a context. Callers pass it into `forward`. The engine owns one context. This project does not add data parallelism or pipeline parallelism, so the NCCL world size will equal the tensor-parallel size.

`GPT2Model` owns 12 `TransformerBlock`s. Each block owns one `Attention` and one `FeedForward`. `InferenceEngine` owns the model and the context. `KVCache` stays outside the model so a forward pass can be tested with or without a cache. Phase 4's `generate` will own the cache for the request. `WeightLoader` will write parameters into the model in Phase 1; the single-GPU load must not call NCCL.

Planned call sequence:

```
InferenceEngine::generate
  bind_device
  WeightLoader::load          (once, before generate)
  allocate KVCache for the batch
  prefill prompt tokens
  for each new token:
    model forward of the latest token, reading and extending the cache
    greedy argmax (validation) or the sampling kernel
```

`GPT2Model::forward` will do:

```
token embedding + position embedding
for each block:
  residual = x
  x = x + Attention(LayerNorm(x))
  x = x + FeedForward(LayerNorm(x))
final LayerNorm
tied LM head -> logits
```

GPT-2 is pre-norm: LayerNorm is inside the residual branch, not after the add. Dropout is off during inference. Biases exist on both linears and both LayerNorms.

## Tensor layout

Row-major. The last dimension is contiguous.

Activations and logits:

- hidden states: `[batch, seq, hidden]`
- token ids: `[batch, seq]`, dtype `INT32`
- logits: `[batch, seq, vocab]`, dtype `FP32`

Weights are stored as `[out_features, in_features]`, which is the PyTorch `nn.Linear` layout. A matrix-vector step is `y = x @ W^T` with `W` shaped `[out, in]`.

cuBLAS stores matrices column-major. The planned GEMM wrapper will swap operands so our buffers can stay row-major:

```
C_row[M, N] = A_row[M, K] @ B_row[K, N]
```

is the column-major product `C^T = B^T @ A^T`. For a weight stored as `[out, in]`, the call uses `B = W` and `N = out`. That wrapper does not exist yet. Do not call `cublasSgemm` ad hoc with a private layout.

Phase 0 computation is FP32. INT32 is only for token ids.

### Hugging Face GPT-2 weight conversion (Phase 1)

Hugging Face stores `c_attn`, `c_fc`, and `c_proj` in Conv1D layout `[in_features, out_features]`. The loader must transpose those matrices into `[out, in]`. The loader must also split fused `c_attn` into separate Q, K, and V. GPT-2 concatenates them as `[Q | K | V]`, each of width `hidden`, not interleaved by head.

Planned files, one raw little-endian FP32 array per tensor, plus a text manifest of name, shape, and filename:

- `wte` `[vocab, hidden]`, `wpe` `[max_seq, hidden]`
- `ln_f_weight`, `ln_f_bias` `[hidden]`
- per layer: `ln_1_*`, `q_*`, `k_*`, `v_*`, `attn_proj_*`, `ln_2_*`, `fc_*`, `proj_*`

`fc_weight` is `[intermediate, hidden]`. `proj_weight` is `[hidden, intermediate]`. `attn_proj_weight` is `[hidden, hidden]`. Q, K, and V weights are each `[hidden, hidden]`. The LM head is the transpose of `wte` when `tie_word_embeddings` is true; it is not a second copy.

GELU for numerical checks is the OpenAI / Hugging Face `gelu_new` tanh approximation, not the erf form. The exact formula will live in one kernel in Phase 2.

## KV cache

Each of K and V is one buffer:

```
[num_layers, batch, num_local_heads, max_seq_len, head_dim]
```

`num_local_heads = num_heads / tensor_parallel_size`. A rank does not allocate the other ranks' heads. `KVCacheLayout::offset` is the host-side index of that layout. Device kernels in Phase 4 should use the same order.

`tokens_cached` starts at 0. `allocate` is explicit, zeroes both buffers, and uses the current CUDA device. `reset` clears the token count and zeroes memory if the buffers exist. Nothing writes token keys or values yet.

## Tensor parallelism (Phase 6)

Supported widths are only 1, 2, and 4. For GPT-2 Small that is 12, 6, or 3 local heads, and a feed-forward width of 3072, 1536, or 768. The residual hidden size stays 768 on every rank. It does not have to be divided by the tensor-parallel size. Vocabulary size 50257 is not divisible by 2 or 4, so the first design replicates token embeddings, position embeddings, the final LayerNorm, and the tied LM head. There is no vocabulary parallelism unless we change this decision later.

Attention:

- Column-parallel Q, K, and V. Each rank holds `local_heads` slices of each matrix, split by head. Do not cut the fused `[Q | K | V]` axis into equal contiguous chunks; that mixes the tail of Q with the start of K.
- Scores, causal softmax, and the attention output for those heads stay local. No NCCL call inside the head loop.
- Row-parallel attention projection. Each rank holds columns of `attn_proj` that match its heads (`[hidden, hidden / tp]`).
- One `allreduce` sums the partial projection across ranks.

Feed-forward:

- Column-parallel first linear, local shape `[intermediate / tp, hidden]`, then GELU on the local activations.
- Row-parallel second linear, local shape `[hidden, intermediate / tp]`.
- One `allreduce` sums the partial outputs.

That is two all-reduces per layer: one after attention, one after the feed-forward block. Twelve layers make 24 all-reduces per token. The payload of each all-reduce is the full activation `[batch, seq, hidden]`, not a per-head shard.

Biases:

- Column-parallel biases are sharded like the outputs and added before GELU or before attention.
- Row-parallel biases are full `hidden` vectors. Add them once, after the all-reduce, not inside the partial GEMM. Adding them on every rank would scale the bias by the tensor-parallel size.

When `tensor_parallel_size == 1`, skip NCCL entirely. `allreduce_fp32` already returns without touching the buffer in that case. The build flag `GPT2_ENABLE_NCCL` stays off for single-GPU work. Phase 6 may turn it on; a multi-GPU all-reduce today throws rather than reporting success.

Planned launch style, to be confirmed on VALAR: one process, one thread per GPU, single-node NCCL (`ncclCommInitAll` or an equivalent unique-id init). MPI is not part of the stack. If the cluster NCCL build requires MPI, we will revisit this before writing the communicator setup.

## When tensor parallelism may stop helping

This is a hypothesis for Phase 7, not a measurement.

Splitting a GEMM reduces arithmetic per GPU and adds an all-reduce of the full hidden state. During prefill the sequence is long, so the GEMMs are large and compute can hide the 24 all-reduces. During decode each step has sequence length 1, the GEMMs shrink to `batch * hidden * hidden`, and the same 24 all-reduces still run. Tensor parallelism stops improving latency when all-reduce time exceeds the saved GEMM time. That crossover shows up first at small batches. Four GPUs move less math per rank and spend more time in NCCL than two GPUs, so 4-GPU decode can be slower than 2-GPU decode even when 2-GPU decode is faster than one GPU. The Nsight Systems trace should show all-reduce gaps on the decode timeline before we treat that as a result.

## Build assumptions

- C++17 and CUDA C++17, CMake, cuBLAS, optional NCCL.
- `CMAKE_CUDA_ARCHITECTURES` is required. The build does not default to a GPU model.
- Login nodes may compile and still see zero GPUs. `gpt2_info` returns status 2 in that case. `gpt2_smoke` requires a visible device.
- Library CUDA calls throw `std::runtime_error` through `GPT2_CUDA_CHECK`. The info program reports probe failures instead of inventing devices.
- One stream per GPU, overlap, and tuned kernels are Phase 7. Phase 0 uses the default stream inside the smoke kernel only.
