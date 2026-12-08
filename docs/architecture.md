# Architecture

This document records the component boundaries and the tensor rules the three of us will share. Phase 1 can load weights. Phase 2 can run the individual math primitives. Phase 3 runs a single-device forward pass. Phase 4 fills the KV cache and generates tokens on one device. Multi-GPU execution is still a later phase.

## Implemented in Phase 0

- `ModelConfig` holds GPT-2 Small hyperparameters, checks them, and checks tensor-parallel sizes 1, 2, and 4.
- `Tensor` owns one contiguous CPU or CUDA buffer. Copies are disabled. The destructor frees the buffer.
- `ParallelContext` stores the tensor-parallel size, rank, and CUDA device id. A one-GPU all-reduce is a no-op. A multi-GPU all-reduce throws `NotImplemented`.
- `KVCache` describes the per-rank cache shape. Phase 4 allocates it on CPU or CUDA, appends projected keys and values, and tracks one logical length for every layer.
- `Attention`, `FeedForward`, `TransformerBlock`, `GPT2Model`, and `InferenceEngine` construct real objects. The forward methods are Phase 3. `InferenceEngine::generate` is Phase 4 and still rejects tensor-parallel sizes other than 1.
- `gpt2_info` prints the configuration and, on a CUDA build, queries devices and creates a cuBLAS handle.
- `gpt2_smoke` allocates a device buffer, writes it from a kernel, and checks the copy back to the host.

Phase 0 was validated on VALAR with CUDA enabled and NCCL disabled: `gpt2_info`, `gpt2_test_host`, `gpt2_smoke`, and CTest (2 tests).

## Implemented in Phase 1

- `scripts/export_weights.py` writes a GPT-2 Small directory. The conversion (Conv1D transpose and QKV split) happens in Python. The C++ loader does not transpose.
- `WeightLoader::load` reads `manifest.txt` and `weights.bin`, checks the config, names, shapes, offsets, and FNV-1a checksums, and allocates one `Tensor` per stored parameter.
- `GPT2Model` owns `wte`, `wpe`, and the final LayerNorm. Each `TransformerBlock` owns its own `TransformerBlockWeights`. `lm_head_weight()` returns the token embedding. There is one allocation for that matrix.
- `gpt2_check_weights` loads a real GPT-2 Small export on CPU or CUDA and compares `samples.txt`.
- Host tests use `tests/fixtures/tiny`. They do not download GPT-2.

Tensor parallel sizes 2 and 4 still throw phase 6 from `WeightLoader::load`, from `allreduce_fp32`, and from the forward pass. No weights are sharded.

Phase 1 was checked on the Mac and on VALAR. The export is `openai-community/gpt2` revision `607a30d783dfa663caf39e06633721c8d4cfcd7e`: 196 tensors, 124,439,808 parameters, 497,759,232 bytes. CPU and CUDA loads, including GPU readback, passed. Default CTest on that CUDA build passed 4 tests. The full-checkpoint test stays disabled in CTest and was run manually on both devices.

## Implemented in Phase 2

`include/gpt2/ops.hpp` is the primitive interface. CPU code is always compiled. CUDA kernels are compiled only with `GPT2_ENABLE_CUDA=ON` and live under `kernels/`. A host-only build links stubs that throw if a CUDA device is requested.

The operations are embedding lookup, layer norm, softmax, causal softmax, GPT-2 `gelu_new`, greedy argmax, temperature sampling, bias add, residual add, and a cuBLAS row-major GEMM. Definitions, launch geometry, and the GEMM transpose convention are in [cuda_kernels.md](cuda_kernels.md).

These functions take caller-owned buffers. They do not read the KV cache. Host tests compare them with a double-precision formula and with a small PyTorch fixture. The CUDA primitive tests passed on a VALAR Tesla T4. This Mac cannot compile them.

## Implemented in Phase 3

`GPT2Model::forward` runs token and position embeddings, every pre-norm block, the final LayerNorm, and the tied LM head. `Attention::forward` and `FeedForward::forward` are the two branches inside a block. The math, layouts, workspace, and tolerances are in [forward_pass.md](forward_pass.md).

A forward with `tensor_parallel_size` other than 1 throws phase 6. A null cache is the uncached forward. A non-null cache is prefill or decode. There is no NCCL call.

The CUDA forward path was validated on a VALAR Tesla T4 on December 2, 2026. The largest pretrained absolute error was `1.93e-3`, and all four last-position top-1 ids matched the Hugging Face reference.

## Planned

| Phase | Work |
| --- | --- |
| 3 | Single-GPU forward. Validated on VALAR, including the pretrained CUDA logits. |
| 4 | Prefill, autoregressive decode, KV cache, greedy and temperature sampling. Validated on a VALAR Tesla T4 on December 6, 2026. |
| 5 | Token-by-token comparison with Hugging Face. The reference and the CPU checks are local. The CUDA comparison runs on VALAR. |
| 6 | Megatron-style tensor parallelism and NCCL. |
| 7 | Prefill throughput, decode latency, and an Nsight Systems trace of all-reduce. |
| 8 | Report and final cleanup. |

## Phase 0 interface changes

- `WeightLoader::load` now returns `LoadReport` and takes a `Device`. An empty directory is still rejected. A missing directory throws `std::runtime_error`, not `NotImplemented`.
- `GPT2Model` and `TransformerBlock` are move-only because they own `Tensor`s. `adopt_loaded_weights` and `set_weights` are the only ways to install parameters.
- `Shape` can be built from a `std::vector<int64_t>` as well as an initializer list. Rank and dimension checks are the same.
- A failed load that happens before `adopt_loaded_weights` leaves a previously loaded model unchanged. The loader builds a complete `ModelWeights` first, and a checksum or shape error destroys those temporary tensors.

PyTorch and Hugging Face stay outside the inference binary. They are for weight export, tokenization, reference tokens, and comparison scripts.

## Components

`ModelConfig` is a plain value. Kernels and layers should read widths from it instead of repeating `768` or `3072`. `gpt2_small()` returns the defaults. `validate(tp)` is required after any edit. `parameter_count` counts tied embeddings once and is a guard against a silent shape mistake: GPT-2 Small is 124,439,808 parameters under the rules in `src/config.cpp`.

`Tensor` is a buffer, not a math library. There is no slicing, broadcasting, or operator overloading. Rank is at most 8. A default `Shape` has rank 0 and zero elements; a scalar is `Shape{1}`.

`ParallelContext` is move-only so that Phase 6 can store one NCCL communicator without copying it. The model does not store a context. Callers pass it into `forward`. The engine owns one context. This project does not add data parallelism or pipeline parallelism, so the NCCL world size will equal the tensor-parallel size.

`GPT2Model` owns 12 `TransformerBlock`s. Each block owns one `Attention` and one `FeedForward`. `InferenceEngine` owns the model, the context, and the KV cache used by `generate`. A direct `GPT2Model::forward` still accepts a caller-owned cache, or a null cache for the uncached baseline. `WeightLoader` writes parameters into the model. The load does not call NCCL. Tensor parallel size must be 1.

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

cuBLAS stores matrices column-major. `gemm` swaps operands so our buffers stay row-major:

```
C_row[M, N] = A_row[M, K] @ B_row[K, N]
```

is the column-major product `C^T = B^T @ A^T`. For a weight stored as `[out, in]`, the call uses `B = W` and `N = out`. Attention scores use `gemm_strided_batched` with the same convention. Do not call `cublasSgemm` ad hoc with a private layout.

Phase 0 computation is FP32. INT32 is only for token ids.

### Hugging Face GPT-2 weight conversion (Phase 1)

The on-disk layout is documented in [weight_format.md](weight_format.md). Short version: one little-endian FP32 `weights.bin`, plus `manifest.txt` with names, shapes, offsets, lengths, and checksums.

Hugging Face stores `c_attn`, `c_fc`, and `c_proj` in Conv1D layout `[in_features, out_features]`. `scripts/export_weights.py` transposes those matrices to `[out, in]` before writing them. It does not transpose `wte`, `wpe`, LayerNorm parameters, or biases. It splits fused `c_attn` after the transpose into separate Q, K, and V. GPT-2 concatenates them as `[Q | K | V]`, each of width `hidden`, not interleaved by head. The loader checks the resulting names and shapes. It does not transpose again.

Stored tensors:

- `wte` `[vocab, hidden]`, `wpe` `[max_seq, hidden]`
- `ln_f.weight`, `ln_f.bias` `[hidden]`
- per layer `block.NN`: `ln_1`, `q`, `k`, `v`, `attn_proj`, `ln_2`, `fc`, `proj`, each with `.weight` and `.bias`

`fc.weight` is `[intermediate, hidden]`. `proj.weight` is `[hidden, intermediate]`. `attn_proj.weight`, `q.weight`, `k.weight`, and `v.weight` are `[hidden, hidden]`. `wte` is already `[vocab, hidden]`, which is the LM-head layout `[out, in]`. `GPT2Model::lm_head_weight()` returns that same buffer. The file does not store a second copy, and it does not store a transpose of `wte`.

Column-parallel matrices keep the shard axis as dimension 0, so a future rank can take a contiguous row range. Row-parallel matrices keep the shard axis as the last dimension. Phase 1 does not slice them.

GELU for numerical checks is the OpenAI / Hugging Face `gelu_new` tanh approximation, not the erf form. The exact formula will live in one kernel in Phase 2. The exporter only checks that the checkpoint says `gelu_new`. It does not apply GELU.

## KV cache

Each of K and V is one buffer:

```
[num_layers, batch, num_local_heads, max_seq_len, head_dim]
```

`num_local_heads = num_heads / tensor_parallel_size`. A rank does not allocate the other ranks' heads. `KVCacheLayout::offset` is the host-side index of that layout. `write_cached_heads` uses the same order. At tensor-parallel size 1, `num_local_heads` is 12. Phase 6 will pass 6 or 3 without changing this layout.

`tokens_cached` starts at 0 and is one length for every layer. `allocate(device)` zeroes both buffers. `reset` sets the length back to 0 and zeroes the bytes, so a later read cannot see the previous entries. The forward writes positions `[tokens_cached, tokens_cached + new_tokens)` in every layer and commits the new length once, after the launches have been submitted. A thrown error during that forward invalidates the cache until `reset`. The math and the stream contract are in [generation_and_kv_cache.md](generation_and_kv_cache.md).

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
