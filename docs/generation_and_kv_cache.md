# Generation and the KV cache

Phase 4 generates tokens on one device. The uncached `GPT2Model::forward` from Phase 3 is unchanged when the cache pointer is null. A cache does not recompute keys and values for positions that are already stored.

Tensor-parallel size other than 1 still throws phase 6. The cache stores `num_local_heads`, which is 12, 6, or 3 for sizes 1, 2, and 4. This phase only runs size 1, so every head is local. There is no NCCL call.

## Prefill and decode

`GPT2Model::forward` with a cache does one of two things.

- The cache length is 0. The input is `[batch, S]`. This is prefill. Every layer projects Q, K, and V for those S tokens, writes K and V at positions `0 .. S-1`, and runs causal attention inside the prompt. The length becomes S.
- The cache length is P and the input is `[batch, 1]`. This is decode. Every layer projects Q, K, and V for that one token, writes them at position P, and attends to keys `0 .. P`. The length becomes P+1.

A non-empty cache rejects a sequence longer than one. Explicit position ids are rejected. The new token's position is the cache length. Prefill therefore uses positions `0 .. S-1`, and the next decode uses position S. The uncached forward still accepts explicit position ids and a position offset.

The logits of prefill at the last prompt position are the distribution for the first new token. Generation samples that token before any decode. It does not run an extra forward to "start" the cache.

## What the cache holds

Each of K and V is one FP32 buffer:

```
[num_layers, batch, num_local_heads, max_seq_len, head_dim]
```

These are the attention projections, not embeddings and not Q. The index is

```
((((layer * batch + row) * heads + head) * max_seq_len + token) * head_dim + dim)
```

`max_seq_len` is the allocated stride. The logical length T can be shorter. The first T rows of a head are contiguous, but the next head still begins at `max_seq_len * head_dim`, not at `T * head_dim`. Attention reads that prefix with a strided GEMM. It does not copy the history into a packed temporary.

Bytes for both buffers:

```
2 * num_layers * batch * num_local_heads * max_seq_len * head_dim * 4
```

GPT-2 Small, batch 1, capacity 1024, tensor-parallel size 1: 75,497,472 bytes (72 MiB). The constructor uses checked multiplication. A request whose prompt plus new tokens would pass `max_seq_len` is rejected. `max_new_tokens == 0` returns the prompt and does not run the model.

`reset` sets the length to 0 and zeroes the bytes. Old positions are not readable after that. `allocate` is explicit and is not repeated on each token. `generate` reuses the buffer when the next request has the same batch and device.

Every layer sees the same length. The model commits `P + Q` once, after the embedding, the blocks, the final norm, and the LM head have been submitted. It does not increment the length inside the layer loop. If any of those calls throws, the cache is invalidated (`tokens_cached() < 0`) until `reset`. On CUDA, a later asynchronous error is reported when the caller synchronizes. The length has already moved, and the caller should `reset` before trusting the buffer. Kernels use the stream on `ForwardRequest`. `generate` uses the default stream. Copying the sampled ids back to the host synchronizes that stream. There is no device synchronize after each block. Host token pointers passed into a copy must stay alive until that copy returns; the engine keeps them in local vectors for the duration of the call.

## Attention shapes

For a decode step the shapes are

```
Q:       [batch, heads, 1, head_dim]
K, V:    [batch, heads, P+1, head_dim]   stored with stride max_seq_len
scores:  [batch, heads, 1, P+1]          inside a row of width max_seq_len
context: [batch, heads, 1, head_dim]
```

Scores are `Q K^T` with GEMM alpha 1. `causal_softmax` multiplies by `1/sqrt(head_dim)` once. The query offset is P and the key offset is 0, so the single query can see every cached key, including itself. A square mask of width 1 would have hidden those keys. The same GEMM reads V. The output projection, residual, second LayerNorm, and feed-forward then run on the new token only.

The score buffer is allocated at width `max_seq_len` for decode and reused as P grows. Prefill uses a packed `[S, S]` score buffer. The uncached path still allocates `[S, S]`.

## Generation

`InferenceEngine::generate` owns the cache for the request.

```
reset cache
logits = prefill(prompt)          # last position only
for each new token:
    next = sample(logits)
    append next to that row's output
    stop the row on EOS, if enabled
    if more tokens are required:
        logits = decode(next or the filler)
```

The sampled token that ends the loop is not passed through the model. It is part of the returned text and it is not in the cache. `cache_tokens` is the number of tokens the model has consumed. For `max_new_tokens == 1` that is the prompt length.

Greedy sampling is the Phase 2 argmax. The lowest id wins a tie. Temperature sampling is the Phase 2 inverse-CDF kernel. The same seed and step repeat on one backend. CPU and CUDA are not required to draw the same id. Neither is claimed to match Hugging Face sampling.

EOS is 50256 for GPT-2 Small. An EOS inside the prompt does not stop the request. `--no-eos` keeps going until `max_new_tokens`. In a batch, prompts must have equal length. A finished row is not extended in the result. The engine feeds token 0 for that row so the rectangle stays dense. Token 0 is not returned as generated text. The shared cache length still advances on those steps. Ragged prompts are rejected.

## Correctness

Cached prefill and each teacher-forced decode are compared with an uncached forward of the same tokens. The CPU loops match per output element. On this Mac the synthetic and pretrained comparisons were bitwise equal (`max_abs 0`). For prompt `15496, 995`, greedy CPU generation produced `11 314 1101 407`, which matched a local Hugging Face greedy run of the same revision. CUDA can choose a different cuBLAS kernel when the GEMM shape changes with the cache length. The synthetic test allows absolute and relative error `1e-4`, the same ceiling as the Phase 3 synthetic fixture and not a change to it. The pretrained cached-versus-uncached test allows absolute `1e-3`, relative `1e-4`, and mean absolute `2e-4`. Those limits are tighter than the Phase 3 Hugging Face limits and were fixed before the VALAR run. Greedy token ids are required to match exactly.

## CLI

```
./build/gpt2_generate --weights weights/gpt2 --device cpu \
  --tokens 15496,995 --max-new-tokens 20 --greedy --time
```

`--temperature 0.8 --seed 1` selects sampling. `scripts/decode_tokens.py --tokens 15496,995` prints text from the local tokenizer and does not run a network. `scripts/generate_greedy_reference.py` writes a few Hugging Face greedy ids when the checkpoint is already cached. The larger token-by-token comparison is in [Generation validation](generation_validation.md).

## Tensor-parallel cache

Sizes 2 and 4 store only the local heads and all-reduce the row-parallel projections. See [tensor_parallelism.md](tensor_parallelism.md). Timing is in [benchmarking.md](benchmarking.md). The single-GPU CUDA generation path was checked on a VALAR Tesla T4 on December 6, 2026. The multi-GPU run is still pending.
