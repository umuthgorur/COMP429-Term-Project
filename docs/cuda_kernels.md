# CUDA primitives

Phase 2 adds the operations Phase 3 will call. It does not run a transformer forward pass. The host entry points live in `include/gpt2/ops.hpp`. CPU implementations are in `src/ops_cpu.cpp` and are what the Mac tests run. The CUDA kernels are compiled only when `GPT2_ENABLE_CUDA=ON`.

Every kernel returns without synchronizing. A test that reads device memory calls `cudaStreamSynchronize` on the stream it passed in. `stream == nullptr` is the default stream. There is no process-wide cuBLAS handle.

Storage is row-major FP32, except token ids, which are INT32. Reductions that feed a normalization accumulate in FP64 inside the block, then store FP32. That is still an FP32 activation; the extra precision is only the sum.

Out-of-range embedding ids are handled on the device. If the token id or the position id is out of range, that output row is all zeros and neither table is read for it. The normal call does not copy ids back to the host. `validate_embedding_ids` is a separate host scan and throws. Do not pass it device pointers.

Non-finite softmax inputs are not supported and may produce non-finite output. A causal row with no valid keys is defined: it is all zeros, not NaN.

## Embedding

```
output[b, s, h] = wte[token_ids[b, s], h] + wpe[position, h]
```

`position` is `position_ids[b, s]` when that pointer is set. Otherwise it is `position_offset + s`. Prefill uses offset 0. A decode step passes the absolute position as `position_offset` and a sequence length of 1.

Shapes: token ids `[B, S]`, `wte` `[V, H]`, `wpe` `[max_seq, H]`, output `[B, S, H]`. A token outside `[0, V)` or a position outside `[0, max_seq)` makes that `[H]` row exactly zero. The other id is not applied.

The grid is a 1D stride over `B * S * H` with 256 threads. Consecutive threads take consecutive `h`, so a warp loads a contiguous span of one embedding row. The kernel does not alias its output with either table.

## LayerNorm

For each row of length H:

```
mean = sum(x) / H
variance = sum((x - mean)^2) / H
y = gamma * (x - mean) / sqrt(variance + epsilon) + beta
```

The variance is the population variance. GPT-2 Small uses `epsilon = 1e-5`. H does not have to be a power of two; 768 is the shape that matters.

One block owns one row and strides across H with 256 threads. Each pass reduces through warp shuffles into 32 shared doubles, then one warp finishes the sum. The first pass is the mean. The second is the centered sum of squares. A negative variance from rounding is clamped to zero before the reciprocal square root. The row is stored only after both passes, so `output` may alias `input`. `gamma` and `beta` must not alias the output.

## Softmax

```
softmax(x_i) = exp(x_i - max(x)) / sum_j exp(x_j - max(x))
```

One block per row, 256 threads, strided loads when the row is wider than the block. The max uses warp `fmax` and shared memory. The sum of exponentials is FP64. `output` may alias `input`. Width 0 throws. A valid row is finite and non-empty; its probabilities should sum to about 1.

## Causal softmax

Scores and output are `[batch, heads, query_len, key_len]`.

```
valid = (key_offset + k) <= (query_offset + q)
```

The kernel multiplies a valid score by `scale` before the max and the exp. Masked positions are left out of both reductions and stored as exact `0`. GPT-2's scale is `attention_scale(head_dim) = 1/sqrt(head_dim)`. Callers pass that scale once. Do not also scale the scores beforehand.

Offsets are absolute positions, not a triangle on the local indices. Query offset 10 and key offset 0 with one query and 11 keys attends to keys 0 through 10. A local triangle on that rectangular row would have kept only key 0. A row whose keys are all in the future is stored as zeros.

The block mapping matches plain softmax: one block per query row, stride over the key length. In-place on the score buffer is safe because the writes happen after the reductions.

## GELU

```
GELU(x) = 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
```

`sqrt(2/pi)` is the constant `0.7978845608028654`. This is Hugging Face `gelu_new` / `approximate="tanh"`, not the erf GELU and not ReLU. The launch is a 256-thread grid-stride over the element count. `output` may alias `input`. The build does not turn on fast-math.

## Sampling

Greedy argmax reads `[batch, vocab]` and writes `[batch]` INT32 ids. One block per batch row strides across the vocabulary. The reduction keeps the larger logit, and on an equal logit it keeps the lower index. Vocabulary 50257 uses the same kernel as a 4-wide row.

Categorical sampling draws `softmax(logits / temperature)`. Temperature must be finite and greater than zero; `0` is rejected and is not turned into argmax. The uniform number comes from `sample_uniform(seed, step, batch)` in `include/gpt2/detail/rng.hpp`, a SplitMix64 mix mapped into `(0, 1]`. The same function runs on the host and the device. Changing `step` or the batch index changes the draw. The kernel splits the row into contiguous chunks, scans those chunk masses in shared memory, and the chunk that contains the draw walks its own ids. CPU and CUDA both implement that inverse CDF, but they do not have to return the same id for a large vocabulary because the scan grouping differs. Tests for the random path check reproducibility and the distribution, not a lockstep token sequence.

## Bias and residual

```
output[row, column] = input[row, column] + bias[column]
output[i] = left[i] + right[i]
```

Both are 256-thread grid-stride elementwise kernels. Bias output may alias the input and must not alias the bias vector. Residual output may alias either input. The bias is a full row. At tensor-parallel size greater than 1 the session calls this on the full hidden vector after the all-reduce. This kernel does not call NCCL.

## cuBLAS row-major GEMM

`CublasHandle` owns one `cublasHandle_t`, sets `CUBLAS_DEFAULT_MATH`, and is created once. `gemm` points that handle at the stream for the call. It does not allocate or copy.

`linear` is the GPT-2 projection:

```
Y[tokens, out] = alpha * X[tokens, in] * W[out, in]^T + beta * Y
```

`gemm` is the general form `C[m, n] = alpha * op(A) * op(B) + beta * C`, all row-major. `Transpose::No` means A is `[m, k]` and B is `[k, n]`. `Transpose::Yes` means A is stored `[k, m]` and B is stored `[n, k]`.

cuBLAS computes in column-major order. A row-major buffer of shape `[rows, cols]` is the column-major transpose with leading dimension `cols`. The wrapper swaps the operands and sets the transpose flags so the column-major product is `C^T`. For the linear case that is:

```
cublasSgemm(handle, T, N, out, tokens, in, &alpha, W, in, X, in, &beta, Y, out)
```

`W` row-major `[out, in]` viewed as column-major with leading dimension `in`, then transposed, is `W` as `[out, in]`. `X` row-major `[tokens, in]` viewed as column-major is `X^T`. The product is `(X W^T)^T`, which occupies the same memory as row-major `Y`. `beta == 0` does not read `C`. A zero `k` with a nonzero beta writes `beta * C` and does not read A or B.

Square or symmetric matrices hide a swapped transpose. The host test uses a 2×3 times 4×3 weight whose rows are not permutations of each other, and a 2×2 product with an explicit transpose on A.

## Forward pass

Phase 3 calls these primitives from `GPT2Model::forward`. Head layout and strided batched GEMM were added for attention. The forward contract is in [forward_pass.md](forward_pass.md). KV-cache updates, the decode loop, and NCCL are later phases. `gemm_strided_batched` uses the same operand swap as `cublasSgemm`, then `cublasSgemmStridedBatched`.
