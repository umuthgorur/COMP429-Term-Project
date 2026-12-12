# Tensor parallelism

GPT-2 Small can run with tensor-parallel sizes 1, 2, and 4. Size 1 is the single-device path already checked against Hugging Face. Sizes 2 and 4 split attention heads and the feed-forward width across GPUs and sum the partial outputs with NCCL. This is not data parallelism: every rank sees the same tokens, and no rank holds a full copy of the attention or feed-forward weights during inference.

The CUDA and NCCL path is compiled and run on VALAR. A host-only build still runs the same sharding and the same sums in one thread, which is how the Mac tests the math. That host sum is not a stand-in for NCCL.

## Data parallelism and tensor parallelism

Data parallelism would give each GPU a different batch row and the same full weights, then average gradients. This project does inference only, and it does the other split. One request is partitioned inside each matrix multiply. The residual stream stays the full hidden size, 768, on every rank. After each all-reduce the hidden state on every rank is the same vector.

Four GPUs therefore do not imply a 4x speedup. Each forward still all-reduces the full `[batch, sequence, 768]` activation twice per layer. GPT-2 Small has 12 layers, so one forward does 24 all-reduces. Prefill has large GEMMs, so the split can hide some of that communication. Decode has sequence length 1, the GEMMs shrink, and the same 24 all-reduces still run. Communication can dominate, and 4 GPUs can be slower than 2. Measuring that is Phase 7. This phase only counts the collectives.

## What still rejects a tensor-parallel size

`WeightLoader::load`, `GPT2Model::forward`, `TransformerBlock::forward`, and `ParallelContext::allreduce_fp32` still throw phase 6 when the size is not 1. Those entry points are the ones the earlier tests call. A one-buffer all-reduce cannot be a real multi-GPU collective, so it stays unimplemented on purpose.

The working path is `InferenceEngine` constructed with an explicit size and device list:

```text
InferenceEngine(config, tensor_parallel_size, device_ids, device)
```

`--tp 1` does not use that session. It loads weights and generates exactly as before. `--tp 2` and `--tp 4` create one `TensorParallelSession`. The session owns one sharded `GPT2Model`, one workspace, one cuBLAS handle, and one KV cache per rank. `GPT2Model` is still the math; the session only schedules it so that every rank reaches an all-reduce together.

## Ranks and devices

Ranks are `0 .. tp-1`. Device ids are logical CUDA ids inside `CUDA_VISIBLE_DEVICES`, not physical PCI bus ids. The CLI uses `0 .. tp-1` of whatever devices the process can see. A 4-GPU allocation can still run `--tp 1` or `--tp 2`; those use the first one or two visible devices. Duplicate CUDA ids are rejected. There is no fallback to one GPU if NCCL or a device fails.

`ncclCommInitAll` creates one communicator per device in one process. No MPI. Each rank gets its own stream, and that rank's cuBLAS handle is bound to the stream. Cleanup is RAII: a failed init destroys whatever was created, and the destructor destroys communicators before streams, after selecting the matching device.

## Collective order

One host thread runs every rank. For each layer it:

1. Enqueues layer norm and local attention on every rank's stream.
2. Enqueues one grouped NCCL all-reduce of the attention partials.
3. Enqueues the full attention-output bias, the residual, layer norm, and the local feed-forward on every rank.
4. Enqueues one grouped all-reduce of the feed-forward partials.
5. Enqueues the full contraction bias and the residual.

`ncclGroupStart` / `ncclGroupEnd` wrap the per-rank `ncclAllReduce` calls. The thread does not synchronize a device until every rank has submitted that collective. The all-reduce is in place, `ncclSum`, `ncclFloat`, on the same stream as the GEMM that produced the buffer, so the collective waits for that GEMM without a host sync. The host does not copy hidden states between GPUs.

`TensorParallelGroup::collective_count` increments once per real sum when `tp > 1`. Size 1 returns immediately and does not count. A GPT-2 forward therefore counts 24. A 2-layer synthetic model counts 4. The counter is cumulative until `reset_collective_count`. Sampling does not add to it. The chosen token id is a small host copy from rank 0, then the same ids are fed to every rank on the next step. That copy is not one of the 24 all-reduces.

## Stored matrix layout

Weights are row-major `W[out_features, in_features]`. The linear op is `Y = X * W^T + bias`.

Column-parallel layers split output rows. Rank `r` owns `W[r * local_out : (r+1) * local_out, :]` and the same slice of the bias. Each rank writes its own outputs. There is no all-reduce after this GEMM.

| Parameter | Full shape | Local shape | Axis |
| --- | --- | --- | --- |
| `q`, `k`, `v` weight | `[768, 768]` | `[768/tp, 768]` | output rows, by head |
| `q`, `k`, `v` bias | `[768]` | `[768/tp]` | same rows |
| `fc` weight | `[3072, 768]` | `[3072/tp, 768]` | output rows |
| `fc` bias | `[3072]` | `[3072/tp]` | same rows |

Row-parallel layers split input columns. Rank `r` owns `W[:, r * local_in : (r+1) * local_in]`. Each rank produces a partial `[tokens, 768]`. All-reduce sums those partials. The full bias is added once after the sum, on every rank, because every rank keeps the replicated hidden state.

| Parameter | Full shape | Local shape | Axis |
| --- | --- | --- | --- |
| `attn_proj` weight | `[768, 768]` | `[768, 768/tp]` | input columns |
| `proj` weight | `[768, 3072]` | `[768, 3072/tp]` | input columns |
| `attn_proj` bias, `proj` bias | `[768]` | `[768]` | replicated, applied after the sum |

Heads are contiguous in the output dimension because `hidden = num_heads * head_dim`. Rank `r` owns heads `[r * local_heads, (r+1) * local_heads)`. Local sizes:

| tp | heads | Q/K/V rows | FFN width |
| --- | --- | --- | --- |
| 1 | 12 | 768 | 3072 |
| 2 | 6 | 384 | 1536 |
| 4 | 3 | 192 | 768 |

Anything else, including a hidden size that does not divide the parallel size, is rejected.

Replicated, not sharded: token embeddings, position embeddings, every LayerNorm, the two row-parallel biases, the final LayerNorm, and the tied LM head. The LM head is the token embedding. Each rank stores that matrix once. The loader may hold the full checkpoint in host memory while it slices. After `load_weights` returns, each GPU keeps only its shard plus the replicated tensors. Rank 0's resident bytes are smaller than the 497,759,232-byte checkpoint when `tp > 1`.

Adding a row-parallel bias on every rank before the sum would multiply that bias by the parallel size. Attention and feed-forward omit that bias when `tp > 1`. The session adds it after the all-reduce. At `tp == 1` the bias stays inside the original op, so the validated single-device math is unchanged. The shard test builds a partial sum both ways and checks that only the single add matches.

## Attention and feed-forward

The residual input is replicated. Each rank:

1. Applies the replicated layer norm.
2. Projects local Q, K, and V.
3. Reshapes to `[batch, local_heads, sequence, 64]`.
4. Scores, causal softmax, and the value mix stay on those heads.
5. Merges the local heads and applies the local `attn_proj` columns.
6. All-reduces, adds the full attention bias, then the residual.

The scale is `1/sqrt(64)`. It is not `1/sqrt(local_hidden)` and it is not divided by the parallel size. Q, K, V, and the scores are never gathered onto one GPU.

The feed-forward expansion is `768 -> 3072/tp`, plus the local bias, then the existing GELU. The contraction is `3072/tp -> 768`, then all-reduce, then the full bias, then the residual. The intermediate activation is not gathered.

Block order is unchanged: `X = X + Attention(LayerNorm1(X))`, then `X = X + FFN(LayerNorm2(X))`. After each all-reduce the hidden state matches across ranks. Rank 0 alone runs the final LayerNorm and the tied LM head. Other ranks stop at the last residual. Logits live on rank 0's device.

## KV cache and generation

Each rank stores only its heads:

```text
[layers, batch, local_heads, max_seq, head_dim]
```

Keys and values are separate. For FP32, batch 1, capacity 1024, one rank holds 72 MiB, 36 MiB, or 18 MiB at sizes 1, 2, and 4. The sum across ranks stays 72 MiB, plus allocator overhead. The printed `cache_bytes` value is the measured allocation. The 72/36/18 figures are the theoretical payload.

Prefill writes every prompt position. Decode writes only the new token. History is not recomputed. Every rank has the same logical length. The length is committed only after the forward succeeds, and a failure invalidates every rank. There is no NCCL traffic for K or V. Position ids are the same on every device.

Generation uses one prompt, one batch, and one stopping decision. Rank 0 samples, greedy or temperature, from its logits. The token ids are copied to the host and reused as the next input on every rank. Temperature draws are not taken independently per GPU. `max_new_tokens == 0` does not run the model. The cache length after a successful generate is `prompt_len + generated - 1` when any token was produced, because the last sampled token is not fed back. EOS and context-capacity checks are the same as the single-device engine.

## Numerical checks

Limits are unchanged: max absolute `5e-3`, mean absolute `2e-3`, relative `1e-3` with denominator `max(|reference|, 1)`, RMSE `2e-3`. Non-finite values fail. Greedy token ids must match. The reference is `tests/fixtures/generation/hf_generation.bin` for every parallel size. Expected coverage is 8 cases, 37 compared tokens, 8 exact sequences, 0 failures.

Reduction order can differ from the single-GPU GEMM. A mismatch is reported with the parallel size, step, token, errors, and the top-1 versus top-2 margin. Tolerances are not loosened to absorb it. Free-running logits are not compared after the histories diverge. Teacher forcing compares the full vocabulary row on the reference history.

On the host, the synthetic model with nonzero row-parallel biases matched tensor-parallel sizes 2 and 4 to size 1 with max absolute error 0. A quick CPU run of the real checkpoint at size 2 matched the same tokens as size 1. That does not validate NCCL.

## Build

Three configurations:

| CUDA | NCCL | What runs |
| --- | --- | --- |
| OFF | OFF | Host tests, including shard and synthetic sums |
| ON | OFF | Single-GPU CUDA. `--tp 2` throws because NCCL is required |
| ON | ON | Sizes 1, 2, and 4 |

NCCL is found from `-DNCCL_ROOT`, or from `NCCL_ROOT` / `NCCL_HOME` in the environment. On VALAR the module prefix is `/opt/ohpc/pub/libs/nccl/2.28.9-cuda12.9`. Use a separate `build-nccl` directory so the existing single-GPU `build/` stays intact.

Host tests are in the default CTest run. CUDA tests are labeled `gpu`. NCCL smoke tests and the CUDA synthetic test are labeled `multi_gpu`. `ctest -LE gpu` skips both, because the label filter is a substring. Inside a GPU allocation, `ctest -LE multi_gpu` runs the single-GPU CUDA tests and skips the 2-GPU and 4-GPU tests. A smoke test with fewer visible devices than `--gpus` exits nonzero. It is not a pass.

## Commands

Host:

```bash
cmake -S . -B build -DGPT2_ENABLE_CUDA=OFF
cmake --build build -j
ctest --test-dir build --output-on-failure
./build/gpt2_test_shard
./build/gpt2_test_tensor_parallel --device cpu
```

VALAR, from the repository root. Do not regenerate `weights/gpt2` or `tests/fixtures/generation/hf_generation.bin`.

```bash
module load cuda/12.9.1
module load cmake/3.29.2
module load nccl/2.28.9-cuda12.9
mkdir -p /scratch/ugorur22/tmp
export TMPDIR=/scratch/ugorur22/tmp TMP=$TMPDIR TEMP=$TMPDIR

hostname
nvidia-smi
nvidia-smi topo -m
echo "$CUDA_VISIBLE_DEVICES"

cmake -S . -B build-nccl \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=75 \
  -DGPT2_ENABLE_CUDA=ON \
  -DGPT2_ENABLE_NCCL=ON
cmake --build build-nccl -j 2
```

If CMake does not see the module, add `-DNCCL_ROOT=/opt/ohpc/pub/libs/nccl/2.28.9-cuda12.9`.

Two GPUs. The account limits below are proposed, not confirmed:

```bash
srun --partition=t4_ai --account=comx29 --qos=comx29 \
  --nodes=1 --ntasks=1 --cpus-per-task=4 \
  --gres=gpu:tesla_t4:2 --mem=12G --time=00:30:00 --pty bash
```

Four GPUs:

```bash
srun --partition=t4_ai --account=comx29 --qos=comx29 \
  --nodes=1 --ntasks=1 --cpus-per-task=4 \
  --gres=gpu:tesla_t4:4 --mem=16G --time=00:30:00 --pty bash
```

Inside the allocation, after the modules and `TMPDIR` exports:

```bash
ctest --test-dir build-nccl -LE multi_gpu --output-on-failure
./build-nccl/gpt2_test_nccl --gpus 2
./build-nccl/gpt2_test_tensor_parallel --device cuda --max-tp 2
./build-nccl/gpt2_validate_generation --weights weights/gpt2 \
  --reference tests/fixtures/generation/hf_generation.bin \
  --device cuda --tp 1 --results results/generation_validation_tp1.csv
./build-nccl/gpt2_validate_generation --weights weights/gpt2 \
  --reference tests/fixtures/generation/hf_generation.bin \
  --device cuda --tp 2 --results results/generation_validation_tp2.csv
./build-nccl/gpt2_generate --weights weights/gpt2 --device cuda --tp 2 \
  --tokens 15496,995 --max-new-tokens 20 --greedy
```

With four visible devices, also run:

```bash
./build-nccl/gpt2_test_nccl --gpus 4
./build-nccl/gpt2_test_tensor_parallel --device cuda --max-tp 4
./build-nccl/gpt2_validate_generation --weights weights/gpt2 \
  --reference tests/fixtures/generation/hf_generation.bin \
  --device cuda --tp 4 --results results/generation_validation_tp4.csv
./build-nccl/gpt2_generate --weights weights/gpt2 --device cuda --tp 4 \
  --tokens 15496,995 --max-new-tokens 20 --greedy
```

`slurm/test_tensor_parallel.sbatch` is the four-GPU script. `slurm/test_tensor_parallel_2gpu.sbatch` stops after the two-GPU checks. Neither script should be submitted until the interactive allocation is known to fit the account.

## Limitations

- Vocabulary is not split. Embeddings and the LM head are replicated, and only rank 0 forms logits.
- `WeightLoader::load` still refuses `tp != 1`. Distributed load goes through `InferenceEngine::load_weights`, which shards a temporary CPU model.
- The single-buffer `ParallelContext::allreduce_fp32` is still a no-op at size 1 and an error otherwise.
- Timing and Nsight Systems setup are in [benchmarking.md](benchmarking.md). A speedup is not a result until the VALAR correctness gates pass.
- NCCL is single-process and single-node. Device ids must be unique inside the visible set.
- Phase 7 timing and Nsight traces are not implemented. The collective counter is the only communication diagnostic, and it does not synchronize the device.
