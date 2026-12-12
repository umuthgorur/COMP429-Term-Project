# Benchmarking and profiling

`gpt2_benchmark` times the existing `InferenceEngine`. It does not contain a second GPT-2. Tensor-parallel sizes 2 and 4 use the same session and NCCL path as generation. Phase 6 has not been signed off on VALAR. A row is eligible for a speedup only when that configuration has passed the correctness gates and `--correctness-status passed` was set. Until then the latency columns are diagnostics, not an accepted scaling result.

CPU timings on a Mac are not comparable to Tesla T4 timings.

## What is timed

Each measured region uses `std::chrono::steady_clock`. The engine is synchronized before the clock starts and after the region returns. Synchronization happens only once every rank has already submitted its work. The normal `forward` and `generate` paths do not call this barrier.

On one GPU the barrier is `cudaDeviceSynchronize` on that device. On several GPUs it is `cudaStreamSynchronize` on each rank's stream, after `forward` has enqueued every collective. A CUDA event on one GPU is not compared with an event on another GPU.

| Region | Included | Excluded |
| --- | --- | --- |
| Prefill | Cached forward of the whole prompt, including the host-to-device token copy inside that forward, then the barrier. Last-token logits are produced and not sampled. | Weight load, warmup, sampling |
| Decode | `decode-steps` teacher-forced one-token forwards. History stays in the KV cache. The reported latency is the total divided by the step count, not by the batch size. | The prefill that filled the cache, sampling |
| Generation | `InferenceEngine::generate`: prefill, later decode steps, greedy sampling, the host token copy, and EOS checks. Throughput uses the tokens actually produced. | Weight load |

Teacher-forced decode uses deterministic ids that are never the EOS id, so every TP size does the same number of steps. That mode is labeled `teacher_forced_decode` on the terminal. Generation is separate and keeps EOS enabled. If two TP sizes stop on different tokens or produce different counts, the summary marks the comparison `invalid_output` and leaves the speedup blank.

Warm-up iterations run the same three regions and are not written as measurements. Weights, communicators, and scratch buffers stay allocated across iterations. The logical cache is reset between them. Loading, CSV writing, and Nsight export are outside the clocks.

One prefill or decode forward at TP greater than 1 must count `2 * num_layers` all-reduces (24 for GPT-2 Small). TP=1 must count zero. A mismatch fails that iteration. The generation count is `24` times the number of forwards, which is the longest row's generated length. Initialization and the host copy of the chosen token are not part of that count.

The logical all-reduce payload for one collective is `batch * sequence * 768 * 4` bytes per rank. Decode uses sequence 1. That number is not the bytes NCCL moves on the wire, and it does not assume a ring or a tree.

## Workloads

Quick smoke: batch 1, prompt 16, 4 decode steps, 1 warm-up, 2 iterations.

Full matrix, for each requested TP size: batches 1, 2, and 4; prompts 16, 64, and 256; 32 decode steps; 2 warm-up runs; 5 measured runs.

Extended adds three extra points per TP size: batch 8 with prompt 64, prompt 512 with batch 1, and 64 decode steps with prompt 64. A point that exceeds context length or GPU memory is written with `status=error`. It is not dropped and it is not timed as zero.

The same seed and token-id formula are used for every TP size. Input ids never equal EOS.

## Statistics

Samples that are not finite are rejected. For `n` finite samples the summary stores the mean, the median, the minimum, the maximum, the sample standard deviation (`n - 1`, blank when `n < 2`), and a nearest-rank P95: sort ascending and take index `ceil(0.95 * n) - 1`. With five runs that index is the maximum. P95 here is a description of a small sample, not a tail-latency estimate.

Speedup against the matching TP=1 workload is `median_latency(TP=1) / median_latency(TP=P)`. Efficiency is `100 * speedup / P`. Prefill, decode, and generation are computed separately. Different batch sizes or prompt lengths are never paired. If the TP=1 row is missing, the speedup is left blank. A speedup below 1 is a valid result. It is not filled in unless `correctness_status` is `passed` and the generated lengths and stop reasons match.

## Memory

The memory CSV is separate from the timing CSV. Per rank it records weight bytes, KV-cache bytes, and workspace bytes after the prefill allocation, plus their sum. `theoretical_kv_bytes` is `2 * layers * local_heads * max_seq_len * head_dim * 4 * batch`. For batch 1 and capacity 1024 that is 72, 36, and 18 MiB at TP=1, 2, and 4. Those figures are the formula, not a measured result. Replicated embeddings keep the weight bytes from falling as `1 / TP`. Workspace bytes are the scratch used by that prefill, not a device-wide `cudaMemGetInfo` delta.

## Profiling

NVTX ranges are compiled only with `-DGPT2_ENABLE_NVTX=ON`. Otherwise the range type is empty and the host build does not need NVTX. The ranges are `prefill`, `decode`, `generation`, `transformer_layer_N`, `attention`, `attention_allreduce`, `feed_forward`, `ffn_allreduce`, `lm_head`, `sampling`, and `synchronization`. An all-reduce range covers the host submission. The GPU kernels show up separately in the Nsight trace. Do not add those kernel times across ranks and divide by the wall clock: the ranks overlap.

Nsight Systems on VALAR was previously 2025.1.3. The profile script asks for `cuda,nvtx,osrt,cublas,nccl` and, if that command fails, retries with `cuda,nvtx`. It does not request privileged GPU performance counters. A profiled process is slower than an unprofiled benchmark. Keep the `.nsys-rep` files and do not paste those times into the benchmark CSV.

The analysis script does not invent a communication-overhead percentage. It writes `communication_overhead_skipped.txt` until a profile report supplies a per-rank interval or a union of intervals, with the denominator stated.

## CSV

Raw rows, one per iteration, use the header from `benchmark_raw_header()`. Summary rows use medians and leave speedup blank when the comparison is not accepted. Memory rows are a third file. Empty fields mean the measurement was not taken. Failed iterations keep `status=error` and `error_message`.

`dataset=measured` is a real run. `dataset=synthetic` is the fixture under `tests/fixtures/benchmarks/` and is only for testing the analysis script.

## Reproduction

Host smoke, after a host build:

```bash
./build/gpt2_benchmark --weights weights/gpt2 --device cpu --suite quick --tp 1 \
  --output results/benchmarks/raw/cpu-quick.csv \
  --summary results/benchmarks/summary/cpu-quick.csv \
  --memory-output results/benchmarks/raw/cpu-quick-memory.csv
```

VALAR uses `build-nccl` and the scripts in `slurm/`. Load `cuda/12.9.1`, `cmake/3.29.2`, and `nccl/2.28.9-cuda12.9`, and set `TMPDIR=/scratch/ugorur22/tmp`. Run the correctness commands in the Slurm script before any `--correctness-status passed` benchmark. If four GPUs cannot be allocated, `benchmark_1gpu.sbatch` and `benchmark_2gpu.sbatch` still cover TP=1 and TP=2. Do not compare those with a TP=4 run from a different node without recording that split.

Figures, only from a measured CSV whose correctness gate passed:

```bash
python scripts/analyze_benchmarks.py \
  --raw results/benchmarks/raw/scaling-full.csv \
  --memory results/benchmarks/raw/scaling-memory-full.csv \
  --output-dir results/figures
```

## Hypothesis, not a result

A long prefill does more GEMM work per all-reduce, so extra GPUs can help. A single-token decode still all-reduces the full hidden state 24 times, so the same GPUs can be slower than one GPU. Whether that happens on these T4s is what the matrix is for. No speedup is claimed here.

## Limits

Phase 6 multi-GPU execution is still awaiting VALAR confirmation, including the constructor argument-order fix. Four-GPU Slurm access is unverified. Extended batch and prompt points may not fit in 15 GiB. Nsight may be missing from the default module set. The benchmark does not change the model math, the precision, or the Hugging Face tolerances.
