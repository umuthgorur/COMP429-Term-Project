# Evidence and status

Head revision inspected again on 21 December 2026: `f78ef7c` (13 December 2026), “Refactor inference code and clean up repository for final submission”. That commit is the Phase 7.5 cleanup. No new VALAR log appeared under `results/` since the mid-demo pack was first written. Local CPU validation CSVs are still present and are still not GPU results.

The presentation is now an individual talk by Umut Hikmet Görür. The slides do not assign phases to people, and this note does not infer authorship from Git.

Phase 8 has no commit and no report.

## Status used on the slides

| Phase | Slide label | Why |
| --- | --- | --- |
| 0–5 | Validated | Documented VALAR checks for setup, weights, kernels, the single-GPU forward, generation, and the Hugging Face comparison. The detailed Phase 5 counts below are the historical T4 run supplied for this talk. |
| 6 | Implemented — validation pending | `TensorParallelSession`, sharding, and NCCL launches are in the tree. `docs/benchmarking.md` still says the multi-GPU path is awaiting VALAR confirmation, including the constructor fix. No NCCL log is in the repository. |
| 7 | Implemented — validation pending | `gpt2_benchmark`, CSV analysis, NVTX, and Nsight/Slurm scripts exist. No accepted GPU timing CSV is in `results/`. |
| 7.5 | Implemented — validation pending | Cleanup is commit `f78ef7c`. No VALAR regression log after that commit is in the tree. |
| 8 | Planned | Named in `docs/architecture.md` as the report. Not started. |

Phase ownership is not shown on the slides. The progress slide reports phase status only.

## Model facts

Source: `include/gpt2/config.hpp`, `ModelConfig` defaults, and `parameter_count`.

- Vocabulary 50,257. Context 1,024. Hidden 768. Layers 12. Heads 12. Head size 64. Feed-forward 3,072. Layer-norm epsilon `1e-5`. GELU is the tanh approximation. Embeddings are tied.
- Unique parameter count used by the loader check: 124,439,808.
- Supported parallel widths: 1, 2, and 4 (`require_supported_tensor_parallel_size`).
- Local sizes from `local_num_heads`, `local_hidden_size`, and `local_intermediate_size`: at 2 GPUs, 6 heads, hidden slice 384, feed-forward 1,536; at 4 GPUs, 3 heads, 192, and 768.

## Single-GPU path

- Export and load: `scripts/export_weights.py`, `src/weight_loader.cpp`, `docs/weight_format.md`. Checkpoint revision recorded in `docs/generation_validation.md`: `openai-community/gpt2` at `607a30d783dfa663caf39e06633721c8d4cfcd7e`.
- Kernels: `kernels/embedding.cu`, `layer_norm.cu`, `softmax.cu`, `gelu.cu`, `elementwise.cu`, `sampling.cu`, `layout.cu`. cuBLAS: `kernels/cublas_gemm.cu` (`cublasSgemm` and `cublasSgemmStridedBatched`).
- Forward: `src/model.cpp`, `src/transformer_block.cpp`, `src/attention.cpp`, `src/feed_forward.cpp`.
- Cache and generation: `src/kv_cache.cpp`, `src/inference_engine.cpp`. `GPT2Model::forward` still rejects a parallel size other than 1. Sizes 2 and 4 go through `TensorParallelSession::forward`.

## Tensor parallelism

Source: `src/tensor_parallel.cpp`, `src/shard.cpp`, `docs/tensor_parallelism.md`.

- Column-parallel (row slices, bias on the shard, no AllReduce): Q, K, V, and the feed-forward expansion.
- Row-parallel (column slices, AllReduce, full bias after the sum when size > 1): attention projection and feed-forward contraction.
- Replicated: embeddings, both layer norms, the row-parallel biases, the final layer norm, and the tied output head. The output head runs on rank 0.
- Two grouped in-place `ncclAllReduce` calls per layer when size > 1. Size 1 does not call NCCL.
- Constructor still copies the device vector: `group(static_cast<int>(devices.size()), devices)` in `TensorParallelSession`. The loops over `{1, 2, 4}` in `src/main.cpp` and `tests/test_tensor_parallel.cpp` use a named array.

The VALAR CPU failure at size 2, after size 1 had passed, is recorded as a real earlier result. The repair is in the source. This repository has no later VALAR log that shows the repaired test passing. Do not say that it passed on the cluster.

## Benchmarks

Source: `src/benchmark.cpp`, `src/benchmark_main.cpp`, `docs/benchmarking.md`, `slurm/benchmark_*.sbatch`, `slurm/profile_tensor_parallel.sbatch`.

- Clocks start and stop with a device or stream barrier. Weight load and warm-up are outside the measurement.
- Speedup is written only when correctness status is `passed` and the token counts and stop reasons match the one-GPU run.
- `slurm/benchmark_env.sh` builds NVTX off unless the profiling script passes `ON`.

No `results/benchmarks/` CSV from a GPU is in the tree. The Mac quick smoke from the cleanup pass is a CPU timing and is not cited on the slides.

## Numbers on slide 5

These are the historical Phase 5 figures supplied for the demo. They are not recomputed from a file in this checkout.

- CPU CTest 7/7. Active CPU and GPU CTest 13/13.
- Hugging Face cases 8/8. Greedy tokens 37/37.
- Max absolute error 0.000610352. Max mean absolute error 0.000503083. Max relative error 7.70284e-06. Max RMSE 0.000503547.
- Limits, from `docs/generation_validation.md`: max absolute `5e-3`, mean absolute `2e-3`, relative `1e-3` with denominator `max(|reference|, 1)`, RMSE `2e-3`.

The chart’s bar lengths are those measurements divided by those limits: 12.2%, 25.2%, 0.77%, and 25.2%. That division is labeled on the figure. It is not an extra experiment.

**Missing evidence:** the raw VALAR console log for the 8/8 run is not in the repository. The slide attributes it as a historical one-T4 result and says it is not a retest of `f78ef7c`.

## Local CPU files that are not the slide result

These CSVs are host runs. The `device` column is `cpu`. They do not record a git revision or a GPU name. They are not a substitute for the T4 table.

| File | What it contains |
| --- | --- |
| `results/generation_validation_cpu_tp1_full.csv` | 37 token rows, 7 case ids with tokens, all `token_match=1`, max absolute error 0.000701904. The zero-token case does not appear as a row. |
| `results/generation_validation_cpu.csv` | Same 37 rows and the same max absolute error. |
| `results/generation_validation_cpu_tp2.csv` | Quick CPU subset at parallel size 2. 11 token rows, all matched, max absolute error 0.000240326. This is an in-process host sum, not NCCL. |
| `results/generation_validation_cpu_tp4.csv` | Quick CPU subset at size 4. 11 token rows, all matched, max absolute error 0.000270844. Same caveat. |
| `results/generation_validation_cpu_review.csv` | Quick CPU subset at size 1 from the cleanup pass. 11 rows, max absolute error 0.000228882. |

`tests/fixtures/benchmarks/synthetic_raw.csv` is a fixture for the analysis script. It is not a measurement.

## Environment

Taken from `docs/benchmarking.md` and `docs/tensor_parallelism.md`: VALAR, Tesla T4, CUDA 12.9.1, NCCL 2.28.9 at `/opt/ohpc/pub/libs/nccl/2.28.9-cuda12.9`, C++17, FP32, Slurm, Nsight Systems previously observed as 2025.1.3. Four-GPU account limits are described there as unverified. The slides do not claim a four-GPU allocation has been granted.

## Final date

No final presentation date appears in the repository or the template. The timeline on slide 6 stops at ordered work after 22 December and says the date is awaiting confirmation.
