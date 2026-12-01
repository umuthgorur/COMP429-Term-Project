# COMP429-Term-Project

Multi-GPU GPT-2 inference engine using CUDA, cuBLAS, and NCCL with custom kernels, tensor parallelism, KV caching, and performance benchmarking. Developed for COMP429 – Parallel Programming, Fall 2026, Koç University.

P4 – Mini Multi-GPU AI Inference. Three students. The inference runtime is our own C++ and CUDA. PyTorch and Hugging Face are only for weight preparation, tokenization, reference outputs, and correctness checks.

## Objectives

Serve GPT-2 Small (124M parameters) on 1, 2, and 4 GPUs.

- Use cuBLAS for matrix multiplication.
- Write our own kernels for embedding, layer normalization, causal softmax, GELU, and sampling.
- Load pretrained GPT-2 weights and run a single-GPU forward pass first.
- Implement prefill and autoregressive decode with a KV cache.
- Match Hugging Face tokens one by one.
- Add Megatron-style tensor parallelism: shard attention heads, split the feed-forward layer column-wise then row-wise, and call `ncclAllReduce` once per attention block and once per feed-forward block.
- Keep only the local heads' KV cache on each GPU.
- Benchmark prefill throughput and per-token decode latency on 1, 2, and 4 GPUs at several batch sizes.
- Use Nsight Systems to measure NCCL all-reduce during decode, and explain when tensor parallelism stops helping.

## Technology

| Piece | Choice |
| --- | --- |
| Language | C++17 |
| GPU | CUDA C++17 |
| GEMM | cuBLAS |
| Multi-GPU | NCCL, optional until Phase 6 |
| Build | CMake |
| Scripts | Python, starting in Phase 1 |
| Cluster | Koç University VALAR, Slurm |
| Local editing | macOS |

Correctness comes before tuning. The first numerical path is FP32. The first token check is greedy argmax. Single-GPU code does not link NCCL.

## Directory structure

```
include/gpt2/     public headers
src/              host and runtime library sources
kernels/          CUDA kernels (smoke test only, for now)
tests/            host checks and the CUDA smoke test
benchmarks/       reserved for Phase 7
scripts/          reserved for the weight-export script
slurm/            job template
weights/          exported weights, not committed
results/          logs and Nsight traces, not committed
docs/             architecture notes
```

## Roadmap

| Phase | Status |
| --- | --- |
| 0. Project skeleton, config, interfaces, build, smoke test | Implemented. The GPU smoke test still has to be run on VALAR. |
| 1. Weight export and loading | Not started |
| 2. Custom kernels and unit tests | Not started |
| 3. Single-GPU forward | Not started |
| 4. Prefill, decode, KV cache | Not started |
| 5. Hugging Face token check | Not started |
| 6. Tensor parallelism and NCCL | Not started |
| 7. Benchmarks and Nsight Systems | Not started |
| 8. Report | Not started |

Component boundaries, the memory layout, and the tensor-parallel plan are in [docs/architecture.md](docs/architecture.md).

## What runs today

`gpt2_info` prints the GPT-2 Small configuration, checks tensor-parallel sizes 1, 2, and 4, and on a CUDA build lists visible GPUs and opens a cuBLAS handle. It does not load weights or generate tokens.

`gpt2_test_host` checks configuration, the parameter count (124,439,808 with tied embeddings), CPU tensor ownership, KV-cache indexing, and that unfinished entry points throw.

`gpt2_smoke` is built only with CUDA. It allocates device memory, launches a kernel, copies the result back, and checks it. That is an environment test, not a model test.

Unfinished work throws `gpt2::NotImplemented` with a phase number. Those functions do not return dummy logits.

## Build on a CUDA machine

Confirm the GPU first (`nvidia-smi`). Use that compute capability below. The example value `75` is compute capability 7.5, not a default for this project.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=75
cmake --build build -j
./build/gpt2_info
./build/gpt2_test_host
./build/gpt2_smoke
ctest --test-dir build --output-on-failure
```

`gpt2_info` exit codes:

| Code | Meaning |
| --- | --- |
| 0 | Configuration is valid. If this binary was built with CUDA, at least one GPU was listed and cuBLAS initialized. |
| 1 | Configuration, CUDA, or cuBLAS error. |
| 2 | CUDA was compiled in, but no GPU is visible (typical on a login node). |

An exit code of 0 from a binary built with `-DGPT2_ENABLE_CUDA=OFF` means the host program ran. It does not mean a GPU ran.

NCCL stays off until Phase 6:

```bash
cmake -S . -B build -DCMAKE_CUDA_ARCHITECTURES=75 -DGPT2_ENABLE_NCCL=ON
```

If `nvcc`, cuBLAS, or NCCL is missing, CMake stops with an error. The build does not install them. A configure that ran before `nvcc` was on `PATH` remembers that miss; delete the build directory and configure again after loading the CUDA module. A wrong `CMAKE_CUDA_ARCHITECTURES` often shows up later as `invalid device function` in `gpt2_smoke`.

`slurm/smoke.sbatch` is a template. Fill in the partition, account, GPU request, and module name after checking VALAR. Do not assume a Tesla T4, CUDA 12.6.3, or a four-GPU allocation.

## Build on macOS without CUDA

Local machines are for editing and for the host tests. GPU compilation happens on VALAR.

```bash
cmake -S . -B build-host -DGPT2_ENABLE_CUDA=OFF
cmake --build build-host -j
./build-host/gpt2_test_host
./build-host/gpt2_info
```

`gpt2_smoke` is not built in this mode. Configuring with the default `GPT2_ENABLE_CUDA=ON` fails until `nvcc` is on `PATH`.

## Environment checks still open

These have to be confirmed on VALAR before Phase 6 and before any performance claim:

- CUDA toolkit version and the module name to load.
- GPU model, compute capability, and whether a job can request 1, 2, and 4 GPUs.
- The Slurm partition, account, and `gres` syntax.
- Whether login nodes can see GPUs.
- Whether NCCL is installed, and whether that build expects MPI. The current plan is one process and one thread per GPU, without MPI.

## Weights

Do not commit checkpoints or raw weight dumps. `weights/` is gitignored except for `.gitkeep`. Nothing is downloaded in Phase 0.
