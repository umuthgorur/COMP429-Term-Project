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
tests/            host checks, weight tests, and the CUDA smoke test
benchmarks/       reserved for Phase 7
scripts/          weight export and conversion checks
slurm/            VALAR job scripts
weights/          exported weights, not committed
results/          logs and Nsight traces, not committed
docs/             architecture notes and the weight format
```

## Roadmap

| Phase | Status |
| --- | --- |
| 0. Project skeleton, config, interfaces, build, smoke test | Implemented and validated on VALAR. |
| 1. Weight export and loading | Implemented. Checked locally and on VALAR, including CUDA load and readback. |
| 2. Custom CUDA primitives | Implemented. Host-tested locally and CUDA-tested on a VALAR Tesla T4. |
| 3. Single-GPU forward | Implemented and validated on VALAR, including the pretrained CUDA comparison. |
| 4. Prefill, decode, KV cache, generation | Implemented. CPU tests passed locally, including cached versus uncached logits. CUDA generation has not been compiled or run on VALAR. |
| 5. Hugging Face token check | Not started |
| 6. Tensor parallelism and NCCL | Not started |
| 7. Benchmarks and Nsight Systems | Not started |
| 8. Report | Not started |

Component boundaries, the memory layout, and the tensor-parallel plan are in [docs/architecture.md](docs/architecture.md).

## What runs today

`gpt2_forward` loads a weight directory and runs one uncached forward pass. It prints the logit shape, whether every logit is finite, and the top-k ids at the last position.

`gpt2_generate` loads the same directory and generates tokens with the KV cache. `--greedy` is deterministic. `--temperature` samples. `--time` prints diagnostic prefill and decode milliseconds, which are not a benchmark. A tensor-parallel size other than 1 still throws phase 6.

The cache layout, prefill, decode, and stopping rules are in [docs/generation_and_kv_cache.md](docs/generation_and_kv_cache.md).

The forward math is described in [docs/forward_pass.md](docs/forward_pass.md).

`gpt2_info` prints the GPT-2 Small configuration, checks tensor-parallel sizes 1, 2, and 4, and on a CUDA build lists visible GPUs and opens a cuBLAS handle.

`gpt2_test_host` checks configuration, the parameter count (124,439,808 with tied embeddings), CPU tensor ownership, KV-cache indexing, and that unfinished entry points throw.

`gpt2_test_weights` loads a tiny synthetic checkpoint from `tests/fixtures/tiny`. It checks shapes, the parameter count, checksums, sample values, and rejection of a bad file. It does not need the real GPT-2 weights.

`gpt2_check_weights` loads an exported GPT-2 Small directory, prints the configuration and checksums, and compares `samples.txt` with the loaded floats. `--device cuda` also copies every tensor back from the GPU and checks the checksum again. A load that skips samples is not a numerical check.

`gpt2_test_ops_host` checks embedding, layer norm, softmax, causal softmax, GELU, sampling, bias, residual, and GEMM against explicit formulas and `tests/fixtures/ops/reference.txt`.

`gpt2_test_forward_host` checks head layout, attention, the feed-forward network, one transformer block, and a two-layer synthetic model against `tests/fixtures/forward/synthetic.txt`.

`gpt2_test_kv_cache_host` checks cache indexing, a strided write into a buffer whose capacity is longer than the active sequence, prefill, a one-token append, and reset. `gpt2_test_generation_host` checks cached logits against the uncached forward and the generation loop. `gpt2_test_generation_full` is disabled in CTest. It loads `weights/gpt2` and repeats that comparison on the real checkpoint. The CUDA twins are built only with CUDA and carry the `gpu` label.

`gpt2_test_forward_cuda` is built only with CUDA. It runs that same suite on the device.

`gpt2_test_forward_full` is disabled in CTest. It loads `weights/gpt2` and compares short sequences with `tests/fixtures/forward/pretrained.bin`, which is generated locally and not committed.

`gpt2_test_ops_cuda` is built only with CUDA. It runs the same operations on the device and compares them with the CPU results, including a non-default stream and one reused cuBLAS handle.

`gpt2_smoke` is built only with CUDA. It allocates device memory, launches a kernel, copies the result back, and checks it. That is an environment test, not a model test.

## Phase 0 on VALAR

This was run on the cluster and passed before Phase 1:

- Rocky Linux 8.9, NVIDIA Tesla T4, compute capability 7.5, architecture 75
- CUDA toolkit 12.9.1, NVCC 12.9.86, driver 580.105.08
- GCC/G++ 8.5.0, CMake 3.29.2
- NCCL 2.28.9-cuda12.9 and Nsight Systems 2025.1.3 are installed. NCCL was not compiled or used. The passing build had `GPT2_ENABLE_NCCL=OFF`.
- Slurm partition `t4_ai`, account `comx29`, QoS `comx29`
- Modules: `cuda/12.9.1`, `cmake/3.29.2`. `nccl/2.28.9-cuda12.9` is available and was not required.
- `gpt2_info` succeeded, `gpt2_test_host` passed, `gpt2_smoke` passed, and CTest passed 2 of 2 tests.

The verified single-GPU request is `--gres=gpu:tesla_t4:1`. A 2-GPU or 4-GPU job has not been tested.

## Phase 1 weights

The unique FP32 parameter count is 124,439,808. The raw file is 497,759,232 bytes (497.76 MB, 474.7 MiB). Token embeddings are stored once and reused as the LM head. The format is described in [docs/weight_format.md](docs/weight_format.md).

Do not commit the download, the Hugging Face cache, the export directory, or a virtual environment. `weights/` stays gitignored.

### Python environment

Use a virtual environment. Do not install these packages into the system Python. The version ranges in `scripts/requirements.txt` were not executed on the macOS machine, so this README does not claim a tested pin. The exporter writes the versions it imported to `environment.txt` in the output directory.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r scripts/requirements.txt
python scripts/test_export_conversion.py
```

`test_export_conversion.py` does not download a model and does not import PyTorch. It checks the transpose, the QKV split, the shapes, and the parameter count on small matrices.

### Export

This downloads openai-community/gpt2 (about 500 MB of weights, plus the tokenizer) into the Hugging Face cache and writes another ~498 MB under `weights/gpt2`. Run it only when you want that download.

```bash
python scripts/export_weights.py --model openai-community/gpt2 --output weights/gpt2
```

Optional flags: `--revision <sha-or-tag>` and `--cache-dir hf_cache`. The script loads the model on CPU, in eval mode, with safetensors and remote code disabled. It rejects a checkpoint that is not GPT-2 Small.

### CPU validation

After a host build (see below):

```bash
./build-host/gpt2_test_host
./build-host/gpt2_test_weights
./build-host/gpt2_check_weights --weights weights/gpt2 --device cpu
```

`gpt2_check_weights` exits 0 only when every expected tensor is present, the unique count is 124,439,808, and the loaded FP32 bits match `samples.txt`. `--skip-samples` checks the file against itself and is not enough to claim the export is correct.

### Copy the export to VALAR

From the laptop, after the export exists:

```bash
rsync -a --info=progress2 weights/gpt2/ valar:~/comp429-term-project/weights/gpt2/
```

Replace `valar:` with the host you actually use. Do not put this directory in git. The tokenizer files travel with the weights so a later phase can use them. The C++ loader only reads `manifest.txt`, `weights.bin`, and `samples.txt`.

### CUDA validation on VALAR

```bash
module load cuda/12.9.1
module load cmake/3.29.2
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=75 \
  -DGPT2_ENABLE_CUDA=ON \
  -DGPT2_ENABLE_NCCL=OFF
cmake --build build -j
./build/gpt2_test_host
./build/gpt2_test_weights
ctest --test-dir build --output-on-failure
./build/gpt2_check_weights --weights weights/gpt2 --device cpu
./build/gpt2_check_weights --weights weights/gpt2 --device cuda
GPT2_WEIGHTS_DIR=weights/gpt2 GPT2_WEIGHTS_DEVICE=cpu ./build/gpt2_test_weights_full
GPT2_WEIGHTS_DIR=weights/gpt2 GPT2_WEIGHTS_DEVICE=cuda ./build/gpt2_test_weights_full
```

`ctest` on a CUDA build runs `host`, `weights`, `smoke`, and `weights_cuda`. `weights_full` is disabled because the real checkpoint is not in the repository. A login node with no GPU should use `ctest --test-dir build -LE gpu`. `slurm/check_weights.sbatch` runs the same checks on one T4. Set `WEIGHTS_DIR` before `sbatch`.

`--device cuda` allocates each tensor on the GPU, copies host to device, and copies it back to recompute the checksum. That is separate from the CPU check. Neither check runs a transformer layer.

That CUDA load was run on VALAR after the export above and passed, together with the manual full-checkpoint test on CPU and CUDA. Default CTest on the CUDA build passed 4 tests. `weights_full` stayed disabled and was invoked directly.

## Phase 2 primitives

The math building blocks are described in [docs/cuda_kernels.md](docs/cuda_kernels.md). The model still cannot run a forward pass.

Regenerate the small PyTorch fixture, then run the host tests:

```bash
.venv/bin/python scripts/generate_ops_reference.py tests/fixtures/ops/reference.txt
.venv/bin/python scripts/test_export_conversion.py
clang++ -std=c++17 -Wall -Wextra -Wpedantic -Werror -I include \
  -DGPT2_OPS_FIXTURE="$PWD/tests/fixtures/ops/reference.txt" \
  src/config.cpp src/tensor.cpp src/parallel_context.cpp src/kv_cache.cpp \
  src/weights.cpp src/weight_loader.cpp src/attention.cpp src/feed_forward.cpp \
  src/transformer_block.cpp src/model.cpp src/inference_engine.cpp \
  src/device_info.cpp src/ops_cpu.cpp src/ops_cuda_stub.cpp \
  tests/test_ops_host.cpp -o /tmp/gpt2_test_ops_host
/tmp/gpt2_test_ops_host
```

With CMake on a machine that has it:

```bash
cmake -S . -B build-host -DGPT2_ENABLE_CUDA=OFF
cmake --build build-host -j
./build-host/gpt2_test_host
./build-host/gpt2_test_weights
./build-host/gpt2_test_ops_host
```

On VALAR, from the repository root, either submit `slurm/test_ops.sbatch` or use the interactive allocation that matches it:

```bash
srun --partition=t4_ai \
  --account=comx29 \
  --qos=comx29 \
  --nodes=1 \
  --ntasks=1 \
  --cpus-per-task=2 \
  --gres=gpu:tesla_t4:1 \
  --mem=4G \
  --time=00:15:00 \
  --pty bash
```

Then:

```bash
module load cuda/12.9.1
module load cmake/3.29.2
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=75 \
  -DGPT2_ENABLE_CUDA=ON \
  -DGPT2_ENABLE_NCCL=OFF
cmake --build build -j 2
./build/gpt2_test_host
./build/gpt2_test_weights
./build/gpt2_test_ops_host
./build/gpt2_test_ops_cuda
ctest --test-dir build --output-on-failure
```

`ctest` on that build runs `host`, `weights`, `ops_host`, and the GPU-labeled `smoke`, `weights_cuda`, and `ops_cuda`. A login node should use `ctest --test-dir build -LE gpu`. NCCL stays off. The CUDA primitive tests have not been run yet, so Phase 2 is not marked validated on the GPU. The forward pass is still phase 3.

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

NCCL stays off until Phase 6. It is not required for Phase 1:

```bash
cmake -S . -B build -DCMAKE_CUDA_ARCHITECTURES=75 -DGPT2_ENABLE_NCCL=ON
```

If `nvcc`, cuBLAS, or NCCL is missing, CMake stops with an error. The build does not install them. A configure that ran before `nvcc` was on `PATH` remembers that miss; delete the build directory and configure again after loading the CUDA module. A wrong `CMAKE_CUDA_ARCHITECTURES` often shows up later as `invalid device function` in `gpt2_smoke`.

`slurm/smoke.sbatch` uses the partition, account, QoS, and modules from the Phase 0 run, with architecture 75. The `--gres` line is still commented because that string was not recorded.

## Build on macOS without CUDA

Local machines are for editing and for the host tests. GPU compilation happens on VALAR.

CMake was not on the Mac when Phase 0 was written. The host sources were compiled with `clang++ -std=c++17`. If CMake is installed:

```bash
cmake -S . -B build-host -DGPT2_ENABLE_CUDA=OFF
cmake --build build-host -j
./build-host/gpt2_test_host
./build-host/gpt2_test_weights
./build-host/gpt2_test_ops_host
./build-host/gpt2_info
```

`gpt2_smoke` and `gpt2_test_weights_cuda` are not built in this mode. Configuring with the default `GPT2_ENABLE_CUDA=ON` fails until `nvcc` is on `PATH`. GCC older than 9, including the VALAR GCC 8.5, needs `libstdc++fs` for `std::filesystem`. CMake adds that link. Apple Clang does not.

## Environment checks still open

Phase 0 answered the single-GPU toolchain questions above. These are still open before Phase 6 and before any performance claim:

- Whether a job can request 2 and 4 GPUs. One GPU uses `--gres=gpu:tesla_t4:1`.
- Whether login nodes can see GPUs.
- Whether the installed NCCL builds and communicates, and whether that build expects MPI. The current plan is one process and one thread per GPU, without MPI. NCCL has not been compiled into this project.

Phase 2 host tests passed on this Mac. The CUDA kernels in `kernels/` have not been compiled here. Do not treat a passing host primitive test as a GPU result, and do not treat either as a GPT-2 forward pass.
