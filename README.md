# COMP429 Term Project

P4 – Mini Multi-GPU AI Inference. This repository is a GPT-2 inference library for COMP429/529 Parallel Programming at Koç University, written by three students. The goal is to run pretrained GPT-2 Small in C++ and CUDA, with custom kernels, cuBLAS, a KV cache, and Megatron-style tensor parallelism across 1, 2, and 4 GPUs.

## Implementation

The single-GPU path is implemented. It loads exported GPT-2 Small weights, runs the transformer forward pass, stores keys and values in a KV cache, and generates tokens with greedy or temperature sampling. Matrix multiplies use cuBLAS. Embedding, layer norm, causal softmax, GELU, and sampling are custom kernels. The same model code builds for CPU and CUDA. A host-only build replaces the CUDA calls with stubs.

Tensor-parallel sizes 2 and 4 split attention heads and the feed-forward layer across GPUs and sum the partial outputs with NCCL. Size 1 is the single-device path. The CUDA and NCCL path is for VALAR; this Mac only builds the host code. The split and the all-reduces are in the tensor-parallelism note. `gpt2_benchmark` times prefill, cached decode, and generation. Phases 6 and 7 are implemented. Their VALAR runtime checks are still pending, and multi-GPU timings count only after those checks pass. PyTorch and Hugging Face export weights and check results. They are not part of the inference runtime.

## Project Structure

```
include/gpt2/   public headers
src/            library and command-line programs
kernels/        CUDA kernels
tests/          host and GPU tests
scripts/        weight export and small Python checks
slurm/          cluster job scripts
docs/           design notes
weights/        exported weights, not committed
```

## Build and Run

Host-only build:

```bash
cmake -S . -B build -DGPT2_ENABLE_CUDA=OFF
cmake --build build -j
ctest --test-dir build --output-on-failure
./build/gpt2_generate --weights weights/gpt2 --device cpu \
  --tokens 15496,995 --max-new-tokens 20 --greedy
./build/gpt2_benchmark --weights weights/gpt2 --device cpu --suite quick --tp 1 \
  --output results/benchmarks/raw/cpu-quick.csv
```

CUDA build. Set the architecture to the GPU you have. 75 is compute capability 7.5.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=75 \
  -DGPT2_ENABLE_CUDA=ON -DGPT2_ENABLE_NCCL=OFF
cmake --build build -j
./build/gpt2_forward --weights weights/gpt2 --device cuda --tokens 15496,995
./build/gpt2_generate --weights weights/gpt2 --device cuda \
  --tokens 15496,995 --max-new-tokens 20 --greedy
```

Create `weights/gpt2` with `scripts/export_weights.py` first. That directory is not in git.

## Documentation

- [Architecture](docs/architecture.md)
- [Weight format](docs/weight_format.md)
- [CUDA kernels](docs/cuda_kernels.md)
- [Forward pass](docs/forward_pass.md)
- [Generation and KV cache](docs/generation_and_kv_cache.md)
- [Generation validation](docs/generation_validation.md)
- [Tensor parallelism](docs/tensor_parallelism.md)
- [Benchmarking](docs/benchmarking.md)
