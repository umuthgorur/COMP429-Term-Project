# Optional live demonstration

I present this alone. Use a demo only if a terminal is already open, and keep it under half a minute. The spoken talk is already under five minutes without a demo. Do not depend on a multi-GPU allocation.

The commands assume a CMake build and an already exported `weights/gpt2`. On the Mac host build, the binaries were in `build/host/`. On VALAR, use `build/` for single-GPU CUDA and `build-nccl/` when NCCL is enabled.

Do not regenerate `weights/gpt2` or `tests/fixtures/generation/hf_generation.bin` during the talk.

## 1. Configuration

```bash
./build/gpt2_info
```

Say: GPT-2 Small, tensor-parallel sizes 1, 2, and 4, and that the multi-GPU VALAR checks are still pending. A host-only build reports no CUDA device. That is expected on a laptop.

## 2. Greedy generation on CPU

```bash
./build/gpt2_generate --weights weights/gpt2 --device cpu \
  --tokens 15496,995 --max-new-tokens 20 --greedy
```

This shows weight load, prefill, the KV cache, and sampling. It is not the Hugging Face proof. Do not run `--tp 2` or `--tp 4` in the talk.

## 3. Short correctness check

```bash
./build/gpt2_validate_generation --weights weights/gpt2 \
  --reference tests/fixtures/generation/hf_generation.bin \
  --device cpu --quick --tp 1
```

`--quick` is the short case list. The historical 8/8 and 37/37 result was the full file on one Tesla T4.

## Do not run during the talk

- `gpt2_benchmark` as a speedup. A CPU time is not a T4 result, and a GPU time without a passed correctness gate is not an accepted scaling number.
- `gpt2_test_nccl` or validation at `--tp 2` or `--tp 4`, unless the room machine has those GPUs and an NCCL build.
- Any `sbatch` script.

## If one CUDA GPU is available

```bash
./build/gpt2_validate_generation --weights weights/gpt2 \
  --reference tests/fixtures/generation/hf_generation.bin \
  --device cuda --tp 1 --quick
```

Describe this as a spot check of the current binary, not as a replacement for the recorded full-file T4 run.
