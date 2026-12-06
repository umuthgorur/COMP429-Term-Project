#!/bin/bash
# Phase 4 KV cache and generation on one Tesla T4.
# Submit from the repository root:
#   sbatch slurm/test_generation.sbatch
#
# weights/gpt2 and tests/fixtures/forward/pretrained.bin are already on VALAR.
# Do not regenerate them. An optional Hugging Face greedy file, if copied to
# tests/fixtures/generation/greedy_smoke.txt, is checked by the full test.

#SBATCH --job-name=gpt2-generate
#SBATCH --partition=t4_ai
#SBATCH --account=comx29
#SBATCH --qos=comx29
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --gres=gpu:tesla_t4:1
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=results/test-generation-%j.out

set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-$PWD}"
mkdir -p results /scratch/ugorur22/tmp
export TMPDIR=/scratch/ugorur22/tmp
export TMP=$TMPDIR
export TEMP=$TMPDIR

module load cuda/12.9.1
module load cmake/3.29.2

cmake -S . -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=75 \
  -DGPT2_ENABLE_CUDA=ON \
  -DGPT2_ENABLE_NCCL=OFF
cmake --build build -j 2

ctest --test-dir build -LE gpu --output-on-failure
./build/gpt2_test_ops_cuda
./build/gpt2_test_forward_cuda
./build/gpt2_test_kv_cache_cuda
./build/gpt2_test_generation_cuda
GPT2_WEIGHTS_DIR=weights/gpt2 GPT2_WEIGHTS_DEVICE=cuda ./build/gpt2_test_weights_full
./build/gpt2_test_forward_full --weights weights/gpt2 \
  --reference tests/fixtures/forward/pretrained.bin --device cuda
HF_ARGS=()
if [[ -f tests/fixtures/generation/greedy_smoke.txt ]]; then
  HF_ARGS=(--hf-reference tests/fixtures/generation/greedy_smoke.txt)
fi
./build/gpt2_test_generation_full --weights weights/gpt2 --device cuda "${HF_ARGS[@]}"
./build/gpt2_generate --weights weights/gpt2 --device cuda \
  --tokens 15496,995 --max-new-tokens 8 --greedy --time
