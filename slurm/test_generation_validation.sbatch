#!/bin/bash
# Phase 5 Hugging Face token-by-token validation on one Tesla T4.
# Submit from the repository root:
#   sbatch slurm/test_generation_validation.sbatch
#
# weights/gpt2 and tests/fixtures/forward/pretrained.bin are already on VALAR.
# Copy tests/fixtures/generation/hf_generation.bin from the machine that ran
# scripts/generate_generation_reference.py. Do not regenerate the weights.

#SBATCH --job-name=gpt2-validate
#SBATCH --partition=t4_ai
#SBATCH --account=comx29
#SBATCH --qos=comx29
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --gres=gpu:tesla_t4:1
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --output=results/test-generation-validation-%j.out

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
./build/gpt2_test_generation_full --weights weights/gpt2 --device cuda \
  --hf-reference tests/fixtures/generation/greedy_smoke.txt
./build/gpt2_validate_generation --weights weights/gpt2 \
  --reference tests/fixtures/generation/hf_generation.bin \
  --device cuda --results results/generation_validation.csv
./build/gpt2_generate --weights weights/gpt2 --device cuda \
  --tokens 15496,995 --max-new-tokens 20 --greedy
