#!/bin/bash
# Phase 2 CUDA primitive tests on one Tesla T4.
# Submit from the repository root:
#   sbatch slurm/test_ops.sbatch
#
# This does not load the 498 MB checkpoint. The full weight test stays manual.

#SBATCH --job-name=gpt2-ops
#SBATCH --partition=t4_ai
#SBATCH --account=comx29
#SBATCH --qos=comx29
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --gres=gpu:tesla_t4:1
#SBATCH --mem=4G
#SBATCH --time=00:15:00
#SBATCH --output=results/test-ops-%j.out

set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-$PWD}"
mkdir -p results

module load cuda/12.9.1
module load cmake/3.29.2

cmake -S . -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=75 \
  -DGPT2_ENABLE_CUDA=ON \
  -DGPT2_ENABLE_NCCL=OFF
cmake --build build -j 2

./build/gpt2_test_host
./build/gpt2_test_weights
./build/gpt2_test_ops_host
./build/gpt2_test_ops_cuda
ctest --test-dir build -L gpu --output-on-failure
