#!/bin/bash
# Load an exported GPT-2 Small directory on one T4 and compare it with samples.txt.
# Submit from the repository root after the weights are on the cluster filesystem:
#   export WEIGHTS_DIR=/path/to/gpt2
#   sbatch slurm/check_weights.sbatch
#
# Partition, account, and QoS match the Phase 0 single-GPU validation.
# A four-GPU allocation has not been tested.

#SBATCH --job-name=gpt2-weights
#SBATCH --partition=t4_ai
#SBATCH --account=comx29
#SBATCH --qos=comx29
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:tesla_t4:1
#SBATCH --time=00:30:00
#SBATCH --output=results/check-weights-%j.out

set -euo pipefail

if [[ -z "${WEIGHTS_DIR:-}" ]]; then
  echo "Set WEIGHTS_DIR to the exported model directory." >&2
  exit 1
fi

cd "${SLURM_SUBMIT_DIR:-$PWD}"
mkdir -p results

module load cuda/12.9.1
module load cmake/3.29.2

cmake -S . -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=75 \
  -DGPT2_ENABLE_CUDA=ON \
  -DGPT2_ENABLE_NCCL=OFF
cmake --build build -j

./build/gpt2_test_host
./build/gpt2_test_weights
./build/gpt2_check_weights --weights "${WEIGHTS_DIR}" --device cpu
./build/gpt2_check_weights --weights "${WEIGHTS_DIR}" --device cuda
GPT2_WEIGHTS_DIR="${WEIGHTS_DIR}" GPT2_WEIGHTS_DEVICE=cpu ./build/gpt2_test_weights_full
GPT2_WEIGHTS_DIR="${WEIGHTS_DIR}" GPT2_WEIGHTS_DEVICE=cuda ./build/gpt2_test_weights_full
