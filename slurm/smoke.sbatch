#!/bin/bash
# Phase 0 environment check on VALAR.
# Submit from the repository root:
#   sbatch slurm/smoke.sbatch
#
# Partition, account, QoS, modules, and architecture 75 match the passing
# single-GPU run (Tesla T4, CUDA 12.9.1). The --gres string from that job
# was not recorded; confirm it with sinfo before uncommenting.

#SBATCH --job-name=gpt2-smoke
#SBATCH --partition=t4_ai
#SBATCH --account=comx29
#SBATCH --qos=comx29
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:15:00
#SBATCH --output=results/smoke-%j.out

# Confirm the GPU request syntax with: sinfo -o "%P %G %c %m"
##SBATCH --gres=gpu:1

set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-$PWD}"
mkdir -p results

module load cuda/12.9.1
module load cmake/3.29.2

cmake -S . -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCH:-75}" \
  -DGPT2_ENABLE_CUDA=ON \
  -DGPT2_ENABLE_NCCL=OFF
cmake --build build -j
./build/gpt2_info
./build/gpt2_smoke
./build/gpt2_test_host
./build/gpt2_test_weights
ctest --test-dir build --output-on-failure
