#!/bin/bash
# Template for the Phase 0 environment check on VALAR.
# Edit the TODO lines, then submit from the repository root:
#   export CUDA_ARCH=75          # example only: compute capability 7.5
#   sbatch slurm/smoke.sbatch
#
# Do not assume a Tesla T4, CUDA 12.6, or a 4-GPU node. Check the live cluster:
#   sinfo -o "%P %G %c %m"
#   module avail
#   nvidia-smi                       # on a GPU node

#SBATCH --job-name=gpt2-smoke
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:15:00
#SBATCH --output=results/smoke-%j.out

# TODO: uncomment and set the partition and account from the course instructions.
##SBATCH --partition=TODO
##SBATCH --account=TODO

# TODO: confirm the GPU request syntax with sinfo. One GPU is enough here.
##SBATCH --gres=gpu:1

set -euo pipefail

if [[ -z "${CUDA_ARCH:-}" ]]; then
  echo "Set CUDA_ARCH to the compute capability of the allocated GPU (for example 75)." >&2
  echo "gpt2_info prints CMAKE_CUDA_ARCHITECTURES=... after a successful device query." >&2
  exit 1
fi

cd "${SLURM_SUBMIT_DIR:-$PWD}"
mkdir -p results

# TODO: uncomment the module line that matches VALAR. Do not guess the version.
# module load cuda

cmake -S . -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCH}" \
  -DGPT2_ENABLE_NCCL=OFF
cmake --build build -j
./build/gpt2_info
./build/gpt2_smoke
./build/gpt2_test_host
