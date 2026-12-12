#!/bin/bash
# Two-GPU tensor-parallel checks. Proposed resources, not yet confirmed.
# Skips --gpus 4 and --tp 4. See slurm/test_tensor_parallel.sbatch for four GPUs.
#
#   sbatch slurm/test_tensor_parallel_2gpu.sbatch

#SBATCH --job-name=gpt2-tp2
#SBATCH --partition=t4_ai
#SBATCH --account=comx29
#SBATCH --qos=comx29
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:tesla_t4:2
#SBATCH --mem=12G
#SBATCH --time=00:30:00
#SBATCH --output=results/test-tensor-parallel-2gpu-%j.out

set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-$PWD}"
mkdir -p results /scratch/ugorur22/tmp
export TMPDIR=/scratch/ugorur22/tmp
export TMP=$TMPDIR
export TEMP=$TMPDIR

module load cuda/12.9.1
module load cmake/3.29.2
module load nccl/2.28.9-cuda12.9

hostname
nvidia-smi
nvidia-smi topo -m
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"

cmake -S . -B build-nccl \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=75 \
  -DGPT2_ENABLE_CUDA=ON \
  -DGPT2_ENABLE_NCCL=ON
cmake --build build-nccl -j 2

ctest --test-dir build-nccl -LE multi_gpu --output-on-failure
./build-nccl/gpt2_test_nccl --gpus 2
./build-nccl/gpt2_test_tensor_parallel --device cuda --max-tp 2

./build-nccl/gpt2_validate_generation --weights weights/gpt2 \
  --reference tests/fixtures/generation/hf_generation.bin \
  --device cuda --tp 1 --results results/generation_validation_tp1.csv
./build-nccl/gpt2_validate_generation --weights weights/gpt2 \
  --reference tests/fixtures/generation/hf_generation.bin \
  --device cuda --tp 2 --results results/generation_validation_tp2.csv

./build-nccl/gpt2_generate --weights weights/gpt2 --device cuda --tp 2 \
  --tokens 15496,995 --max-new-tokens 20 --greedy
