#!/bin/bash
# Phase 3 forward tests on one Tesla T4.
# Submit from the repository root after the synthetic fixture is in the tree:
#   sbatch slurm/test_forward.sbatch
#
# The pretrained logit file is not in git. Generate it on the Mac and copy it
# to tests/fixtures/forward/pretrained.bin before the full comparison below.
# The script still runs the synthetic CUDA suite if that file is absent.

#SBATCH --job-name=gpt2-forward
#SBATCH --partition=t4_ai
#SBATCH --account=comx29
#SBATCH --qos=comx29
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --gres=gpu:tesla_t4:1
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --output=results/test-forward-%j.out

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

./build/gpt2_test_host
./build/gpt2_test_weights
./build/gpt2_test_ops_host
./build/gpt2_test_forward_host
./build/gpt2_test_ops_cuda
./build/gpt2_test_forward_cuda
GPT2_WEIGHTS_DIR=weights/gpt2 GPT2_WEIGHTS_DEVICE=cuda ./build/gpt2_test_weights_full
if [[ -f tests/fixtures/forward/pretrained.bin ]]; then
  ./build/gpt2_test_forward_full --weights weights/gpt2 \
    --reference tests/fixtures/forward/pretrained.bin --device cuda
fi
./build/gpt2_forward --weights weights/gpt2 --device cuda --tokens 15496,995 --topk 5 --time
