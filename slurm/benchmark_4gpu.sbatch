#!/bin/bash
# Four-GPU gate and benchmark. The allocation size is not confirmed.
# If four GPUs are unavailable, use benchmark_1gpu.sbatch and benchmark_2gpu.sbatch.
#   sbatch slurm/benchmark_4gpu.sbatch
#SBATCH --job-name=gpt2-bench4
#SBATCH --partition=t4_ai
#SBATCH --account=comx29
#SBATCH --qos=comx29
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:tesla_t4:4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=results/benchmark-4gpu-%j.out

set -euo pipefail
source "${SLURM_SUBMIT_DIR:-$PWD}/slurm/benchmark_env.sh"
gpt2_benchmark_setup
gpt2_require_gpus 4
gpt2_build_nccl
gpt2_single_gpu_gates
gpt2_tp_gates 2
gpt2_tp_gates 4
commit="$(git rev-parse --short HEAD || true)"
./build-nccl/gpt2_benchmark --weights weights/gpt2 --device cuda --suite quick \
  --tp-list 1,2,4 --correctness-status passed --git-commit "${commit}" \
  --output "results/benchmarks/raw/quick-tp124-${SLURM_JOB_ID}.csv" \
  --summary "results/benchmarks/summary/quick-tp124-${SLURM_JOB_ID}.csv" \
  --memory-output "results/benchmarks/raw/memory-tp124-${SLURM_JOB_ID}.csv"
./build-nccl/gpt2_benchmark --weights weights/gpt2 --device cuda --suite full \
  --tp-list 1,2,4 --correctness-status passed --git-commit "${commit}" \
  --output "results/benchmarks/raw/full-tp124-${SLURM_JOB_ID}.csv" \
  --summary "results/benchmarks/summary/full-tp124-${SLURM_JOB_ID}.csv" \
  --memory-output "results/benchmarks/raw/memory-full-tp124-${SLURM_JOB_ID}.csv"
