#!/bin/bash
# Two-GPU gate and benchmark. TP=4 is not run. Proposed resources.
#   sbatch slurm/benchmark_2gpu.sbatch
#SBATCH --job-name=gpt2-bench2
#SBATCH --partition=t4_ai
#SBATCH --account=comx29
#SBATCH --qos=comx29
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:tesla_t4:2
#SBATCH --mem=12G
#SBATCH --time=01:00:00
#SBATCH --output=results/benchmark-2gpu-%j.out

set -euo pipefail
source "${SLURM_SUBMIT_DIR:-$PWD}/slurm/benchmark_env.sh"
gpt2_benchmark_setup
gpt2_require_gpus 2
gpt2_build_nccl
gpt2_single_gpu_gates
gpt2_tp_gates 2
commit="$(git rev-parse --short HEAD || true)"
./build-nccl/gpt2_benchmark --weights weights/gpt2 --device cuda --suite quick \
  --tp-list 1,2 --correctness-status passed --git-commit "${commit}" \
  --output "results/benchmarks/raw/quick-tp12-${SLURM_JOB_ID}.csv" \
  --summary "results/benchmarks/summary/quick-tp12-${SLURM_JOB_ID}.csv" \
  --memory-output "results/benchmarks/raw/memory-tp12-${SLURM_JOB_ID}.csv"
./build-nccl/gpt2_benchmark --weights weights/gpt2 --device cuda --suite full \
  --tp-list 1,2 --correctness-status passed --git-commit "${commit}" \
  --output "results/benchmarks/raw/full-tp12-${SLURM_JOB_ID}.csv" \
  --summary "results/benchmarks/summary/full-tp12-${SLURM_JOB_ID}.csv" \
  --memory-output "results/benchmarks/raw/memory-full-tp12-${SLURM_JOB_ID}.csv"
