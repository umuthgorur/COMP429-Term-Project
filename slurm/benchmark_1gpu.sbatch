#!/bin/bash
# One-GPU correctness gate and benchmark. Proposed resources.
#   sbatch slurm/benchmark_1gpu.sbatch
#SBATCH --job-name=gpt2-bench1
#SBATCH --partition=t4_ai
#SBATCH --account=comx29
#SBATCH --qos=comx29
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:tesla_t4:1
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --output=results/benchmark-1gpu-%j.out

set -euo pipefail
source "${SLURM_SUBMIT_DIR:-$PWD}/slurm/benchmark_env.sh"
gpt2_benchmark_setup
gpt2_require_gpus 1
gpt2_build_nccl
gpt2_single_gpu_gates
commit="$(git rev-parse --short HEAD || true)"
./build-nccl/gpt2_benchmark --weights weights/gpt2 --device cuda --suite quick --tp 1 \
  --correctness-status passed --git-commit "${commit}" \
  --output "results/benchmarks/raw/quick-tp1-${SLURM_JOB_ID}.csv" \
  --summary "results/benchmarks/summary/quick-tp1-${SLURM_JOB_ID}.csv" \
  --memory-output "results/benchmarks/raw/memory-tp1-${SLURM_JOB_ID}.csv"
./build-nccl/gpt2_benchmark --weights weights/gpt2 --device cuda --suite full --tp 1 \
  --correctness-status passed --git-commit "${commit}" \
  --output "results/benchmarks/raw/full-tp1-${SLURM_JOB_ID}.csv" \
  --summary "results/benchmarks/summary/full-tp1-${SLURM_JOB_ID}.csv" \
  --memory-output "results/benchmarks/raw/memory-full-tp1-${SLURM_JOB_ID}.csv"
