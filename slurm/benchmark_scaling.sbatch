#!/bin/bash
# Same-node TP=1, TP=2, and TP=4 quick comparison, then the core matrix.
# Requires four visible GPUs. Proposed resources, not confirmed.
#   sbatch slurm/benchmark_scaling.sbatch
#SBATCH --job-name=gpt2-scale
#SBATCH --partition=t4_ai
#SBATCH --account=comx29
#SBATCH --qos=comx29
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:tesla_t4:4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=results/benchmark-scaling-%j.out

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
  --output "results/benchmarks/raw/scaling-quick-${SLURM_JOB_ID}.csv" \
  --summary "results/benchmarks/summary/scaling-quick-${SLURM_JOB_ID}.csv" \
  --memory-output "results/benchmarks/raw/scaling-memory-${SLURM_JOB_ID}.csv"
./build-nccl/gpt2_benchmark --weights weights/gpt2 --device cuda --suite full \
  --tp-list 1,2,4 --correctness-status passed --git-commit "${commit}" \
  --output "results/benchmarks/raw/scaling-full-${SLURM_JOB_ID}.csv" \
  --summary "results/benchmarks/summary/scaling-full-${SLURM_JOB_ID}.csv" \
  --memory-output "results/benchmarks/raw/scaling-memory-full-${SLURM_JOB_ID}.csv"
echo "Figures, after the job, from a machine with the CSV files:"
echo "  python scripts/analyze_benchmarks.py --raw results/benchmarks/raw/scaling-full-${SLURM_JOB_ID}.csv --memory results/benchmarks/raw/scaling-memory-full-${SLURM_JOB_ID}.csv --output-dir results/figures"
