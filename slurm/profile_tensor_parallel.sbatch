#!/bin/bash
# Nsight Systems traces. These timings are not benchmark timings.
# Nsight Systems 2025.1.3 is the version previously seen on VALAR.
# If a trace flag is rejected, the script retries with cuda,nvtx only.
#   sbatch slurm/profile_tensor_parallel.sbatch
#SBATCH --job-name=gpt2-nsys
#SBATCH --partition=t4_ai
#SBATCH --account=comx29
#SBATCH --qos=comx29
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:tesla_t4:4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=results/profile-tensor-parallel-%j.out

set -euo pipefail
source "${SLURM_SUBMIT_DIR:-$PWD}/slurm/benchmark_env.sh"
gpt2_benchmark_setup
gpt2_require_gpus 4
gpt2_build_nccl ON
gpt2_single_gpu_gates
gpt2_tp_gates 2
gpt2_tp_gates 4
if ! command -v nsys >/dev/null 2>&1; then
  echo "nsys is not on PATH. Load the Nsight Systems module, then rerun." >&2
  exit 1
fi
nsys --version || true
commit="$(git rev-parse --short HEAD || true)"

profile_one() {
  local tp="$1"
  local batch="$2"
  local prompt="$3"
  local steps="$4"
  local tag="$5"
  local output="results/profiles/${tag}-tp${tp}-${SLURM_JOB_ID}"
  local -a command=(
    ./build-nccl/gpt2_benchmark --weights weights/gpt2 --device cuda --suite single
    --tp "${tp}" --batch-size "${batch}" --prompt-length "${prompt}" --decode-steps "${steps}"
    --warmup 1 --iterations 1 --correctness-status passed --git-commit "${commit}"
    --output "results/benchmarks/raw/${tag}-tp${tp}-${SLURM_JOB_ID}.csv"
  )
  if ! nsys profile --trace=cuda,nvtx,osrt,cublas,nccl --sample=none \
      --force-overwrite=true -o "${output}" "${command[@]}"; then
    echo "retrying nsys without cublas and nccl trace categories"
    nsys profile --trace=cuda,nvtx --sample=none --force-overwrite=true \
      -o "${output}-fallback" "${command[@]}"
  fi
}

for tp in 1 2 4; do
  profile_one "${tp}" 1 64 8 representative
done
profile_one 4 4 64 8 batched
echo "Profiled runs include Nsight overhead. Do not merge them with unprofiled benchmark CSV rows."
