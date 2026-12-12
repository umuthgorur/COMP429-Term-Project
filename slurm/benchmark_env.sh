# Shared setup for the benchmark and profile jobs. Source this from a Slurm
# script after the allocation has started. Do not execute this file with sbatch.

gpt2_benchmark_setup() {
  cd "${SLURM_SUBMIT_DIR:-$PWD}"
  mkdir -p results/benchmarks/raw results/benchmarks/summary results/profiles \
    /scratch/ugorur22/tmp
  export TMPDIR=/scratch/ugorur22/tmp
  export TMP=$TMPDIR
  export TEMP=$TMPDIR
  module load cuda/12.9.1
  module load cmake/3.29.2
  module load nccl/2.28.9-cuda12.9
  hostname
  nvidia-smi
  nvidia-smi topo -m || true
  echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
  if command -v git >/dev/null 2>&1; then
    git rev-parse --short HEAD || true
  fi
  nvidia-smi -L > "results/benchmarks/gpus-${SLURM_JOB_ID:-local}.txt" || true
}

gpt2_require_gpus() {
  local need="$1"
  local found
  found="$(nvidia-smi -L | wc -l | tr -d ' ')"
  if [[ "${found}" -lt "${need}" ]]; then
    echo "need ${need} visible GPUs, found ${found}" >&2
    exit 1
  fi
}

# Pass ON only for a profiling job. Benchmark timings stay free of NVTX.
gpt2_build_nccl() {
  local nvtx="${1:-OFF}"
  cmake -S . -B build-nccl \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CUDA_ARCHITECTURES=75 \
    -DGPT2_ENABLE_CUDA=ON \
    -DGPT2_ENABLE_NCCL=ON \
    -DGPT2_ENABLE_NVTX="${nvtx}"
  cmake --build build-nccl -j 2
}

gpt2_single_gpu_gates() {
  ctest --test-dir build-nccl -LE multi_gpu --output-on-failure
  GPT2_WEIGHTS_DIR=weights/gpt2 GPT2_WEIGHTS_DEVICE=cuda ./build-nccl/gpt2_test_weights_full
  ./build-nccl/gpt2_test_forward_full --weights weights/gpt2 \
    --reference tests/fixtures/forward/pretrained.bin --device cuda
  ./build-nccl/gpt2_test_generation_full --weights weights/gpt2 --device cuda \
    --hf-reference tests/fixtures/generation/greedy_smoke.txt
  ./build-nccl/gpt2_validate_generation --weights weights/gpt2 \
    --reference tests/fixtures/generation/hf_generation.bin \
    --device cuda --tp 1 --results "results/benchmarks/generation_validation_tp1.csv"
}

gpt2_tp_gates() {
  local tp="$1"
  ./build-nccl/gpt2_test_nccl --gpus "${tp}"
  ./build-nccl/gpt2_test_tensor_parallel --device cuda --max-tp "${tp}"
  ./build-nccl/gpt2_validate_generation --weights weights/gpt2 \
    --reference tests/fixtures/generation/hf_generation.bin \
    --device cuda --tp "${tp}" \
    --results "results/benchmarks/generation_validation_tp${tp}.csv"
}
