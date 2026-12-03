#!/usr/bin/env bash
# Submit from the levjepa-lance repository: sbatch test/gpu/run.slurm
#SBATCH --job-name=lance-gpu-pilot
#SBATCH --partition=amd-mi355x
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=00:20:00
#SBATCH --output=test/gpu/results/slurm-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the levjepa-lance repository}"
source test/gpu/runtime.sh
gpu_results="test/gpu/results/slurm-${SLURM_JOB_ID}"
gpu_samples="${GPU_SAMPLES:-test/gpu/samples}"
mkdir -p "$gpu_results"
test -f "$gpu_samples/manifest.json"
srun --cpu-bind=none bash test/gpu/build_bridge.sh
srun --cpu-bind=none .venv/bin/python test/gpu/probe.py --output "$gpu_results/probe.json"
srun --cpu-bind=none .venv/bin/python test/gpu/validate_decode.py \
  --samples "$gpu_samples" --output "$gpu_results/decode-validation.json"
for gpu_backend in rocdecode rocdecode-selected; do
  srun --cpu-bind=none .venv/bin/python test/gpu/benchmark.py \
    --samples "$gpu_samples" --gpu-backend "$gpu_backend" \
    --output "$gpu_results/$gpu_backend" --repeats 3 --limit 8 --write-shared
done
