#!/bin/bash
# Measure the indexed BVD output/input ratio on the already downloaded sample.
#SBATCH --job-name=bvd-indexed-ratio
#SBATCH --partition=amd-mi355x
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=512G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the levjepa-lance repository}"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 OMP_NUM_THREADS=1
export LANCE_CPU_THREADS=4 LANCE_IO_THREADS=8 TOKIO_WORKER_THREADS=8 RAYON_NUM_THREADS=8
export TMPDIR="${SLURM_TMPDIR:-/tmp}"

root="${BVD_ROOT:-/path/to/your/data/bvd-v-55m}"
echo "host=$(hostname) root=$root workers=${SLURM_CPUS_PER_TASK}"
srun --ntasks=1 --cpu-bind=none --kill-on-bad-exit=1 \
  scripts/run_python.sh scripts/build_bvd_video_lance.py \
    --root "$root" --workers "${SLURM_CPUS_PER_TASK}"
