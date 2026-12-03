#!/bin/bash
#SBATCH --job-name=bvd-download
#SBATCH --partition=amd-mi355x
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --time=23:59:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the levjepa-lance repository}"
root="${BVD_ROOT:?Set BVD_ROOT to the frozen subset directory}"
reuse="${BVD_REUSE_ROOT:-/path/to/your/data/bvd-v-55m-100gb}"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 OMP_NUM_THREADS=1
echo "host=$(hostname) root=$root reuse=$reuse workers=${SLURM_CPUS_PER_TASK}"
srun --ntasks=1 --cpu-bind=none --kill-on-bad-exit=1 \
  scripts/run_python.sh scripts/download_bvd_subset.py \
    --root "$root" --download-only --workers "${SLURM_CPUS_PER_TASK}" \
    --reuse-root "$reuse"
