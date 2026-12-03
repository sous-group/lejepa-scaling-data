#!/bin/bash
# Run with prepare, convert (array task), or finalize as the first argument.
#SBATCH --job-name=bvd-video-lance
#SBATCH --partition=amd-mi355x
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --error=logs/%x-%A_%a.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the levjepa-lance repository}"
root="${BVD_ROOT:?Set BVD_ROOT to the downloaded dataset directory}"
if [[ "${1:-convert}" != prepare ]]; then
  test -s "$root/download_complete.json"
fi
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 OMP_NUM_THREADS=1
export LANCE_CPU_THREADS=2 LANCE_IO_THREADS=4 TOKIO_WORKER_THREADS=4 RAYON_NUM_THREADS=4
arguments=(--root "$root")
case "${1:-convert}" in
  prepare) arguments+=(--prepare-only) ;;
  convert) arguments+=(--index "${SLURM_ARRAY_TASK_ID:?Array task required}" --workers "${BVD_WORKERS:-16}") ;;
  finalize) arguments+=(--finalize-only) ;;
  *) echo "Expected prepare, convert, or finalize" >&2; exit 2 ;;
esac
export TMPDIR="${SLURM_TMPDIR:-/tmp}"
echo "mode=${1:-convert} host=$(hostname) dataset=$root index=${SLURM_ARRAY_TASK_ID:-none}"
srun --ntasks=1 --cpu-bind=none --kill-on-bad-exit=1 \
  scripts/run_python.sh scripts/build_bvd_video_lance.py "${arguments[@]}"
