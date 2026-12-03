#!/bin/bash
# Stream a frozen BVD plan on one node with a strict 256-CPU allocation.
# Fourteen 16-worker conversions plus eight download workers use at most 232
# planned worker CPUs, leaving headroom for orchestration, Lance, and hashing.
#SBATCH --job-name=bvd-stream-20tb
#SBATCH --partition=amd-mi355x
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=256
#SBATCH --exclusive
#SBATCH --mem=2500G
#SBATCH --time=23:59:00
#SBATCH --signal=USR1@900
#SBATCH --requeue
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the levjepa-lance repository}"
root="${BVD_ROOT:?Set BVD_ROOT to the canonical dataset directory}"
[[ "${SLURM_NNODES:-0}" == 1 && "${SLURM_CPUS_PER_TASK:-0}" == 256 ]] || {
  echo "streaming conversion requires exactly one 256-CPU node" >&2
  exit 2
}
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 OMP_NUM_THREADS=1
export LANCE_CPU_THREADS=2 LANCE_IO_THREADS=4 TOKIO_WORKER_THREADS=4 RAYON_NUM_THREADS=2
export TMPDIR="${SLURM_TMPDIR:-/tmp}"
ulimit -n 65536

set +e
srun --ntasks=1 --cpu-bind=none --kill-on-bad-exit=1 \
  scripts/run_python.sh scripts/stream_bvd_video_lance.py \
    --root "$root" \
    --max-cpus 256 \
    --parallel-conversions "${BVD_PARALLEL_CONVERSIONS:-14}" \
    --workers-per-conversion "${BVD_WORKERS_PER_CONVERSION:-16}" \
    --download-workers "${BVD_DOWNLOAD_WORKERS:-8}" \
    --max-staged-tars "${BVD_MAX_STAGED_TARS:-24}" \
    --minimum-free-bytes "${BVD_MINIMUM_FREE_BYTES:-200000000000}" \
    --retries "${BVD_DOWNLOAD_RETRIES:-6}" \
    --delete-source
status=$?
set -e
if (( status == 75 )); then
  echo "pipeline drained for time limit; requeueing job ${SLURM_JOB_ID}"
  scontrol requeue "${SLURM_JOB_ID}"
  exit 0
fi
exit "$status"
