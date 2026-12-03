#!/bin/bash
# Stream the frozen BVD plan across exactly two exclusive 256-CPU nodes.
# Twenty-eight converters each reserve 18 CPUs while using 16 workers. This
# caps placement at 14 converters per node; eight download workers run on the
# coordinator node. A single coordinator remains the only manifest writer.
#SBATCH --job-name=bvd-stream-20tb
#SBATCH --partition=amd-mi355x
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=256
#SBATCH --exclusive
#SBATCH --mem=2500G
#SBATCH --time=23:59:00
#SBATCH --signal=B:USR1@900
#SBATCH --requeue
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the levjepa-lance repository}"
root="${BVD_ROOT:?Set BVD_ROOT to the canonical dataset directory}"
[[ "${SLURM_NNODES:-0}" == 2 ]] || {
  echo "streaming conversion requires exactly two nodes" >&2
  exit 2
}
node_count=$(scontrol show hostnames "${SLURM_JOB_NODELIST:?}" | wc -l)
[[ "$node_count" == 2 ]] || {
  echo "expected two allocated hosts, found $node_count" >&2
  exit 2
}

export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 OMP_NUM_THREADS=1
export LANCE_CPU_THREADS=2 LANCE_IO_THREADS=4 TOKIO_WORKER_THREADS=4 RAYON_NUM_THREADS=2
export TMPDIR="${SLURM_TMPDIR:-/tmp}"
ulimit -n 65536

stop_file="$root/streaming/stop-${SLURM_JOB_ID}"
mkdir -p "$(dirname "$stop_file")"
rm -f "$stop_file"
on_walltime_warning() {
  echo "wall-time warning received; asking the coordinator to drain"
  : > "$stop_file"
}
trap on_walltime_warning USR1

echo "hosts=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | paste -sd, -) root=$root"
set +e
scripts/run_python.sh scripts/stream_bvd_video_lance.py \
  --root "$root" \
  --max-cpus 512 \
  --parallel-conversions "${BVD_PARALLEL_CONVERSIONS:-28}" \
  --workers-per-conversion "${BVD_WORKERS_PER_CONVERSION:-16}" \
  --cpus-per-conversion-step "${BVD_CPUS_PER_CONVERSION_STEP:-18}" \
  --download-workers "${BVD_DOWNLOAD_WORKERS:-8}" \
  --max-staged-tars "${BVD_MAX_STAGED_TARS:-40}" \
  --minimum-free-bytes "${BVD_MINIMUM_FREE_BYTES:-200000000000}" \
  --retries "${BVD_DOWNLOAD_RETRIES:-6}" \
  --conversion-launcher slurm \
  --slurm-conversion-memory "${BVD_CONVERSION_MEMORY:-160G}" \
  --slurm-finalize-cpus "${BVD_FINALIZE_CPUS:-32}" \
  --slurm-finalize-memory "${BVD_FINALIZE_MEMORY:-2500G}" \
  --stop-file "$stop_file" \
  --delete-source &
pipeline_pid=$!
while true; do
  wait "$pipeline_pid"
  status=$?
  # Bash wait is interrupted by the batch-only USR1. The child is still
  # draining, so wait again and preserve its real exit status.
  if (( status == 138 )); then
    continue
  fi
  break
done
set -e
trap - USR1
rm -f "$stop_file"

if (( status == 75 )); then
  echo "pipeline drained for time limit; requeueing job ${SLURM_JOB_ID}"
  scontrol requeue "${SLURM_JOB_ID}"
  exit 0
fi
exit "$status"
