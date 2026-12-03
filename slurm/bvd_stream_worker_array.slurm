#!/bin/bash
# One array task owns exactly one BVD TAR and is an independent failure domain.
# Submission supplies a bounded wave and pins every task to 2--4 allowed
# nodes. Sixteen CPUs place 16 independent TAR workers on each 256-core node;
# every TAR is downloaded to node-local scratch and removed after full verify.
#SBATCH --job-name=bvd-worker
#SBATCH --partition=amd-mi355x
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --error=logs/%x-%A_%a.err

set -euo pipefail
export PATH="/path/to/your/slurm/bin:$PATH"
cd "${SLURM_SUBMIT_DIR:?Submit from the levjepa-lance repository}"
root="${BVD_ROOT:?Set BVD_ROOT}"
worker_plan="${BVD_WORKER_PLAN:?Set BVD_WORKER_PLAN}"
wave="${BVD_WORKER_WAVE:?Set BVD_WORKER_WAVE}"
slot="${SLURM_ARRAY_TASK_ID:?Array task required}"
manifest_batch_size="${BVD_MANIFEST_BATCH_SIZE:-32}"
read -r index manifest_batch_end < <(scripts/run_python.sh - "$worker_plan" "$root" "$wave" "$slot" "$manifest_batch_size" <<'PY'
import json
import sys
from pathlib import Path
plan = json.loads(Path(sys.argv[1]).read_text())
if plan["root"] != str(Path(sys.argv[2]).resolve()):
    raise RuntimeError("worker plan root changed")
wave = int(sys.argv[3])
slot = int(sys.argv[4])
batch_size = int(sys.argv[5])
parts = plan["waves"][wave]
batch_start = slot // batch_size * batch_size
batch = parts[batch_start : batch_start + batch_size]
print(parts[slot], max(batch) + 1)
PY
)

export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 OMP_NUM_THREADS=1
export LANCE_CPU_THREADS=2 LANCE_IO_THREADS=4 TOKIO_WORKER_THREADS=4 RAYON_NUM_THREADS=2
export TMPDIR="${SLURM_TMPDIR:-/tmp}"
ulimit -n 65536

attempts="${BVD_WORKER_ATTEMPTS:-6}"
workers="${BVD_WORKERS_PER_CONVERSION:-16}"
scratch_parent="$TMPDIR/levjepa-bvd-task-${SLURM_ARRAY_JOB_ID}-${SLURM_ARRAY_TASK_ID}"
case "$scratch_parent" in
  "$TMPDIR"/levjepa-bvd-task-*) ;;
  *) echo "unsafe node-local scratch path: $scratch_parent" >&2; exit 2 ;;
esac
mkdir -p "$scratch_parent"
cleanup_scratch() {
  find "$scratch_parent" -xdev -depth -delete 2>/dev/null || true
}
terminate_worker() {
  cleanup_scratch
  trap - TERM INT
  exit 143
}
trap cleanup_scratch EXIT
trap terminate_worker TERM INT

echo "index=$index wave=$wave slot=$slot manifest_batch_end=$manifest_batch_end host=$(hostname) attempts=$attempts scratch_parent=$scratch_parent"
for (( attempt=1; attempt<=attempts; attempt++ )); do
  find "$scratch_parent" -mindepth 1 -xdev -depth -delete
  echo "worker_attempt=$attempt/$attempts index=$index time=$(date --iso-8601=seconds)"
  set +e
  srun --ntasks=1 --cpus-per-task="${SLURM_CPUS_PER_TASK:-16}" \
    --cpu-bind=cores --kill-on-bad-exit=1 \
    scripts/run_python.sh scripts/stream_bvd_video_lance.py \
      --root "$root" \
      --worker-index "$index" \
      --workers-per-conversion "$workers" \
      --node-local-source \
      --node-local-source-dir "$scratch_parent" \
      --node-local-minimum-free-bytes "${BVD_NODE_LOCAL_MINIMUM_FREE_BYTES:-40000000000}" \
      --manifest-batch-end-exclusive "$manifest_batch_end" \
      --manifest-batch-wait-seconds "${BVD_MANIFEST_BATCH_WAIT_SECONDS:-60}" \
      --minimum-free-bytes "${BVD_MINIMUM_FREE_BYTES:-200000000000}" \
      --retries "${BVD_DOWNLOAD_RETRIES:-6}" \
      --manifest-wait-seconds "${BVD_MANIFEST_WAIT_SECONDS:-2}"
  status=$?
  set -e
  if (( status == 0 )); then
    echo "worker_complete index=$index attempt=$attempt"
    exit 0
  fi
  if (( attempt < attempts )); then
    delay=$(( attempt * 10 ))
    echo "worker_retry index=$index status=$status delay_seconds=$delay" >&2
    sleep "$delay"
  fi
done
echo "worker_failed index=$index attempts=$attempts" >&2
exit "$status"
