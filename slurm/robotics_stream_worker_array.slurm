#!/bin/bash
#SBATCH --partition=amd-mi355x
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=1-00:00:00
#SBATCH --requeue
#SBATCH --output=/path/to/your/levjepa-lance/logs/%x-%A_%a.out
#SBATCH --error=/path/to/your/levjepa-lance/logs/%x-%A_%a.err

set -euo pipefail

repo=/path/to/your/levjepa-lance
: "${ROBOTICS_DATA_ROOT:?ROBOTICS_DATA_ROOT is required}"
: "${ROBOTICS_PLAN:?ROBOTICS_PLAN is required}"

export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export TMPDIR="${SLURM_TMPDIR:-/tmp}"

index=$(( ${ROBOTICS_START_INDEX:-0} + SLURM_ARRAY_TASK_ID * ${ROBOTICS_INDEX_STRIDE:-1} ))
scratch_parent="$TMPDIR/levjepa-robotics-${SLURM_ARRAY_JOB_ID}-${SLURM_ARRAY_TASK_ID}"
case "$scratch_parent" in
  "$TMPDIR"/levjepa-robotics-*) ;;
  *) echo "unsafe node-local scratch path: $scratch_parent" >&2; exit 2 ;;
esac
mkdir -p "$scratch_parent"
cleanup() {
  find "$scratch_parent" -xdev -depth -delete 2>/dev/null || true
}
trap cleanup EXIT

args=(
  --root "$ROBOTICS_DATA_ROOT"
  --plan "$ROBOTICS_PLAN"
  --index "$index"
  --scratch-parent "$scratch_parent"
  --convert-workers "${ROBOTICS_CONVERT_WORKERS:-14}"
  --download-workers "${ROBOTICS_DOWNLOAD_WORKERS:-16}"
  --node-local-minimum-free-bytes "${ROBOTICS_NODE_LOCAL_MINIMUM_FREE_BYTES:-60000000000}"
  --node-local-reservation-wait-seconds "${ROBOTICS_NODE_LOCAL_RESERVATION_WAIT_SECONDS:-72000}"
  --shared-minimum-free-bytes "${ROBOTICS_SHARED_MINIMUM_FREE_BYTES:-536870912000}"
)
if [[ -n "${EGOVERSE_ENV_FILE:-}" ]]; then
  args+=(--egoverse-env "$EGOVERSE_ENV_FILE")
fi
if [[ -n "${S5CMD_PATH:-}" ]]; then
  args+=(--s5cmd "$S5CMD_PATH")
fi

echo "dataset_root=$ROBOTICS_DATA_ROOT index=$index host=$(hostname) cpus=${SLURM_CPUS_PER_TASK:-unknown} scratch=$scratch_parent"

attempts=${ROBOTICS_ATTEMPTS:-3}
for attempt in $(seq 1 "$attempts"); do
  set +e
  srun --cpu-bind=cores "$repo/.venv/bin/python" \
    "$repo/scripts/stream_robotics_video_lance.py" "${args[@]}"
  status=$?
  set -e
  if (( status == 0 )); then
    exit 0
  fi
  echo "worker attempt $attempt/$attempts failed with status $status" >&2
  if (( attempt == attempts )); then
    exit "$status"
  fi
  find "$scratch_parent" -mindepth 1 -xdev -depth -delete
  sleep $(( attempt * 30 ))
done
