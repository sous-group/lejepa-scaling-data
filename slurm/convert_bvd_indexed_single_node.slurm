#!/bin/bash
# Convert a prepared BVD subset with exactly one 256-CPU node.  Eight TARs are
# processed concurrently and each TAR owns 32 worker processes by default.
#SBATCH --job-name=bvd-indexed-1tb
#SBATCH --partition=amd-mi355x
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=256
#SBATCH --mem=2500G
#SBATCH --time=23:59:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the levjepa-lance repository}"
root="${BVD_ROOT:?Set BVD_ROOT to the downloaded dataset directory}"
parallel_tars="${BVD_PARALLEL_TARS:-8}"
if (( parallel_tars < 1 || SLURM_CPUS_PER_TASK % parallel_tars != 0 )); then
  echo "BVD_PARALLEL_TARS must divide SLURM_CPUS_PER_TASK" >&2
  exit 2
fi
workers_per_tar=$((SLURM_CPUS_PER_TASK / parallel_tars))
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 OMP_NUM_THREADS=1
export LANCE_CPU_THREADS=2 LANCE_IO_THREADS=4 TOKIO_WORKER_THREADS=4 RAYON_NUM_THREADS=4
export TMPDIR="${SLURM_TMPDIR:-/tmp}"

test -s "$root/download_complete.json"
echo "host=$(hostname) root=$root total_cpus=${SLURM_CPUS_PER_TASK} parallel_tars=$parallel_tars workers_per_tar=$workers_per_tar"
scripts/run_python.sh scripts/build_bvd_video_lance.py --root "$root" --prepare-only
output_name=$(scripts/run_python.sh -c 'from scripts import build_bvd_video_lance as bvd; print(bvd.OUTPUT_NAME)')
manifest="$root/full/$output_name/source_manifest.json"
archive_count=$(scripts/run_python.sh - "$manifest" <<'PY'
import json
import sys
print(len(json.load(open(sys.argv[1]))["files"]))
PY
)
part_logs="$root/conversion_logs/${SLURM_JOB_ID}"
mkdir -p "$part_logs"
export root workers_per_tar part_logs

# xargs returns nonzero if any isolated Slurm step fails, so finalization cannot
# publish a catalog for a partial conversion.  Re-submitting verifies and reuses
# every already completed part before continuing.
seq 0 $((archive_count - 1)) | xargs -P "$parallel_tars" -n 1 bash -c '
  index="$1"
  printf "START index=%s time=%s\n" "$index" "$(date --iso-8601=seconds)" >> "$part_logs/progress.log"
  srun --exclusive --nodes=1 --ntasks=1 --cpus-per-task="$workers_per_tar" \
    --mem=280G --cpu-bind=none --kill-on-bad-exit=1 \
    scripts/run_python.sh scripts/build_bvd_video_lance.py \
      --root "$root" --index "$index" --workers "$workers_per_tar" \
      > "$part_logs/part-$(printf "%04d" "$index").out" \
      2> "$part_logs/part-$(printf "%04d" "$index").err"
  printf "DONE index=%s time=%s\n" "$index" "$(date --iso-8601=seconds)" >> "$part_logs/progress.log"
' _

echo "all $archive_count parts completed; finalizing"
scripts/run_python.sh scripts/build_bvd_video_lance.py --root "$root" --finalize-only
