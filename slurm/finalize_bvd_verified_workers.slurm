#!/bin/bash
# Metadata-only streaming finalizer after every independent worker succeeds.
# Full H.264/blob/indexed-decode verification is already receipt-bound in each
# worker, so this job does not re-read 20 TB or retain every row in RAM.
#SBATCH --job-name=bvd-catalog-finalize
#SBATCH --partition=amd-mi355x
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=256G
#SBATCH --time=23:59:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail
export PATH="/path/to/your/slurm/bin:$PATH"
cd "${SLURM_SUBMIT_DIR:?Submit from the levjepa-lance repository}"
root="${BVD_ROOT:?Set BVD_ROOT}"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 OMP_NUM_THREADS=1
export LANCE_CPU_THREADS=2 LANCE_IO_THREADS=4 TOKIO_WORKER_THREADS=4 RAYON_NUM_THREADS=2

attempts="${BVD_FINALIZE_ATTEMPTS:-3}"
for (( attempt=1; attempt<=attempts; attempt++ )); do
  echo "finalize_attempt=$attempt/$attempts host=$(hostname) time=$(date --iso-8601=seconds)"
  set +e
  srun --ntasks=1 --cpu-bind=none --kill-on-bad-exit=1 \
    scripts/run_python.sh scripts/stream_bvd_video_lance.py \
      --root "$root" --finalize-verified-receipts
  status=$?
  set -e
  if (( status == 0 )); then
    output_name=$(scripts/run_python.sh -c 'from scripts import build_bvd_video_lance as bvd; print(bvd.OUTPUT_NAME)')
    test -s "$root/full/$output_name/audit/global_audit.json"
    exit 0
  fi
  if (( attempt < attempts )); then
    sleep $(( attempt * 30 ))
  fi
done
exit "$status"
