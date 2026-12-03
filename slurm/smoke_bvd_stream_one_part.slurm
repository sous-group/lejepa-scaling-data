#!/bin/bash
# One-part end-to-end smoke: download, append manifest, convert, full readback,
# delete raw TAR, and publish an atomic receipt.  It intentionally does not
# replace the prefix catalog; the production stream finalizes the full plan.
#SBATCH --job-name=bvd-stream-smoke
#SBATCH --partition=amd-mi355x
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=320G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the levjepa-lance repository}"
root="${BVD_ROOT:-/path/to/your/data/bvd-v-55m}"
end_index=$(scripts/run_python.sh - "$root" <<'PY'
import json
import sys
from pathlib import Path
from scripts import build_bvd_video_lance as bvd
root = Path(sys.argv[1])
manifest = json.loads((root / "full" / bvd.OUTPUT_NAME / "source_manifest.json").read_text())
plan = json.loads((root / "download_manifest.json").read_text())
end = len(manifest["files"]) + 1
if end > len(plan["files"]):
    raise RuntimeError("download plan has no unconverted TAR for the smoke")
print(end)
PY
)
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 OMP_NUM_THREADS=1
export LANCE_CPU_THREADS=2 LANCE_IO_THREADS=4 TOKIO_WORKER_THREADS=4 RAYON_NUM_THREADS=2
export TMPDIR="${SLURM_TMPDIR:-/tmp}"
srun --ntasks=1 --cpu-bind=none --kill-on-bad-exit=1 \
  scripts/run_python.sh scripts/stream_bvd_video_lance.py \
    --root "$root" \
    --max-cpus 32 \
    --parallel-conversions 1 \
    --workers-per-conversion 16 \
    --download-workers 4 \
    --max-staged-tars 4 \
    --minimum-free-bytes 200000000000 \
    --end-index-exclusive "$end_index" \
    --delete-source \
    --skip-finalize
