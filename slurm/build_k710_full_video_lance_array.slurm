#!/bin/bash
# One verified official Kinetics archive -> one atomic K710 8-fps part.
# Submit the tail with --array=0-541 and K710_INDEX_OFFSET=1000.
# This file deliberately does not encode a dependency: submit it after both
# archive download arrays succeed, or add the appropriate afterok dependency.
#SBATCH --job-name=k710-video-lance
#SBATCH --partition=amd-mi355x
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --array=0-999%8
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --error=logs/%x-%A_%a.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"

repo_root=$(pwd -P)
case "$repo_root" in
  */levjepa-lance) ;;
  *) echo "refusing to run outside levjepa-lance: $repo_root" >&2; exit 2 ;;
esac

test -n "${SLURM_ARRAY_TASK_ID:-}" || {
  echo "this wrapper must run as a Slurm array" >&2
  exit 2
}
offset="${K710_INDEX_OFFSET:-0}"
[[ "$offset" =~ ^[0-9]+$ ]] || {
  echo "K710_INDEX_OFFSET must be a non-negative integer, got: $offset" >&2
  exit 2
}

root=$(realpath -m "${K710_ROOT:-$repo_root/../k710}")
archive_root=$(realpath -m "${K710_ARCHIVE_ROOT:-$root/full/raw_archives}")
output=$(realpath -m "${K710_VIDEO_LANCE_OUTPUT:-$root/full/video_lance_fps8_crf18_gop4_b0}")
case "$output" in
  "$root"/full/video_lance_fps8_crf18_gop4_b0) ;;
  *) echo "refusing non-canonical K710 video-Lance output: $output" >&2; exit 2 ;;
esac
manifest=$(realpath -e "$root/metadata/archives.tsv")
total=$(( $(wc -l < "$manifest") - 1 ))
index=$(( offset + SLURM_ARRAY_TASK_ID ))
(( index >= 0 && index < total )) || {
  echo "resolved K710 index is outside [0,$total): $index" >&2
  exit 2
}

mkdir -p logs
export LEVJEPA_NATIVE_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export OMP_NUM_THREADS=1
export LANCE_CPU_THREADS=2
export LANCE_IO_THREADS=4
export TOKIO_WORKER_THREADS=4
export RAYON_NUM_THREADS=4

workers="${K710_VIDEO_LANCE_WORKERS:-8}"
decode_threads="${K710_VIDEO_LANCE_DECODE_THREADS:-1}"
encode_threads="${K710_VIDEO_LANCE_ENCODE_THREADS:-1}"
reserve_gib="${K710_VIDEO_LANCE_RESERVE_GIB:-8192}"
for value in "$workers" "$decode_threads" "$encode_threads"; do
  [[ "$value" =~ ^[1-9][0-9]*$ ]] || {
    echo "worker/thread values must be positive integers" >&2
    exit 2
  }
done
[[ "$reserve_gib" =~ ^[0-9]+([.][0-9]+)?$ ]] || {
  echo "K710_VIDEO_LANCE_RESERVE_GIB must be non-negative numeric" >&2
  exit 2
}

archive="$archive_root/$(printf '%04d.tar.gz' "$index")"
test -s "$archive" || {
  echo "archive is not yet present: $archive" >&2
  exit 2
}

echo "index=$index/$total archive=$archive"
echo "output=$output workers=$workers decode_threads=$decode_threads encode_threads=$encode_threads"
echo "codec=libx264 crf=18 preset=medium gop=4 bframes=0 semantic_fps=16 source_stride=2 stored_fps=8 rows_per_source=1 short_edge=384"
echo "host=$(hostname) cpus=${SLURM_CPUS_PER_TASK:-unknown} scratch=${SLURM_TMPDIR:-system-temp}"

worker_args=(
  --root "$root"
  --archive-root "$archive_root"
  --output-root "$output"
  --index "$index"
  --workers "$workers"
  --decode-threads "$decode_threads"
  --encode-threads "$encode_threads"
  --reserve-gib "$reserve_gib"
  --full-blob-audit
)
if [[ -n "${SLURM_TMPDIR:-}" ]]; then
  worker_args+=(--scratch-parent "$SLURM_TMPDIR")
fi

timeout --signal=TERM --kill-after=30s 42600s \
  srun --ntasks=1 --cpus-per-task="${SLURM_CPUS_PER_TASK:-16}" \
    --cpu-bind=none --kill-on-bad-exit=1 \
    scripts/run_python.sh scripts/build_k710_video_lance_shard.py \
      "${worker_args[@]}"

state="$output/parts/$(printf '%04d' "$index")/state.json"
test -s "$state"
