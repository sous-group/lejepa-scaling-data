#!/bin/bash
# One official PE-Video TAR -> one atomic 8-fps H.264 Lance part.
# Submit the second half with --array=0-967 and PE_INDEX_OFFSET=1000.
#SBATCH --job-name=pe-video-lance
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
offset="${PE_INDEX_OFFSET:-0}"
[[ "$offset" =~ ^(0|1000)$ ]] || {
  echo "PE_INDEX_OFFSET must be 0 or 1000, got: $offset" >&2
  exit 2
}
index=$(( offset + SLURM_ARRAY_TASK_ID ))
(( index >= 0 && index < 1968 )) || {
  echo "resolved PE-Video index is outside [0,1968): $index" >&2
  exit 2
}

root=$(realpath -m "${PE_VIDEO_ROOT:-$repo_root/../pe_video}")
output=$(realpath -m "${PE_VIDEO_LANCE_OUTPUT:-$root/full/video_lance_fps8_clip64_crf18_gop4_b0}")
case "$output" in
  "$root"/full/video_lance_fps8_clip64_crf18_gop4_b0) ;;
  *) echo "refusing non-canonical PE-Video video-Lance output: $output" >&2; exit 2 ;;
esac
manifest=$(realpath -e "$root/full/manifests/shards.json")
test -s "$manifest"

mkdir -p logs
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export OMP_NUM_THREADS=1
export LEVJEPA_NATIVE_THREADS=1
export LANCE_CPU_THREADS=2
export LANCE_IO_THREADS=4
export TOKIO_WORKER_THREADS=4
export RAYON_NUM_THREADS=4

workers="${PE_VIDEO_LANCE_WORKERS:-8}"
decode_threads="${PE_VIDEO_LANCE_DECODE_THREADS:-2}"
encode_threads="${PE_VIDEO_LANCE_ENCODE_THREADS:-1}"
reserve_gib="${PE_VIDEO_LANCE_RESERVE_GIB:-2048}"
for value in "$workers" "$decode_threads" "$encode_threads"; do
  [[ "$value" =~ ^[1-9][0-9]*$ ]] || {
    echo "worker/thread values must be positive integers" >&2
    exit 2
  }
done

echo "index=$index source_manifest=$manifest"
echo "output=$output workers=$workers decode_threads=$decode_threads encode_threads=$encode_threads"
echo "codec=libx264 crf=18 preset=medium gop=4 bframes=0 semantic_fps=16 source_stride=2 stored_fps=8 rows_per_source=1 short_edge=384"
echo "host=$(hostname) cpus=${SLURM_CPUS_PER_TASK:-unknown} scratch=${SLURM_TMPDIR:-system-temp}"

timeout --signal=TERM --kill-after=30s 42600s \
  srun --ntasks=1 --cpus-per-task="${SLURM_CPUS_PER_TASK:-16}" \
    --cpu-bind=none --kill-on-bad-exit=1 \
    scripts/run_python.sh scripts/build_pe_video_full_video_lance_shard.py \
      --root "$root" \
      --output-root "$output" \
      --index "$index" \
      --workers "$workers" \
      --decode-threads "$decode_threads" \
      --encode-threads "$encode_threads" \
      --reserve-gib "$reserve_gib"

state="$output/parts/$(printf '%04d' "$index")/state.json"
test -s "$state"
