#!/bin/bash
# Deterministic catalog/global audit after every K710 conversion task passes.
# Submit with an afterok dependency on both offset build arrays.
#SBATCH --job-name=k710-video-finalize
#SBATCH --partition=amd-mi355x
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"

repo_root=$(pwd -P)
case "$repo_root" in
  */levjepa-lance) ;;
  *) echo "refusing to run outside levjepa-lance: $repo_root" >&2; exit 2 ;;
esac

root=$(realpath -m "${K710_ROOT:-$repo_root/../k710}")
output=$(realpath -m "${K710_VIDEO_LANCE_OUTPUT:-$root/full/video_lance_fps8_crf18_gop4_b0}")
case "$output" in
  "$root"/full/video_lance_fps8_crf18_gop4_b0) ;;
  *) echo "refusing non-canonical K710 video-Lance output: $output" >&2; exit 2 ;;
esac
test -s "$root/metadata/archives.tsv"

mkdir -p logs
export LEVJEPA_NATIVE_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export OMP_NUM_THREADS=1
export LANCE_CPU_THREADS=4
export LANCE_IO_THREADS=8
export TOKIO_WORKER_THREADS=8
export RAYON_NUM_THREADS=8

echo "finalizing output=$output"
echo "host=$(hostname) cpus=${SLURM_CPUS_PER_TASK:-unknown}"
srun --ntasks=1 --cpus-per-task="${SLURM_CPUS_PER_TASK:-16}" \
  --cpu-bind=none --kill-on-bad-exit=1 \
  scripts/run_python.sh scripts/finalize_k710_video_lance.py \
    --root "$root" \
    --output-root "$output" \
    --sample-count "${K710_VIDEO_LANCE_SAMPLE_COUNT:-64}"

test -s "$output/catalog.json"
test -s "$output/retained.tsv"
test -s "$output/rejected.tsv"
test -s "$output/historical_frame_lance_rejections.tsv"
test -s "$output/build_manifest.json"
test -s "$output/audit/global_audit.json"
du -sh "$output"
