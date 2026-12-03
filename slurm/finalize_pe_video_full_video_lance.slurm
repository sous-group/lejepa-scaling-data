#!/bin/bash
# Deterministically combine and audit all 1,968 PE-Video video-Lance parts.
# Submit with an afterok dependency on both build arrays.
#SBATCH --job-name=pe-video-finalize
#SBATCH --partition=amd-mi355x
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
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

root=$(realpath -m "${PE_VIDEO_ROOT:-$repo_root/../pe_video}")
output=$(realpath -m "${PE_VIDEO_LANCE_OUTPUT:-$root/full/video_lance_fps8_clip64_crf18_gop4_b0}")
case "$output" in
  "$root"/full/video_lance_fps8_clip64_crf18_gop4_b0) ;;
  *) echo "refusing non-canonical PE-Video video-Lance output: $output" >&2; exit 2 ;;
esac

mkdir -p logs
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export OMP_NUM_THREADS=1
export LANCE_CPU_THREADS=2
export LANCE_IO_THREADS=4
export TOKIO_WORKER_THREADS=4
export RAYON_NUM_THREADS=4

echo "finalizing output=$output"
echo "host=$(hostname) cpus=${SLURM_CPUS_PER_TASK:-unknown}"
srun --ntasks=1 --cpus-per-task="${SLURM_CPUS_PER_TASK:-4}" \
  --cpu-bind=none --kill-on-bad-exit=1 \
  scripts/run_python.sh scripts/finalize_pe_video_full_video_lance.py \
    --root "$root" \
    --output-root "$output" \
    --expected-shards 1968 \
    --expected-source-videos 983812

test -s "$output/catalog.json"
test -s "$output/build_manifest.json"
test -s "$output/audit/global_audit.json"
