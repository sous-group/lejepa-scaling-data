#!/bin/bash
# Full SSv2 WebM -> consecutive fixed-64-frame 8-fps H.264 Lance Blob rows.
# Submit only after the full downloader/extractor dependency has completed.
#SBATCH --job-name=ssv2-full-video-lance
#SBATCH --partition=amd-mi355x
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --array=0-337%32
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --error=logs/%x-%A_%a.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"

repo_root=$(pwd -P)
case "$repo_root" in
  */levjepa-lance) ;;
  *) echo "refusing to run outside levjepa-lance: $repo_root" >&2; exit 2 ;;
esac

ssv2_root=$(realpath -e "${SSV2_ROOT:-$repo_root/../ssv2}")
train_manifest=$(realpath -e "$ssv2_root/full/manifests/train.tsv")
raw_videos=$(realpath -e "$ssv2_root/full/raw_videos")
output_root=$(realpath -m "${SSV2_VIDEO_LANCE_OUTPUT:-$ssv2_root/full/video_lance_fps8_clip64_crf18_gop4_b0}")
case "$output_root" in
  "$ssv2_root"/full/*) ;;
  *) echo "output must remain below $ssv2_root/full: $output_root" >&2; exit 2 ;;
esac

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

echo "source_manifest=$train_manifest raw_videos=$raw_videos"
echo "output=$output_root shard=${SLURM_ARRAY_TASK_ID} host=$(hostname)"
echo "codec=libx264 crf=18 gop=4 bframes=0 semantic_fps=16 source_stride=2 stored_fps=8 rows_per_source=1 short_edge=384"

timeout --signal=TERM --kill-after=30s 7000s \
  srun --ntasks=1 --cpus-per-task="${SLURM_CPUS_PER_TASK:-8}" \
  --cpu-bind=none --kill-on-bad-exit=1 \
  scripts/run_python.sh scripts/build_ssv2_full_video_lance_shard.py \
    --root "$ssv2_root" \
    --output-root "$output_root" \
    --index "${SLURM_ARRAY_TASK_ID}" \
    --workers "${SLURM_CPUS_PER_TASK:-8}" \
    --reserve-gib "${SSV2_VIDEO_LANCE_RESERVE_GIB:-512}"

test -s "$output_root/state/$(printf '%04d' "${SLURM_ARRAY_TASK_ID}").json"
