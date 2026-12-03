#!/bin/bash
# Deterministic catalog/global audit after all 338 SSv2 conversion tasks pass.
#SBATCH --job-name=ssv2-video-finalize
#SBATCH --partition=amd-mi355x
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"

repo_root=$(pwd -P)
case "$repo_root" in
  */levjepa-lance) ;;
  *) echo "refusing to run outside levjepa-lance: $repo_root" >&2; exit 2 ;;
esac

ssv2_root=$(realpath -e "${SSV2_ROOT:-$repo_root/../ssv2}")
output_root=$(realpath -e "${SSV2_VIDEO_LANCE_OUTPUT:-$ssv2_root/full/video_lance_fps8_clip64_crf18_gop4_b0}")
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
export LANCE_CPU_THREADS=4
export LANCE_IO_THREADS=8
export TOKIO_WORKER_THREADS=8
export RAYON_NUM_THREADS=8

echo "finalizing $output_root on $(hostname)"
srun --ntasks=1 --cpus-per-task="${SLURM_CPUS_PER_TASK:-16}" \
  --cpu-bind=none --kill-on-bad-exit=1 \
  scripts/run_python.sh scripts/finalize_ssv2_full_video_lance.py \
    --root "$ssv2_root" \
    --output-root "$output_root" \
    --sample-decodes "${SSV2_VIDEO_LANCE_SAMPLE_DECODES:-128}"

test -s "$output_root/catalog.json"
test -s "$output_root/retained.tsv"
test -s "$output_root/audit/global_audit.json"
du -sh "$output_root"
