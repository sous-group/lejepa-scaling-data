#!/bin/bash
# Submit conversion -> finalization. Optionally depend on an extraction job ID.

set -euo pipefail
cd "$(dirname "$0")/.."

repo_root=$(pwd -P)
case "$repo_root" in
  */levjepa-lance) ;;
  *) echo "refusing to run outside levjepa-lance: $repo_root" >&2; exit 2 ;;
esac

if (( $# > 1 )); then
  echo "usage: $0 [ssv2-extraction-job-id]" >&2
  exit 2
fi

dependency=()
if (( $# == 1 )); then
  [[ "$1" =~ ^[0-9]+$ ]] || { echo "invalid extraction job ID: $1" >&2; exit 2; }
  dependency=("--dependency=afterok:$1")
fi

build_submission=$(sbatch --parsable "${dependency[@]}" \
  slurm/build_ssv2_full_video_lance_array.slurm)
build_job=${build_submission%%;*}
[[ "$build_job" =~ ^[0-9]+$ ]] || {
  echo "unexpected build sbatch result: $build_submission" >&2
  exit 1
}
finalize_submission=$(sbatch --parsable --dependency="afterok:$build_job" \
  slurm/finalize_ssv2_full_video_lance.slurm)
finalize_job=${finalize_submission%%;*}
[[ "$finalize_job" =~ ^[0-9]+$ ]] || {
  echo "unexpected finalizer sbatch result: $finalize_submission" >&2
  exit 1
}

echo "SSv2 video-Lance build array: $build_job"
echo "SSv2 video-Lance finalizer:   $finalize_job"
