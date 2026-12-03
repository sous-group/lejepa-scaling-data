#!/bin/bash
# Submit the two offset conversion arrays and their deterministic finalizer.
# Usage: slurm/submit_k710_full_video_lance.sh [HEAD_DOWNLOAD_JOB TAIL_DOWNLOAD_JOB]

set -euo pipefail

if (( $# != 0 && $# != 2 )); then
  echo "usage: $0 [HEAD_DOWNLOAD_JOB_ID TAIL_DOWNLOAD_JOB_ID]" >&2
  exit 2
fi
head_dependency=()
tail_dependency=()
if (( $# == 2 )); then
  head_download_job=$1
  tail_download_job=$2
  for job_id in "$head_download_job" "$tail_download_job"; do
    [[ "$job_id" =~ ^[0-9]+$ ]] || {
      echo "download job IDs must be numeric, got: $job_id" >&2
      exit 2
    }
  done
  head_dependency=(--dependency="afterok:$head_download_job")
  tail_dependency=(--dependency="afterok:$tail_download_job")
fi

repo_root=$(pwd -P)
case "$repo_root" in
  */levjepa-lance) ;;
  *) echo "run from levjepa-lance, not $repo_root" >&2; exit 2 ;;
esac
command -v sbatch >/dev/null
mkdir -p logs

head_build_job=$(sbatch --parsable "${head_dependency[@]}" \
  --array=0-999%8 \
  slurm/build_k710_full_video_lance_array.slurm)
head_build_job=${head_build_job%%;*}
[[ "$head_build_job" =~ ^[0-9]+$ ]] || {
  echo "unexpected head build submission result: $head_build_job" >&2
  exit 1
}

tail_build_job=$(sbatch --parsable "${tail_dependency[@]}" \
  --array=0-541%8 \
  --export=ALL,K710_INDEX_OFFSET=1000 \
  slurm/build_k710_full_video_lance_array.slurm)
tail_build_job=${tail_build_job%%;*}
[[ "$tail_build_job" =~ ^[0-9]+$ ]] || {
  echo "unexpected tail build submission result: $tail_build_job" >&2
  exit 1
}

finalizer_job=$(sbatch --parsable \
  --dependency="afterok:$head_build_job:$tail_build_job" \
  slurm/finalize_k710_full_video_lance.slurm)
finalizer_job=${finalizer_job%%;*}
[[ "$finalizer_job" =~ ^[0-9]+$ ]] || {
  echo "unexpected finalizer submission result: $finalizer_job" >&2
  exit 1
}

echo "K710 head build array: $head_build_job"
echo "K710 tail build array: $tail_build_job (offset=1000)"
echo "K710 finalizer: $finalizer_job (afterok:$head_build_job:$tail_build_job)"
