#!/usr/bin/env bash
# Submit both PE-Video conversion arrays followed by the global finalizer.
# An optional job ID makes both arrays wait for a downloader/preparation job.

set -euo pipefail
cd "$(dirname "$0")/.."

if (( $# > 1 )); then
  echo "usage: $0 [download-or-preparation-job-id]" >&2
  exit 2
fi

dependency=()
if (( $# == 1 )); then
  [[ "$1" =~ ^[0-9]+$ ]] || {
    echo "dependency job ID must be numeric: $1" >&2
    exit 2
  }
  dependency=(--dependency="afterok:$1")
fi

command -v sbatch >/dev/null
mkdir -p logs

head_submission=$(sbatch --parsable "${dependency[@]}" \
  --array=0-999%8 slurm/build_pe_video_full_video_lance_array.slurm)
head_job=${head_submission%%;*}
tail_submission=$(sbatch --parsable "${dependency[@]}" \
  --array=0-967%8 --export=ALL,PE_INDEX_OFFSET=1000 \
  slurm/build_pe_video_full_video_lance_array.slurm)
tail_job=${tail_submission%%;*}
for job_id in "$head_job" "$tail_job"; do
  [[ "$job_id" =~ ^[0-9]+$ ]] || {
    echo "unexpected sbatch result: $job_id" >&2
    exit 1
  }
done

final_submission=$(sbatch --parsable \
  --dependency="afterok:$head_job:$tail_job" \
  slurm/finalize_pe_video_full_video_lance.slurm)
final_job=${final_submission%%;*}
[[ "$final_job" =~ ^[0-9]+$ ]] || {
  echo "unexpected finalizer sbatch result: $final_submission" >&2
  exit 1
}

echo "PE-Video head build array: $head_job"
echo "PE-Video tail build array: $tail_job (offset=1000)"
echo "PE-Video finalizer:        $final_job"
