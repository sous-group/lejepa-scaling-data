#!/bin/bash
#SBATCH --partition=amd-mi355x
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --time=1-00:00:00
#SBATCH --output=/path/to/your/levjepa-lance/logs/%x-%j.out
#SBATCH --error=/path/to/your/levjepa-lance/logs/%x-%j.err

set -euo pipefail
repo=/path/to/your/levjepa-lance
: "${ROBOTICS_DATA_ROOT:?ROBOTICS_DATA_ROOT is required}"
: "${ROBOTICS_PLAN:?ROBOTICS_PLAN is required}"
export PYTHONUNBUFFERED=1
srun "$repo/.venv/bin/python" "$repo/scripts/robotics_video_lance.py" \
  --root "$ROBOTICS_DATA_ROOT" \
  --plan "$ROBOTICS_PLAN" \
  --finalize
