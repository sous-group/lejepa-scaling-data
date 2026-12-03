#!/bin/bash
# Prepare a 20 TB plan, freeze missing parts into node-sized waves, then submit
# independent one-TAR workers restricted to two through four allowed nodes.
set -euo pipefail
repo_root=$(cd "$(dirname "$0")/.." && pwd -P)
cd "$repo_root"
root="${BVD_ROOT:-/path/to/your/data/bvd-v-55m}"
target_lance_bytes="${BVD_TARGET_LANCE_BYTES:-20000000000000}"
mode="${1:---dry-run}"
worker_nodelist="${BVD_WORKER_NODELIST:-node_name-[1,2]}"
worker_nodes=$(scontrol show hostnames "$worker_nodelist" | wc -l)
(( worker_nodes >= 2 && worker_nodes <= 4 )) || {
  echo "BVD_WORKER_NODELIST must resolve to 2--4 nodes" >&2
  exit 2
}
parallel_workers="${BVD_PARALLEL_WORKERS:-$((worker_nodes * 16))}"
wave_size="${BVD_WAVE_SIZE:-1000}"
[[ "$mode" == --dry-run || "$mode" == --submit ]] || {
  echo "usage: $0 [--dry-run|--submit]" >&2
  exit 2
}

scripts/run_python.sh scripts/download_bvd_subset.py \
  --root "$root" \
  --target-lance-bytes "$target_lance_bytes" \
  --extend-plan \
  --plan-only

scripts/run_python.sh - "$root" <<'PY'
import json
import sys
from pathlib import Path
from scripts import build_bvd_video_lance as bvd
root = Path(sys.argv[1])
plan = json.loads((root / "download_manifest.json").read_text())
source = json.loads((root / "full" / bvd.OUTPUT_NAME / "source_manifest.json").read_text())
assert plan["files"][:len(source["files"])]
assert [x["rfilename"] for x in plan["files"][:len(source["files"])]] == [x["path"] for x in source["files"]]
print(json.dumps({
    "root": str(root),
    "existing_parts": len(source["files"]),
    "target_parts": len(plan["files"]),
    "new_parts": len(plan["files"]) - len(source["files"]),
    "target_source_bytes": plan["selected_bytes"],
    "requested_lance_bytes": plan.get("sizing", {}).get("requested_lance_bytes"),
}, indent=2))
PY

worker_plan_json=$(scripts/run_python.sh scripts/plan_bvd_worker_waves.py \
  --root "$root" --wave-size "$wave_size")
echo "$worker_plan_json"
worker_plan=$(scripts/run_python.sh -c \
  'import json,sys; print(json.load(sys.stdin)["path"])' <<<"$worker_plan_json")

if [[ "$mode" == --dry-run ]]; then
  scripts/run_python.sh scripts/submit_bvd_worker_waves.py \
    --root "$root" \
    --worker-plan "$worker_plan" \
    --nodelist "$worker_nodelist" \
    --parallel "$parallel_workers" \
    --dry-run
  echo "dry-run complete; no Slurm job submitted"
  exit 0
fi
mkdir -p logs
scripts/run_python.sh scripts/submit_bvd_worker_waves.py \
  --root "$root" \
  --worker-plan "$worker_plan" \
  --nodelist "$worker_nodelist" \
  --parallel "$parallel_workers"
