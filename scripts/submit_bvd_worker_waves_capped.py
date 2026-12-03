#!/usr/bin/env python3
"""Submit resumable BVD waves with a fixed CPU budget on each idle node."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess

from scripts import download_bvd_subset as downloader
from scripts.plan_bvd_worker_waves import FORMAT as PLAN_FORMAT


FORMAT = "LeVJEPA BVD capped per-node worker submission v1"
CPUS_PER_WORKER = 16
SLURM_BIN = Path("/path/to/your/slurm/bin")


def slurm_command(name: str) -> str:
    found = shutil.which(name)
    if found is not None:
        return found
    fallback = SLURM_BIN / name
    if not fallback.is_file():
        raise RuntimeError(f"Slurm command is unavailable: {name}")
    return str(fallback)


def output(command: list[str]) -> str:
    return subprocess.run(
        command, check=True, capture_output=True, text=True
    ).stdout.strip()


def job_id(command: list[str]) -> str:
    value = output(command).split(";", 1)[0]
    if not value.isdigit():
        raise RuntimeError(f"unexpected sbatch result: {value}")
    return value


def node_workers(node: str, cpu_fraction: float) -> tuple[int, int, str, int]:
    record = output([slurm_command("scontrol"), "show", "node", node])
    fields = dict(re.findall(r"\b(\w+)=([^\s]+)", record))
    if fields.get("NodeName") != node:
        raise RuntimeError(f"could not inspect node {node}")
    state = fields.get("State", "")
    allocated = int(fields["CPUAlloc"])
    total = int(fields["CPUTot"])
    workers = int(total * cpu_fraction) // CPUS_PER_WORKER
    if workers < 1:
        raise RuntimeError(f"node {node} has insufficient CPU budget")
    return total, workers, state, allocated


def array_spec(slots: list[int], throttle: int) -> str:
    if not slots:
        raise ValueError("empty array lane")
    runs: list[str] = []
    first = last = slots[0]
    for slot in slots[1:]:
        if slot == last + 1:
            last = slot
            continue
        runs.append(str(first) if first == last else f"{first}-{last}")
        first = last = slot
    runs.append(str(first) if first == last else f"{first}-{last}")
    return ",".join(runs) + f"%{throttle}"


def wave_lanes(size: int, workers_per_node: list[int]) -> list[list[int]]:
    batch_size = sum(workers_per_node)
    lanes: list[list[int]] = [[] for _ in workers_per_node]
    # Deal adjacent parts across nodes instead of assigning one contiguous
    # block per node.  This keeps the ordered-manifest frontier balanced when
    # one node finishes its conversions sooner than another.
    deal_order = [
        lane
        for worker in range(max(workers_per_node))
        for lane, capacity in enumerate(workers_per_node)
        if worker < capacity
    ]
    if len(deal_order) != batch_size:
        raise RuntimeError("worker lane schedule does not match batch size")
    for slot in range(size):
        lanes[deal_order[slot % batch_size]].append(slot)
    return lanes


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--worker-plan", type=Path, required=True)
    parser.add_argument("--nodes", nargs="+", required=True)
    parser.add_argument("--cpu-fraction", type=float, default=0.75)
    parser.add_argument("--attempt", type=int, default=1)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if not 0 < args.cpu_fraction <= 1:
        parser.error("--cpu-fraction must be in (0, 1]")
    if len(set(args.nodes)) != len(args.nodes):
        parser.error("--nodes must be unique")
    if args.attempt < 1:
        parser.error("--attempt must be positive")

    root = args.root.resolve()
    worker_plan = args.worker_plan.resolve()
    plan = json.loads(worker_plan.read_text())
    if plan.get("format") != PLAN_FORMAT or plan.get("root") != str(root):
        raise RuntimeError("worker plan identity changed")
    capacities = [node_workers(node, args.cpu_fraction) for node in args.nodes]
    workers_per_node = [workers for _, workers, _, _ in capacities]
    batch_size = sum(workers_per_node)
    if batch_size < 2:
        raise RuntimeError("at least two worker slots are required")
    summary = {
        "worker_plan": str(worker_plan),
        "missing_parts": plan["missing_parts"],
        "waves": len(plan["waves"]),
        "nodes": [
            {"name": node, "cpus": total, "workers": workers,
             "requested_cpus": workers * CPUS_PER_WORKER}
            for node, (total, workers, _, _) in zip(args.nodes, capacities, strict=True)
        ],
        "manifest_batch_size": batch_size,
    }
    print(json.dumps(summary, indent=2), flush=True)
    if args.dry_run:
        return

    identity = json.dumps(
        [str(worker_plan), args.nodes, args.cpu_fraction, workers_per_node, args.attempt]
    ).encode()
    suffix = hashlib.sha256(identity).hexdigest()[:12]
    path = root / "streaming" / "worker_submissions" / f"{worker_plan.stem}-capped-{suffix}.json"
    if path.exists():
        submission = json.loads(path.read_text())
        if any(
            submission.get(key) != value
            for key, value in (
                ("format", FORMAT), ("worker_plan", str(worker_plan)),
                ("nodes", args.nodes), ("workers_per_node", workers_per_node),
                ("manifest_batch_size", batch_size),
                ("attempt", args.attempt),
            )
        ):
            raise RuntimeError(f"existing submission changed: {path}")
    else:
        for node, (total, workers, state, allocated) in zip(
            args.nodes, capacities, strict=True
        ):
            requested = workers * CPUS_PER_WORKER
            if state not in {"IDLE", "MIXED"} or allocated + requested > total:
                raise RuntimeError(
                    f"node {node} lacks the requested free CPU capacity: "
                    f"state={state}, CPUAlloc={allocated}, requested={requested}, "
                    f"CPUTot={total}"
                )
        submission = {
            "format": FORMAT,
            "status": "submitting",
            "root": str(root),
            "worker_plan": str(worker_plan),
            "nodes": args.nodes,
            "workers_per_node": workers_per_node,
            "manifest_batch_size": batch_size,
            "attempt": args.attempt,
            "waves": [],
            "finalizer_job": None,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        downloader.atomic_json(path, submission)

    repo = Path(__file__).resolve().parents[1]
    previous: list[str] = []
    for wave_index, parts in enumerate(plan["waves"]):
        if not parts or len(parts) > 1000:
            raise RuntimeError(f"invalid wave {wave_index}: {len(parts)}")
        if len(submission["waves"]) == wave_index:
            submission["waves"].append({"wave": wave_index, "jobs": {}})
            downloader.atomic_json(path, submission)
        wave_record = submission["waves"][wave_index]
        if wave_record["wave"] != wave_index:
            raise RuntimeError("submission wave order changed")
        lanes = wave_lanes(len(parts), workers_per_node)
        for node, throttle, slots in zip(
            args.nodes, workers_per_node, lanes, strict=True
        ):
            if not slots or node in wave_record["jobs"]:
                continue
            command = [
                slurm_command("sbatch"), "--parsable", f"--nodelist={node}",
                f"--array={array_spec(slots, throttle)}",
                "--export=ALL,"
                f"BVD_ROOT={root},BVD_WORKER_PLAN={worker_plan},"
                f"BVD_WORKER_WAVE={wave_index},BVD_MANIFEST_BATCH_SIZE={batch_size}",
            ]
            if previous:
                command.append("--dependency=afterok:" + ":".join(previous))
            command.append(str(repo / "slurm" / "bvd_stream_worker_array.slurm"))
            wave_record["jobs"][node] = job_id(command)
            downloader.atomic_json(path, submission)
        previous = list(wave_record["jobs"].values())
        print(f"submitted_wave={wave_index + 1}/{len(plan['waves'])} jobs={previous}", flush=True)

    if submission["finalizer_job"] is None:
        command = [
            slurm_command("sbatch"), "--parsable", f"--nodelist={args.nodes[0]}",
            f"--export=ALL,BVD_ROOT={root}",
        ]
        if previous:
            command.append("--dependency=afterok:" + ":".join(previous))
        command.append(str(repo / "slurm" / "finalize_bvd_verified_workers.slurm"))
        submission["finalizer_job"] = job_id(command)
    submission["status"] = "submitted"
    submission["submitted_at"] = datetime.now(timezone.utc).isoformat()
    downloader.atomic_json(path, submission)
    print(json.dumps({"submission": str(path), "finalizer_job": submission["finalizer_job"]}, indent=2))


if __name__ == "__main__":
    main()
