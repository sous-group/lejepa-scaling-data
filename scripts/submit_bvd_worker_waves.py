#!/usr/bin/env python3
"""Submit bounded BVD worker arrays across two to four conversion nodes."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess

from scripts import download_bvd_subset as downloader
from scripts.plan_bvd_worker_waves import FORMAT


SUBMISSION_FORMAT = "LeVJEPA BVD independent worker submission v2"


def command_output(command: list[str]) -> str:
    return subprocess.run(
        command, check=True, capture_output=True, text=True
    ).stdout.strip()


def job_id(output: str) -> str:
    value = output.split(";", 1)[0]
    if not value.isdigit():
        raise RuntimeError(f"unexpected sbatch result: {output}")
    return value


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--worker-plan", type=Path, required=True)
    parser.add_argument("--nodelist", default="node_name-[1,2]")
    parser.add_argument("--parallel", type=int)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.parallel is not None and args.parallel < 1:
        parser.error("--parallel must be positive")
    root = args.root.resolve()
    worker_plan_path = args.worker_plan.resolve()
    plan = json.loads(worker_plan_path.read_text())
    if plan.get("format") != FORMAT or plan.get("root") != str(root):
        raise RuntimeError("worker plan identity changed")
    hosts = command_output(["scontrol", "show", "hostnames", args.nodelist]).splitlines()
    if not 2 <= len(hosts) <= 4 or len(set(hosts)) != len(hosts):
        raise RuntimeError(f"worker nodelist must resolve to 2--4 unique nodes: {hosts}")
    parallel = args.parallel or 16 * len(hosts)
    if parallel > 16 * len(hosts):
        raise RuntimeError(
            f"parallel={parallel} exceeds 16 workers/node across {len(hosts)} nodes"
        )
    waves = plan["waves"]
    print(
        json.dumps(
            {
                "root": str(root),
                "worker_plan": str(worker_plan_path),
                "missing_parts": plan["missing_parts"],
                "waves": len(waves),
                "parallel": parallel,
                "allowed_nodes": hosts,
                "worker_resources": (
                    "16 CPUs, 64G, one node-local TAR per array task"
                ),
            },
            indent=2,
        ),
        flush=True,
    )
    if args.dry_run:
        return

    repo = Path(__file__).resolve().parents[1]
    submission_path = (
        root
        / "streaming"
        / "worker_submissions"
        / f"{worker_plan_path.stem}.json"
    )
    if submission_path.exists():
        submission = json.loads(submission_path.read_text())
        if (
            submission.get("format") != SUBMISSION_FORMAT
            or submission.get("worker_plan") != str(worker_plan_path)
            or submission.get("allowed_nodes") != hosts
            or int(submission.get("parallel", -1)) != parallel
        ):
            raise RuntimeError(f"existing worker submission changed: {submission_path}")
    else:
        submission = {
            "format": SUBMISSION_FORMAT,
            "status": "submitting",
            "root": str(root),
            "worker_plan": str(worker_plan_path),
            "allowed_nodes": hosts,
            "parallel": parallel,
            "worker_resources": "16 CPUs, 64G, one node-local TAR per array task",
            "wave_jobs": [],
            "finalizer_job": None,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        downloader.atomic_json(submission_path, submission)

    wave_jobs = submission["wave_jobs"]
    if len(wave_jobs) > len(waves):
        raise RuntimeError("submission has more jobs than frozen waves")
    previous = wave_jobs[-1]["job_id"] if wave_jobs else None
    for wave_index in range(len(wave_jobs), len(waves)):
        wave = waves[wave_index]
        if not wave or len(wave) > 1000:
            raise RuntimeError(f"invalid worker wave {wave_index}: {len(wave)}")
        command = [
            "sbatch",
            "--parsable",
            f"--nodelist={args.nodelist}",
            f"--array=0-{len(wave) - 1}%{parallel}",
            "--export="
            f"ALL,BVD_ROOT={root},BVD_WORKER_PLAN={worker_plan_path},"
            f"BVD_WORKER_WAVE={wave_index},BVD_MANIFEST_BATCH_SIZE={parallel}",
        ]
        if previous is not None:
            command.append(f"--dependency=afterok:{previous}")
        command.append(str(repo / "slurm" / "bvd_stream_worker_array.slurm"))
        current = job_id(command_output(command))
        wave_jobs.append(
            {
                "wave": wave_index,
                "job_id": current,
                "parts": wave,
                "dependency": previous,
            }
        )
        previous = current
        downloader.atomic_json(submission_path, submission)
        if (wave_index + 1) % 20 == 0 or wave_index + 1 == len(waves):
            print(
                f"submitted_waves={wave_index + 1}/{len(waves)} "
                f"last_job={current}",
                flush=True,
            )

    if submission.get("finalizer_job") is None:
        command = [
            "sbatch",
            "--parsable",
            f"--nodelist={args.nodelist}",
            f"--export=ALL,BVD_ROOT={root}",
        ]
        if previous is not None:
            command.append(f"--dependency=afterok:{previous}")
        command.append(str(repo / "slurm" / "finalize_bvd_verified_workers.slurm"))
        submission["finalizer_job"] = job_id(command_output(command))
    submission["status"] = "submitted"
    submission["completed_at"] = datetime.now(timezone.utc).isoformat()
    downloader.atomic_json(submission_path, submission)
    print(
        json.dumps(
            {
                "submission": str(submission_path),
                "first_wave_job": wave_jobs[0]["job_id"] if wave_jobs else None,
                "last_wave_job": previous,
                "finalizer_job": submission["finalizer_job"],
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
