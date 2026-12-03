#!/usr/bin/env python3
"""Freeze bounded waves of missing BVD parts for failure-isolated arrays."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from scripts import download_bvd_subset as downloader
from scripts import stream_bvd_video_lance as stream


FORMAT = "LeVJEPA BVD independent worker wave plan v2"


def build_worker_plan(root: Path, wave_size: int) -> tuple[Path, dict]:
    root = root.resolve()
    plan = downloader.load_plan(root)
    manifest = stream.load_json(stream.manifest_path(root))
    stream.validate_plan_manifest(plan, manifest)
    files = manifest["files"]
    completed = {
        index
        for index, source in enumerate(files)
        if stream.valid_receipt(root, index, source)
    }
    missing = [index for index in range(len(plan["files"])) if index not in completed]
    waves = [
        missing[start : start + wave_size]
        for start in range(0, len(missing), wave_size)
    ]
    frozen = {
        "format": FORMAT,
        "root": str(root),
        "repository": plan["repository"],
        "revision": plan["revision"],
        "target_parts": len(plan["files"]),
        "completed_parts_at_plan": len(completed),
        "missing_parts": len(missing),
        "wave_size": wave_size,
        "waves": waves,
    }
    payload = downloader.canonical_json(frozen)
    digest = hashlib.sha256(payload).hexdigest()
    path = root / "streaming" / "worker_plans" / f"{digest[:20]}.json"
    if path.exists():
        if path.read_bytes() != payload:
            raise RuntimeError(f"worker-plan digest collision: {path}")
    else:
        downloader.atomic_json(path, frozen)
    return path, frozen


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--wave-size", type=int, default=1000)
    args = parser.parse_args()
    if not 1 <= args.wave_size <= 1000:
        parser.error("--wave-size must be within Slurm's 1--1000 array limit")
    path, plan = build_worker_plan(args.root, args.wave_size)
    print(
        json.dumps(
            {
                "path": str(path),
                "completed_parts": plan["completed_parts_at_plan"],
                "missing_parts": plan["missing_parts"],
                "waves": len(plan["waves"]),
                "wave_size": plan["wave_size"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
