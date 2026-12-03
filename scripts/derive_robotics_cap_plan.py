#!/usr/bin/env python3
"""Derive a deterministic, stratified capped plan from an immutable source plan."""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any

try:
    from scripts import build_ssv2_full_video_lance_shard as media
except ModuleNotFoundError:
    import build_ssv2_full_video_lance_shard as media


FORMAT = "LeVJEPA robotics capped source plan v1"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def group_key(entry: dict[str, Any]) -> str:
    fields = str(entry["rfilename"]).split("/")
    return fields[1] if len(fields) > 2 else fields[0]


def rank(revision: str, entry: dict[str, Any]) -> str:
    value = f"levjepa-cap-v1:{revision}:{entry['rfilename']}"
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def derive(args: argparse.Namespace) -> dict[str, Any]:
    parent_path = args.source_plan.resolve()
    parent = json.loads(parent_path.read_text())
    if parent.get("format") != "LeVJEPA robotics immutable source plan v1":
        raise RuntimeError(f"unsupported parent plan: {parent_path}")
    if parent.get("source_kind") != "hf_tar":
        raise RuntimeError("capped plan derivation currently requires hf_tar entries")
    if not 0 < args.planning_ratio <= 1:
        raise RuntimeError("--planning-ratio must be in (0, 1]")
    if not 0 < args.planning_output_bytes <= args.output_cap_bytes:
        raise RuntimeError("planning output must be positive and no larger than the cap")

    source_budget = int(args.planning_output_bytes / args.planning_ratio)
    revision = str(parent["revision"])
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for original in parent["files"]:
        candidate = dict(original)
        candidate["parent_index"] = int(original["index"])
        candidate["selection_rank"] = rank(revision, original)
        groups[group_key(original)].append(candidate)
    for values in groups.values():
        values.sort(key=lambda value: (value["selection_rank"], value["rfilename"]))

    selected: list[dict[str, Any]] = []
    selected_names: set[str] = set()
    selected_bytes = 0
    round_index = 0
    group_names = sorted(groups)
    while True:
        progressed = False
        for name in group_names:
            values = groups[name]
            if round_index >= len(values):
                continue
            progressed = True
            candidate = values[round_index]
            size = int(candidate["bytes"])
            if selected_bytes + size <= source_budget:
                selected.append(candidate)
                selected_names.add(str(candidate["rfilename"]))
                selected_bytes += size
        if not progressed:
            break
        round_index += 1

    # Deterministically fill small gaps left by round-robin selection.
    remaining = sorted(
        (
            value
            for values in groups.values()
            for value in values
            if str(value["rfilename"]) not in selected_names
        ),
        key=lambda value: (
            int(value["bytes"]),
            value["selection_rank"],
            value["rfilename"],
        ),
    )
    for candidate in remaining:
        size = int(candidate["bytes"])
        if selected_bytes + size <= source_budget:
            selected.append(candidate)
            selected_names.add(str(candidate["rfilename"]))
            selected_bytes += size

    # Shuffle load deterministically by selection rank, then assign contiguous
    # part indexes required by the conversion/finalization contract.
    selected.sort(key=lambda value: (value["selection_rank"], value["rfilename"]))
    files = []
    for index, candidate in enumerate(selected):
        item = dict(candidate)
        item["index"] = index
        files.append(item)

    output = {
        "format": "LeVJEPA robotics immutable source plan v1",
        "status": "complete",
        "created_at": utc_now(),
        "dataset": parent["dataset"],
        "repository": parent["repository"],
        "revision": revision,
        "source_kind": parent["source_kind"],
        "selection_policy": (
            "deterministic SHA-256-ranked round-robin across source task groups, "
            "then smallest-first deterministic gap fill"
        ),
        "cap": {
            "format": FORMAT,
            "output_cap_bytes": args.output_cap_bytes,
            "planning_output_bytes": args.planning_output_bytes,
            "planning_output_per_source_byte": args.planning_ratio,
            "source_budget_bytes": source_budget,
            "projected_output_bytes": int(selected_bytes * args.planning_ratio),
            "parent_plan": str(parent_path),
            "parent_plan_sha256": media.sha256_file(parent_path),
            "parent_source_parts": len(parent["files"]),
            "parent_source_bytes": sum(int(item["bytes"]) for item in parent["files"]),
        },
        "source_parts": len(files),
        "source_bytes": selected_bytes,
        "source_videos": None,
        "files": files,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    media.atomic_bytes(args.output, media.canonical_json(output))
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-plan", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--output-cap-bytes", type=int, required=True)
    parser.add_argument("--planning-output-bytes", type=int, required=True)
    parser.add_argument("--planning-ratio", type=float, required=True)
    args = parser.parse_args()
    plan = derive(args)
    print(
        json.dumps(
            {
                "output": str(args.output.resolve()),
                "source_parts": plan["source_parts"],
                "source_bytes": plan["source_bytes"],
                "projected_output_bytes": plan["cap"]["projected_output_bytes"],
                "output_cap_bytes": plan["cap"]["output_cap_bytes"],
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
