#!/usr/bin/env python3
"""Freeze immutable source plans for streamed robotics video conversion."""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import time
from typing import Any

import requests

try:
    from scripts import build_ssv2_full_video_lance_shard as media
except ModuleNotFoundError:
    import build_ssv2_full_video_lance_shard as media


FORMAT = "LeVJEPA robotics immutable source plan v1"
HF_API = "https://huggingface.co/api/datasets"
TOKEN_PATH = Path.home() / ".cache" / "huggingface" / "token"
DROID_VIEWS = (
    "observation.images.exterior_image_1_left",
    "observation.images.exterior_image_2_left",
    "observation.images.wrist_image_left",
)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def token() -> str:
    value = os.environ.get("HF_TOKEN", "").strip()
    if not value and TOKEN_PATH.is_file():
        value = TOKEN_PATH.read_text().strip()
    if not value:
        raise RuntimeError("Hugging Face token is unavailable")
    return value


def session() -> requests.Session:
    result = requests.Session()
    result.headers.update({"Authorization": f"Bearer {token()}"})
    return result


def get_with_retry(
    client: requests.Session,
    url: str,
    *,
    params: dict[str, Any] | None = None,
    attempts: int = 12,
) -> requests.Response:
    for attempt in range(attempts):
        response = client.get(url, params=params, timeout=180)
        if response.status_code != 429 and response.status_code < 500:
            response.raise_for_status()
            return response
        retry_after = response.headers.get("retry-after")
        delay = float(retry_after) if retry_after else min(120.0, 2.0**attempt)
        time.sleep(max(1.0, delay))
    response.raise_for_status()
    raise AssertionError("unreachable")


def repo_info(repo: str) -> dict[str, Any]:
    response = get_with_retry(
        session(), f"{HF_API}/{repo}", params={"blobs": "true"}
    )
    return response.json()


def lfs_sha(item: dict[str, Any]) -> str:
    lfs = item.get("lfs") or {}
    value = str(lfs.get("sha256") or lfs.get("oid") or "")
    if not re.fullmatch(r"[0-9a-f]{64}", value):
        raise RuntimeError(f"missing immutable SHA-256 for {item.get('rfilename') or item.get('path')}")
    return value


def canonical_plan(plan: dict[str, Any], output: Path) -> None:
    files = plan.get("files", [])
    if not files:
        raise RuntimeError("refusing to write an empty source plan")
    for index, item in enumerate(files):
        if int(item.get("index", -1)) != index:
            raise RuntimeError("source plan indexes are not contiguous")
    plan["source_parts"] = len(files)
    plan["source_bytes"] = sum(int(item["bytes"]) for item in files)
    plan["source_videos"] = sum(int(item["videos"]) for item in files)
    media.atomic_bytes(output, media.canonical_json(plan))


def hf_tar_plan(dataset: str, output: Path, target_bytes: int | None) -> None:
    if dataset == "agibot_world_beta":
        repo = "agibot-world/AgiBotWorld-Beta"
        prefix = "observations/"
        policy = "all official observation TARs; every RGB MP4 camera stream"
    elif dataset == "egocentric_100k":
        repo = "builddotai/Egocentric-100K"
        prefix = "factory"
        policy = (
            "deterministic SHA-256-ranked round-robin over all factories, "
            "without replacement, capped near the requested source-byte budget"
        )
    else:
        raise ValueError(dataset)

    info = repo_info(repo)
    candidates = []
    for item in info.get("siblings", []):
        path = str(item.get("rfilename", ""))
        if path.startswith(prefix) and path.endswith(".tar"):
            candidates.append(
                {
                    "rfilename": path,
                    "size": int(item["size"]),
                    "sha256": lfs_sha(item),
                }
            )
    if not candidates:
        raise RuntimeError(f"no source TARs found for {repo}")

    if dataset == "egocentric_100k":
        if target_bytes is None or target_bytes < 1:
            raise RuntimeError("Egocentric-100K requires --target-bytes")
        revision = str(info["sha"])
        groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for item in candidates:
            factory = item["rfilename"].split("/", 1)[0]
            rank = hashlib.sha256(
                f"{revision}:{item['rfilename']}".encode("utf-8")
            ).hexdigest()
            groups[factory].append({**item, "rank": rank})
        for values in groups.values():
            values.sort(key=lambda value: (value["rank"], value["rfilename"]))
        selected: list[dict[str, Any]] = []
        total = 0
        round_index = 0
        factories = sorted(groups)
        while True:
            progressed = False
            for factory in factories:
                values = groups[factory]
                if round_index >= len(values):
                    continue
                progressed = True
                candidate = values[round_index]
                if total + int(candidate["size"]) <= target_bytes:
                    selected.append(candidate)
                    total += int(candidate["size"])
            if not progressed:
                break
            round_index += 1
        # Fill the final small gap from every unselected item by deterministic rank.
        picked = {item["rfilename"] for item in selected}
        remaining = sorted(
            (item for values in groups.values() for item in values if item["rfilename"] not in picked),
            key=lambda item: (item["rank"], item["rfilename"]),
        )
        for candidate in remaining:
            if total + int(candidate["size"]) <= target_bytes:
                selected.append(candidate)
                total += int(candidate["size"])
        candidates = selected
    else:
        candidates.sort(key=lambda item: item["rfilename"])

    files = []
    for index, item in enumerate(candidates):
        files.append(
            {
                "index": index,
                "kind": "hf_tar",
                "rfilename": item["rfilename"],
                "bytes": int(item["size"]),
                "sha256": item["sha256"],
                # The exact MP4 count is audited after the TAR reaches node-local scratch.
                "videos": 0,
            }
        )
    plan = {
        "format": FORMAT,
        "status": "complete",
        "created_at": utc_now(),
        "dataset": dataset,
        "repository": repo,
        "revision": str(info["sha"]),
        "source_kind": "hf_tar",
        "selection_policy": policy,
        "requested_source_bytes": target_bytes,
        "files": files,
    }
    # Source video counts are unknown before TAR inventory. Keep the plan-level
    # count explicit rather than pretending each TAR is one video.
    plan["source_parts"] = len(files)
    plan["source_bytes"] = sum(int(item["bytes"]) for item in files)
    plan["source_videos"] = None
    media.atomic_bytes(output, media.canonical_json(plan))


def parse_next(link: str | None) -> str | None:
    if not link:
        return None
    match = re.search(r'<([^>]+)>;\s*rel="next"', link)
    return match.group(1) if match else None


def list_tree(repo: str, revision: str, path: str) -> list[dict[str, Any]]:
    url = f"{HF_API}/{repo}/tree/{revision}/{path}"
    result: list[dict[str, Any]] = []
    client = session()
    while url:
        response = get_with_retry(
            client,
            url,
            params={"limit": 100, "expand": "true"} if "?" not in url else None,
        )
        result.extend(response.json())
        url = parse_next(response.headers.get("link"))
    return result


def droid_directory(repo: str, revision: str, chunk: int, view: str) -> list[dict[str, Any]]:
    directory = f"videos/chunk-{chunk:03d}/{view}"
    rows = list_tree(repo, revision, directory)
    result = []
    for row in rows:
        if row.get("type") != "file" or not str(row.get("path", "")).endswith(".mp4"):
            continue
        lfs = row.get("lfs") or {}
        digest = str(lfs.get("oid") or "")
        if not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise RuntimeError(f"DROID file lacks immutable LFS digest: {row.get('path')}")
        result.append(
            {
                "path": str(row["path"]),
                "size": int(row["size"]),
                "sha256": digest,
                "view": view,
            }
        )
    return sorted(result, key=lambda item: item["path"])


def droid_plan(output: Path, workers: int) -> None:
    repo = "cadene/droid"
    info = repo_info(repo)
    revision = str(info["sha"])
    root_rows = list_tree(repo, revision, "videos")
    chunks = sorted(
        int(str(row["path"]).rsplit("-", 1)[-1])
        for row in root_rows
        if row.get("type") == "directory" and re.fullmatch(r"videos/chunk-\d{3}", str(row.get("path", "")))
    )
    if not chunks:
        raise RuntimeError("DROID video chunks are unavailable")
    grouped: dict[int, list[dict[str, Any]]] = defaultdict(list)
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futures = {
            pool.submit(droid_directory, repo, revision, chunk, view): (chunk, view)
            for chunk in chunks
            for view in DROID_VIEWS
        }
        for future in as_completed(futures):
            chunk, _view = futures[future]
            grouped[chunk].extend(future.result())

    files = []
    for index, chunk in enumerate(chunks):
        videos = sorted(grouped[chunk], key=lambda item: item["path"])
        episode_views: dict[str, set[str]] = defaultdict(set)
        for item in videos:
            episode_views[Path(item["path"]).name].add(item["view"])
        if any(views != set(DROID_VIEWS) for views in episode_views.values()):
            raise RuntimeError(f"DROID chunk {chunk:03d} has incomplete camera views")
        files.append(
            {
                "index": index,
                "kind": "hf_files",
                "name": f"chunk-{chunk:03d}",
                "bytes": sum(int(item["size"]) for item in videos),
                "videos": len(videos),
                "source_episodes": len(episode_views),
                "files": videos,
            }
        )
    plan = {
        "format": FORMAT,
        "status": "complete",
        "created_at": utc_now(),
        "dataset": "droid",
        "repository": repo,
        "upstream": "official DROID RLDS 1.0.1",
        "adapter": "LeRobot v2.1 visual port preserving all three RGB camera streams",
        "revision": revision,
        "source_kind": "hf_files",
        "selection_policy": "all 92,233 episodes and all three RGB views",
        "camera_views": list(DROID_VIEWS),
        "files": files,
    }
    canonical_plan(plan, output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        required=True,
        choices=("agibot_world_beta", "egocentric_100k", "droid"),
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--target-bytes", type=int)
    parser.add_argument("--workers", type=int, default=24)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.dataset == "droid":
        droid_plan(args.output, args.workers)
    else:
        hf_tar_plan(args.dataset, args.output, args.target_bytes)
    result = json.loads(args.output.read_text())
    print(
        json.dumps(
            {
                "output": str(args.output),
                "dataset": result["dataset"],
                "revision": result["revision"],
                "source_parts": result["source_parts"],
                "source_bytes": result["source_bytes"],
                "source_videos": result.get("source_videos"),
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
