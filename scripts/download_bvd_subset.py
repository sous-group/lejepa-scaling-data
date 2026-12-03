#!/usr/bin/env python3
"""Plan and resumably download a frozen BVD-V-55M TAR subset.

The planner selects lexicographically ordered TARs from an immutable Hugging
Face revision until their cumulative source size reaches ``--target-bytes``.
The downloader verifies every completed TAR against its LFS SHA-256.  Partial
files use HTTP range requests and are safe to resume after job preemption.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sys
import time
from typing import Any
import urllib.error
import urllib.parse
import urllib.request


REPOSITORY = "laion/BVD-V-55M"
DEFAULT_REVISION = "503ca9267367fabef1f5b8326b734ccc18185490"
TAR_PATTERN = re.compile(r"^data/[0-9]+\.tar$")
CHUNK_BYTES = 8 << 20
NEXT_LINK_PATTERN = re.compile(r'<([^>]+)>;\s*rel="next"')


def canonical_json(value: Any) -> bytes:
    return (json.dumps(value, indent=2, sort_keys=True) + "\n").encode()


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("xb") as handle:
        handle.write(canonical_json(value))
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(CHUNK_BYTES):
            digest.update(block)
    return digest.hexdigest()


def token() -> str:
    value = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if value:
        return value.strip()
    path = Path.home() / ".cache" / "huggingface" / "token"
    if path.is_file():
        return path.read_text().strip()
    raise RuntimeError(
        "Hugging Face authentication is required; set HF_TOKEN or log in once"
    )


def request(url: str, authentication: str, *, start: int | None = None):
    headers = {
        "Authorization": f"Bearer {authentication}",
        "User-Agent": "levjepa-lance-bvd-downloader/1",
    }
    if start is not None:
        headers["Range"] = f"bytes={start}-"
    return urllib.request.Request(url, headers=headers)


def remote_entries(revision: str, authentication: str) -> list[dict[str, Any]]:
    quoted = urllib.parse.quote(revision, safe="")
    next_url: str | None = (
        f"https://huggingface.co/api/datasets/{REPOSITORY}/tree/{quoted}/data"
        "?recursive=false&expand=false&limit=1000"
    )
    result: list[dict[str, Any]] = []
    visited: set[str] = set()
    while next_url is not None:
        if next_url in visited:
            raise RuntimeError("Hugging Face tree pagination repeated a page")
        visited.add(next_url)
        with urllib.request.urlopen(
            request(next_url, authentication), timeout=60
        ) as handle:
            entries = json.load(handle)
            link = handle.headers.get("Link", "")
        for entry in entries:
            if entry.get("type") != "file" or not TAR_PATTERN.fullmatch(entry["path"]):
                continue
            lfs = entry.get("lfs")
            if not lfs or int(lfs["size"]) != int(entry["size"]):
                raise RuntimeError(
                    f"BVD TAR is not a valid LFS object: {entry['path']}"
                )
            result.append(
                {
                    "rfilename": entry["path"],
                    "blobId": entry["oid"],
                    "size": int(entry["size"]),
                    "lfs": {
                        "sha256": lfs["oid"],
                        "size": int(lfs["size"]),
                        "pointerSize": int(lfs["pointerSize"]),
                    },
                }
            )
        match = NEXT_LINK_PATTERN.search(link)
        next_url = match.group(1) if match else None
    result.sort(key=lambda item: item["rfilename"])
    if not result:
        raise RuntimeError("Hugging Face returned no BVD TARs")
    names = [item["rfilename"] for item in result]
    if len(names) != len(set(names)):
        raise RuntimeError("Hugging Face tree pagination returned duplicate TARs")
    return result


def build_plan(
    entries: list[dict[str, Any]],
    *,
    revision: str,
    target_bytes: int,
    sizing: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a deterministic prefix plan from already-fetched remote entries."""

    selected: list[dict[str, Any]] = []
    selected_bytes = 0
    for entry in entries:
        selected.append(entry)
        selected_bytes += int(entry["size"])
        if selected_bytes >= target_bytes:
            break
    if selected_bytes < target_bytes:
        raise RuntimeError(
            f"repository contains only {selected_bytes} source bytes, below target "
            f"{target_bytes}"
        )
    plan = {
        "format": "LeVJEPA frozen BVD-V-55M download plan v1",
        "repository": REPOSITORY,
        "revision": revision,
        "selection": "lexicographically first TARs through target source bytes",
        "target_bytes": target_bytes,
        "selected_bytes": selected_bytes,
        "files": selected,
    }
    if sizing is not None:
        plan["sizing"] = sizing
    return plan


def create_plan(
    root: Path,
    *,
    revision: str,
    target_bytes: int,
    authentication: str,
    extend: bool = False,
    sizing: dict[str, Any] | None = None,
) -> dict[str, Any]:
    entries = remote_entries(revision, authentication)
    plan = build_plan(
        entries, revision=revision, target_bytes=target_bytes, sizing=sizing
    )
    manifest_path = root / "download_manifest.json"
    if manifest_path.exists():
        existing = json.loads(manifest_path.read_text())
        if canonical_json(existing) == canonical_json(plan):
            return plan
        if not extend:
            raise RuntimeError(
                f"existing download plan differs: {manifest_path}; use a fresh root"
            )
        if (
            existing.get("repository") != REPOSITORY
            or existing.get("revision") != revision
        ):
            raise RuntimeError("cannot extend a plan from another repository/revision")
        old_files = existing.get("files", [])
        if not old_files or old_files != plan["files"][: len(old_files)]:
            raise RuntimeError(
                "existing download plan is not an exact prefix of the extension"
            )
        if len(plan["files"]) <= len(old_files):
            raise RuntimeError("extended plan must add at least one TAR")
        history = root / "manifests" / f"download_manifest_prefix_{len(old_files):04d}.json"
        if history.exists() and history.read_bytes() != canonical_json(existing):
            raise RuntimeError(f"download-plan history changed: {history}")
        if not history.exists():
            atomic_json(history, existing)
        completion = root / "download_complete.json"
        completion_history = (
            root / "manifests" / f"download_complete_prefix_{len(old_files):04d}.json"
        )
        if completion.exists():
            completed_prefix = json.loads(completion.read_text())
            if (
                completion_history.exists()
                and completion_history.read_bytes() != canonical_json(completed_prefix)
            ):
                raise RuntimeError(
                    f"download-completion history changed: {completion_history}"
                )
            if not completion_history.exists():
                atomic_json(completion_history, completed_prefix)
            completion.unlink()
        atomic_json(
            root / "streaming" / "plan_extension.json",
            {
                "status": "planned",
                "revision": revision,
                "prefix_files": len(old_files),
                "target_files": len(plan["files"]),
                "prefix_source_bytes": int(existing["selected_bytes"]),
                "target_source_bytes": int(plan["selected_bytes"]),
            },
        )
        atomic_json(manifest_path, plan)
    else:
        atomic_json(manifest_path, plan)
    return plan


def calibrated_source_target(
    root: Path, target_lance_bytes: int
) -> tuple[int, dict[str, Any]]:
    """Estimate source bytes needed from the completed local conversion ratio."""

    existing = load_plan(root)
    existing_sizing = existing.get("sizing", {})
    if int(existing_sizing.get("requested_lance_bytes", -1)) == target_lance_bytes:
        return int(existing["target_bytes"]), dict(existing_sizing)
    audits = list((root / "full").glob("*/audit/global_audit.json"))
    matching = []
    for path in audits:
        audit = json.loads(path.read_text())
        if (
            audit.get("status") == "complete"
            and int(audit.get("completed_parts", -1)) == len(existing["files"])
            and int(audit.get("lance_filesystem_bytes", 0)) > 0
        ):
            matching.append((path, audit))
    if len(matching) != 1:
        raise RuntimeError(
            "expected exactly one completed audit matching the current download prefix"
        )
    audit_path, audit = matching[0]
    prefix_source = int(existing["selected_bytes"])
    prefix_lance = int(audit["lance_filesystem_bytes"])
    if target_lance_bytes <= prefix_lance:
        raise RuntimeError("target Lance bytes must exceed the completed prefix")
    target_source = (target_lance_bytes * prefix_source + prefix_lance - 1) // prefix_lance
    sizing = {
        "method": "completed_prefix_source_to_lance_ratio_v1",
        "requested_lance_bytes": int(target_lance_bytes),
        "calibrated_source_bytes": target_source,
        "prefix_source_bytes": prefix_source,
        "prefix_lance_filesystem_bytes": prefix_lance,
        "prefix_audit": str(audit_path.relative_to(root)),
    }
    return target_source, sizing


def load_plan(root: Path) -> dict[str, Any]:
    path = root / "download_manifest.json"
    plan = json.loads(path.read_text())
    if (
        plan.get("repository") != REPOSITORY
        or not plan.get("revision")
        or not plan.get("files")
    ):
        raise RuntimeError(f"invalid BVD download manifest: {path}")
    return plan


def reuse_candidates(reuse_roots: list[Path]) -> dict[str, tuple[Path, dict[str, Any]]]:
    candidates: dict[str, tuple[Path, dict[str, Any]]] = {}
    for root in reuse_roots:
        manifest_path = root / "download_manifest.json"
        if not manifest_path.is_file():
            continue
        manifest = json.loads(manifest_path.read_text())
        for item in manifest.get("files", []):
            source = root / item["rfilename"]
            if source.is_file() and source.stat().st_size == int(item["size"]):
                candidates[item["rfilename"]] = (source, item)
    return candidates


def link_reusable(
    root: Path,
    item: dict[str, Any],
    candidates: dict[str, tuple[Path, dict[str, Any]]],
) -> bool:
    candidate = candidates.get(item["rfilename"])
    if candidate is None:
        return False
    source, metadata = candidate
    if (
        int(metadata["size"]) != int(item["size"])
        or metadata["lfs"]["sha256"] != item["lfs"]["sha256"]
    ):
        return False
    destination = root / item["rfilename"]
    if destination.exists():
        return False
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source, destination)
    except OSError as error:
        raise RuntimeError(
            f"cannot hard-link reusable TAR {source} -> {destination}: {error}"
        ) from error
    return True


def verify_existing(destination: Path, item: dict[str, Any]) -> bool:
    if not destination.is_file() or destination.stat().st_size != int(item["size"]):
        return False
    return sha256_file(destination) == item["lfs"]["sha256"]


def download_one(
    root: Path,
    item: dict[str, Any],
    *,
    revision: str,
    authentication: str,
    retries: int,
) -> dict[str, Any]:
    destination = root / item["rfilename"]
    expected_bytes = int(item["size"])
    expected_sha256 = item["lfs"]["sha256"]
    if verify_existing(destination, item):
        return {"path": item["rfilename"], "bytes": expected_bytes, "mode": "verified"}
    if destination.exists():
        raise RuntimeError(f"existing completed TAR failed verification: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(destination.name + ".partial")
    quoted_revision = urllib.parse.quote(revision, safe="")
    quoted_path = urllib.parse.quote(item["rfilename"], safe="/")
    url = (
        f"https://huggingface.co/datasets/{REPOSITORY}/resolve/"
        f"{quoted_revision}/{quoted_path}"
    )
    last_error: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            offset = partial.stat().st_size if partial.exists() else 0
            if offset > expected_bytes:
                partial.unlink()
                offset = 0
            digest = hashlib.sha256()
            if offset:
                with partial.open("rb") as existing:
                    while block := existing.read(CHUNK_BYTES):
                        digest.update(block)
            if offset == expected_bytes:
                if digest.hexdigest() != expected_sha256:
                    partial.unlink()
                    raise RuntimeError(
                        f"completed partial failed SHA-256: {item['rfilename']}"
                    )
                os.replace(partial, destination)
                return {
                    "path": item["rfilename"],
                    "bytes": expected_bytes,
                    "mode": "resumed",
                }
            with urllib.request.urlopen(
                request(url, authentication, start=offset if offset else None),
                timeout=300,
            ) as response:
                status = int(response.status)
                if offset and status != 206:
                    partial.unlink()
                    raise RuntimeError(
                        f"server did not honor resume range for {item['rfilename']}"
                    )
                # A preempted request may leave an empty partial file.  Truncating
                # that converter-owned temporary is safe; completed TARs are never
                # opened for writing.
                mode = "ab" if offset else "wb"
                with partial.open(mode) as output:
                    while block := response.read(CHUNK_BYTES):
                        output.write(block)
                        digest.update(block)
                    output.flush()
                    os.fsync(output.fileno())
            actual_bytes = partial.stat().st_size
            actual_sha256 = digest.hexdigest()
            if actual_bytes != expected_bytes or actual_sha256 != expected_sha256:
                partial.unlink()
                raise RuntimeError(
                    f"download verification failed for {item['rfilename']}: "
                    f"bytes={actual_bytes}/{expected_bytes}, sha256={actual_sha256}"
                )
            os.replace(partial, destination)
            return {
                "path": item["rfilename"],
                "bytes": expected_bytes,
                "mode": "downloaded",
            }
        except Exception as error:  # retry transport failures without losing partial data
            last_error = error
            if attempt == retries:
                break
            time.sleep(min(2 ** (attempt - 1), 30))
    raise RuntimeError(f"failed after {retries} attempts: {item['rfilename']}") from last_error


def download_plan(
    root: Path,
    plan: dict[str, Any],
    *,
    authentication: str,
    workers: int,
    retries: int,
    reuse_roots: list[Path],
) -> None:
    candidates = reuse_candidates(reuse_roots)
    linked = sum(link_reusable(root, item, candidates) for item in plan["files"])
    required = sum(
        int(item["size"])
        for item in plan["files"]
        if not (root / item["rfilename"]).exists()
    )
    free = shutil.disk_usage(root).free
    if required > free:
        raise RuntimeError(f"need {required} download bytes but only {free} are free")
    print(
        f"plan files={len(plan['files'])} bytes={plan['selected_bytes']} "
        f"hard_linked={linked} missing_bytes={required} workers={workers}",
        flush=True,
    )
    completed_bytes = 0
    modes: dict[str, int] = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {
            pool.submit(
                download_one,
                root,
                item,
                revision=plan["revision"],
                authentication=authentication,
                retries=retries,
            ): item
            for item in plan["files"]
        }
        for completed, future in enumerate(as_completed(futures), start=1):
            result = future.result()
            completed_bytes += int(result["bytes"])
            modes[result["mode"]] = modes.get(result["mode"], 0) + 1
            print(
                f"complete={completed}/{len(futures)} "
                f"bytes={completed_bytes}/{plan['selected_bytes']} "
                f"last={result['path']} mode={result['mode']}",
                flush=True,
            )
    atomic_json(
        root / "download_complete.json",
        {
            "status": "complete",
            "repository": REPOSITORY,
            "revision": plan["revision"],
            "archives": len(plan["files"]),
            "bytes": int(plan["selected_bytes"]),
            "verification": "size and LFS SHA-256 for every TAR",
            "modes": modes,
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--revision", default=DEFAULT_REVISION)
    targets = parser.add_mutually_exclusive_group()
    targets.add_argument("--target-bytes", type=int)
    targets.add_argument("--target-lance-bytes", type=int)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--retries", type=int, default=6)
    parser.add_argument("--reuse-root", type=Path, action="append", default=[])
    parser.add_argument(
        "--extend-plan",
        action="store_true",
        help="Permit only an append-only extension of an existing frozen plan",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--plan-only", action="store_true")
    mode.add_argument("--download-only", action="store_true")
    mode.add_argument("--download-index", type=int)
    args = parser.parse_args()
    if min(args.workers, args.retries) < 1:
        parser.error("workers and retries must be positive")
    root = args.root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    authentication = token()
    if args.download_index is not None:
        if args.target_bytes is not None or args.target_lance_bytes is not None:
            parser.error("target sizing cannot be used with --download-index")
        plan = load_plan(root)
        if not 0 <= args.download_index < len(plan["files"]):
            parser.error("download index outside the frozen plan")
        result = download_one(
            root,
            plan["files"][args.download_index],
            revision=plan["revision"],
            authentication=authentication,
            retries=args.retries,
        )
        print(json.dumps(result, indent=2), flush=True)
        return
    if args.download_only:
        if args.target_bytes is not None or args.target_lance_bytes is not None:
            parser.error("target sizing cannot be used with --download-only")
        if args.extend_plan:
            parser.error("--extend-plan requires planning")
        plan = load_plan(root)
    else:
        sizing = None
        target_bytes = args.target_bytes
        if args.target_lance_bytes is not None:
            if args.target_lance_bytes < 1:
                parser.error("--target-lance-bytes must be positive")
            target_bytes, sizing = calibrated_source_target(
                root, args.target_lance_bytes
            )
        if target_bytes is None or target_bytes < 1:
            parser.error("a positive source or Lance byte target is required")
        plan = create_plan(
            root,
            revision=args.revision,
            target_bytes=target_bytes,
            authentication=authentication,
            extend=args.extend_plan,
            sizing=sizing,
        )
        print(
            f"planned {len(plan['files'])} TARs and {plan['selected_bytes']} "
            f"source bytes at revision {plan['revision']}",
            flush=True,
        )
    if not args.plan_only:
        download_plan(
            root,
            plan,
            authentication=authentication,
            workers=args.workers,
            retries=args.retries,
            reuse_roots=[path.resolve() for path in args.reuse_root],
        )


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("interrupted; .partial files are resumable", file=sys.stderr)
        raise
