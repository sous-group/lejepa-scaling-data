#!/usr/bin/env python3
"""Bounded-disk BVD download -> convert -> verify -> delete pipeline.

The frozen download plan is the ordering authority.  New TARs may download in
parallel, but they are inventoried and appended to ``source_manifest.json`` in
plan order so existing source IDs and converted parts never move.  A source TAR
is unlinked only after the completed Lance part passes the full converter
readback verification.  Atomic receipts make every stage safe to resume.
"""
from __future__ import annotations

import argparse
import csv
from collections import deque
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any

from scripts import build_bvd_video_lance as bvd
from scripts import build_ssv2_full_video_lance_shard as media
from scripts import download_bvd_subset as downloader


RECEIPT_FORMAT = "LeVJEPA streamed BVD part receipt v1"
PROGRESS_FORMAT = "LeVJEPA streamed BVD progress v1"
INVENTORY_FORMAT = "LeVJEPA BVD preverified TAR inventory v1"
COMMITTED_SOURCE_FORMAT = "LeVJEPA BVD committed source entry v1"
MANIFEST_CURSOR_FORMAT = "LeVJEPA BVD source manifest cursor v1"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def output_root(root: Path) -> Path:
    return root / "full" / bvd.OUTPUT_NAME


def manifest_path(root: Path) -> Path:
    return output_root(root) / "source_manifest.json"


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(8 << 20):
            digest.update(block)
    return digest.hexdigest()


def safe_source_path(root: Path, relative: str) -> Path:
    root = root.resolve()
    data = (root / "data").resolve()
    path = (root / relative).resolve()
    if not path.is_relative_to(data) or path.suffix != ".tar":
        raise RuntimeError(f"unsafe BVD source path: {relative}")
    return path


def receipt_path(root: Path, index: int) -> Path:
    return root / "streaming" / "receipts" / f"{index:04d}.json"


def inventory_path(root: Path, index: int) -> Path:
    return root / "streaming" / "inventories" / f"{index:04d}.json"


def committed_source_path(root: Path, index: int) -> Path:
    return root / "streaming" / "committed_sources" / f"{index:04d}.json"


def manifest_cursor_path(root: Path) -> Path:
    return root / "streaming" / "manifest_cursor.json"


def part_path(root: Path, index: int) -> Path:
    return output_root(root) / "parts" / f"{index:04d}"


def validate_plan_manifest(
    plan: dict[str, Any], manifest: dict[str, Any]
) -> None:
    if (
        plan.get("repository") != downloader.REPOSITORY
        or manifest.get("repository") != downloader.REPOSITORY
    ):
        raise RuntimeError("download/source manifest repository changed")
    files = manifest.get("files", [])
    planned = plan.get("files", [])
    if not files or len(files) > len(planned):
        raise RuntimeError("source manifest is empty or longer than download plan")
    offset = 0
    for index, source in enumerate(files):
        item = planned[index]
        identity = (
            source.get("path"),
            int(source.get("bytes", -1)),
            source.get("sha256"),
        )
        planned_identity = (
            item.get("rfilename"),
            int(item.get("size", -1)),
            item.get("lfs", {}).get("sha256"),
        )
        if identity != planned_identity:
            raise RuntimeError(f"source/download identity differs at index {index}")
        if int(source.get("global_start", -1)) != offset or not source.get("videos"):
            raise RuntimeError(f"source manifest offsets changed at index {index}")
        offset += len(source["videos"])
    if int(manifest.get("source_videos", -1)) != offset:
        raise RuntimeError("source manifest video count changed")


def valid_receipt(root: Path, index: int, source: dict[str, Any]) -> bool:
    path = receipt_path(root, index)
    state_path = part_path(root, index) / "state.json"
    if not path.is_file() or not state_path.is_file():
        return False
    receipt = load_json(path)
    if (
        receipt.get("format") != RECEIPT_FORMAT
        or int(receipt.get("index", -1)) != index
        or receipt.get("source_path") != source["path"]
        or receipt.get("source_sha256") != source["sha256"]
        or receipt.get("part_state_sha256") != sha256_file(state_path)
        or not receipt.get("raw_deleted")
    ):
        return False
    return not safe_source_path(root, source["path"]).exists()


def write_receipt(
    root: Path,
    index: int,
    source: dict[str, Any],
    *,
    verification: str,
) -> None:
    state_path = part_path(root, index) / "state.json"
    downloader.atomic_json(
        receipt_path(root, index),
        {
            "format": RECEIPT_FORMAT,
            "status": "complete",
            "index": index,
            "source_path": source["path"],
            "source_bytes": int(source["bytes"]),
            "source_sha256": source["sha256"],
            "part_state_sha256": sha256_file(state_path),
            "verification": verification,
            "raw_deleted": True,
            "completed_at": utc_now(),
        },
    )


def append_source(
    root: Path,
    plan: dict[str, Any],
    manifest: dict[str, Any],
    index: int,
) -> dict[str, Any]:
    files = manifest["files"]
    if index != len(files):
        raise RuntimeError(f"source manifest append is out of order: {index}")
    prefix_history = (
        root / "manifests" / f"source_manifest_prefix_{index:04d}.json"
    )
    manifest_bytes = media.canonical_json(manifest)
    if prefix_history.exists() and prefix_history.read_bytes() != manifest_bytes:
        raise RuntimeError(f"source-manifest prefix history changed: {prefix_history}")
    if not prefix_history.exists():
        media.atomic_bytes(prefix_history, manifest_bytes)
    item = plan["files"][index]
    archive = safe_source_path(root, item["rfilename"])
    source = bvd.inventory_archive(
        root, archive, global_start=int(manifest["source_videos"])
    )
    if (
        source["path"] != item["rfilename"]
        or int(source["bytes"]) != int(item["size"])
        or source["sha256"] != item["lfs"]["sha256"]
    ):
        raise RuntimeError(f"downloaded source differs from plan at index {index}")
    updated = {
        **manifest,
        "scope": "append-only streamed frozen download plan",
        "source_videos": int(manifest["source_videos"]) + len(source["videos"]),
        "files": [*files, source],
    }
    media.atomic_bytes(manifest_path(root), media.canonical_json(updated))
    return updated


def _source_identity(source: dict[str, Any]) -> tuple[str, int, str]:
    return (
        str(source.get("path", "")),
        int(source.get("bytes", -1)),
        str(source.get("sha256", "")),
    )


def _planned_identity(item: dict[str, Any]) -> tuple[str, int, str]:
    return (
        str(item.get("rfilename", "")),
        int(item.get("size", -1)),
        str(item.get("lfs", {}).get("sha256", "")),
    )


def write_committed_source(
    root: Path,
    plan: dict[str, Any],
    index: int,
    source: dict[str, Any],
) -> None:
    payload = {
        "format": COMMITTED_SOURCE_FORMAT,
        "status": "complete",
        "repository": plan["repository"],
        "revision": plan["revision"],
        "index": index,
        "target_parts": len(plan["files"]),
        "source": source,
    }
    path = committed_source_path(root, index)
    encoded = downloader.canonical_json(payload)
    if path.exists():
        if path.read_bytes() != encoded:
            raise RuntimeError(f"committed source entry changed: {path}")
        return
    media.atomic_bytes(path, encoded)


def load_committed_source(
    root: Path, plan: dict[str, Any], index: int
) -> dict[str, Any] | None:
    path = committed_source_path(root, index)
    if not path.is_file():
        return None
    record = load_json(path)
    source = record.get("source", {})
    if (
        record.get("format") != COMMITTED_SOURCE_FORMAT
        or record.get("status") != "complete"
        or record.get("repository") != plan["repository"]
        or record.get("revision") != plan["revision"]
        or int(record.get("index", -1)) != index
        or _source_identity(source) != _planned_identity(plan["files"][index])
        or not source.get("videos")
        or int(source.get("global_start", -1)) < 0
    ):
        raise RuntimeError(f"invalid committed source entry: {path}")
    return source


def write_manifest_cursor(
    root: Path, plan: dict[str, Any], manifest: dict[str, Any]
) -> None:
    downloader.atomic_json(
        manifest_cursor_path(root),
        {
            "format": MANIFEST_CURSOR_FORMAT,
            "status": "complete",
            "repository": plan["repository"],
            "revision": plan["revision"],
            "files": len(manifest["files"]),
            "source_videos": int(manifest["source_videos"]),
            "updated_at": utc_now(),
        },
    )


def load_manifest_cursor(root: Path, plan: dict[str, Any]) -> dict[str, Any] | None:
    path = manifest_cursor_path(root)
    if not path.is_file():
        return None
    cursor = load_json(path)
    if (
        cursor.get("format") != MANIFEST_CURSOR_FORMAT
        or cursor.get("status") != "complete"
        or cursor.get("repository") != plan["repository"]
        or cursor.get("revision") != plan["revision"]
        or not 0 < int(cursor.get("files", 0)) <= len(plan["files"])
        or int(cursor.get("source_videos", -1)) < 1
    ):
        raise RuntimeError(f"invalid source-manifest cursor: {path}")
    return cursor


def write_inventory(
    root: Path,
    plan: dict[str, Any],
    index: int,
    *,
    source_root: Path | None = None,
) -> dict[str, Any]:
    """Inventory one downloader-verified TAR without hashing it a second time."""

    item = plan["files"][index]
    physical_root = source_root or root
    archive = safe_source_path(physical_root, item["rfilename"])
    source = bvd.inventory_archive(
        physical_root,
        archive,
        global_start=0,
        verified_sha256=item["lfs"]["sha256"],
    )
    source.pop("global_start")
    if _source_identity(source) != _planned_identity(item):
        raise RuntimeError(f"downloaded source differs from plan at index {index}")
    record = {
        "format": INVENTORY_FORMAT,
        "status": "complete",
        "repository": plan["repository"],
        "revision": plan["revision"],
        "index": index,
        "source": source,
    }
    path = inventory_path(root, index)
    encoded = downloader.canonical_json(record)
    if path.exists() and path.read_bytes() != encoded:
        raise RuntimeError(f"source inventory changed: {path}")
    if not path.exists():
        media.atomic_bytes(path, encoded)
    return source


def load_inventory(
    root: Path, plan: dict[str, Any], index: int
) -> dict[str, Any] | None:
    path = inventory_path(root, index)
    if not path.is_file():
        return None
    record = load_json(path)
    source = record.get("source", {})
    if (
        record.get("format") != INVENTORY_FORMAT
        or record.get("status") != "complete"
        or record.get("repository") != plan["repository"]
        or record.get("revision") != plan["revision"]
        or int(record.get("index", -1)) != index
        or _source_identity(source) != _planned_identity(plan["files"][index])
        or not source.get("videos")
        or "global_start" in source
    ):
        raise RuntimeError(f"invalid source inventory: {path}")
    return source


def commit_ready_inventories(
    root: Path,
    plan: dict[str, Any],
    index: int,
    *,
    batch_end_exclusive: int,
) -> dict[str, Any] | None:
    """Atomically append every contiguous ready inventory in one manifest write."""

    lock_path = root / "streaming" / "source_manifest.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+b") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        committed = load_committed_source(root, plan, index)
        cursor = load_manifest_cursor(root, plan)
        if (
            committed is not None
            and cursor is not None
            and index < int(cursor["files"])
        ):
            return committed
        if cursor is not None:
            cursor_files = int(cursor["files"])
            if index > cursor_files:
                return None
            if index == cursor_files and load_inventory(root, plan, index) is None:
                return None
        manifest = load_json(manifest_path(root))
        validate_plan_manifest(plan, manifest)
        files = manifest["files"]
        if index < len(files):
            # A pre-v2 manifest may have many already-appended entries but no
            # compact commit records. Seed the remaining suffix in one read so
            # sibling workers do not each parse the growing global JSON.
            for candidate in range(index, len(files)):
                write_committed_source(
                    root, plan, candidate, files[candidate]
                )
            write_manifest_cursor(root, plan, manifest)
            return files[index]
        if index > len(files):
            write_manifest_cursor(root, plan, manifest)
            return None

        start = len(files)
        stop = min(int(batch_end_exclusive), len(plan["files"]))
        additions: list[dict[str, Any]] = []
        offset = int(manifest["source_videos"])
        for candidate in range(start, stop):
            source = load_inventory(root, plan, candidate)
            if source is None:
                break
            committed_source = {**source, "global_start": offset}
            additions.append(committed_source)
            offset += len(source["videos"])
        if not additions:
            return None

        updated = {
            **manifest,
            "scope": "append-only streamed frozen download plan",
            "source_videos": offset,
            "files": [*files, *additions],
        }
        media.atomic_bytes(manifest_path(root), media.canonical_json(updated))
        for candidate, source in enumerate(additions, start=start):
            write_committed_source(root, plan, candidate, source)
        write_manifest_cursor(root, plan, updated)
        downloader.atomic_json(
            root
            / "streaming"
            / "manifest_commits"
            / f"{start:04d}-{start + len(additions):04d}.json",
            {
                "format": "LeVJEPA BVD batched source-manifest commit v1",
                "status": "complete",
                "start": start,
                "end_exclusive": start + len(additions),
                "source_videos_before": int(manifest["source_videos"]),
                "source_videos_after": offset,
                "completed_at": utc_now(),
            },
        )
        print(
            f"worker_manifest_batch={start}:{start + len(additions)}/"
            f"{len(plan['files'])} source_videos={offset}",
            flush=True,
        )
        return additions[index - start]


def worker_source(
    root: Path,
    plan: dict[str, Any],
    index: int,
    *,
    retries: int,
    minimum_free_bytes: int,
    wait_seconds: int,
    batch_end_exclusive: int,
    batch_wait_seconds: int,
    source_root: Path | None = None,
) -> dict[str, Any]:
    """Download/inventory independently, then batch the ordered manifest commit."""

    item = plan["files"][index]
    physical_root = (source_root or root).resolve()
    archive = safe_source_path(physical_root, item["rfilename"])
    committed = load_committed_source(root, plan, index)
    cursor = load_manifest_cursor(root, plan)
    if committed is not None and (
        cursor is None or index == int(cursor["files"])
    ):
        repaired = commit_ready_inventories(
            root,
            plan,
            index,
            batch_end_exclusive=batch_end_exclusive,
        )
        if repaired is not None:
            committed = repaired
        cursor = load_manifest_cursor(root, plan)
    if committed is None and cursor is None:
        committed = commit_ready_inventories(
            root,
            plan,
            index,
            batch_end_exclusive=batch_end_exclusive,
        )
        cursor = load_manifest_cursor(root, plan)
    if committed is None and cursor is not None and index < int(cursor["files"]):
        # This is either an entry created by the pre-v2 pipeline or recovery
        # after a manifest write completed before its compact commit record.
        committed = commit_ready_inventories(
            root,
            plan,
            index,
            batch_end_exclusive=batch_end_exclusive,
        )
    if committed is not None:
        if not part_path(root, index).is_dir():
            required = int(item["size"])
            if (
                shutil.disk_usage(physical_root).free - required
                < minimum_free_bytes
            ):
                raise RuntimeError(
                    f"free-space reserve prevents download of index {index}"
                )
            result = downloader.download_one(
                physical_root,
                item,
                revision=plan["revision"],
                authentication=downloader.token(),
                retries=retries,
            )
            print(
                f"worker_download_complete index={index} mode={result['mode']}",
                flush=True,
            )
        return committed

    required = int(item["size"])
    if shutil.disk_usage(physical_root).free - required < minimum_free_bytes:
        raise RuntimeError(f"free-space reserve prevents download of index {index}")
    result = downloader.download_one(
        physical_root,
        item,
        revision=plan["revision"],
        authentication=downloader.token(),
        retries=retries,
    )
    print(
        f"worker_download_complete index={index} mode={result['mode']}", flush=True
    )
    write_inventory(root, plan, index, source_root=physical_root)

    deadline = time.monotonic() + batch_wait_seconds
    while True:
        source = load_committed_source(root, plan, index)
        if source is not None:
            return source
        cursor = load_manifest_cursor(root, plan)
        if cursor is not None and index == int(cursor["files"]):
            expected_end = min(batch_end_exclusive, len(plan["files"]))
            all_ready = all(
                inventory_path(root, candidate).is_file()
                for candidate in range(index, expected_end)
            )
            if all_ready or time.monotonic() >= deadline:
                source = commit_ready_inventories(
                    root,
                    plan,
                    index,
                    batch_end_exclusive=batch_end_exclusive,
                )
                if source is not None:
                    return source
        print(
            f"worker_waiting_for_manifest index={index} "
            f"current_files={cursor['files'] if cursor else 'unknown'}",
            flush=True,
        )
        time.sleep(wait_seconds)


def run_worker(args: argparse.Namespace) -> int:
    """Run one failure-isolated download/convert/verify/delete array task."""

    root = args.root.resolve()
    plan = downloader.load_plan(root)
    index = int(args.worker_index)
    if not 0 <= index < len(plan["files"]):
        raise RuntimeError(f"worker index outside frozen plan: {index}")
    def execute(source_root: Path, minimum_free_bytes: int) -> int:
        source = worker_source(
            root,
            plan,
            index,
            retries=args.retries,
            minimum_free_bytes=minimum_free_bytes,
            wait_seconds=args.manifest_wait_seconds,
            batch_end_exclusive=(
                args.manifest_batch_end_exclusive
                if args.manifest_batch_end_exclusive is not None
                else index + 1
            ),
            batch_wait_seconds=args.manifest_batch_wait_seconds,
            source_root=source_root,
        )
        if valid_receipt(root, index, source):
            print(f"worker_skip_verified index={index}", flush=True)
            return 0
        result = convert_verify_prune(
            root,
            index,
            source,
            workers=args.workers_per_conversion,
            step_cpus=args.workers_per_conversion,
            launcher="local",
            step_memory=args.slurm_conversion_memory,
            delete_source=True,
            source_archive=safe_source_path(source_root, source["path"]),
        )
        print(json.dumps(result, indent=2), flush=True)
        return 0

    if not args.node_local_source:
        return execute(root, args.minimum_free_bytes)
    scratch_parent = (
        args.node_local_source_dir
        or Path(os.environ.get("SLURM_TMPDIR", tempfile.gettempdir()))
    ).resolve()
    if not scratch_parent.is_dir():
        raise RuntimeError(f"node-local scratch parent is absent: {scratch_parent}")
    with tempfile.TemporaryDirectory(
        prefix=f"levjepa-bvd-{index:04d}-",
        dir=scratch_parent,
    ) as directory:
        source_root = Path(directory)
        print(f"worker_node_local_source={source_root}", flush=True)
        return execute(source_root, args.node_local_minimum_free_bytes)


def converter_command(root: Path, *arguments: str) -> list[str]:
    return [
        sys.executable,
        str(Path(bvd.__file__).resolve()),
        "--root",
        str(root),
        *arguments,
    ]


def launch_command(
    command: list[str],
    *,
    launcher: str,
    cpus: int,
    memory: str,
    name: str,
) -> list[str]:
    """Optionally isolate one converter in an exact single-node Slurm step."""

    if launcher == "local":
        return command
    if launcher != "slurm":
        raise ValueError(f"unsupported conversion launcher: {launcher}")
    return [
        "srun",
        "--exclusive",
        "--exact",
        "--nodes=1",
        "--ntasks=1",
        f"--cpus-per-task={cpus}",
        f"--mem={memory}",
        "--cpu-bind=none",
        "--kill-on-bad-exit=1",
        f"--job-name={name}",
        *command,
    ]


def run_logged(command: list[str], log: Path) -> None:
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("ab", buffering=0) as handle:
        subprocess.run(
            command,
            check=True,
            stdin=subprocess.DEVNULL,
            stdout=handle,
            stderr=subprocess.STDOUT,
        )


def convert_verify_prune(
    root: Path,
    index: int,
    source: dict[str, Any],
    *,
    workers: int,
    step_cpus: int,
    launcher: str,
    step_memory: str,
    delete_source: bool,
    source_archive: Path | None = None,
) -> dict[str, Any]:
    log = root / "streaming" / "logs" / f"part-{index:04d}.log"
    source_entry = committed_source_path(root, index)
    conversion_arguments = [
        "--index",
        str(index),
        "--workers",
        str(workers),
        "--verified-source-sha256",
        str(source["sha256"]),
    ]
    verification_arguments = ["--verify-index", str(index)]
    if source_entry.is_file():
        conversion_arguments.extend(("--source-entry", str(source_entry)))
        verification_arguments.extend(("--source-entry", str(source_entry)))
    if source_archive is not None:
        conversion_arguments.extend(("--source-archive", str(source_archive)))
    conversion_started = time.monotonic()
    run_logged(
        launch_command(
            converter_command(root, *conversion_arguments),
            launcher=launcher,
            cpus=step_cpus,
            memory=step_memory,
            name=f"bvd-convert-{index:04d}",
        ),
        log,
    )
    conversion_seconds = time.monotonic() - conversion_started
    verification_started = time.monotonic()
    run_logged(
        launch_command(
            converter_command(root, *verification_arguments),
            launcher=launcher,
            cpus=step_cpus,
            memory=step_memory,
            name=f"bvd-verify-{index:04d}",
        ),
        log,
    )
    verification_seconds = time.monotonic() - verification_started
    if delete_source:
        archives = [safe_source_path(root, source["path"])]
        if source_archive is not None:
            archives.insert(0, source_archive.resolve())
        deleted: set[Path] = set()
        for archive in archives:
            if archive in deleted or not archive.exists():
                continue
            if archive.stat().st_size != int(source["bytes"]):
                raise RuntimeError(f"source size changed before deletion: {archive}")
            archive.unlink()
            deleted.add(archive)
        write_receipt(
            root,
            index,
            source,
            verification="full verify_part after atomic part publication",
        )
    return {
        "index": index,
        "source": source["path"],
        "raw_deleted": delete_source,
        "conversion_seconds": round(conversion_seconds, 3),
        "verification_seconds": round(verification_seconds, 3),
    }


def prune_finalized_prefix(root: Path) -> dict[str, Any]:
    """Delete raw TARs covered by a still-valid completed global audit."""

    output = output_root(root)
    manifest_file = manifest_path(root)
    manifest = load_json(manifest_file)
    catalog_file = output / "catalog.json"
    audit_file = output / "audit" / "global_audit.json"
    catalog = load_json(catalog_file)
    audit = load_json(audit_file)
    files = manifest["files"]
    records = int(catalog["records"])
    if (
        audit.get("status") != "complete"
        or int(audit.get("completed_parts", -1)) != len(files)
        or int(audit.get("records", -1)) != records
        or audit.get("source_manifest_sha256") != sha256_file(manifest_file)
        or audit.get("catalog_sha256") != sha256_file(catalog_file)
        or any(
            int(audit.get(key, -1)) != records
            for key in (
                "blob_sha256_verified_rows",
                "blob_decoded_rows",
                "indexed_range_verified_rows",
            )
        )
    ):
        raise RuntimeError("global audit is not strong enough to prune source TARs")
    plan = downloader.load_plan(root)
    validate_plan_manifest(plan, manifest)
    parameters = bvd.production_parameters()
    deleted_files = 0
    deleted_bytes = 0
    for index, source in enumerate(files):
        state_path = part_path(root, index) / "state.json"
        state = load_json(state_path)
        if (
            state.get("status") != "complete"
            or state.get("format") != bvd.FORMAT
            or state.get("source") != source
            or state.get("parameters") != parameters
        ):
            raise RuntimeError(f"part identity changed before prune: {index}")
        archive = safe_source_path(root, source["path"])
        if archive.exists():
            if archive.stat().st_size != int(source["bytes"]):
                raise RuntimeError(f"source size changed before prune: {archive}")
            archive.unlink()
            deleted_files += 1
            deleted_bytes += int(source["bytes"])
        write_receipt(
            root,
            index,
            source,
            verification="completed global audit with full blob/decode/indexed readback",
        )
        if (index + 1) % 25 == 0 or index + 1 == len(files):
            print(
                f"pruned_prefix={index + 1}/{len(files)} "
                f"deleted_files={deleted_files} deleted_bytes={deleted_bytes}",
                flush=True,
            )
    report = {
        "format": "LeVJEPA streamed BVD prefix prune v1",
        "status": "complete",
        "parts": len(files),
        "deleted_files": deleted_files,
        "deleted_bytes": deleted_bytes,
        "catalog_sha256": sha256_file(catalog_file),
        "source_manifest_sha256": sha256_file(manifest_file),
        "completed_at": utc_now(),
    }
    downloader.atomic_json(root / "streaming" / "prefix_prune.json", report)
    return report


def finalize_verified_receipts(root: Path) -> dict[str, Any]:
    """Stream the catalog from independently verified, receipt-bound parts."""

    root = root.resolve()
    output = output_root(root)
    manifest_file = manifest_path(root)
    manifest = load_json(manifest_file)
    plan = downloader.load_plan(root)
    validate_plan_manifest(plan, manifest)
    sources = manifest["files"]
    if len(sources) != len(plan["files"]):
        raise RuntimeError(
            f"cannot finalize partial source manifest: {len(sources)}/{len(plan['files'])}"
        )

    parameters = bvd.production_parameters()
    expected_header = bvd.retained_tsv_bytes([])
    retained_path = output / "retained.tsv"
    temporary = retained_path.with_name(f".retained.tsv.{os.getpid()}.tmp")
    retained_digest = hashlib.sha256()
    catalog_shards: list[dict[str, Any]] = []
    totals = {
        key: 0
        for key in (
            "payload_bytes",
            "blob_sha256_verified_rows",
            "blob_decoded_rows",
            "indexed_range_verified_rows",
            "lance_filesystem_bytes",
        )
    }
    records = 0
    total_encoded_frames = 0
    total_source_frames = 0
    context_usable_blobs = 0
    minimum_blob_frames: int | None = None
    maximum_blob_frames = 0
    expected_source_index = 0
    previous_source_index: int | None = None
    previous_source_frames: int | None = None

    try:
        with temporary.open("xb") as combined:
            combined.write(expected_header)
            retained_digest.update(expected_header)
            for index, source in enumerate(sources):
                if not valid_receipt(root, index, source):
                    raise RuntimeError(
                        f"missing full-verification/deletion receipt for part {index}"
                    )
                part = part_path(root, index)
                state_file = part / "state.json"
                state = load_json(state_file)
                if (
                    state.get("status") != "complete"
                    or state.get("format") != bvd.FORMAT
                    or state.get("source") != source
                    or state.get("parameters") != parameters
                ):
                    raise RuntimeError(f"part identity changed before finalize: {index}")
                retained_part = part / "retained.tsv"
                if (
                    media.sha256_file(retained_part)
                    != state.get("files", {}).get("retained.tsv")
                ):
                    raise RuntimeError(f"part retained metadata changed: {index}")

                with retained_part.open("rb") as stream:
                    if stream.readline() != expected_header:
                        raise RuntimeError(f"part retained header changed: {index}")
                    while block := stream.read(8 << 20):
                        combined.write(block)
                        retained_digest.update(block)

                part_rows = 0
                with retained_part.open(newline="", encoding="utf-8") as stream:
                    for row in csv.DictReader(stream, delimiter="\t"):
                        part_rows += 1
                        source_index = int(row["source_selection_index"])
                        source_frames = int(row["source_logical_frames_8fps"])
                        if source_index != previous_source_index:
                            if source_index != expected_source_index:
                                raise RuntimeError(
                                    "global source ordering changed at "
                                    f"part {index}: {source_index} != "
                                    f"{expected_source_index}"
                                )
                            expected_source_index += 1
                            total_source_frames += source_frames
                            previous_source_index = source_index
                            previous_source_frames = source_frames
                        elif source_frames != previous_source_frames:
                            raise RuntimeError(
                                f"source logical length changed in part {index}"
                            )
                        encoded = int(row["encoded_frames"])
                        total_encoded_frames += encoded
                        context_usable_blobs += encoded >= bvd.DEFAULT_CONTEXT_FRAMES
                        minimum_blob_frames = (
                            encoded
                            if minimum_blob_frames is None
                            else min(minimum_blob_frames, encoded)
                        )
                        maximum_blob_frames = max(maximum_blob_frames, encoded)
                expected_rows = int(state["output"]["rows"])
                if part_rows != expected_rows:
                    raise RuntimeError(
                        f"part retained row count changed: {index}: "
                        f"{part_rows} != {expected_rows}"
                    )
                catalog_shards.append(
                    {
                        "index": index,
                        "path": str(part.relative_to(output) / "shard.lance"),
                        "rows": part_rows,
                        "global_start": records,
                        "source_video_start": int(source["global_start"]),
                        "source_videos": len(source["videos"]),
                    }
                )
                records += part_rows
                for key in totals:
                    totals[key] += int(state["output"][key])
                if (index + 1) % 25 == 0 or index + 1 == len(sources):
                    print(
                        f"finalize_parts={index + 1}/{len(sources)} "
                        f"records={records}",
                        flush=True,
                    )
            combined.flush()
            os.fsync(combined.fileno())
        os.replace(temporary, retained_path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise

    expected_sources = int(manifest["source_videos"])
    if expected_source_index != expected_sources:
        raise RuntimeError(
            f"global source coverage changed: {expected_source_index} != "
            f"{expected_sources}"
        )
    if total_encoded_frames != total_source_frames:
        raise RuntimeError(
            f"BVD global frame coverage changed: {total_encoded_frames} != "
            f"{total_source_frames}"
        )
    if minimum_blob_frames is None:
        raise RuntimeError("cannot finalize an empty BVD catalog")
    for key in (
        "blob_sha256_verified_rows",
        "blob_decoded_rows",
        "indexed_range_verified_rows",
    ):
        if totals[key] != records:
            raise RuntimeError(f"part verification coverage changed for {key}")

    catalog = {
        "format": media.CATALOG_FORMAT,
        "dataset": bvd.DATASET,
        "records": records,
        "source_videos": expected_sources,
        "rejected_records": 0,
        "retained_tsv": "retained.tsv",
        "retained_tsv_sha256": retained_digest.hexdigest(),
        "parameters": {
            **parameters,
            "natural_length_field": "source_chunk_natural_frames",
            "logical_length_field": "natural 1-96-frame flexible physical blob",
        },
        "shards": catalog_shards,
    }
    media.atomic_bytes(output / "catalog.json", media.canonical_json(catalog))
    audit = {
        "status": "complete",
        "dataset": bvd.DATASET,
        "source_videos": expected_sources,
        "records": records,
        "logical_training_clips": context_usable_blobs,
        "default_training_context_frames": bvd.DEFAULT_CONTEXT_FRAMES,
        "blobs_shorter_than_default_context": records - context_usable_blobs,
        "physical_blob_frames": "variable",
        "physical_blob_target_frames": bvd.TARGET_BLOCK_FRAMES,
        "physical_blob_max_frames": bvd.MAX_BLOCK_FRAMES,
        "physical_blob_frames_semantics": "64-frame target; 96-frame maximum",
        "minimum_blob_frames": minimum_blob_frames,
        "maximum_blob_frames": maximum_blob_frames,
        "source_chunk_target_frames": bvd.TARGET_BLOCK_FRAMES,
        "source_chunk_max_frames": bvd.MAX_BLOCK_FRAMES,
        "source_chunk_target_seconds": bvd.TARGET_BLOCK_SECONDS,
        "source_chunk_max_seconds": bvd.MAX_BLOCK_SECONDS,
        "source_chunking_policy": bvd.CHUNKING_POLICY,
        "source_resampling_policy": bvd.RESAMPLING_POLICY,
        "source_logical_frames_8fps": total_source_frames,
        "encoded_frames": total_encoded_frames,
        "omitted_source_frames": 0,
        "rejected_records": 0,
        "completed_parts": len(sources),
        "padded_blobs": 0,
        "padded_source_videos": 0,
        "catalog_sha256": sha256_file(output / "catalog.json"),
        "source_manifest_sha256": sha256_file(manifest_file),
        "finalization_verification": (
            "streamed metadata over receipt-bound independently full-verified parts"
        ),
        **totals,
    }
    media.atomic_bytes(
        output / "audit" / "global_audit.json", media.canonical_json(audit)
    )
    write_progress(
        root,
        plan_files=len(plan["files"]),
        manifest_files=len(sources),
        completed=len(sources),
        downloads=0,
        conversions=0,
        stopping=False,
        status="complete",
    )
    downloader.atomic_json(
        root / "streaming" / "complete.json",
        {
            "format": PROGRESS_FORMAT,
            "status": "complete",
            "plan_files": len(plan["files"]),
            "targeted_files": len(sources),
            "source_videos": expected_sources,
            "raw_sources_deleted": True,
            "finalized": True,
            "completed_at": utc_now(),
        },
    )
    return audit


def write_progress(
    root: Path,
    *,
    plan_files: int,
    manifest_files: int,
    completed: int,
    downloads: int,
    conversions: int,
    stopping: bool,
    status: str | None = None,
) -> None:
    downloader.atomic_json(
        root / "streaming" / "progress.json",
        {
            "format": PROGRESS_FORMAT,
            "status": status or ("stopping" if stopping else "running"),
            "plan_files": plan_files,
            "manifest_files": manifest_files,
            "completed_parts": completed,
            "downloads_in_flight": downloads,
            "conversions_in_flight": conversions,
            "updated_at": utc_now(),
        },
    )


def run_pipeline(args: argparse.Namespace) -> int:
    root = args.root.resolve()
    plan = downloader.load_plan(root)
    manifest = load_json(manifest_path(root))
    validate_plan_manifest(plan, manifest)
    target_files = (
        len(plan["files"])
        if args.end_index_exclusive is None
        else int(args.end_index_exclusive)
    )
    if not len(manifest["files"]) <= target_files <= len(plan["files"]):
        raise RuntimeError(
            "--end-index-exclusive must cover the current manifest and stay "
            "within the frozen download plan"
        )
    if target_files != len(plan["files"]) and not args.skip_finalize:
        raise RuntimeError("a partial plan run requires --skip-finalize")
    if (
        args.parallel_conversions * args.cpus_per_conversion_step
        + args.download_workers
        > args.max_cpus
    ):
        raise RuntimeError(
            "parallel_conversions * cpus_per_conversion_step + download_workers "
            "exceeds --max-cpus"
        )
    if args.cpus_per_conversion_step < args.workers_per_conversion:
        raise RuntimeError(
            "--cpus-per-conversion-step must cover --workers-per-conversion"
        )
    if args.conversion_launcher == "slurm" and "SLURM_JOB_ID" not in os.environ:
        raise RuntimeError("the Slurm conversion launcher requires a job allocation")
    if args.max_staged_tars < args.download_workers:
        raise RuntimeError("--max-staged-tars must cover every download worker")

    stop = threading.Event()

    def request_stop(signum: int, _frame: object) -> None:
        print(f"received signal {signum}; draining active work", flush=True)
        stop.set()

    signal.signal(signal.SIGTERM, request_stop)
    if hasattr(signal, "SIGUSR1"):
        signal.signal(signal.SIGUSR1, request_stop)

    authentication = downloader.token()
    files = manifest["files"]
    completed: set[int] = {
        index
        for index, source in enumerate(files[:target_files])
        if valid_receipt(root, index, source)
    }
    convert_queue: deque[int] = deque()
    missing_existing: deque[int] = deque()
    for index, source in enumerate(files[:target_files]):
        if index in completed:
            continue
        archive = safe_source_path(root, source["path"])
        if part_path(root, index).is_dir() or archive.is_file():
            convert_queue.append(index)
        else:
            missing_existing.append(index)

    initial_manifest_files = len(files)
    next_new_download = initial_manifest_files
    ready_new: dict[int, dict[str, Any]] = {}
    download_futures: dict[Future[dict[str, Any]], int] = {}
    conversion_futures: dict[Future[dict[str, Any]], int] = {}
    failure: BaseException | None = None

    def staged_count() -> int:
        raw = sum(1 for path in (root / "data").glob("*.tar") if path.is_file())
        partial = sum(
            1 for path in (root / "data").glob("*.tar.partial") if path.is_file()
        )
        return raw + partial + len(download_futures)

    with ThreadPoolExecutor(
        max_workers=args.download_workers, thread_name_prefix="bvd-download"
    ) as download_pool, ThreadPoolExecutor(
        max_workers=args.parallel_conversions, thread_name_prefix="bvd-convert"
    ) as conversion_pool:
        while len(completed) < target_files:
            if args.stop_file is not None and args.stop_file.exists():
                if not stop.is_set():
                    print(
                        f"stop file observed at {args.stop_file}; draining active work",
                        flush=True,
                    )
                stop.set()
            manifest = load_json(manifest_path(root))
            validate_plan_manifest(plan, manifest)
            files = manifest["files"]

            while (
                not stop.is_set()
                and len(conversion_futures) < args.parallel_conversions
                and convert_queue
            ):
                index = convert_queue.popleft()
                if index in completed:
                    continue
                source = files[index]
                future = conversion_pool.submit(
                    convert_verify_prune,
                    root,
                    index,
                    source,
                    workers=args.workers_per_conversion,
                    step_cpus=args.cpus_per_conversion_step,
                    launcher=args.conversion_launcher,
                    step_memory=args.slurm_conversion_memory,
                    delete_source=args.delete_source,
                )
                conversion_futures[future] = index

            while (
                not stop.is_set()
                and len(download_futures) < args.download_workers
                and staged_count() < args.max_staged_tars
            ):
                if missing_existing:
                    index = missing_existing.popleft()
                elif next_new_download < target_files:
                    index = next_new_download
                    next_new_download += 1
                else:
                    break
                item = plan["files"][index]
                required = int(item["size"])
                if shutil.disk_usage(root).free - required < args.minimum_free_bytes:
                    stop.set()
                    print(
                        f"stopping before index {index}: free-space reserve would be crossed",
                        flush=True,
                    )
                    break
                future = download_pool.submit(
                    downloader.download_one,
                    root,
                    item,
                    revision=plan["revision"],
                    authentication=authentication,
                    retries=args.retries,
                )
                download_futures[future] = index

            while len(files) in ready_new:
                index = len(files)
                manifest = append_source(root, plan, manifest, index)
                files = manifest["files"]
                ready_new.pop(index)
                convert_queue.append(index)
                print(
                    f"manifest_appended={index + 1}/{len(plan['files'])} "
                    f"source_videos={manifest['source_videos']}",
                    flush=True,
                )

            write_progress(
                root,
                plan_files=target_files,
                manifest_files=len(files),
                completed=len(completed),
                downloads=len(download_futures),
                conversions=len(conversion_futures),
                stopping=stop.is_set(),
            )

            active = set(download_futures) | set(conversion_futures)
            if not active:
                if stop.is_set():
                    break
                if convert_queue or ready_new or len(files) < target_files:
                    continue
                break
            done, _ = wait(active, timeout=30, return_when=FIRST_COMPLETED)
            for future in done:
                if future in download_futures:
                    index = download_futures.pop(future)
                    try:
                        result = future.result()
                    except BaseException as error:
                        failure = error
                        stop.set()
                        print(f"download_failed index={index}: {error}", flush=True)
                        continue
                    if index < len(files):
                        convert_queue.append(index)
                    else:
                        ready_new[index] = result
                    print(
                        f"download_complete index={index} mode={result['mode']}",
                        flush=True,
                    )
                else:
                    index = conversion_futures.pop(future)
                    try:
                        result = future.result()
                    except BaseException as error:
                        failure = error
                        stop.set()
                        print(f"conversion_failed index={index}: {error}", flush=True)
                        continue
                    completed.add(index)
                    print(
                        f"part_complete index={index} raw_deleted={result['raw_deleted']} "
                        f"completed={len(completed)}/{target_files}",
                        flush=True,
                    )

        # Drain work that had already crossed an atomic scheduling boundary.
        for future, index in list(download_futures.items()):
            try:
                future.result()
            except BaseException as error:
                failure = failure or error
                print(f"download_drain_failed index={index}: {error}", flush=True)
        for future, index in list(conversion_futures.items()):
            try:
                future.result()
                completed.add(index)
            except BaseException as error:
                failure = failure or error
                print(f"conversion_drain_failed index={index}: {error}", flush=True)

    if failure is not None:
        raise RuntimeError("streaming pipeline failed; raw inputs were retained") from failure
    # Even when the final part completed while draining, requeue before the
    # global audit so finalization receives a fresh wall-time window.
    if stop.is_set():
        return 75
    manifest = load_json(manifest_path(root))
    validate_plan_manifest(plan, manifest)
    if len(manifest["files"]) < target_files:
        raise RuntimeError("pipeline stopped before every targeted TAR was inventoried")
    if args.delete_source:
        for index, source in enumerate(manifest["files"][:target_files]):
            if not valid_receipt(root, index, source):
                raise RuntimeError(f"missing verified deletion receipt for part {index}")
    if not args.skip_finalize:
        final_log = root / "streaming" / "logs" / "finalize.log"
        run_logged(
            launch_command(
                converter_command(root, "--finalize-only"),
                launcher=args.conversion_launcher,
                cpus=args.slurm_finalize_cpus,
                memory=args.slurm_finalize_memory,
                name="bvd-finalize",
            ),
            final_log,
        )
    terminal_status = (
        "complete" if target_files == len(plan["files"]) else "prefix_complete"
    )
    write_progress(
        root,
        plan_files=target_files,
        manifest_files=len(manifest["files"]),
        completed=target_files,
        downloads=0,
        conversions=0,
        stopping=False,
        status=terminal_status,
    )
    downloader.atomic_json(
        root / "streaming" / "complete.json",
        {
            "format": PROGRESS_FORMAT,
            "status": terminal_status,
            "plan_files": len(plan["files"]),
            "targeted_files": target_files,
            "source_videos": int(manifest["source_videos"]),
            "raw_sources_deleted": bool(args.delete_source),
            "finalized": not args.skip_finalize,
            "completed_at": utc_now(),
        },
    )
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--max-cpus", type=int, default=256)
    parser.add_argument("--parallel-conversions", type=int, default=14)
    parser.add_argument("--workers-per-conversion", type=int, default=16)
    parser.add_argument("--cpus-per-conversion-step", type=int, default=16)
    parser.add_argument("--download-workers", type=int, default=8)
    parser.add_argument("--max-staged-tars", type=int, default=24)
    parser.add_argument("--minimum-free-bytes", type=int, default=200_000_000_000)
    parser.add_argument("--retries", type=int, default=6)
    parser.add_argument("--delete-source", action="store_true")
    parser.add_argument("--skip-finalize", action="store_true")
    parser.add_argument("--end-index-exclusive", type=int)
    parser.add_argument(
        "--conversion-launcher", choices=("local", "slurm"), default="local"
    )
    parser.add_argument("--slurm-conversion-memory", default="160G")
    parser.add_argument("--slurm-finalize-cpus", type=int, default=32)
    parser.add_argument("--slurm-finalize-memory", default="2500G")
    parser.add_argument("--stop-file", type=Path)
    parser.add_argument("--worker-index", type=int)
    parser.add_argument("--manifest-wait-seconds", type=int, default=10)
    parser.add_argument("--manifest-batch-end-exclusive", type=int)
    parser.add_argument("--manifest-batch-wait-seconds", type=int, default=300)
    parser.add_argument("--node-local-source", action="store_true")
    parser.add_argument("--node-local-source-dir", type=Path)
    parser.add_argument(
        "--node-local-minimum-free-bytes",
        type=int,
        default=40_000_000_000,
    )
    parser.add_argument("--finalize-verified-receipts", action="store_true")
    parser.add_argument("--prune-finalized-prefix", action="store_true")
    args = parser.parse_args()
    dimensions = (
        args.max_cpus,
        args.parallel_conversions,
        args.workers_per_conversion,
        args.cpus_per_conversion_step,
        args.download_workers,
        args.max_staged_tars,
        args.minimum_free_bytes,
        args.retries,
        args.slurm_finalize_cpus,
        args.manifest_wait_seconds,
        args.manifest_batch_wait_seconds,
        args.node_local_minimum_free_bytes,
    )
    if min(dimensions) < 1:
        parser.error("resource, staging, free-space, and retry limits must be positive")
    args.root = args.root.resolve()
    modes = sum(
        (
            args.prune_finalized_prefix,
            args.finalize_verified_receipts,
            args.worker_index is not None,
        )
    )
    if modes > 1:
        parser.error("prune, receipt finalization, and worker modes are exclusive")
    if args.prune_finalized_prefix:
        if not args.delete_source:
            parser.error("prefix prune requires explicit --delete-source")
        print(json.dumps(prune_finalized_prefix(args.root), indent=2), flush=True)
        return
    if args.finalize_verified_receipts:
        print(
            json.dumps(finalize_verified_receipts(args.root), indent=2), flush=True
        )
        return
    if args.worker_index is not None:
        if (
            args.manifest_batch_end_exclusive is not None
            and args.manifest_batch_end_exclusive <= args.worker_index
        ):
            parser.error("manifest batch end must be greater than the worker index")
        raise SystemExit(run_worker(args))
    if args.node_local_source or args.node_local_source_dir is not None:
        parser.error("node-local source options require --worker-index")
    raise SystemExit(run_pipeline(args))


if __name__ == "__main__":
    main()
