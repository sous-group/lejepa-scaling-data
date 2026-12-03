#!/usr/bin/env python3
"""Finalize and globally audit the full K710 8-fps video-Lance store.

The archive manifest, rather than a fixed shard count in this program, defines
the required set of completed parts.  Part manifests are concatenated in
archive/member order, global row/source indexes are assigned, public
selection entries absent from all official archives are made explicit, and a
deterministic catalog is published only after cross-part and Blob audits pass.

The old full frame-Lance manifest is an informational regression reference.
Its 636,006 accepted videos are reported as a match or
drift, never treated as proof that newly decoded media is complete.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import time
from typing import Any

from build_k710_video_lance_shard import (
    BFRAMES,
    CATALOG_FORMAT,
    CRF,
    DEDICATED_BLOB_BYTES,
    FORMAT,
    GOP,
    PACK_FILE_BYTES,
    PRESET,
    REJECT_FIELDS,
    RESIZE_SHORT_EDGE,
    RETAINED_FIELDS,
    SOURCE_FRAMES,
    SOURCE_SEMANTIC_FPS,
    SOURCE_TEMPORAL_STRIDE,
    STORED_FRAMES,
    TARGET_FPS,
    TEMPORAL_PHASES,
    audit_completed_part,
    audit_encoded_payload,
    canonical_json,
    read_tsv,
    sha256_file,
)


AUDIT_FORMAT = "LeVJEPA K710 8fps single-stream H264 Blob Lance global audit v1"
BUILD_FORMAT = "LeVJEPA K710 8fps single-stream H264 Blob Lance build manifest v1"
MIB = 1 << 20
HISTORICAL_FIELDS = (
    "archive_index",
    "source_split",
    "source_shard",
    "basename",
    "historical_error",
    "current_status",
    "current_error",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("../k710"))
    parser.add_argument(
        "--output-root",
        type=Path,
        help="defaults to ROOT/full/video_lance_fps8_crf18_gop4_b0",
    )
    parser.add_argument(
        "--sample-count",
        type=int,
        default=64,
        help="deterministic cross-shard Blob+codec samples (0 disables)",
    )
    args = parser.parse_args()
    if args.sample_count < 0:
        parser.error("--sample-count must be non-negative")
    return args


def archive_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    if not rows:
        raise RuntimeError(f"empty K710 archive manifest: {path}")
    indexes = [int(row["index"]) for row in rows]
    if indexes != list(range(len(rows))):
        raise RuntimeError(f"archive indexes are not contiguous: {path}")
    local_names = [row["local_name"] for row in rows]
    if len(set(local_names)) != len(local_names):
        raise RuntimeError(f"archive local names are not unique: {path}")
    return rows


def atomic_bytes(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.parent / f".{path.name}.{os.getpid()}.tmp"
    if temporary.exists():
        raise RuntimeError(f"stale finalizer temporary file: {temporary}")
    try:
        with temporary.open("xb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def write_tsv_atomic(
    path: Path,
    fields: tuple[str, ...],
    rows: list[dict[str, Any]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.parent / f".{path.name}.{os.getpid()}.tmp"
    if temporary.exists():
        raise RuntimeError(f"stale finalizer temporary file: {temporary}")
    try:
        with temporary.open("x", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=fields,
                delimiter="\t",
                lineterminator="\n",
            )
            writer.writeheader()
            for row in rows:
                writer.writerow({field: row.get(field, "") for field in fields})
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def digest_named_hashes(named_hashes: list[tuple[str, str]]) -> str:
    digest = hashlib.sha256()
    for name, value in named_hashes:
        digest.update(name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(value.encode("ascii"))
        digest.update(b"\n")
    return digest.hexdigest()


def deterministic_positions(total: int, count: int) -> list[int]:
    if total <= 0 or count <= 0:
        return []
    if count >= total:
        return list(range(total))
    if count == 1:
        return [0]
    return sorted({round(index * (total - 1) / (count - 1)) for index in range(count)})


def source_selection(root: Path) -> tuple[dict[tuple[str, str], dict[str, str]], dict[str, str]]:
    records: dict[tuple[str, str], dict[str, str]] = {}
    hashes: dict[str, str] = {}
    for source in ("k400", "k600", "k700"):
        path = root / "metadata" / "selection" / f"{source}.tsv"
        hashes[source] = sha256_file(path)
        with path.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle, delimiter="\t"):
                key = (source, row["basename"])
                if key in records:
                    raise RuntimeError(f"duplicate public selection key: {key}")
                records[key] = row
    return records, hashes


def historical_reference(root: Path) -> dict[str, Any] | None:
    path = root / "full" / "train_manifest.json"
    if not path.is_file():
        return None
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if (
        manifest.get("format") != "LeVJEPA full frame-Lance manifest v1"
        or manifest.get("status") != "complete"
    ):
        raise RuntimeError(f"unexpected historical full frame-Lance manifest: {path}")
    accepted = int(manifest["episodes"])
    return {
        "path": str(path),
        "sha256": sha256_file(path),
        "accepted_videos": accepted,
        "phase_rows_at_current_layout": accepted * TEMPORAL_PHASES,
    }


def validate_retained_part(
    rows: list[dict[str, str]],
    archive_index: int,
    shard_relative: str,
) -> int:
    if len(rows) % TEMPORAL_PHASES:
        raise RuntimeError(f"incomplete row group in archive {archive_index}")
    videos = 0
    for base in range(0, len(rows), TEMPORAL_PHASES):
        group = rows[base : base + TEMPORAL_PHASES]
        wanted_source_episode = videos
        identity = (
            group[0]["source_split"],
            group[0]["source_shard"],
            group[0]["source_member"],
            group[0]["basename"],
            group[0]["source_video_sha256"],
        )
        for phase, row in enumerate(group):
            observed_identity = (
                row["source_split"],
                row["source_shard"],
                row["source_member"],
                row["basename"],
                row["source_video_sha256"],
            )
            if (
                int(row["archive_index"]) != archive_index
                or int(row["row_index"]) != base + phase
                or int(row["selection_index"]) != base + phase
                or int(row["source_episode_index"]) != wanted_source_episode
                or int(row["temporal_phase"]) != phase
                or not math.isclose(
                    float(row["source_phase_offset_seconds"]),
                    phase / TARGET_FPS,
                    rel_tol=1e-12,
                    abs_tol=1e-12,
                )
                or row["shard"] != shard_relative
                or observed_identity != identity
            ):
                raise RuntimeError(
                    f"invalid phase pairing/order at archive={archive_index} row={base + phase}"
                )
        videos += 1
    return videos


def read_blob(dataset, row: int) -> bytes:
    handle = dataset.take_blobs("video_blob", indices=[row])[0]
    if handle is None:
        raise RuntimeError(f"null Blob at local row {row}")
    payload = bytearray()
    try:
        while block := handle.read(8 * MIB):
            payload.extend(block)
    finally:
        handle.close()
    return bytes(payload)


def main() -> None:
    args = parse_args()
    started = time.monotonic()
    root = args.root.resolve()
    output = (
        args.output_root.resolve()
        if args.output_root
        else root / "full" / "video_lance_fps8_crf18_gop4_b0"
    )
    manifest_path = root / "metadata" / "archives.tsv"
    manifest_sha256 = sha256_file(manifest_path)
    archives = archive_rows(manifest_path)
    public_selection, selection_hashes = source_selection(root)

    retained: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    historical_rows: list[dict[str, Any]] = []
    shards: list[dict[str, Any]] = []
    part_state_hashes: list[tuple[str, str]] = []
    observed_public_keys: set[tuple[str, str]] = set()
    historical_current_keys: set[tuple[int, str]] = set()
    successful_videos = 0
    selected_member_occurrences = 0
    media_rejected = 0
    tar_videos = 0
    padded_videos = 0
    padded_source_frames = 0
    payload_bytes = 0
    lance_filesystem_bytes = 0
    fully_verified_blob_rows = 0
    global_start = 0

    for index, archive in enumerate(archives):
        part = output / "parts" / f"{index:04d}"
        state = audit_completed_part(part, index, verify_blob_samples=False)
        expected_shard = archive["local_name"]
        if (
            state.get("catalog_format") != CATALOG_FORMAT
            or state.get("source") != archive["source"]
            or state.get("source_shard") != expected_shard
            or int(state.get("archive_bytes", -1)) != int(archive["bytes"])
            or state.get("archive_manifest_sha256") != manifest_sha256
            or state.get("selection_manifest_sha256")
            != selection_hashes[archive["source"]]
        ):
            raise RuntimeError(f"part source/manifest identity drift: {part}")
        state_path = part / "state.json"
        state_hash = sha256_file(state_path)
        part_state_hashes.append((f"{index:04d}", state_hash))
        local_retained = read_tsv(part / "retained.tsv")
        local_rejected = read_tsv(part / "rejected.tsv")
        shard_relative = f"parts/{index:04d}/data.lance"
        local_videos = validate_retained_part(
            local_retained, index, shard_relative
        )
        if (
            local_videos != int(state["successful_videos"])
            or len(local_rejected) != int(state["rejected_videos"])
            or int(state["blob_sha256_verified_rows"]) != len(local_retained)
        ):
            raise RuntimeError(f"part video/reject/full-Blob audit mismatch: {part}")

        for base in range(0, len(local_retained), TEMPORAL_PHASES):
            source_episode_index = successful_videos
            source_key = (
                local_retained[base]["source_split"],
                local_retained[base]["basename"],
            )
            observed_public_keys.add(source_key)
            if local_retained[base]["historical_frame_lance_rejected"] == "1":
                historical_key = (index, local_retained[base]["basename"])
                historical_current_keys.add(historical_key)
                historical_rows.append(
                    {
                        "archive_index": index,
                        "source_split": local_retained[base]["source_split"],
                        "source_shard": expected_shard,
                        "basename": local_retained[base]["basename"],
                        "historical_error": local_retained[base][
                            "historical_frame_lance_error"
                        ],
                        "current_status": "retained",
                        "current_error": "",
                    }
                )
            for phase in range(TEMPORAL_PHASES):
                row = dict(local_retained[base + phase])
                row["selection_index"] = len(retained)
                row["source_episode_index"] = source_episode_index
                retained.append(row)
            successful_videos += 1

        for row in local_rejected:
            rejected.append(dict(row))
            source_key = (row["source_split"], row["basename"])
            observed_public_keys.add(source_key)
            if row["historical_frame_lance_rejected"] == "1":
                historical_key = (index, row["basename"])
                historical_current_keys.add(historical_key)
                historical_rows.append(
                    {
                        "archive_index": index,
                        "source_split": row["source_split"],
                        "source_shard": expected_shard,
                        "basename": row["basename"],
                        "historical_error": row["historical_frame_lance_error"],
                        "current_status": "rejected",
                        "current_error": row["error"],
                    }
                )

        historical_path_value = state.get("historical_frame_lance_state")
        if historical_path_value:
            historical_path = Path(historical_path_value)
            expected_historical_hash = state.get(
                "historical_frame_lance_state_sha256"
            )
            if (
                not historical_path.is_file()
                or sha256_file(historical_path) != expected_historical_hash
            ):
                raise RuntimeError(f"historical state changed: {historical_path}")
            old_state = json.loads(historical_path.read_text(encoding="utf-8"))
            for failure in old_state.get("failures", []):
                historical_key = (index, str(failure["basename"]))
                if historical_key not in historical_current_keys:
                    historical_rows.append(
                        {
                            "archive_index": index,
                            "source_split": archive["source"],
                            "source_shard": expected_shard,
                            "basename": failure["basename"],
                            "historical_error": failure.get("error", ""),
                            "current_status": "absent_from_current_archive_selection",
                            "current_error": "",
                        }
                    )
                    historical_current_keys.add(historical_key)

        if local_retained:
            shards.append(
                {
                    "index": len(shards),
                    "archive_index": index,
                    "path": shard_relative,
                    "global_start": global_start,
                    "rows": len(local_retained),
                    "source_videos": local_videos,
                    "state": f"parts/{index:04d}/state.json",
                    "state_sha256": state_hash,
                    "archive_sha256": state["archive_sha256"],
                }
            )
            global_start += len(local_retained)
        selected_member_occurrences += int(state["selected_members_seen"])
        media_rejected += int(state["rejected_videos"])
        tar_videos += int(state["tar_video_count"])
        padded_videos += int(state["padded_videos"])
        padded_source_frames += int(state["padded_source_frames"])
        payload_bytes += int(state["payload_bytes"])
        lance_filesystem_bytes += int(state["lance_filesystem_bytes"])
        fully_verified_blob_rows += int(state["blob_sha256_verified_rows"])

    if (
        global_start != len(retained)
        or len(retained) != successful_videos * TEMPORAL_PHASES
    ):
        raise RuntimeError("global row/video/shard totals differ")
    if selected_member_occurrences != successful_videos + media_rejected:
        raise RuntimeError("selected member occurrence accounting differs")
    if fully_verified_blob_rows != len(retained):
        raise RuntimeError("not every retained Blob was byte-audited by its worker")
    if not observed_public_keys.issubset(public_selection):
        extra = sorted(observed_public_keys - public_selection)[:10]
        raise RuntimeError(f"archive workers retained non-public members: {extra}")

    missing_selection = sorted(set(public_selection) - observed_public_keys)
    for source, basename in missing_selection:
        selected = public_selection[(source, basename)]
        rejected.append(
            {
                "dataset": "k710",
                "reason_kind": "not_present_in_official_archives",
                "archive_index": "",
                "archive_member_index": "",
                "source_split": source,
                "source_shard": "",
                "basename": basename,
                "youtube_id": selected["youtube_id"],
                "label": selected["label"],
                "label_name": selected["label_name"],
                "source_member": "",
                "source_video_sha256": "",
                "source_video_bytes": "",
                "historical_frame_lance_rejected": 0,
                "historical_frame_lance_error": "",
                "error": "public K710 selection basename absent from all official archives",
            }
        )

    historical_rows.sort(
        key=lambda row: (int(row["archive_index"]), str(row["basename"]))
    )
    if len({(row["archive_index"], row["basename"]) for row in historical_rows}) != len(
        historical_rows
    ):
        raise RuntimeError("duplicate historical failure accounting")

    # Re-read and codec-audit a deterministic global sample.  Workers have
    # already byte-audited every Blob, while this gate checks the assembled
    # catalog's global-to-local addressing and encoded-media contract.
    import lance

    sample_positions = deterministic_positions(len(retained), args.sample_count)
    sample_audits: list[dict[str, Any]] = []
    shard_by_path = {str(shard["path"]): shard for shard in shards}
    datasets: dict[str, Any] = {}
    for global_row in sample_positions:
        record = retained[global_row]
        shard_relative = str(record["shard"])
        if shard_relative not in shard_by_path:
            raise RuntimeError(f"retained row names unknown shard: {shard_relative}")
        dataset = datasets.get(shard_relative)
        if dataset is None:
            dataset = lance.dataset(str(output / shard_relative))
            datasets[shard_relative] = dataset
        local_row = int(record["row_index"])
        payload = read_blob(dataset, local_row)
        digest = hashlib.sha256(payload).hexdigest()
        if len(payload) != int(record["video_bytes"]) or digest != record["video_sha256"]:
            raise RuntimeError(f"global Blob hash audit failed at row {global_row}")
        codec_audit = audit_encoded_payload(payload)
        sample_audits.append(
            {
                "global_row": global_row,
                "shard": shard_relative,
                "local_row": local_row,
                "video_sha256": digest,
                **codec_audit,
            }
        )

    output.mkdir(parents=True, exist_ok=True)
    retained_path = output / "retained.tsv"
    rejected_path = output / "rejected.tsv"
    historical_path = output / "historical_frame_lance_rejections.tsv"
    write_tsv_atomic(retained_path, RETAINED_FIELDS, retained)
    write_tsv_atomic(rejected_path, REJECT_FIELDS, rejected)
    write_tsv_atomic(historical_path, HISTORICAL_FIELDS, historical_rows)

    reference = historical_reference(root)
    reference_comparison = None
    if reference:
        reference_comparison = {
            **reference,
            "accepted_videos_match": successful_videos
            == int(reference["accepted_videos"]),
            "phase_rows_match": len(retained)
            == int(reference["phase_rows_at_current_layout"]),
            "accepted_videos_delta": successful_videos
            - int(reference["accepted_videos"]),
            "phase_rows_delta": len(retained)
            - int(reference["phase_rows_at_current_layout"]),
            "policy": "informational comparison only; current audited media counts win",
        }

    state_digest = digest_named_hashes(part_state_hashes)
    catalog = {
        "format": CATALOG_FORMAT,
        "dataset": "k710_full_source_video_h264_8fps",
        "records": len(retained),
        "source_episodes": successful_videos,
        "selected_member_occurrences": selected_member_occurrences,
        "public_selection_records": len(public_selection),
        "media_rejected_records": media_rejected,
        "missing_selection_records": len(missing_selection),
        "rejected_records": len(rejected),
        "retained_tsv": retained_path.name,
        "retained_tsv_sha256": sha256_file(retained_path),
        "rejected_tsv": rejected_path.name,
        "rejected_tsv_sha256": sha256_file(rejected_path),
        "historical_rejections_tsv": historical_path.name,
        "historical_rejections_tsv_sha256": sha256_file(historical_path),
        "archive_manifest": str(manifest_path),
        "archive_manifest_sha256": manifest_sha256,
        "selection_manifest_sha256": selection_hashes,
        "part_state_digest": state_digest,
        "parameters": {
            "source_semantic_fps": SOURCE_SEMANTIC_FPS,
            "source_temporal_stride": SOURCE_TEMPORAL_STRIDE,
            "training_temporal_stride": 1,
            "source_target_fps": TARGET_FPS,
            "source_frames": SOURCE_FRAMES,
            "container": "mp4",
            "codec": "libx264",
            "crf": CRF,
            "preset": PRESET,
            "gop": GOP,
            "bframes": BFRAMES,
            "closed_gop": True,
            "scenecut": False,
            "temporal_phases": TEMPORAL_PHASES,
            "source_phase_offsets_seconds": [
                phase / TARGET_FPS for phase in range(TEMPORAL_PHASES)
            ],
            "target_fps": TARGET_FPS / TEMPORAL_PHASES,
            "logical_frames": STORED_FRAMES,
            "pixel_format": "yuv420p",
            "resize_short_edge": RESIZE_SHORT_EDGE,
            "short_video_policy": "repeat final sampled frame to 64",
            "blob_layout": "one 64-frame 8-fps H264 MP4 row per source clip",
            "blob_data_storage_version": "2.2",
            "blob_inline_size_threshold": 0,
            "blob_dedicated_size_threshold": DEDICATED_BLOB_BYTES,
            "blob_pack_file_size_threshold": PACK_FILE_BYTES,
        },
        "shards": shards,
    }
    catalog_path = output / "catalog.json"
    atomic_bytes(catalog_path, canonical_json(catalog))

    build_manifest = {
        "format": BUILD_FORMAT,
        "status": "complete",
        "catalog": catalog_path.name,
        "catalog_sha256": sha256_file(catalog_path),
        "archive_parts": len(archives),
        "tar_video_occurrences": tar_videos,
        "public_selection_records": len(public_selection),
        "selected_member_occurrences": selected_member_occurrences,
        "successful_videos": successful_videos,
        "phase_rows": len(retained),
        "media_rejected_videos": media_rejected,
        "missing_selection_records": len(missing_selection),
        "padded_videos": padded_videos,
        "padded_source_frames": padded_source_frames,
        "payload_bytes": payload_bytes,
        "lance_filesystem_bytes": lance_filesystem_bytes,
        "historical_frame_lance_rejections": len(historical_rows),
        "historical_reference_comparison": reference_comparison,
        "part_state_digest": state_digest,
        "part_state_sha256": dict(part_state_hashes),
    }
    build_path = output / "build_manifest.json"
    atomic_bytes(build_path, canonical_json(build_manifest))

    audit = {
        "format": AUDIT_FORMAT,
        "status": "complete",
        "catalog": catalog_path.name,
        "catalog_sha256": sha256_file(catalog_path),
        "build_manifest": build_path.name,
        "build_manifest_sha256": sha256_file(build_path),
        "retained_records": len(retained),
        "source_episodes": successful_videos,
        "rejected_records": len(rejected),
        "completed_parts": len(archives),
        "part_state_digest": state_digest,
        "worker_blob_sha256_verified_rows": fully_verified_blob_rows,
        "worker_blob_sha256_verified_bytes": payload_bytes,
        "global_sample_requested": args.sample_count,
        "global_sample_verified_rows": len(sample_audits),
        "global_sample_verified_bytes": sum(
            int(retained[row]["video_bytes"]) for row in sample_positions
        ),
        "global_sample_codec_audits": sample_audits,
        "historical_reference_comparison": reference_comparison,
        "verification": (
            "all required per-archive states and manifest hashes; full worker Blob "
            "SHA256 coverage; deterministic global Blob SHA256+H264 frame/GOP/B-frame "
            "sample; public-selection present/missing accounting"
        ),
    }
    audit_path = output / "audit" / "global_audit.json"
    atomic_bytes(audit_path, canonical_json(audit))

    report = {
        "status": "complete",
        "output": str(output),
        "archive_parts": len(archives),
        "successful_videos": successful_videos,
        "phase_rows": len(retained),
        "media_rejected_videos": media_rejected,
        "missing_selection_records": len(missing_selection),
        "historical_rejections": len(historical_rows),
        "sampled_codec_audits": len(sample_audits),
        "historical_reference_match": (
            None
            if reference_comparison is None
            else reference_comparison["accepted_videos_match"]
            and reference_comparison["phase_rows_match"]
        ),
        "elapsed_seconds": time.monotonic() - started,
    }
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
