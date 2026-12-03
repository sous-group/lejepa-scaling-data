#!/usr/bin/env python3
"""Deterministically finalize and audit all full PE-Video video-Lance parts."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any

try:
    from build_pe_video_full_video_lance_shard import (
        BFRAMES,
        CATALOG_FORMAT,
        EXPECTED_SOURCE_SHARDS,
        EXPECTED_SOURCE_VIDEOS,
        GOP,
        MIN_SOURCE_FRAMES,
        OUTPUT_NAME,
        PART_FORMAT,
        PHYSICAL_BLOB_FRAMES,
        PIXEL_FORMAT,
        RESIZE_SHORT_EDGE,
        RETAINED_FIELDS,
        REJECT_FIELDS,
        ROWS_PER_SOURCE_SHARD,
        SCHEMA_NAMES,
        SOURCE_MANIFEST_FORMAT,
        SOURCE_SEMANTIC_FPS,
        SOURCE_TEMPORAL_STRIDE,
        STORED_FPS,
        TARGET_FPS,
        TEMPORAL_PHASES,
        codec_parameters,
    )
except ModuleNotFoundError:  # Support import as ``scripts.finalize_...`` in tests.
    from scripts.build_pe_video_full_video_lance_shard import (
        BFRAMES,
        CATALOG_FORMAT,
        EXPECTED_SOURCE_SHARDS,
        EXPECTED_SOURCE_VIDEOS,
        GOP,
        MIN_SOURCE_FRAMES,
        OUTPUT_NAME,
        PART_FORMAT,
        PHYSICAL_BLOB_FRAMES,
        PIXEL_FORMAT,
        RESIZE_SHORT_EDGE,
        RETAINED_FIELDS,
        REJECT_FIELDS,
        ROWS_PER_SOURCE_SHARD,
        SCHEMA_NAMES,
        SOURCE_MANIFEST_FORMAT,
        SOURCE_SEMANTIC_FPS,
        SOURCE_TEMPORAL_STRIDE,
        STORED_FPS,
        TARGET_FPS,
        TEMPORAL_PHASES,
        codec_parameters,
    )


FINAL_FORMAT = "LeVJEPA PE Video full 8fps clip64 H264 Lance corpus v2"
AUDIT_FORMAT = "LeVJEPA PE Video full 8fps clip64 H264 Lance global audit v2"
MIB = 1 << 20


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--expected-shards", type=int, default=EXPECTED_SOURCE_SHARDS)
    parser.add_argument("--expected-source-videos", type=int, default=EXPECTED_SOURCE_VIDEOS)
    parser.add_argument(
        "--rows-per-source-shard", type=int, default=ROWS_PER_SOURCE_SHARD
    )
    args = parser.parse_args()
    if min(
        args.expected_shards,
        args.expected_source_videos,
        args.rows_per_source_shard,
    ) < 1:
        parser.error("expected counts must be positive")
    if args.expected_source_videos > args.expected_shards * args.rows_per_source_shard:
        parser.error("expected source videos exceed shard capacity")
    return args


def canonical_json(payload: Any) -> bytes:
    return (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * MIB), b""):
            digest.update(chunk)
    return digest.hexdigest()


def publish_immutable_file(temporary: Path, destination: Path) -> str:
    temporary_sha = sha256_file(temporary)
    if destination.exists():
        if not destination.is_file() or sha256_file(destination) != temporary_sha:
            raise RuntimeError(f"immutable finalized file differs: {destination}")
        temporary.unlink()
    else:
        os.replace(temporary, destination)
    return temporary_sha


def publish_immutable_bytes(destination: Path, payload: bytes) -> str:
    digest = hashlib.sha256(payload).hexdigest()
    if destination.exists():
        if not destination.is_file() or destination.read_bytes() != payload:
            raise RuntimeError(f"immutable finalized file differs: {destination}")
        return digest
    temporary = destination.with_name(
        f".{destination.name}.building-{os.environ.get('SLURM_JOB_ID', os.getpid())}-{os.getpid()}"
    )
    temporary.write_bytes(payload)
    os.replace(temporary, destination)
    return digest


def read_tsv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        fields = list(reader.fieldnames or [])
        rows = list(reader)
    return fields, rows


def validate_source_manifest(
    root: Path, expected_shards: int
) -> tuple[Path, dict[str, Any], str]:
    path = root / "full" / "manifests" / "shards.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    if (
        payload.get("format") != SOURCE_MANIFEST_FORMAT
        or int(payload.get("shards", -1)) != expected_shards
        or len(payload.get("files", [])) != expected_shards
    ):
        raise RuntimeError(f"unexpected full PE-Video source manifest: {path}")
    for index, row in enumerate(payload["files"]):
        if int(row.get("selection_index", -1)) != index:
            raise RuntimeError(f"non-contiguous source manifest at index {index}")
    return path, payload, sha256_file(path)


def validate_part_rows(
    rows: list[dict[str, str]],
    state: dict[str, Any],
    manifest_row: dict[str, Any],
    part_index: int,
    rows_per_source_shard: int,
) -> None:
    source_videos = int(state["input_videos"])
    if len(rows) < source_videos * TEMPORAL_PHASES:
        raise RuntimeError(f"physical row count mismatch in part {part_index}")
    expected_shard = f"parts/{part_index:04d}/shard.lance"
    grouped: dict[int, list[dict[str, str]]] = {}
    for row_index, row in enumerate(rows):
        if int(row["row_index"]) != row_index or int(row["selection_index"]) != row_index:
            raise RuntimeError(f"non-contiguous local row order in part {part_index}")
        grouped.setdefault(int(row["source_video_index"]), []).append(row)
    if set(grouped) != set(range(source_videos)):
        raise RuntimeError(f"source coverage mismatch in part {part_index}")
    for source_index in range(source_videos):
        source_rows = grouped[source_index]
        source_ids = {row["source_member"] for row in source_rows}
        source_hashes = {row["source_video_sha256"] for row in source_rows}
        source_bytes = {row["source_video_bytes"] for row in source_rows}
        target_frames = {int(row["source_target_frames"]) for row in source_rows}
        expected_episode = part_index * rows_per_source_shard + source_index
        if (
            len(source_ids) != 1
            or len(source_hashes) != 1
            or len(source_bytes) != 1
            or len(target_frames) != 1
            or any(int(row["source_video_index"]) != source_index for row in source_rows)
            or any(int(row["source_episode_idx"]) != expected_episode for row in source_rows)
        ):
            raise RuntimeError(f"source pair identity mismatch in part {part_index}")
        if (
            any(len(value) != 64 for value in source_hashes)
            or any(int(value) <= 0 for value in source_bytes)
        ):
            raise RuntimeError(f"invalid source byte/hash metadata in part {part_index}")
        total_target_frames = next(iter(target_frames))
        chunk_count = math.ceil(total_target_frames / PHYSICAL_BLOB_FRAMES)
        if (
            total_target_frames < MIN_SOURCE_FRAMES
            or len(source_rows) != chunk_count
            or [int(row["source_chunk_index"]) for row in source_rows]
            != list(range(chunk_count))
        ):
            raise RuntimeError(f"source/chunk frame count mismatch in part {part_index}")
        for chunk_index, row in enumerate(source_rows):
            logical_frames = int(row["logical_frames"])
            width, height = int(row["width"]), int(row["height"])
            chunk_start = chunk_index * PHYSICAL_BLOB_FRAMES
            natural_frames = min(
                PHYSICAL_BLOB_FRAMES, total_target_frames - chunk_start
            )
            if (
                row["dataset"] != "pe_video"
                or row["source_split"] != str(manifest_row["split"])
                or row["source_shard"] != str(manifest_row["repo_path"])
                or int(row["temporal_phase"]) != 0
                or int(row["source_chunk_index"]) != chunk_index
                or int(row["source_chunk_start_frame"]) != chunk_start
                or int(row["source_video_chunk_count"]) != chunk_count
                or int(row["source_chunk_natural_frames"]) != natural_frames
                or int(row["padding_frames"])
                != PHYSICAL_BLOB_FRAMES - natural_frames
                or row["video_id"]
                != f"{Path(row['source_member']).stem}-c{chunk_index:04d}-p0"
                or int(row["label"]) != -1
                or not math.isclose(
                    float(row["source_phase_offset_seconds"]),
                    0.0,
                    rel_tol=1e-12,
                    abs_tol=1e-12,
                )
                or not math.isclose(
                    float(row["source_chunk_start_seconds"]),
                    chunk_start / float(STORED_FPS),
                    rel_tol=1e-12,
                    abs_tol=1e-12,
                )
                or not math.isclose(float(row["start_seconds"]), 0.0, abs_tol=1e-12)
                or not math.isclose(
                    float(row["step_seconds"]),
                    TEMPORAL_PHASES / TARGET_FPS,
                    rel_tol=1e-12,
                )
                or not math.isclose(
                    float(row["source_fps"]), float(STORED_FPS), rel_tol=1e-12
                )
                or not math.isfinite(float(row["source_native_fps"]))
                or float(row["source_native_fps"]) <= 0
                or logical_frames != PHYSICAL_BLOB_FRAMES
                or int(row["decoded_frames"]) != logical_frames
                or not math.isclose(
                    float(row["duration_seconds"]),
                    logical_frames / float(STORED_FPS),
                    rel_tol=1e-12,
                )
                or min(width, height) != RESIZE_SHORT_EDGE
                or width % 2
                or height % 2
                or row["codec"] != "h264"
                or row["shard"] != expected_shard
                or int(row["video_bytes"]) <= 0
                or len(row["video_sha256"]) != 64
            ):
                raise RuntimeError(
                    f"retained timing/codec/layout mismatch in part {part_index}, "
                    f"row {row['row_index']}"
                )


def main() -> None:
    args = parse_args()
    import lance

    root = args.root.resolve()
    output_root = (
        args.output_root.resolve()
        if args.output_root is not None
        else root / "full" / OUTPUT_NAME
    )
    if not output_root.is_dir():
        raise RuntimeError(f"missing PE-Video video-Lance output root: {output_root}")
    source_manifest_path, source_manifest, source_manifest_sha = validate_source_manifest(
        root, args.expected_shards
    )

    suffix = f"{os.environ.get('SLURM_JOB_ID', os.getpid())}-{os.getpid()}"
    retained_temporary = output_root / f".retained.tsv.building-{suffix}"
    rejected_temporary = output_root / f".rejected.tsv.building-{suffix}"
    for path in (retained_temporary, rejected_temporary):
        if path.exists():
            raise RuntimeError(f"finalizer temporary file already exists: {path}")

    shards = []
    source_videos = 0
    records = 0
    payload_bytes = 0
    lance_filesystem_bytes = 0
    blob_verified_rows = 0
    blob_verified_bytes = 0
    encoded_audited_rows = 0
    encoded_audited_frames = 0
    source_tar_bytes = 0
    source_video_bytes = 0
    state_rows = []
    global_start = 0
    try:
        with retained_temporary.open("x", newline="", encoding="utf-8") as retained_handle, rejected_temporary.open(
            "x", newline="", encoding="utf-8"
        ) as rejected_handle:
            retained_writer = csv.DictWriter(
                retained_handle,
                fieldnames=RETAINED_FIELDS,
                delimiter="\t",
                lineterminator="\n",
            )
            rejected_writer = csv.DictWriter(
                rejected_handle,
                fieldnames=REJECT_FIELDS,
                delimiter="\t",
                lineterminator="\n",
            )
            retained_writer.writeheader()
            rejected_writer.writeheader()

            for part_index, manifest_row in enumerate(source_manifest["files"]):
                part = output_root / "parts" / f"{part_index:04d}"
                state_path = part / "state.json"
                if not state_path.is_file():
                    raise SystemExit(
                        f"missing completed PE-Video part {part_index}/{args.expected_shards}: "
                        f"{state_path}"
                    )
                state = json.loads(state_path.read_text(encoding="utf-8"))
                if (
                    state.get("format") != PART_FORMAT
                    or state.get("status") != "complete"
                    or state.get("dataset") != "pe_video"
                    or int(state.get("part_index", -1)) != part_index
                    or state.get("source_manifest_sha256") != source_manifest_sha
                    or state.get("parameters") != codec_parameters()
                ):
                    raise RuntimeError(f"invalid PE-Video part state: {state_path}")
                source = state["source"]
                if (
                    source.get("repo_path") != manifest_row["repo_path"]
                    or source.get("split") != manifest_row["split"]
                    or int(source.get("shard_index", -1)) != int(manifest_row["shard_index"])
                    or int(source.get("selection_index", -1)) != part_index
                    or int(source.get("bytes", -1)) != int(manifest_row["bytes"])
                    or source.get("sha256") != manifest_row["sha256"]
                    or int(source.get("paired_samples", -1)) != int(state["input_videos"])
                ):
                    raise RuntimeError(f"PE-Video source audit changed: {state_path}")

                output = state["output"]
                retained_path = part / "retained.tsv"
                rejected_path = part / "rejected.tsv"
                if (
                    sha256_file(retained_path) != output["retained_tsv_sha256"]
                    or sha256_file(rejected_path) != output["rejected_tsv_sha256"]
                ):
                    raise RuntimeError(f"PE-Video part TSV hash mismatch: {part}")
                retained_fields, part_rows = read_tsv(retained_path)
                rejected_fields, rejected_rows = read_tsv(rejected_path)
                if retained_fields != list(RETAINED_FIELDS) or rejected_fields != list(REJECT_FIELDS):
                    raise RuntimeError(f"PE-Video part TSV schema changed: {part}")
                if rejected_rows or int(output["rejected_videos"]) != 0:
                    raise RuntimeError(f"PE-Video part contains rejected sources: {part}")
                if len(part_rows) != int(output["rows"]):
                    raise RuntimeError(f"PE-Video part retained row mismatch: {part}")
                validate_part_rows(
                    part_rows,
                    state,
                    manifest_row,
                    part_index,
                    args.rows_per_source_shard,
                )
                part_payload_bytes = sum(int(row["video_bytes"]) for row in part_rows)
                part_encoded_frames = sum(int(row["logical_frames"]) for row in part_rows)
                if (
                    int(output["blob_sha256_verified_rows"]) != len(part_rows)
                    or int(output["blob_sha256_verified_bytes"]) != part_payload_bytes
                    or int(output["encoded_decode_audited_rows"]) != len(part_rows)
                    or int(output["encoded_decode_audited_frames"])
                    != part_encoded_frames
                ):
                    raise RuntimeError(f"PE-Video part audit totals disagree: {part}")

                shard_relative = f"parts/{part_index:04d}/shard.lance"
                shard_path = output_root / shard_relative
                dataset = lance.dataset(str(shard_path))
                if tuple(dataset.schema.names) != SCHEMA_NAMES or int(
                    dataset.count_rows()
                ) != len(part_rows):
                    raise RuntimeError(f"PE-Video Lance shard changed: {shard_path}")
                schema_format = (dataset.schema.metadata or {}).get(b"format")
                if schema_format != PART_FORMAT.encode("utf-8"):
                    raise RuntimeError(f"PE-Video Lance schema metadata changed: {shard_path}")

                for row in part_rows:
                    row["selection_index"] = str(records)
                    retained_writer.writerow({field: row[field] for field in RETAINED_FIELDS})
                    records += 1
                    payload_bytes += int(row["video_bytes"])
                    source_video_bytes += (
                        int(row["source_video_bytes"])
                        if int(row["temporal_phase"]) == 0
                        and int(row["source_chunk_index"]) == 0
                        else 0
                    )
                part_sources = int(state["input_videos"])
                source_videos += part_sources
                source_tar_bytes += int(source["bytes"])
                lance_filesystem_bytes += int(output["lance_filesystem_bytes"])
                blob_verified_rows += int(output["blob_sha256_verified_rows"])
                blob_verified_bytes += int(output["blob_sha256_verified_bytes"])
                encoded_audited_rows += int(output["encoded_decode_audited_rows"])
                encoded_audited_frames += int(output["encoded_decode_audited_frames"])
                shards.append(
                    {
                        "index": part_index,
                        "path": shard_relative,
                        "global_start": global_start,
                        "rows": len(part_rows),
                    }
                )
                global_start += len(part_rows)
                state_rows.append(
                    {
                        "index": part_index,
                        "path": f"parts/{part_index:04d}/state.json",
                        "source_videos": part_sources,
                        "rows": len(part_rows),
                        "payload_bytes": part_payload_bytes,
                    }
                )
                if part_index % 100 == 0 or part_index + 1 == args.expected_shards:
                    print(
                        f"audited parts={part_index + 1}/{args.expected_shards} "
                        f"sources={source_videos} rows={records}",
                        flush=True,
                    )

        if (
            source_videos != args.expected_source_videos
            or records < args.expected_source_videos * TEMPORAL_PHASES
            or global_start != records
            or blob_verified_rows != records
            or encoded_audited_rows != records
            or blob_verified_bytes != payload_bytes
            or source_tar_bytes != int(source_manifest["bytes"])
        ):
            raise RuntimeError(
                "global PE-Video totals disagree: "
                f"source_videos={source_videos}, records={records}, "
                f"blob_rows={blob_verified_rows}, encoded_rows={encoded_audited_rows}, "
                f"blob_bytes={blob_verified_bytes}, payload_bytes={payload_bytes}, "
                f"source_tar_bytes={source_tar_bytes}"
            )

        retained_sha = publish_immutable_file(
            retained_temporary, output_root / "retained.tsv"
        )
        rejected_sha = publish_immutable_file(
            rejected_temporary, output_root / "rejected.tsv"
        )
        parameters = codec_parameters() | {
            "source": "official facebook/PE-Video train+extended TAR release",
            "source_repo_id": source_manifest["source"]["repo_id"],
            "source_revision": source_manifest["source"]["revision"],
            "excluded_splits": source_manifest["excluded_splits"],
            "blob_layout": (
                f"consecutive fixed-{PHYSICAL_BLOB_FRAMES}-frame "
                f"{float(STORED_FPS):g}-fps H264 MP4 rows per source video"
            ),
            "logical_length_field": "logical_frames",
            "natural_length_field": "source_chunk_natural_frames",
        }
        catalog = {
            "format": CATALOG_FORMAT,
            "dataset": "pe_video_full_source_h264_8fps",
            "records": records,
            "source_videos": source_videos,
            "source_episodes": records,
            "retained_tsv": "retained.tsv",
            "retained_tsv_sha256": retained_sha,
            "rejected_tsv": "rejected.tsv",
            "rejected_tsv_sha256": rejected_sha,
            "rejected_records": 0,
            "parameters": parameters,
            "shards": shards,
        }
        catalog_sha = publish_immutable_bytes(
            output_root / "catalog.json", canonical_json(catalog)
        )
        build_manifest = {
            "format": FINAL_FORMAT,
            "status": "complete",
            "dataset": "pe_video",
            "source_manifest": str(source_manifest_path.resolve()),
            "source_manifest_sha256": source_manifest_sha,
            "source": source_manifest["source"],
            "splits": source_manifest["splits"],
            "excluded_splits": source_manifest["excluded_splits"],
            "parameters": parameters,
            "source_shards": args.expected_shards,
            "source_videos": source_videos,
            "records": records,
            "payload_bytes": payload_bytes,
            "lance_filesystem_bytes": lance_filesystem_bytes,
            "source_tar_bytes": source_tar_bytes,
            "source_video_bytes": source_video_bytes,
            "blob_sha256_verified_rows": blob_verified_rows,
            "blob_sha256_verified_bytes": blob_verified_bytes,
            "encoded_decode_audited_rows": encoded_audited_rows,
            "encoded_decode_audited_frames": encoded_audited_frames,
            "parts": state_rows,
        }
        manifest_sha = publish_immutable_bytes(
            output_root / "build_manifest.json", canonical_json(build_manifest)
        )
        audit = {
            "format": AUDIT_FORMAT,
            "status": "pass",
            "dataset": "pe_video",
            "catalog": "catalog.json",
            "catalog_sha256": catalog_sha,
            "build_manifest": "build_manifest.json",
            "build_manifest_sha256": manifest_sha,
            "source_manifest_sha256": source_manifest_sha,
            "completed_parts": args.expected_shards,
            "source_videos": source_videos,
            "records": records,
            "rejected_records": 0,
            "payload_bytes": payload_bytes,
            "checks": {
                "all_source_tar_sizes_and_sha256": True,
                "all_source_rows_present": True,
                "all_sources_split_into_consecutive_64_frame_rows": True,
                "source_semantic_fps": SOURCE_SEMANTIC_FPS,
                "source_temporal_stride": SOURCE_TEMPORAL_STRIDE,
                "source_target_fps": TARGET_FPS,
                "stored_phase_fps": float(STORED_FPS),
                "resize_short_edge": RESIZE_SHORT_EDGE,
                "codec": "h264",
                "gop": GOP,
                "bframes": BFRAMES,
                "pixel_format": PIXEL_FORMAT,
                "all_encoded_payloads_decoded": encoded_audited_rows == records,
                "all_lance_blob_bytes_sha256_verified": blob_verified_rows == records,
                "catalog_shard_offsets_contiguous": global_start == records,
                "zero_rejections": True,
            },
        }
        audit_root = output_root / "audit"
        audit_root.mkdir(exist_ok=True)
        publish_immutable_bytes(
            audit_root / "global_audit.json", canonical_json(audit)
        )
        print(
            json.dumps(
                {
                    "status": "pass",
                    "source_shards": args.expected_shards,
                    "source_videos": source_videos,
                    "records": records,
                    "payload_bytes": payload_bytes,
                    "output_root": str(output_root),
                },
                indent=2,
            ),
            flush=True,
        )
    finally:
        for path in (retained_temporary, rejected_temporary):
            if path.exists():
                path.unlink()


if __name__ == "__main__":
    main()
