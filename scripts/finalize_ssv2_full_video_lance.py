#!/usr/bin/env python3
"""Deterministically finalize and globally audit full SSv2 video-Lance."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import random
from typing import Any

from build_ssv2_full_video_lance_shard import (
    CATALOG_FORMAT,
    DATASET,
    FORMAT,
    FULL_TRAIN,
    GOP,
    LANCE_FIELDS,
    MINIMUM_PHASE_FRAMES,
    OUTPUT_NAME,
    PHASE_FPS,
    PHYSICAL_BLOB_FRAMES,
    RETAINED_FIELDS,
    ROWS_PER_SOURCE_SHARD,
    SHORT_EDGE,
    TARGET_FPS,
    TEMPORAL_PHASES,
    audit_h264_payload,
    canonical_json,
    production_parameters,
    sha256_bytes,
    sha256_file,
)


FINAL_FORMAT = "LeVJEPA SSv2 full 8fps clip64 H.264 video-Lance final audit v2"
SAMPLE_SEED = 20260923
MIB = 1 << 20


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=Path("../ssv2"),
    )
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--sample-decodes", type=int, default=128)
    # Local smoke overrides; production wrappers retain the immutable defaults.
    parser.add_argument("--expected-source-videos", type=int, default=FULL_TRAIN)
    parser.add_argument("--rows-per-source-shard", type=int, default=ROWS_PER_SOURCE_SHARD)
    args = parser.parse_args()
    if (
        args.sample_decodes < 1
        or args.expected_source_videos < 1
        or args.rows_per_source_shard < 1
    ):
        parser.error("sample/count arguments must be positive")
    return args


def atomic_bytes(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_bytes(payload)
    temporary.replace(path)


def safe_output_path(output_root: Path, relative_text: str, kind: str) -> Path:
    relative = Path(relative_text)
    if relative.is_absolute() or ".." in relative.parts:
        raise RuntimeError(f"unsafe {kind} path: {relative}")
    resolved = (output_root / relative).resolve()
    if not resolved.is_relative_to(output_root):
        raise RuntimeError(f"{kind} escapes output root: {resolved}")
    return resolved


def load_source_manifest(
    root: Path, expected_source_videos: int
) -> tuple[Path, str, list[dict[str, Any]]]:
    path = root / "full" / "manifests" / "train.tsv"
    if not path.is_file():
        raise FileNotFoundError(path)
    records: list[dict[str, Any]] = []
    required = {"selection_index", "id", "class_index"}
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            raise RuntimeError(f"unexpected SSv2 train manifest columns: {reader.fieldnames}")
        for index, row in enumerate(reader):
            if int(row["selection_index"]) != index:
                raise RuntimeError(f"non-contiguous source manifest at row {index}")
            records.append(
                {
                    "selection_index": index,
                    "video_id": str(row["id"]),
                    "label": int(row["class_index"]),
                }
            )
    if len(records) != expected_source_videos:
        raise RuntimeError(
            f"SSv2 source manifest rows changed: {len(records)} != "
            f"{expected_source_videos}"
        )
    return path, sha256_file(path), records


def read_retained(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        if reader.fieldnames != list(RETAINED_FIELDS):
            raise RuntimeError(f"unexpected retained columns in {path}: {reader.fieldnames}")
        return list(reader)


def retained_tsv_bytes(rows: list[dict[str, str]]) -> bytes:
    output = io.StringIO(newline="")
    writer = csv.DictWriter(
        output, fieldnames=RETAINED_FIELDS, delimiter="\t", lineterminator="\n"
    )
    writer.writeheader()
    writer.writerows({field: row[field] for field in RETAINED_FIELDS} for row in rows)
    return output.getvalue().encode("utf-8")


def expected_natural_phase_frames(source_logical_frames: int, phase: int) -> int:
    if phase < 0 or phase >= TEMPORAL_PHASES:
        raise ValueError(f"invalid temporal phase: {phase}")
    return (
        source_logical_frames + TEMPORAL_PHASES - 1 - phase
    ) // TEMPORAL_PHASES


def validate_retained_row(
    row: dict[str, str],
    local_row: int,
    shard_relative: str,
    source_records: list[dict[str, Any]],
    rows_per_source_shard: int,
) -> None:
    source_index = int(row["source_selection_index"])
    phase = int(row["temporal_phase"])
    if source_index < 0 or source_index >= len(source_records):
        raise RuntimeError(f"invalid source index in retained row: {source_index}")
    source = source_records[source_index]
    source_logical = int(row["source_logical_frames_8fps"])
    source_phase_frames = expected_natural_phase_frames(source_logical, phase)
    chunk_index = int(row["source_chunk_index"])
    chunk_count = math.ceil(source_phase_frames / PHYSICAL_BLOB_FRAMES)
    chunk_start = chunk_index * PHYSICAL_BLOB_FRAMES
    natural = min(PHYSICAL_BLOB_FRAMES, source_phase_frames - chunk_start)
    if natural < 1 or chunk_index < 0 or chunk_index >= chunk_count:
        raise RuntimeError(
            f"invalid source chunk {chunk_index}/{chunk_count} for source {source_index}"
        )
    encoded = PHYSICAL_BLOB_FRAMES
    expected_padding = encoded - natural
    exact = {
        "dataset": DATASET,
        "selection_index": (source_index << 32) | chunk_index,
        "source_split": "train",
        "source_shard": f"train-{source_index // rows_per_source_shard:04d}",
        "row_index": local_row,
        "video_id": f"{source['video_id']}-c{chunk_index:04d}-p{phase}",
        "label": source["label"],
        "source_member": f"{source['video_id']}.webm",
        "decoded_frames": encoded,
        "logical_frames": encoded,
        "height": int(row["height"]),
        "width": int(row["width"]),
        "codec": "h264",
        "shard": shard_relative,
        "source_selection_index": source_index,
        "temporal_phase": phase,
        "source_phase_frames": source_phase_frames,
        "source_chunk_index": chunk_index,
        "source_chunk_start_frame": chunk_start,
        "source_video_chunk_count": chunk_count,
        "source_chunk_natural_frames": natural,
        "padding_frames": expected_padding,
        "encoded_frames": encoded,
    }
    for field, wanted in exact.items():
        observed: Any = row[field]
        if isinstance(wanted, int):
            observed = int(observed)
        if observed != wanted:
            raise RuntimeError(
                f"retained mismatch source={source_index} chunk={chunk_index} field={field}: "
                f"{observed!r} != {wanted!r}"
            )
    if (
        source_logical < 1
        or int(row["video_bytes"]) < 1
        or int(row["source_video_bytes"]) < 1
        or len(row["video_sha256"]) != 64
        or len(row["source_video_sha256"]) != 64
        or int(row["width"]) % 2
        or int(row["height"]) % 2
        or min(int(row["width"]), int(row["height"])) != SHORT_EDGE
    ):
        raise RuntimeError(
            f"invalid size/hash/geometry metadata at source {source_index} chunk {chunk_index}"
        )
    float_checks = {
        "start_seconds": 0.0,
        "step_seconds": TEMPORAL_PHASES / TARGET_FPS,
        "source_fps": float(PHASE_FPS),
        "duration_seconds": encoded / float(PHASE_FPS),
        "source_phase_offset_seconds": phase / TARGET_FPS,
        "source_chunk_start_seconds": chunk_start / float(PHASE_FPS),
    }
    for field, wanted in float_checks.items():
        if not math.isclose(float(row[field]), wanted, rel_tol=1e-12, abs_tol=1e-12):
            raise RuntimeError(
                f"retained timing mismatch source={source_index} chunk={chunk_index} "
                f"field={field}: "
                f"{row[field]} != {wanted}"
            )
    positive_floats = (
        "source_average_fps",
        "source_duration_seconds",
    )
    if any(
        not math.isfinite(float(row[field])) or float(row[field]) <= 0
        for field in positive_floats
    ) or int(row["source_decoded_frames"]) < 1:
        raise RuntimeError(
            f"invalid source decode metadata at source {source_index} chunk {chunk_index}"
        )


def validate_lance_metadata(dataset, rows: list[dict[str, str]], shard_path: Path) -> None:
    if dataset.schema.names != list(LANCE_FIELDS):
        raise RuntimeError(f"unexpected Lance schema in {shard_path}: {dataset.schema}")
    if int(dataset.count_rows()) != len(rows):
        raise RuntimeError(f"Lance/retained row mismatch in {shard_path}")
    observed = dataset.to_table(columns=list(LANCE_FIELDS[:-1])).to_pylist()
    integer_fields = {
        "selection_index",
        "source_selection_index",
        "temporal_phase",
        "label",
    }
    for local_row, (metadata, retained) in enumerate(zip(observed, rows)):
        for field in LANCE_FIELDS[:-1]:
            wanted: Any = retained[field]
            if field in integer_fields:
                wanted = int(wanted)
            if metadata[field] != wanted:
                raise RuntimeError(
                    f"Lance metadata mismatch {shard_path} row={local_row} "
                    f"field={field}: {metadata[field]!r} != {wanted!r}"
                )


def main() -> None:
    args = parse_args()
    import lance

    root = args.root.resolve()
    output_root = (
        args.output_root.resolve()
        if args.output_root
        else root / "full" / OUTPUT_NAME
    )
    if output_root == root or not output_root.is_relative_to(root):
        raise RuntimeError(f"output must remain below SSv2 root: {output_root}")
    if not output_root.is_dir():
        raise FileNotFoundError(output_root)
    source_manifest, source_manifest_sha256, source_records = load_source_manifest(
        root, args.expected_source_videos
    )
    total_shards = math.ceil(
        args.expected_source_videos / args.rows_per_source_shard
    )
    all_rows: list[dict[str, str]] = []
    catalog_shards: list[dict[str, Any]] = []
    state_sha256: dict[str, str] = {}
    shard_paths: dict[str, Path] = {}
    payload_bytes = 0
    lance_filesystem_bytes = 0
    verified_rows = 0
    decoded_rows = 0
    source_video_bytes = 0

    for shard_index in range(total_shards):
        state_path = output_root / "state" / f"{shard_index:04d}.json"
        if not state_path.is_file():
            raise SystemExit(
                f"missing completed state {shard_index}/{total_shards}: {state_path}"
            )
        state = json.loads(state_path.read_text(encoding="utf-8"))
        expected_start = shard_index * args.rows_per_source_shard
        expected_stop = min(
            expected_start + args.rows_per_source_shard,
            args.expected_source_videos,
        )
        expected_source_count = expected_stop - expected_start
        output = state.get("output", {})
        source = state.get("source", {})
        if (
            state.get("format") != FORMAT
            or state.get("catalog_format") != CATALOG_FORMAT
            or state.get("status") != "complete"
            or state.get("dataset") != DATASET
            or int(state.get("shard_index", -1)) != shard_index
            or state.get("parameters") != production_parameters()
            or source.get("train_manifest_sha256") != source_manifest_sha256
            or int(source.get("first_selection_index", -1)) != expected_start
            or int(source.get("last_selection_index", -1)) != expected_stop - 1
            or int(source.get("source_videos", -1)) != expected_source_count
        ):
            raise RuntimeError(f"invalid shard state identity/source: {state_path}")
        expected_shard_rows = int(output.get("rows", -1))
        if (
            expected_shard_rows < expected_source_count * TEMPORAL_PHASES
            or int(output.get("blob_sha256_verified_rows", -1)) != expected_shard_rows
            or int(output.get("blob_decoded_rows", -1)) != expected_shard_rows
            or int(output.get("blob_sha256_verified_bytes", -1))
            != int(output.get("payload_bytes", -2))
        ):
            raise RuntimeError(f"incomplete byte/decode audit: {state_path}")
        expected_shard_relative = f"shards/{shard_index:04d}.lance"
        expected_retained_relative = f"shard_manifests/{shard_index:04d}.tsv"
        if (
            output.get("shard") != expected_shard_relative
            or output.get("retained_tsv") != expected_retained_relative
        ):
            raise RuntimeError(f"non-canonical shard output path: {state_path}")
        shard_path = safe_output_path(output_root, output["shard"], "Lance shard")
        retained_path = safe_output_path(
            output_root, output["retained_tsv"], "retained TSV"
        )
        if not shard_path.is_dir() or not retained_path.is_file():
            raise RuntimeError(f"missing shard output for {state_path}")
        if sha256_file(retained_path) != output["retained_tsv_sha256"]:
            raise RuntimeError(f"retained TSV hash changed: {retained_path}")
        shard_rows = read_retained(retained_path)
        if len(shard_rows) != expected_shard_rows:
            raise RuntimeError(f"retained row count changed: {retained_path}")
        dataset = lance.dataset(str(shard_path))
        validate_lance_metadata(dataset, shard_rows, shard_path)
        shard_paths[expected_shard_relative] = shard_path
        global_start = len(all_rows)
        for local_row, row in enumerate(shard_rows):
            validate_retained_row(
                row,
                local_row,
                expected_shard_relative,
                source_records,
                args.rows_per_source_shard,
            )
        all_rows.extend(shard_rows)
        catalog_shards.append(
            {
                "index": shard_index,
                "path": expected_shard_relative,
                "rows": expected_shard_rows,
                "global_start": global_start,
            }
        )
        state_sha256[str(shard_index)] = sha256_file(state_path)
        payload_bytes += int(output["payload_bytes"])
        lance_filesystem_bytes += int(output["lance_filesystem_bytes"])
        verified_rows += int(output["blob_sha256_verified_rows"])
        decoded_rows += int(output["blob_decoded_rows"])
        source_video_bytes += int(source["source_video_bytes"])

    records = len(all_rows)
    grouped: dict[int, list[dict[str, str]]] = {}
    for row in all_rows:
        grouped.setdefault(int(row["source_selection_index"]), []).append(row)
    if set(grouped) != set(range(args.expected_source_videos)):
        raise RuntimeError("global retained source coverage changed")
    for source_index, group in grouped.items():
        group.sort(
            key=lambda row: (
                int(row["temporal_phase"]), int(row["source_chunk_index"])
            )
        )
        source_hashes = {row["source_video_sha256"] for row in group}
        source_bytes = {row["source_video_bytes"] for row in group}
        logical_frames = {row["source_logical_frames_8fps"] for row in group}
        chunk_counts = {int(row["source_video_chunk_count"]) for row in group}
        if (
            len(source_hashes) != 1
            or len(source_bytes) != 1
            or len(logical_frames) != 1
            or len(chunk_counts) != 1
            or len(group) != next(iter(chunk_counts)) * TEMPORAL_PHASES
            or [int(row["source_chunk_index"]) for row in group]
            != list(range(next(iter(chunk_counts))))
            or sum(int(row["source_chunk_natural_frames"]) for row in group)
            != int(group[0]["source_logical_frames_8fps"])
        ):
            raise RuntimeError(f"row provenance mismatch for source row {source_index}")

    retained_payload = retained_tsv_bytes(all_rows)
    retained_path = output_root / "retained.tsv"
    atomic_bytes(retained_path, retained_payload)
    catalog = {
        "format": CATALOG_FORMAT,
        "dataset": DATASET,
        "records": records,
        "source_videos": args.expected_source_videos,
        "source_episodes": records,
        "rejected_records": 0,
        "retained_tsv": retained_path.name,
        "retained_tsv_sha256": sha256_bytes(retained_payload),
        "parameters": {
            **production_parameters(),
            "source": "full SSv2 train extraction",
            "source_manifest": str(source_manifest.resolve()),
            "source_manifest_sha256": source_manifest_sha256,
            "rows_per_source_video": "variable ceil(source_8fps_frames / 64)",
            "logical_length_field": "encoded_frames",
            "natural_length_field": "source_chunk_natural_frames",
        },
        "shards": catalog_shards,
    }
    catalog_payload = canonical_json(catalog)
    catalog_path = output_root / "catalog.json"
    atomic_bytes(catalog_path, catalog_payload)

    rng = random.Random(SAMPLE_SEED)
    sampled_indices = sorted(
        rng.sample(range(records), min(args.sample_decodes, records))
    )
    sampled_decodes: list[dict[str, Any]] = []
    sampled_datasets: dict[str, Any] = {}
    for global_index in sampled_indices:
        row = all_rows[global_index]
        if row["shard"] not in sampled_datasets:
            sampled_datasets[row["shard"]] = lance.dataset(
                str(shard_paths[row["shard"]])
            )
        dataset = sampled_datasets[row["shard"]]
        handle = dataset.take_blobs(
            "video_blob", indices=[int(row["row_index"])]
        )[0]
        if handle is None:
            raise RuntimeError(f"null sampled blob at global row {global_index}")
        digest = hashlib.sha256()
        payload = bytearray()
        try:
            while chunk := handle.read(8 * MIB):
                digest.update(chunk)
                payload.extend(chunk)
        finally:
            handle.close()
        if (
            len(payload) != int(row["video_bytes"])
            or digest.hexdigest() != row["video_sha256"]
        ):
            raise RuntimeError(f"sampled blob byte/hash mismatch at row {global_index}")
        decode = audit_h264_payload(
            bytes(payload),
            int(row["encoded_frames"]),
            int(row["width"]),
            int(row["height"]),
        )
        sampled_decodes.append(
            {
                "global_index": global_index,
                "video_id": row["video_id"],
                "bytes": len(payload),
                "sha256": digest.hexdigest(),
                **decode,
            }
        )

    audit = {
        "format": FINAL_FORMAT,
        "status": "complete",
        "dataset": DATASET,
        "catalog": catalog_path.name,
        "catalog_sha256": sha256_bytes(catalog_payload),
        "source_manifest": str(source_manifest.resolve()),
        "source_manifest_sha256": source_manifest_sha256,
        "source_videos": args.expected_source_videos,
        "records": records,
        "completed_states": total_shards,
        "completed_state_sha256": state_sha256,
        "source_video_bytes": source_video_bytes,
        "payload_bytes": payload_bytes,
        "lance_filesystem_bytes": lance_filesystem_bytes,
        "blob_sha256_verified_rows": verified_rows,
        "blob_decoded_rows": decoded_rows,
        "sample_seed": SAMPLE_SEED,
        "sampled_decodes": sampled_decodes,
        "checks": {
            "source_manifest_exact": True,
            "all_chunk_states_complete": True,
            "shard_schema_exact": True,
            "shard_metadata_exact": True,
            "selection_indices_canonical_source_chunk_ids": True,
            "all_sources_split_into_consecutive_64_frame_rows": True,
            "short_videos_explicitly_padded": True,
            "every_worker_blob_sha256_verified": True,
            "every_worker_blob_fully_decoded": True,
            "sampled_final_blob_sha256_verified": True,
            "sampled_final_h264_gop_at_most": GOP,
        },
    }
    audit_path = output_root / "audit" / "global_audit.json"
    atomic_bytes(audit_path, canonical_json(audit))
    summary = {
        key: audit[key]
        for key in (
            "status",
            "source_videos",
            "records",
            "completed_states",
            "payload_bytes",
            "sample_seed",
        )
    }
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
