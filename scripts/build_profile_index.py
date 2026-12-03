#!/usr/bin/env python3
"""Build source-disjoint profiles and splits for PE-Video and SSv2 indexed stores."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import numpy as np

from scripts.bvd_epoch_sampling import epoch_row_positions


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(8 << 20):
            digest.update(block)
    return digest.hexdigest()


def array_sha256(values: np.ndarray) -> str:
    return hashlib.sha256(np.asarray(values, dtype="<i8").tobytes()).hexdigest()


def atomic_json(path: Path, value: Any) -> None:
    payload = (json.dumps(value, indent=2, sort_keys=True) + "\n").encode()
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("xb") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def atomic_npz(path: Path, **arrays: np.ndarray) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("wb") as handle:
        np.savez(handle, **arrays)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def splitmix64(values: np.ndarray, seed: int) -> np.ndarray:
    with np.errstate(over="ignore"):
        output = values.astype(np.uint64, copy=True)
        output += np.uint64(seed)
        output += np.uint64(0x9E3779B97F4A7C15)
        output = (output ^ (output >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        output = (output ^ (output >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        output ^= output >> np.uint64(31)
    return output


def build_profile(catalog_path: Path, output: Path, *, context_frames: int, interval_seconds: float, epoch: int) -> dict:
    catalog = json.loads(catalog_path.read_text())
    parameters = catalog["parameters"]
    expected = {
        "container": "raw Annex-B H.264",
        "payload_column": "h264",
        "gop": 8,
        "bframes": 0,
        "physical_blob_frames": "variable",
        "physical_blob_target_frames": 64,
        "physical_blob_max_frames": 96,
        "source_chunking_policy": "rolling_8s_max12s_v1",
        "source_resampling_policy": "pts_midpoint_nearest_v1",
    }
    for key, value in expected.items():
        if parameters.get(key) != value:
            raise RuntimeError(f"catalog contract mismatch for {key}: {parameters.get(key)!r} != {value!r}")
    if float(parameters.get("target_fps", -1)) != 8.0:
        raise RuntimeError("catalog is not 8-fps data")
    interval_float = interval_seconds * float(parameters["target_fps"])
    interval_frames = round(interval_float)
    if interval_frames < 1 or not np.isclose(interval_float, interval_frames):
        raise RuntimeError("sampling interval is not an integer number of stored frames")

    root = catalog_path.parent
    retained = (root / catalog["retained_tsv"]).resolve()
    if not retained.is_relative_to(root) or not retained.is_file():
        raise RuntimeError("unsafe or missing retained TSV")
    retained_sha256 = sha256_file(retained)
    if retained_sha256 != catalog["retained_tsv_sha256"]:
        raise RuntimeError("retained TSV hash differs from the finalized catalog")

    shard_paths: list[str] = []
    shard_lookup: dict[str, int] = {}
    expected_start = 0
    for shard_id, shard in enumerate(catalog["shards"]):
        if int(shard["global_start"]) != expected_start:
            raise RuntimeError("catalog shard offsets are not contiguous")
        relative = str(shard["path"])
        resolved = (root / relative).resolve()
        if not resolved.is_relative_to(root) or not resolved.is_dir():
            raise RuntimeError(f"unsafe or absent Lance shard: {relative}")
        shard_lookup[relative] = shard_id
        shard_paths.append(str(resolved))
        expected_start += int(shard["rows"])
    if expected_start != int(catalog["records"]):
        raise RuntimeError("catalog shard rows do not cover every record")

    selected: dict[str, list[int]] = {key: [] for key in ("shards", "rows", "lengths", "sources", "chunks", "slots")}
    records_seen = sources_seen = usable_sources = short_sources = 0
    current_source: int | None = None
    current_rows: list[tuple[int, int, int, int]] = []
    current_logical_frames: int | None = None
    expected_chunks: int | None = None

    def flush_source() -> None:
        nonlocal sources_seen, usable_sources, short_sources
        if current_source is None:
            return
        sources_seen += 1
        if [item[3] for item in current_rows] != list(range(len(current_rows))):
            raise RuntimeError(f"source {current_source} chunk order changed")
        if expected_chunks != len(current_rows):
            raise RuntimeError(f"source {current_source} chunk count changed")
        lengths = [item[2] for item in current_rows]
        if sum(lengths) != int(current_logical_frames):
            raise RuntimeError(f"source {current_source} lost or duplicated frames")
        positions = epoch_row_positions(
            lengths,
            source_selection_index=int(current_source),
            epoch=epoch,
            context_frames=context_frames,
            interval_frames=interval_frames,
        )
        if not positions:
            short_sources += 1
            return
        usable_sources += 1
        for slot, position in enumerate(positions):
            shard_id, local_row, frames, chunk_index = current_rows[position]
            selected["shards"].append(shard_id)
            selected["rows"].append(local_row)
            selected["lengths"].append(frames)
            selected["sources"].append(int(current_source))
            selected["chunks"].append(chunk_index)
            selected["slots"].append(slot)

    with retained.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        for row in reader:
            source = int(row["source_selection_index"])
            if current_source is None or source != current_source:
                flush_source()
                if current_source is not None and source != current_source + 1:
                    raise RuntimeError("source-selection indexes are not contiguous")
                current_source = source
                current_rows = []
                current_logical_frames = int(row["source_logical_frames_8fps"])
                expected_chunks = int(row["source_video_chunk_count"])
            if (
                int(row["source_logical_frames_8fps"]) != current_logical_frames
                or int(row["source_video_chunk_count"]) != expected_chunks
            ):
                raise RuntimeError(f"source {source} metadata differs across chunks")
            relative = row["shard"]
            if relative not in shard_lookup:
                raise RuntimeError(f"retained row references unknown shard: {relative}")
            current_rows.append(
                (shard_lookup[relative], int(row["row_index"]), int(row["encoded_frames"]), int(row["source_chunk_index"]))
            )
            records_seen += 1
    flush_source()
    if records_seen != int(catalog["records"]):
        raise RuntimeError("retained TSV row count changed")
    if sources_seen != int(catalog["source_videos"]):
        raise RuntimeError("retained TSV source-video count changed")

    shard_ids = np.asarray(selected["shards"], dtype=np.int16)
    order = np.argsort(shard_ids, kind="stable")
    arrays = {
        "shard_ids": shard_ids[order],
        "local_rows": np.asarray(selected["rows"], dtype=np.int32)[order],
        "encoded_frames": np.asarray(selected["lengths"], dtype=np.uint8)[order],
        "source_ids": np.asarray(selected["sources"], dtype=np.int32)[order],
        "chunk_ids": np.asarray(selected["chunks"], dtype=np.uint16)[order],
        "logical_slots": np.asarray(selected["slots"], dtype=np.uint16)[order],
    }
    counts = np.bincount(arrays["shard_ids"].astype(np.int64), minlength=len(shard_paths))
    arrays["shard_offsets"] = np.concatenate((np.zeros(1, dtype=np.int64), counts.cumsum(dtype=np.int64)))
    index_path = output / "profile_index.npz"
    atomic_npz(index_path, **arrays)
    report = {
        "format": "BVD flexible indexed-H.264 production profile index v2",
        "catalog": str(catalog_path),
        "catalog_sha256": sha256_file(catalog_path),
        "retained_tsv_sha256": retained_sha256,
        "profile_index": str(index_path),
        "profile_index_sha256": sha256_file(index_path),
        "payload_column": "h264",
        "shards": len(shard_paths),
        "records": records_seen,
        "source_videos": sources_seen,
        "usable_source_videos": usable_sources,
        "sources_shorter_than_context": short_sources,
        "logical_clips": int(len(arrays["local_rows"])),
        "context_frames": context_frames,
        "frame_stride": 1,
        "stored_fps": 8,
        "interval_seconds": interval_seconds,
        "interval_frames": interval_frames,
        "epoch": epoch,
        "sampling": (
            "epoch_rotating_midpoint_rows_v1 at epoch 0; ceil(source_frames/80), "
            "at least one; >=16-frame rows only; logical slot retained in index"
        ),
        "shard_paths": shard_paths,
    }
    atomic_json(output / "profile_index.json", report)
    return report


def build_split(output: Path, report: dict, *, holdout_sources: int, validation_sources: int, seed: int) -> dict:
    report_path = output / "profile_index.json"
    index_path = Path(report["profile_index"])
    archive = np.load(index_path)
    source_ids = np.asarray(archive["source_ids"], dtype=np.int32)
    usable = np.unique(source_ids)
    if not 0 < validation_sources <= holdout_sources < len(usable):
        raise RuntimeError(
            f"holdout {holdout_sources}/validation {validation_sources} must fit below {len(usable)} usable sources"
        )
    scores = splitmix64(usable.astype(np.uint64), seed)
    order = np.argsort(scores, kind="stable")
    heldout = np.sort(usable[order[:holdout_sources]])
    validation = np.sort(usable[order[:validation_sources]])
    heldout_mask = np.isin(source_ids, heldout, assume_unique=False)
    train_samples = np.flatnonzero(~heldout_mask).astype(np.int32)
    wanted = set(map(int, validation))
    chosen: dict[int, int] = {}
    for sample, source in enumerate(source_ids):
        if int(source) in wanted and int(source) not in chosen:
            chosen[int(source)] = sample
    validation_samples = np.sort(np.asarray(list(chosen.values()), dtype=np.int32))
    if np.intersect1d(source_ids[train_samples], validation).size:
        raise RuntimeError("source-video leakage between train and validation")
    split_path = output / "split_index.npz"
    atomic_npz(
        split_path,
        train_samples=train_samples,
        validation_samples=validation_samples,
        heldout_source_ids=heldout,
        validation_source_ids=validation,
    )
    manifest = {
        "format": "BVD indexed-H.264 pretraining split v1",
        "seed": seed,
        "selection_method": "splitmix64_v1 over usable source_selection_index",
        "profile_report": str(report_path),
        "profile_report_sha256": sha256_file(report_path),
        "profile_index": str(index_path),
        "profile_index_sha256": report["profile_index_sha256"],
        "catalog": report["catalog"],
        "catalog_sha256": report["catalog_sha256"],
        "full_logical_clips": int(len(source_ids)),
        "full_usable_source_videos": int(len(usable)),
        "heldout_source_videos": int(len(heldout)),
        "heldout_logical_clips": int(heldout_mask.sum()),
        "train_source_videos": int(len(usable) - len(heldout)),
        "train_logical_clips": int(len(train_samples)),
        "validation_source_videos": int(len(validation)),
        "validation_logical_clips": int(len(validation_samples)),
        "train_samples_sha256": array_sha256(train_samples),
        "heldout_source_ids_sha256": array_sha256(heldout),
        "validation_samples_sha256": array_sha256(validation_samples),
        "validation_source_ids_sha256": array_sha256(validation),
        "split_index": str(split_path),
        "split_index_sha256": sha256_file(split_path),
    }
    manifest["combined_selection_sha256"] = hashlib.sha256(
        (
            manifest["train_samples_sha256"]
            + manifest["heldout_source_ids_sha256"]
            + manifest["validation_samples_sha256"]
            + manifest["validation_source_ids_sha256"]
        ).encode()
    ).hexdigest()
    atomic_json(output / "split_manifest.json", manifest)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, required=True, help="finalized catalog.json")
    parser.add_argument("--output", type=Path, required=True, help="directory for the profile/split files")
    parser.add_argument("--context-frames", type=int, default=16)
    parser.add_argument("--interval-seconds", type=float, default=10.0)
    parser.add_argument("--epoch", type=int, default=0)
    parser.add_argument("--holdout-sources", type=int, default=8192)
    parser.add_argument("--validation-sources", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-split", action="store_true")
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    report = build_profile(
        args.catalog.resolve(), output, context_frames=args.context_frames,
        interval_seconds=args.interval_seconds, epoch=args.epoch,
    )
    summary = {key: value for key, value in report.items() if key != "shard_paths"}
    if not args.no_split:
        split = build_split(
            output, report, holdout_sources=args.holdout_sources,
            validation_sources=args.validation_sources, seed=args.seed,
        )
        summary["split"] = {key: split[key] for key in ("train_logical_clips", "validation_logical_clips", "heldout_source_videos", "split_index_sha256")}
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
