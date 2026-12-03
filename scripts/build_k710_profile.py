#!/usr/bin/env python3
"""Build a local metadata-only adapter for the external flexible K710 store."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def array_sha256(values: np.ndarray) -> str:
    return hashlib.sha256(np.asarray(values, dtype="<i8").tobytes()).hexdigest()


def atomic_json(path: Path, value: object) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("xb") as stream:
        stream.write((json.dumps(value, indent=2, sort_keys=True) + "\n").encode())
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def build(catalog_path: Path, output: Path):
    output = output.resolve()
    if any((output / name).exists() for name in (
        "profile_index.npz", "profile_index.json", "split_index.npz", "split_manifest.json"
    )):
        raise FileExistsError("refusing to overwrite an existing K710 adapter")
    output.mkdir(parents=True, exist_ok=True)

    catalog_path = catalog_path.resolve()
    catalog = json.loads(catalog_path.read_text())
    expected = {
        "target_fps": 8, "target_frames": 64, "max_frames": 96,
        "crf": 23, "gop": 8, "bframes": 0, "short_edge_cap": 360,
        "payload_column": "h264", "chunking_policy": "rolling_8s_max12s_v1",
    }
    if catalog.get("format") != "flexible_indexed_h264_v1" or any(
        catalog["parameters"].get(key) != value for key, value in expected.items()
    ):
        raise RuntimeError("unexpected K710 indexed-H.264 storage contract")
    index_path = Path(catalog["index"]).resolve()
    if sha256_file(index_path) != catalog["index_sha256"]:
        raise RuntimeError("K710 routing index hash changed")
    if sha256_file(Path(catalog["plan"])) != catalog["plan_sha256"]:
        raise RuntimeError("K710 conversion plan hash changed")

    with np.load(index_path, allow_pickle=False) as archive:
        source_ids = archive["source_ids"].astype(np.int64)
        source_lengths = archive["source_lengths"].astype(np.int32)
        heldout_ids = archive["heldout_ids"].astype(np.int64)
        offsets = archive["source_block_offsets"].astype(np.int64)
        block_sources = archive["block_source_indices"].astype(np.int64)
        shard_ids = archive["block_shards"].astype(np.int16)
        local_rows = archive["block_rows"].astype(np.int32)
        block_starts = archive["block_starts"].astype(np.int32)
        block_lengths = archive["block_lengths"].astype(np.int32)
    n = len(source_ids)
    if (n < 2 or not 0 < len(heldout_ids) < n or len(source_lengths) != n
            or not np.array_equal(source_ids, np.arange(n))
            or not np.array_equal(offsets, np.arange(n + 1))
            or not np.array_equal(block_sources, np.arange(n))
            or not np.array_equal(block_starts, np.zeros(n, dtype=np.int32))
            or not np.array_equal(block_lengths, source_lengths)
            or np.any(block_lengths < 16)
            or np.any(block_lengths > 96)
            or np.any(shard_ids < 0)
            or np.any(np.diff(shard_ids.astype(np.int32)) < 0)):
        raise RuntimeError("K710 catalog does not have one valid indexed block per source")
    if not np.array_equal(np.unique(heldout_ids), heldout_ids):
        raise RuntimeError("K710 holdout IDs must be sorted and unique")
    if np.any(heldout_ids < 0) or np.any(heldout_ids >= n):
        raise RuntimeError("K710 holdout contains an unknown source")

    shard_paths = []
    covered = 0
    for shard in catalog["shards"]:
        path = (catalog_path.parent / shard["path"]).resolve()
        if not path.is_relative_to(catalog_path.parent) or not path.is_dir():
            raise RuntimeError(f"missing or unsafe K710 shard: {path}")
        shard_paths.append(str(path))
        covered += int(shard["rows"])
    if covered != n or len(shard_paths) != int(shard_ids.max()) + 1:
        raise RuntimeError("K710 shard catalog does not cover the routing index")

    profile_index = output / "profile_index.npz"
    temporary = output / f".profile_index.{os.getpid()}.tmp"
    with temporary.open("wb") as stream:
        np.savez(stream, shard_ids=shard_ids, local_rows=local_rows,
                 encoded_frames=block_lengths.astype(np.uint8), source_ids=source_ids)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, profile_index)
    profile = {
        "format": "K710 flexible indexed-H.264 source profile v1",
        "catalog": str(catalog_path),
        "catalog_sha256": sha256_file(catalog_path),
        "source_index_sha256": catalog["index_sha256"],
        "profile_index": str(profile_index),
        "profile_index_sha256": sha256_file(profile_index),
        "logical_clips": n,
        "source_videos": n,
        "context_frames": 16,
        "frame_stride": 1,
        "stored_fps": 8,
        "payload_column": "h264",
        "shard_paths": shard_paths,
    }
    profile_path = output / "profile_index.json"
    atomic_json(profile_path, profile)

    train_samples = np.flatnonzero(~np.isin(source_ids, heldout_ids)).astype(np.int32)
    validation_samples = heldout_ids.astype(np.int32)
    split_index = output / "split_index.npz"
    temporary = output / f".split_index.{os.getpid()}.tmp"
    with temporary.open("wb") as stream:
        np.savez(stream, train_samples=train_samples,
                 validation_samples=validation_samples,
                 heldout_source_ids=heldout_ids,
                 validation_source_ids=heldout_ids)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, split_index)
    split = {
        "format": "K710 flexible indexed-H.264 train/validation split v1",
        "profile_report": str(profile_path),
        "profile_report_sha256": sha256_file(profile_path),
        "profile_index_sha256": profile["profile_index_sha256"],
        "catalog_sha256": profile["catalog_sha256"],
        "split_index": str(split_index),
        "split_index_sha256": sha256_file(split_index),
        "source_videos": n,
        "train_source_videos": len(train_samples),
        "validation_source_videos": len(validation_samples),
        "train_samples_sha256": array_sha256(train_samples),
        "validation_samples_sha256": array_sha256(validation_samples),
        "heldout_source_ids_sha256": array_sha256(heldout_ids),
        "validation_source_ids_sha256": array_sha256(heldout_ids),
    }
    split["combined_selection_sha256"] = hashlib.sha256(
        (split["train_samples_sha256"] + split["heldout_source_ids_sha256"]
         + split["validation_samples_sha256"]
         + split["validation_source_ids_sha256"]).encode()
    ).hexdigest()
    atomic_json(output / "split_manifest.json", split)
    return profile, split


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    profile, split = build(args.catalog, args.output)
    print(json.dumps({"source_videos": profile["source_videos"],
                      "train_source_videos": split["train_source_videos"],
                      "validation_source_videos": split["validation_source_videos"]}, indent=2))


if __name__ == "__main__":
    main()
