#!/usr/bin/env python3
"""Build one audited full-SSv2 8-fps H.264 video-Lance shard.

Each source WebM is decoded through EOF and resampled with nearest-frame
semantics at 8 fps.  This is phase 0 of a semantic 16-fps timeline with source
stride 2, so training reads the stored video with stride 1.  The resampled
timeline is divided into consecutive 64-frame physical rows.  A final partial
row is extended by repeating its final frame; natural and padded lengths remain
explicit in the retained metadata.

The production work unit is 500 source videos.  A complete state JSON is the
atomic completion marker for one of the 338 independently resumable shards.
Before that marker is published, every Lance blob is read back byte-for-byte,
SHA-256 checked, fully decoded, and audited for frame count, dimensions,
closed-GOP geometry, and absence of B pictures.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from fractions import Fraction
import hashlib
import io
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import shutil
import tempfile
import time
from typing import Any


FORMAT = "LeVJEPA SSv2 full 8fps clip64 H.264 single-stream video-Lance shard v2"
CATALOG_FORMAT = "LeVJEPA Blob Lance catalog v1"
DATASET = "ssv2_full_h264_8fps"
OUTPUT_NAME = "video_lance_fps8_clip64_crf18_gop4_b0"
FULL_TRAIN = 168_913
ROWS_PER_SOURCE_SHARD = 500
SOURCE_SEMANTIC_FPS = 16
SOURCE_TEMPORAL_STRIDE = 2
TARGET_FPS = 8
TEMPORAL_PHASES = 1
PHASE_FPS = Fraction(TARGET_FPS, TEMPORAL_PHASES)
PHYSICAL_BLOB_FRAMES = 64
MINIMUM_PHASE_FRAMES = PHYSICAL_BLOB_FRAMES
SHORT_EDGE = 384
CRF = 18
GOP = 4
BFRAMES = 0
PRESET = "medium"
MIB = 1 << 20
GIB = 1 << 30
PACK_FILE_BYTES = 512 * MIB
DEDICATED_BLOB_BYTES = 8 * MIB

LANCE_FIELDS = (
    "selection_index",
    "source_selection_index",
    "temporal_phase",
    "video_id",
    "label",
    "video_blob",
)

RETAINED_FIELDS = (
    "dataset",
    "selection_index",
    "source_split",
    "source_shard",
    "row_index",
    "video_id",
    "label",
    "source_member",
    "video_sha256",
    "video_bytes",
    "start_seconds",
    "step_seconds",
    "source_fps",
    "decoded_frames",
    "duration_seconds",
    "logical_frames",
    "height",
    "width",
    "codec",
    "shard",
    "source_selection_index",
    "temporal_phase",
    "source_phase_offset_seconds",
    "source_video_sha256",
    "source_video_bytes",
    "source_codec",
    "source_average_fps",
    "source_decoded_frames",
    "source_duration_seconds",
    "source_logical_frames_8fps",
    "source_phase_frames",
    "source_chunk_index",
    "source_chunk_start_frame",
    "source_chunk_start_seconds",
    "source_video_chunk_count",
    "source_chunk_natural_frames",
    "padding_frames",
    "encoded_frames",
)


@dataclass(frozen=True)
class SourceVideo:
    selection_index: int
    video_id: str
    label: int
    path: Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=Path("../ssv2"),
    )
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--index", type=int, required=True)
    parser.add_argument(
        "--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 8))
    )
    parser.add_argument("--reserve-gib", type=float, default=512.0)
    parser.add_argument("--scratch-parent", type=Path)
    # These two options make a one-video local smoke possible.  Production
    # wrappers intentionally use the immutable defaults above.
    parser.add_argument("--expected-source-videos", type=int, default=FULL_TRAIN)
    parser.add_argument("--rows-per-source-shard", type=int, default=ROWS_PER_SOURCE_SHARD)
    args = parser.parse_args()
    if (
        args.index < 0
        or args.workers < 1
        or args.reserve_gib < 0
        or args.expected_source_videos < 1
        or args.rows_per_source_shard < 1
    ):
        parser.error("index/reserve must be non-negative and counts/workers positive")
    return args


def canonical_json(payload: Any) -> bytes:
    return (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")


def atomic_bytes(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    temporary.write_bytes(payload)
    os.replace(temporary, path)


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * MIB), b""):
            digest.update(chunk)
    return digest.hexdigest()


def filesystem_bytes(path: Path) -> int:
    return sum(item.stat().st_size for item in path.rglob("*") if item.is_file())


def target_shape(width: int, height: int) -> tuple[int, int]:
    if width < 1 or height < 1:
        raise ValueError(f"invalid source dimensions {width}x{height}")
    if height <= width:
        output_height = SHORT_EDGE
        output_width = round(width * SHORT_EDGE / height)
    else:
        output_width = SHORT_EDGE
        output_height = round(height * SHORT_EDGE / width)
    output_width -= output_width % 2
    output_height -= output_height % 2
    if min(output_width, output_height) != SHORT_EDGE:
        raise RuntimeError(f"resize geometry lost short edge: {output_width}x{output_height}")
    return output_width, output_height


def load_source_chunk(
    root: Path,
    index: int,
    expected_source_videos: int,
    rows_per_source_shard: int,
) -> tuple[Path, str, list[SourceVideo]]:
    manifest_path = root / "full" / "manifests" / "train.tsv"
    video_root = root / "full" / "raw_videos"
    if not manifest_path.is_file() or not video_root.is_dir():
        raise FileNotFoundError(
            f"full SSv2 extraction is incomplete: {manifest_path}, {video_root}"
        )
    start = index * rows_per_source_shard
    stop = min(start + rows_per_source_shard, expected_source_videos)
    if start >= expected_source_videos:
        total_shards = math.ceil(expected_source_videos / rows_per_source_shard)
        raise SystemExit(f"index {index} is outside [0, {total_shards})")

    selected: list[SourceVideo] = []
    observed = 0
    required = {"selection_index", "id", "class_index"}
    with manifest_path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            raise RuntimeError(f"unexpected SSv2 train manifest columns: {reader.fieldnames}")
        for observed, row in enumerate(reader, start=1):
            source_index = observed - 1
            if int(row["selection_index"]) != source_index:
                raise RuntimeError(f"non-contiguous source selection index {source_index}")
            if start <= source_index < stop:
                video_id = str(row["id"])
                path = video_root / f"{video_id}.webm"
                if not path.is_file() or path.stat().st_size <= 0:
                    raise RuntimeError(f"missing or empty SSv2 source video: {path}")
                selected.append(
                    SourceVideo(
                        selection_index=source_index,
                        video_id=video_id,
                        label=int(row["class_index"]),
                        path=path,
                    )
                )
    if observed != expected_source_videos:
        raise RuntimeError(
            f"SSv2 source manifest rows changed: {observed} != {expected_source_videos}"
        )
    if len(selected) != stop - start:
        raise RuntimeError(f"source chunk is incomplete: {len(selected)} != {stop - start}")
    return manifest_path, sha256_file(manifest_path), selected


def encode_h264(frames: list[Any], width: int, height: int) -> bytes:
    """Encode RGB ndarray frames into an independently seekable MP4."""

    import av

    if len(frames) < MINIMUM_PHASE_FRAMES:
        raise RuntimeError(f"phase was not padded before encode: {len(frames)}")
    output = io.BytesIO()
    parameters = (
        f"keyint={GOP}:min-keyint={GOP}:scenecut=0:open-gop=0:bframes={BFRAMES}"
    )
    with av.open(output, mode="w", format="mp4") as container:
        stream = container.add_stream(
            "libx264",
            rate=PHASE_FPS,
            options={
                "crf": str(CRF),
                "preset": PRESET,
                "x264-params": parameters,
            },
        )
        stream.width = width
        stream.height = height
        stream.pix_fmt = "yuv420p"
        stream.codec_context.gop_size = GOP
        stream.codec_context.thread_count = 1
        for frame_index, rgb in enumerate(frames):
            encoded_frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
            encoded_frame.pts = frame_index
            encoded_frame.time_base = Fraction(TEMPORAL_PHASES, TARGET_FPS)
            for packet in stream.encode(encoded_frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    payload = output.getvalue()
    if not payload:
        raise RuntimeError("libx264 produced an empty MP4")
    return payload


def audit_h264_payload(
    payload: bytes,
    expected_frames: int,
    expected_width: int,
    expected_height: int,
) -> dict[str, Any]:
    """Fully decode and validate one encoded phase payload."""

    import av

    decoded = 0
    keyframes: list[int] = []
    b_pictures = 0
    frame_indexes: list[int] = []
    with av.open(io.BytesIO(payload), mode="r") as container:
        if not container.streams.video:
            raise RuntimeError("encoded phase has no video stream")
        stream = container.streams.video[0]
        stream.thread_count = 1
        codec = str(stream.codec_context.name or "")
        rate = stream.average_rate or stream.base_rate
        if rate is None:
            raise RuntimeError("encoded phase has no frame rate")
        rate_fraction = Fraction(rate)
        time_base = Fraction(stream.time_base)
        pixel_format = str(stream.codec_context.pix_fmt or "")
        for frame in container.decode(stream):
            if frame.width != expected_width or frame.height != expected_height:
                raise RuntimeError(
                    f"encoded dimensions changed: {frame.width}x{frame.height} != "
                    f"{expected_width}x{expected_height}"
                )
            if frame.pts is None:
                raise RuntimeError("encoded frame has no timestamp")
            frame_index = round(float(frame.pts * time_base * rate_fraction))
            frame_indexes.append(frame_index)
            if frame.key_frame:
                keyframes.append(decoded)
            if int(frame.pict_type) == 3:
                b_pictures += 1
            decoded += 1
    gaps = [right - left for left, right in zip(keyframes, keyframes[1:])]
    if codec != "h264":
        raise RuntimeError(f"encoded codec is {codec}, not h264")
    if rate_fraction != PHASE_FPS:
        raise RuntimeError(f"encoded frame rate changed: {rate_fraction} != {PHASE_FPS}")
    if decoded != expected_frames or frame_indexes != list(range(expected_frames)):
        raise RuntimeError(
            f"encoded timeline mismatch: decoded={decoded}, indexes={frame_indexes[:8]}..."
        )
    if not keyframes or keyframes[0] != 0 or (gaps and max(gaps) > GOP):
        raise RuntimeError(f"invalid keyframe geometry: {keyframes[:16]}")
    if b_pictures:
        raise RuntimeError(f"no-B-frame encode contains {b_pictures} B pictures")
    if pixel_format != "yuv420p":
        raise RuntimeError(f"encoded pixel format changed: {pixel_format}")
    return {
        "codec": codec,
        "decoded_frames": decoded,
        "keyframes": keyframes,
        "b_pictures": b_pictures,
        "frame_rate": str(rate_fraction),
        "pixel_format": pixel_format,
    }


def _resample_source(item: SourceVideo) -> tuple[list[Any], dict[str, Any]]:
    """Decode through EOF and return resized nearest-neighbor 8-fps frames."""

    import av

    logical_frames: list[Any] = []
    raw_frames = 0
    first_seconds: float | None = None
    last_seconds: float | None = None
    next_target = 0
    dimensions: tuple[int, int] | None = None
    source_codec = ""
    with av.open(str(item.path), mode="r") as container:
        if not container.streams.video:
            raise RuntimeError(f"source has no video stream: {item.path}")
        stream = container.streams.video[0]
        stream.thread_count = 1
        rate = stream.average_rate or stream.base_rate or stream.guessed_rate
        if rate is None or not math.isfinite(float(rate)) or float(rate) <= 0:
            raise RuntimeError(f"source has no positive frame rate: {item.path}")
        source_fps = float(rate)
        half_native = 0.5 / source_fps
        source_codec = str(stream.codec_context.name or "unknown")
        for raw_index, frame in enumerate(container.decode(stream)):
            raw_frames = raw_index + 1
            if frame.pts is None:
                seconds = raw_index / source_fps
            else:
                seconds = float(frame.pts * stream.time_base)
            if not math.isfinite(seconds):
                raise RuntimeError(f"source has non-finite timestamp: {item.path}")
            if first_seconds is None:
                first_seconds = seconds
            if last_seconds is not None and seconds + 1e-9 < last_seconds:
                raise RuntimeError(f"source timestamps move backwards: {item.path}")
            last_seconds = seconds
            if dimensions is None:
                dimensions = target_shape(frame.width, frame.height)
            target_limit = seconds + half_native
            resized = None
            while first_seconds + next_target / TARGET_FPS <= target_limit + 1e-12:
                if resized is None:
                    width, height = dimensions
                    resized = frame.reformat(
                        width=width,
                        height=height,
                        format="rgb24",
                        interpolation="BILINEAR",
                    ).to_ndarray()
                logical_frames.append(resized)
                next_target += 1
    if (
        raw_frames < 1
        or not logical_frames
        or first_seconds is None
        or last_seconds is None
        or dimensions is None
    ):
        raise RuntimeError(f"source decoded no usable frames: {item.path}")
    duration = max(1.0 / source_fps, last_seconds - first_seconds + 1.0 / source_fps)
    return logical_frames, {
        "source_codec": source_codec,
        "source_average_fps": source_fps,
        "source_decoded_frames": raw_frames,
        "source_duration_seconds": duration,
        "source_logical_frames_8fps": len(logical_frames),
        "width": dimensions[0],
        "height": dimensions[1],
    }


def process_source(item: SourceVideo, shard_index: int) -> list[dict[str, Any]]:
    """Return consecutive fixed-64-frame records for one source video."""

    source_bytes = item.path.stat().st_size
    source_sha256 = sha256_file(item.path)
    logical_frames, source = _resample_source(item)
    output: list[dict[str, Any]] = []
    for phase in range(TEMPORAL_PHASES):
        phase_frames = list(logical_frames[phase::TEMPORAL_PHASES])
        source_phase_frames = len(phase_frames)
        if not phase_frames:
            raise RuntimeError("8-fps resampling produced an empty stored stream")
        chunk_count = math.ceil(source_phase_frames / PHYSICAL_BLOB_FRAMES)
        for chunk_index in range(chunk_count):
            chunk_start = chunk_index * PHYSICAL_BLOB_FRAMES
            natural = list(
                phase_frames[chunk_start : chunk_start + PHYSICAL_BLOB_FRAMES]
            )
            natural_frames = len(natural)
            padded = list(natural)
            while len(padded) < PHYSICAL_BLOB_FRAMES:
                padded.append(padded[-1])
            payload = encode_h264(
                padded, int(source["width"]), int(source["height"])
            )
            encoded_frames = len(padded)
            # A stable, collision-free source/chunk identity. It need not be
            # globally contiguous because catalog shard offsets define the row
            # positions used by the loader.
            selection_index = (item.selection_index << 32) | chunk_index
            output.append(
                {
                    "dataset": DATASET,
                    "selection_index": selection_index,
                    "source_split": "train",
                    "source_shard": f"train-{shard_index:04d}",
                    "video_id": f"{item.video_id}-c{chunk_index:04d}-p{phase}",
                    "label": item.label,
                    "source_member": item.path.name,
                    "video_sha256": sha256_bytes(payload),
                    "video_bytes": len(payload),
                    "start_seconds": 0.0,
                    "step_seconds": float(Fraction(TEMPORAL_PHASES, TARGET_FPS)),
                    "source_fps": float(PHASE_FPS),
                    "decoded_frames": encoded_frames,
                    "duration_seconds": encoded_frames / float(PHASE_FPS),
                    "logical_frames": encoded_frames,
                    "height": int(source["height"]),
                    "width": int(source["width"]),
                    "codec": "h264",
                    "source_selection_index": item.selection_index,
                    "temporal_phase": phase,
                    "source_phase_offset_seconds": phase / TARGET_FPS,
                    "source_video_sha256": source_sha256,
                    "source_video_bytes": source_bytes,
                    "source_codec": source["source_codec"],
                    "source_average_fps": source["source_average_fps"],
                    "source_decoded_frames": source["source_decoded_frames"],
                    "source_duration_seconds": source["source_duration_seconds"],
                    "source_logical_frames_8fps": source[
                        "source_logical_frames_8fps"
                    ],
                    "source_phase_frames": source_phase_frames,
                    "source_chunk_index": chunk_index,
                    "source_chunk_start_frame": chunk_start,
                    "source_chunk_start_seconds": chunk_start / float(PHASE_FPS),
                    "source_video_chunk_count": chunk_count,
                    "source_chunk_natural_frames": natural_frames,
                    "padding_frames": encoded_frames - natural_frames,
                    "encoded_frames": encoded_frames,
                    "payload": payload,
                }
            )
    return output


def _process_task(task: tuple[SourceVideo, int]) -> list[dict[str, Any]]:
    return process_source(*task)


def lance_schema(format_name: str = FORMAT):
    import lance
    import pyarrow as pa

    return pa.schema(
        [
            pa.field("selection_index", pa.int64(), nullable=False),
            pa.field("source_selection_index", pa.int32(), nullable=False),
            pa.field("temporal_phase", pa.int8(), nullable=False),
            pa.field("video_id", pa.string(), nullable=False),
            pa.field("label", pa.int16(), nullable=False),
            lance.blob_field(
                "video_blob",
                nullable=False,
                inline_size_threshold=0,
                dedicated_size_threshold=DEDICATED_BLOB_BYTES,
                pack_file_size_threshold=PACK_FILE_BYTES,
            ),
        ],
        metadata={b"format": format_name.encode("utf-8")},
    )


def write_and_audit_shard(
    path: Path, records: list[dict[str, Any]], *, format_name: str = FORMAT
) -> dict[str, Any]:
    import lance
    import pyarrow as pa

    schema = lance_schema(format_name)
    table = pa.Table.from_arrays(
        [
            pa.array([row["selection_index"] for row in records], type=pa.int64()),
            pa.array(
                [row["source_selection_index"] for row in records], type=pa.int32()
            ),
            pa.array([row["temporal_phase"] for row in records], type=pa.int8()),
            pa.array([row["video_id"] for row in records], type=pa.string()),
            pa.array([row["label"] for row in records], type=pa.int16()),
            lance.blob_array([row["payload"] for row in records]),
        ],
        schema=schema,
    )
    lance.write_dataset(
        table,
        str(path),
        schema=schema,
        mode="create",
        data_storage_version="2.2",
        max_rows_per_group=1024,
        max_rows_per_file=1 << 20,
        blob_pack_file_size_threshold=PACK_FILE_BYTES,
    )
    dataset = lance.dataset(str(path))
    if dataset.schema.names != list(LANCE_FIELDS) or dataset.count_rows() != len(records):
        raise RuntimeError(f"Lance schema/row audit failed: {path}")
    metadata = dataset.to_table(columns=list(LANCE_FIELDS[:-1])).to_pylist()
    for row_index, (record, observed) in enumerate(zip(records, metadata)):
        for name in LANCE_FIELDS[:-1]:
            if observed[name] != record[name]:
                raise RuntimeError(
                    f"Lance metadata mismatch row={row_index} field={name}: "
                    f"{observed[name]!r} != {record[name]!r}"
                )

    verified_bytes = 0
    sample_audits: list[dict[str, Any]] = []
    batch_size = 32
    for start in range(0, len(records), batch_size):
        indexes = list(range(start, min(start + batch_size, len(records))))
        handles = dataset.take_blobs("video_blob", indices=indexes)
        for local_index, handle in zip(indexes, handles):
            if handle is None:
                raise RuntimeError(f"null Lance blob at row {local_index}")
            digest = hashlib.sha256()
            payload = bytearray()
            try:
                while chunk := handle.read(8 * MIB):
                    digest.update(chunk)
                    payload.extend(chunk)
            finally:
                handle.close()
            record = records[local_index]
            if (
                len(payload) != int(record["video_bytes"])
                or digest.hexdigest() != record["video_sha256"]
            ):
                raise RuntimeError(f"Lance blob byte/hash mismatch at row {local_index}")
            decoded = audit_h264_payload(
                bytes(payload),
                int(record["encoded_frames"]),
                int(record["width"]),
                int(record["height"]),
            )
            if local_index in {0, len(records) - 1}:
                sample_audits.append({"row_index": local_index, **decoded})
            verified_bytes += len(payload)
    return {
        "rows": len(records),
        "payload_bytes": sum(int(row["video_bytes"]) for row in records),
        "blob_sha256_verified_rows": len(records),
        "blob_sha256_verified_bytes": verified_bytes,
        "blob_decoded_rows": len(records),
        "lance_filesystem_bytes": filesystem_bytes(path),
        "boundary_decode_audits": sample_audits,
    }


def retained_tsv_bytes(records: list[dict[str, Any]]) -> bytes:
    output = io.StringIO(newline="")
    writer = csv.DictWriter(
        output, fieldnames=RETAINED_FIELDS, delimiter="\t", lineterminator="\n"
    )
    writer.writeheader()
    writer.writerows({field: row[field] for field in RETAINED_FIELDS} for row in records)
    return output.getvalue().encode("utf-8")


def production_parameters() -> dict[str, Any]:
    return {
        "source_semantic_fps": SOURCE_SEMANTIC_FPS,
        "source_target_fps": TARGET_FPS,
        "temporal_phases": TEMPORAL_PHASES,
        "source_temporal_stride": SOURCE_TEMPORAL_STRIDE,
        "training_temporal_stride": 1,
        "source_phase_offsets_seconds": [
            phase / TARGET_FPS for phase in range(TEMPORAL_PHASES)
        ],
        "target_fps": float(PHASE_FPS),
        "physical_blob_frames": PHYSICAL_BLOB_FRAMES,
        "physical_blob_seconds": PHYSICAL_BLOB_FRAMES / float(PHASE_FPS),
        "source_chunking": "consecutive non-overlapping 64-frame chunks",
        "minimum_encoded_phase_frames": MINIMUM_PHASE_FRAMES,
        "short_clip_padding": "repeat final available phase frame",
        "resize_short_edge": SHORT_EDGE,
        "container": "mp4",
        "codec": "libx264",
        "crf": CRF,
        "preset": PRESET,
        "gop": GOP,
        "bframes": BFRAMES,
        "closed_gop": True,
        "scenecut": False,
        "pixel_format": "yuv420p",
        "blob_data_storage_version": "2.2",
        "inline_size_threshold": 0,
        "dedicated_size_threshold": DEDICATED_BLOB_BYTES,
        "pack_file_size_threshold": PACK_FILE_BYTES,
    }


def verify_completed_state(
    state_path: Path,
    output_root: Path,
    index: int,
    manifest_sha256: str,
) -> None:
    import lance

    state = json.loads(state_path.read_text(encoding="utf-8"))
    if (
        state.get("format") != FORMAT
        or state.get("status") != "complete"
        or state.get("dataset") != DATASET
        or int(state.get("shard_index", -1)) != index
        or state.get("parameters") != production_parameters()
        or state.get("source", {}).get("train_manifest_sha256") != manifest_sha256
    ):
        raise RuntimeError(f"invalid completed state: {state_path}")
    output = state["output"]
    shard_path = output_root / output["shard"]
    retained_path = output_root / output["retained_tsv"]
    if (
        not shard_path.is_dir()
        or lance.dataset(str(shard_path)).count_rows() != int(output["rows"])
        or sha256_file(retained_path) != output["retained_tsv_sha256"]
    ):
        raise RuntimeError(f"completed state outputs changed: {state_path}")


def main() -> None:
    args = parse_args()
    started = time.monotonic()
    root = args.root.resolve()
    output_root = (
        args.output_root.resolve()
        if args.output_root
        else root / "full" / OUTPUT_NAME
    )
    if output_root == root or not output_root.is_relative_to(root):
        raise RuntimeError(f"output must remain below SSv2 root: {output_root}")
    output_root.mkdir(parents=True, exist_ok=True)
    manifest_path, manifest_sha256, sources = load_source_chunk(
        root,
        args.index,
        args.expected_source_videos,
        args.rows_per_source_shard,
    )
    shard_relative = Path("shards") / f"{args.index:04d}.lance"
    retained_relative = Path("shard_manifests") / f"{args.index:04d}.tsv"
    state_relative = Path("state") / f"{args.index:04d}.json"
    shard_path = output_root / shard_relative
    retained_path = output_root / retained_relative
    state_path = output_root / state_relative
    if state_path.exists():
        verify_completed_state(
            state_path, output_root, args.index, manifest_sha256
        )
        print(f"already complete: {state_path}", flush=True)
        return
    if shard_path.exists():
        raise RuntimeError(f"orphan shard requires inspection before retry: {shard_path}")
    free = shutil.disk_usage(root).free
    if free < int(args.reserve_gib * GIB) + 4 * GIB:
        raise SystemExit(
            f"capacity gate: free={free}, reserve={int(args.reserve_gib * GIB)}, "
            f"margin={4 * GIB}"
        )

    scratch_parent = args.scratch_parent
    if scratch_parent is None and os.environ.get("SLURM_TMPDIR"):
        scratch_parent = Path(os.environ["SLURM_TMPDIR"])
    if scratch_parent is not None:
        scratch_parent.mkdir(parents=True, exist_ok=True)
    scratch = Path(
        tempfile.mkdtemp(
            prefix=f"ssv2-video-lance-{args.index:04d}-",
            dir=str(scratch_parent) if scratch_parent else None,
        )
    )
    temporary_shard = shard_path.parent / (
        f".{shard_path.name}.building-"
        f"{os.environ.get('SLURM_JOB_ID', os.getpid())}-{os.getpid()}"
    )
    try:
        tasks = [(source, args.index) for source in sources]
        worker_count = min(args.workers, len(tasks))
        if worker_count == 1:
            nested_records = [_process_task(task) for task in tasks]
        else:
            context = mp.get_context("spawn")
            with context.Pool(worker_count) as pool:
                nested_records = list(pool.imap(_process_task, tasks, chunksize=1))
        records = [record for source_rows in nested_records for record in source_rows]
        records.sort(
            key=lambda row: (
                int(row["source_selection_index"]),
                int(row["temporal_phase"]),
                int(row["source_chunk_index"]),
            )
        )
        if len(records) < len(sources) * TEMPORAL_PHASES:
            raise RuntimeError("encoded fewer than one row per source video")
        shard_path.parent.mkdir(parents=True, exist_ok=True)
        audit = write_and_audit_shard(temporary_shard, records)
        os.replace(temporary_shard, shard_path)
        for row_index, row in enumerate(records):
            row["row_index"] = row_index
            row["shard"] = str(shard_relative)
        retained_payload = retained_tsv_bytes(records)
        atomic_bytes(retained_path, retained_payload)
        source_video_bytes = sum(
            int(pair[0]["source_video_bytes"]) for pair in nested_records
        )
        state = {
            "format": FORMAT,
            "catalog_format": CATALOG_FORMAT,
            "status": "complete",
            "dataset": DATASET,
            "shard_index": args.index,
            "source": {
                "kind": "ssv2_full_extracted_train_files",
                "train_manifest": str(manifest_path.resolve()),
                "train_manifest_sha256": manifest_sha256,
                "video_root": str((root / "full" / "raw_videos").resolve()),
                "first_selection_index": sources[0].selection_index,
                "last_selection_index": sources[-1].selection_index,
                "source_videos": len(sources),
                "source_video_bytes": source_video_bytes,
            },
            "parameters": production_parameters(),
            "output": {
                "shard": str(shard_relative),
                "retained_tsv": str(retained_relative),
                "retained_tsv_sha256": sha256_bytes(retained_payload),
                **audit,
            },
            "elapsed_seconds": time.monotonic() - started,
            "completed_at_unix": time.time(),
        }
        atomic_bytes(state_path, canonical_json(state))
        summary = {
            "status": state["status"],
            "shard_index": args.index,
            "source_videos": len(sources),
            "rows": audit["rows"],
            "payload_bytes": audit["payload_bytes"],
            "elapsed_seconds": state["elapsed_seconds"],
        }
        print(json.dumps(summary, indent=2), flush=True)
    finally:
        if temporary_shard.exists():
            shutil.rmtree(temporary_shard)
        shutil.rmtree(scratch)


if __name__ == "__main__":
    main()
