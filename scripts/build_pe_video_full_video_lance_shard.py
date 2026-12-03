#!/usr/bin/env python3
"""Build one full PE-Video TAR as fixed-64-frame 8-fps H.264 Lance rows.

Every official source video is sampled directly at 8 fps and resized to short
edge 384.  The resulting single MP4 is phase 0 of a semantic 16-fps timeline
with source stride 2, so training reads it with stride 1.  The MP4 is libx264
CRF-18, closed-GOP-4, and contains no B-frames. The resampled timeline is
divided into consecutive 64-frame rows, padding only the final row. One Slurm
task owns one official TAR and atomically publishes one resumable part.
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
import tarfile
import tempfile
import time
from typing import Any, BinaryIO


SOURCE_MANIFEST_FORMAT = "LeVJEPA PE Video full train+extended shard manifest v1"
PART_FORMAT = "LeVJEPA PE Video full 8fps clip64 H264 Lance part v2"
CATALOG_FORMAT = "LeVJEPA Blob Lance catalog v1"
OUTPUT_NAME = "video_lance_fps8_clip64_crf18_gop4_b0"
EXPECTED_SOURCE_SHARDS = 1_968
EXPECTED_SOURCE_VIDEOS = 983_812
ROWS_PER_SOURCE_SHARD = 500
SOURCE_SEMANTIC_FPS = 16
SOURCE_TEMPORAL_STRIDE = 2
TARGET_FPS = 8
TEMPORAL_PHASES = 1
STORED_FPS = Fraction(TARGET_FPS, TEMPORAL_PHASES)
MIN_SOURCE_FRAMES = 16
PHYSICAL_BLOB_FRAMES = 64
RESIZE_SHORT_EDGE = 384
CRF = 18
GOP = 4
BFRAMES = 0
PRESET = "medium"
PIXEL_FORMAT = "yuv420p"
MIB = 1 << 20
GIB = 1 << 30
PACK_FILE_BYTES = 512 * MIB
DEDICATED_BLOB_BYTES = 8 * MIB

SCHEMA_NAMES = (
    "episode_idx",
    "source_episode_idx",
    "temporal_phase",
    "video_id",
    "video_blob",
)
RETAINED_FIELDS = (
    "dataset",
    "selection_index",
    "source_split",
    "source_shard",
    "source_video_index",
    "source_episode_idx",
    "temporal_phase",
    "source_phase_offset_seconds",
    "row_index",
    "video_id",
    "label",
    "source_member",
    "source_video_sha256",
    "source_video_bytes",
    "video_sha256",
    "video_bytes",
    "start_seconds",
    "step_seconds",
    "source_fps",
    "source_native_fps",
    "source_target_frames",
    "source_chunk_index",
    "source_chunk_start_frame",
    "source_chunk_start_seconds",
    "source_video_chunk_count",
    "source_chunk_natural_frames",
    "padding_frames",
    "decoded_frames",
    "duration_seconds",
    "logical_frames",
    "height",
    "width",
    "codec",
    "shard",
)
REJECT_FIELDS = (
    "dataset",
    "source_split",
    "source_shard",
    "source_video_index",
    "source_episode_idx",
    "video_id",
    "source_member",
    "source_video_sha256",
    "source_video_bytes",
    "error",
)


@dataclass(frozen=True)
class RawVideo:
    path: Path
    video_id: str
    source_video_index: int
    source_episode_idx: int
    source_sha256: str
    source_bytes: int


class HashingReader:
    """Non-owning reader that hashes every byte consumed from a TAR."""

    def __init__(self, handle: BinaryIO) -> None:
        self.handle = handle
        self.digest = hashlib.sha256()
        self.bytes_read = 0

    def read(self, size: int = -1) -> bytes:
        payload = self.handle.read(size)
        self.digest.update(payload)
        self.bytes_read += len(payload)
        return payload

    def tell(self) -> int:
        return self.handle.tell()

    def seekable(self) -> bool:
        return False

    def readable(self) -> bool:
        return True

    def writable(self) -> bool:
        return False

    def __getattr__(self, name: str):
        return getattr(self.handle, name)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--index", type=int, required=True)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument(
        "--expected-source-shards", type=int, default=EXPECTED_SOURCE_SHARDS
    )
    parser.add_argument(
        "--rows-per-source-shard", type=int, default=ROWS_PER_SOURCE_SHARD
    )
    parser.add_argument(
        "--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 8))
    )
    parser.add_argument("--decode-threads", type=int, default=2)
    parser.add_argument("--encode-threads", type=int, default=1)
    parser.add_argument("--scratch-parent", type=Path)
    parser.add_argument("--reserve-gib", type=float, default=2_048.0)
    args = parser.parse_args()
    if args.expected_source_shards < 1 or args.rows_per_source_shard < 1:
        parser.error("source shard counts must be positive")
    if not 0 <= args.index < args.expected_source_shards:
        parser.error(f"index must be in [0, {args.expected_source_shards})")
    if min(args.workers, args.decode_threads, args.encode_threads) < 1:
        parser.error("workers and codec thread counts must be positive")
    if args.reserve_gib < 0:
        parser.error("reserve-gib must be non-negative")
    return args


def canonical_json(payload: Any) -> bytes:
    return (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * MIB), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def filesystem_bytes(path: Path) -> int:
    return sum(item.stat().st_size for item in path.rglob("*") if item.is_file())


def write_tsv(path: Path, fields: tuple[str, ...], rows: list[dict[str, Any]]) -> str:
    with path.open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows({field: row[field] for field in fields} for row in rows)
    return sha256_file(path)


def hash_and_copy(source: BinaryIO, destination: Path) -> tuple[str, int]:
    digest = hashlib.sha256()
    size = 0
    with destination.open("xb") as output:
        while chunk := source.read(8 * MIB):
            output.write(chunk)
            digest.update(chunk)
            size += len(chunk)
    return digest.hexdigest(), size


def target_shape(width: int, height: int) -> tuple[int, int]:
    if width < 1 or height < 1:
        raise RuntimeError(f"invalid source dimensions {width}x{height}")
    if height <= width:
        output_height = RESIZE_SHORT_EDGE
        output_width = round(width * RESIZE_SHORT_EDGE / height)
    else:
        output_width = RESIZE_SHORT_EDGE
        output_height = round(height * RESIZE_SHORT_EDGE / width)
    output_width -= output_width % 2
    output_height -= output_height % 2
    return output_width, output_height


def blob_schema():
    import lance
    import pyarrow as pa

    return pa.schema(
        [
            pa.field("episode_idx", pa.int32(), nullable=False),
            pa.field("source_episode_idx", pa.int32(), nullable=False),
            pa.field("temporal_phase", pa.int8(), nullable=False),
            pa.field("video_id", pa.string(), nullable=False),
            lance.blob_field(
                "video_blob",
                nullable=False,
                inline_size_threshold=0,
                dedicated_size_threshold=DEDICATED_BLOB_BYTES,
                pack_file_size_threshold=PACK_FILE_BYTES,
            ),
        ],
        metadata={b"format": PART_FORMAT.encode("utf-8")},
    )


def load_source_manifest(
    root: Path, expected_source_shards: int
) -> tuple[Path, dict[str, Any], str]:
    path = root / "full" / "manifests" / "shards.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    if (
        payload.get("format") != SOURCE_MANIFEST_FORMAT
        or int(payload.get("shards", -1)) != expected_source_shards
        or len(payload.get("files", [])) != expected_source_shards
        or payload.get("splits") != ["train", "extended"]
        or payload.get("excluded_splits") != ["test"]
    ):
        raise RuntimeError(f"unexpected full PE-Video manifest: {path}")
    for index, row in enumerate(payload["files"]):
        if int(row.get("selection_index", -1)) != index:
            raise RuntimeError(f"non-contiguous manifest selection index at {index}")
    return path, payload, sha256_file(path)


def extract_source_tar(
    root: Path,
    manifest_row: dict[str, Any],
    selection_index: int,
    scratch: Path,
    rows_per_source_shard: int,
) -> tuple[list[RawVideo], dict[str, Any]]:
    archive = root / "full" / "raw" / str(manifest_row["repo_path"])
    expected_bytes = int(manifest_row["bytes"])
    if not archive.is_file() or archive.stat().st_size != expected_bytes:
        raise RuntimeError(f"missing or size-mismatched PE-Video TAR: {archive}")

    videos: dict[str, tuple[Path, str, int]] = {}
    annotations: dict[str, dict[str, Any]] = {}
    order: list[str] = []
    seen: set[str] = set()
    with archive.open("rb") as raw:
        hashed = HashingReader(raw)
        with tarfile.open(fileobj=hashed, mode="r|") as bundle:
            for member in bundle:
                if not member.isfile():
                    continue
                member_path = Path(member.name)
                if member_path.name != member.name or member_path.stem in {"", "."}:
                    raise RuntimeError(f"unsafe PE-Video TAR member: {member.name}")
                video_id = member_path.stem
                if video_id not in seen:
                    seen.add(video_id)
                    order.append(video_id)
                source = bundle.extractfile(member)
                if source is None:
                    raise RuntimeError(f"cannot read PE-Video TAR member: {member.name}")
                if member_path.suffix == ".json":
                    with source:
                        annotation = json.loads(source.read())
                    if str(annotation.get("video_id")) != video_id:
                        raise RuntimeError(f"PE-Video JSON/video ID mismatch: {member.name}")
                    if video_id in annotations:
                        raise RuntimeError(f"duplicate PE-Video JSON ID: {video_id}")
                    annotations[video_id] = annotation
                elif member_path.suffix == ".mp4":
                    if video_id in videos:
                        raise RuntimeError(f"duplicate PE-Video MP4 ID: {video_id}")
                    destination = scratch / f"{video_id}.mp4"
                    with source:
                        digest, size = hash_and_copy(source, destination)
                    if size != int(member.size):
                        raise RuntimeError(f"PE-Video member size mismatch: {member.name}")
                    videos[video_id] = (destination, digest, size)
                else:
                    source.close()
                    raise RuntimeError(f"unexpected PE-Video TAR member: {member.name}")
        while hashed.read(8 * MIB):
            pass
    archive_digest = hashed.digest.hexdigest()
    if hashed.bytes_read != expected_bytes or archive_digest != manifest_row["sha256"]:
        raise RuntimeError(
            f"PE-Video TAR verification failed: bytes={hashed.bytes_read}, "
            f"sha256={archive_digest}, path={archive}"
        )
    if set(videos) != set(annotations) or not 1 <= len(videos) <= rows_per_source_shard:
        raise RuntimeError(
            f"PE-Video paired sample mismatch: videos={len(videos)} "
            f"json={len(annotations)}"
        )
    ordered_ids = [video_id for video_id in order if video_id in videos]
    if len(ordered_ids) != len(videos) or len(set(ordered_ids)) != len(videos):
        raise RuntimeError("PE-Video TAR order is not a unique paired-video order")

    items = []
    for within_shard, video_id in enumerate(ordered_ids):
        path, digest, size = videos[video_id]
        items.append(
            RawVideo(
                path=path,
                video_id=video_id,
                source_video_index=within_shard,
                source_episode_idx=selection_index * rows_per_source_shard + within_shard,
                source_sha256=digest,
                source_bytes=size,
            )
        )
    return items, {
        "kind": "pe_video_official_webdataset_tar",
        "path": str(archive.resolve()),
        "repo_path": str(manifest_row["repo_path"]),
        "split": str(manifest_row["split"]),
        "shard_index": int(manifest_row["shard_index"]),
        "selection_index": selection_index,
        "bytes": hashed.bytes_read,
        "sha256": archive_digest,
        "paired_samples": len(items),
    }


def add_encoder(container, width: int, height: int, encode_threads: int):
    parameters = (
        f"keyint={GOP}:min-keyint={GOP}:scenecut=0:open-gop=0:bframes={BFRAMES}"
    )
    stream = container.add_stream(
        "libx264",
        rate=STORED_FPS,
        options={
            "crf": str(CRF),
            "preset": PRESET,
            "x264-params": parameters,
        },
    )
    stream.width = width
    stream.height = height
    stream.pix_fmt = PIXEL_FORMAT
    stream.codec_context.gop_size = GOP
    stream.codec_context.max_b_frames = BFRAMES
    stream.codec_context.thread_count = encode_threads
    return stream


def audit_encoded_payload(payload: bytes, expected_frames: int, width: int, height: int) -> dict:
    import av

    decoded = 0
    keyframes: list[int] = []
    bframes = 0
    timestamps: list[float] = []
    formats: set[str] = set()
    with av.open(io.BytesIO(payload), mode="r") as container:
        if len(container.streams.video) != 1:
            raise RuntimeError("encoded MP4 does not contain exactly one video stream")
        stream = container.streams.video[0]
        stream.thread_count = 1
        codec = str(stream.codec_context.name)
        rate = stream.average_rate or stream.base_rate or stream.guessed_rate
        for frame in container.decode(stream):
            if frame.width != width or frame.height != height:
                raise RuntimeError(
                    f"encoded dimensions changed: {frame.width}x{frame.height} "
                    f"!= {width}x{height}"
                )
            if frame.key_frame:
                keyframes.append(decoded)
            if int(frame.pict_type) == 3:
                bframes += 1
            if frame.pts is None:
                raise RuntimeError("encoded frame is missing PTS")
            timestamps.append(float(frame.pts * stream.time_base))
            formats.add(frame.format.name)
            decoded += 1
    expected_timestamps = [index / float(STORED_FPS) for index in range(expected_frames)]
    if codec != "h264" or decoded != expected_frames:
        raise RuntimeError(
            f"encoded payload audit failed: codec={codec}, frames={decoded}, "
            f"expected={expected_frames}"
        )
    if rate is None or not math.isclose(float(rate), float(STORED_FPS), rel_tol=1e-9):
        raise RuntimeError(f"encoded frame rate changed: {rate} != {STORED_FPS}")
    if keyframes != list(range(0, expected_frames, GOP)):
        raise RuntimeError(
            f"encoded GOP is not fixed closed GOP-{GOP}: "
            f"keyframes={keyframes[:16]} frames={expected_frames}"
        )
    if bframes:
        raise RuntimeError(f"encoded payload unexpectedly contains {bframes} B-frames")
    if formats != {PIXEL_FORMAT}:
        raise RuntimeError(f"encoded pixel format changed: {sorted(formats)}")
    if len(timestamps) != len(expected_timestamps) or any(
        not math.isclose(actual, expected, rel_tol=1e-9, abs_tol=1e-9)
        for actual, expected in zip(timestamps, expected_timestamps)
    ):
        raise RuntimeError(
            f"encoded timestamps are not contiguous blob-local {float(STORED_FPS):g}-fps PTS"
        )
    return {
        "codec": codec,
        "decoded_frames": decoded,
        "keyframes": len(keyframes),
        "maximum_keyframe_gap": max(
            (right - left for left, right in zip(keyframes, keyframes[1:])),
            default=0,
        ),
        "bframes": bframes,
        "pixel_format": PIXEL_FORMAT,
    }


def encode_chunk(
    frames: list[Any], width: int, height: int, encode_threads: int
) -> bytes:
    """Encode one already-resized, exact-length RGB chunk."""

    import av

    if len(frames) != PHYSICAL_BLOB_FRAMES:
        raise RuntimeError(
            f"physical chunk has {len(frames)} frames, expected {PHYSICAL_BLOB_FRAMES}"
        )
    output = io.BytesIO()
    with av.open(output, mode="w", format="mp4") as container:
        stream = add_encoder(container, width, height, encode_threads)
        for frame_index, rgb in enumerate(frames):
            frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
            frame.pict_type = 0
            frame.pts = frame_index
            frame.time_base = Fraction(1, TARGET_FPS)
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    payload = output.getvalue()
    if not payload:
        raise RuntimeError("libx264 produced an empty stored MP4")
    return payload


def process_video(task: dict[str, Any]) -> dict[str, Any]:
    import av

    path = Path(task["path"])
    common = {
        "video_id": str(task["video_id"]),
        "source_video_index": int(task["source_video_index"]),
        "source_episode_idx": int(task["source_episode_idx"]),
        "source_video_sha256": str(task["source_sha256"]),
        "source_video_bytes": int(task["source_bytes"]),
        "source_member": path.name,
    }
    try:
        payloads: list[bytes] = []
        natural_lengths: list[int] = []
        frame_buffer: list[Any] = []
        with av.open(str(path), mode="r") as source:
            if len(source.streams.video) != 1:
                raise RuntimeError("source does not contain exactly one video stream")
            source_stream = source.streams.video[0]
            source_stream.thread_count = int(task["decode_threads"])
            if int(task["decode_threads"]) > 1:
                source_stream.thread_type = "AUTO"
            rate = source_stream.average_rate or source_stream.base_rate or source_stream.guessed_rate
            if rate is None or not math.isfinite(float(rate)) or float(rate) <= 0:
                raise RuntimeError(f"invalid source frame rate: {rate}")
            native_fps = float(rate)
            half_native = 0.5 / native_fps
            origin = None
            width = height = None
            target_index = 0
            decoded_source_frames = 0
            for frame in source.decode(source_stream):
                decoded_source_frames += 1
                if frame.pts is None:
                    continue
                seconds = float(frame.pts * source_stream.time_base)
                if not math.isfinite(seconds):
                    raise RuntimeError("source contains a non-finite timestamp")
                if origin is None:
                    origin = seconds
                    width, height = target_shape(frame.width, frame.height)
                if seconds + half_native < origin + target_index / TARGET_FPS:
                    continue
                if width is None or height is None:
                    raise RuntimeError("internal encoder dimension initialization failure")
                resized = frame.reformat(
                    width=width,
                    height=height,
                    format="rgb24",
                    interpolation="BILINEAR",
                ).to_ndarray()
                while seconds + half_native >= origin + target_index / TARGET_FPS:
                    frame_buffer.append(resized)
                    target_index += 1
                    if len(frame_buffer) == PHYSICAL_BLOB_FRAMES:
                        payloads.append(
                            encode_chunk(
                                frame_buffer,
                                width,
                                height,
                                int(task["encode_threads"]),
                            )
                        )
                        natural_lengths.append(PHYSICAL_BLOB_FRAMES)
                        frame_buffer = []
            if origin is None or decoded_source_frames == 0:
                raise RuntimeError("source decoded no timestamped frames")
            if width is None or height is None:
                raise RuntimeError("source produced no encodable dimensions")
            if target_index < MIN_SOURCE_FRAMES:
                raise RuntimeError(f"short source: target_frames={target_index}")
            if frame_buffer:
                natural = len(frame_buffer)
                frame_buffer.extend(
                    [frame_buffer[-1]] * (PHYSICAL_BLOB_FRAMES - natural)
                )
                payloads.append(
                    encode_chunk(
                        frame_buffer,
                        width,
                        height,
                        int(task["encode_threads"]),
                    )
                )
                natural_lengths.append(natural)

        if not payloads or len(payloads) != math.ceil(
            target_index / PHYSICAL_BLOB_FRAMES
        ):
            raise RuntimeError("physical chunk count differs from target timeline")
        audits = [
            audit_encoded_payload(payload, PHYSICAL_BLOB_FRAMES, width, height)
            for payload in payloads
        ]
        records = []
        chunk_count = len(payloads)
        for chunk_index, (payload, natural_frames) in enumerate(
            zip(payloads, natural_lengths, strict=True)
        ):
            chunk_start = chunk_index * PHYSICAL_BLOB_FRAMES
            records.append(
                {
                    **common,
                    "temporal_phase": 0,
                    "source_phase_offset_seconds": 0.0,
                    "video_id": f"{common['video_id']}-c{chunk_index:04d}-p0",
                    "video_sha256": sha256_bytes(payload),
                    "video_bytes": len(payload),
                    "start_seconds": 0.0,
                    "step_seconds": TEMPORAL_PHASES / TARGET_FPS,
                    "source_fps": float(STORED_FPS),
                    "source_native_fps": native_fps,
                    "source_target_frames": target_index,
                    "source_chunk_index": chunk_index,
                    "source_chunk_start_frame": chunk_start,
                    "source_chunk_start_seconds": chunk_start / float(STORED_FPS),
                    "source_video_chunk_count": chunk_count,
                    "source_chunk_natural_frames": natural_frames,
                    "padding_frames": PHYSICAL_BLOB_FRAMES - natural_frames,
                    "decoded_frames": PHYSICAL_BLOB_FRAMES,
                    "duration_seconds": PHYSICAL_BLOB_FRAMES / float(STORED_FPS),
                    "logical_frames": PHYSICAL_BLOB_FRAMES,
                    "height": height,
                    "width": width,
                    "codec": "h264",
                }
            )
        return {
            "ok": True,
            "payloads": payloads,
            "records": records,
            "source_decoded_frames": decoded_source_frames,
            "encoded_audits": audits,
        }
    except Exception as error:
        return {
            "ok": False,
            **common,
            "error": f"{type(error).__name__}: {error}"[:4000],
        }


def write_and_audit_lance(
    path: Path,
    payloads: list[bytes],
    records: list[dict[str, Any]],
) -> dict[str, int]:
    import lance
    import pyarrow as pa

    schema = blob_schema()
    table = pa.Table.from_arrays(
        [
            pa.array(range(len(records)), type=pa.int32()),
            pa.array([row["source_episode_idx"] for row in records], type=pa.int32()),
            pa.array([row["temporal_phase"] for row in records], type=pa.int8()),
            pa.array([row["video_id"] for row in records], type=pa.string()),
            lance.blob_array(payloads),
        ],
        schema=schema,
    )
    lance.write_dataset(
        table,
        str(path),
        schema=schema,
        mode="create",
        data_storage_version="2.2",
        blob_pack_file_size_threshold=PACK_FILE_BYTES,
    )
    dataset = lance.dataset(str(path))
    if tuple(dataset.schema.names) != SCHEMA_NAMES or int(dataset.count_rows()) != len(records):
        raise RuntimeError(f"Lance schema/row audit failed: {path}")

    verified_bytes = 0
    for start in range(0, len(records), 64):
        expected = records[start : start + 64]
        handles = dataset.take_blobs(
            "video_blob", indices=list(range(start, start + len(expected)))
        )
        for offset, (row, handle) in enumerate(zip(expected, handles)):
            if handle is None:
                raise RuntimeError(f"null Lance blob at row {start + offset}")
            digest = hashlib.sha256()
            size = 0
            try:
                while chunk := handle.read(8 * MIB):
                    digest.update(chunk)
                    size += len(chunk)
            finally:
                handle.close()
            if size != int(row["video_bytes"]) or digest.hexdigest() != row["video_sha256"]:
                raise RuntimeError(f"Lance blob byte/hash mismatch at row {start + offset}")
            verified_bytes += size
    return {
        "rows": len(records),
        "blob_sha256_verified_rows": len(records),
        "blob_sha256_verified_bytes": verified_bytes,
        "lance_filesystem_bytes": filesystem_bytes(path),
    }


def validate_completed_part(
    part: Path,
    index: int,
    source_manifest_sha256: str,
) -> None:
    import lance

    state_path = part / "state.json"
    state = json.loads(state_path.read_text(encoding="utf-8"))
    if (
        state.get("format") != PART_FORMAT
        or state.get("status") != "complete"
        or int(state.get("part_index", -1)) != index
        or state.get("source_manifest_sha256") != source_manifest_sha256
        or state.get("parameters") != codec_parameters()
    ):
        raise RuntimeError(f"completed PE-Video part identity changed: {state_path}")
    shard = part / "shard.lance"
    retained = part / "retained.tsv"
    rejected = part / "rejected.tsv"
    if (
        not shard.is_dir()
        or sha256_file(retained) != state["output"]["retained_tsv_sha256"]
        or sha256_file(rejected) != state["output"]["rejected_tsv_sha256"]
    ):
        raise RuntimeError(f"completed PE-Video part files changed: {part}")
    dataset = lance.dataset(str(shard))
    if tuple(dataset.schema.names) != SCHEMA_NAMES or int(dataset.count_rows()) != int(
        state["output"]["rows"]
    ):
        raise RuntimeError(f"completed PE-Video Lance shard changed: {shard}")


def codec_parameters() -> dict[str, Any]:
    return {
        "source_semantic_fps": SOURCE_SEMANTIC_FPS,
        "source_temporal_stride": SOURCE_TEMPORAL_STRIDE,
        "training_temporal_stride": 1,
        "source_target_fps": TARGET_FPS,
        "temporal_phases": TEMPORAL_PHASES,
        "stored_fps": float(STORED_FPS),
        "source_phase_offsets_seconds": [phase / TARGET_FPS for phase in range(TEMPORAL_PHASES)],
        "physical_blob_frames": PHYSICAL_BLOB_FRAMES,
        "physical_blob_seconds": PHYSICAL_BLOB_FRAMES / float(STORED_FPS),
        "source_chunking": "consecutive non-overlapping 64-frame chunks",
        "container_time_origin_seconds": 0.0,
        "container": "mp4",
        "codec": "libx264",
        "crf": CRF,
        "preset": PRESET,
        "gop": GOP,
        "closed_gop": True,
        "scenecut": False,
        "bframes": BFRAMES,
        "pixel_format": PIXEL_FORMAT,
        "resize_short_edge": RESIZE_SHORT_EDGE,
        "minimum_source_frames": MIN_SOURCE_FRAMES,
        "blob_data_storage_version": "2.2",
        "blob_inline_size_threshold": 0,
        "blob_dedicated_size_threshold": DEDICATED_BLOB_BYTES,
        "blob_pack_file_size_threshold": PACK_FILE_BYTES,
    }


def main() -> None:
    args = parse_args()
    started = time.monotonic()
    root = args.root.resolve()
    manifest_path, manifest, manifest_sha256 = load_source_manifest(
        root, args.expected_source_shards
    )
    manifest_row = manifest["files"][args.index]
    output_root = (
        args.output_root.resolve()
        if args.output_root is not None
        else root / "full" / OUTPUT_NAME
    )
    parts_root = output_root / "parts"
    part = parts_root / f"{args.index:04d}"
    if part.exists():
        validate_completed_part(part, args.index, manifest_sha256)
        print(f"already complete: {part}", flush=True)
        return
    if shutil.disk_usage(root).free < int(args.reserve_gib * GIB) + 4 * GIB:
        raise SystemExit(
            f"capacity gate: less than {args.reserve_gib:.1f} GiB reserve plus 4 GiB margin"
        )

    scratch_parent = args.scratch_parent
    if scratch_parent is None and os.environ.get("SLURM_TMPDIR"):
        scratch_parent = Path(os.environ["SLURM_TMPDIR"])
    if scratch_parent is not None:
        scratch_parent.mkdir(parents=True, exist_ok=True)
    scratch = Path(
        tempfile.mkdtemp(
            prefix=f"pe-video-lance-{args.index:04d}-",
            dir=str(scratch_parent) if scratch_parent else None,
        )
    )
    parts_root.mkdir(parents=True, exist_ok=True)
    temporary = parts_root / (
        f".{args.index:04d}.building-{os.environ.get('SLURM_JOB_ID', os.getpid())}-{os.getpid()}"
    )
    if temporary.exists():
        raise RuntimeError(f"temporary part already exists: {temporary}")
    temporary.mkdir()
    try:
        raw_items, source_audit = extract_source_tar(
            root,
            manifest_row,
            args.index,
            scratch,
            args.rows_per_source_shard,
        )
        tasks = [
            {
                "path": str(item.path),
                "video_id": item.video_id,
                "source_video_index": item.source_video_index,
                "source_episode_idx": item.source_episode_idx,
                "source_sha256": item.source_sha256,
                "source_bytes": item.source_bytes,
                "decode_threads": args.decode_threads,
                "encode_threads": args.encode_threads,
            }
            for item in raw_items
        ]
        worker_count = min(args.workers, len(tasks))
        if worker_count == 1:
            results = [process_video(task) for task in tasks]
        else:
            with mp.get_context("spawn").Pool(worker_count) as pool:
                results = list(pool.imap(process_video, tasks, chunksize=1))
        failures = [result for result in results if not result["ok"]]
        if failures:
            for failure in failures:
                print(json.dumps(failure, sort_keys=True), flush=True)
            raise RuntimeError(
                f"{len(failures)}/{len(results)} PE-Video sources failed; refusing partial part"
            )

        payloads: list[bytes] = []
        records: list[dict[str, Any]] = []
        encoded_audits = []
        source_decoded_frames = 0
        final_shard_relative = f"parts/{args.index:04d}/shard.lance"
        for result in results:
            source_decoded_frames += int(result["source_decoded_frames"])
            encoded_audits.extend(result["encoded_audits"])
            for payload, record in zip(result["payloads"], result["records"]):
                record.update(
                    {
                        "dataset": "pe_video",
                        "selection_index": len(records),
                        "source_split": source_audit["split"],
                        "source_shard": source_audit["repo_path"],
                        "row_index": len(records),
                        "label": -1,
                        "shard": final_shard_relative,
                    }
                )
                payloads.append(payload)
                records.append(record)
        if len(records) < TEMPORAL_PHASES * len(raw_items):
            raise RuntimeError("stored fewer than one row per source video")

        lance_audit = write_and_audit_lance(
            temporary / "shard.lance", payloads, records
        )
        retained_sha = write_tsv(
            temporary / "retained.tsv", RETAINED_FIELDS, records
        )
        rejected_sha = write_tsv(
            temporary / "rejected.tsv", REJECT_FIELDS, []
        )
        state = {
            "format": PART_FORMAT,
            "status": "complete",
            "dataset": "pe_video",
            "part_index": args.index,
            "source_manifest": str(manifest_path.resolve()),
            "source_manifest_sha256": manifest_sha256,
            "source": source_audit,
            "input_videos": len(raw_items),
            "parameters": codec_parameters(),
            "output": {
                "part": f"parts/{args.index:04d}",
                "shard": final_shard_relative,
                "retained_tsv": f"parts/{args.index:04d}/retained.tsv",
                "retained_tsv_sha256": retained_sha,
                "rejected_tsv": f"parts/{args.index:04d}/rejected.tsv",
                "rejected_tsv_sha256": rejected_sha,
                "rejected_videos": 0,
                "source_decoded_frames": source_decoded_frames,
                "encoded_decode_audited_rows": len(encoded_audits),
                "encoded_decode_audited_frames": sum(
                    int(audit["decoded_frames"]) for audit in encoded_audits
                ),
                **lance_audit,
            },
            "elapsed_seconds": time.monotonic() - started,
            "completed_at_unix": time.time(),
        }
        (temporary / "state.json").write_bytes(canonical_json(state))
        temporary.rename(part)
        print(
            f"COMPLETE dataset=pe_video part={args.index} "
            f"sources={len(raw_items)} rows={len(records)} "
            f"payload_bytes={lance_audit['blob_sha256_verified_bytes']}",
            flush=True,
        )
    finally:
        shutil.rmtree(scratch)
        if temporary.exists():
            shutil.rmtree(temporary)


if __name__ == "__main__":
    main()
