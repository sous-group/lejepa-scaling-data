#!/usr/bin/env python3
"""Convert downloaded BVD TARs into timestamp-correct flexible video blocks.

The source timeline is resampled to 8 fps using actual presentation timestamps,
then divided into consecutive non-overlapping blocks.  The target block is 64
frames (8 seconds), but the final remainder may grow to 96 frames (12 seconds)
so a short tail is not needlessly split off.  Every resampled source frame is
represented exactly once, without padding.  For example, a 10-second/80-frame
source produces one 80-frame row, while a 21-second/168-frame source produces
64-, 64-, and 40-frame rows.

Original TARs remain untouched. Each TAR publishes one atomic, resumable part.
Captions, audio, subtitles, and source JSON remain in the archives.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import multiprocessing as mp
import os
import sys
from pathlib import Path, PurePosixPath
import shutil
import tarfile
import tempfile
from typing import Any

try:
    from scripts import build_ssv2_full_video_lance_shard as media
    from scripts import bvd_epoch_sampling
    from scripts import indexed_h264
except ModuleNotFoundError:
    import build_ssv2_full_video_lance_shard as media
    import bvd_epoch_sampling
    import indexed_h264


FORMAT = "LeVJEPA BVD 8fps flex64max96 PTS-nearest no-pad indexed H.264 Lance shard v6"
DATASET = (
    "bvd_v_55m_local_indexed_h264_8fps_flex64max96_ptsnearest_"
    "nopad_crf23_gop8_resize384"
)
OUTPUT_NAME = (
    "video_lance_fps8_flex64max96_ptsnearest_nopad_"
    "crf23_gop8_b0_indexed_resize384"
)
TARGET_BLOCK_FRAMES = 64
MAX_BLOCK_FRAMES = 96
TARGET_BLOCK_SECONDS = TARGET_BLOCK_FRAMES / media.TARGET_FPS
MAX_BLOCK_SECONDS = MAX_BLOCK_FRAMES / media.TARGET_FPS
CHUNKING_POLICY = "rolling_8s_max12s_v1"
RESAMPLING_POLICY = "pts_midpoint_nearest_v1"
CHUNK_INDEX_BITS = 20
DEFAULT_CONTEXT_FRAMES = 16
RESIZE_SHORT_EDGE = 384
CRF = 23
GOP = 8
BFRAMES = 0
PRESET = "medium"

LANCE_FIELDS = (
    "selection_index",
    "source_selection_index",
    "source_chunk_index",
    "source_chunk_start_frame",
    "temporal_phase",
    "source_scene_id",
    "parent_video_id",
    "video_id",
    "label",
    "encoded_frames",
    "width",
    "height",
    "offsets",
    "pts",
    "keyframes",
    "h264",
)

RETAINED_FIELDS = media.RETAINED_FIELDS + (
    "source_scene_id",
    "parent_video_id",
    "parent_webpage_url",
    "source_scene_index",
    "source_scene_start_seconds",
    "source_scene_end_seconds",
    "source_first_pts_seconds",
    "source_last_pts_seconds",
    "source_timeline_end_seconds",
    "source_timeline_end_method",
    "source_irregular_timestamps",
    "chunking_policy",
    "resampling_policy",
)


def flexible_block_lengths(total_frames: int) -> list[int]:
    """Return the exact rolling-8s/max-12s partition for a source timeline."""

    remaining = int(total_frames)
    if remaining < 1:
        raise ValueError("a BVD source must contain at least one resampled frame")
    result: list[int] = []
    while remaining > MAX_BLOCK_FRAMES:
        result.append(TARGET_BLOCK_FRAMES)
        remaining -= TARGET_BLOCK_FRAMES
    result.append(remaining)
    return result


def target_shape(source_width: int, source_height: int) -> tuple[int, int]:
    """Resize the short edge to 384 pixels, preserving aspect ratio."""

    if min(source_width, source_height) < 1:
        raise ValueError("source dimensions must be positive")
    if source_height <= source_width:
        height = RESIZE_SHORT_EDGE
        width = round(source_width * RESIZE_SHORT_EDGE / source_height)
    else:
        width = RESIZE_SHORT_EDGE
        height = round(source_height * RESIZE_SHORT_EDGE / source_width)
    # H.264 yuv420p requires even dimensions. RESIZE_SHORT_EDGE is even, so
    # trimming only the long edge cannot change the exact short-edge contract.
    width -= width % 2
    height -= height % 2
    if min(width, height) != RESIZE_SHORT_EDGE:
        raise RuntimeError(f"resize geometry lost short edge: {width}x{height}")
    return width, height


def selection_index(source_selection_index: int, chunk_index: int) -> int:
    """Return a stable int64 ID for one source-video chunk."""

    source_selection_index = int(source_selection_index)
    chunk_index = int(chunk_index)
    if source_selection_index < 0 or not 0 <= chunk_index < 1 << CHUNK_INDEX_BITS:
        raise RuntimeError(
            "BVD source/chunk index outside the v3 contract: "
            f"source={source_selection_index}, chunk={chunk_index}"
        )
    return (source_selection_index << CHUNK_INDEX_BITS) | chunk_index


def production_parameters() -> dict[str, Any]:
    parameters = media.production_parameters()
    for legacy_key in ("physical_blob_seconds",):
        parameters.pop(legacy_key, None)
    parameters.update(
        {
            "minimum_encoded_phase_frames": 1,
            "maximum_encoded_phase_frames": MAX_BLOCK_FRAMES,
            "physical_blob_frames": "variable",
            "physical_blob_target_frames": TARGET_BLOCK_FRAMES,
            "physical_blob_max_frames": MAX_BLOCK_FRAMES,
            "physical_blob_frames_semantics": (
                "64-frame target; final remainder keeps its natural 1-96 frame length"
            ),
            "source_chunk_target_seconds": TARGET_BLOCK_SECONDS,
            "source_chunk_max_seconds": MAX_BLOCK_SECONDS,
            "source_chunk_target_frames": TARGET_BLOCK_FRAMES,
            "source_chunk_max_frames": MAX_BLOCK_FRAMES,
            "source_chunking": (
                "while remainder exceeds 96 frames, emit 64; retain the complete "
                "final 1-96-frame remainder"
            ),
            "source_chunking_policy": CHUNKING_POLICY,
            "rows_per_source_video": "len(rolling_8s_max12s_v1(natural_8fps_frames))",
            "selection_index_encoding": (
                f"(source_selection_index << {CHUNK_INDEX_BITS}) | source_chunk_index"
            ),
            "short_clip_padding": "none",
            "short_chunk_padding": "none",
            "source_frame_coverage": "complete; every resampled frame appears exactly once",
            "source_resampling": (
                "nearest frame on the 8-fps target grid using adjacent actual PTS "
                "midpoints and the true source end"
            ),
            "source_resampling_policy": RESAMPLING_POLICY,
            "source_split_key": "parent_video_id",
            "recommended_training_sampling": (
                "epoch_rotating_midpoint_rows_v1; preserve ceil(source_frames/80) "
                "logical slots and include logical slot plus epoch in crop seeds"
            ),
            "training_sampling_interval_frames": bvd_epoch_sampling.INTERVAL_FRAMES,
            "default_training_context_frames": DEFAULT_CONTEXT_FRAMES,
            "shorter_than_context_policy": (
                "retain the natural row; consumers must filter it or pad at load time"
            ),
            "resize_short_edge": RESIZE_SHORT_EDGE,
            "resize_policy": (
                "resize short edge to exactly 384 pixels; preserve aspect; "
                "upscale or downscale as needed"
            ),
            "container": "raw Annex-B H.264",
            "payload_column": "h264",
            "index_columns": ["offsets", "pts", "keyframes"],
            "index_semantics": "one byte range per frame packet; preceding-keyframe reads",
            "crf": CRF,
            "preset": PRESET,
            "gop": GOP,
            "bframes": BFRAMES,
        }
    )
    return parameters


def inventory_archive(
    root: Path,
    archive: Path,
    *,
    global_start: int,
    verified_sha256: str | None = None,
) -> dict[str, Any]:
    """Inventory one TAR, optionally reusing a checksum verified by the caller.

    The ordinary preparation path computes the digest here.  The streaming
    path has just computed the same LFS SHA-256 while downloading/resuming the
    TAR, so accepting that exact digest avoids a second multi-GB read.
    """

    root = root.resolve()
    archive = archive.resolve()
    data_root = (root / "data").resolve()
    if not archive.is_relative_to(data_root) or archive.suffix != ".tar":
        raise RuntimeError(f"BVD archive is outside the data directory: {archive}")
    with tarfile.open(archive) as bundle:
        members = bundle.getmembers()
    names = [member.name for member in members]
    if len(names) != len(set(names)):
        raise RuntimeError(f"Duplicate TAR member: {archive}")
    for member in members:
        path = PurePosixPath(member.name)
        if path.is_absolute() or ".." in path.parts or not (
            member.isfile() or member.isdir()
        ):
            raise RuntimeError(f"Unsafe TAR member: {member.name}")
    videos = [
        member.name
        for member in members
        if member.isfile() and member.name.endswith(".mp4")
    ]
    if not videos:
        raise RuntimeError(f"No videos: {archive}")
    digest = verified_sha256 or media.sha256_file(archive)
    if len(digest) != 64 or any(
        character not in "0123456789abcdef" for character in digest
    ):
        raise RuntimeError(f"Invalid verified TAR SHA-256: {archive}")
    return {
        "path": str(archive.relative_to(root)),
        "bytes": archive.stat().st_size,
        "sha256": digest,
        "videos": videos,
        "global_start": int(global_start),
    }


def inventory(root: Path) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    offset = 0
    for archive in sorted((root / "data").glob("*.tar")):
        source = inventory_archive(root, archive, global_start=offset)
        result.append(source)
        offset += len(source["videos"])
    if not result:
        raise RuntimeError(f"No TAR files below {root / 'data'}")
    return result


def source_metadata(bundle: tarfile.TarFile, member: str) -> dict[str, Any]:
    """Read and validate the BVD JSON sidecar paired with one scene MP4."""

    metadata_name = str(PurePosixPath(member).with_suffix(".json"))
    try:
        metadata_member = bundle.getmember(metadata_name)
    except KeyError as error:
        raise RuntimeError(f"Missing BVD JSON sidecar for {member}") from error
    stream = bundle.extractfile(metadata_member)
    if stream is None:
        raise RuntimeError(f"Cannot extract BVD JSON sidecar {metadata_name}")
    try:
        with stream:
            metadata = json.load(stream)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise RuntimeError(f"Invalid BVD JSON sidecar {metadata_name}") from error
    parent_video_id = str(metadata.get("id", "")).strip()
    webpage_url = str(metadata.get("webpage_url", "")).strip()
    if not parent_video_id:
        raise RuntimeError(f"BVD sidecar has no original-video id: {metadata_name}")
    try:
        scene_index = int(metadata["scene_index"])
        start_seconds = float(metadata["start_time"])
        end_seconds = float(metadata["end_time"])
        duration_seconds = float(metadata.get("duration", end_seconds - start_seconds))
    except (KeyError, TypeError, ValueError) as error:
        raise RuntimeError(f"BVD sidecar has invalid scene timing: {metadata_name}") from error
    if (
        scene_index < 0
        or not all(
            math.isfinite(value)
            for value in (start_seconds, end_seconds, duration_seconds)
        )
        or start_seconds < 0
        or end_seconds <= start_seconds
        or duration_seconds <= 0
    ):
        raise RuntimeError(f"BVD sidecar has invalid scene timing: {metadata_name}")
    return {
        "parent_video_id": parent_video_id,
        "parent_webpage_url": webpage_url,
        "source_scene_index": scene_index,
        "source_scene_start_seconds": start_seconds,
        "source_scene_end_seconds": end_seconds,
        "source_scene_duration_seconds": duration_seconds,
    }


def _encode_chunk(
    frames: list[Any],
    *,
    source_scene_id: str,
    parent_video_id: str,
    parent_webpage_url: str,
    source_scene_index: int,
    source_scene_start_seconds: float,
    source_scene_end_seconds: float,
    source_selection_index: int,
    chunk_index: int,
    source_chunk_start_frame: int,
    source_shard: str,
    source_member: str,
    source_video_sha256: str,
    source_video_bytes: int,
    width: int,
    height: int,
) -> dict[str, Any]:
    natural_frames = len(frames)
    if not 1 <= natural_frames <= MAX_BLOCK_FRAMES:
        raise RuntimeError(f"invalid BVD chunk length: {natural_frames}")
    mp4_payload = indexed_h264.encode_mp4(
        frames,
        width,
        height,
        fps=media.TARGET_FPS,
        crf=CRF,
        gop=GOP,
        preset=PRESET,
    )
    payload, index = indexed_h264.make_index(
        mp4_payload,
        expected_fps=media.TARGET_FPS,
        expected_gop=GOP,
        minimum_frames=1,
    )
    if (
        int(index["encoded_frames"]) != natural_frames
        or int(index["width"]) != width
        or int(index["height"]) != height
    ):
        raise RuntimeError("BVD indexed H.264 metadata changed during encoding")
    encode_audit = indexed_h264.audit_annexb_payload(
        payload,
        expected_frames=natural_frames,
        expected_width=width,
        expected_height=height,
    )
    return {
        "dataset": DATASET,
        "selection_index": selection_index(source_selection_index, chunk_index),
        "source_split": "downloaded_subset",
        "source_shard": source_shard,
        "row_index": -1,
        "video_id": f"{source_scene_id}-c{chunk_index:06d}",
        "label": -1,
        "source_member": source_member,
        "video_sha256": media.sha256_bytes(payload),
        "video_bytes": len(payload),
        "start_seconds": 0.0,
        "step_seconds": 1.0 / media.TARGET_FPS,
        "source_fps": float(media.TARGET_FPS),
        "decoded_frames": natural_frames,
        "duration_seconds": natural_frames / media.TARGET_FPS,
        "logical_frames": natural_frames,
        "height": height,
        "width": width,
        "codec": "h264_annexb",
        "shard": "",
        "source_selection_index": source_selection_index,
        "temporal_phase": 0,
        "source_phase_offset_seconds": 0.0,
        "source_video_sha256": source_video_sha256,
        "source_video_bytes": source_video_bytes,
        "source_codec": "",
        "source_average_fps": 0.0,
        "source_decoded_frames": 0,
        "source_duration_seconds": 0.0,
        "source_logical_frames_8fps": 0,
        "source_phase_frames": natural_frames,
        "source_chunk_index": chunk_index,
        "source_chunk_start_frame": source_chunk_start_frame,
        "source_chunk_start_seconds": source_chunk_start_frame / media.TARGET_FPS,
        "source_video_chunk_count": 0,
        "source_chunk_natural_frames": natural_frames,
        "padding_frames": 0,
        "encoded_frames": natural_frames,
        "source_scene_id": source_scene_id,
        "parent_video_id": parent_video_id,
        "parent_webpage_url": parent_webpage_url,
        "source_scene_index": source_scene_index,
        "source_scene_start_seconds": source_scene_start_seconds,
        "source_scene_end_seconds": source_scene_end_seconds,
        "chunking_policy": CHUNKING_POLICY,
        "resampling_policy": RESAMPLING_POLICY,
        "offsets": index["offsets"],
        "pts": index["pts"],
        "keyframes": index["keyframes"],
        "_encode_audit": encode_audit,
        "payload": payload,
    }


def process_source(
    path: Path,
    *,
    video_id: str,
    source_selection_index: int,
    source_shard: str,
    source_member: str,
    metadata: dict[str, Any] | None = None,
    source_video_sha256: str | None = None,
    source_video_bytes: int | None = None,
    source_payload: bytes | None = None,
) -> list[dict[str, Any]]:
    """Decode one source using actual PTS with at most 97 pending RGB frames."""

    import av
    import numpy as np

    metadata = dict(metadata or {})
    parent_video_id = str(metadata.get("parent_video_id", video_id))
    parent_webpage_url = str(metadata.get("parent_webpage_url", ""))
    source_scene_index = int(metadata.get("source_scene_index", 0))
    source_scene_start_seconds = float(
        metadata.get("source_scene_start_seconds", 0.0)
    )
    metadata_duration = metadata.get("source_scene_duration_seconds")
    metadata_duration = (
        float(metadata_duration) if metadata_duration is not None else None
    )
    source_scene_end_seconds = float(
        metadata.get(
            "source_scene_end_seconds",
            source_scene_start_seconds + (metadata_duration or 0.0),
        )
    )
    source_display = str(path)
    observed_source_bytes = (
        len(source_payload) if source_payload is not None else path.stat().st_size
    )
    if source_video_bytes is None:
        source_video_bytes = observed_source_bytes
    elif int(source_video_bytes) != observed_source_bytes:
        raise RuntimeError(f"extracted source size changed: {path}")
    if source_video_sha256 is None:
        source_video_sha256 = (
            media.sha256_bytes(source_payload)
            if source_payload is not None
            else media.sha256_file(path)
        )
    records: list[dict[str, Any]] = []
    pending: list[Any] = []
    source_chunk_start_frame = 0
    raw_frames = 0
    logical_frames = 0
    first_seconds: float | None = None
    last_seconds: float | None = None
    previous_seconds: float | None = None
    previous_frame: Any | None = None
    last_frame_duration: float | None = None
    minimum_positive_delta: float | None = None
    maximum_positive_delta: float | None = None
    last_positive_delta: float | None = None
    next_target = 0
    dimensions: tuple[int, int] | None = None
    source_codec = ""
    source_average_fps: float | None = None
    stream_start_seconds: float | None = None
    stream_duration_seconds: float | None = None
    container_duration_seconds: float | None = None

    def emit_block(frame_count: int) -> None:
        nonlocal source_chunk_start_frame
        if dimensions is None:
            raise RuntimeError("cannot encode BVD block before dimensions are known")
        frames = pending[:frame_count]
        if len(frames) != frame_count:
            raise RuntimeError("BVD pending-frame buffer underflow")
        records.append(
            _encode_chunk(
                frames,
                source_scene_id=video_id,
                parent_video_id=parent_video_id,
                parent_webpage_url=parent_webpage_url,
                source_scene_index=source_scene_index,
                source_scene_start_seconds=source_scene_start_seconds,
                source_scene_end_seconds=source_scene_end_seconds,
                source_selection_index=source_selection_index,
                chunk_index=len(records),
                source_chunk_start_frame=source_chunk_start_frame,
                source_shard=source_shard,
                source_member=source_member,
                source_video_sha256=source_video_sha256,
                source_video_bytes=source_video_bytes,
                width=dimensions[0],
                height=dimensions[1],
            )
        )
        del pending[:frame_count]
        source_chunk_start_frame += frame_count

    def emit_resampled(frame: Any) -> None:
        nonlocal logical_frames
        pending.append(frame)
        logical_frames += 1
        if len(pending) > MAX_BLOCK_FRAMES:
            emit_block(TARGET_BLOCK_FRAMES)

    def resized_rgb(frame: Any) -> Any:
        if dimensions is None:
            raise RuntimeError("cannot resize BVD frame before dimensions are known")
        width, height = dimensions
        return np.ascontiguousarray(
            frame.reformat(
                width=width,
                height=height,
                format="rgb24",
                interpolation="BILINEAR",
            ).to_ndarray()
        )

    source_input: Any = (
        io.BytesIO(source_payload) if source_payload is not None else str(path)
    )
    with av.open(source_input, mode="r") as container:
        if not container.streams.video:
            raise RuntimeError(f"source has no video stream: {source_display}")
        stream = container.streams.video[0]
        stream.thread_count = 1
        rate = stream.average_rate or stream.base_rate or stream.guessed_rate
        if rate is not None and math.isfinite(float(rate)) and float(rate) > 0:
            source_average_fps = float(rate)
        time_base = float(stream.time_base)
        if stream.start_time is not None:
            stream_start_seconds = float(stream.start_time) * time_base
        if stream.duration is not None:
            candidate = float(stream.duration) * time_base
            if math.isfinite(candidate) and candidate > 0:
                stream_duration_seconds = candidate
        if container.duration is not None:
            candidate = float(container.duration) / float(av.time_base)
            if math.isfinite(candidate) and candidate > 0:
                container_duration_seconds = candidate
        source_codec = str(stream.codec_context.name or "unknown")
        for frame in container.decode(stream):
            raw_frames += 1
            if frame.pts is None:
                raise RuntimeError(
                    f"source frame has no presentation timestamp: {source_display}"
                )
            frame_time_base = frame.time_base or stream.time_base
            seconds = float(frame.pts * frame_time_base)
            if not math.isfinite(seconds):
                raise RuntimeError(
                    f"source has non-finite timestamp: {source_display}"
                )
            duration_units = getattr(frame, "duration", None)
            if duration_units is not None:
                candidate = float(duration_units * frame_time_base)
                if math.isfinite(candidate) and candidate > 0:
                    last_frame_duration = candidate
            if first_seconds is None:
                first_seconds = seconds
            if last_seconds is not None and seconds + 1e-12 < last_seconds:
                raise RuntimeError(
                    f"source timestamps move backwards: {source_display}"
                )
            if last_seconds is not None:
                delta = seconds - last_seconds
                if delta > 1e-12:
                    minimum_positive_delta = (
                        delta
                        if minimum_positive_delta is None
                        else min(minimum_positive_delta, delta)
                    )
                    maximum_positive_delta = (
                        delta
                        if maximum_positive_delta is None
                        else max(maximum_positive_delta, delta)
                    )
                    last_positive_delta = delta
            last_seconds = seconds
            if dimensions is None:
                dimensions = target_shape(frame.width, frame.height)
            if previous_frame is not None and previous_seconds is not None:
                midpoint = (previous_seconds + seconds) / 2.0
                previous_rgb = None
                while (
                    first_seconds + next_target / media.TARGET_FPS
                    <= midpoint + 1e-12
                ):
                    if previous_rgb is None:
                        previous_rgb = resized_rgb(previous_frame)
                    emit_resampled(previous_rgb)
                    next_target += 1
            previous_frame = frame
            previous_seconds = seconds

        if (
            raw_frames < 1
            or first_seconds is None
            or last_seconds is None
            or previous_frame is None
            or dimensions is None
        ):
            raise RuntimeError(
                f"source decoded no usable frames: {source_display}"
            )

        end_candidates: list[tuple[str, float]] = []
        if stream_duration_seconds is not None:
            end_candidates.append(
                (
                    "stream_duration",
                    (
                        stream_start_seconds
                        if stream_start_seconds is not None
                        else first_seconds
                    )
                    + stream_duration_seconds,
                )
            )
        if last_frame_duration is not None:
            end_candidates.append(
                ("last_frame_duration", last_seconds + last_frame_duration)
            )
        if metadata_duration is not None:
            end_candidates.append(
                ("bvd_scene_duration", first_seconds + metadata_duration)
            )
        if container_duration_seconds is not None:
            end_candidates.append(
                ("container_duration", first_seconds + container_duration_seconds)
            )
        if last_positive_delta is not None:
            end_candidates.append(
                ("last_pts_delta", last_seconds + last_positive_delta)
            )
        if source_average_fps is not None:
            end_candidates.append(
                ("average_rate_end_fallback", last_seconds + 1.0 / source_average_fps)
            )
        source_end_method = ""
        source_end_seconds: float | None = None
        for method, candidate in end_candidates:
            if math.isfinite(candidate) and candidate > last_seconds + 1e-12:
                source_end_method = method
                source_end_seconds = candidate
                break
        if source_end_seconds is None:
            raise RuntimeError(
                f"source has no trustworthy positive end time: {source_display}"
            )
        final_rgb = None
        while (
            first_seconds + next_target / media.TARGET_FPS
            < source_end_seconds - 1e-12
        ):
            if final_rgb is None:
                final_rgb = resized_rgb(previous_frame)
            emit_resampled(final_rgb)
            next_target += 1
    if logical_frames < 1:
        raise RuntimeError(
            f"source produced no 8-fps target frames: {source_display}"
        )
    if pending:
        emit_block(len(pending))
    if not records:
        raise RuntimeError(
            f"source produced no BVD chunk records: {source_display}"
        )
    expected_lengths = flexible_block_lengths(logical_frames)
    observed_lengths = [int(record["encoded_frames"]) for record in records]
    if observed_lengths != expected_lengths:
        raise RuntimeError(
            f"source flexible block layout changed: {observed_lengths} != "
            f"{expected_lengths}"
        )
    duration = source_end_seconds - first_seconds
    if source_average_fps is None:
        source_average_fps = raw_frames / duration
    irregular_timestamps = (
        minimum_positive_delta is not None
        and maximum_positive_delta is not None
        and maximum_positive_delta - minimum_positive_delta > 1e-6
    )
    for record in records:
        record.update(
            source_codec=source_codec,
            source_average_fps=source_average_fps,
            source_decoded_frames=raw_frames,
            source_duration_seconds=duration,
            source_logical_frames_8fps=logical_frames,
            source_video_chunk_count=len(records),
            source_first_pts_seconds=first_seconds,
            source_last_pts_seconds=last_seconds,
            source_timeline_end_seconds=source_end_seconds,
            source_timeline_end_method=source_end_method,
            source_irregular_timestamps=irregular_timestamps,
        )
    return records


def convert(task: tuple[Any, ...]) -> list[dict[str, Any]]:
    (
        archive_path,
        source_offset,
        source_size,
        video_id,
        source_index,
        member,
        archive,
        metadata,
    ) = task
    payload = read_archive_range(
        Path(archive_path), int(source_offset), int(source_size)
    )
    return process_source(
        Path(f"{archive_path}:{member}"),
        video_id=video_id,
        source_selection_index=int(source_index),
        source_shard=str(archive),
        source_member=str(member),
        metadata=dict(metadata),
        source_video_sha256=media.sha256_bytes(payload),
        source_video_bytes=len(payload),
        source_payload=payload,
    )


_ARCHIVE_FDS: dict[str, int] = {}


def read_archive_range(archive: Path, offset: int, size: int) -> bytes:
    """Read one uncompressed TAR member directly from its recorded byte range."""

    key = str(archive)
    descriptor = _ARCHIVE_FDS.get(key)
    if descriptor is None:
        descriptor = os.open(archive, os.O_RDONLY)
        _ARCHIVE_FDS[key] = descriptor
    payload = bytearray()
    while len(payload) < size:
        block = os.pread(
            descriptor,
            min(8 * media.MIB, size - len(payload)),
            offset + len(payload),
        )
        if not block:
            break
        payload.extend(block)
    if len(payload) != size:
        raise IOError(
            f"short TAR member read: {archive} offset={offset} "
            f"bytes={len(payload)}/{size}"
        )
    return bytes(payload)


def archive_tasks(
    root: Path,
    source: dict[str, Any],
    *,
    source_archive: Path | None = None,
) -> Any:
    """Yield byte-range tasks; worker processes read TAR members in parallel."""

    archive_path = source_archive or (root / source["path"])
    with tarfile.open(archive_path) as bundle:
        for local_index, member in enumerate(source["videos"]):
            source_index = int(source["global_start"]) + local_index
            video_id = f"{Path(source['path']).stem}/{member[:-4]}"
            metadata = source_metadata(bundle, member)
            video_member = bundle.getmember(member)
            if not video_member.isfile() or video_member.size < 1:
                raise RuntimeError(f"Invalid source video TAR member: {member}")
            yield (
                str(archive_path),
                int(video_member.offset_data),
                int(video_member.size),
                video_id,
                source_index,
                member,
                source["path"],
                metadata,
            )


def lance_schema():
    import lance
    import pyarrow as pa

    return pa.schema(
        [
            pa.field("selection_index", pa.int64(), nullable=False),
            pa.field("source_selection_index", pa.int32(), nullable=False),
            pa.field("source_chunk_index", pa.int32(), nullable=False),
            pa.field("source_chunk_start_frame", pa.int64(), nullable=False),
            pa.field("temporal_phase", pa.int8(), nullable=False),
            pa.field("source_scene_id", pa.string(), nullable=False),
            pa.field("parent_video_id", pa.string(), nullable=False),
            pa.field("video_id", pa.string(), nullable=False),
            pa.field("label", pa.int16(), nullable=False),
            pa.field("encoded_frames", pa.int32(), nullable=False),
            pa.field("width", pa.int32(), nullable=False),
            pa.field("height", pa.int32(), nullable=False),
            pa.field("offsets", pa.list_(pa.int64()), nullable=False),
            pa.field("pts", pa.list_(pa.int32()), nullable=False),
            pa.field("keyframes", pa.list_(pa.int32()), nullable=False),
            lance.blob_field(
                "h264",
                nullable=False,
                inline_size_threshold=0,
                dedicated_size_threshold=media.DEDICATED_BLOB_BYTES,
                pack_file_size_threshold=media.PACK_FILE_BYTES,
            ),
        ],
        metadata={b"format": FORMAT.encode("utf-8")},
    )


def write_and_audit_shard(path: Path, records: list[dict[str, Any]]) -> dict[str, Any]:
    import lance
    import pyarrow as pa

    if not records:
        raise RuntimeError("refusing to write an empty BVD chunk shard")
    schema = lance_schema()
    table = pa.Table.from_arrays(
        [
            pa.array([row["selection_index"] for row in records], type=pa.int64()),
            pa.array(
                [row["source_selection_index"] for row in records], type=pa.int32()
            ),
            pa.array(
                [row["source_chunk_index"] for row in records], type=pa.int32()
            ),
            pa.array(
                [row["source_chunk_start_frame"] for row in records],
                type=pa.int64(),
            ),
            pa.array([row["temporal_phase"] for row in records], type=pa.int8()),
            pa.array([row["source_scene_id"] for row in records], type=pa.string()),
            pa.array([row["parent_video_id"] for row in records], type=pa.string()),
            pa.array([row["video_id"] for row in records], type=pa.string()),
            pa.array([row["label"] for row in records], type=pa.int16()),
            pa.array([row["encoded_frames"] for row in records], type=pa.int32()),
            pa.array([row["width"] for row in records], type=pa.int32()),
            pa.array([row["height"] for row in records], type=pa.int32()),
            pa.array([row["offsets"] for row in records], type=pa.list_(pa.int64())),
            pa.array([row["pts"] for row in records], type=pa.list_(pa.int32())),
            pa.array([row["keyframes"] for row in records], type=pa.list_(pa.int32())),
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
        blob_pack_file_size_threshold=media.PACK_FILE_BYTES,
    )
    dataset = lance.dataset(str(path))
    if dataset.schema != schema or dataset.schema.names != list(LANCE_FIELDS):
        raise RuntimeError(f"unexpected BVD Lance schema: {dataset.schema}")
    if dataset.count_rows() != len(records):
        raise RuntimeError("BVD Lance row count changed")
    observed = dataset.to_table(columns=list(LANCE_FIELDS[:-1])).to_pylist()
    for row_index, (record, stored) in enumerate(zip(records, observed, strict=True)):
        for field in LANCE_FIELDS[:-1]:
            if stored[field] != record[field]:
                raise RuntimeError(
                    f"BVD metadata mismatch row={row_index} field={field}: "
                    f"{stored[field]!r} != {record[field]!r}"
                )

    verified_bytes = 0
    sample_audits: list[dict[str, Any]] = []
    for start in range(0, len(records), 32):
        indexes = list(range(start, min(start + 32, len(records))))
        handles = dataset.take_blobs("h264", indices=indexes)
        for row_index, handle in zip(indexes, handles, strict=True):
            if handle is None:
                raise RuntimeError(f"null BVD blob at row {row_index}")
            record = records[row_index]
            indexed_h264.validate_index(
                record,
                payload_bytes=int(record["video_bytes"]),
                expected_gop=GOP,
                minimum_frames=1,
            )
            clip_frames = min(DEFAULT_CONTEXT_FRAMES, int(record["encoded_frames"]))
            clip = indexed_h264.indexed_clip(
                handle,
                record,
                max(0, int(record["encoded_frames"]) - clip_frames),
                frames=clip_frames,
            )
            digest = hashlib.sha256()
            payload = bytearray()
            try:
                while block := handle.read(8 * media.MIB):
                    digest.update(block)
                    payload.extend(block)
            finally:
                handle.close()
            if (
                len(payload) != int(record["video_bytes"])
                or digest.hexdigest() != record["video_sha256"]
            ):
                raise RuntimeError(f"BVD blob byte/hash mismatch at row {row_index}")
            first = int(clip.packet_pts[0])
            stop = int(clip.packet_pts[-1]) + 1
            expected_range = bytes(payload)[
                int(record["offsets"][first]) : int(record["offsets"][stop])
            ]
            if b"".join(clip.packets) != expected_range:
                raise RuntimeError(f"BVD indexed range mismatch at row {row_index}")
            if row_index in {0, len(records) - 1}:
                sample_audits.append(
                    {"row_index": row_index, **record["_encode_audit"]}
                )
            verified_bytes += len(payload)
    return {
        "rows": len(records),
        "payload_bytes": sum(int(row["video_bytes"]) for row in records),
        "blob_sha256_verified_rows": len(records),
        "blob_sha256_verified_bytes": verified_bytes,
        "blob_decoded_rows": len(records),
        "indexed_range_verified_rows": len(records),
        "lance_filesystem_bytes": media.filesystem_bytes(path),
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


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def validate_rows(
    rows: list[dict[str, Any]], *, source_start: int, source_count: int
) -> None:
    expected_sources = list(range(source_start, source_start + source_count))
    grouped: dict[int, list[dict[str, Any]]] = {}
    for row in rows:
        source = int(row["source_selection_index"])
        grouped.setdefault(source, []).append(row)
        chunk = int(row["source_chunk_index"])
        if int(row["selection_index"]) != selection_index(source, chunk):
            raise RuntimeError("BVD composite selection index changed")
        encoded = int(row["encoded_frames"])
        if not 1 <= encoded <= MAX_BLOCK_FRAMES:
            raise RuntimeError("BVD physical blob length is outside [1, 96]")
        if any(
            int(row[field]) != encoded
            for field in (
                "decoded_frames",
                "logical_frames",
                "source_phase_frames",
                "source_chunk_natural_frames",
            )
        ):
            raise RuntimeError("BVD natural and encoded chunk lengths differ")
        if int(row["padding_frames"]) != 0:
            raise RuntimeError("BVD no-padding contract changed")
        if row["chunking_policy"] != CHUNKING_POLICY:
            raise RuntimeError("BVD chunking policy changed")
        if row["resampling_policy"] != RESAMPLING_POLICY:
            raise RuntimeError("BVD resampling policy changed")
        if not row["parent_video_id"]:
            raise RuntimeError("BVD original parent-video ID is missing")
    if sorted(grouped) != expected_sources:
        raise RuntimeError("BVD part does not cover every source video exactly")
    ordered: list[tuple[int, int]] = []
    for source in expected_sources:
        source_rows = grouped[source]
        logical_lengths = {int(row["source_logical_frames_8fps"]) for row in source_rows}
        if len(logical_lengths) != 1:
            raise RuntimeError("BVD source logical length differs across chunks")
        logical_frames = logical_lengths.pop()
        expected_lengths = flexible_block_lengths(logical_frames)
        expected_chunks = len(expected_lengths)
        chunks = [int(row["source_chunk_index"]) for row in source_rows]
        if chunks != list(range(expected_chunks)):
            raise RuntimeError(f"BVD chunk coverage changed for source {source}")
        if any(
            int(row["source_video_chunk_count"]) != expected_chunks
            for row in source_rows
        ):
            raise RuntimeError("BVD source chunk count metadata changed")
        observed_lengths = [int(row["encoded_frames"]) for row in source_rows]
        if observed_lengths != expected_lengths:
            raise RuntimeError(
                f"BVD chunk lengths do not cover source {source}: "
                f"{observed_lengths} != {expected_lengths}"
            )
        if sum(observed_lengths) != logical_frames:
            raise RuntimeError(f"BVD source frame coverage changed for source {source}")
        expected_starts: list[int] = []
        cursor = 0
        for length in expected_lengths:
            expected_starts.append(cursor)
            cursor += length
        observed_starts = [
            int(row["source_chunk_start_frame"]) for row in source_rows
        ]
        if observed_starts != expected_starts:
            raise RuntimeError(
                f"BVD source chunk starts are not contiguous for source {source}: "
                f"{observed_starts} != {expected_starts}"
            )
        if len({row["parent_video_id"] for row in source_rows}) != 1:
            raise RuntimeError("BVD parent-video ID differs across source chunks")
        ordered.extend((source, chunk) for chunk in chunks)
    observed = [
        (int(row["source_selection_index"]), int(row["source_chunk_index"]))
        for row in rows
    ]
    if observed != ordered:
        raise RuntimeError("BVD rows are not ordered by source and chunk")


def verify_part(
    part: Path, source: dict[str, Any], parameters: dict[str, Any]
) -> tuple[dict[str, Any], list[dict[str, str]]]:
    import lance

    state = json.loads((part / "state.json").read_text())
    if (
        state.get("status") != "complete"
        or state.get("source") != source
        or state.get("parameters") != parameters
        or state.get("format") != FORMAT
        or int(state.get("source_videos", -1)) != len(source["videos"])
    ):
        raise RuntimeError(f"Existing BVD part identity changed: {part}")
    for name, digest in state["files"].items():
        if media.sha256_file(part / name) != digest:
            raise RuntimeError(f"Existing BVD part metadata changed: {part / name}")
    rows = read_rows(part / "retained.tsv")
    dataset = lance.dataset(str(part / "shard.lance"))
    if len(rows) != dataset.count_rows() or len(rows) != int(state["output"]["rows"]):
        raise RuntimeError(f"Existing BVD part row count changed: {part}")
    if dataset.schema != lance_schema():
        raise RuntimeError(f"Existing BVD part schema changed: {part}")
    validate_rows(
        rows,
        source_start=int(source["global_start"]),
        source_count=len(source["videos"]),
    )
    stored_metadata = dataset.to_table(columns=list(LANCE_FIELDS[:-1])).to_pylist()
    if len(stored_metadata) != len(rows):
        raise RuntimeError(f"Existing BVD indexed metadata changed: {part}")
    for row, stored in zip(rows, stored_metadata, strict=True):
        for field in (
            "selection_index",
            "source_selection_index",
            "source_chunk_index",
            "source_chunk_start_frame",
            "temporal_phase",
            "label",
            "encoded_frames",
            "width",
            "height",
        ):
            if int(row[field]) != int(stored[field]):
                raise RuntimeError(f"Existing BVD metadata changed: {field}")
        for field in ("source_scene_id", "parent_video_id", "video_id"):
            if row[field] != stored[field]:
                raise RuntimeError(f"Existing BVD {field} changed")
        indexed_h264.validate_index(
            stored,
            payload_bytes=int(row["video_bytes"]),
            expected_gop=GOP,
            minimum_frames=1,
        )
    for start in range(0, len(rows), 32):
        batch = rows[start : start + 32]
        handles = dataset.take_blobs(
            "h264", indices=list(range(start, start + len(batch)))
        )
        metadata_batch = stored_metadata[start : start + len(batch)]
        for row, stored, handle in zip(batch, metadata_batch, handles, strict=True):
            if handle is None:
                raise RuntimeError("Missing stored BVD blob")
            clip_frames = min(DEFAULT_CONTEXT_FRAMES, int(row["encoded_frames"]))
            indexed_h264.indexed_clip(
                handle,
                stored,
                max(0, int(row["encoded_frames"]) - clip_frames),
                frames=clip_frames,
            )
            digest = hashlib.sha256()
            size = 0
            try:
                while block := handle.read(8 * media.MIB):
                    digest.update(block)
                    size += len(block)
            finally:
                handle.close()
            if size != int(row["video_bytes"]) or digest.hexdigest() != row[
                "video_sha256"
            ]:
                raise RuntimeError(f"Stored BVD blob changed: {row['video_id']}")
    return state, rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument(
        "--verified-source-sha256",
        help=(
            "exact digest already verified by the streaming downloader; avoids "
            "rehashing the same TAR immediately before conversion"
        ),
    )
    parser.add_argument(
        "--source-entry",
        type=Path,
        help=(
            "compact committed-source record used by streaming workers to avoid "
            "loading the growing global source manifest"
        ),
    )
    parser.add_argument(
        "--source-archive",
        type=Path,
        help=(
            "alternate physical TAR path, normally a node-local staged copy; "
            "its identity is still checked against the committed source entry"
        ),
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--prepare-only", action="store_true", help="Freeze input manifest"
    )
    mode.add_argument("--index", type=int, help="Convert one prepared TAR")
    mode.add_argument(
        "--verify-index",
        type=int,
        help="Fully verify one completed part without requiring its source TAR",
    )
    mode.add_argument(
        "--finalize-only", action="store_true", help="Verify parts and catalog"
    )
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("workers must be positive")
    if args.verified_source_sha256 is not None and args.index is None:
        parser.error("--verified-source-sha256 requires --index")
    if args.source_archive is not None and args.index is None:
        parser.error("--source-archive requires --index")
    root = args.root.resolve()
    output = root / "full" / OUTPUT_NAME
    output.mkdir(parents=True, exist_ok=True)
    parameters = production_parameters()
    manifest_path = output / "source_manifest.json"
    selected_index = args.index if args.index is not None else args.verify_index
    direct_source: dict[str, Any] | None = None
    total_archives = 0
    if args.source_entry is not None:
        if selected_index is None or args.finalize_only or args.prepare_only:
            parser.error("--source-entry requires --index or --verify-index")
        source_record = json.loads(args.source_entry.read_text())
        if (
            source_record.get("format")
            != "LeVJEPA BVD committed source entry v1"
            or source_record.get("status") != "complete"
            or int(source_record.get("index", -1)) != selected_index
        ):
            raise RuntimeError(f"Invalid committed source entry: {args.source_entry}")
        direct_source = source_record["source"]
        total_archives = int(source_record.get("target_parts", selected_index + 1))
        sources: list[dict[str, Any]] = []
        manifest = {
            "source_videos": int(direct_source["global_start"])
            + len(direct_source["videos"]),
            "files": [],
        }
    elif selected_index is not None or args.finalize_only:
        manifest = json.loads(manifest_path.read_text())
        sources = manifest["files"]
        total_archives = len(sources)
        if selected_index is not None and not 0 <= selected_index < len(sources):
            parser.error("index outside the prepared manifest")
    else:
        sources = inventory(root)
        total_archives = len(sources)
        manifest = {
            "repository": "laion/BVD-V-55M",
            "scope": "all locally downloaded TARs",
            "source_videos": sum(len(source["videos"]) for source in sources),
            "files": sources,
        }
        manifest_bytes = media.canonical_json(manifest)
        if manifest_path.exists() and manifest_path.read_bytes() != manifest_bytes:
            raise RuntimeError("Downloaded input set changed; use a fresh output")
        media.atomic_bytes(manifest_path, manifest_bytes)
    selected_archive: Path | None = None
    if args.index is not None:
        source = direct_source or sources[args.index]
        selected_archive = (
            args.source_archive.resolve()
            if args.source_archive is not None
            else root / source["path"]
        )
        if (
            selected_archive.suffix != ".tar"
            or selected_archive.name != Path(source["path"]).name
        ):
            raise RuntimeError(
                "alternate source TAR does not match source entry: "
                f"{selected_archive}"
            )
        part = output / "parts" / f"{args.index:04d}"
        if selected_archive.is_file():
            if selected_archive.stat().st_size != source["bytes"]:
                raise RuntimeError(
                    f"Source archive size changed: {selected_archive}"
                )
            if args.verified_source_sha256 is not None:
                if args.verified_source_sha256 != source["sha256"]:
                    raise RuntimeError(
                        "streaming downloader checksum differs from source manifest"
                    )
            elif media.sha256_file(selected_archive) != source["sha256"]:
                raise RuntimeError("Prepared source archive checksum changed")
        elif not part.is_dir():
            raise RuntimeError(
                f"Source TAR and completed part are both absent for index "
                f"{args.index}: {selected_archive}"
            )
    if args.prepare_only:
        download_path = root / "download_manifest.json"
        if download_path.exists():
            download = json.loads(download_path.read_text())
            expected = {item["rfilename"]: item for item in download["files"]}
            if set(expected) != {source["path"] for source in sources}:
                raise RuntimeError("Prepared TAR set differs from download selection")
            for source in sources:
                target = expected[source["path"]]
                if (
                    source["bytes"] != target["size"]
                    or source["sha256"] != target["lfs"]["sha256"]
                ):
                    raise RuntimeError(
                        f"Downloaded TAR differs from Hugging Face: {source['path']}"
                    )
            media.atomic_bytes(
                root / "download_complete.json",
                media.canonical_json(
                    {
                        "status": "complete",
                        "bytes": sum(source["bytes"] for source in sources),
                        "archives": len(sources),
                        "revision": download["revision"],
                    }
                ),
            )
        print(
            f"Prepared {manifest['source_videos']} videos across {len(sources)} TARs",
            flush=True,
        )
        return

    if args.verify_index is not None:
        source = direct_source or sources[args.verify_index]
        part = output / "parts" / f"{args.verify_index:04d}"
        if not part.is_dir():
            raise RuntimeError(f"Cannot verify missing completed part {part}")
        state, rows = verify_part(part, source, parameters)
        print(
            json.dumps(
                {
                    "status": "verified",
                    "index": args.verify_index,
                    "source": source["path"],
                    "source_videos": len(source["videos"]),
                    "rows": len(rows),
                    "payload_bytes": state["output"]["payload_bytes"],
                },
                indent=2,
            ),
            flush=True,
        )
        return

    all_rows: list[dict[str, Any]] = []
    catalog_shards: list[dict[str, Any]] = []
    states: list[dict[str, Any]] = []
    if direct_source is not None:
        print(
            f"Converting selected TAR {args.index + 1}/{total_archives} with "
            f"{len(direct_source['videos'])} videos to {TARGET_BLOCK_FRAMES}-frame "
            f"target/{MAX_BLOCK_FRAMES}-frame maximum flexible blobs without padding",
            flush=True,
        )
        indexed_sources = [(int(args.index), direct_source)]
    else:
        print(
            f"Converting {manifest['source_videos']} videos from {len(sources)} TARs "
            f"to {TARGET_BLOCK_FRAMES}-frame target/{MAX_BLOCK_FRAMES}-frame maximum "
            "flexible blobs without padding",
            flush=True,
        )
        indexed_sources = list(enumerate(sources))
    for index, source in indexed_sources:
        if args.index is not None and index != args.index:
            continue
        part = output / "parts" / f"{index:04d}"
        relative = str(part.relative_to(output) / "shard.lance")
        if part.exists():
            state, rows = verify_part(part, source, parameters)
            print(
                f"Verified part {index}: {len(source['videos'])} videos, "
                f"{len(rows)} chunk rows",
                flush=True,
            )
        else:
            if args.finalize_only:
                raise RuntimeError(f"Cannot finalize: missing completed part {part}")
            if shutil.disk_usage(output).free < 4 * source["bytes"] + 10 * (1 << 30):
                raise RuntimeError("Insufficient space for BVD conversion")
            part.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(
                prefix=f".{index:04d}-building-", dir=part.parent
            ) as staging_dir:
                staging = Path(staging_dir)
                task_count = len(source["videos"])
                rows: list[dict[str, Any]] = []
                # On Linux, fork inherits the pool's semaphore handles. Spawned
                # workers can enter an endless restart loop if node cleanup
                # unlinks those semaphore names before child initialization.
                with mp.get_context("fork" if sys.platform == "linux" else "spawn").Pool(
                    min(args.workers, task_count)
                ) as pool:
                    for converted, records in enumerate(
                        pool.imap_unordered(
                            convert,
                            archive_tasks(
                                root,
                                source,
                                source_archive=selected_archive,
                            ),
                            chunksize=1,
                        ),
                        start=1,
                    ):
                        rows.extend(records)
                        if converted % 25 == 0:
                            print(
                                f"Part {index + 1}/{total_archives}: converted "
                                f"{converted}/{task_count} videos, "
                                f"{len(rows)} chunk rows",
                                flush=True,
                            )
                rows.sort(
                    key=lambda row: (
                        int(row["source_selection_index"]),
                        int(row["source_chunk_index"]),
                    )
                )
                validate_rows(
                    rows,
                    source_start=int(source["global_start"]),
                    source_count=len(source["videos"]),
                )
                for row_index, row in enumerate(rows):
                    row.update(row_index=row_index, shard=relative)
                audit = write_and_audit_shard(staging / "shard.lance", rows)
                media.atomic_bytes(
                    staging / "retained.tsv", retained_tsv_bytes(rows)
                )
                state = {
                    "format": FORMAT,
                    "status": "complete",
                    "source": source,
                    "source_videos": len(source["videos"]),
                    "parameters": parameters,
                    "output": audit,
                    "files": {
                        "retained.tsv": media.sha256_file(
                            staging / "retained.tsv"
                        )
                    },
                }
                media.atomic_bytes(
                    staging / "state.json", media.canonical_json(state)
                )
                os.rename(staging, part)
                for row in rows:
                    del row["payload"]
                    del row["_encode_audit"]
            print(
                f"Completed part {index + 1}/{total_archives}: "
                f"{len(source['videos'])} videos, {len(rows)} chunk rows",
                flush=True,
            )
        shard_global_start = len(all_rows)
        all_rows.extend(rows)
        states.append(state)
        catalog_shards.append(
            {
                "index": index,
                "path": relative,
                "rows": len(rows),
                "global_start": shard_global_start,
                "source_video_start": source["global_start"],
                "source_videos": len(source["videos"]),
            }
        )
    if args.index is not None:
        return

    expected_sources = int(manifest["source_videos"])
    validate_rows(all_rows, source_start=0, source_count=expected_sources)
    retained = retained_tsv_bytes(all_rows)
    media.atomic_bytes(output / "retained.tsv", retained)
    catalog = {
        "format": media.CATALOG_FORMAT,
        "dataset": DATASET,
        "records": len(all_rows),
        "source_videos": expected_sources,
        "rejected_records": 0,
        "retained_tsv": "retained.tsv",
        "retained_tsv_sha256": media.sha256_bytes(retained),
        "parameters": {
            **parameters,
            "natural_length_field": "source_chunk_natural_frames",
            "logical_length_field": "natural 1-96-frame flexible physical blob",
        },
        "shards": catalog_shards,
    }
    media.atomic_bytes(output / "catalog.json", media.canonical_json(catalog))
    encoded_frames = [int(row["encoded_frames"]) for row in all_rows]
    source_logical_frames = {
        int(row["source_selection_index"]): int(row["source_logical_frames_8fps"])
        for row in all_rows
    }
    total_source_frames = sum(source_logical_frames.values())
    total_encoded_frames = sum(encoded_frames)
    if total_encoded_frames != total_source_frames:
        raise RuntimeError(
            f"BVD global frame coverage changed: {total_encoded_frames} != "
            f"{total_source_frames}"
        )
    context_usable_blobs = sum(
        frames >= DEFAULT_CONTEXT_FRAMES for frames in encoded_frames
    )
    audit = {
        "status": "complete",
        "dataset": DATASET,
        "source_videos": expected_sources,
        "records": len(all_rows),
        "logical_training_clips": context_usable_blobs,
        "default_training_context_frames": DEFAULT_CONTEXT_FRAMES,
        "blobs_shorter_than_default_context": len(all_rows) - context_usable_blobs,
        "physical_blob_frames": "variable",
        "physical_blob_target_frames": TARGET_BLOCK_FRAMES,
        "physical_blob_max_frames": MAX_BLOCK_FRAMES,
        "physical_blob_frames_semantics": "64-frame target; 96-frame maximum",
        "minimum_blob_frames": min(encoded_frames),
        "maximum_blob_frames": max(encoded_frames),
        "source_chunk_target_frames": TARGET_BLOCK_FRAMES,
        "source_chunk_max_frames": MAX_BLOCK_FRAMES,
        "source_chunk_target_seconds": TARGET_BLOCK_SECONDS,
        "source_chunk_max_seconds": MAX_BLOCK_SECONDS,
        "source_chunking_policy": CHUNKING_POLICY,
        "source_resampling_policy": RESAMPLING_POLICY,
        "source_logical_frames_8fps": total_source_frames,
        "encoded_frames": total_encoded_frames,
        "omitted_source_frames": total_source_frames - total_encoded_frames,
        "rejected_records": 0,
        "completed_parts": len(states),
        "padded_blobs": 0,
        "padded_source_videos": 0,
        "catalog_sha256": media.sha256_file(output / "catalog.json"),
        "source_manifest_sha256": media.sha256_file(manifest_path),
        **{
            key: sum(state["output"][key] for state in states)
            for key in (
                "payload_bytes",
                "blob_sha256_verified_rows",
                "blob_decoded_rows",
                "indexed_range_verified_rows",
                "lance_filesystem_bytes",
            )
        },
    }
    media.atomic_bytes(
        output / "audit" / "global_audit.json", media.canonical_json(audit)
    )
    print(json.dumps(audit, indent=2), flush=True)


if __name__ == "__main__":
    main()
