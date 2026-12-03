#!/usr/bin/env python3
"""Build one atomic K710 8-fps H.264 video-Lance part.

The input is one verified official Kinetics tar.gz archive.  Only members in
the deterministic public K710 selection are decoded.  Each decodable member is
sampled by timestamp at 8 fps, padded by repeating its final sampled frame to
64 frames, resized to short edge 384, and encoded as one 64-frame H.264 MP4
blob.  Sampling at 8 fps is phase 0 of a semantic 16-fps timeline with source
stride 2, so training reads the stored video with stride 1.

Publication is per archive: ``parts/NNNN`` is renamed into place only after
the Lance payload, retained/rejected manifests, byte hashes, codec checks, and
state file have all passed.  A completed part is safe to audit and reuse on a
later array retry.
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
from pathlib import Path
import shutil
import tarfile
import tempfile
import time
from collections import Counter
from fractions import Fraction
from typing import Any, BinaryIO


FORMAT = "LeVJEPA K710 8fps single-stream H264 Blob Lance part v1"
CATALOG_FORMAT = "LeVJEPA Blob Lance catalog v1"
SOURCE_SEMANTIC_FPS = 16
SOURCE_TEMPORAL_STRIDE = 2
TARGET_FPS = 8
SOURCE_FRAMES = 64
TEMPORAL_PHASES = 1
STORED_FRAMES = SOURCE_FRAMES // TEMPORAL_PHASES
RESIZE_SHORT_EDGE = 384
CRF = 18
GOP = 4
BFRAMES = 0
PRESET = "medium"
MIB = 1 << 20
PACK_FILE_BYTES = 512 * MIB
DEDICATED_BLOB_BYTES = 8 * MIB

LANCE_COLUMNS = (
    "episode_idx",
    "source_episode_idx",
    "source_shard",
    "temporal_phase",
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
    "archive_index",
    "archive_member_index",
    "source_episode_index",
    "temporal_phase",
    "source_phase_offset_seconds",
    "basename",
    "youtube_id",
    "label_name",
    "source_video_sha256",
    "source_video_bytes",
    "source_original_fps",
    "source_decoded_frames",
    "source_selected_frames",
    "padded_frames",
    "historical_frame_lance_rejected",
    "historical_frame_lance_error",
)

REJECT_FIELDS = (
    "dataset",
    "reason_kind",
    "archive_index",
    "archive_member_index",
    "source_split",
    "source_shard",
    "basename",
    "youtube_id",
    "label",
    "label_name",
    "source_member",
    "source_video_sha256",
    "source_video_bytes",
    "historical_frame_lance_rejected",
    "historical_frame_lance_error",
    "error",
)


class HashingReader:
    """Non-owning reader that hashes every compressed archive byte consumed."""

    def __init__(self, handle: BinaryIO) -> None:
        self.handle = handle
        self.digest = hashlib.sha256()
        self.bytes_read = 0

    def read(self, size: int = -1) -> bytes:
        data = self.handle.read(size)
        self.digest.update(data)
        self.bytes_read += len(data)
        return data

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
    parser.add_argument("--root", type=Path, default=Path("../k710"))
    parser.add_argument(
        "--archive-root",
        type=Path,
        help="defaults to ROOT/full/raw_archives",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        help="defaults to ROOT/full/video_lance_fps8_crf18_gop4_b0",
    )
    parser.add_argument("--index", type=int, required=True)
    parser.add_argument(
        "--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 8))
    )
    parser.add_argument("--decode-threads", type=int, default=1)
    parser.add_argument("--encode-threads", type=int, default=1)
    parser.add_argument("--scratch-parent", type=Path)
    parser.add_argument("--reserve-gib", type=float, default=8192.0)
    parser.add_argument(
        "--full-blob-audit",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    args = parser.parse_args()
    if (
        args.index < 0
        or args.workers < 1
        or args.decode_threads < 1
        or args.encode_threads < 1
        or args.reserve_gib < 0
    ):
        parser.error("index/reserve must be non-negative and thread counts positive")
    return args


def canonical_json(payload: Any) -> bytes:
    return (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * MIB), b""):
            digest.update(block)
    return digest.hexdigest()


def filesystem_bytes(path: Path) -> int:
    return sum(entry.stat().st_size for entry in path.rglob("*") if entry.is_file())


def manifest_row(path: Path, wanted: int) -> dict[str, str]:
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            if int(row["index"]) == wanted:
                return row
    raise SystemExit(f"archive index {wanted} is absent from {path}")


def selection(path: Path) -> dict[str, dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    selected = {row["basename"]: row for row in rows}
    if len(selected) != len(rows):
        raise RuntimeError(f"selection contains duplicate basenames: {path}")
    return selected


def hash_and_copy(source: BinaryIO, destination: Path) -> tuple[str, int]:
    digest = hashlib.sha256()
    size = 0
    with destination.open("xb") as output:
        while True:
            block = source.read(8 * MIB)
            if not block:
                break
            output.write(block)
            digest.update(block)
            size += len(block)
    return digest.hexdigest(), size


def target_shape(width: int, height: int) -> tuple[int, int]:
    if min(width, height) < 1:
        raise RuntimeError(f"invalid source dimensions {width}x{height}")
    if height <= width:
        output_height = RESIZE_SHORT_EDGE
        output_width = round(width * RESIZE_SHORT_EDGE / height)
    else:
        output_width = RESIZE_SHORT_EDGE
        output_height = round(height * RESIZE_SHORT_EDGE / width)
    # H.264 yuv420p requires even dimensions.
    output_width -= output_width % 2
    output_height -= output_height % 2
    return output_width, output_height


def encode_h264(
    frames,
    width: int,
    height: int,
    encode_threads: int,
) -> bytes:
    import av

    output = io.BytesIO()
    parameters = (
        f"keyint={GOP}:min-keyint={GOP}:scenecut=0:open-gop=0:bframes={BFRAMES}"
    )
    with av.open(output, mode="w", format="mp4") as container:
        stream = container.add_stream(
            "libx264",
            rate=Fraction(TARGET_FPS, TEMPORAL_PHASES),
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
        stream.codec_context.thread_count = encode_threads
        for index, array in enumerate(frames):
            frame = av.VideoFrame.from_ndarray(array, format="rgb24")
            frame.pts = index
            frame.time_base = Fraction(TEMPORAL_PHASES, TARGET_FPS)
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    payload = output.getvalue()
    if not payload:
        raise RuntimeError("libx264 produced an empty MP4")
    return payload


def audit_encoded_payload(payload: bytes) -> dict[str, Any]:
    import av

    decoded = 0
    keyframes: list[int] = []
    picture_types: Counter[int] = Counter()
    timestamps: list[float] = []
    width = height = None
    with av.open(io.BytesIO(payload), mode="r") as container:
        if not container.streams.video:
            raise RuntimeError("encoded payload has no video stream")
        stream = container.streams.video[0]
        codec = str(stream.codec_context.name)
        rate = stream.average_rate or stream.base_rate or stream.guessed_rate
        for frame in container.decode(stream):
            if frame.pts is None:
                raise RuntimeError("encoded frame has no PTS")
            if frame.key_frame:
                keyframes.append(decoded)
            picture_types[int(frame.pict_type)] += 1
            width, height = int(frame.width), int(frame.height)
            timestamps.append(float(frame.pts * stream.time_base))
            decoded += 1
    gaps = [right - left for left, right in zip(keyframes, keyframes[1:])]
    expected_rate = Fraction(TARGET_FPS, TEMPORAL_PHASES)
    expected_timestamps = [index / float(expected_rate) for index in range(STORED_FRAMES)]
    if (
        codec != "h264"
        or decoded != STORED_FRAMES
        or rate is None
        or Fraction(rate) != expected_rate
        or len(timestamps) != len(expected_timestamps)
        or any(
            not math.isclose(actual, expected, rel_tol=1e-9, abs_tol=1e-9)
            for actual, expected in zip(timestamps, expected_timestamps)
        )
        or not keyframes
        or keyframes[0] != 0
        or (gaps and max(gaps) > GOP)
        or picture_types.get(3, 0)
    ):
        raise RuntimeError(
            "encoded payload contract failed: "
            f"codec={codec}, frames={decoded}, keyframes={keyframes}, "
            f"picture_types={dict(picture_types)}"
        )
    return {
        "codec": codec,
        "decoded_frames": decoded,
        "keyframes": keyframes,
        "picture_types": dict(picture_types),
        "frame_rate": str(Fraction(rate)),
        "width": width,
        "height": height,
    }


def transcode_video(task: dict[str, Any]) -> dict[str, Any]:
    """Decode one selected source and return one blob or an explicit reject."""

    common = {
        key: task[key]
        for key in (
            "archive_index",
            "archive_member_index",
            "source",
            "source_shard",
            "source_member",
            "basename",
            "youtube_id",
            "label",
            "label_name",
            "source_video_sha256",
            "source_video_bytes",
            "historical_frame_lance_rejected",
            "historical_frame_lance_error",
        )
    }
    try:
        import av
        import numpy as np

        path = Path(task["path"])
        decode_threads = int(task["decode_threads"])
        encode_threads = int(task["encode_threads"])
        selected_frames = []
        decoded_frames = 0
        original_fps = 30.0
        output_width = output_height = None
        with av.open(str(path), mode="r") as container:
            if not container.streams.video:
                raise RuntimeError("no video stream")
            stream = container.streams.video[0]
            stream.thread_count = decode_threads
            if decode_threads > 1:
                stream.thread_type = "AUTO"
            rate = stream.average_rate or stream.base_rate or stream.guessed_rate
            if rate is not None:
                original_fps = float(rate)
            if not math.isfinite(original_fps) or original_fps <= 0:
                raise RuntimeError(f"invalid source frame rate {original_fps}")
            half_native_frame = 0.5 / original_fps
            origin = None
            for frame in container.decode(stream):
                decoded_frames += 1
                if frame.pts is None:
                    continue
                seconds = float(frame.pts * stream.time_base)
                if not math.isfinite(seconds):
                    raise RuntimeError("non-finite source timestamp")
                if origin is None:
                    origin = seconds
                if output_width is None or output_height is None:
                    output_width, output_height = target_shape(frame.width, frame.height)
                image = None
                while len(selected_frames) < SOURCE_FRAMES:
                    target = origin + len(selected_frames) / TARGET_FPS
                    if seconds + half_native_frame < target:
                        break
                    if image is None:
                        resized = frame.reformat(
                            width=output_width,
                            height=output_height,
                            format="rgb24",
                            interpolation="BILINEAR",
                        )
                        image = np.ascontiguousarray(
                            resized.to_ndarray(format="rgb24")
                        )
                    selected_frames.append(image)
                if len(selected_frames) == SOURCE_FRAMES:
                    break
        if not selected_frames or output_width is None or output_height is None:
            raise RuntimeError("decoded no timestamped target frames")
        source_selected_frames = len(selected_frames)
        padded_frames = SOURCE_FRAMES - source_selected_frames
        if padded_frames:
            selected_frames.extend([selected_frames[-1]] * padded_frames)
        payloads = [
            encode_h264(
                selected_frames[phase::TEMPORAL_PHASES],
                output_width,
                output_height,
                encode_threads,
            )
            for phase in range(TEMPORAL_PHASES)
        ]
        audits = [audit_encoded_payload(payload) for payload in payloads]
        return {
            "ok": True,
            **common,
            "source_original_fps": original_fps,
            "source_decoded_frames": decoded_frames,
            "source_selected_frames": source_selected_frames,
            "padded_frames": padded_frames,
            "width": output_width,
            "height": output_height,
            "payloads": payloads,
            "payload_audits": audits,
        }
    except Exception as error:
        return {
            "ok": False,
            **common,
            "error": f"{type(error).__name__}: {error}"[:4000],
        }


def lance_schema():
    import lance
    import pyarrow as pa

    return pa.schema(
        [
            pa.field("episode_idx", pa.int32(), nullable=False),
            pa.field("source_episode_idx", pa.int32(), nullable=False),
            pa.field("source_shard", pa.string(), nullable=False),
            pa.field("temporal_phase", pa.int8(), nullable=False),
            lance.blob_field(
                "video_blob",
                nullable=False,
                inline_size_threshold=0,
                dedicated_size_threshold=DEDICATED_BLOB_BYTES,
                pack_file_size_threshold=PACK_FILE_BYTES,
            ),
        ],
        metadata={b"format": FORMAT.encode("utf-8")},
    )


def write_lance(
    path: Path,
    source_shard: str,
    payloads: list[bytes],
    source_episode_indices: list[int],
    phases: list[int],
    full_blob_audit: bool,
) -> dict[str, Any]:
    import lance
    import pyarrow as pa

    if not (
        len(payloads) == len(source_episode_indices) == len(phases)
        and len(payloads) % TEMPORAL_PHASES == 0
    ):
        raise RuntimeError("inconsistent phase payload metadata")
    schema = lance_schema()
    table = pa.Table.from_arrays(
        [
            pa.array(range(len(payloads)), type=pa.int32()),
            pa.array(source_episode_indices, type=pa.int32()),
            pa.array([source_shard] * len(payloads), type=pa.string()),
            pa.array(phases, type=pa.int8()),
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
    if dataset.schema.names != list(LANCE_COLUMNS):
        raise RuntimeError(f"unexpected Lance schema: {dataset.schema.names}")
    if int(dataset.count_rows()) != len(payloads):
        raise RuntimeError("written Lance row count mismatch")
    metadata = dataset.to_table(
        columns=["episode_idx", "source_episode_idx", "temporal_phase"]
    )
    if metadata["episode_idx"].to_pylist() != list(range(len(payloads))):
        raise RuntimeError("Lance episode indexes are not contiguous")
    if metadata["source_episode_idx"].to_pylist() != source_episode_indices:
        raise RuntimeError("Lance source episode indexes changed")
    if metadata["temporal_phase"].to_pylist() != phases:
        raise RuntimeError("Lance temporal phases changed")
    hashes = [sha256_bytes(payload) for payload in payloads]
    checked_rows: list[int]
    if full_blob_audit:
        checked_rows = list(range(len(payloads)))
    else:
        checked_rows = sorted({0, len(payloads) - 1})
    handles = dataset.take_blobs("video_blob", indices=checked_rows)
    for row, handle in zip(checked_rows, handles):
        if handle is None:
            raise RuntimeError(f"null video blob at row {row}")
        digest = hashlib.sha256()
        size = 0
        try:
            while block := handle.read(8 * MIB):
                digest.update(block)
                size += len(block)
        finally:
            handle.close()
        if size != len(payloads[row]) or digest.hexdigest() != hashes[row]:
            raise RuntimeError(f"Lance blob byte audit failed at row {row}")
    return {
        "rows": len(payloads),
        "payload_bytes": sum(map(len, payloads)),
        "filesystem_bytes": filesystem_bytes(path),
        "blob_sha256_verified_rows": len(checked_rows),
        "hashes": hashes,
    }


def write_tsv(path: Path, fields: tuple[str, ...], rows: list[dict[str, Any]]) -> None:
    with path.open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=fields, delimiter="\t", lineterminator="\n"
        )
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fields})


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def audit_completed_part(
    part: Path,
    expected_index: int | None = None,
    verify_blob_samples: bool = True,
) -> dict[str, Any]:
    import lance

    state_path = part / "state.json"
    if not state_path.is_file():
        raise RuntimeError(f"completed part lacks state: {part}")
    state = json.loads(state_path.read_text(encoding="utf-8"))
    if (
        state.get("format") != FORMAT
        or state.get("status") != "complete"
        or (expected_index is not None and int(state.get("archive_index", -1)) != expected_index)
    ):
        raise RuntimeError(f"invalid completed part identity/status: {part}")
    retained_path = part / "retained.tsv"
    rejected_path = part / "rejected.tsv"
    if sha256_file(retained_path) != state["retained_tsv_sha256"]:
        raise RuntimeError(f"retained manifest hash mismatch: {part}")
    if sha256_file(rejected_path) != state["rejected_tsv_sha256"]:
        raise RuntimeError(f"rejected manifest hash mismatch: {part}")
    retained = read_tsv(retained_path)
    rejected = read_tsv(rejected_path)
    rows = int(state["phase_rows"])
    if len(retained) != rows or len(rejected) != int(state["rejected_videos"]):
        raise RuntimeError(f"part manifest counts changed: {part}")
    if rows != int(state["successful_videos"]) * TEMPORAL_PHASES:
        raise RuntimeError(f"part phase/source count mismatch: {part}")
    if rows:
        shard_path = part / "data.lance"
        dataset = lance.dataset(str(shard_path))
        if dataset.schema.names != list(LANCE_COLUMNS) or dataset.count_rows() != rows:
            raise RuntimeError(f"part Lance schema/count mismatch: {part}")
        if verify_blob_samples:
            sample_rows = sorted({0, rows // 2, rows - 1})
            handles = dataset.take_blobs("video_blob", indices=sample_rows)
            for row, handle in zip(sample_rows, handles):
                digest = hashlib.sha256()
                size = 0
                try:
                    while block := handle.read(8 * MIB):
                        digest.update(block)
                        size += len(block)
                finally:
                    handle.close()
                expected = retained[row]
                if (
                    size != int(expected["video_bytes"])
                    or digest.hexdigest() != expected["video_sha256"]
                ):
                    raise RuntimeError(f"part blob sample mismatch: {part}, row {row}")
    elif (part / "data.lance").exists():
        raise RuntimeError(f"zero-row part unexpectedly has Lance data: {part}")
    return state


def main() -> None:
    args = parse_args()
    root = args.root.resolve()
    archive_root = (
        args.archive_root.resolve()
        if args.archive_root
        else root / "full" / "raw_archives"
    )
    output_root = (
        args.output_root.resolve()
        if args.output_root
        else root / "full" / "video_lance_fps8_crf18_gop4_b0"
    )
    metadata_root = root / "metadata"
    archive_manifest = metadata_root / "archives.tsv"
    row = manifest_row(archive_manifest, args.index)
    source = row["source"]
    source_shard = row["local_name"]
    archive = archive_root / source_shard
    expected_archive_bytes = int(row["bytes"])
    if not archive.is_file() or archive.stat().st_size != expected_archive_bytes:
        raise SystemExit(
            f"missing or size-mismatched archive {archive}: expected {expected_archive_bytes}"
        )
    selection_path = metadata_root / "selection" / f"{source}.tsv"
    selected = selection(selection_path)
    selection_sha256 = sha256_file(selection_path)
    archive_manifest_sha256 = sha256_file(archive_manifest)
    historical_state_path = root / "full" / "frame_state" / f"{args.index:04d}.json"
    historical_failures: dict[str, str] = {}
    historical_state_sha256 = None
    if historical_state_path.is_file():
        historical_state = json.loads(historical_state_path.read_text(encoding="utf-8"))
        if (
            historical_state.get("format")
            != "LeVJEPA K710 Lance shard state v1"
            or int(historical_state.get("index", -1)) != args.index
        ):
            raise RuntimeError(
                f"unexpected historical frame-Lance state: {historical_state_path}"
            )
        historical_state_sha256 = sha256_file(historical_state_path)
        for failure in historical_state.get("failures", []):
            basename = str(failure["basename"])
            if basename in historical_failures:
                raise RuntimeError(
                    f"duplicate historical failure {basename}: {historical_state_path}"
                )
            historical_failures[basename] = str(failure.get("error", ""))

    part_parent = output_root / "parts"
    part = part_parent / f"{args.index:04d}"
    if part.exists():
        state = audit_completed_part(part, args.index)
        current_historical_sha256 = (
            sha256_file(historical_state_path)
            if historical_state_path.is_file()
            else None
        )
        if (
            Path(state["archive_path"]) != archive
            or archive.stat().st_size != int(state["archive_bytes"])
            or state.get("archive_manifest_sha256") != archive_manifest_sha256
            or state.get("selection_manifest_sha256") != selection_sha256
            or state.get("historical_frame_lance_state_sha256")
            != current_historical_sha256
        ):
            raise RuntimeError(
                f"completed part source/selection/history identity changed: {part}"
            )
        print(
            f"already audited {part}: {state['successful_videos']} videos, "
            f"{state['phase_rows']} phase rows",
            flush=True,
        )
        return

    free = shutil.disk_usage(output_root.parent if output_root.parent.exists() else root).free
    reserve = int(args.reserve_gib * (1 << 30))
    launch_margin = 32 * (1 << 30)
    if free < reserve + launch_margin:
        raise SystemExit(
            f"capacity gate: free={free}, reserve={reserve}, "
            f"launch_margin={launch_margin}; refusing archive {args.index}"
        )

    part_parent.mkdir(parents=True, exist_ok=True)
    job_identity = os.environ.get("SLURM_JOB_ID", str(os.getpid()))
    building = part_parent / f".{args.index:04d}.building-{job_identity}"
    if building.exists():
        raise SystemExit(f"refusing stale task-owned build directory: {building}")
    building.mkdir()

    scratch_parent = args.scratch_parent.resolve() if args.scratch_parent else None
    if scratch_parent:
        scratch_parent.mkdir(parents=True, exist_ok=True)
    scratch = Path(
        tempfile.mkdtemp(prefix=f"k710-video-{args.index:04d}-", dir=scratch_parent)
    )
    started = time.monotonic()
    extracted_tasks: list[dict[str, Any]] = []
    tar_video_count = 0
    archive_sha256 = ""
    try:
        with archive.open("rb") as raw:
            hashed = HashingReader(raw)
            with tarfile.open(fileobj=hashed, mode="r|gz") as bundle:
                for archive_member_index, member in enumerate(bundle):
                    if not member.isfile():
                        continue
                    basename = Path(member.name).name
                    if not basename.endswith(".mp4"):
                        continue
                    tar_video_count += 1
                    selection_row = selected.get(basename)
                    if selection_row is None:
                        continue
                    source_handle = bundle.extractfile(member)
                    if source_handle is None:
                        raise RuntimeError(f"cannot extract selected member {member.name}")
                    destination = scratch / (
                        f"{archive_member_index:06d}-{len(extracted_tasks):04d}.mp4"
                    )
                    with source_handle:
                        video_sha256, video_bytes = hash_and_copy(
                            source_handle, destination
                        )
                    if video_bytes != member.size:
                        raise RuntimeError(f"tar member size mismatch: {member.name}")
                    extracted_tasks.append(
                        {
                            "path": str(destination),
                            "archive_index": args.index,
                            "archive_member_index": archive_member_index,
                            "source": source,
                            "source_shard": source_shard,
                            "source_member": member.name,
                            "basename": basename,
                            "youtube_id": selection_row["youtube_id"],
                            "label": int(selection_row["label"]),
                            "label_name": selection_row["label_name"],
                            "source_video_sha256": video_sha256,
                            "source_video_bytes": video_bytes,
                            "historical_frame_lance_rejected": int(
                                basename in historical_failures
                            ),
                            "historical_frame_lance_error": historical_failures.get(
                                basename, ""
                            ),
                            "decode_threads": args.decode_threads,
                            "encode_threads": args.encode_threads,
                        }
                    )
            while hashed.read(8 * MIB):
                pass
            if hashed.bytes_read != expected_archive_bytes:
                raise RuntimeError(
                    f"archive stream length changed: {hashed.bytes_read} != "
                    f"{expected_archive_bytes}"
                )
            archive_sha256 = hashed.digest.hexdigest()
        print(
            f"archive={args.index} source={source} tar_videos={tar_video_count} "
            f"selected_members={len(extracted_tasks)}",
            flush=True,
        )

        context = mp.get_context("spawn")
        if args.workers == 1:
            results = [transcode_video(task) for task in extracted_tasks]
        else:
            with context.Pool(min(args.workers, max(1, len(extracted_tasks)))) as pool:
                results = list(pool.imap(transcode_video, extracted_tasks, chunksize=1))

        payloads: list[bytes] = []
        source_episode_indices: list[int] = []
        phases: list[int] = []
        retained: list[dict[str, Any]] = []
        rejected: list[dict[str, Any]] = []
        padded_videos = 0
        padded_frames = 0
        successful_videos = 0
        payload_audits: list[dict[str, Any]] = []
        for result in results:
            if not result["ok"]:
                rejected.append(
                    {
                        "dataset": "k710",
                        "reason_kind": "media_rejected",
                        "archive_index": result["archive_index"],
                        "archive_member_index": result["archive_member_index"],
                        "source_split": result["source"],
                        "source_shard": result["source_shard"],
                        "basename": result["basename"],
                        "youtube_id": result["youtube_id"],
                        "label": result["label"],
                        "label_name": result["label_name"],
                        "source_member": result["source_member"],
                        "source_video_sha256": result["source_video_sha256"],
                        "source_video_bytes": result["source_video_bytes"],
                        "historical_frame_lance_rejected": result[
                            "historical_frame_lance_rejected"
                        ],
                        "historical_frame_lance_error": result[
                            "historical_frame_lance_error"
                        ],
                        "error": result["error"],
                    }
                )
                print(
                    f"rejected {result['source_member']}: {result['error']}",
                    flush=True,
                )
                continue
            local_source_episode = successful_videos
            successful_videos += 1
            if int(result["padded_frames"]):
                padded_videos += 1
                padded_frames += int(result["padded_frames"])
            for phase, payload in enumerate(result["payloads"]):
                row_index = len(payloads)
                payloads.append(payload)
                source_episode_indices.append(local_source_episode)
                phases.append(phase)
                retained.append(
                    {
                        "dataset": "k710",
                        "selection_index": row_index,
                        "source_split": result["source"],
                        "source_shard": result["source_shard"],
                        "row_index": row_index,
                        "video_id": (
                            f"{Path(result['basename']).stem}-a{args.index:04d}-"
                            f"m{int(result['archive_member_index']):06d}-p{phase}"
                        ),
                        "label": result["label"],
                        "source_member": result["source_member"],
                        "video_sha256": sha256_bytes(payload),
                        "video_bytes": len(payload),
                        "start_seconds": 0.0,
                        "step_seconds": TEMPORAL_PHASES / TARGET_FPS,
                        "source_fps": TARGET_FPS / TEMPORAL_PHASES,
                        "decoded_frames": STORED_FRAMES,
                        "duration_seconds": SOURCE_FRAMES / TARGET_FPS,
                        "logical_frames": STORED_FRAMES,
                        "height": result["height"],
                        "width": result["width"],
                        "codec": "h264",
                        "shard": f"parts/{args.index:04d}/data.lance",
                        "archive_index": args.index,
                        "archive_member_index": result["archive_member_index"],
                        "source_episode_index": local_source_episode,
                        "temporal_phase": phase,
                        "source_phase_offset_seconds": phase / TARGET_FPS,
                        "basename": result["basename"],
                        "youtube_id": result["youtube_id"],
                        "label_name": result["label_name"],
                        "source_video_sha256": result["source_video_sha256"],
                        "source_video_bytes": result["source_video_bytes"],
                        "source_original_fps": result["source_original_fps"],
                        "source_decoded_frames": result["source_decoded_frames"],
                        "source_selected_frames": result["source_selected_frames"],
                        "padded_frames": result["padded_frames"],
                        "historical_frame_lance_rejected": result[
                            "historical_frame_lance_rejected"
                        ],
                        "historical_frame_lance_error": result[
                            "historical_frame_lance_error"
                        ],
                    }
                )
            if len(payload_audits) < 2:
                payload_audits.extend(result["payload_audits"])

        lance_audit: dict[str, Any]
        if payloads:
            lance_audit = write_lance(
                building / "data.lance",
                source_shard,
                payloads,
                source_episode_indices,
                phases,
                args.full_blob_audit,
            )
            expected_hashes = [row["video_sha256"] for row in retained]
            if lance_audit.pop("hashes") != expected_hashes:
                raise RuntimeError("Lance payload hashes differ from retained manifest")
        else:
            lance_audit = {
                "rows": 0,
                "payload_bytes": 0,
                "filesystem_bytes": 0,
                "blob_sha256_verified_rows": 0,
            }
        write_tsv(building / "retained.tsv", RETAINED_FIELDS, retained)
        write_tsv(building / "rejected.tsv", REJECT_FIELDS, rejected)
        if len(extracted_tasks) != successful_videos + len(rejected):
            raise RuntimeError("selected member accounting mismatch")
        state = {
            "format": FORMAT,
            "catalog_format": CATALOG_FORMAT,
            "status": "complete",
            "archive_index": args.index,
            "source": source,
            "source_shard": source_shard,
            "archive_path": str(archive),
            "archive_bytes": expected_archive_bytes,
            "archive_sha256": archive_sha256,
            "archive_manifest": str(archive_manifest),
            "archive_manifest_sha256": archive_manifest_sha256,
            "selection_manifest": str(selection_path),
            "selection_manifest_sha256": selection_sha256,
            "historical_frame_lance_state": (
                str(historical_state_path) if historical_state_path.is_file() else None
            ),
            "historical_frame_lance_state_sha256": historical_state_sha256,
            "historical_frame_lance_rejected_videos": len(historical_failures),
            "historical_rejections_seen": sum(
                int(task["historical_frame_lance_rejected"])
                for task in extracted_tasks
            ),
            "historical_rejections_accepted_now": sum(
                int(result["historical_frame_lance_rejected"])
                for result in results
                if result["ok"]
            ),
            "historical_rejections_rejected_now": sum(
                int(result["historical_frame_lance_rejected"])
                for result in results
                if not result["ok"]
            ),
            "tar_video_count": tar_video_count,
            "selected_members_seen": len(extracted_tasks),
            "successful_videos": successful_videos,
            "rejected_videos": len(rejected),
            "padded_videos": padded_videos,
            "padded_source_frames": padded_frames,
            "phase_rows": len(retained),
            "payload_bytes": int(lance_audit["payload_bytes"]),
            "lance_filesystem_bytes": int(lance_audit["filesystem_bytes"]),
            "blob_sha256_verified_rows": int(
                lance_audit["blob_sha256_verified_rows"]
            ),
            "retained_tsv": "retained.tsv",
            "retained_tsv_sha256": sha256_file(building / "retained.tsv"),
            "rejected_tsv": "rejected.tsv",
            "rejected_tsv_sha256": sha256_file(building / "rejected.tsv"),
            "part_relative": f"parts/{args.index:04d}",
            "lance_relative": (
                f"parts/{args.index:04d}/data.lance" if payloads else None
            ),
            "parameters": {
                "source_semantic_fps": SOURCE_SEMANTIC_FPS,
                "source_temporal_stride": SOURCE_TEMPORAL_STRIDE,
                "training_temporal_stride": 1,
                "source_target_fps": TARGET_FPS,
                "source_frames": SOURCE_FRAMES,
                "temporal_phases": TEMPORAL_PHASES,
                "source_phase_offsets_seconds": [
                    phase / TARGET_FPS for phase in range(TEMPORAL_PHASES)
                ],
                "stored_fps": TARGET_FPS / TEMPORAL_PHASES,
                "stored_frames": STORED_FRAMES,
                "resize_short_edge": RESIZE_SHORT_EDGE,
                "codec": "libx264",
                "crf": CRF,
                "preset": PRESET,
                "gop": GOP,
                "bframes": BFRAMES,
                "closed_gop": True,
                "scenecut": False,
                "pixel_format": "yuv420p",
                "short_video_policy": "repeat final sampled frame to 64",
                "timestamp_policy": "nearest decoded frame at 8-fps targets",
            },
            "payload_audits": payload_audits[:2],
            "elapsed_seconds": time.monotonic() - started,
            "completed_at_unix": time.time(),
            "verification": (
                "archive exact length+SHA256 and gzip stream; source-member SHA256; "
                "decode/timestamp sampling; H264 frame/GOP/B-frame audit; exact Lance "
                "schema/order; encoded blob byte SHA256 readback"
            ),
        }
        (building / "state.json").write_bytes(canonical_json(state))
        if part.exists():
            raise RuntimeError(f"part appeared during build: {part}")
        building.rename(part)
        audited = audit_completed_part(part, args.index)
        print(
            json.dumps(
                {
                    key: audited[key]
                    for key in (
                        "archive_index",
                        "selected_members_seen",
                        "successful_videos",
                        "rejected_videos",
                        "padded_videos",
                        "phase_rows",
                        "payload_bytes",
                        "elapsed_seconds",
                    )
                },
                indent=2,
            ),
            flush=True,
        )
        print(f"published {part}", flush=True)
    except BaseException:
        print(f"build failed; preserving diagnostic directory {building}", flush=True)
        raise
    finally:
        if scratch.exists():
            shutil.rmtree(scratch)


if __name__ == "__main__":
    main()
