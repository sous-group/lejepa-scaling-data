#!/usr/bin/env python3
"""Build fully audited robotics video-Lance parts from local staged media."""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import multiprocessing as mp
import os
from pathlib import Path, PurePosixPath
import shutil
import sys
import tarfile
import tempfile
from typing import Any, Iterable

try:
    from scripts import build_bvd_video_lance as bvd
    from scripts import build_ssv2_full_video_lance_shard as media
    from scripts import indexed_h264
except ModuleNotFoundError:
    import build_bvd_video_lance as bvd
    import build_ssv2_full_video_lance_shard as media
    import indexed_h264


FORMAT = "LeVJEPA robotics 8fps flex64max96 PTS-nearest no-pad indexed H.264 Lance part v1"
OUTPUT_NAME = bvd.OUTPUT_NAME
SOURCE_ID_STRIDE = 1 << 16
MAX_SOURCE_ID = (1 << 31) - 1
DEFAULT_CONTEXT_FRAMES = 16


def canonical_hash(value: Any) -> str:
    return hashlib.sha256(media.canonical_json(value)).hexdigest()


def output_root(root: Path) -> Path:
    return root / "full" / OUTPUT_NAME


def part_path(root: Path, index: int) -> Path:
    return output_root(root) / "parts" / f"{index:06d}"


def source_id(part_index: int, local_index: int) -> int:
    if part_index < 0 or not 0 <= local_index < SOURCE_ID_STRIDE:
        raise RuntimeError(
            f"source ID layout overflow: part={part_index} local={local_index}"
        )
    result = part_index * SOURCE_ID_STRIDE + local_index
    if result > MAX_SOURCE_ID:
        raise RuntimeError(f"source ID exceeds int32: {result}")
    return result


def parent_for_member(dataset: str, member: str) -> str:
    path = PurePosixPath(member)
    parts = path.parts
    if dataset == "agibot_world_beta":
        if "videos" in parts:
            cut = parts.index("videos")
            return "/".join(parts[:cut])
        if len(parts) > 1:
            return "/".join(parts[:-1])
    if dataset == "egocentric_100k":
        return path.stem
    if dataset == "droid":
        return path.stem
    return str(path.with_suffix(""))


def _finish_records(
    records: list[dict[str, Any]],
    *,
    dataset: str,
    parent_id: str,
    source_member: str,
) -> list[dict[str, Any]]:
    if not records:
        raise RuntimeError(f"source produced no records: {source_member}")
    source_duration = float(records[0]["source_duration_seconds"])
    for record in records:
        record.update(
            dataset=dataset,
            source_split="full",
            source_shard=source_member.split(":", 1)[0],
            parent_video_id=parent_id,
            parent_webpage_url="",
            source_scene_start_seconds=0.0,
            source_scene_end_seconds=source_duration,
        )
    return records


def _convert_tar_video(task: tuple[Any, ...]) -> list[dict[str, Any]]:
    (
        archive,
        offset,
        size,
        dataset,
        video_id,
        parent_id,
        selection,
        member,
        source_shard,
    ) = task
    payload = bvd.read_archive_range(Path(archive), int(offset), int(size))
    try:
        records = bvd.process_source(
            Path(f"{archive}:{member}"),
            video_id=str(video_id),
            source_selection_index=int(selection),
            source_shard=str(source_shard),
            source_member=str(member),
            metadata={"parent_video_id": str(parent_id)},
            source_video_sha256=media.sha256_bytes(payload),
            source_video_bytes=len(payload),
            source_payload=payload,
        )
    except Exception as error:
        raise RuntimeError(
            f"robotics source conversion failed: {source_shard}:{member} "
            f"selection={selection} bytes={len(payload)}: {error}"
        ) from error
    return _finish_records(
        records,
        dataset=str(dataset),
        parent_id=str(parent_id),
        source_member=f"{source_shard}:{member}",
    )


def _convert_file_video(task: tuple[Any, ...]) -> list[dict[str, Any]]:
    path, dataset, video_id, parent_id, selection, relative = task
    records = bvd.process_source(
        Path(path),
        video_id=str(video_id),
        source_selection_index=int(selection),
        source_shard=str(relative),
        source_member=str(relative),
        metadata={"parent_video_id": str(parent_id)},
    )
    return _finish_records(
        records,
        dataset=str(dataset),
        parent_id=str(parent_id),
        source_member=str(relative),
    )


def _zarr_image_keys(group: Any) -> list[str]:
    features = dict(group.attrs.get("features", {}))
    result = [
        str(key)
        for key, value in features.items()
        if str(key).startswith("images.")
        and isinstance(value, dict)
        and str(value.get("dtype", "")).lower() == "jpeg"
    ]
    if not result:
        result = [str(key) for key in group.array_keys() if str(key).startswith("images.")]
    return sorted(result)


def inventory_zarr(root: Path, episode_hash: str) -> list[dict[str, Any]]:
    import zarr

    group = zarr.open_group(str(root), mode="r")
    fps = float(group.attrs.get("fps", 0))
    total_frames = int(group.attrs.get("total_frames", 0))
    if not math.isfinite(fps) or fps <= 0 or total_frames < 1:
        raise RuntimeError(f"invalid EgoVerse timing metadata: {root}")
    keys = _zarr_image_keys(group)
    if not keys:
        raise RuntimeError(f"EgoVerse episode has no JPEG camera stream: {root}")
    result = []
    for key in keys:
        array = group[key]
        if int(array.shape[0]) < total_frames:
            raise RuntimeError(
                f"EgoVerse image stream shorter than metadata: {root}:{key}"
            )
        result.append(
            {
                "episode_hash": episode_hash,
                "image_key": key,
                "fps": fps,
                "total_frames": total_frames,
            }
        )
    return result


def _resize_rgb(frame: Any, width: int, height: int) -> Any:
    import av
    import numpy as np

    return np.ascontiguousarray(
        av.VideoFrame.from_ndarray(frame, format="rgb24")
        .reformat(
            width=width,
            height=height,
            format="rgb24",
            interpolation="BILINEAR",
        )
        .to_ndarray()
    )


def _convert_zarr_video(task: tuple[Any, ...]) -> list[dict[str, Any]]:
    import simplejpeg
    import zarr

    (
        episode_path,
        dataset,
        episode_hash,
        image_key,
        fps,
        total_frames,
        selection,
        relative,
    ) = task
    group = zarr.open_group(str(episode_path), mode="r")
    array = group[str(image_key)]
    fps = float(fps)
    total_frames = int(total_frames)
    target_count = int(math.ceil(total_frames * media.TARGET_FPS / fps - 1e-12))
    if target_count < 1:
        raise RuntimeError(f"EgoVerse stream has no 8-fps target frames: {relative}")
    indices = [
        min(total_frames - 1, int(math.floor(i * fps / media.TARGET_FPS + 0.5)))
        for i in range(target_count)
    ]
    selected_sha = hashlib.sha256()
    selected_bytes = 0
    block_lengths = bvd.flexible_block_lengths(target_count)
    width = height = 0
    records: list[dict[str, Any]] = []
    start = 0
    video_id = f"{dataset}/{episode_hash}/{image_key}"
    target_cursor = 0
    for chunk_index, block_length in enumerate(block_lengths):
        block_indices = indices[target_cursor : target_cursor + block_length]
        encoded = array.get_orthogonal_selection((block_indices,))
        chunk: list[Any] = []
        for payload in encoded:
            payload = bytes(payload)
            selected_sha.update(payload)
            selected_bytes += len(payload)
            frame = simplejpeg.decode_jpeg(payload, colorspace="RGB")
            if width == 0:
                source_height, source_width = frame.shape[:2]
                width, height = bvd.target_shape(source_width, source_height)
            chunk.append(_resize_rgb(frame, width, height))
        if len(chunk) != block_length:
            raise RuntimeError(f"EgoVerse target partition changed: {relative}")
        record = bvd._encode_chunk(
            chunk,
            source_scene_id=video_id,
            parent_video_id=str(episode_hash),
            parent_webpage_url="",
            source_scene_index=0,
            source_scene_start_seconds=0.0,
            source_scene_end_seconds=total_frames / fps,
            source_selection_index=int(selection),
            chunk_index=chunk_index,
            source_chunk_start_frame=start,
            source_shard=str(relative),
            source_member=f"{relative}:{image_key}",
            # These two provenance values are finalized after every selected
            # source JPEG has been consumed. They do not affect H.264 encoding.
            source_video_sha256="0" * 64,
            source_video_bytes=0,
            width=width,
            height=height,
        )
        records.append(record)
        start += len(chunk)
        target_cursor += len(chunk)
    if target_cursor != target_count:
        raise RuntimeError(f"EgoVerse target coverage changed: {relative}")

    duration = total_frames / fps
    for record in records:
        record.update(
            dataset=dataset,
            source_split="full",
            source_codec="jpeg-zarr-v3",
            source_average_fps=fps,
            source_decoded_frames=total_frames,
            source_duration_seconds=duration,
            source_logical_frames_8fps=target_count,
            source_video_chunk_count=len(records),
            source_first_pts_seconds=0.0,
            source_last_pts_seconds=(total_frames - 1) / fps,
            source_timeline_end_seconds=duration,
            source_timeline_end_method="zarr_total_frames/fps",
            source_irregular_timestamps=False,
            source_video_sha256=selected_sha.hexdigest(),
            source_video_bytes=selected_bytes,
        )
    return _finish_records(
        records,
        dataset=str(dataset),
        parent_id=str(episode_hash),
        source_member=f"{relative}:{image_key}",
    )


def tar_tasks(
    archive: Path,
    *,
    dataset: str,
    part_index: int,
    source_name: str,
) -> list[tuple[Any, ...]]:
    with tarfile.open(archive) as bundle:
        members = [
            member
            for member in bundle.getmembers()
            if member.isfile() and member.name.lower().endswith(".mp4")
        ]
    members.sort(key=lambda member: member.name)
    if not members:
        raise RuntimeError(f"source TAR contains no MP4: {archive}")
    if len(members) >= SOURCE_ID_STRIDE:
        raise RuntimeError(f"source TAR has too many videos: {archive}")
    result = []
    for local_index, member in enumerate(members):
        parent = parent_for_member(dataset, member.name)
        video_id = f"{dataset}/{source_name}/{PurePosixPath(member.name).with_suffix('')}"
        result.append(
            (
                str(archive),
                int(member.offset_data),
                int(member.size),
                dataset,
                video_id,
                parent,
                source_id(part_index, local_index),
                member.name,
                source_name,
            )
        )
    return result


def file_tasks(
    media_root: Path,
    entry: dict[str, Any],
    *,
    dataset: str,
    part_index: int,
) -> list[tuple[Any, ...]]:
    rows = sorted(entry["files"], key=lambda item: item["path"])
    if not rows or len(rows) >= SOURCE_ID_STRIDE:
        raise RuntimeError("invalid staged video-file batch size")
    result = []
    for local_index, item in enumerate(rows):
        relative = str(item["path"])
        path = media_root / relative
        if not path.is_file() or path.stat().st_size != int(item["size"]):
            raise RuntimeError(f"staged source file changed: {path}")
        parent = parent_for_member(dataset, relative)
        view = str(item.get("view", Path(relative).parent.name))
        video_id = f"{dataset}/{parent}/{view}"
        result.append(
            (
                str(path),
                dataset,
                video_id,
                parent,
                source_id(part_index, local_index),
                relative,
            )
        )
    return result


def zarr_tasks(
    media_root: Path,
    entry: dict[str, Any],
    *,
    dataset: str,
    part_index: int,
) -> list[tuple[Any, ...]]:
    inventories: list[tuple[str, Path, dict[str, Any], str]] = []
    for episode in sorted(entry["episodes"], key=lambda item: item["episode_hash"]):
        episode_hash = str(episode["episode_hash"])
        path = media_root / episode_hash
        relative = str(episode["zarr_processed_path"])
        if not path.is_dir():
            raise RuntimeError(f"staged EgoVerse episode is absent: {path}")
        for stream in inventory_zarr(path, episode_hash):
            inventories.append((episode_hash, path, stream, relative))
    if not inventories or len(inventories) >= SOURCE_ID_STRIDE:
        raise RuntimeError("invalid EgoVerse staged batch size")
    result = []
    for local_index, (episode_hash, path, stream, relative) in enumerate(inventories):
        result.append(
            (
                str(path),
                dataset,
                episode_hash,
                stream["image_key"],
                stream["fps"],
                stream["total_frames"],
                source_id(part_index, local_index),
                relative,
            )
        )
    return result


def validate_rows(
    rows: list[dict[str, Any]],
    *,
    part_index: int,
    sources: int,
    rejected_source_ids: set[int] | None = None,
) -> None:
    if not rows or sources < 1:
        raise RuntimeError("empty robotics conversion part")
    grouped: dict[int, list[dict[str, Any]]] = {}
    seen_selection: set[int] = set()
    for row in rows:
        source = int(row["source_selection_index"])
        grouped.setdefault(source, []).append(row)
        selection = int(row["selection_index"])
        if selection in seen_selection:
            raise RuntimeError("duplicate robotics selection index")
        seen_selection.add(selection)
        encoded = int(row["encoded_frames"])
        if not 1 <= encoded <= bvd.MAX_BLOCK_FRAMES:
            raise RuntimeError("robotics physical blob length is outside [1, 96]")
        if int(row["padding_frames"]) != 0:
            raise RuntimeError("robotics no-padding contract changed")
    all_sources = {source_id(part_index, index) for index in range(sources)}
    rejected_source_ids = rejected_source_ids or set()
    if not rejected_source_ids <= all_sources:
        raise RuntimeError("robotics rejected source IDs are outside the staged media")
    expected_sources = sorted(all_sources - rejected_source_ids)
    if sorted(grouped) != expected_sources:
        raise RuntimeError("robotics source IDs do not cover the staged media exactly")
    for source in expected_sources:
        source_rows = sorted(grouped[source], key=lambda row: int(row["source_chunk_index"]))
        logical = {int(row["source_logical_frames_8fps"]) for row in source_rows}
        if len(logical) != 1:
            raise RuntimeError("source logical length differs across chunks")
        expected = bvd.flexible_block_lengths(logical.pop())
        observed = [int(row["encoded_frames"]) for row in source_rows]
        starts = [int(row["source_chunk_start_frame"]) for row in source_rows]
        expected_starts = []
        cursor = 0
        for length in expected:
            expected_starts.append(cursor)
            cursor += length
        if observed != expected or starts != expected_starts:
            raise RuntimeError(f"source chunks are not exact and contiguous: {source}")
        if [int(row["source_chunk_index"]) for row in source_rows] != list(range(len(expected))):
            raise RuntimeError(f"source chunk indexes changed: {source}")


def convert_part(
    *,
    root: Path,
    plan: dict[str, Any],
    plan_sha256: str,
    index: int,
    media_root: Path,
    workers: int,
) -> dict[str, Any]:
    dataset = str(plan["dataset"])
    entry = plan["files"][index]
    destination = part_path(root, index)
    if destination.exists():
        return verify_part(root, plan, plan_sha256, index)

    kind = str(entry["kind"])
    if kind == "hf_tar":
        archive = media_root / Path(entry["rfilename"]).name
        if not archive.is_file() or archive.stat().st_size != int(entry["bytes"]):
            raise RuntimeError(f"staged source TAR changed: {archive}")
        tasks = tar_tasks(
            archive,
            dataset=dataset,
            part_index=index,
            source_name=str(entry["rfilename"]),
        )
        convert_fn = _convert_tar_video
    elif kind == "hf_files":
        tasks = file_tasks(
            media_root, entry, dataset=dataset, part_index=index
        )
        convert_fn = _convert_file_video
    elif kind == "egoverse_zarr_batch":
        tasks = zarr_tasks(
            media_root, entry, dataset=dataset, part_index=index
        )
        convert_fn = _convert_zarr_video
    else:
        raise RuntimeError(f"unsupported robotics source kind: {kind}")

    input_source_videos = len(tasks)
    rejected_sources = []
    if kind == "hf_tar":
        retained_tasks = []
        for task in tasks:
            if int(task[2]) == 0:
                rejected_sources.append(
                    {
                        "source_selection_index": int(task[6]),
                        "video_id": str(task[4]),
                        "parent_video_id": str(task[5]),
                        "source_member": str(task[7]),
                        "source_shard": str(task[8]),
                        "source_video_bytes": 0,
                        "source_video_sha256": media.sha256_bytes(b""),
                        "reason": "empty_mp4",
                    }
                )
            else:
                retained_tasks.append(task)
        tasks = retained_tasks
    if not tasks:
        raise RuntimeError(f"source part has no nonempty video: {index}")
    rejected_source_ids = {
        int(item["source_selection_index"]) for item in rejected_sources
    }
    if rejected_sources:
        print(f"part={index} rejected_empty_mp4={len(rejected_sources)}", flush=True)

    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=f".{index:06d}-building-", dir=destination.parent
    ) as staging_text:
        staging = Path(staging_text)
        rows: list[dict[str, Any]] = []
        with mp.get_context("fork" if sys.platform == "linux" else "spawn").Pool(
            min(max(1, workers), len(tasks))
        ) as pool:
            for converted, records in enumerate(
                pool.imap_unordered(convert_fn, tasks, chunksize=1), start=1
            ):
                rows.extend(records)
                if converted % 25 == 0 or converted == len(tasks):
                    print(
                        f"part={index} converted={converted}/{len(tasks)} rows={len(rows)}",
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
            part_index=index,
            sources=input_source_videos,
            rejected_source_ids=rejected_source_ids,
        )
        relative = str(destination.relative_to(output_root(root)) / "shard.lance")
        for row_index, row in enumerate(rows):
            row.update(row_index=row_index, shard=relative)
        audit = bvd.write_and_audit_shard(staging / "shard.lance", rows)
        retained = bvd.retained_tsv_bytes(rows)
        media.atomic_bytes(staging / "retained.tsv", retained)
        files = {"retained.tsv": media.sha256_bytes(retained)}
        if rejected_sources:
            rejected = media.canonical_json(rejected_sources)
            media.atomic_bytes(staging / "rejected_sources.json", rejected)
            files["rejected_sources.json"] = media.sha256_bytes(rejected)
        encoded_frames = sum(int(row["encoded_frames"]) for row in rows)
        state = {
            "format": FORMAT,
            "status": "complete",
            "dataset": dataset,
            "repository": plan["repository"],
            "revision": plan["revision"],
            "plan_sha256": plan_sha256,
            "index": index,
            "source_entry_sha256": canonical_hash(entry),
            "source_bytes": int(entry.get("bytes", 0)),
            "source_videos": len(tasks),
            "input_source_videos": input_source_videos,
            "rejected_source_videos": len(rejected_sources),
            "parameters": {
                **bvd.production_parameters(),
                "dataset": dataset,
                "source_id_layout": f"part_index*{SOURCE_ID_STRIDE}+local_video_index",
            },
            "output": {
                **audit,
                "encoded_frames": encoded_frames,
                "duration_hours": encoded_frames / media.TARGET_FPS / 3600.0,
            },
            "files": files,
        }
        media.atomic_bytes(staging / "state.json", media.canonical_json(state))
        # TemporaryDirectory is intentionally private (0700). The published
        # immutable part must inherit the workspace's g-lewm collaboration
        # contract instead of retaining that private top-level mode.
        os.chmod(staging, 0o2775)
        os.rename(staging, destination)
        for row in rows:
            row.pop("payload", None)
            row.pop("_encode_audit", None)
    return verify_part(root, plan, plan_sha256, index)


def rejected_sources_for_part(
    part: Path, state: dict[str, Any]
) -> list[dict[str, Any]]:
    count = int(state.get("rejected_source_videos", 0))
    retained_count = int(state["source_videos"])
    if int(state.get("input_source_videos", retained_count + count)) != retained_count + count:
        raise RuntimeError(f"robotics input/rejected source count changed: {part}")
    if count == 0:
        return []
    path = part / "rejected_sources.json"
    if media.sha256_file(path) != state["files"].get("rejected_sources.json"):
        raise RuntimeError(f"robotics rejected source manifest changed: {part}")
    rejected = json.loads(path.read_text())
    if len(rejected) != count or len({int(item["source_selection_index"]) for item in rejected}) != count:
        raise RuntimeError(f"robotics rejected source count changed: {part}")
    for item in rejected:
        if (
            item.get("reason") != "empty_mp4"
            or int(item.get("source_video_bytes", -1)) != 0
            or item.get("source_video_sha256") != media.sha256_bytes(b"")
            or not item.get("source_member")
        ):
            raise RuntimeError(f"invalid robotics source rejection: {part}")
    return rejected


def verify_part(
    root: Path,
    plan: dict[str, Any],
    plan_sha256: str,
    index: int,
) -> dict[str, Any]:
    import lance

    entry = plan["files"][index]
    part = part_path(root, index)
    state = json.loads((part / "state.json").read_text())
    if (
        state.get("format") != FORMAT
        or state.get("status") != "complete"
        or state.get("dataset") != plan["dataset"]
        or state.get("repository") != plan["repository"]
        or state.get("revision") != plan["revision"]
        or state.get("plan_sha256") != plan_sha256
        or int(state.get("index", -1)) != index
        or state.get("source_entry_sha256") != canonical_hash(entry)
    ):
        raise RuntimeError(f"robotics part identity changed: {part}")
    if media.sha256_file(part / "retained.tsv") != state["files"]["retained.tsv"]:
        raise RuntimeError(f"robotics retained metadata changed: {part}")
    rows = bvd.read_rows(part / "retained.tsv")
    rejected_sources = rejected_sources_for_part(part, state)
    validate_rows(
        rows,
        part_index=index,
        sources=int(state["source_videos"]) + len(rejected_sources),
        rejected_source_ids={int(item["source_selection_index"]) for item in rejected_sources},
    )
    dataset = lance.dataset(str(part / "shard.lance"))
    if dataset.schema != bvd.lance_schema() or dataset.count_rows() != len(rows):
        raise RuntimeError(f"robotics Lance schema/row count changed: {part}")
    stored_rows = dataset.to_table(columns=list(bvd.LANCE_FIELDS[:-1])).to_pylist()
    if len(stored_rows) != len(rows):
        raise RuntimeError(f"robotics indexed metadata changed: {part}")
    verified_bytes = 0
    for start in range(0, len(rows), 32):
        batch = rows[start : start + 32]
        stored_batch = stored_rows[start : start + len(batch)]
        handles = dataset.take_blobs("h264", indices=list(range(start, start + len(batch))))
        for row, stored, handle in zip(batch, stored_batch, handles, strict=True):
            if handle is None:
                raise RuntimeError("missing robotics H.264 blob")
            for field in (
                "selection_index",
                "source_selection_index",
                "source_chunk_index",
                "source_chunk_start_frame",
                "encoded_frames",
                "width",
                "height",
            ):
                if int(row[field]) != int(stored[field]):
                    raise RuntimeError(f"robotics stored metadata changed: {field}")
            for field in ("source_scene_id", "parent_video_id", "video_id"):
                if row[field] != stored[field]:
                    raise RuntimeError(f"robotics stored metadata changed: {field}")
            indexed_h264.validate_index(
                stored,
                payload_bytes=int(row["video_bytes"]),
                expected_gop=bvd.GOP,
                minimum_frames=1,
            )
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
            if size != int(row["video_bytes"]) or digest.hexdigest() != row["video_sha256"]:
                raise RuntimeError(f"robotics blob hash changed: {row['video_id']}")
            verified_bytes += size
    if verified_bytes != int(state["output"]["payload_bytes"]):
        raise RuntimeError(f"robotics verified payload byte count changed: {part}")
    return state


def finalize(root: Path, plan_path: Path) -> dict[str, Any]:
    plan = json.loads(plan_path.read_text())
    plan_sha256 = media.sha256_file(plan_path)
    output = output_root(root)
    output.mkdir(parents=True, exist_ok=True)
    retained_path = output / "retained.tsv"
    temporary = retained_path.with_suffix(".tsv.tmp")
    shards = []
    rejected_sources = []
    totals = {
        "records": 0,
        "source_videos": 0,
        "encoded_frames": 0,
        "payload_bytes": 0,
        "lance_filesystem_bytes": 0,
        "input_source_videos": 0,
        "rejected_source_videos": 0,
    }
    header: str | None = None
    with temporary.open("w", encoding="utf-8", newline="") as destination:
        for index, entry in enumerate(plan["files"]):
            state = json.loads((part_path(root, index) / "state.json").read_text())
            if (
                state.get("status") != "complete"
                or state.get("plan_sha256") != plan_sha256
                or state.get("source_entry_sha256") != canonical_hash(entry)
            ):
                raise RuntimeError(f"cannot finalize invalid part {index}")
            receipt = root / "streaming" / "receipts" / f"{index:06d}.json"
            if not receipt.is_file():
                raise RuntimeError(f"cannot finalize part without deletion receipt: {index}")
            part_rejections = rejected_sources_for_part(part_path(root, index), state)
            rejected_sources.extend(part_rejections)
            with (part_path(root, index) / "retained.tsv").open(encoding="utf-8") as source:
                first = source.readline()
                if header is None:
                    header = first
                    destination.write(first)
                elif first != header:
                    raise RuntimeError(f"retained TSV header changed in part {index}")
                shutil.copyfileobj(source, destination, length=8 * media.MIB)
            rows = int(state["output"]["rows"])
            shards.append(
                {
                    "index": index,
                    "path": str(part_path(root, index).relative_to(output) / "shard.lance"),
                    "rows": rows,
                    "global_start": totals["records"],
                    "source_videos": int(state["source_videos"]),
                }
            )
            totals["records"] += rows
            totals["source_videos"] += int(state["source_videos"])
            totals["input_source_videos"] += int(state["source_videos"]) + len(part_rejections)
            totals["rejected_source_videos"] += len(part_rejections)
            for field in ("encoded_frames", "payload_bytes", "lance_filesystem_bytes"):
                totals[field] += int(state["output"][field])
        destination.flush()
        os.fsync(destination.fileno())
    os.replace(temporary, retained_path)
    retained_sha256 = media.sha256_file(retained_path)
    rejected_bytes = media.canonical_json(rejected_sources)
    media.atomic_bytes(output / "rejected_sources.json", rejected_bytes)
    parameters = {
        **bvd.production_parameters(),
        "dataset": plan["dataset"],
        "source_id_layout": f"part_index*{SOURCE_ID_STRIDE}+local_video_index",
        "source_plan": str(plan_path),
        "source_plan_sha256": plan_sha256,
    }
    catalog = {
        "format": media.CATALOG_FORMAT,
        "dataset": plan["dataset"],
        "records": totals["records"],
        "source_videos": totals["source_videos"],
        "rejected_records": totals["rejected_source_videos"],
        "input_source_videos": totals["input_source_videos"],
        "rejected_source_videos": totals["rejected_source_videos"],
        "rejected_sources": "rejected_sources.json",
        "rejected_sources_sha256": media.sha256_bytes(rejected_bytes),
        "retained_tsv": "retained.tsv",
        "retained_tsv_sha256": retained_sha256,
        "parameters": parameters,
        "shards": shards,
    }
    media.atomic_bytes(output / "catalog.json", media.canonical_json(catalog))
    audit = {
        "status": "complete",
        "dataset": plan["dataset"],
        "source_plan_sha256": plan_sha256,
        "completed_parts": len(plan["files"]),
        "duration_hours": totals["encoded_frames"] / media.TARGET_FPS / 3600.0,
        "raw_sources_deleted": True,
        **totals,
        "catalog_sha256": media.sha256_file(output / "catalog.json"),
    }
    media.atomic_bytes(
        output / "audit" / "global_audit.json", media.canonical_json(audit)
    )
    return audit


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--index", type=int)
    parser.add_argument("--media-root", type=Path)
    parser.add_argument("--workers", type=int, default=14)
    parser.add_argument("--verify-index", type=int)
    parser.add_argument("--finalize", action="store_true")
    args = parser.parse_args()
    selected = sum(
        value is not None and value is not False
        for value in (args.index, args.verify_index, args.finalize)
    )
    if selected != 1:
        parser.error("choose exactly one of --index, --verify-index, or --finalize")
    root = args.root.resolve()
    plan_path = args.plan.resolve()
    plan = json.loads(plan_path.read_text())
    plan_sha256 = media.sha256_file(plan_path)
    if plan.get("format") != "LeVJEPA robotics immutable source plan v1":
        raise RuntimeError(f"invalid robotics source plan: {plan_path}")
    if args.finalize:
        print(json.dumps(finalize(root, plan_path), indent=2), flush=True)
        return
    index = args.index if args.index is not None else args.verify_index
    if not 0 <= int(index) < len(plan["files"]):
        parser.error("part index outside source plan")
    if args.verify_index is not None:
        result = verify_part(root, plan, plan_sha256, int(index))
    else:
        if args.media_root is None:
            parser.error("--media-root is required with --index")
        result = convert_part(
            root=root,
            plan=plan,
            plan_sha256=plan_sha256,
            index=int(index),
            media_root=args.media_root.resolve(),
            workers=args.workers,
        )
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
