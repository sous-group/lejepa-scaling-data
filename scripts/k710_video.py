"""CPU-only, versioned flexible H.264 conversion primitives.

The partitioner operates on sampled frames, not guessed video durations.
Raw sources use exact PTS midpoints; JPEG timelines are never resampled.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import hashlib
import io
import json
import os
from pathlib import Path

import av
import numpy as np


POLICY = "rolling_8s_max12s_v1"
RESAMPLER = "pts_nearest_earlier_tie_v1"
PARAMETERS = dict(target_fps=8, target_frames=64, max_frames=96, crf=23,
                  gop=8, bframes=0, short_edge_cap=360, upscale=False,
                  pixel_format="yuv420p", preset="medium", payload_column="h264",
                  chunking_policy=POLICY, resampling_policy=RESAMPLER)


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    with temporary.open("x") as stream:
        json.dump(value, stream, indent=2)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def block_lengths(count, target=64, maximum=96):
    if count < 0 or target < 1 or maximum < target:
        raise ValueError("invalid partition sizes")
    result = []
    while count > maximum:
        result.append(target)
        count -= target
    if count:
        result.append(count)
    return result


def partition_frames(frames, target=64, maximum=96):
    if target < 1 or maximum < target:
        raise ValueError("invalid partition sizes")
    pending, start = [], 0
    for frame in frames:
        pending.append(frame)
        if len(pending) > maximum:
            yield start, pending[:target]
            pending = pending[target:]
            start += target
    if pending:
        yield start, pending


def target_shape(width, height, cap=360):
    if min(width, height) < 2:
        raise ValueError("source dimensions must be at least two pixels")
    scale = min(1.0, cap / min(width, height))
    # Floor to even: never upscale a low-resolution source to make it even.
    return max(2, int(width * scale) // 2 * 2), max(2, int(height * scale) // 2 * 2)


def resize_rgb(rgb, cap=360):
    if isinstance(rgb,av.VideoFrame):
        width,height=target_shape(rgb.width,rgb.height,cap)
        return rgb.reformat(width=width,height=height,format="rgb24",interpolation="BILINEAR").to_ndarray()
    height, width = rgb.shape[:2]
    out_width, out_height = target_shape(width, height, cap)
    if (out_width, out_height) == (width, height):
        return np.ascontiguousarray(rgb)
    return av.VideoFrame.from_ndarray(rgb, format="rgb24").reformat(
        width=out_width, height=out_height, format="rgb24", interpolation="BILINEAR"
    ).to_ndarray()


def decode_jpeg(blob):
    from PIL import Image
    with Image.open(io.BytesIO(blob)) as image:
        return np.asarray(image.convert("RGB")).copy()


@dataclass(frozen=True)
class SourceFrame:
    rgb: np.ndarray | av.VideoFrame
    index: int
    pts: int
    time_base: Fraction


def nearest_frames(frames, *, end_time, fps=8):
    """Streaming reference for timed frames; first timestamp defines origin.

    end_time is an absolute, exclusive endpoint or a callable resolving it
    after the input iterator reaches EOF. Ties select the earlier frame.
    """
    previous = None
    first = None
    target = 0
    for current in frames:
        timestamp = current.pts * current.time_base
        if first is None:
            first = timestamp
        if previous is not None:
            previous_time = previous.pts * previous.time_base
            if timestamp <= previous_time:
                raise ValueError("source PTS must be strictly increasing")
            midpoint = (previous_time + timestamp) / 2
            while first + Fraction(target, fps) <= midpoint:
                yield previous
                target += 1
        previous = current
    if previous is None:
        raise ValueError("source has no decoded frames")
    end = end_time() if callable(end_time) else end_time
    last = previous.pts * previous.time_base
    if end is None or end <= last:
        raise ValueError("missing or invalid exclusive video end timestamp")
    while first + Fraction(target, fps) < end:
        yield previous
        target += 1


def raw_frames(path):
    """Yield nearest source frames with timestamp-derived EOF, never avg FPS."""
    with av.open(str(path)) as container:
        if not container.streams.video:
            raise ValueError("source has no video stream")
        stream = container.streams.video[0]
        stream.thread_count = 1
        endpoint = [None]
        def decoded():
            last = None
            for ordinal, frame in enumerate(container.decode(stream)):
                if frame.pts is None or frame.time_base is None:
                    raise ValueError("raw source frame lacks a timestamp")
                last = frame
                # Keep the decoded frame reference, and only resize/convert
                # selected frames. A timestamp-only first pass allocates no RGB.
                yield SourceFrame(frame, ordinal,
                                  int(frame.pts), Fraction(frame.time_base))
            if last is not None:
                duration = getattr(last, "duration", 0)
                if duration and duration > 0:
                    endpoint[0] = (last.pts + duration) * Fraction(last.time_base)
                elif stream.duration is not None and stream.start_time is not None:
                    endpoint[0] = (stream.start_time + stream.duration) * Fraction(stream.time_base)
        yield from nearest_frames(decoded(), end_time=lambda: endpoint[0])


def encode_indexed(frames, crf=23, gop=8):
    """Encode once, then losslessly remux access units to indexed Annex-B."""
    if not frames:
        raise ValueError("cannot encode an empty block")
    height, width = frames[0].shape[:2]
    if any(frame.shape != (height, width, 3) for frame in frames):
        raise ValueError("dimensions changed within a block")
    output = io.BytesIO()
    with av.open(output, "w", format="mp4") as container:
        stream = container.add_stream("libx264", rate=8, options={
            "crf": str(crf), "preset": "medium",
            "x264-params": f"keyint={gop}:min-keyint={gop}:scenecut=0:open-gop=0:bframes=0",
        })
        stream.width, stream.height, stream.pix_fmt = width, height, "yuv420p"
        stream.codec_context.thread_count = 1
        stream.codec_context.max_b_frames = 0
        for index, rgb in enumerate(frames):
            frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
            frame.pts, frame.time_base = index, Fraction(1, 8)
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    packets, offsets, keys = [], [0], []
    with av.open(io.BytesIO(output.getvalue())) as container:
        stream = container.streams.video[0]
        if stream.average_rate != 8 or stream.codec_context.has_b_frames:
            raise ValueError("unexpected encoded timing")
        bsf = av.bitstream.BitStreamFilterContext("h264_mp4toannexb", stream)
        for packet in container.demux(stream):
            if packet.pts is None:
                continue
            for filtered in bsf.filter(packet):
                if filtered.pts is None:
                    continue
                if filtered.pts * stream.time_base * 8 != len(packets):
                    raise ValueError("encoded packets are not in frame order")
                if filtered.is_keyframe:
                    keys.append(len(packets))
                payload = bytes(filtered)
                packets.append(payload)
                offsets.append(offsets[-1] + len(payload))
    if len(packets) != len(frames) or keys != list(range(0, len(frames), gop)):
        raise ValueError("encoded frame/GOP count changed")
    payload = b"".join(packets)
    return payload, dict(encoded_frames=len(frames), width=width, height=height,
                         offsets=offsets, pts=list(range(len(frames))), keyframes=keys,
                         payload_sha256=hashlib.sha256(payload).hexdigest())


def decode_h264(payload):
    with av.open(io.BytesIO(payload), format="h264") as container:
        container.streams.video[0].thread_count = 1
        return [frame.to_ndarray(format="rgb24") for frame in container.decode(video=0)]


def iter_converted_blocks(frames, source_id, *, source_hash, source_kind, source_frames=0):
    total=0;dimensions=None
    for chunk_index,(start, block) in enumerate(partition_frames(frames)):
        # Each block holds at most 96 sampled frames, including real repeats.
        resized = [resize_rgb(frame.rgb) for frame in block]
        payload, metadata = encode_indexed(resized)
        decoded = decode_h264(payload)
        if len(decoded) != len(block) or any(frame.shape != resized[0].shape for frame in decoded):
            raise ValueError("encoded block failed full-decode audit")
        time_bases = {frame.time_base for frame in block}
        if len(time_bases) != 1:
            raise ValueError("source frame time base changed")
        time_base = next(iter(time_bases))
        shape=(metadata['width'],metadata['height'])
        if dimensions is not None and shape!=dimensions:
            raise ValueError('resolution changed within the source timeline')
        dimensions=shape;total+=len(block)
        yield dict(source_id=int(source_id), chunk_index=chunk_index,
            source_start_frame=start, source_frames=source_frames, source_sha256=source_hash,
            source_kind=source_kind, source_frame_indices=[frame.index for frame in block],
            source_pts=[frame.pts for frame in block], source_time_base_num=time_base.numerator,
            source_time_base_den=time_base.denominator, **metadata, h264=payload)
    if not total:
        raise ValueError("source produced no blocks")
    if source_frames and total!=source_frames:
        raise ValueError('source frame count changed between timestamp scan and conversion')


def convert_frames(frames, source_id, *, source_hash, source_kind):
    # Frame-Lance episodes are bounded. Raw ingestion uses the streaming API
    # below directly, so a long raw source is never collected in this list.
    records=list(iter_converted_blocks(frames,source_id,source_hash=source_hash,source_kind=source_kind))
    total = sum(record['encoded_frames'] for record in records)
    for record in records:
        record["source_frames"] = total
    return records
