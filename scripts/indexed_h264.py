"""Encode and range-read indexed no-B-frame Annex-B H.264 payloads.

The byte index is defined over one H.264 access-unit packet per frame. A reader
fetches the single compressed range from the preceding keyframe through the
last requested frame and passes those packets, PTS values, and target PTS values
to the existing rocDecode path without parsing an MP4 container.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import io
from typing import Any, Sequence

import numpy as np


@dataclass(frozen=True)
class PacketClip:
    packets: tuple[bytes, ...]
    packet_pts: np.ndarray
    target_pts: np.ndarray
    width: int
    height: int
    read_bytes: int


def encode_mp4(
    frames: Sequence[Any],
    width: int,
    height: int,
    *,
    fps: int,
    crf: int,
    gop: int,
    preset: str,
) -> bytes:
    """Encode RGB ndarray frames once; the MP4 is only an indexing intermediate."""

    import av

    if not frames or min(width, height, fps, gop) < 1:
        raise ValueError("frames, dimensions, fps, and gop must be positive")
    output = io.BytesIO()
    with av.open(output, mode="w", format="mp4") as container:
        stream = container.add_stream(
            "libx264",
            rate=fps,
            options={
                "crf": str(crf),
                "preset": preset,
                "x264-params": (
                    f"keyint={gop}:min-keyint={gop}:scenecut=0:"
                    "open-gop=0:bframes=0"
                ),
            },
        )
        stream.width = width
        stream.height = height
        stream.pix_fmt = "yuv420p"
        stream.codec_context.gop_size = gop
        stream.codec_context.max_b_frames = 0
        stream.codec_context.thread_count = 1
        for frame_index, rgb in enumerate(frames):
            frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
            frame.pts = frame_index
            frame.time_base = Fraction(1, fps)
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    payload = output.getvalue()
    if not payload:
        raise RuntimeError("libx264 produced an empty MP4")
    return payload


def make_index(
    mp4_payload: bytes,
    *,
    expected_fps: int,
    expected_gop: int,
    minimum_frames: int = 1,
) -> tuple[bytes, dict[str, Any]]:
    """Losslessly convert MP4 H.264 packets to Annex-B plus a frame-byte index."""

    import av

    packets: list[bytes] = []
    pts: list[int] = []
    keyframes: list[int] = []
    offsets = [0]
    with av.open(io.BytesIO(mp4_payload), mode="r") as container:
        if not container.streams.video:
            raise RuntimeError("encoded MP4 has no video stream")
        stream = container.streams.video[0]
        rate = stream.average_rate or stream.base_rate
        if (
            stream.codec_context.name != "h264"
            or stream.codec_context.has_b_frames
            or rate is None
            or Fraction(rate) != expected_fps
        ):
            raise RuntimeError("indexed payload requires 8-fps H.264 without B-frames")
        width, height = int(stream.width), int(stream.height)
        time_base = Fraction(stream.time_base)
        bitstream_filter = av.bitstream.BitStreamFilterContext(
            "h264_mp4toannexb", stream
        )
        for packet in container.demux(stream):
            if packet.pts is None:
                continue
            for filtered in bitstream_filter.filter(packet):
                if filtered.pts is None:
                    continue
                encoded = bytes(filtered)
                if not encoded:
                    continue
                frame_index = round(
                    float(int(filtered.pts) * time_base * expected_fps)
                )
                if frame_index != len(pts):
                    raise RuntimeError(
                        "indexed H.264 requires one ordered packet per frame"
                    )
                if filtered.is_keyframe:
                    keyframes.append(frame_index)
                packets.append(encoded)
                pts.append(frame_index)
                offsets.append(offsets[-1] + len(encoded))
    metadata = {
        "offsets": offsets,
        "pts": pts,
        "keyframes": keyframes,
        "width": width,
        "height": height,
        "encoded_frames": len(pts),
    }
    payload = b"".join(packets)
    validate_index(
        metadata,
        payload_bytes=len(payload),
        expected_gop=expected_gop,
        minimum_frames=minimum_frames,
    )
    return payload, metadata


def validate_index(
    metadata: dict[str, Any],
    *,
    payload_bytes: int,
    expected_gop: int,
    minimum_frames: int = 1,
) -> None:
    """Validate a complete indexed-row contract without reading its payload."""

    frames = int(metadata["encoded_frames"])
    offsets = [int(value) for value in metadata["offsets"]]
    pts = [int(value) for value in metadata["pts"]]
    keyframes = [int(value) for value in metadata["keyframes"]]
    if frames < minimum_frames:
        raise RuntimeError(f"indexed row has {frames} frames, expected >= {minimum_frames}")
    if len(offsets) != frames + 1 or offsets[0] != 0 or offsets[-1] != payload_bytes:
        raise RuntimeError("indexed H.264 byte offsets do not span the payload")
    if any(right <= left for left, right in zip(offsets, offsets[1:])):
        raise RuntimeError("indexed H.264 packet offsets are not strictly increasing")
    if pts != list(range(frames)):
        raise RuntimeError("indexed H.264 PTS values are not contiguous")
    expected_keys = list(range(0, frames, expected_gop))
    if keyframes != expected_keys:
        raise RuntimeError(
            f"indexed H.264 keyframes changed: {keyframes} != {expected_keys}"
        )
    if min(int(metadata["width"]), int(metadata["height"])) < 2:
        raise RuntimeError("indexed H.264 dimensions are invalid")


def indexed_clip(
    handle,
    metadata: dict[str, Any],
    start: int,
    *,
    frames: int = 16,
    stride: int = 1,
) -> PacketClip:
    """Read the minimum keyframe-aligned compressed range for one model clip."""

    start, frames, stride = int(start), int(frames), int(stride)
    encoded_frames = int(metadata["encoded_frames"])
    if start < 0 or min(frames, stride) < 1:
        raise ValueError("start must be non-negative; frames and stride positive")
    targets = start + np.arange(frames, dtype=np.int64) * stride
    if int(targets[-1]) >= encoded_frames:
        raise ValueError("requested frames are outside this physical chunk")
    keys = np.asarray(metadata["keyframes"], dtype=np.int64)
    key_position = int(np.searchsorted(keys, start, side="right")) - 1
    if key_position < 0:
        raise RuntimeError("indexed row has no preceding keyframe")
    first = int(keys[key_position])
    stop = int(targets[-1]) + 1
    offsets = [int(value) for value in metadata["offsets"]]
    begin, end = offsets[first], offsets[stop]
    data = handle.read_range(begin, end - begin)
    if len(data) != end - begin:
        raise IOError("short indexed H.264 range read")
    packets = tuple(
        data[offsets[index] - begin : offsets[index + 1] - begin]
        for index in range(first, stop)
    )
    packet_pts = np.asarray(metadata["pts"][first:stop], dtype=np.int64)
    return PacketClip(
        packets=packets,
        packet_pts=packet_pts,
        target_pts=targets,
        width=int(metadata["width"]),
        height=int(metadata["height"]),
        read_bytes=len(data),
    )


def audit_annexb_payload(
    payload: bytes,
    *,
    expected_frames: int,
    expected_width: int,
    expected_height: int,
) -> dict[str, Any]:
    """Fully software-decode an Annex-B payload and validate its frame geometry."""

    import av

    decoded = 0
    keyframes: list[int] = []
    b_pictures = 0
    pixel_formats: set[str] = set()
    with av.open(io.BytesIO(payload), mode="r", format="h264") as container:
        if not container.streams.video:
            raise RuntimeError("indexed payload has no video stream")
        stream = container.streams.video[0]
        stream.thread_count = 1
        for frame in container.decode(stream):
            if frame.width != expected_width or frame.height != expected_height:
                raise RuntimeError("indexed H.264 dimensions changed during decode")
            if frame.key_frame:
                keyframes.append(decoded)
            if int(frame.pict_type) == 3:
                b_pictures += 1
            pixel_formats.add(str(frame.format.name))
            decoded += 1
    if decoded != expected_frames:
        raise RuntimeError(
            f"indexed H.264 decoded {decoded} frames, expected {expected_frames}"
        )
    if b_pictures:
        raise RuntimeError(f"indexed no-B-frame payload contains {b_pictures} B pictures")
    if pixel_formats != {"yuv420p"}:
        raise RuntimeError(f"indexed H.264 pixel formats changed: {pixel_formats}")
    return {
        "codec": "h264_annexb",
        "decoded_frames": decoded,
        "keyframes": keyframes,
        "b_pictures": b_pictures,
        "pixel_format": "yuv420p",
    }
