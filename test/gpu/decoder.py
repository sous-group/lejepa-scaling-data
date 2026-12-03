"""Experimental source-only rocDecode adapter; production scripts are untouched."""
import ctypes as C
from collections import defaultdict, deque
from pathlib import Path
import time

import av
import numpy as np


class GPUDecoder:
    def __init__(self, library=None, device=0, selected_only=False, timings=None):
        path = library or Path(__file__).parent / "build/libgpu_decode.so"
        self.lib = C.CDLL(str(path))
        signatures = {
            "gpu_error": ([], C.c_char_p),
            "gpu_create": ([C.c_int, C.c_int], C.c_void_p),
            "gpu_send": ([C.c_void_p, C.c_void_p, C.c_size_t, C.c_int64], C.c_int),
            "gpu_next": ([C.c_void_p, C.POINTER(C.c_int64), C.POINTER(C.c_int), C.POINTER(C.c_int)], C.c_int),
            "gpu_copy": ([C.c_void_p, C.c_void_p, C.c_size_t], C.c_int),
            "gpu_destroy": ([C.c_void_p], None),
            "gpu_snapshot": ([C.c_void_p], C.c_void_p),
            "gpu_download": ([C.c_void_p, C.c_void_p, C.c_size_t], C.c_int),
            "gpu_free_frame": ([C.c_void_p], None),
        }
        for name, (args, ret) in signatures.items():
            getattr(self.lib, name).argtypes = args
            getattr(self.lib, name).restype = ret
        self.device = device
        self.host_bytes = 0
        self.selected_only = selected_only
        self.timings = timings if timings is not None else defaultdict(float)

    def check(self, value):
        if value < 0:
            raise RuntimeError(self.lib.gpu_error().decode())
        return value

    def decode(self, container, stream):
        codec = stream.codec_context.name
        codecs = {"h264": 3, "hevc": 4, "vp9": 7}
        if codec not in codecs:
            raise ValueError(f"unsupported prototype codec: {codec}")
        handle = self.lib.gpu_create(self.device, codecs[codec])
        if not handle:
            raise RuntimeError(self.lib.gpu_error().decode())
        durations = defaultdict(deque)
        filtered_packets = decoded_frames = 0
        bsf_name = {"h264": "h264_mp4toannexb", "hevc": "hevc_mp4toannexb"}.get(codec)
        try:
            bsf = av.bitstream.BitStreamFilterContext(bsf_name, stream) if bsf_name else None

            def receive():
                nonlocal decoded_frames
                while True:
                    pts, width, height = C.c_int64(), C.c_int(), C.c_int()
                    if not self.check(self.lib.gpu_next(handle, C.byref(pts), C.byref(width), C.byref(height))):
                        break
                    if not durations[pts.value]:
                        raise RuntimeError(f"decoder returned an unknown/extra PTS: {pts.value}")
                    if self.selected_only:
                        snapshot = self.lib.gpu_snapshot(handle)
                        if not snapshot:
                            raise RuntimeError(self.lib.gpu_error().decode())
                        frame = DeviceFrame(self, snapshot, width.value, height.value)
                    else:
                        nv12 = np.empty((height.value * 3 // 2, width.value), dtype=np.uint8)
                        self.check(self.lib.gpu_copy(handle, nv12.ctypes.data, nv12.nbytes))
                        self.host_bytes += nv12.nbytes
                        self.timings["device_to_host_nv12_bytes"] += nv12.nbytes
                        frame = av.VideoFrame.from_ndarray(nv12, format="nv12").reformat(format="yuv420p")
                    frame.pts, frame.time_base = pts.value, stream.time_base
                    frame.duration = durations[pts.value].popleft()
                    for field in ("colorspace", "color_range", "color_primaries", "color_trc"):
                        setattr(frame, field, getattr(stream.codec_context, field))
                    decoded_frames += 1
                    yield frame

            def send(packet):
                nonlocal filtered_packets
                if packet.pts is None:
                    raise RuntimeError("prototype requires presentation timestamps")
                payload = bytes(packet)
                if not payload:
                    return
                durations[packet.pts].append(packet.duration or 0)
                filtered_packets += 1
                self.check(self.lib.gpu_send(handle, C.c_char_p(payload), len(payload), packet.pts))
                yield from receive()

            for packet in container.demux(stream):
                if not packet.size:
                    continue
                for filtered in bsf.filter(packet) if bsf else (packet,):
                    yield from send(filtered)
            if bsf:
                for packet in bsf.filter(None):
                    yield from send(packet)
            self.check(self.lib.gpu_send(handle, None, 0, 0))
            yield from receive()
            if decoded_frames != filtered_packets or any(durations.values()):
                raise RuntimeError(f"missing decoded frames: {decoded_frames}/{filtered_packets}")
        finally:
            self.lib.gpu_destroy(handle)


class DeviceFrame:
    def __init__(self, decoder, handle, width, height):
        self.decoder, self.handle = decoder, handle
        self.width, self.height = width, height
        self.host_frame = None

    def __del__(self):
        if self.handle:
            self.decoder.lib.gpu_free_frame(self.handle)

    def reformat(self, **kwargs):
        if self.host_frame is None:
            nv12 = np.empty((self.height * 3 // 2, self.width), dtype=np.uint8)
            self.decoder.check(self.decoder.lib.gpu_download(self.handle, nv12.ctypes.data, nv12.nbytes))
            self.decoder.host_bytes += nv12.nbytes
            self.decoder.timings["device_to_host_nv12_bytes"] += nv12.nbytes
            self.host_frame = av.VideoFrame.from_ndarray(nv12, format="nv12").reformat(format="yuv420p")
            for field in ("pts", "time_base", "duration", "colorspace", "color_range", "color_primaries", "color_trc"):
                setattr(self.host_frame, field, getattr(self, field))
        return self.host_frame.reformat(**kwargs)


class FrameProxy:
    def __init__(self, frame, timings, selected_pts):
        self.frame, self.timings, self.selected_pts = frame, timings, selected_pts

    def __getattr__(self, name):
        return getattr(self.frame, name)

    def reformat(self, **kwargs):
        start = time.perf_counter()
        try:
            self.selected_pts.append(self.frame.pts)
            return self.frame.reformat(**kwargs)
        finally:
            self.timings["resize_rgb_seconds"] += time.perf_counter() - start


class SourceContainer:
    def __init__(self, container, backend, timings, trace):
        self.container, self.backend, self.timings, self.trace = container, backend, timings, trace

    def __enter__(self):
        self.container.__enter__()
        return self

    def __exit__(self, *args):
        return self.container.__exit__(*args)

    def __getattr__(self, name):
        return getattr(self.container, name)

    def decode(self, stream):
        decoder = GPUDecoder(selected_only=self.backend == "rocdecode-selected", timings=self.timings) if self.backend.startswith("rocdecode") else None
        generator = iter(decoder.decode(self.container, stream) if decoder else self.container.decode(stream))
        try:
            while True:
                start = time.perf_counter()
                try:
                    frame = next(generator)
                except StopIteration:
                    break
                finally:
                    self.timings["source_decode_seconds"] += time.perf_counter() - start
                self.trace["decoded_pts"].append(frame.pts)
                self.trace["decoded_durations"].append(frame.duration)
                yield FrameProxy(frame, self.timings, self.trace["selected_pts"])
        finally:
            if hasattr(generator, "close"):
                generator.close()
