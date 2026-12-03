"""Check raw YUV pixels/PTS and measure differences introduced at frame rewrapping."""
import argparse
import io
import json
from pathlib import Path
import platform

import av
import numpy as np

from benchmark import make_fixture
from decoder import GPUDecoder


def check(payload):
    maximum = total_error = pixels = frames = 0
    first_resize = None
    with av.open(io.BytesIO(payload)) as cpu, av.open(io.BytesIO(payload)) as gpu:
        astream, bstream = cpu.streams.video[0], gpu.streams.video[0]
        astream.thread_count = 1
        decoder = GPUDecoder()
        for a, b in zip(cpu.decode(astream), decoder.decode(gpu, bstream), strict=True):
            assert (a.pts, a.duration, a.width, a.height) == (b.pts, b.duration, b.width, b.height)
            ay, by = a.to_ndarray(format="yuv420p"), b.to_ndarray(format="yuv420p")
            delta = np.abs(ay.astype(np.int16) - by)
            maximum = max(maximum, int(delta.max()))
            total_error += int(delta.sum())
            pixels += delta.size
            frames += 1
            if first_resize is None:
                from scripts.build_bvd_video_lance import target_shape
                width, height = target_shape(a.width, a.height)
                # CPU-only reconstruction is a control: no GPU involved.
                rewrapped = av.VideoFrame.from_ndarray(ay, format="yuv420p")
                for key in ("colorspace", "color_range", "color_primaries", "color_trc"):
                    setattr(rewrapped, key, getattr(a, key))
                kwargs = {"width": width, "height": height, "format": "rgb24", "interpolation": "BILINEAR"}
                original = a.reformat(**kwargs).to_ndarray().astype(np.int16)
                hardware = b.reformat(**kwargs).to_ndarray().astype(np.int16)
                control = rewrapped.reformat(**kwargs).to_ndarray().astype(np.int16)
                first_resize = {
                    "gpu_rgb_max_abs_error": int(np.abs(original - hardware).max()),
                    "gpu_rgb_mean_abs_error": float(np.abs(original - hardware).mean()),
                    "cpu_rewrap_rgb_max_abs_error": int(np.abs(original - control).max()),
                    "cpu_rewrap_rgb_mean_abs_error": float(np.abs(original - control).mean()),
                    "gpu_matches_cpu_rewrap": bool(np.array_equal(control, hardware)),
                }
    if not frames or maximum:
        raise AssertionError(f"raw decode differs: frames={frames}, max_error={maximum}")
    return {"frames": frames, "raw_yuv_bit_exact": True, "raw_max_abs_error": maximum,
            "raw_mean_abs_error": total_error / pixels, "first_frame_resize": first_resize}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=Path, default=Path(__file__).parent / "samples")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    inputs = [(p.name, p.read_bytes()) for p in sorted(args.samples.glob("*.mp4"))]
    if not inputs:
        parser.error("no sample MP4 files")
    inputs.extend((f"synthetic-vfr-{vfr}", make_fixture(vfr)) for vfr in (True, False))
    result = {"host": platform.node(), "checks": {name: check(payload) for name, payload in inputs}}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
