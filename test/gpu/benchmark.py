"""Compare the unmodified BVD converter with source decode offloaded to MI355X.

Compressed inputs are preloaded once. Timings therefore isolate conversion and
Lance write/readback, not HF download, TAR inventory, or fleet storage contention.
"""
import argparse
from collections import defaultdict
from contextlib import ExitStack
from fractions import Fraction
import hashlib
import io
import json
import math
import os
from pathlib import Path
import platform
import resource
import statistics
import sys
import tempfile
import time
from unittest.mock import patch

import av
import lance
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts import build_bvd_video_lance as bvd
from scripts import indexed_h264
from decoder import SourceContainer


def timed(timings, name, function):
    def wrapper(*args, **kwargs):
        start = time.perf_counter()
        try:
            return function(*args, **kwargs)
        finally:
            timings[name] += time.perf_counter() - start
    return wrapper


def convert(payload, path, source_index, backend, timings):
    original_open = av.open
    source_opened = False
    trace = {"decoded_pts": [], "decoded_durations": [], "selected_pts": []}

    def open_source(*args, **kwargs):
        nonlocal source_opened
        container = original_open(*args, **kwargs)
        if not source_opened:
            source_opened = True
            return SourceContainer(container, backend, timings, trace)
        return container

    with ExitStack() as stack:
        stack.enter_context(patch.object(av, "open", open_source))
        for name, metric in (("encode_mp4", "encode_seconds"),
                             ("make_index", "index_seconds"),
                             ("audit_annexb_payload", "encode_audit_seconds")):
            stack.enter_context(patch.object(indexed_h264, name,
                timed(timings, metric, getattr(indexed_h264, name))))
        rows = bvd.process_source(path, video_id=path.stem,
            source_selection_index=source_index, source_shard="gpu-feasibility-sample",
            source_member=path.name, source_payload=payload,
            source_video_sha256=hashlib.sha256(payload).hexdigest())
    return rows, trace


def run(sources, backend, output, scratch, shared, repeat):
    timings = defaultdict(float)
    traces, records = [], []
    usage_start = resource.getrusage(resource.RUSAGE_SELF)
    start = time.perf_counter()
    for index, (path, payload) in enumerate(sources):
        rows, trace = convert(payload, path, index, backend, timings)
        traces.append(trace)
        records.extend(rows)
    conversion_seconds = time.perf_counter() - start
    for index, row in enumerate(records):
        row.update(row_index=index, shard="sample.lance")
    bvd.validate_rows(records, source_start=0, source_count=len(sources))
    with tempfile.TemporaryDirectory(prefix="levjepa-gpu-", dir=scratch) as temporary:
        write_start = time.perf_counter()
        local_audit = bvd.write_and_audit_shard(Path(temporary) / "sample.lance", records)
        timings["local_lance_write_readback_seconds"] = time.perf_counter() - write_start
    if shared:
        write_start = time.perf_counter()
        shared_audit = bvd.write_and_audit_shard(output / f"{backend}-{repeat}.lance", records)
        timings["shared_lance_write_readback_seconds"] = time.perf_counter() - write_start
    else:
        shared_audit = None
    usage_end = resource.getrusage(resource.RUSAGE_SELF)
    result = {
        "backend": backend, "repeat": repeat,
        "sources": len(sources), "rows": len(records),
        "source_decoded_frames": sum(len(t["decoded_pts"]) for t in traces),
        "output_frames": sum(r["encoded_frames"] for r in records),
        "source_video_seconds": sum(r["source_duration_seconds"] for r in records if r["source_chunk_index"] == 0),
        "payload_bytes": sum(r["video_bytes"] for r in records),
        "conversion_seconds": conversion_seconds,
        "local_end_to_end_seconds": conversion_seconds + timings["local_lance_write_readback_seconds"],
        "shared_end_to_end_seconds": conversion_seconds + timings["shared_lance_write_readback_seconds"] if shared else None,
        "process_cpu_seconds": (usage_end.ru_utime + usage_end.ru_stime - usage_start.ru_utime - usage_start.ru_stime),
        "peak_rss_kib_process_lifetime": usage_end.ru_maxrss,
        "timings": dict(timings), "local_audit": local_audit, "shared_audit": shared_audit,
        "sample_rows": [{k: r[k] for k in ("video_id", "encoded_frames", "width", "height", "keyframes", "video_bytes")} for r in records],
    }
    return result, records, traces


def compare(cpu_rows, gpu_rows, cpu_trace, gpu_trace):
    if cpu_trace != gpu_trace:
        for i, (left, right) in enumerate(zip(cpu_trace, gpu_trace)):
            for key in left:
                if left[key] != right[key]:
                    raise AssertionError(f"temporal parity failed for source {i}: {key}; CPU={left[key][:12]} GPU={right[key][:12]}")
        raise AssertionError("temporal parity failed")
    excluded = {"payload", "video_sha256", "video_bytes", "offsets", "_encode_audit"}
    squared_error, count, max_error, exact_payloads = 0.0, 0, 0, 0
    for left, right in zip(cpu_rows, gpu_rows, strict=True):
        if {k: v for k, v in left.items() if k not in excluded} != {k: v for k, v in right.items() if k not in excluded}:
            raise AssertionError("row temporal/geometry/index metadata changed")
        exact_payloads += left["payload"] == right["payload"]
        with av.open(io.BytesIO(left["payload"]), format="h264") as a, av.open(io.BytesIO(right["payload"]), format="h264") as b:
            a.streams.video[0].thread_count = b.streams.video[0].thread_count = 1
            for fa, fb in zip(a.decode(video=0), b.decode(video=0), strict=True):
                delta = fa.to_ndarray(format="rgb24").astype(np.float32) - fb.to_ndarray(format="rgb24")
                squared_error += float(np.sum(delta * delta, dtype=np.float64))
                count += delta.size
                max_error = max(max_error, int(np.abs(delta).max()))
    mse = squared_error / count
    return {"pts_duration_and_selected_pts_equal": True, "row_contract_equal": True,
        "rows": len(cpu_rows), "byte_identical_rows": exact_payloads,
        "output_rgb_psnr_db": 10 * math.log10(255**2 / mse) if mse else None,
        "output_rgb_identical": mse == 0, "output_rgb_max_abs_error": max_error}


def make_fixture(vfr=False):
    """Nontrivial B-frame/CFR and midpoint-tie/VFR correctness fixtures."""
    output = io.BytesIO()
    with av.open(output, "w", format="mp4") as container:
        stream = container.add_stream("libx264", rate=24,
            options={"crf": "18", "x264-params": "bframes=2:keyint=24:scenecut=0"})
        stream.width, stream.height, stream.pix_fmt = 128, 96, "yuv420p"
        stream.codec_context.thread_count = 1
        yy, xx = np.indices((96, 128))
        # 20.125s tests flex64+64+33; VFR includes a tie at 0.125s.
        pts_values = [0, 1, 5, 9, 12, 18, 21, 23] if vfr else range(483)
        for i, pts in enumerate(pts_values):
            rgb = np.stack(((xx + i * 11) % 256, (yy * 2 + i * 3) % 256, (xx + yy + i * 7) % 256), axis=-1).astype(np.uint8)
            frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
            frame.pts, frame.time_base = pts, Fraction(1, 24)
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    return output.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=Path, default=Path(__file__).parent / "samples")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, default=Path(os.environ.get("SLURM_TMPDIR", "/tmp")))
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--limit", type=int, default=8)
    parser.add_argument("--write-shared", action="store_true")
    parser.add_argument("--cpu-only", action="store_true")
    parser.add_argument("--gpu-backend", choices=("rocdecode", "rocdecode-selected"), default="rocdecode")
    args = parser.parse_args()
    if args.repeats < 1 or args.limit < 1:
        parser.error("repeats and limit must be positive")
    args.output.mkdir(parents=True, exist_ok=False)
    paths = sorted(args.samples.glob("*.mp4"))[:args.limit]
    if not paths:
        parser.error("no sample MP4 files")
    preload_start = time.perf_counter()
    sources = [(path, path.read_bytes()) for path in paths]
    preload_seconds = time.perf_counter() - preload_start
    source_info = []
    for path, payload in sources:
        with av.open(io.BytesIO(payload)) as container:
            stream = container.streams.video[0]
            source_info.append({"path": str(path.resolve()), "bytes": len(payload),
                "sha256": hashlib.sha256(payload).hexdigest(), "codec": stream.codec_context.name,
                "width": stream.width, "height": stream.height, "frames": stream.frames,
                "fps": float(stream.average_rate) if stream.average_rate else None})
    report = {"host": platform.node(), "job_id": os.environ.get("SLURM_JOB_ID"),
        "pyav_version": av.__version__, "lance_version": lance.__version__,
        "scope": "single converter; sources preloaded; hardware decode plus CPU resize/x264; local/shared Lance write+readback",
        "source_preload_seconds": preload_seconds, "sources": source_info,
        "runs": [], "parity": [], "fixtures": []}
    code_paths = [Path(__file__), Path(__file__).with_name("decoder.py"),
        Path(__file__).with_name("rocdecode_bridge.cpp"),
        Path(bvd.__file__), Path(indexed_h264.__file__)]
    native_root = Path(os.environ.get("GPU_NATIVE_ROOT", "/path/to/your/le-vjepa-scaling/native"))
    if not args.cpu_only:
        code_paths.extend([Path(__file__).parent / "build/libgpu_decode.so",
            native_root / "rocdecode/lib/librocdecode.so.1.5.0"])
    report["code_sha256"] = {str(p.resolve()): hashlib.sha256(p.read_bytes()).hexdigest() for p in code_paths}
    # Warm imports and the x264 path outside the measured corpus.
    warm = make_fixture(True)
    warm_rows, _ = convert(warm, Path("warmup.mp4"), 0, "cpu", defaultdict(float))
    with tempfile.TemporaryDirectory(prefix="levjepa-gpu-warm-", dir=args.scratch) as temporary:
        bvd.write_and_audit_shard(Path(temporary) / "warm.lance", warm_rows)
    if not args.cpu_only:
        for vfr in (True, False):
            fixture = make_fixture(vfr)
            a, at = convert(fixture, Path("fixture.mp4"), 0, "cpu", defaultdict(float))
            b, bt = convert(fixture, Path("fixture.mp4"), 0, args.gpu_backend, defaultdict(float))
            report["fixtures"].append({"vfr": vfr, **compare(a, b, [at], [bt])})
            print("fixture", json.dumps(report["fixtures"][-1]), flush=True)
    for repeat in range(args.repeats):
        order = ["cpu"] if args.cpu_only else (["cpu", args.gpu_backend] if repeat % 2 == 0 else [args.gpu_backend, "cpu"])
        paired = {}
        for backend in order:
            result, rows, traces = run(sources, backend, args.output, args.scratch, args.write_shared, repeat)
            paired[backend] = rows, traces
            report["runs"].append(result)
            (args.output / "results.json").write_text(json.dumps(report, indent=2) + "\n")
            print(json.dumps({k: result[k] for k in ("backend", "repeat", "conversion_seconds", "shared_end_to_end_seconds", "timings")}), flush=True)
        if not args.cpu_only:
            a, at = paired["cpu"]
            b, bt = paired[args.gpu_backend]
            report["parity"].append(compare(a, b, at, bt))
    report["median"] = {}
    for backend in ("cpu", args.gpu_backend):
        runs = [r for r in report["runs"] if r["backend"] == backend]
        if runs:
            report["median"][backend] = {key: statistics.median(r[key] for r in runs)
                for key in ("conversion_seconds", "local_end_to_end_seconds", "process_cpu_seconds")}
            report["median"][backend]["timings"] = {key: statistics.median(r["timings"].get(key, 0) for r in runs)
                for key in runs[0]["timings"]}
    (args.output / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["median"], indent=2), flush=True)


if __name__ == "__main__":
    main()
