"""Measure CPU encoding alternatives while keeping the existing BVD frame contract.

Quality is decoded luma PSNR against the same pre-encode frames, not against the
already-lossy medium output. Same CRF is not a guarantee of equal quality/size.
No production parameters or published parts are changed.
"""
import argparse
import hashlib
import io
import json
import math
import os
from pathlib import Path
import platform
import statistics
from unittest.mock import patch

import av
import numpy as np

from benchmark import bvd, indexed_h264, run


def quality(rows, references):
    total_error = total_pixels = frames = 0
    row_psnr = []
    for row, expected_frames in zip(rows, references, strict=True):
        row_error = row_pixels = 0
        with av.open(io.BytesIO(row["payload"]), format="h264") as container:
            stream = container.streams.video[0]
            stream.thread_count = 1
            for decoded, expected in zip(container.decode(stream), expected_frames, strict=True):
                actual = decoded.to_ndarray(format="yuv420p")[:decoded.height]
                difference = actual.astype(np.float32) - expected
                row_error += float(np.sum(difference * difference, dtype=np.float64))
                row_pixels += difference.size
                frames += 1
        row_psnr.append(10 * math.log10(255**2 * row_pixels / row_error) if row_error else None)
        total_error += row_error
        total_pixels += row_pixels
    return {
        "reference": "pre-encode RGB converted to yuv420p; Y plane only",
        "frames": frames,
        "luma_psnr_db": 10 * math.log10(255**2 * total_pixels / total_error) if total_error else None,
        "row_luma_psnr_db": row_psnr,
    }


def require_contract(baseline, rows, baseline_trace, trace):
    if baseline_trace != trace:
        raise RuntimeError("decoded/selected PTS or durations changed")
    excluded = {"payload", "video_sha256", "video_bytes", "offsets", "_encode_audit"}
    for a, b in zip(baseline, rows, strict=True):
        if {k: v for k, v in a.items() if k not in excluded} != {k: v for k, v in b.items() if k not in excluded}:
            raise RuntimeError("row metadata, dimensions, chunking, or GOP changed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=Path, default=Path(__file__).parent / "samples")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, default=Path(os.environ.get("SLURM_TMPDIR", "/tmp")))
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--limit", type=int, default=8)
    parser.add_argument("--recipes", nargs="+", default=["medium:23", "fast:23", "faster:23", "veryfast:23", "superfast:23", "veryfast:22"])
    args = parser.parse_args()
    if min(args.repeats, args.limit) < 1:
        parser.error("repeats and limit must be positive")
    recipes = []
    for recipe in args.recipes:
        try:
            preset, crf = recipe.split(":")
            crf = int(crf)
        except ValueError:
            parser.error(f"invalid preset:CRF recipe: {recipe}")
        if preset not in ("medium", "fast", "faster", "veryfast", "superfast", "ultrafast") or not 0 <= crf <= 51:
            parser.error(f"invalid recipe: {recipe}")
        recipes.append((preset, crf))
    paths = sorted(args.samples.glob("*.mp4"))[:args.limit]
    if not paths:
        parser.error("no sample MP4 files")
    sources = [(path, path.read_bytes()) for path in paths]
    args.output.mkdir(parents=True, exist_ok=False)
    references = []
    original_encode = indexed_h264.encode_mp4

    def capture(frames, width, height, **kwargs):
        references.append([
            av.VideoFrame.from_ndarray(rgb, format="rgb24")
            .reformat(format="yuv420p").to_ndarray()[:height].copy()
            for rgb in frames
        ])
        return original_encode(frames, width, height, **kwargs)

    # Untimed reference collection also warms x264, Lance, and Python imports.
    with patch.object(indexed_h264, "encode_mp4", capture):
        _, baseline_rows, baseline_trace = run(sources, "cpu", args.output, args.scratch, False, -1)
    report = {
        "host": platform.node(), "job_id": os.environ.get("SLURM_JOB_ID"),
        "scope": "single CPU converter, preloaded sources, unchanged production decode/resample/resize/audits",
        "quality_reference": "uncompressed input to the encoder; aggregate Y-plane PSNR",
        "pyav_version": av.__version__,
        "source_manifest": [{"path": str(p.resolve()), "bytes": len(payload), "sha256": hashlib.sha256(payload).hexdigest()} for p, payload in sources],
        "code_sha256": {str(p.resolve()): hashlib.sha256(p.read_bytes()).hexdigest()
                        for p in [Path(__file__), Path(bvd.__file__), Path(indexed_h264.__file__), Path(__file__).with_name("benchmark.py")]},
        "runs": [], "quality": {},
    }
    for repeat in range(args.repeats):
        # Rotate/reverse order, so medium is not always first.
        order = recipes[repeat % len(recipes):] + recipes[:repeat % len(recipes)]
        if repeat % 2:
            order = list(reversed(order))
        for preset, crf in order:
            recipe = f"{preset}:{crf}"
            with patch.object(bvd, "PRESET", preset), patch.object(bvd, "CRF", crf):
                result, rows, trace = run(sources, "cpu", args.output, args.scratch, False, repeat)
            require_contract(baseline_rows, rows, baseline_trace, trace)
            result.update(recipe=recipe, temporal_and_row_contract_equal=True)
            report["runs"].append(result)
            if repeat == 0:
                report["quality"][recipe] = quality(rows, references)
            (args.output / "results.json").write_text(json.dumps(report, indent=2) + "\n")
            print(json.dumps({"recipe": recipe, "repeat": repeat,
                "conversion_seconds": result["conversion_seconds"],
                "encode_seconds": result["timings"]["encode_seconds"],
                "bytes": result["payload_bytes"],
                "luma_psnr_db": report["quality"][recipe]["luma_psnr_db"]}), flush=True)
    report["median"] = {}
    for preset, crf in recipes:
        recipe = f"{preset}:{crf}"
        runs = [r for r in report["runs"] if r["recipe"] == recipe]
        report["median"][recipe] = {
            key: statistics.median(r[key] for r in runs)
            for key in ("conversion_seconds", "local_end_to_end_seconds", "process_cpu_seconds", "payload_bytes")
        }
        report["median"][recipe]["encode_seconds"] = statistics.median(r["timings"]["encode_seconds"] for r in runs)
        report["median"][recipe]["luma_psnr_db"] = report["quality"][recipe]["luma_psnr_db"]
    (args.output / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["median"], indent=2), flush=True)


if __name__ == "__main__":
    main()
