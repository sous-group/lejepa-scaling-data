#!/usr/bin/env python3
"""Run end-to-end one-video conversion and finalization smokes for all datasets."""

from __future__ import annotations

import argparse
import csv
from fractions import Fraction
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = REPO_ROOT / "scripts"
K710_OUTPUT_NAME = "video_lance_fps8_crf18_gop4_b0"
CLIP64_OUTPUT_NAME = "video_lance_fps8_clip64_crf18_gop4_b0"


def canonical_json(payload: Any) -> str:
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_tsv(path: Path, fields: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=fields, delimiter="\t", lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)


def write_source_video(path: Path, *, container_format: str, codec: str) -> None:
    """Write a deterministic 9-second, 24-fps synthetic source video."""

    import av
    import numpy as np

    width, height = 96, 64
    path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(path), mode="w", format=container_format) as container:
        stream = container.add_stream(codec, rate=24)
        stream.width = width
        stream.height = height
        stream.pix_fmt = "yuv420p"
        stream.bit_rate = 600_000
        stream.codec_context.gop_size = 12
        for index in range(216):
            image = np.empty((height, width, 3), dtype=np.uint8)
            image[:, :, 0] = (
                np.arange(width, dtype=np.uint16)[None, :] * 3 + index * 7
            ) % 256
            image[:, :, 1] = (
                np.arange(height, dtype=np.uint16)[:, None] * 5 + index * 11
            ) % 256
            image[:, :, 2] = (index * 13) % 256
            frame = av.VideoFrame.from_ndarray(image, format="rgb24")
            frame.pts = index
            frame.time_base = Fraction(1, 24)
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    if not path.is_file() or path.stat().st_size <= 0:
        raise RuntimeError(f"failed to create smoke source video: {path}")


def run(command: list[str]) -> None:
    printable = " ".join(command)
    print(f"$ {printable}", flush=True)
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(REPO_ROOT) + (
        f":{environment['PYTHONPATH']}" if environment.get("PYTHONPATH") else ""
    )
    environment.setdefault("OPENBLAS_NUM_THREADS", "1")
    environment.setdefault("MKL_NUM_THREADS", "1")
    environment.setdefault("NUMEXPR_NUM_THREADS", "1")
    environment.setdefault("OMP_NUM_THREADS", "1")
    environment.setdefault("LANCE_CPU_THREADS", "2")
    environment.setdefault("LANCE_IO_THREADS", "2")
    subprocess.run(command, cwd=REPO_ROOT, env=environment, check=True)


def create_k710_fixture(work: Path, source_mp4: Path) -> Path:
    root = work / "k710"
    archive = root / "full" / "raw_archives" / "0000.tar.gz"
    archive.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, mode="w:gz") as bundle:
        bundle.add(source_mp4, arcname="smoke.mp4", recursive=False)

    fields = ["basename", "youtube_id", "label", "label_name"]
    write_tsv(
        root / "metadata" / "selection" / "k400.tsv",
        fields,
        [
            {
                "basename": "smoke.mp4",
                "youtube_id": "smoke",
                "label": 0,
                "label_name": "smoke action",
            }
        ],
    )
    for split in ("k600", "k700"):
        write_tsv(root / "metadata" / "selection" / f"{split}.tsv", fields, [])
    write_tsv(
        root / "metadata" / "archives.tsv",
        ["index", "source", "local_name", "bytes"],
        [
            {
                "index": 0,
                "source": "k400",
                "local_name": archive.name,
                "bytes": archive.stat().st_size,
            }
        ],
    )
    return root


def create_pe_fixture(work: Path, source_mp4: Path) -> Path:
    root = work / "pe_video"
    archive = root / "full" / "raw" / "train" / "000000.tar"
    archive.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, mode="w") as bundle:
        bundle.add(source_mp4, arcname="smoke.mp4", recursive=False)
        annotation = canonical_json({"video_id": "smoke"}).encode("utf-8")
        info = tarfile.TarInfo("smoke.json")
        info.size = len(annotation)
        bundle.addfile(info, io.BytesIO(annotation))

    manifest = {
        "format": "LeVJEPA PE Video full train+extended shard manifest v1",
        "source": {
            "repo_id": "facebook/PE-Video",
            "revision": "smoke-fixture",
        },
        "splits": ["train", "extended"],
        "excluded_splits": ["test"],
        "shards": 1,
        "bytes": archive.stat().st_size,
        "files": [
            {
                "selection_index": 0,
                "repo_path": "train/000000.tar",
                "split": "train",
                "shard_index": 0,
                "bytes": archive.stat().st_size,
                "sha256": sha256_file(archive),
            }
        ],
    }
    manifest_path = root / "full" / "manifests" / "shards.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(canonical_json(manifest), encoding="utf-8")
    return root


def create_ssv2_fixture(work: Path, source_webm: Path) -> Path:
    root = work / "ssv2"
    destination = root / "full" / "raw_videos" / "1.webm"
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source_webm, destination)
    write_tsv(
        root / "full" / "manifests" / "train.tsv",
        ["selection_index", "id", "class_index"],
        [{"selection_index": 0, "id": "1", "class_index": 0}],
    )
    return root


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def assert_fps8_catalog(path: Path, stored_key: str) -> dict[str, Any]:
    catalog = load_json(path)
    parameters = catalog["parameters"]
    if (
        parameters["source_semantic_fps"] != 16
        or parameters["source_temporal_stride"] != 2
        or parameters["training_temporal_stride"] != 1
        or parameters[stored_key] != 8.0
        or parameters["temporal_phases"] != 1
    ):
        raise RuntimeError(f"single-stream 8-fps catalog contract failed: {path}")
    offsets = parameters["source_phase_offsets_seconds"]
    if offsets != [0.0]:
        raise RuntimeError(f"phase offsets changed in {path}: {offsets}")
    return catalog


def smoke(work: Path) -> dict[str, Any]:
    sources = work / "sources"
    source_mp4 = sources / "source.mp4"
    source_webm = sources / "source.webm"
    write_source_video(source_mp4, container_format="mp4", codec="libx264")
    write_source_video(source_webm, container_format="webm", codec="libvpx-vp9")

    scratch = work / "scratch"
    scratch.mkdir()
    k710_root = create_k710_fixture(work, source_mp4)
    pe_root = create_pe_fixture(work, source_mp4)
    ssv2_root = create_ssv2_fixture(work, source_webm)

    run(
        [
            sys.executable,
            str(SCRIPTS / "build_k710_video_lance_shard.py"),
            "--root",
            str(k710_root),
            "--index",
            "0",
            "--workers",
            "1",
            "--decode-threads",
            "1",
            "--encode-threads",
            "1",
            "--scratch-parent",
            str(scratch),
            "--reserve-gib",
            "0",
        ]
    )
    run(
        [
            sys.executable,
            str(SCRIPTS / "finalize_k710_video_lance.py"),
            "--root",
            str(k710_root),
            "--sample-count",
            "1",
        ]
    )

    run(
        [
            sys.executable,
            str(SCRIPTS / "build_pe_video_full_video_lance_shard.py"),
            "--root",
            str(pe_root),
            "--index",
            "0",
            "--expected-source-shards",
            "1",
            "--rows-per-source-shard",
            "1",
            "--workers",
            "1",
            "--decode-threads",
            "1",
            "--encode-threads",
            "1",
            "--scratch-parent",
            str(scratch),
            "--reserve-gib",
            "0",
        ]
    )
    run(
        [
            sys.executable,
            str(SCRIPTS / "finalize_pe_video_full_video_lance.py"),
            "--root",
            str(pe_root),
            "--expected-shards",
            "1",
            "--expected-source-videos",
            "1",
            "--rows-per-source-shard",
            "1",
        ]
    )

    run(
        [
            sys.executable,
            str(SCRIPTS / "build_ssv2_full_video_lance_shard.py"),
            "--root",
            str(ssv2_root),
            "--index",
            "0",
            "--workers",
            "1",
            "--expected-source-videos",
            "1",
            "--rows-per-source-shard",
            "1",
            "--scratch-parent",
            str(scratch),
            "--reserve-gib",
            "0",
        ]
    )
    run(
        [
            sys.executable,
            str(SCRIPTS / "finalize_ssv2_full_video_lance.py"),
            "--root",
            str(ssv2_root),
            "--expected-source-videos",
            "1",
            "--rows-per-source-shard",
            "1",
            "--sample-decodes",
            "1",
        ]
    )

    k710_output = k710_root / "full" / K710_OUTPUT_NAME
    pe_output = pe_root / "full" / CLIP64_OUTPUT_NAME
    ssv2_output = ssv2_root / "full" / CLIP64_OUTPUT_NAME
    k710_catalog = load_json(k710_output / "catalog.json")
    if (
        k710_catalog["parameters"]["source_semantic_fps"] != 16
        or k710_catalog["parameters"]["source_temporal_stride"] != 2
        or k710_catalog["parameters"]["training_temporal_stride"] != 1
        or k710_catalog["parameters"]["source_target_fps"] != 8
        or k710_catalog["parameters"]["target_fps"] != 8.0
        or k710_catalog["parameters"]["source_phase_offsets_seconds"]
        != [0.0]
        or k710_catalog["parameters"]["temporal_phases"] != 1
    ):
        raise RuntimeError("K710 single-stream 8-fps catalog contract failed")
    pe_catalog = assert_fps8_catalog(pe_output / "catalog.json", "stored_fps")
    ssv2_catalog = assert_fps8_catalog(ssv2_output / "catalog.json", "target_fps")
    for name, catalog in (("PE-Video", pe_catalog), ("SSv2", ssv2_catalog)):
        if catalog["parameters"]["physical_blob_frames"] != 64:
            raise RuntimeError(f"{name} physical row is not fixed at 64 frames")
        if catalog["records"] != 2:
            raise RuntimeError(f"{name} long-source chunk smoke expected two rows")
    k710_audit = load_json(k710_output / "audit" / "global_audit.json")
    pe_audit = load_json(pe_output / "audit" / "global_audit.json")
    ssv2_audit = load_json(ssv2_output / "audit" / "global_audit.json")
    if k710_audit["status"] != "complete":
        raise RuntimeError("K710 smoke audit did not complete")
    if pe_audit["status"] != "pass":
        raise RuntimeError("PE-Video smoke audit did not pass")
    if ssv2_audit["status"] != "complete":
        raise RuntimeError("SSv2 smoke audit did not complete")

    return {
        "status": "pass",
        "contract": {
            "source_semantic_fps": 16,
            "source_temporal_stride": 2,
            "training_temporal_stride": 1,
            "stored_fps": 8,
            "physical_blob_frames": 64,
            "source_rows": "ceil(source_8fps_frames / 64)",
            "temporal_phases": 1,
            "phase_offsets_seconds": [0.0],
            "short_edge": 384,
            "codec": "h264",
            "gop": 4,
            "bframes": 0,
        },
        "datasets": {
            "k710": {
                "records": k710_catalog["records"],
                "source_videos": k710_catalog["source_episodes"],
                "codec_audited_rows": len(
                    k710_audit["global_sample_codec_audits"]
                ),
            },
            "pe_video": {
                "records": pe_catalog["records"],
                "source_videos": pe_audit["source_videos"],
                "all_payloads_decoded": pe_audit["checks"][
                    "all_encoded_payloads_decoded"
                ],
            },
            "ssv2": {
                "records": ssv2_catalog["records"],
                "source_videos": ssv2_catalog["source_videos"],
                "sampled_decodes": len(ssv2_audit["sampled_decodes"]),
            },
        },
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--work-dir",
        type=Path,
        help="keep fixture/output data here; path must not already exist",
    )
    parser.add_argument("--report", type=Path, help="optional JSON report path")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.work_dir is None:
        with tempfile.TemporaryDirectory(prefix="levjepa-lance-smoke-") as temporary:
            report = smoke(Path(temporary))
    else:
        work = args.work_dir.resolve()
        work.mkdir(parents=True, exist_ok=False)
        report = smoke(work)
        report["work_dir"] = str(work)
    payload = canonical_json(report)
    if args.report is not None:
        report_path = args.report.resolve()
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(payload, encoding="utf-8")
    print(payload, end="", flush=True)


if __name__ == "__main__":
    main()
