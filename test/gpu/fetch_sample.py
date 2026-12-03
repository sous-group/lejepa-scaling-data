"""Fetch a bounded prefix of a frozen BVD TAR, keeping only a small test sample.

This does not claim whole-archive LFS verification: each extracted member gets a
local SHA256 and the immutable upstream revision is recorded in manifest.json.
"""
import argparse
import hashlib
import io
import json
import sys
import tarfile
from pathlib import Path, PurePosixPath

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts import download_bvd_subset as downloader


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "samples")
    parser.add_argument("--count", type=int, default=8)
    parser.add_argument("--max-mib", type=int, default=64)
    args = parser.parse_args()
    if args.count < 1 or args.max_mib < 1:
        parser.error("count and max-mib must be positive")
    revision = "503ca9267367fabef1f5b8326b734ccc18185490"
    url = f"https://huggingface.co/datasets/laion/BVD-V-55M/resolve/{revision}/data/0000.tar"
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output / "manifest.json").exists():
        raise FileExistsError("sample manifest exists; choose a new output directory")
    limit = args.max_mib * 1024**2
    data = bytearray()
    # A hard upper bound is enforced even if the server ignores Range.
    headers = {"Range": f"bytes=0-{limit-1}", "Authorization": f"Bearer {downloader.token()}"}
    with requests.get(url, headers=headers,
                      stream=True, timeout=(15, 60)) as response:
        response.raise_for_status()
        if response.status_code == 206 and not response.headers.get("Content-Range", "").startswith("bytes 0-"):
            raise RuntimeError("server returned a different TAR range")
        for block in response.iter_content(1024**2):
            data.extend(block[:limit-len(data)])
            if len(data) >= limit:
                break
    manifest = {"repository": "laion/BVD-V-55M", "revision": revision,
                "archive": "data/0000.tar", "downloaded_prefix_bytes": len(data),
                "whole_archive_sha256_verified": False, "sources": []}
    with tarfile.open(fileobj=io.BytesIO(data), mode="r|") as bundle:
        try:
            for member in bundle:
                if member.offset_data + member.size > len(data):
                    break
                if not member.isfile() or PurePosixPath(member.name).suffix != ".mp4":
                    continue
                payload = bundle.extractfile(member).read()
                name = f"bvd-{len(manifest['sources']):03d}.mp4"
                with (args.output / name).open("xb") as handle:
                    handle.write(payload)
                manifest["sources"].append({"path": name, "member": member.name,
                    "offset": member.offset_data, "bytes": len(payload),
                    "sha256": hashlib.sha256(payload).hexdigest()})
                if len(manifest["sources"]) >= args.count:
                    break
        except tarfile.ReadError:
            pass  # A bounded TAR prefix need not end at the archive EOF.
    if not manifest["sources"]:
        raise RuntimeError("no complete MP4 in the bounded prefix")
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
