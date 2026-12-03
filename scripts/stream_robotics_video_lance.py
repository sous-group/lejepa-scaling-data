#!/usr/bin/env python3
"""Download one robotics source part, convert, verify, and delete raw media."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shlex
import shutil
import subprocess
import tempfile
import time
from typing import Any
from urllib.parse import quote

import requests

try:
    from scripts import build_ssv2_full_video_lance_shard as media
    from scripts import robotics_video_lance as robotics
except ModuleNotFoundError:
    import build_ssv2_full_video_lance_shard as media
    import robotics_video_lance as robotics


FORMAT = "LeVJEPA streamed robotics part receipt v1"
HF_TOKEN_PATH = Path.home() / ".cache" / "huggingface" / "token"
GIB = 1 << 30


def slurm_query_id() -> str | None:
    job_id = os.environ.get("SLURM_ARRAY_JOB_ID") or os.environ.get("SLURM_JOB_ID")
    if not job_id or not job_id.isdigit():
        return None
    task_id = os.environ.get("SLURM_ARRAY_TASK_ID")
    if task_id and task_id.isdigit():
        return f"{job_id}_{task_id}"
    return job_id


def slurm_job_alive(query_id: str | None) -> bool:
    if not query_id or not re.fullmatch(r"[0-9]+(?:_[0-9]+)?", query_id):
        return False
    result = subprocess.run(
        ["squeue", "-h", "-j", query_id, "-o", "%i"],
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    return bool(result.stdout.strip())


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    return media.sha256_file(path)


def hf_token() -> str:
    value = os.environ.get("HF_TOKEN", "").strip()
    if not value and HF_TOKEN_PATH.is_file():
        value = HF_TOKEN_PATH.read_text().strip()
    if not value:
        raise RuntimeError("Hugging Face token is unavailable")
    return value


def hf_url(repo: str, revision: str, path: str) -> str:
    return (
        f"https://huggingface.co/datasets/{repo}/resolve/{revision}/"
        f"{quote(path, safe='/')}?download=true"
    )


def request_stream(url: str, *, offset: int = 0) -> requests.Response:
    headers = {"Authorization": f"Bearer {hf_token()}"}
    if offset:
        headers["Range"] = f"bytes={offset}-"
    last_error: Exception | None = None
    for attempt in range(10):
        try:
            response = requests.get(
                url,
                headers=headers,
                stream=True,
                allow_redirects=True,
                timeout=(30, 300),
            )
            if response.status_code in ({206} if offset else {200, 206}):
                return response
            if response.status_code not in {408, 429, 500, 502, 503, 504}:
                response.raise_for_status()
            retry_after = response.headers.get("retry-after")
            delay = float(retry_after) if retry_after else min(120.0, 2.0**attempt)
            response.close()
            time.sleep(max(1.0, delay))
        except (requests.RequestException, OSError) as error:
            last_error = error
            time.sleep(min(120.0, 2.0**attempt))
    raise RuntimeError(f"download failed after retries: {url}") from last_error


def download_file(
    *,
    repo: str,
    revision: str,
    relative: str,
    destination: Path,
    expected_bytes: int,
    expected_sha256: str,
) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix(destination.suffix + ".partial")
    offset = partial.stat().st_size if partial.is_file() else 0
    if offset > expected_bytes:
        partial.unlink()
        offset = 0
    response = request_stream(hf_url(repo, revision, relative), offset=offset)
    mode = "ab" if offset and response.status_code == 206 else "wb"
    if mode == "wb":
        offset = 0
    with partial.open(mode) as output:
        for block in response.iter_content(chunk_size=8 << 20):
            if block:
                output.write(block)
        output.flush()
        os.fsync(output.fileno())
    response.close()
    if partial.stat().st_size != expected_bytes:
        raise RuntimeError(
            f"download size mismatch for {relative}: "
            f"{partial.stat().st_size}/{expected_bytes}"
        )
    if sha256_file(partial) != expected_sha256:
        raise RuntimeError(f"download SHA-256 mismatch for {relative}")
    os.replace(partial, destination)


def download_hf_entry(
    plan: dict[str, Any], entry: dict[str, Any], raw: Path, download_workers: int
) -> None:
    if entry["kind"] == "hf_tar":
        download_file(
            repo=plan["repository"],
            revision=plan["revision"],
            relative=entry["rfilename"],
            destination=raw / Path(entry["rfilename"]).name,
            expected_bytes=int(entry["bytes"]),
            expected_sha256=str(entry["sha256"]),
        )
        return
    if entry["kind"] != "hf_files":
        raise RuntimeError(f"not a Hugging Face source entry: {entry['kind']}")

    def one(item: dict[str, Any]) -> None:
        destination = (raw / item["path"]).resolve()
        if not destination.is_relative_to(raw.resolve()):
            raise RuntimeError(f"unsafe Hugging Face source path: {item['path']}")
        download_file(
            repo=plan["repository"],
            revision=plan["revision"],
            relative=item["path"],
            destination=destination,
            expected_bytes=int(item["size"]),
            expected_sha256=str(item["sha256"]),
        )

    with ThreadPoolExecutor(max_workers=max(1, download_workers)) as pool:
        futures = [pool.submit(one, item) for item in entry["files"]]
        for completed, future in enumerate(as_completed(futures), start=1):
            future.result()
            if completed % 250 == 0 or completed == len(futures):
                print(
                    f"downloaded={completed}/{len(futures)} part={entry['index']}",
                    flush=True,
                )


def load_env_file(path: Path) -> dict[str, str]:
    result: dict[str, str] = {}
    for raw_line in path.read_text().splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        parsed = shlex.split(value, posix=True)
        result[key.strip()] = parsed[0] if parsed else ""
    return result


def download_egoverse_entry(
    entry: dict[str, Any], raw: Path, *, env_file: Path, s5cmd: Path, workers: int
) -> None:
    environment = os.environ.copy()
    environment.update(load_env_file(env_file))
    required = ("R2_ENDPOINT_URL", "R2_ACCESS_KEY_ID", "R2_SECRET_ACCESS_KEY")
    if any(not environment.get(key) for key in required):
        raise RuntimeError(f"EgoVerse access environment is incomplete: {env_file}")
    environment.update(
        AWS_ACCESS_KEY_ID=environment["R2_ACCESS_KEY_ID"],
        AWS_SECRET_ACCESS_KEY=environment["R2_SECRET_ACCESS_KEY"],
        AWS_DEFAULT_REGION="auto",
        AWS_REGION="auto",
    )
    commands = []
    for episode in entry["episodes"]:
        source = str(episode["zarr_processed_path"]).rstrip("/") + "/*"
        if not source.startswith("s3://"):
            source = "s3://rldb/" + source.lstrip("/")
        episode_hash = str(episode["episode_hash"])
        commands.append(f'sync "{source}" "{raw / episode_hash}/"')
    batch = raw / "_s5cmd_sync.txt"
    batch.parent.mkdir(parents=True, exist_ok=True)
    batch.write_text("\n".join(commands) + "\n")
    try:
        subprocess.run(
            [
                str(s5cmd),
                "--log",
                "error",
                "--stat",
                "--endpoint-url",
                environment["R2_ENDPOINT_URL"],
                "--numworkers",
                str(max(1, workers)),
                "run",
                str(batch),
            ],
            check=True,
            env=environment,
        )
    finally:
        batch.unlink(missing_ok=True)
    for episode in entry["episodes"]:
        episode_root = raw / str(episode["episode_hash"])
        if not (episode_root / "zarr.json").is_file():
            raise RuntimeError(f"incomplete EgoVerse episode download: {episode_root}")


def receipt_path(root: Path, index: int) -> Path:
    return root / "streaming" / "receipts" / f"{index:06d}.json"


def valid_receipt(
    root: Path, plan: dict[str, Any], plan_sha256: str, index: int
) -> bool:
    receipt_file = receipt_path(root, index)
    state_file = robotics.part_path(root, index) / "state.json"
    if not receipt_file.is_file() or not state_file.is_file():
        return False
    receipt = json.loads(receipt_file.read_text())
    return bool(
        receipt.get("format") == FORMAT
        and receipt.get("status") == "complete"
        and receipt.get("dataset") == plan["dataset"]
        and receipt.get("plan_sha256") == plan_sha256
        and int(receipt.get("index", -1)) == index
        and receipt.get("source_entry_sha256")
        == robotics.canonical_hash(plan["files"][index])
        and receipt.get("part_state_sha256") == sha256_file(state_file)
        and receipt.get("raw_deleted") is True
    )


def write_receipt(
    root: Path,
    plan: dict[str, Any],
    plan_sha256: str,
    index: int,
    state: dict[str, Any],
) -> None:
    path = receipt_path(root, index)
    payload = {
        "format": FORMAT,
        "status": "complete",
        "dataset": plan["dataset"],
        "repository": plan["repository"],
        "revision": plan["revision"],
        "plan_sha256": plan_sha256,
        "index": index,
        "source_entry_sha256": robotics.canonical_hash(plan["files"][index]),
        "part_state_sha256": sha256_file(robotics.part_path(root, index) / "state.json"),
        "source_bytes": int(plan["files"][index].get("bytes", 0)),
        "source_videos": int(state["source_videos"]),
        "input_source_videos": int(state.get("input_source_videos", state["source_videos"])),
        "rejected_source_videos": int(state.get("rejected_source_videos", 0)),
        "output_rows": int(state["output"]["rows"]),
        "output_bytes": int(state["output"]["lance_filesystem_bytes"]),
        "verification": "full metadata, full blob SHA-256, indexed range, and decode readback",
        "raw_location": "node-local scratch only",
        "raw_deleted": True,
        "completed_at": utc_now(),
    }
    media.atomic_bytes(path, media.canonical_json(payload))


class NodeLocalReservation:
    """Serialize admission to node-local scratch without holding the lock while waiting."""

    def __init__(
        self,
        scratch_parent: Path,
        entry: dict[str, Any],
        minimum_free: int,
        wait_seconds: int,
    ):
        self.scratch_parent = scratch_parent
        self.minimum_free = minimum_free
        self.wait_seconds = wait_seconds
        source_bytes = int(entry.get("bytes", 0))
        factor = 2.0 if entry.get("kind") == "egoverse_zarr_batch" else 1.25
        self.bytes = max(4 * GIB, int(source_bytes * factor))
        query_id = slurm_query_id()
        identity = (query_id or str(os.getpid())).replace("_", "-")
        self.directory = scratch_parent.parent / ".levjepa-robotics-reservations"
        self.path = self.directory / f"{identity}-{os.getpid()}.json"
        self.lock_path = self.directory / "lock"

    def _try_acquire(self) -> tuple[bool, int, int]:
        self.directory.mkdir(mode=0o2775, parents=True, exist_ok=True)
        with self.lock_path.open("a+") as lock:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            active = 0
            for path in self.directory.glob("*.json"):
                try:
                    reservation = json.loads(path.read_text())
                    if not slurm_job_alive(reservation.get("slurm_query_id")):
                        path.unlink(missing_ok=True)
                        continue
                    active += int(reservation["bytes"])
                except (OSError, ValueError, KeyError, json.JSONDecodeError):
                    path.unlink(missing_ok=True)
            free = shutil.disk_usage(self.scratch_parent).free
            if free - active - self.bytes < self.minimum_free:
                return False, free, active
            media.atomic_bytes(
                self.path,
                media.canonical_json(
                    {
                        "slurm_query_id": slurm_query_id(),
                        "bytes": self.bytes,
                        "pid": os.getpid(),
                        "created_at": utc_now(),
                    }
                ),
            )
            return True, free, active

    def __enter__(self):
        deadline = time.monotonic() + self.wait_seconds
        while True:
            acquired, free, active = self._try_acquire()
            if acquired:
                print(
                    f"node_local_reserved bytes={self.bytes} free={free} "
                    f"other_reservations={active}",
                    flush=True,
                )
                return self
            if time.monotonic() >= deadline:
                raise RuntimeError(
                    "node-local scratch admission timed out: "
                    f"free={free} active_reservations={active} "
                    f"requested={self.bytes} minimum_free={self.minimum_free}"
                )
            print(
                f"node_local_wait free={free} other_reservations={active} "
                f"requested={self.bytes} minimum_free={self.minimum_free}",
                flush=True,
            )
            time.sleep(30)

    def __exit__(self, *_args):
        self.path.unlink(missing_ok=True)


class SpaceReservation:
    def __init__(self, root: Path, entry: dict[str, Any], minimum_free: int):
        self.root = root
        self.minimum_free = minimum_free
        source_bytes = int(entry.get("bytes", 0))
        self.bytes = max(20 * GIB, 2 * source_bytes)
        job = os.environ.get("SLURM_JOB_ID", str(os.getpid()))
        task = os.environ.get("SLURM_ARRAY_TASK_ID", "0")
        dataset = root.name
        self.directory = root.parent / ".robotics-video-lance-reservations"
        self.path = self.directory / f"{dataset}-{job}-{task}.json"
        self.lock_path = self.directory / "lock"

    def __enter__(self):
        self.directory.mkdir(parents=True, exist_ok=True)
        with self.lock_path.open("a+") as lock:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            active = 0
            for path in self.directory.glob("*.json"):
                try:
                    reservation = json.loads(path.read_text())
                    job_id = str(reservation.get("job_id", ""))
                    query_id = reservation.get("slurm_query_id") or job_id
                    if not slurm_job_alive(query_id):
                        path.unlink(missing_ok=True)
                        continue
                    active += int(reservation["bytes"])
                except (OSError, ValueError, KeyError, json.JSONDecodeError):
                    path.unlink(missing_ok=True)
            free = shutil.disk_usage(self.root).free
            if free - active - self.bytes < self.minimum_free:
                raise RuntimeError(
                    "shared-filesystem space guard refused this part: "
                    f"free={free} active_reservations={active} "
                    f"requested={self.bytes} minimum_free={self.minimum_free}"
                )
            job_id = os.environ.get("SLURM_JOB_ID", str(os.getpid()))
            media.atomic_bytes(
                self.path,
                media.canonical_json(
                    {
                        "job_id": job_id,
                        "slurm_query_id": slurm_query_id(),
                        "array_task_id": os.environ.get("SLURM_ARRAY_TASK_ID"),
                        "dataset": self.root.name,
                        "bytes": self.bytes,
                        "created_at": utc_now(),
                    }
                ),
            )
        return self

    def __exit__(self, *_args):
        self.path.unlink(missing_ok=True)


def run(args: argparse.Namespace) -> dict[str, Any]:
    root = args.root.resolve()
    plan_path = args.plan.resolve()
    plan = json.loads(plan_path.read_text())
    plan_sha256 = sha256_file(plan_path)
    index = int(args.index)
    if not 0 <= index < len(plan["files"]):
        raise RuntimeError("worker index outside source plan")
    if valid_receipt(root, plan, plan_sha256, index):
        print(f"receipt_verified index={index}", flush=True)
        return json.loads(receipt_path(root, index).read_text())

    scratch_parent = args.scratch_parent.resolve()
    if not scratch_parent.is_dir():
        raise RuntimeError(f"node-local scratch parent is absent: {scratch_parent}")
    entry = plan["files"][index]
    with NodeLocalReservation(
        scratch_parent,
        entry,
        args.node_local_minimum_free_bytes,
        args.node_local_reservation_wait_seconds,
    ):
        scratch = Path(
            tempfile.mkdtemp(
                prefix=f"levjepa-{plan['dataset']}-{index:06d}-", dir=scratch_parent
            )
        )
        raw = scratch / "raw"
        raw.mkdir()
        try:
            with SpaceReservation(root, entry, args.shared_minimum_free_bytes):
                if robotics.part_path(root, index).is_dir():
                    print(f"part_exists_full_reverify index={index}", flush=True)
                    state = robotics.verify_part(root, plan, plan_sha256, index)
                else:
                    started = time.monotonic()
                    if entry["kind"] in {"hf_tar", "hf_files"}:
                        download_hf_entry(plan, entry, raw, args.download_workers)
                    elif entry["kind"] == "egoverse_zarr_batch":
                        if args.egoverse_env is None or args.s5cmd is None:
                            raise RuntimeError(
                                "EgoVerse worker requires --egoverse-env and --s5cmd"
                            )
                        download_egoverse_entry(
                            entry,
                            raw,
                            env_file=args.egoverse_env.resolve(),
                            s5cmd=args.s5cmd.resolve(),
                            workers=args.download_workers,
                        )
                    else:
                        raise RuntimeError(f"unsupported source kind: {entry['kind']}")
                    print(
                        f"download_complete index={index} "
                        f"seconds={time.monotonic()-started:.1f}",
                        flush=True,
                    )
                    state = robotics.convert_part(
                        root=root,
                        plan=plan,
                        plan_sha256=plan_sha256,
                        index=index,
                        media_root=raw,
                        workers=args.convert_workers,
                    )
                # Full verify above is the destructive boundary. Raw data is only
                # node-local and is removed before the durable receipt is published.
                shutil.rmtree(raw)
                if raw.exists():
                    raise RuntimeError(f"raw source deletion failed: {raw}")
                write_receipt(root, plan, plan_sha256, index, state)
                print(
                    f"part_complete index={index} rows={state['output']['rows']} "
                    f"raw_deleted=1",
                    flush=True,
                )
                return json.loads(receipt_path(root, index).read_text())
        finally:
            if scratch.exists():
                shutil.rmtree(scratch, ignore_errors=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--index", type=int, required=True)
    parser.add_argument("--scratch-parent", type=Path, required=True)
    parser.add_argument("--convert-workers", type=int, default=14)
    parser.add_argument("--download-workers", type=int, default=16)
    parser.add_argument("--egoverse-env", type=Path)
    parser.add_argument("--s5cmd", type=Path)
    parser.add_argument("--node-local-minimum-free-bytes", type=int, default=60 * GIB)
    parser.add_argument(
        "--node-local-reservation-wait-seconds", type=int, default=20 * 3600
    )
    parser.add_argument("--shared-minimum-free-bytes", type=int, default=500 * GIB)
    args = parser.parse_args()
    print(json.dumps(run(args), indent=2), flush=True)


if __name__ == "__main__":
    main()
