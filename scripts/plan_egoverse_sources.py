#!/usr/bin/env python3
"""Freeze the current public EgoVerse episode catalog into bounded batches."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shlex
from typing import Any

import boto3
from sqlalchemy import URL, create_engine, text

try:
    from scripts import build_ssv2_full_video_lance_shard as media
    from scripts.plan_robotics_sources import FORMAT
except ModuleNotFoundError:
    import build_ssv2_full_video_lance_shard as media
    from plan_robotics_sources import FORMAT


def load_env(path: Path) -> dict[str, str]:
    result: dict[str, str] = {}
    for line in path.read_text().splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        key, value = line.split("=", 1)
        parsed = shlex.split(value)
        result[key] = parsed[0] if parsed else ""
    return result


def db_config(environment: dict[str, str]) -> dict[str, Any]:
    client = boto3.client(
        "secretsmanager",
        region_name=environment.get("AWS_REGION", "us-east-2"),
        aws_access_key_id=environment["AWS_ACCESS_KEY_ID"],
        aws_secret_access_key=environment["AWS_SECRET_ACCESS_KEY"],
    )
    response = client.get_secret_value(SecretId=environment["SECRETS_ARN"])
    return json.loads(response["SecretString"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env-file", type=Path, required=True)
    parser.add_argument("--egoverse-repo", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--target-frames-per-part", type=int, default=1_000_000)
    parser.add_argument("--max-episodes-per-part", type=int, default=2_000)
    args = parser.parse_args()
    environment = load_env(args.env_file.resolve())
    cfg = db_config(environment)
    engine = create_engine(
        URL.create(
            "postgresql+psycopg",
            username=cfg.get("username", cfg.get("user")),
            password=cfg.get("password"),
            host=cfg.get("host"),
            port=int(cfg.get("port", 5432)),
            database=cfg.get("dbname", "appdb"),
            query={"sslmode": "require"},
        ),
        pool_pre_ping=True,
    )
    query = text(
        """
        SELECT episode_hash, zarr_processed_path, num_frames, embodiment, task,
               rig_name, is_eval
        FROM app.episodes
        WHERE COALESCE(is_deleted, false) = false
          AND zarr_processed_path IS NOT NULL
          AND btrim(zarr_processed_path) <> ''
        ORDER BY episode_hash
        """
    )
    episodes: list[dict[str, Any]] = []
    with engine.connect().execution_options(stream_results=True) as connection:
        result = connection.execute(query)
        while rows := result.fetchmany(10_000):
            for row in rows:
                mapping = row._mapping
                episodes.append(
                    {
                        "episode_hash": str(mapping["episode_hash"]),
                        "zarr_processed_path": str(mapping["zarr_processed_path"]),
                        "num_frames": int(mapping["num_frames"] or -1),
                        "embodiment": str(mapping["embodiment"] or ""),
                        "task": str(mapping["task"] or ""),
                        "rig_name": str(mapping["rig_name"] or ""),
                        "is_eval": bool(mapping["is_eval"]),
                    }
                )
    if not episodes:
        raise RuntimeError("public EgoVerse episode catalog is empty")

    batches: list[list[dict[str, Any]]] = []
    current: list[dict[str, Any]] = []
    current_frames = 0
    for episode in episodes:
        estimate = max(1, int(episode["num_frames"]))
        if current and (
            current_frames + estimate > args.target_frames_per_part
            or len(current) >= args.max_episodes_per_part
        ):
            batches.append(current)
            current = []
            current_frames = 0
        current.append(episode)
        current_frames += estimate
    if current:
        batches.append(current)

    # The R2 object sizes are not exposed by the SQL table. A conservative
    # 50-KiB/JPEG estimate is used only for concurrent free-space reservations;
    # every downloaded object and converted blob is still fully verified.
    files = []
    for index, batch in enumerate(batches):
        known_frames = sum(max(1, int(item["num_frames"])) for item in batch)
        files.append(
            {
                "index": index,
                "kind": "egoverse_zarr_batch",
                "name": f"episodes-{index:05d}",
                "episodes": batch,
                "source_episodes": len(batch),
                "videos": len(batch),
                "known_source_frames": known_frames,
                "bytes": known_frames * 50 * 1024,
                "bytes_semantics": "conservative reservation estimate; not source identity",
            }
        )
    revision = __import__("subprocess").check_output(
        ["git", "-C", str(args.egoverse_repo.resolve()), "rev-parse", "HEAD"],
        text=True,
    ).strip()
    known_frames = sum(max(0, int(item["num_frames"])) for item in episodes)
    plan = {
        "format": FORMAT,
        "status": "complete",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "dataset": "egoverse",
        "repository": "GaTech-RL2/EgoVerse + public rldb R2",
        "revision": revision,
        "source_kind": "egoverse_zarr_batch",
        "selection_policy": "all non-deleted SQL episodes with a current zarr_processed_path",
        "source_parts": len(files),
        "source_episodes": len(episodes),
        "source_videos": len(episodes),
        "known_source_frames": known_frames,
        "estimated_hours_at_30fps": known_frames / 30.0 / 3600.0,
        "source_bytes": sum(int(item["bytes"]) for item in files),
        "source_bytes_semantics": "conservative reservation estimate; actual R2 bytes unknown",
        "files": files,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    media.atomic_bytes(args.output, media.canonical_json(plan))
    print(
        json.dumps(
            {
                "output": str(args.output),
                "revision": revision,
                "source_parts": len(files),
                "source_episodes": len(episodes),
                "estimated_hours_at_30fps": plan["estimated_hours_at_30fps"],
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
