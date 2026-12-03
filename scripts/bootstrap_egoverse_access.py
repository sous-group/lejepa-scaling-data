#!/usr/bin/env python3
"""Create a private runtime env from EgoVerse's documented public access path."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import shlex

import boto3

try:
    from scripts import build_ssv2_full_video_lance_shard as media
except ModuleNotFoundError:
    import build_ssv2_full_video_lance_shard as media


def one(pattern: str, text: str, name: str) -> str:
    match = re.search(pattern, text)
    if not match:
        raise RuntimeError(f"official EgoVerse README no longer documents {name}")
    return match.group(1).strip()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--egoverse-repo", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    readme = (args.egoverse_repo.resolve() / "README.md").read_text()
    access = one(r"AccessKeyId:\s*([A-Z0-9]+)", readme, "public access key")
    secret = one(r"SecretAccessKey:\s*([^\s`]+)", readme, "public secret key")
    region = "us-east-2"
    client = boto3.client(
        "secretsmanager",
        region_name=region,
        aws_access_key_id=access,
        aws_secret_access_key=secret,
    )
    db_name = "rds/appdb/appuser-readonly"
    r2_name = "r2/rldb/public/credentials"
    db = client.describe_secret(SecretId=db_name)
    r2_secret = client.get_secret_value(SecretId=r2_name)
    r2 = json.loads(r2_secret["SecretString"])
    required = ("access_key_id", "secret_access_key", "endpoint_url")
    if any(not r2.get(key) for key in required):
        raise RuntimeError("EgoVerse public R2 secret is incomplete")
    values = {
        "AWS_ACCESS_KEY_ID": access,
        "AWS_SECRET_ACCESS_KEY": secret,
        "AWS_DEFAULT_REGION": region,
        "AWS_REGION": region,
        "SECRETS_ARN": str(db["ARN"]),
        "R2_ACCESS_KEY_ID": str(r2["access_key_id"]),
        "R2_SECRET_ACCESS_KEY": str(r2["secret_access_key"]),
        "R2_ENDPOINT_URL": str(r2["endpoint_url"]),
        "AWS_ENDPOINT_URL_S3": str(r2["endpoint_url"]),
        "S3_ENDPOINT_URL": str(r2["endpoint_url"]),
        "BUCKET": "rldb",
    }
    if r2.get("session_token"):
        values["R2_SESSION_TOKEN"] = str(r2["session_token"])
    encoded = "".join(f"{key}={shlex.quote(value)}\n" for key, value in values.items())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    media.atomic_bytes(args.output, encoded.encode("utf-8"))
    os.chmod(args.output, 0o600)
    print(
        json.dumps(
            {
                "status": "complete",
                "output": str(args.output),
                "mode": "official-public-read-only",
                "permissions": oct(args.output.stat().st_mode & 0o777),
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
