"""Evidence copies and difference-map caches: Cloudflare R2 when configured,
a local folder otherwise (development, and scripts/evaluate_accuracy.py).

Hosts like Render wipe the local disk on every deploy, so production sets the
R2_* variables. Nothing here is served directly: every image still goes through
/evidence/{id}/image, which checks it against its stored SHA-256 first.
"""
import os
from pathlib import Path

# Anchored to this file rather than the working directory, so starting the
# server from the repo root and from backend/ do not use two different folders.
LOCAL_DIR = Path(__file__).resolve().parent / "uploads"

_client = None


def _r2():
    """(client, bucket) when R2 is configured, else None."""
    global _client
    bucket = os.getenv("R2_BUCKET")
    account = os.getenv("R2_ACCOUNT_ID")
    key = os.getenv("R2_ACCESS_KEY_ID")
    secret = os.getenv("R2_SECRET_ACCESS_KEY")
    if not (bucket and account and key and secret):
        return None
    if _client is None:
        import boto3

        _client = boto3.client(
            "s3",
            endpoint_url=f"https://{account}.r2.cloudflarestorage.com",
            aws_access_key_id=key,
            aws_secret_access_key=secret,
            region_name="auto",
        )
    return _client, bucket


def put(key: str, data: bytes) -> None:
    r2 = _r2()
    if r2:
        r2[0].put_object(Bucket=r2[1], Key=key, Body=data)
        return
    path = LOCAL_DIR / key
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def get(key: str) -> bytes | None:
    """The stored bytes, or None if there is no such object."""
    r2 = _r2()
    if r2:
        try:
            return r2[0].get_object(Bucket=r2[1], Key=key)["Body"].read()
        except r2[0].exceptions.NoSuchKey:
            return None
    path = LOCAL_DIR / key
    return path.read_bytes() if path.is_file() else None


def delete(key: str) -> None:
    r2 = _r2()
    if r2:
        r2[0].delete_object(Bucket=r2[1], Key=key)
        return
    (LOCAL_DIR / key).unlink(missing_ok=True)


def delete_prefix(prefix: str) -> None:
    r2 = _r2()
    if r2:
        client, bucket = r2
        for page in client.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=prefix):
            for obj in page.get("Contents", []):
                client.delete_object(Bucket=bucket, Key=obj["Key"])
        return
    for path in LOCAL_DIR.glob(f"{prefix}*"):
        if path.is_file():
            path.unlink()
