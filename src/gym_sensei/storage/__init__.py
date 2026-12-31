"""Private, owner-namespaced object storage. Keys look like {owner}/{job}/r{rev}/{attempt-or-final}/{name}."""
from __future__ import annotations

import hashlib
import shutil
from functools import lru_cache
from pathlib import Path
from typing import Protocol

from gym_sensei.config import get_settings


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


class Storage(Protocol):
    def put_file(self, key: str, src: Path) -> tuple[str, int]: ...
    def get_to_path(self, key: str, dst: Path) -> Path: ...
    def local_path(self, key: str) -> Path | None: ...
    def exists(self, key: str) -> bool: ...
    def delete_prefix(self, prefix: str) -> None: ...


class LocalStorage:
    def __init__(self, root: Path):
        self.root = root.resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def _p(self, key: str) -> Path:
        p = (self.root / key).resolve()
        if not p.is_relative_to(self.root):
            raise ValueError("storage key escapes root")
        return p

    def put_file(self, key: str, src: Path) -> tuple[str, int]:
        dst = self._p(key)
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_suffix(dst.suffix + ".part")
        shutil.copyfile(src, tmp)
        digest = sha256_file(tmp)
        tmp.replace(dst)  # atomic within one filesystem
        return digest, dst.stat().st_size

    def get_to_path(self, key: str, dst: Path) -> Path:
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(self._p(key), dst)
        return dst

    def local_path(self, key: str) -> Path | None:
        p = self._p(key)
        return p if p.exists() else None

    def exists(self, key: str) -> bool:
        return self._p(key).exists()

    def delete_prefix(self, prefix: str) -> None:
        p = self._p(prefix)
        if p.is_dir():
            shutil.rmtree(p, ignore_errors=True)
        elif p.exists():
            p.unlink()


class S3Storage:
    def __init__(self, bucket: str, endpoint_url: str | None, region: str):
        import boto3  # optional dependency: pip install .[s3]

        self.bucket = bucket
        self.s3 = boto3.client("s3", endpoint_url=endpoint_url, region_name=region)

    def put_file(self, key: str, src: Path) -> tuple[str, int]:
        digest = sha256_file(src)
        self.s3.upload_file(str(src), self.bucket, key, ExtraArgs={"Metadata": {"sha256": digest}})
        return digest, src.stat().st_size

    def get_to_path(self, key: str, dst: Path) -> Path:
        dst.parent.mkdir(parents=True, exist_ok=True)
        self.s3.download_file(self.bucket, key, str(dst))
        return dst

    def local_path(self, key: str) -> Path | None:
        return None

    def exists(self, key: str) -> bool:
        try:
            self.s3.head_object(Bucket=self.bucket, Key=key)
            return True
        except Exception:  # noqa: BLE001
            return False

    def delete_prefix(self, prefix: str) -> None:
        pages = self.s3.get_paginator("list_objects_v2").paginate(Bucket=self.bucket, Prefix=prefix)
        for page in pages:
            objs = [{"Key": o["Key"]} for o in page.get("Contents", [])]
            if objs:
                self.s3.delete_objects(Bucket=self.bucket, Delete={"Objects": objs})


@lru_cache
def get_storage() -> Storage:
    s = get_settings()
    if s.storage_backend == "s3":
        return S3Storage(s.s3_bucket, s.s3_endpoint_url, s.s3_region)
    return LocalStorage(s.storage_root)
