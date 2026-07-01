"""Object-storage fetchers behind a swappable interface.

The ``key`` input path of ``POST /extract`` reads a file from object storage. The
default :class:`S3StorageFetcher` works with any S3-compatible store (AWS S3,
MinIO) via boto3. Alternative backends implement :class:`StorageFetcher`.
"""

from __future__ import annotations

import os
from typing import Protocol, runtime_checkable

import boto3

_MIME_BY_EXT = {
    ".pdf": "application/pdf",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".tif": "image/tiff",
    ".tiff": "image/tiff",
    ".webp": "image/webp",
    ".bmp": "image/bmp",
}


def guess_mime(key: str) -> str:
    ext = os.path.splitext(key)[1].lower()
    return _MIME_BY_EXT.get(ext, "application/octet-stream")


@runtime_checkable
class StorageFetcher(Protocol):
    def fetch(self, key: str) -> tuple[bytes, str]:
        """Return ``(file_bytes, mime_type)`` for ``key``."""
        ...


class S3StorageFetcher:
    def __init__(
        self,
        *,
        endpoint_url: str | None,
        region: str,
        bucket: str,
        access_key: str,
        secret_key: str,
    ):
        self._bucket = bucket
        self._client = boto3.client(
            "s3",
            endpoint_url=endpoint_url,
            region_name=region,
            aws_access_key_id=access_key,
            aws_secret_access_key=secret_key,
        )

    def fetch(self, key: str) -> tuple[bytes, str]:
        obj = self._client.get_object(Bucket=self._bucket, Key=key)
        data = obj["Body"].read()
        return data, guess_mime(key)
