"""Object storage (MinIO, S3-compatible) through aiobotocore.

The bucket is private. Browsers only ever get presigned, expiring links:

* upload: S3 multipart, one presigned ``UploadPart`` URL per part, so the file goes straight
  from the browser to MinIO and never through the API;
* playback: presigned ``GetObject`` URLs (HLS segments, poster, sprite, subtitles).

Two clients: ``internal`` talks to MinIO inside the cluster; ``public`` only signs URLs for the
address browsers use (signing is offline, so the public client never connects anywhere).
"""

import contextlib
import logging
import mimetypes
from collections.abc import AsyncIterator
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from aiobotocore.config import AioConfig
from aiobotocore.session import get_session
from botocore.exceptions import ClientError

from clipmind.config import Settings

if TYPE_CHECKING:
    from types_aiobotocore_s3 import S3Client

log = logging.getLogger(__name__)

CONTENT_TYPES = {
    ".m3u8": "application/vnd.apple.mpegurl",
    ".ts": "video/mp2t",
    ".m4s": "video/iso.segment",
    ".vtt": "text/vtt",
    ".jpg": "image/jpeg",
    ".ogg": "audio/ogg",
    ".json": "application/json",
}


def content_type_for(path: str) -> str:
    suffix = Path(path).suffix.lower()
    return CONTENT_TYPES.get(suffix) or mimetypes.guess_type(path)[0] or "application/octet-stream"


def _files(directory: Path) -> list[Path]:
    return sorted(p for p in directory.rglob("*") if p.is_file())


@dataclass(frozen=True)
class UploadedPart:
    number: int
    etag: str
    size: int


class StorageError(Exception):
    pass


class Storage:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.bucket = settings.s3_bucket
        self._stack = contextlib.AsyncExitStack()
        self._internal: S3Client | None = None
        self._public: S3Client | None = None

    def _client_kwargs(self, endpoint: str) -> dict[str, Any]:
        return {
            "endpoint_url": endpoint,
            "aws_access_key_id": self.settings.s3_access_key.get_secret_value(),
            "aws_secret_access_key": self.settings.s3_secret_key.get_secret_value(),
            "region_name": self.settings.s3_region,
            "config": AioConfig(
                signature_version="s3v4",
                s3={"addressing_style": "path"},
                retries={"max_attempts": 3, "mode": "standard"},
            ),
        }

    async def open(self) -> "Storage":
        session = get_session()
        self._internal = await self._stack.enter_async_context(
            session.create_client("s3", **self._client_kwargs(self.settings.s3_endpoint_url))
        )
        self._public = await self._stack.enter_async_context(
            session.create_client("s3", **self._client_kwargs(self.settings.s3_public_endpoint_url))
        )
        return self

    async def close(self) -> None:
        await self._stack.aclose()
        self._internal = self._public = None

    @property
    def client(self) -> "S3Client":
        if self._internal is None:
            raise RuntimeError("Storage is not open")
        return self._internal

    @property
    def signer(self) -> "S3Client":
        if self._public is None:
            raise RuntimeError("Storage is not open")
        return self._public

    # --- bucket ---------------------------------------------------------------------------

    async def ensure_bucket(self, cors_origins: list[str] | None = None) -> None:
        """Create the bucket if missing and allow browser uploads from the app's origin."""
        try:
            await self.client.head_bucket(Bucket=self.bucket)
        except ClientError:
            await self.client.create_bucket(Bucket=self.bucket)
            log.info("bucket created", extra={"bucket": self.bucket})
        if cors_origins:
            try:
                await self.client.put_bucket_cors(
                    Bucket=self.bucket,
                    CORSConfiguration={
                        "CORSRules": [
                            {
                                "AllowedOrigins": cors_origins,
                                "AllowedMethods": ["GET", "PUT", "HEAD"],
                                "AllowedHeaders": ["*"],
                                "ExposeHeaders": ["ETag"],
                                "MaxAgeSeconds": 3600,
                            }
                        ]
                    },
                )
            except ClientError as exc:  # MinIO configures CORS server-wide (env), not per bucket
                log.info("bucket CORS not set: %s", exc.response.get("Error", {}).get("Code"))

    # --- multipart upload -----------------------------------------------------------------

    async def create_multipart(self, key: str, content_type: str) -> str:
        response = await self.client.create_multipart_upload(
            Bucket=self.bucket, Key=key, ContentType=content_type
        )
        return response["UploadId"]

    async def presign_part(self, key: str, upload_id: str, part_number: int) -> str:
        return await self.signer.generate_presigned_url(
            "upload_part",
            Params={
                "Bucket": self.bucket,
                "Key": key,
                "UploadId": upload_id,
                "PartNumber": part_number,
            },
            ExpiresIn=self.settings.signed_url_ttl_seconds,
        )

    async def list_parts(self, key: str, upload_id: str) -> list[UploadedPart]:
        parts: list[UploadedPart] = []
        marker = 0
        while True:
            response = await self.client.list_parts(
                Bucket=self.bucket, Key=key, UploadId=upload_id, PartNumberMarker=marker
            )
            for part in response.get("Parts", []):
                parts.append(UploadedPart(part["PartNumber"], part["ETag"], part["Size"]))
            if not response.get("IsTruncated"):
                return parts
            marker = response["NextPartNumberMarker"]

    async def complete_multipart(self, key: str, upload_id: str) -> int:
        """Assemble the parts the server actually has (not what the browser claims)."""
        parts = await self.list_parts(key, upload_id)
        if not parts:
            raise StorageError("no parts uploaded")
        await self.client.complete_multipart_upload(
            Bucket=self.bucket,
            Key=key,
            UploadId=upload_id,
            MultipartUpload={"Parts": [{"PartNumber": p.number, "ETag": p.etag} for p in parts]},
        )
        return await self.size(key) or 0

    async def abort_multipart(self, key: str, upload_id: str) -> None:
        with contextlib.suppress(ClientError):
            await self.client.abort_multipart_upload(
                Bucket=self.bucket, Key=key, UploadId=upload_id
            )

    # --- objects --------------------------------------------------------------------------

    async def size(self, key: str) -> int | None:
        try:
            response = await self.client.head_object(Bucket=self.bucket, Key=key)
        except ClientError:
            return None
        return response["ContentLength"]

    async def read_range(self, key: str, length: int) -> bytes:
        response = await self.client.get_object(
            Bucket=self.bucket, Key=key, Range=f"bytes=0-{length - 1}"
        )
        async with response["Body"] as body:
            return await body.read()

    async def get_bytes(self, key: str) -> bytes:
        response = await self.client.get_object(Bucket=self.bucket, Key=key)
        async with response["Body"] as body:
            return await body.read()

    async def put_bytes(self, key: str, data: bytes, content_type: str | None = None) -> None:
        content_type = content_type or content_type_for(key)
        await self.client.put_object(
            Bucket=self.bucket, Key=key, Body=data, ContentType=content_type
        )

    async def upload_file(self, key: str, path: Path) -> None:
        with path.open("rb") as handle:
            await self.client.put_object(
                Bucket=self.bucket, Key=key, Body=handle, ContentType=content_type_for(key)
            )

    async def upload_dir(self, prefix: str, directory: Path) -> int:
        files = _files(directory)
        for path in files:
            await self.upload_file(prefix + path.relative_to(directory).as_posix(), path)
        return len(files)

    async def download_file(self, key: str, path: Path, chunk: int = 1024 * 1024) -> None:
        response = await self.client.get_object(Bucket=self.bucket, Key=key)
        path.parent.mkdir(parents=True, exist_ok=True)
        async with response["Body"] as body:
            with path.open("wb") as handle:
                while data := await body.read(chunk):
                    handle.write(data)

    async def iter_keys(self, prefix: str) -> AsyncIterator[tuple[str, int]]:
        paginator = self.client.get_paginator("list_objects_v2")
        async for page in paginator.paginate(Bucket=self.bucket, Prefix=prefix):
            for obj in page.get("Contents", []):
                yield obj["Key"], obj["Size"]

    async def list_folders(self, prefix: str) -> list[str]:
        """Immediate "sub-folders" under a prefix (S3 common prefixes), e.g. ``videos/<id>/``."""
        paginator = self.client.get_paginator("list_objects_v2")
        folders: list[str] = []
        async for page in paginator.paginate(Bucket=self.bucket, Prefix=prefix, Delimiter="/"):
            folders.extend(p["Prefix"] for p in page.get("CommonPrefixes", []))
        return folders

    async def delete_prefix(self, prefix: str) -> int:
        keys = [key async for key, _ in self.iter_keys(prefix)]
        for start in range(0, len(keys), 1000):
            batch = keys[start : start + 1000]
            await self.client.delete_objects(
                Bucket=self.bucket, Delete={"Objects": [{"Key": k} for k in batch], "Quiet": True}
            )
        return len(keys)

    async def total_size(self, prefix: str = "") -> int:
        return sum([size async for _, size in self.iter_keys(prefix)])

    async def presign_get(
        self,
        key: str,
        *,
        ttl: int | None = None,
        download_name: str | None = None,
        internal: bool = False,
    ) -> str:
        """Expiring GET link; ``internal`` signs for the in-cluster address (ffmpeg input)."""
        params: dict[str, Any] = {"Bucket": self.bucket, "Key": key}
        if download_name:
            params["ResponseContentDisposition"] = f'attachment; filename="{download_name}"'
        client = self.client if internal else self.signer
        return await client.generate_presigned_url(
            "get_object", Params=params, ExpiresIn=ttl or self.settings.signed_url_ttl_seconds
        )


@contextlib.asynccontextmanager
async def open_storage(settings: Settings) -> AsyncIterator[Storage]:
    storage = await Storage(settings).open()
    try:
        yield storage
    finally:
        await storage.close()
