import asyncio
from pathlib import Path

import httpx
import pytest

from clipmind.config import MB, Settings
from clipmind.storage import Storage, StorageError, open_storage

pytestmark = pytest.mark.integration


async def test_multipart_upload_with_presigned_parts_and_resume(storage: Storage) -> None:
    key = "videos/x/source"
    upload_id = await storage.create_multipart(key, "video/mp4")
    first = b"a" * (5 * MB)  # S3 minimum for every part but the last
    second = b"b" * 1234

    async with httpx.AsyncClient() as http:
        url = await storage.presign_part(key, upload_id, 1)
        response = await http.put(url, content=first)
        assert response.status_code == 200

        # The browser "reloads": the server tells which parts it already has.
        parts = await storage.list_parts(key, upload_id)
        assert [(p.number, p.size) for p in parts] == [(1, len(first))]

        url = await storage.presign_part(key, upload_id, 2)
        assert (await http.put(url, content=second)).status_code == 200

    size = await storage.complete_multipart(key, upload_id)
    assert size == len(first) + len(second)
    assert await storage.read_range(key, 3) == b"aaa"


async def test_complete_without_parts_fails(storage: Storage) -> None:
    upload_id = await storage.create_multipart("k", "video/mp4")
    with pytest.raises(StorageError):
        await storage.complete_multipart("k", upload_id)
    await storage.abort_multipart("k", upload_id)


async def test_presigned_get_expires(storage: Storage) -> None:
    await storage.put_bytes("videos/x/hls/master.m3u8", b"#EXTM3U\n")
    async with httpx.AsyncClient() as http:
        url = await storage.presign_get("videos/x/hls/master.m3u8", ttl=1)
        ok = await http.get(url)
        assert ok.status_code == 200
        assert ok.headers["content-type"] == "application/vnd.apple.mpegurl"
        assert (await http.get(url.split("?")[0])).status_code == 403  # bucket is private
        await asyncio.sleep(2.1)
        assert (await http.get(url)).status_code == 403


async def test_public_endpoint_is_used_for_signing(storage: Storage) -> None:
    settings = Settings(s3_public_endpoint_url="https://media.example.com")
    async with open_storage(settings) as other:
        url = await other.presign_get("videos/x/poster.jpg")
    assert url.startswith("https://media.example.com/clipmind/videos/x/poster.jpg?")


async def test_upload_dir_total_size_and_delete_prefix(storage: Storage, tmp_path: Path) -> None:
    (tmp_path / "720p").mkdir()
    (tmp_path / "720p" / "seg_000.ts").write_bytes(b"x" * 10)
    (tmp_path / "master.m3u8").write_bytes(b"y" * 5)
    assert await storage.upload_dir("videos/a/hls/", tmp_path) == 2
    await storage.put_bytes("videos/b/source", b"z")
    assert await storage.total_size("videos/a/") == 15
    assert await storage.delete_prefix("videos/a/") == 2
    assert await storage.total_size() == 1
    target = tmp_path / "out" / "source"
    await storage.download_file("videos/b/source", target)
    assert target.read_bytes() == b"z"
