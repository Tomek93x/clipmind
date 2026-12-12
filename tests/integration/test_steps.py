"""The real steps end to end: MinIO + PostgreSQL + ffmpeg, fake AI providers."""

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from clipmind import db as db_module
from clipmind import media
from clipmind.models import (
    StepStatus,
    Transcript,
    TranscriptChunk,
    User,
    UserKind,
    Video,
    VideoStatus,
)
from clipmind.pipeline import orchestrator
from clipmind.pipeline.steps import REGISTRY
from clipmind.services.cleanup import cleanup_expired
from clipmind.storage import Storage
from helpers import Harness

pytestmark = pytest.mark.integration


async def upload_video(
    db: AsyncSession, h: Harness, storage: Storage, data: bytes, kind: UserKind = UserKind.DEMO
) -> Video:
    user = User(kind=kind, display_name="Test")
    video = Video(
        owner=user,
        title="Clip",
        original_filename="clip.mp4",
        content_type="video/mp4",
        declared_size=len(data),
        source_key="pending",
        status=VideoStatus.PROCESSING,
    )
    db.add_all([user, video])
    await db.flush()
    video.source_key = f"videos/{video.id}/source"
    await storage.put_bytes(video.source_key, data, "video/mp4")
    orchestrator.create_steps(db, video, "fake", max_attempts=2)
    await db.commit()
    await orchestrator.advance(db, video.id, h.enqueue, h.publish)
    return video


async def reload(video: Video) -> Video:
    async with db_module.get_sessionmaker()() as session:
        fresh = await session.get(Video, video.id)
        assert fresh is not None
        await session.refresh(fresh, ["steps"])
        return fresh


@pytest.mark.ffmpeg
async def test_full_pipeline_on_generated_clip(
    db: AsyncSession, storage: Storage, tmp_path: Path
) -> None:
    clip = tmp_path / "clip.mp4"
    await media.make_test_clip(clip, seconds=12, width=1280, height=720)
    h = Harness(storage)
    video = await upload_video(db, h, storage, clip.read_bytes())

    await h.drain(REGISTRY)
    fresh = await reload(video)
    assert {s.name: s.status for s in fresh.steps} == {
        s.name: StepStatus.SUCCEEDED for s in fresh.steps
    }, [(s.name, s.error) for s in fresh.steps]
    assert fresh.status == VideoStatus.READY
    assert fresh.width == 1280 and 11 < (fresh.duration_s or 0) < 13
    assert [r["name"] for r in fresh.renditions or []] == ["360p", "720p"]
    assert fresh.sprite and fresh.sprite["key"].endswith("sprite.jpg")
    assert fresh.analysis and fresh.analysis["chapters"][0]["start"] == 0
    assert fresh.summary and fresh.tags

    keys = {key async for key, _ in storage.iter_keys(fresh.prefix)}
    prefix = fresh.prefix
    assert {prefix + "hls/master.m3u8", prefix + "poster.jpg", prefix + "audio.ogg"} <= keys
    assert any(k.startswith(prefix + "hls/720p/seg_") for k in keys)

    transcript = await db.get(Transcript, video.id)
    assert transcript is not None and transcript.provider == "fake"
    chunks = await db.scalar(
        select(func.count())
        .select_from(TranscriptChunk)
        .where(TranscriptChunk.video_id == video.id)
    )
    assert chunks and chunks >= 1


@pytest.mark.ffmpeg
async def test_guest_over_duration_limit_is_rejected(
    db: AsyncSession, storage: Storage, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clip = tmp_path / "clip.mp4"
    await media.make_test_clip(clip, seconds=4, width=320, height=240)
    h = Harness(storage)
    monkeypatch.setattr(h.services.settings, "guest_max_duration_s", 2)
    video = await upload_video(db, h, storage, clip.read_bytes(), kind=UserKind.GUEST)
    await h.drain(REGISTRY)
    fresh = await reload(video)
    assert fresh.status == VideoStatus.FAILED
    assert "limit" in (fresh.error or "")


async def test_non_video_file_is_rejected_before_ffprobe(
    db: AsyncSession, storage: Storage
) -> None:
    h = Harness(storage)
    video = await upload_video(db, h, storage, b"%PDF-1.7 definitely not a film" * 10)
    await h.drain(REGISTRY)
    fresh = await reload(video)
    assert fresh.status == VideoStatus.FAILED
    assert "Nieobsługiwany format" in (fresh.error or "")
    probe = next(s for s in fresh.steps if s.name == "probe")
    assert probe.attempts == 1  # not retried


async def test_cleanup_removes_expired_accounts_with_files(
    db: AsyncSession, storage: Storage
) -> None:
    now = datetime.now(UTC)
    expired = User(kind=UserKind.GUEST, display_name="Old", expires_at=now - timedelta(minutes=1))
    active = User(kind=UserKind.GUEST, display_name="New", expires_at=now + timedelta(hours=5))
    sample_owner = User(kind=UserKind.SYSTEM, display_name="ClipMind")
    videos = []
    for owner in (expired, active, sample_owner):
        video = Video(
            owner=owner,
            title="v",
            original_filename="v.mp4",
            content_type="video/mp4",
            declared_size=1,
            source_key="x",
            status=VideoStatus.READY,
        )
        videos.append(video)
    db.add_all([expired, active, sample_owner, *videos])
    await db.commit()
    for video in videos:
        await storage.put_bytes(f"{video.prefix}source", b"data")

    result = await cleanup_expired(db_module.get_sessionmaker(), storage)
    assert result == {"users": 1, "videos": 1}
    remaining = {key async for key, _ in storage.iter_keys("videos/")}
    assert remaining == {f"{videos[1].prefix}source", f"{videos[2].prefix}source"}
    assert await db.scalar(select(func.count()).select_from(User)) == 2
