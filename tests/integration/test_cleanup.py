"""Deleting videos without deadlocks, and sweeping folders of deleted videos."""

import asyncio
import uuid

import pytest
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from clipmind import db as db_module
from clipmind.models import PipelineStep, User, UserKind, Video, VideoStatus
from clipmind.pipeline import orchestrator
from clipmind.services.cleanup import remove_videos, sweep_orphans
from clipmind.storage import Storage

pytestmark = pytest.mark.integration


async def processing_video(db: AsyncSession) -> Video:
    user = User(kind=UserKind.DEMO, display_name="Demo")
    video = Video(
        owner=user,
        title="t",
        original_filename="a.mp4",
        content_type="video/mp4",
        declared_size=10,
        source_key="k",
        status=VideoStatus.PROCESSING,
    )
    db.add_all([user, video])
    orchestrator.create_steps(db, video, "fake", max_attempts=3)
    await db.commit()
    return video


async def test_delete_while_a_step_finishes_does_not_deadlock(
    db: AsyncSession, storage: Storage
) -> None:
    video = await processing_video(db)
    await storage.put_bytes(f"{video.prefix}source", b"x")
    sessionmaker = db_module.get_sessionmaker()

    # A finishing step: the orchestrator holds the video row and is about to lock the steps.
    async with sessionmaker() as finishing:
        await finishing.execute(select(Video).where(Video.id == video.id).with_for_update())

        async def delete_now() -> None:
            async with sessionmaker() as deleting:
                loaded = await deleting.get(Video, video.id)
                assert loaded is not None
                await deleting.refresh(loaded, ["steps"])  # steps loaded, as on a real page
                await remove_videos(deleting, storage, [loaded])

        deletion = asyncio.create_task(delete_now())
        await asyncio.sleep(0.5)  # the delete now waits for the video row, holding nothing
        await finishing.execute(
            select(PipelineStep).where(PipelineStep.video_id == video.id).with_for_update()
        )
        await finishing.commit()
        await asyncio.wait_for(deletion, timeout=10)

    async with sessionmaker() as check:
        assert await check.get(Video, video.id) is None
        steps = select(func.count()).select_from(PipelineStep)
        assert await check.scalar(steps.where(PipelineStep.video_id == video.id)) == 0
    assert [k async for k, _ in storage.iter_keys(video.prefix)] == []


async def test_sweep_removes_only_folders_without_a_row(db: AsyncSession, storage: Storage) -> None:
    video = await processing_video(db)
    orphan = f"videos/{uuid.uuid4()}/"
    await storage.put_bytes(f"{video.prefix}hls/master.m3u8", b"#EXTM3U")
    await storage.put_bytes(f"{orphan}hls/360p/seg_00000.ts", b"late upload")
    await storage.put_bytes("videos/not-a-uuid/file", b"keep")

    assert await sweep_orphans(db_module.get_sessionmaker(), storage) == 1
    keys = {k async for k, _ in storage.iter_keys("videos/")}
    assert keys == {f"{video.prefix}hls/master.m3u8", "videos/not-a-uuid/file"}
