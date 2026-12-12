"""Removing expired guests and demo accounts (files first, then rows) and stale steps."""

import logging
from datetime import UTC, datetime, timedelta

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from clipmind.models import StepStatus, User, Video, VideoStatus
from clipmind.pipeline import graph, orchestrator
from clipmind.pipeline.runner import Services
from clipmind.storage import Storage

log = logging.getLogger(__name__)


async def delete_video_files(storage: Storage, video: Video) -> None:
    if video.status == VideoStatus.UPLOADING and video.upload_id:
        await storage.abort_multipart(video.source_key, video.upload_id)
    await storage.delete_prefix(video.prefix)


async def cleanup_expired(
    sessionmaker: async_sessionmaker[AsyncSession], storage: Storage, now: datetime | None = None
) -> dict[str, int]:
    now = now or datetime.now(UTC)
    removed_users = removed_videos = 0
    async with sessionmaker() as session:
        users = list(
            await session.scalars(
                select(User).where(User.expires_at.is_not(None), User.expires_at < now)
            )
        )
        for user in users:
            videos = list(await session.scalars(select(Video).where(Video.owner_id == user.id)))
            for video in videos:
                await delete_video_files(storage, video)
            removed_videos += len(videos)
            await session.delete(user)
            await session.commit()
            removed_users += 1
        # Uploads abandoned half-way by accounts that do not expire soon.
        stale = list(
            await session.scalars(
                select(Video).where(
                    Video.status == VideoStatus.UPLOADING,
                    Video.created_at < now - timedelta(hours=24),
                    Video.is_sample.is_(False),
                )
            )
        )
        for video in stale:
            await delete_video_files(storage, video)
            await session.delete(video)
            removed_videos += 1
        await session.commit()
    if removed_users or removed_videos:
        log.info("expired data removed", extra={"users": removed_users, "videos": removed_videos})
    return {"users": removed_users, "videos": removed_videos}


async def reap_stale_steps(services: Services) -> int:
    """Steps whose worker died: count the lost try and retry (or fail) them."""
    older = timedelta(minutes=services.settings.stale_step_minutes)
    async with services.sessionmaker() as session:
        steps = await orchestrator.stale_steps(session, older)
        for step in steps:
            log.warning("stale step", extra={"video_id": str(step.video_id), "step": step.name})
            step.error = "Worker przestał odpowiadać (restart lub brak pamięci)."
            step.status = (
                StepStatus.RETRYING if step.attempts < step.max_attempts else StepStatus.FAILED
            )
        await session.commit()
        for step in steps:
            if step.status == StepStatus.RETRYING:
                await services.enqueue(step.video_id, step.name, graph.as_queue(step.queue), 5)
            else:
                await orchestrator.advance(
                    session, step.video_id, services.enqueue, services.publish
                )
    return len(steps)
