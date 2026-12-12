"""Removing videos (one-off or expired guests and demo accounts) and stale steps.

Lock order matters: the orchestrator locks a video row and then its steps. Deleting with the
ORM would delete the loaded step rows first (step, then video) and deadlock with a step that
finishes at the same moment. So rows are removed by locking the video rows first and issuing
one DELETE; the database cascades to steps, transcripts and chunks. Files go after the commit:
a step still running then finds the video gone, and whatever it uploads meanwhile is swept up
by ``sweep_orphans``.
"""

import logging
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from clipmind.models import StepStatus, User, Video, VideoStatus
from clipmind.pipeline import graph, orchestrator
from clipmind.pipeline.runner import Services
from clipmind.storage import Storage

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class VideoFiles:
    """What is needed to remove a video's objects once its row is gone."""

    prefix: str
    source_key: str
    upload_id: str | None

    @classmethod
    def of(cls, video: Video) -> "VideoFiles":
        upload = video.upload_id if video.status == VideoStatus.UPLOADING else None
        return cls(video.prefix, video.source_key, upload)


async def delete_files(storage: Storage, files: VideoFiles) -> None:
    if files.upload_id:
        await storage.abort_multipart(files.source_key, files.upload_id)
    await storage.delete_prefix(files.prefix)


async def delete_video_rows(session: AsyncSession, video_ids: Sequence[uuid.UUID]) -> None:
    """Lock the video rows (same order as the orchestrator), then delete them. No commit."""
    if not video_ids:
        return
    await session.execute(
        select(Video.id).where(Video.id.in_(video_ids)).order_by(Video.id).with_for_update()
    )
    await session.execute(delete(Video).where(Video.id.in_(video_ids)))


async def remove_videos(session: AsyncSession, storage: Storage, videos: Sequence[Video]) -> None:
    files = [VideoFiles.of(v) for v in videos]
    await delete_video_rows(session, [v.id for v in videos])
    await session.commit()
    for f in files:
        await delete_files(storage, f)


async def cleanup_expired(
    sessionmaker: async_sessionmaker[AsyncSession], storage: Storage, now: datetime | None = None
) -> dict[str, int]:
    now = now or datetime.now(UTC)
    removed_users = removed_videos = 0
    async with sessionmaker() as session:
        user_ids = list(
            await session.scalars(
                select(User.id).where(User.expires_at.is_not(None), User.expires_at < now)
            )
        )
        for user_id in user_ids:
            videos = list(await session.scalars(select(Video).where(Video.owner_id == user_id)))
            files = [VideoFiles.of(v) for v in videos]
            await delete_video_rows(session, [v.id for v in videos])
            await session.execute(delete(User).where(User.id == user_id))
            await session.commit()
            for f in files:
                await delete_files(storage, f)
            removed_videos += len(videos)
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
        await remove_videos(session, storage, stale)
        removed_videos += len(stale)
    orphans = await sweep_orphans(sessionmaker, storage)
    if removed_users or removed_videos or orphans:
        log.info(
            "expired data removed",
            extra={"users": removed_users, "videos": removed_videos, "orphans": orphans},
        )
    return {"users": removed_users, "videos": removed_videos}


async def sweep_orphans(sessionmaker: async_sessionmaker[AsyncSession], storage: Storage) -> int:
    """Delete ``videos/<id>/`` folders whose row no longer exists (a row is always created
    before any object, so a folder without a row belongs to a deleted video)."""
    folders = await storage.list_folders("videos/")
    ids: dict[uuid.UUID, str] = {}
    for folder in folders:
        try:
            ids[uuid.UUID(folder.removeprefix("videos/").strip("/"))] = folder
        except ValueError:
            continue
    if not ids:
        return 0
    async with sessionmaker() as session:
        existing = set(await session.scalars(select(Video.id).where(Video.id.in_(ids))))
    removed = 0
    for video_id, folder in ids.items():
        if video_id not in existing:
            await storage.delete_prefix(folder)
            removed += 1
    return removed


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
