"""Creating the demo videos and importing their files (run by the light worker)."""

import logging
import tempfile
import uuid
from pathlib import Path

import httpx
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from clipmind.demo.samples import LICENSE, LICENSE_URL, SAMPLES, Sample, is_allowed
from clipmind.models import User, UserKind, Video, VideoStatus
from clipmind.pipeline import orchestrator
from clipmind.pipeline.runner import Services

log = logging.getLogger(__name__)
MAX_SAMPLE_BYTES = 1024**3


async def system_user(session: AsyncSession) -> User:
    user = await session.scalar(select(User).where(User.kind == UserKind.SYSTEM))
    if user is None:
        user = User(kind=UserKind.SYSTEM, display_name="ClipMind", expires_at=None)
        session.add(user)
        await session.flush()
    return user


async def ensure_samples(
    session: AsyncSession, samples: tuple[Sample, ...] = SAMPLES
) -> list[tuple[uuid.UUID, str]]:
    """Create missing sample rows; returns (video id, file URL) of those still to import."""
    owner = await system_user(session)
    todo: list[tuple[uuid.UUID, str]] = []
    for sample in samples:
        if not is_allowed(sample.file_url):
            raise ValueError(f"not an allowed archive: {sample.file_url}")
        video = await session.scalar(select(Video).where(Video.sample_slug == sample.slug))
        if video is None:
            video = Video(
                id=uuid.uuid4(),
                owner=owner,
                title=sample.title,
                original_filename=sample.file_url.rsplit("/", 1)[-1],
                content_type="video/mp4",
                declared_size=0,
                source_key="",
                status=VideoStatus.UPLOADING,
                is_sample=True,
                sample_slug=sample.slug,
                license=LICENSE,
                license_url=LICENSE_URL,
                source_url=sample.page_url,
                attribution=sample.attribution,
            )
            video.source_key = f"{video.prefix}source"
            session.add(video)
        if video.status == VideoStatus.UPLOADING:
            todo.append((video.id, sample.file_url))
    await session.commit()
    return todo


async def import_sample(services: Services, video_id: uuid.UUID, url: str) -> None:
    """Download from the archive, store in MinIO and start the pipeline."""
    if not is_allowed(url):
        raise ValueError(f"not an allowed archive: {url}")
    async with services.sessionmaker() as session:
        video = await session.get(Video, video_id)
        if video is None or video.status != VideoStatus.UPLOADING:
            return
        key = video.source_key
    with tempfile.TemporaryDirectory(prefix="clipmind-sample-") as tmp:
        path = Path(tmp) / "source"
        size = 0
        async with (
            httpx.AsyncClient(timeout=120, follow_redirects=True) as http,
            http.stream("GET", url, headers={"User-Agent": "ClipMind-demo-import"}) as response,
        ):
            response.raise_for_status()
            with path.open("wb") as handle:
                async for chunk in response.aiter_bytes(1024 * 1024):
                    size += len(chunk)
                    if size > MAX_SAMPLE_BYTES:
                        raise ValueError("sample file too large")
                    handle.write(chunk)
        await services.storage.upload_file(key, path)
    async with services.sessionmaker() as session:
        video = await session.get(Video, video_id)
        if video is None:
            return
        video.declared_size = video.size_bytes = size
        video.status = VideoStatus.PROCESSING
        orchestrator.create_steps(
            session,
            video,
            services.settings.effective_transcription_provider,
            services.settings.step_max_tries,
        )
        await session.commit()
        await orchestrator.advance(session, video_id, services.enqueue, services.publish)
    log.info("sample imported", extra={"video_id": str(video_id), "bytes": size})
