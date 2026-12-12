"""Who may see a video, uploads (multipart init/complete), sharing and deletion."""

import hmac
import math
import secrets
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from enum import Enum

from sqlalchemy import ColumnElement, or_, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from clipmind.config import Settings
from clipmind.media import ALLOWED_CONTENT_TYPES
from clipmind.models import User, UserKind, Video, VideoStatus
from clipmind.pipeline import orchestrator
from clipmind.services.cleanup import delete_video_files
from clipmind.storage import Storage, StorageError

ALLOWED_EXTENSIONS = {".mp4", ".m4v", ".mov", ".webm", ".mkv"}
MAX_PARTS = 10_000


class Access(Enum):
    OWNER = "owner"
    VIEWER = "viewer"  # sample video or a valid share link


class UploadError(Exception):
    """Shown to the user (HTTP 400/413/429/507)."""

    def __init__(self, message: str, status: int = 400) -> None:
        super().__init__(message)
        self.status = status


def access_for(video: Video, user: User | None, share_token: str | None) -> Access | None:
    if user is not None and video.owner_id == user.id:
        return Access.OWNER
    if video.status != VideoStatus.READY:
        return None
    if video.is_sample:
        return Access.VIEWER
    if (
        share_token
        and video.share_token
        and hmac.compare_digest(video.share_token.encode(), share_token.encode())
    ):
        return Access.VIEWER
    return None


async def get_video(session: AsyncSession, video_id: uuid.UUID) -> Video | None:
    return await session.scalar(
        select(Video).where(Video.id == video_id).options(selectinload(Video.steps))
    )


async def library(session: AsyncSession, user: User | None) -> tuple[list[Video], list[Video]]:
    """(own videos, sample videos), newest first."""
    samples = list(
        await session.scalars(
            select(Video)
            .where(Video.is_sample.is_(True), Video.status == VideoStatus.READY)
            .order_by(Video.sample_slug)
        )
    )
    own: list[Video] = []
    if user is not None:
        own = list(
            await session.scalars(
                select(Video)
                .where(Video.owner_id == user.id, Video.is_sample.is_(False))
                .options(selectinload(Video.steps))
                .order_by(Video.created_at.desc())
            )
        )
    return own, samples


async def searchable_video_ids(session: AsyncSession, user: User | None) -> list[uuid.UUID]:
    condition: ColumnElement[bool] = Video.is_sample.is_(True)
    if user is not None:
        condition = or_(condition, Video.owner_id == user.id)
    return list(
        await session.scalars(select(Video.id).where(condition, Video.status == VideoStatus.READY))
    )


# --- accounts -----------------------------------------------------------------------------


def new_guest(settings: Settings) -> User:
    return User(
        kind=UserKind.GUEST,
        display_name="Gość",
        expires_at=datetime.now(UTC) + timedelta(hours=settings.guest_ttl_hours),
    )


def promote_to_demo(user: User | None, settings: Settings) -> User:
    """One-click demo login; a guest keeps their uploads and gets the longer limits."""
    expires = datetime.now(UTC) + timedelta(hours=settings.demo_user_ttl_hours)
    if user is not None and user.kind == UserKind.GUEST:
        user.kind = UserKind.DEMO
        user.display_name = "Konto demo"
        user.expires_at = expires
        return user
    return User(kind=UserKind.DEMO, display_name="Konto demo", expires_at=expires)


def max_bytes_for(user: User | None, settings: Settings) -> int:
    if user is None or user.kind == UserKind.GUEST:
        return settings.guest_max_bytes
    return settings.user_max_bytes


def max_duration_for(user: User | None, settings: Settings) -> int:
    if user is None or user.kind == UserKind.GUEST:
        return settings.guest_max_duration_s
    return settings.user_max_duration_s


# --- uploads ------------------------------------------------------------------------------


def part_size_for(size: int, settings: Settings) -> int:
    """Part size: 10 MB, larger only if the file would need more than 10 000 parts."""
    return max(settings.upload_part_size, math.ceil(size / MAX_PARTS))


@dataclass(frozen=True)
class UploadPlan:
    video: Video
    part_size: int
    parts: int


def validate_upload(
    filename: str, size: int, content_type: str, user: User | None, settings: Settings
) -> None:
    extension = "." + filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    if extension not in ALLOWED_EXTENSIONS or content_type not in ALLOWED_CONTENT_TYPES:
        raise UploadError("Nieobsługiwany format pliku. Dozwolone formaty: MP4, MOV, WebM i MKV.")
    if size <= 0:
        raise UploadError("Plik jest pusty.")
    limit = max_bytes_for(user, settings)
    if size > limit:
        hint = (
            " Zaloguj się do demo, żeby wgrać większy plik."
            if limit == settings.guest_max_bytes
            else ""
        )
        raise UploadError(
            f"Plik ma {size / 1024 / 1024:.0f} MB, a limit to {limit // 1024 // 1024} MB.{hint}",
            413,
        )


async def start_upload(
    session: AsyncSession,
    storage: Storage,
    settings: Settings,
    user: User,
    *,
    filename: str,
    size: int,
    content_type: str,
    title: str | None,
) -> UploadPlan:
    validate_upload(filename, size, content_type, user, settings)
    if await storage.total_size("videos/") > settings.storage_cap_gb * 1024**3:
        raise UploadError("Magazyn wersji demo jest chwilowo pełny. Spróbuj za kilka godzin.", 507)
    part_size = part_size_for(size, settings)
    video = Video(
        id=uuid.uuid4(),
        owner=user,
        title=(title or filename.rsplit(".", 1)[0]).strip()[:200] or "Film",
        original_filename=filename[:255],
        content_type=content_type,
        declared_size=size,
        source_key="",
        status=VideoStatus.UPLOADING,
    )
    video.source_key = f"{video.prefix}source"
    video.upload_id = await storage.create_multipart(video.source_key, content_type)
    session.add(video)
    await session.commit()
    return UploadPlan(video=video, part_size=part_size, parts=math.ceil(size / part_size))


async def complete_upload(
    session: AsyncSession,
    storage: Storage,
    settings: Settings,
    video: Video,
    enqueue: orchestrator.Enqueue,
    publish: orchestrator.Publish | None = None,
) -> Video:
    if video.status != VideoStatus.UPLOADING or not video.upload_id:
        raise UploadError("To wgrywanie jest już zakończone.")
    await session.refresh(video, ["owner"])
    parts = await storage.list_parts(video.source_key, video.upload_id)
    uploaded = sum(p.size for p in parts)
    limit = max_bytes_for(video.owner, settings)
    if uploaded > limit or uploaded > video.declared_size:
        # The browser sent more than it declared: never assemble it.
        await storage.abort_multipart(video.source_key, video.upload_id)
        await session.delete(video)
        await session.commit()
        raise UploadError("Wysłano więcej danych, niż zadeklarowano.", 413)
    if uploaded < video.declared_size:
        raise UploadError("Nie wszystkie części pliku zostały wysłane. Wznów wgrywanie.", 409)
    try:
        size = await storage.complete_multipart(video.source_key, video.upload_id)
    except StorageError as exc:
        raise UploadError("Nie udało się złożyć pliku. Spróbuj ponownie.") from exc
    video.size_bytes = size
    video.upload_id = None
    video.status = VideoStatus.PROCESSING
    orchestrator.create_steps(
        session, video, settings.effective_transcription_provider, settings.step_max_tries
    )
    await session.commit()
    await orchestrator.advance(session, video.id, enqueue, publish)
    return video


# --- sharing and deletion -----------------------------------------------------------------


async def enable_sharing(session: AsyncSession, video: Video) -> str:
    if not video.share_token:
        video.share_token = secrets.token_urlsafe(18)
        await session.commit()
    return video.share_token


async def disable_sharing(session: AsyncSession, video: Video) -> None:
    video.share_token = None
    await session.commit()


async def delete_video(session: AsyncSession, storage: Storage, video: Video) -> None:
    await delete_video_files(storage, video)
    await session.delete(video)
    await session.commit()
