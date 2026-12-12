"""Request dependencies: database session, the visitor's account, CSRF, limits, services."""

import hmac
import secrets
import uuid
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from typing import Annotated, Any

from fastapi import Depends, HTTPException, Request
from sqlalchemy.ext.asyncio import AsyncSession

from clipmind.ai.providers import Providers
from clipmind.config import Settings
from clipmind.db import get_sessionmaker
from clipmind.models import User, Video
from clipmind.pipeline.orchestrator import Enqueue, Publish
from clipmind.services import videos as video_service
from clipmind.services.limits import Limit, LimitExceededError, RateLimiter
from clipmind.storage import Storage

CSRF_HEADER = "X-CSRF-Token"
CSRF_FIELD = "csrf_token"


async def get_db() -> AsyncIterator[AsyncSession]:
    async with get_sessionmaker()() as session:
        yield session


DbSession = Annotated[AsyncSession, Depends(get_db)]


def settings_of(request: Request) -> Settings:
    settings: Settings = request.app.state.settings
    return settings


SettingsDep = Annotated[Settings, Depends(settings_of)]


def storage_of(request: Request) -> Storage:
    storage: Storage = request.app.state.storage
    return storage


def providers_of(request: Request) -> Providers:
    providers: Providers = request.app.state.providers
    return providers


def enqueue_of(request: Request) -> Enqueue:
    enqueue: Enqueue = request.app.state.enqueue
    return enqueue


def publish_of(request: Request) -> Publish:
    publish: Publish = request.app.state.publish
    return publish


StorageDep = Annotated[Storage, Depends(storage_of)]
ProvidersDep = Annotated[Providers, Depends(providers_of)]


def client_ip(request: Request) -> str:
    """The client address; Traefik replaces any X-Forwarded-For sent by the client itself."""
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


async def optional_user(request: Request, db: DbSession) -> User | None:
    raw = request.session.get("uid")
    try:
        user_id = uuid.UUID(str(raw)) if raw else None
    except ValueError:
        user_id = None
    if user_id is None:
        return None
    user = await db.get(User, user_id)
    if user is None or (user.expires_at is not None and user.expires_at < datetime.now(UTC)):
        request.session.pop("uid", None)
        return None
    request.state.user = user
    return user


OptionalUser = Annotated[User | None, Depends(optional_user)]


def login(request: Request, user: User) -> None:
    request.session["uid"] = str(user.id)


def csrf_token(request: Request) -> str:
    token = request.session.get("csrf")
    if not isinstance(token, str):
        token = secrets.token_urlsafe(32)
        request.session["csrf"] = token
    return token


async def verify_csrf(request: Request) -> None:
    """Forms carry the token as a field, fetch/HTMX requests as a header."""
    if request.method in ("GET", "HEAD", "OPTIONS"):
        return
    expected = request.session.get("csrf")
    sent = request.headers.get(CSRF_HEADER)
    if sent is None:
        content_type = request.headers.get("content-type", "")
        if content_type.startswith(("application/x-www-form-urlencoded", "multipart/form-data")):
            value = (await request.form()).get(CSRF_FIELD)
            sent = value if isinstance(value, str) else None
    if not isinstance(expected, str) or not sent or not hmac.compare_digest(expected, sent):
        raise HTTPException(403, "Sesja wygasła lub niepoprawny token. Odśwież stronę.")


def limiter(request: Request) -> RateLimiter:
    limiter_: RateLimiter = request.app.state.limiter
    return limiter_


async def enforce(request: Request, limit: Limit) -> None:
    try:
        await limiter(request).check(limit, client_ip(request))
    except LimitExceededError as exc:
        raise HTTPException(429, str(exc)) from exc


def share_token(request: Request) -> str | None:
    token = request.query_params.get("t")
    return token[:64] if token else None


class VideoContext:
    def __init__(self, video: Video, access: video_service.Access, token: str | None) -> None:
        self.video = video
        self.access = access
        self.token = token

    @property
    def is_owner(self) -> bool:
        return self.access == video_service.Access.OWNER


async def viewable_video(
    video_id: uuid.UUID, request: Request, db: DbSession, user: OptionalUser
) -> VideoContext:
    video = await video_service.get_video(db, video_id)
    token = share_token(request)
    access = video_service.access_for(video, user, token) if video else None
    if video is None or access is None:
        raise HTTPException(404, "Nie znaleziono filmu albo link wygasł.")
    return VideoContext(video, access, token)


Viewable = Annotated[VideoContext, Depends(viewable_video)]


async def owned_video(ctx: Viewable) -> VideoContext:
    if not ctx.is_owner:
        raise HTTPException(403, "Tylko właściciel filmu może to zrobić.")
    return ctx


Owned = Annotated[VideoContext, Depends(owned_video)]


def state(request: Request, name: str) -> Any:
    return getattr(request.app.state, name)
