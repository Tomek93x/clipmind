"""JSON API used by the browser: resumable uploads, video actions, search."""

import uuid
from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from pydantic import BaseModel, Field
from sqlalchemy.ext.asyncio import AsyncSession

from clipmind.models import User, Video, VideoStatus
from clipmind.services import search as search_service
from clipmind.services import videos as video_service
from clipmind.services.limits import Limit
from clipmind.web.deps import (
    DbSession,
    OptionalUser,
    Owned,
    ProvidersDep,
    SettingsDep,
    StorageDep,
    enforce,
    enqueue_of,
    login,
    publish_of,
    verify_csrf,
)

router = APIRouter(prefix="/api", dependencies=[Depends(verify_csrf)])


class UploadStart(BaseModel):
    filename: str = Field(min_length=1, max_length=255)
    size: int = Field(gt=0)
    content_type: str = Field(max_length=100)
    title: str | None = Field(default=None, max_length=200)


class PartUrlsRequest(BaseModel):
    parts: list[int] = Field(min_length=1, max_length=100)


def _upload_error(exc: video_service.UploadError) -> HTTPException:
    return HTTPException(exc.status, str(exc))


async def _owned_upload(db: AsyncSession, video_id: uuid.UUID, user: User | None) -> Video:
    video = await db.get(Video, video_id)
    if video is None or user is None or video.owner_id != user.id:
        raise HTTPException(404, "Nie znaleziono wgrywania.")
    if video.status != VideoStatus.UPLOADING or not video.upload_id:
        raise HTTPException(409, "To wgrywanie jest już zakończone.")
    return video


@router.get("/session")
async def session_info(
    request: Request, user: OptionalUser, settings: SettingsDep
) -> dict[str, Any]:
    from clipmind.web.deps import csrf_token

    return {
        "csrf_token": csrf_token(request),
        "user": {"kind": user.kind.value, "expires_at": user.expires_at} if user else None,
        "limits": {
            "max_bytes": video_service.max_bytes_for(user, settings),
            "max_duration_s": video_service.max_duration_for(user, settings),
        },
    }


@router.post("/uploads", status_code=201)
async def start_upload(
    body: UploadStart,
    request: Request,
    db: DbSession,
    user: OptionalUser,
    settings: SettingsDep,
    storage: StorageDep,
) -> dict[str, Any]:
    # Validate before counting the upload against the visitor's daily limit.
    try:
        video_service.validate_upload(body.filename, body.size, body.content_type, user, settings)
    except video_service.UploadError as exc:
        raise _upload_error(exc) from exc
    await enforce(request, Limit("uploads", settings.uploads_per_ip_day, 86_400))
    if user is None:
        user = video_service.new_guest(settings)
        db.add(user)
        await db.flush()
        login(request, user)
    try:
        plan = await video_service.start_upload(
            db,
            storage,
            settings,
            user,
            filename=body.filename,
            size=body.size,
            content_type=body.content_type,
            title=body.title,
        )
    except video_service.UploadError as exc:
        await db.rollback()
        raise _upload_error(exc) from exc
    return {
        "video_id": str(plan.video.id),
        "part_size": plan.part_size,
        "parts": plan.parts,
        "max_duration_s": video_service.max_duration_for(user, settings),
    }


@router.get("/uploads/{video_id}/parts")
async def uploaded_parts(
    video_id: uuid.UUID,
    db: DbSession,
    user: OptionalUser,
    storage: StorageDep,
    settings: SettingsDep,
) -> dict[str, Any]:
    """What the server already has – the browser resumes from here after a reload."""
    video = await _owned_upload(db, video_id, user)
    assert video.upload_id is not None
    parts = await storage.list_parts(video.source_key, video.upload_id)
    return {
        "size": video.declared_size,
        "part_size": video_service.part_size_for(video.declared_size, settings),
        "filename": video.original_filename,
        "parts": [{"number": p.number, "size": p.size} for p in parts],
    }


@router.post("/uploads/{video_id}/urls")
async def part_urls(
    video_id: uuid.UUID,
    body: PartUrlsRequest,
    db: DbSession,
    user: OptionalUser,
    storage: StorageDep,
    settings: SettingsDep,
) -> dict[str, Any]:
    video = await _owned_upload(db, video_id, user)
    assert video.upload_id is not None
    part_size = video_service.part_size_for(video.declared_size, settings)
    max_part = -(-video.declared_size // part_size)
    if any(n < 1 or n > max_part for n in body.parts):
        raise HTTPException(400, "Niepoprawny numer części.")
    return {
        "urls": {
            str(n): await storage.presign_part(video.source_key, video.upload_id, n)
            for n in body.parts
        }
    }


@router.post("/uploads/{video_id}/complete")
async def complete_upload(
    video_id: uuid.UUID,
    request: Request,
    db: DbSession,
    user: OptionalUser,
    storage: StorageDep,
    settings: SettingsDep,
) -> dict[str, Any]:
    video = await _owned_upload(db, video_id, user)
    try:
        await video_service.complete_upload(
            db, storage, settings, video, enqueue_of(request), publish_of(request)
        )
    except video_service.UploadError as exc:
        raise _upload_error(exc) from exc
    return {"video_id": str(video.id), "url": f"/v/{video.id}"}


@router.delete("/uploads/{video_id}", status_code=204)
async def abort_upload(
    video_id: uuid.UUID, db: DbSession, user: OptionalUser, storage: StorageDep
) -> None:
    video = await _owned_upload(db, video_id, user)
    await video_service.delete_video(db, storage, video)


@router.post("/videos/{video_id}/share")
async def share(ctx: Owned, db: DbSession, settings: SettingsDep) -> dict[str, str]:
    if ctx.video.status != VideoStatus.READY:
        raise HTTPException(409, "Udostępnić można dopiero przetworzony film.")
    token = await video_service.enable_sharing(db, ctx.video)
    return {"url": f"{settings.public_base_url}/s/{token}"}


@router.delete("/videos/{video_id}/share", status_code=204)
async def unshare(ctx: Owned, db: DbSession) -> None:
    await video_service.disable_sharing(db, ctx.video)


@router.delete("/videos/{video_id}", status_code=204)
async def delete(ctx: Owned, db: DbSession, storage: StorageDep) -> None:
    if ctx.video.is_sample:
        raise HTTPException(403, "Filmów demo nie można usuwać.")
    await video_service.delete_video(db, storage, ctx.video)


@router.post("/videos/{video_id}/steps/{step}/retry")
async def retry_step(step: str, ctx: Owned, request: Request, db: DbSession) -> dict[str, Any]:
    from clipmind.pipeline import orchestrator

    try:
        queued = await orchestrator.retry(
            db, ctx.video.id, step, enqueue_of(request), publish_of(request)
        )
    except ValueError as exc:
        raise HTTPException(409, "Ponowić można tylko etap zakończony błędem.") from exc
    return {"queued": queued}


@router.get("/search")
async def search(
    request: Request,
    db: DbSession,
    user: OptionalUser,
    providers: ProvidersDep,
    settings: SettingsDep,
    q: Annotated[str, Query(min_length=1, max_length=300)],
    video: uuid.UUID | None = None,
) -> dict[str, Any]:
    await enforce(request, Limit("search", settings.searches_per_ip_hour, 3600))
    allowed = await video_service.searchable_video_ids(db, user)
    scope = [video] if video is not None and video in allowed else allowed
    if video is not None and video not in allowed:
        scope = []
    hits = await search_service.search(
        db, providers.embedder, q, scope, mode=search_service.SearchMode(settings.search_mode)
    )
    return {
        "query": q,
        "results": [
            {
                "video_id": str(h.video_id),
                "title": h.video_title,
                "start": h.start,
                "label": h.label,
                "text": h.text,
                "score": round(h.score, 3),
                "url": f"/v/{h.video_id}?t_start={int(h.start)}",
            }
            for h in hits
        ],
    }
