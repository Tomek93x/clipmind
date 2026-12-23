"""HTML pages (Jinja2 + HTMX partials) and the one-click demo login."""

import uuid
from typing import Annotated, Any
from urllib.parse import quote, urlsplit

from fastapi import APIRouter, Depends, Form, HTTPException, Query, Request
from fastapi.responses import RedirectResponse, Response
from sqlalchemy import select

from clipmind.ai.transcript import segments_from_json
from clipmind.models import StepStatus, Transcript, Video, VideoStatus
from clipmind.services import search as search_service
from clipmind.services import videos as video_service
from clipmind.services.limits import Limit
from clipmind.web.deps import (
    DbSession,
    OptionalUser,
    ProvidersDep,
    SettingsDep,
    enforce,
    login,
    verify_csrf,
)
from clipmind.web.templating import render

router = APIRouter()

SEARCH_EXAMPLES = ["how to scale a database", "what is open source licensing", "testing strategy"]


@router.get("/")
async def landing(request: Request, db: DbSession, user: OptionalUser) -> Response:
    _, samples = await video_service.library(db, None)
    return render(request, "landing.html", {"samples": samples})


@router.get("/library")
async def library(request: Request, db: DbSession, user: OptionalUser) -> Response:
    own, samples = await video_service.library(db, user)
    return render(request, "library.html", {"own": own, "samples": samples})


@router.get("/library/own")
async def library_own(request: Request, db: DbSession, user: OptionalUser) -> Response:
    own, _ = await video_service.library(db, user)
    return render(request, "partials/own_videos.html", {"own": own})


@router.get("/upload")
async def upload(request: Request, user: OptionalUser, settings: SettingsDep) -> Response:
    return render(
        request,
        "upload.html",
        {
            "max_bytes": video_service.max_bytes_for(user, settings),
            "max_duration": video_service.max_duration_for(user, settings),
        },
    )


def _suggestions(video: Video) -> list[str]:
    chapters = (video.analysis or {}).get("chapters", [])
    if (video.language or "en").startswith("pl"):
        base = ["O czym jest ten film?", "Jakie są najważniejsze wnioski?"]
    else:
        base = ["What is this video about?", "What are the key takeaways?"]
    if len(chapters) > 1:
        base.append(f"{chapters[1]['title']} – co tu pada?")
    return base


async def _video_page(
    request: Request, db: DbSession, video: Video, access: video_service.Access, token: str | None
) -> Response:
    settings = request.app.state.settings
    transcript = await db.get(Transcript, video.id)
    segments = segments_from_json(transcript.segments) if transcript else []
    analysis = video.analysis or {}
    query = f"?t={quote(token)}" if token else ""
    base = f"/v/{video.id}"
    ready = video.status == VideoStatus.READY or bool(video.renditions)
    sprite = None
    if video.sprite:
        sprite = {k: video.sprite[k] for k in ("interval", "count", "cols", "tile_w", "tile_h")}
        sprite["url"] = f"{base}/sprite.jpg{query}"
    start = request.query_params.get("t_start")
    data: dict[str, Any] = {
        "id": str(video.id),
        "status": video.status.value,
        "ready": ready,
        "duration": video.duration_s or 0,
        "hls": f"{base}/hls/master.m3u8{query}",
        "subtitles": f"{base}/subtitles.vtt{query}",
        "poster": f"{base}/poster.jpg{query}" if video.poster_key else "",
        "sprite": sprite,
        "chapters": analysis.get("chapters", []),
        "quiz": analysis.get("quiz", []),
        "segments": [s.as_dict() for s in segments],
        "is_owner": access == video_service.Access.OWNER,
        "token": token,
        "events": f"{base}/events" if access == video_service.Access.OWNER else None,
        "chat": f"{base}/chat{query}",
        "search": f"/api/search?video={video.id}",
        "start": float(start) if start and start.isdigit() else 0,
    }
    share_url = f"{settings.public_base_url}/s/{video.share_token}" if video.share_token else None
    return render(
        request,
        "video.html",
        {
            "video": video,
            "data": data,
            "ready": ready,
            "is_owner": data["is_owner"],
            "has_failed_steps": any(s.status == StepStatus.FAILED for s in video.steps),
            "key_moments": analysis.get("key_moments", []),
            "suggestions": _suggestions(video),
            "share_url": share_url,
        },
    )


@router.get("/v/{video_id}")
async def video_page(
    video_id: uuid.UUID, request: Request, db: DbSession, user: OptionalUser
) -> Response:
    video = await video_service.get_video(db, video_id)
    token = request.query_params.get("t")
    access = video_service.access_for(video, user, token) if video else None
    if video is None or access is None:
        raise HTTPException(404, "Nie znaleziono filmu albo link wygasł.")
    return await _video_page(request, db, video, access, token)


@router.get("/s/{token}")
async def shared(token: str, request: Request, db: DbSession, user: OptionalUser) -> Response:
    video = await db.scalar(select(Video).where(Video.share_token == token[:64]))
    if video is not None:
        video = await video_service.get_video(db, video.id)
    access = video_service.access_for(video, user, token) if video else None
    if video is None or access is None:
        raise HTTPException(404, "Ten link udostępniania wygasł albo został wyłączony.")
    return await _video_page(request, db, video, access, token)


async def _hits(
    request: Request, db: DbSession, user: OptionalUser, providers: ProvidersDep, q: str
) -> dict[str, Any]:
    settings = request.app.state.settings
    try:
        await enforce(request, Limit("search", settings.searches_per_ip_hour, 3600))
    except HTTPException as exc:
        return {"query": q, "hits": [], "error": exc.detail}
    scope = await video_service.searchable_video_ids(db, user)
    hits = await search_service.search(
        db, providers.embedder, q, scope, mode=search_service.SearchMode(settings.search_mode)
    )
    return {"query": q, "hits": hits, "error": None}


@router.get("/search")
async def search_page(
    request: Request,
    db: DbSession,
    user: OptionalUser,
    providers: ProvidersDep,
    q: Annotated[str, Query(max_length=300)] = "",
) -> Response:
    context: dict[str, Any] = {"query": q, "hits": [], "examples": SEARCH_EXAMPLES}
    if q.strip():
        context.update(await _hits(request, db, user, providers, q.strip()))
    return render(request, "search.html", context)


@router.get("/search/results")
async def search_results(
    request: Request,
    db: DbSession,
    user: OptionalUser,
    providers: ProvidersDep,
    q: Annotated[str, Query(min_length=1, max_length=300)],
) -> Response:
    context = await _hits(request, db, user, providers, q.strip())
    response: Response = render(request, "partials/search_results.html", context)
    response.headers["HX-Push-Url"] = f"/search?q={quote(q)}"
    return response


@router.get("/how-it-works")
async def how(request: Request, user: OptionalUser) -> Response:
    return render(request, "how.html")


@router.get("/privacy")
async def privacy(request: Request, user: OptionalUser) -> Response:
    return render(request, "privacy.html")


def _safe_next(target: str | None) -> str:
    """Only local paths (no open redirect through ``next``)."""
    if not target or not target.startswith("/") or target.startswith("//"):
        return "/library"
    parts = urlsplit(target)
    return parts.path if not parts.netloc else "/library"


@router.post("/demo-login", dependencies=[Depends(verify_csrf)])
async def demo_login(
    request: Request,
    db: DbSession,
    user: OptionalUser,
    settings: SettingsDep,
    next: Annotated[str | None, Form()] = None,
) -> Response:
    if user is None or user.kind.value == "guest":
        await enforce(request, Limit("demo-login", settings.demo_logins_per_ip_hour, 3600))
        account = video_service.promote_to_demo(user, settings)
        db.add(account)
        await db.commit()
        login(request, account)
    return RedirectResponse(_safe_next(next), status_code=303)


@router.post("/logout", dependencies=[Depends(verify_csrf)])
async def logout(request: Request) -> Response:
    request.session.pop("uid", None)
    return RedirectResponse("/", status_code=303)
