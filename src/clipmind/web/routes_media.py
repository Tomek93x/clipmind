"""Playback endpoints (signed playlists, subtitles, images), live progress and chat (SSE)."""

import asyncio
import json
from collections.abc import AsyncIterator
from typing import Any, Literal

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import PlainTextResponse, RedirectResponse, Response
from pydantic import BaseModel, Field
from sse_starlette.sse import EventSourceResponse

from clipmind.ai.transcript import segments_from_json, to_webvtt
from clipmind.db import get_sessionmaker
from clipmind.models import Transcript, VideoStatus
from clipmind.pipeline import events
from clipmind.pipeline.orchestrator import step_payload
from clipmind.services import agent as agent_service
from clipmind.services import chat as chat_service
from clipmind.services import playback
from clipmind.services import search as search_service
from clipmind.services.limits import Limit
from clipmind.web.deps import (
    DbSession,
    Owned,
    ProvidersDep,
    SettingsDep,
    StorageDep,
    Viewable,
    enforce,
    state,
    verify_csrf,
)

router = APIRouter(prefix="/v/{video_id}")

M3U8 = "application/vnd.apple.mpegurl"
PRIVATE_SHORT = {"Cache-Control": "private, max-age=60"}


def _require_ready(ctx: Viewable) -> None:
    if ctx.video.status != VideoStatus.READY and not ctx.video.renditions:
        raise HTTPException(404, "Film nie jest jeszcze gotowy.")


@router.get("/hls/master.m3u8")
async def master(ctx: Viewable, storage: StorageDep) -> Response:
    _require_ready(ctx)
    text = await playback.master_playlist(
        storage, ctx.video.prefix, f"/v/{ctx.video.id}", ctx.token
    )
    return Response(text, media_type=M3U8, headers=PRIVATE_SHORT)


@router.get("/hls/{rendition}/index.m3u8")
async def variant(
    rendition: str, ctx: Viewable, storage: StorageDep, settings: SettingsDep
) -> Response:
    _require_ready(ctx)
    names = {r["name"] for r in ctx.video.renditions or []}
    if rendition not in names:
        raise HTTPException(404, "Nie ma takiej jakości.")
    text = await playback.variant_playlist(
        storage, ctx.video.prefix, rendition, settings.signed_url_ttl_seconds
    )
    return Response(text, media_type=M3U8, headers=PRIVATE_SHORT)


@router.get("/subtitles.vtt")
async def subtitles(ctx: Viewable, db: DbSession) -> Response:
    transcript = await db.get(Transcript, ctx.video.id)
    segments = segments_from_json(transcript.segments) if transcript else []
    return PlainTextResponse(
        to_webvtt(segments), media_type="text/vtt; charset=utf-8", headers=PRIVATE_SHORT
    )


async def _signed_redirect(storage: StorageDep, key: str | None, ttl: int) -> Response:
    if not key:
        raise HTTPException(404)
    url = await storage.presign_get(key, ttl=ttl)
    # Cached a bit shorter than the link lives, so a cached redirect never points to an
    # expired signature.
    return RedirectResponse(url, 302, headers={"Cache-Control": f"private, max-age={ttl // 2}"})


@router.get("/poster.jpg")
async def poster(ctx: Viewable, storage: StorageDep, settings: SettingsDep) -> Response:
    return await _signed_redirect(storage, ctx.video.poster_key, settings.signed_url_ttl_seconds)


@router.get("/sprite.jpg")
async def sprite(ctx: Viewable, storage: StorageDep, settings: SettingsDep) -> Response:
    key = (ctx.video.sprite or {}).get("key")
    return await _signed_redirect(storage, key, settings.signed_url_ttl_seconds)


@router.get("/events")
async def progress_events(ctx: Owned, request: Request) -> EventSourceResponse:
    """Snapshot of every step, then live changes until the video is ready or failed."""
    redis = state(request, "redis")
    snapshot = [step_payload(s) for s in ctx.video.steps]
    status = ctx.video.status

    async def stream() -> AsyncIterator[dict[str, Any]]:
        for payload in snapshot:
            yield {"event": "step", "data": json.dumps(payload)}
        yield {"event": "video", "data": json.dumps({"type": "video", "status": status.value})}
        if status in (VideoStatus.READY, VideoStatus.FAILED):
            return
        pubsub = redis.pubsub()
        await pubsub.subscribe(events.channel(ctx.video.id))
        try:
            while not await request.is_disconnected():
                message = await pubsub.get_message(ignore_subscribe_messages=True, timeout=1.0)
                if message is None:
                    await asyncio.sleep(0.05)
                    continue
                payload = json.loads(message["data"])
                yield {"event": payload.get("type", "step"), "data": json.dumps(payload)}
                if payload.get("type") == "video" and payload.get("status") in ("ready", "failed"):
                    return
        finally:
            await pubsub.unsubscribe(events.channel(ctx.video.id))
            await pubsub.aclose()

    return EventSourceResponse(stream(), ping=15, headers={"X-Accel-Buffering": "no"})


class ChatBody(BaseModel):
    question: str = Field(min_length=1, max_length=chat_service.MAX_QUESTION)
    history: list[dict[str, Any]] = Field(default_factory=list, max_length=20)
    mode: Literal["rag", "agent"] = "rag"


@router.post("/chat", dependencies=[Depends(verify_csrf)])
async def chat(
    body: ChatBody,
    ctx: Viewable,
    request: Request,
    db: DbSession,
    providers: ProvidersDep,
    settings: SettingsDep,
) -> EventSourceResponse:
    if ctx.video.status != VideoStatus.READY:
        raise HTTPException(409, "Czat będzie dostępny po przetworzeniu filmu.")
    await enforce(request, Limit("llm", settings.llm_requests_per_ip_hour, 3600))
    history = chat_service.parse_history(body.history)
    search_mode = search_service.SearchMode(settings.search_mode)
    floor = search_service.relevance_floor(providers.embedder, settings.chat_min_similarity)
    headers = {"X-Accel-Buffering": "no", "Cache-Control": "no-cache"}
    if body.mode == "agent":
        context = agent_service.AgentContext(
            llm=providers.llm,
            embedder=providers.embedder,
            sessions=get_sessionmaker(),
            video_id=ctx.video.id,
            question=body.question,
            history=history,
            max_steps=settings.agent_max_steps,
            search_mode=search_mode,
            min_similarity=floor,
        )
        return EventSourceResponse(
            agent_service.agent_events(context, budget_seconds=settings.agent_timeout_seconds),
            ping=15,
            headers=headers,
        )
    sources = await search_service.retrieve_sources(
        db, providers.embedder, body.question, ctx.video.id, mode=search_mode, min_similarity=floor
    )
    return EventSourceResponse(
        chat_service.answer_events(providers.llm, body.question, sources, history),
        ping=15,
        headers=headers,
    )
