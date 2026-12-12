"""The six pipeline steps. Each one is idempotent: a retry overwrites what a failed try left.

Storage layout (``videos/<id>/``): ``source``, ``hls/master.m3u8`` + ``hls/<rendition>/…``,
``poster.jpg``, ``sprite.jpg``, ``audio.ogg``.
"""

import uuid
from typing import Any

from sqlalchemy import delete
from sqlalchemy.ext.asyncio import AsyncSession

from clipmind import media
from clipmind.ai.transcript import chunk_segments, segments_from_json
from clipmind.models import Transcript, TranscriptChunk, UserKind, Video
from clipmind.pipeline import graph, orchestrator
from clipmind.pipeline.runner import StepContext, StepFunc, VideoDeleted

UNSUPPORTED = "Nieobsługiwany format pliku. Dozwolone formaty: MP4, MOV, WebM i MKV."


async def _video(session: AsyncSession, video_id: uuid.UUID) -> Video:
    video = await session.get(Video, video_id, populate_existing=True)
    if video is None:
        raise VideoDeleted(f"video {video_id} was deleted")
    return video


def max_duration_for(kind: UserKind, settings: Any) -> int:
    if kind == UserKind.GUEST:
        return int(settings.guest_max_duration_s)
    if kind == UserKind.SYSTEM:
        return 4 * 3600  # sample videos are chosen by the operator
    return int(settings.user_max_duration_s)


async def probe(ctx: StepContext) -> str | None:
    storage = ctx.services.storage
    async with ctx.services.sessionmaker() as session:
        video = await _video(session, ctx.video_id)
        await session.refresh(video, ["owner"])
        key, kind = video.source_key, video.owner.kind
    header = await storage.read_range(key, 64)
    if media.sniff_container(header) is None:
        raise media.MediaError(UNSUPPORTED)
    url = await storage.presign_get(key, internal=True, ttl=600)
    info = await media.probe_or_reject(url)
    media.check_limits(info, max_duration_for(kind, ctx.settings))
    async with ctx.services.sessionmaker() as session:
        video = await _video(session, ctx.video_id)
        video.duration_s = info.duration
        video.width, video.height = info.width, info.height
        video.has_audio = info.has_audio
        if not info.has_audio:
            await orchestrator.skip_steps(
                session, ctx.video_id, graph.audio_steps(), "Film nie ma ścieżki dźwiękowej."
            )
        await session.commit()
    sound = "" if info.has_audio else ", bez dźwięku"
    return f"{media.format_ts(info.duration)}, {info.width}×{info.height}{sound}"


async def transcode(ctx: StepContext) -> str | None:
    storage = ctx.services.storage
    async with ctx.services.sessionmaker() as session:
        video = await _video(session, ctx.video_id)
        key, prefix = video.source_key, video.prefix
        info = media.ProbeResult(
            duration=video.duration_s or 0,
            width=video.width or 0,
            height=video.height or 0,
            has_audio=bool(video.has_audio),
            video_codec="",
            format_name="",
        )
    src = ctx.workdir / "source"
    await ctx.progress(0.01, "Pobieranie pliku źródłowego")
    await storage.download_file(key, src)

    async def on_progress(fraction: float, _message: str | None) -> None:
        await ctx.progress(0.02 + fraction * 0.8, "Kodowanie wariantów HLS")

    out = ctx.workdir / "hls"
    renditions = await media.transcode_hls(
        src,
        out,
        info,
        on_progress,
        threads=ctx.settings.ffmpeg_threads,
        time_limit=ctx.settings.transcode_timeout_s,
    )
    await ctx.progress(0.84, "Miniatura i podgląd klatek")
    poster = ctx.workdir / "poster.jpg"
    await media.make_poster(src, poster, info)
    sprite_file = ctx.workdir / "sprite.jpg"
    sprite = await media.make_sprite(src, sprite_file, info)
    await ctx.progress(0.9, "Zapisywanie w magazynie")
    await storage.delete_prefix(prefix + "hls/")  # leftovers of a failed try
    await storage.upload_dir(prefix + "hls/", out)
    await storage.upload_file(prefix + "poster.jpg", poster)
    await storage.upload_file(prefix + "sprite.jpg", sprite_file)
    async with ctx.services.sessionmaker() as session:
        video = await _video(session, ctx.video_id)
        video.renditions = renditions
        video.poster_key = prefix + "poster.jpg"
        video.sprite = {**sprite.as_dict(), "key": prefix + "sprite.jpg"}
        await session.commit()
    return "Warianty: " + ", ".join(r["name"] for r in renditions)


async def audio(ctx: StepContext) -> str | None:
    storage = ctx.services.storage
    async with ctx.services.sessionmaker() as session:
        video = await _video(session, ctx.video_id)
        key, prefix = video.source_key, video.prefix
    url = await storage.presign_get(key, internal=True, ttl=1800)
    out = ctx.workdir / "audio.ogg"
    await media.extract_audio(url, out)
    await storage.upload_file(prefix + "audio.ogg", out)
    return f"Opus 16 kHz, {out.stat().st_size // 1024} KB"


async def transcribe(ctx: StepContext) -> str | None:
    services = ctx.services
    async with services.sessionmaker() as session:
        video = await _video(session, ctx.video_id)
        prefix, duration = video.prefix, video.duration_s or 0
    path = ctx.workdir / "audio.ogg"
    await services.storage.download_file(prefix + "audio.ogg", path)
    await ctx.progress(0.05, f"Dostawca: {services.providers.transcriber.name}")

    async def on_progress(fraction: float, message: str | None) -> None:
        await ctx.progress(0.05 + fraction * 0.95, message)

    result = await services.providers.transcriber.transcribe(path, duration, on_progress)
    async with services.sessionmaker() as session:
        await session.execute(delete(Transcript).where(Transcript.video_id == ctx.video_id))
        session.add(
            Transcript(
                video_id=ctx.video_id,
                provider=result.provider,
                language=result.language,
                segments=[s.as_dict() for s in result.segments],
            )
        )
        video = await _video(session, ctx.video_id)
        video.language = result.language
        await session.commit()
    return f"{len(result.segments)} zdań ({result.provider})"


async def _segments(session: AsyncSession, video_id: uuid.UUID) -> list[Any]:
    transcript = await session.get(Transcript, video_id)
    return segments_from_json(transcript.segments) if transcript else []


async def analyze(ctx: StepContext) -> str | None:
    services = ctx.services
    async with services.sessionmaker() as session:
        video = await _video(session, ctx.video_id)
        title, duration = video.title, video.duration_s or 0
        segments = await _segments(session, ctx.video_id)
    if not segments:
        async with services.sessionmaker() as session:
            video = await _video(session, ctx.video_id)
            video.summary = "W filmie nie rozpoznano mowy."
            video.analysis = {"chapters": [], "key_moments": [], "quiz": []}
            await session.commit()
        return "Brak mowy – pominięto analizę"
    await ctx.progress(0.1, f"Model: {services.providers.llm.name}")
    analysis = (await services.providers.llm.analyze(title, duration, segments)).normalized(
        duration
    )
    async with services.sessionmaker() as session:
        video = await _video(session, ctx.video_id)
        video.summary = analysis.summary
        video.tags = analysis.tags
        video.language = video.language or analysis.language
        video.analysis = analysis.model_dump(include={"chapters", "key_moments", "quiz"})
        await session.commit()
    return f"{len(analysis.chapters)} rozdziałów, {len(analysis.quiz)} pytań"


async def embed(ctx: StepContext) -> str | None:
    services = ctx.services
    async with services.sessionmaker() as session:
        segments = await _segments(session, ctx.video_id)
    chunks = chunk_segments(segments)
    vectors = await services.providers.embedder.embed_documents([c.text for c in chunks])
    async with services.sessionmaker() as session:
        await session.execute(
            delete(TranscriptChunk).where(TranscriptChunk.video_id == ctx.video_id)
        )
        session.add_all(
            TranscriptChunk(
                video_id=ctx.video_id,
                idx=c.idx,
                start=c.start,
                end=c.end,
                text=c.text,
                embedding=v,
            )
            for c, v in zip(chunks, vectors, strict=True)
        )
        await session.commit()
    return f"{len(chunks)} fragmentów ({services.providers.embedder.name})"


REGISTRY: dict[str, StepFunc] = {
    "probe": probe,
    "transcode": transcode,
    "audio": audio,
    "transcribe": transcribe,
    "analyze": analyze,
    "embed": embed,
}
