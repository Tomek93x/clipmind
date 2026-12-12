"""Pipeline state machine on a real database: statuses, retries, failures, fan-out."""

import asyncio
import uuid
from collections import Counter
from typing import Any

import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from clipmind import db as db_module
from clipmind.ai.providers import build_providers
from clipmind.config import Settings
from clipmind.media import MediaError
from clipmind.models import PipelineStep, StepStatus, User, UserKind, Video, VideoStatus
from clipmind.pipeline import graph, orchestrator
from clipmind.pipeline.runner import Services, StepContext, StepFunc, run_step

pytestmark = pytest.mark.integration


class Harness:
    """Collects enqueued jobs and published events instead of Redis."""

    def __init__(self) -> None:
        self.jobs: list[tuple[uuid.UUID, str, str, int | None]] = []
        self.events: list[dict[str, Any]] = []
        self.services = Services(
            settings=Settings(),
            sessionmaker=db_module.get_sessionmaker(),
            storage=None,  # type: ignore[arg-type]
            providers=build_providers(Settings()),
            enqueue=self.enqueue,
            publish=self.publish,
        )

    async def enqueue(self, video_id: uuid.UUID, step: str, queue: str, defer: int | None) -> None:
        self.jobs.append((video_id, step, queue, defer))

    async def publish(self, video_id: uuid.UUID, payload: dict[str, Any]) -> None:
        self.events.append(payload)

    async def drain(self, registry: dict[str, StepFunc], limit: int = 50) -> list[str]:
        """Run jobs in FIFO order until the queue is empty; returns the order of steps run."""
        ran: list[str] = []
        while self.jobs and limit:
            video_id, step, _queue, _defer = self.jobs.pop(0)
            await run_step(self.services, video_id, step, registry)
            ran.append(step)
            limit -= 1
        return ran


def ok(message: str | None = None) -> StepFunc:
    async def step(ctx: StepContext) -> str | None:
        await ctx.progress(0.5, "w połowie")
        return message

    return step


def registry(**overrides: StepFunc) -> dict[str, StepFunc]:
    base: dict[str, StepFunc] = {s.name: ok() for s in graph.STEPS}
    base.update(overrides)
    return base


async def new_video(db: AsyncSession, harness: Harness) -> uuid.UUID:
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
    orchestrator.create_steps(video, "fake", max_attempts=3)
    db.add_all([user, video])
    await db.commit()
    await orchestrator.advance(db, video.id, harness.enqueue, harness.publish)
    return video.id


async def steps_of(video_id: uuid.UUID) -> dict[str, PipelineStep]:
    async with db_module.get_sessionmaker()() as session:
        rows = await session.scalars(select(PipelineStep).where(PipelineStep.video_id == video_id))
        return {s.name: s for s in rows}


async def video_of(video_id: uuid.UUID) -> Video:
    async with db_module.get_sessionmaker()() as session:
        video = await session.get(Video, video_id)
        assert video is not None
        return video


async def test_happy_path_runs_every_step_once_in_graph_order(db: AsyncSession) -> None:
    h = Harness()
    vid = await new_video(db, h)
    assert [j[1] for j in h.jobs] == ["probe"]
    ran = await h.drain(registry())
    assert sorted(ran) == sorted(s.name for s in graph.STEPS)
    assert ran.index("probe") == 0
    assert ran.index("audio") < ran.index("transcribe") < ran.index("analyze")
    steps = await steps_of(vid)
    assert all(s.status == StepStatus.SUCCEEDED and s.attempts == 1 for s in steps.values())
    assert all(s.progress == 1.0 for s in steps.values())
    video = await video_of(vid)
    assert video.status == VideoStatus.READY and video.ready_at is not None
    assert {"type": "video", "status": "ready"} in h.events
    assert any(e.get("message") == "w połowie" for e in h.events)  # live progress


async def test_transient_error_is_retried_with_backoff(db: AsyncSession) -> None:
    h = Harness()
    vid = await new_video(db, h)
    calls = Counter[str]()

    async def flaky(ctx: StepContext) -> str | None:
        calls["transcribe"] += 1
        if calls["transcribe"] == 1:
            raise ConnectionError("provider timeout")
        return "ok"

    await h.drain(registry(transcribe=flaky))
    steps = await steps_of(vid)
    assert steps["transcribe"].status == StepStatus.SUCCEEDED
    assert steps["transcribe"].attempts == 2
    assert steps["transcribe"].error is None
    assert any(e["status"] == "retrying" for e in h.events if e.get("step") == "transcribe")


async def test_retry_job_is_deferred(db: AsyncSession) -> None:
    h = Harness()
    vid = await new_video(db, h)

    async def broken(ctx: StepContext) -> str | None:
        raise RuntimeError("boom")

    h.jobs.clear()
    assert await run_step(h.services, vid, "probe", {"probe": broken}) == StepStatus.RETRYING
    assert h.jobs == [(vid, "probe", "light", 5)]  # back on its queue after the backoff


async def test_permanent_failure_skips_downstream_but_keeps_the_film(db: AsyncSession) -> None:
    h = Harness()
    vid = await new_video(db, h)

    async def broken(ctx: StepContext) -> str | None:
        raise RuntimeError("audio decoder crashed")

    await h.drain(registry(audio=broken))
    steps = await steps_of(vid)
    assert steps["audio"].status == StepStatus.FAILED and steps["audio"].attempts == 3
    assert "audio decoder crashed" in (steps["audio"].error or "")
    for name in ("transcribe", "analyze", "embed"):
        assert steps[name].status == StepStatus.SKIPPED
    assert steps["transcode"].status == StepStatus.SUCCEEDED
    assert (await video_of(vid)).status == VideoStatus.READY  # watchable without AI


async def test_bad_file_fails_at_once_without_retries(db: AsyncSession) -> None:
    h = Harness()
    vid = await new_video(db, h)

    async def reject(ctx: StepContext) -> str | None:
        raise MediaError("Film trwa 06:40, a limit dla tego konta to 05:00.")

    await h.drain(registry(probe=reject))
    steps = await steps_of(vid)
    assert steps["probe"].attempts == 1 and steps["probe"].status == StepStatus.FAILED
    assert all(s.status == StepStatus.SKIPPED for n, s in steps.items() if n != "probe")
    video = await video_of(vid)
    assert video.status == VideoStatus.FAILED
    assert video.error == "Film trwa 06:40, a limit dla tego konta to 05:00."


async def test_duplicate_delivery_is_ignored(db: AsyncSession) -> None:
    h = Harness()
    vid = await new_video(db, h)
    await h.drain(registry())
    assert await run_step(h.services, vid, "probe", registry()) is None
    assert (await steps_of(vid))["probe"].attempts == 1


async def test_parallel_completion_enqueues_follow_ups_once(db: AsyncSession) -> None:
    h = Harness()
    vid = await new_video(db, h)
    await h.drain(registry(), limit=1)  # probe -> transcode + audio queued
    assert sorted(j[1] for j in h.jobs) == ["audio", "transcode"]
    jobs, h.jobs = h.jobs, []
    await asyncio.gather(*(run_step(h.services, vid, j[1], registry()) for j in jobs))
    assert [j[1] for j in h.jobs] == ["transcribe"]
    await h.drain(registry(), limit=1)
    jobs, h.jobs = h.jobs, []
    await asyncio.gather(*(run_step(h.services, vid, j[1], registry()) for j in jobs))
    assert h.jobs == []
    assert (await video_of(vid)).status == VideoStatus.READY


async def test_manual_retry_restarts_failed_step_and_downstream(db: AsyncSession) -> None:
    h = Harness()
    vid = await new_video(db, h)

    async def broken(ctx: StepContext) -> str | None:
        raise RuntimeError("quota exceeded")

    await h.drain(registry(transcribe=broken))
    assert (await steps_of(vid))["analyze"].status == StepStatus.SKIPPED
    with pytest.raises(ValueError):
        await orchestrator.retry(db, vid, "probe", h.enqueue, h.publish)

    queued = await orchestrator.retry(db, vid, "transcribe", h.enqueue, h.publish)
    assert queued == ["transcribe"]
    await h.drain(registry())
    steps = await steps_of(vid)
    assert all(s.status == StepStatus.SUCCEEDED for s in steps.values())
    assert steps["transcribe"].attempts == 1


async def test_no_audio_skips_ai_steps(db: AsyncSession) -> None:
    h = Harness()
    vid = await new_video(db, h)

    async def probe_silent(ctx: StepContext) -> str | None:
        async with ctx.services.sessionmaker() as session:
            await orchestrator.skip_steps(
                session, ctx.video_id, graph.audio_steps(), "Brak dźwięku"
            )
            await session.commit()
        return None

    ran = await h.drain(registry(probe=probe_silent))
    assert ran == ["probe", "transcode"]
    assert (await video_of(vid)).status == VideoStatus.READY
