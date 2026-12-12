"""Database side of the pipeline: creating steps, advancing the graph, retries, stale steps.

Every transition locks the video row (``SELECT … FOR UPDATE``), so two steps finishing at the
same moment (``transcode`` and ``embed``) cannot both enqueue the same follow-up. Jobs are
enqueued only after the commit: a worker never picks up a step whose row says "pending".
"""

import logging
import uuid
from collections.abc import Awaitable, Callable, Sequence
from datetime import UTC, datetime, timedelta
from typing import Any

from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from clipmind.models import PipelineStep, StepStatus, Video, VideoStatus
from clipmind.pipeline import graph

log = logging.getLogger(__name__)

# (video_id, step, queue, defer_seconds)
Enqueue = Callable[[uuid.UUID, str, graph.Queue, int | None], Awaitable[None]]
Publish = Callable[[uuid.UUID, dict[str, Any]], Awaitable[None]]


def step_payload(step: PipelineStep) -> dict[str, Any]:
    return {
        "type": "step",
        "step": step.name,
        "label": graph.BY_NAME[step.name].label,
        "status": step.status.value,
        "progress": round(step.progress, 3),
        "attempts": step.attempts,
        "max_attempts": step.max_attempts,
        "message": step.message,
        "error": step.error,
    }


def create_steps(
    session: AsyncSession, video: Video, transcription_provider: str, max_attempts: int
) -> None:
    """Add the pending steps of a new video (call :func:`advance` after the commit)."""
    if video.id is None:
        video.id = uuid.uuid4()
    session.add_all(
        PipelineStep(
            video_id=video.id,
            name=s.name,
            queue=graph.queue_for(s.name, transcription_provider),
            status=StepStatus.PENDING,
            max_attempts=max_attempts,
            attempts=0,
            progress=0.0,
        )
        for s in graph.STEPS
    )


async def _locked(session: AsyncSession, video_id: uuid.UUID) -> tuple[Video, list[PipelineStep]]:
    video = await session.scalar(select(Video).where(Video.id == video_id).with_for_update())
    if video is None:
        raise LookupError(f"video {video_id} not found")
    steps = list(
        await session.scalars(
            select(PipelineStep).where(PipelineStep.video_id == video_id).with_for_update()
        )
    )
    return video, steps


async def advance(
    session: AsyncSession, video_id: uuid.UUID, enqueue: Enqueue, publish: Publish | None = None
) -> list[str]:
    """Skip what can never run, queue what is ready, update the video status. Commits."""
    try:
        video, steps = await _locked(session, video_id)
    except LookupError:  # deleted meanwhile (guest cleanup): nothing to do
        await session.rollback()
        return []
    by_name = {s.name: s for s in steps}
    statuses = {s.name: s.status for s in steps}
    changed: list[PipelineStep] = []

    for name in graph.blocked_steps(statuses):
        step = by_name[name]
        step.status = StepStatus.SKIPPED
        step.message = "Pominięto: wcześniejszy etap się nie powiódł."
        statuses[name] = step.status
        changed.append(step)
    ready = graph.ready_steps(statuses)
    for name in ready:
        by_name[name].status = StepStatus.QUEUED
        statuses[name] = StepStatus.QUEUED
        changed.append(by_name[name])

    new_status = graph.video_status(statuses)
    status_changed = new_status != video.status
    if status_changed:
        video.status = new_status
        if new_status == VideoStatus.READY:
            video.ready_at = datetime.now(UTC)
        if new_status == VideoStatus.FAILED and not video.error:
            failed = next((s for s in steps if s.status == StepStatus.FAILED), None)
            video.error = failed.error if failed else "Przetwarzanie nie powiodło się."
    await session.commit()

    for name in ready:
        await enqueue(video_id, name, graph.as_queue(by_name[name].queue), None)
    if publish is not None:
        for step in changed:
            await publish(video_id, step_payload(step))
        if status_changed:
            await publish(video_id, {"type": "video", "status": new_status.value})
    return ready


async def skip_steps(
    session: AsyncSession, video_id: uuid.UUID, names: Sequence[str], why: str
) -> None:
    await session.execute(
        update(PipelineStep)
        .where(
            PipelineStep.video_id == video_id,
            PipelineStep.name.in_(names),
            PipelineStep.status == StepStatus.PENDING,
        )
        .values(status=StepStatus.SKIPPED, message=why, progress=1.0)
    )


async def retry(
    session: AsyncSession,
    video_id: uuid.UUID,
    step_name: str,
    enqueue: Enqueue,
    publish: Publish | None = None,
) -> list[str]:
    """Manual retry of a failed step: it and everything downstream start over."""
    video, steps = await _locked(session, video_id)
    by_name = {s.name: s for s in steps}
    target = by_name.get(step_name)
    if target is None or target.status != StepStatus.FAILED:
        await session.rollback()
        raise ValueError("only a failed step can be retried")
    for name in graph.downstream(step_name):
        step = by_name[name]
        if step.status in {StepStatus.FAILED, StepStatus.SKIPPED} or name == step_name:
            step.status = StepStatus.PENDING
            step.attempts = 0
            step.progress = 0.0
            step.error = step.message = None
            step.started_at = step.finished_at = None
    video.error = None
    video.status = VideoStatus.PROCESSING
    await session.commit()
    return await advance(session, video_id, enqueue, publish)


async def rerun(
    session: AsyncSession,
    video_id: uuid.UUID,
    step_names: Sequence[str],
    enqueue: Enqueue,
    publish: Publish | None = None,
    *,
    transcription_provider: str | None = None,
) -> list[str]:
    """Run finished steps and everything downstream again (e.g. after switching providers).

    Refused while any step of the video is still queued or running.
    """
    video, steps = await _locked(session, video_id)
    by_name = {s.name: s for s in steps}
    if not set(step_names) <= by_name.keys() or not all(s.status.terminal for s in steps):
        await session.rollback()
        raise ValueError("the pipeline of this video is still running")
    names = {n for step_name in step_names for n in graph.downstream(step_name)}
    for name in names:
        step = by_name[name]
        step.status = StepStatus.PENDING
        step.attempts = 0
        step.progress = 0.0
        step.error = step.message = None
        step.started_at = step.finished_at = None
        if transcription_provider is not None:
            step.queue = graph.queue_for(name, transcription_provider)
    video.error = None
    video.status = VideoStatus.PROCESSING
    await session.commit()
    return await advance(session, video_id, enqueue, publish)


async def stale_steps(session: AsyncSession, older_than: timedelta) -> list[PipelineStep]:
    """Running steps that stopped reporting progress (worker killed, node restarted)."""
    cutoff = datetime.now(UTC) - older_than
    return list(
        await session.scalars(
            select(PipelineStep).where(
                PipelineStep.status == StepStatus.RUNNING, PipelineStep.updated_at < cutoff
            )
        )
    )
