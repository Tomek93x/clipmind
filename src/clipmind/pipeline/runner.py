"""Running one step: status transitions, attempts, backoff, throttled live progress.

``run_step`` is the only job function the workers know. Which worker runs it is decided by
the queue the step was put on (``light`` or ``heavy``).

* A :class:`~clipmind.media.MediaError` (bad file, over the limit) fails the step at once:
  retrying would not help and the message is meant for the user.
* Any other exception is retried with exponential backoff up to ``max_attempts``.
* A step that is not ``queued``/``retrying`` any more is ignored (duplicate delivery).
"""

import logging
import shutil
import tempfile
import time
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from clipmind.config import Settings
from clipmind.media import MediaError
from clipmind.models import PipelineStep, StepStatus
from clipmind.pipeline import graph, orchestrator

if TYPE_CHECKING:
    from clipmind.ai.providers import Providers
    from clipmind.storage import Storage

log = logging.getLogger(__name__)


@dataclass
class Services:
    """Long-lived dependencies of a worker process (built once at startup)."""

    settings: Settings
    sessionmaker: async_sessionmaker[AsyncSession]
    storage: "Storage"
    providers: "Providers"
    enqueue: orchestrator.Enqueue
    publish: orchestrator.Publish


@dataclass
class StepContext:
    services: Services
    video_id: uuid.UUID
    step: str
    workdir: Path
    attempt: int
    _last_db: float = 0.0
    _last_value: float = -1.0
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def settings(self) -> Settings:
        return self.services.settings

    async def progress(self, fraction: float, message: str | None = None) -> None:
        """Report progress; DB writes and messages are throttled to about one per second."""
        fraction = max(0.0, min(1.0, fraction))
        now = time.monotonic()
        if now - self._last_db < 1.0 and fraction - self._last_value < 0.1 and message is None:
            return
        self._last_db, self._last_value = now, fraction
        async with self.services.sessionmaker() as session:
            step = await _get_step(session, self.video_id, self.step)
            if step is None:
                return
            step.progress = fraction
            if message is not None:
                step.message = message
            step.updated_at = datetime.now(UTC)  # heartbeat for the stale-step reaper
            await session.commit()
            await self.services.publish(self.video_id, orchestrator.step_payload(step))


class VideoDeleted(LookupError):
    """The video was deleted while its step was running: nothing to finish or retry."""


StepFunc = Callable[[StepContext], Awaitable[str | None]]  # returns a final message


async def _get_step(session: AsyncSession, video_id: uuid.UUID, name: str) -> PipelineStep | None:
    return await session.scalar(
        select(PipelineStep).where(PipelineStep.video_id == video_id, PipelineStep.name == name)
    )


async def _begin(services: Services, video_id: uuid.UUID, name: str) -> int | None:
    async with services.sessionmaker() as session:
        step = await session.scalar(
            select(PipelineStep)
            .where(PipelineStep.video_id == video_id, PipelineStep.name == name)
            .with_for_update()
        )
        if step is None or step.status not in {StepStatus.QUEUED, StepStatus.RETRYING}:
            log.info("step not runnable, ignored", extra={"video_id": str(video_id), "step": name})
            return None
        step.status = StepStatus.RUNNING
        step.attempts += 1
        step.progress = 0.0
        step.started_at = datetime.now(UTC)
        step.updated_at = datetime.now(UTC)
        step.message = None
        await session.commit()
        await services.publish(video_id, orchestrator.step_payload(step))
        return step.attempts


async def _finish(
    services: Services,
    video_id: uuid.UUID,
    name: str,
    *,
    status: StepStatus,
    message: str | None = None,
    error: str | None = None,
) -> None:
    async with services.sessionmaker() as session:
        step = await _get_step(session, video_id, name)
        if step is None:  # video deleted while the step ran
            return
        step.status = status
        step.message = message
        step.error = error
        step.updated_at = datetime.now(UTC)
        if status == StepStatus.SUCCEEDED:
            step.progress = 1.0
        if status.terminal:
            step.finished_at = datetime.now(UTC)
        await session.commit()
        await services.publish(video_id, orchestrator.step_payload(step))
        defer = None
        if status == StepStatus.RETRYING:
            defer = graph.backoff_seconds(step.attempts)
            await services.enqueue(video_id, name, graph.as_queue(step.queue), defer)
            return
        await orchestrator.advance(session, video_id, services.enqueue, services.publish)


async def run_step(
    services: Services, video_id: uuid.UUID, name: str, registry: dict[str, StepFunc]
) -> StepStatus | None:
    attempt = await _begin(services, video_id, name)
    if attempt is None:
        return None
    workdir = Path(tempfile.mkdtemp(prefix=f"clipmind-{name}-"))
    ctx = StepContext(services, video_id, name, workdir, attempt)
    extra = {"video_id": str(video_id), "step": name, "attempt": attempt}
    started = time.monotonic()
    try:
        message = await registry[name](ctx)
    except VideoDeleted:
        log.info("video deleted while the step ran", extra=extra)
        return None
    except MediaError as exc:
        log.info("step rejected the file: %s", exc, extra=extra)
        await _finish(services, video_id, name, status=StepStatus.FAILED, error=str(exc))
        return StepStatus.FAILED
    except Exception as exc:
        log.exception("step failed", extra=extra)
        async with services.sessionmaker() as session:
            step = await _get_step(session, video_id, name)
            max_attempts = step.max_attempts if step else attempt
        error = f"{type(exc).__name__}: {exc}"[:1000]
        status = StepStatus.RETRYING if attempt < max_attempts else StepStatus.FAILED
        await _finish(services, video_id, name, status=status, error=error)
        return status
    finally:
        shutil.rmtree(workdir, ignore_errors=True)
    log.info(
        "step succeeded",
        extra={**extra, "seconds": round(time.monotonic() - started, 2)},
    )
    await _finish(services, video_id, name, status=StepStatus.SUCCEEDED, message=message)
    return StepStatus.SUCCEEDED
