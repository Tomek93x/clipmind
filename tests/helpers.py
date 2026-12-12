"""Test helpers shared by integration tests."""

import uuid
from typing import Any

from clipmind import db as db_module
from clipmind.ai.providers import build_providers
from clipmind.config import Settings
from clipmind.pipeline.runner import Services, StepFunc, run_step
from clipmind.storage import Storage


class Harness:
    """Collects enqueued jobs and published events instead of Redis."""

    def __init__(self, storage: Storage | None = None) -> None:
        self.jobs: list[tuple[uuid.UUID, str, str, int | None]] = []
        self.events: list[dict[str, Any]] = []
        self.services = Services(
            settings=Settings(),
            sessionmaker=db_module.get_sessionmaker(),
            storage=storage,  # type: ignore[arg-type]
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
