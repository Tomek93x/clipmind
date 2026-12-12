"""arq workers: ``arq clipmind.worker.LightWorker`` and ``arq clipmind.worker.HeavyWorker``.

* **light** (``clipmind:light``): probe, audio extraction, Gemini calls, embeddings and the
  cron jobs (expired guests, stale steps). Several jobs at once – they mostly wait on I/O.
* **heavy** (``clipmind:heavy``): ffmpeg HLS transcoding (and Whisper, when it is the
  transcription provider). **One job at a time**; in Kubernetes the pod also has hard CPU and
  memory limits, so a long transcode cannot slow down other applications on the server.

Retries are not arq's: a failed step is re-enqueued by the runner with its own backoff, so the
attempt count and the error are visible in the UI. arq ``max_tries`` is 1.
"""

import uuid
from typing import Any, ClassVar

from arq import cron
from arq.connections import ArqRedis, RedisSettings

from clipmind.ai.providers import build_providers
from clipmind.config import get_settings
from clipmind.db import get_sessionmaker
from clipmind.logging_setup import configure_logging
from clipmind.pipeline import events, graph
from clipmind.pipeline.orchestrator import Enqueue, Publish
from clipmind.pipeline.runner import Services, run_step
from clipmind.pipeline.steps import REGISTRY
from clipmind.services.cleanup import cleanup_expired, reap_stale_steps
from clipmind.storage import Storage

JOB = "run_step_job"


def make_enqueue(redis: ArqRedis) -> Enqueue:
    async def enqueue(
        video_id: uuid.UUID, step: str, queue: graph.Queue, defer: int | None
    ) -> None:
        await redis.enqueue_job(
            JOB, str(video_id), step, _queue_name=graph.QUEUE_NAMES[queue], _defer_by=defer
        )

    return enqueue


def make_publish(redis: Any) -> Publish:
    async def publish(video_id: uuid.UUID, payload: dict[str, Any]) -> None:
        await events.publish(redis, video_id, payload)

    return publish


async def startup(ctx: dict[str, Any], *, heavy: bool) -> None:
    settings = get_settings()
    configure_logging(settings.log_format)
    storage = await Storage(settings).open()
    await storage.ensure_bucket()
    # The light worker never transcribes with Whisper, so it does not load the model.
    load_whisper = heavy and settings.effective_transcription_provider == "whisper"
    providers = build_providers(settings, load_whisper=load_whisper)
    ctx["services"] = Services(
        settings=settings,
        sessionmaker=get_sessionmaker(),
        storage=storage,
        providers=providers,
        enqueue=make_enqueue(ctx["redis"]),
        publish=make_publish(ctx["redis"]),
    )


async def startup_light(ctx: dict[str, Any]) -> None:
    await startup(ctx, heavy=False)


async def startup_heavy(ctx: dict[str, Any]) -> None:
    await startup(ctx, heavy=True)


async def shutdown(ctx: dict[str, Any]) -> None:
    services: Services | None = ctx.get("services")
    if services is not None:
        await services.providers.aclose()
        await services.storage.close()


async def run_step_job(ctx: dict[str, Any], video_id: str, step: str) -> str | None:
    status = await run_step(ctx["services"], uuid.UUID(video_id), step, REGISTRY)
    return status.value if status else None


async def import_sample_job(ctx: dict[str, Any], video_id: str, url: str) -> None:
    from clipmind.services.samples import import_sample

    await import_sample(ctx["services"], uuid.UUID(video_id), url)


async def cleanup_job(ctx: dict[str, Any]) -> dict[str, int]:
    services: Services = ctx["services"]
    return await cleanup_expired(services.sessionmaker, services.storage)


async def reap_job(ctx: dict[str, Any]) -> int:
    return await reap_stale_steps(ctx["services"])


def _redis() -> RedisSettings:
    return RedisSettings.from_dsn(get_settings().redis_url)


class LightWorker:
    functions: ClassVar = [run_step_job, import_sample_job]
    queue_name = graph.QUEUE_NAMES["light"]
    redis_settings = _redis()
    on_startup = startup_light
    on_shutdown = shutdown
    max_jobs = 4
    max_tries = 1
    job_timeout = 20 * 60
    keep_result = 600
    health_check_key = "clipmind:light:health"
    cron_jobs: ClassVar = [
        cron(cleanup_job, minute=set(range(0, 60, 10)), run_at_startup=True),
        cron(reap_job, minute=set(range(3, 60, 5))),
    ]


class HeavyWorker:
    functions: ClassVar = [run_step_job]
    queue_name = graph.QUEUE_NAMES["heavy"]
    redis_settings = _redis()
    on_startup = startup_heavy
    on_shutdown = shutdown
    max_jobs = 1  # one transcode at a time, whatever the queue length
    max_tries = 1
    job_timeout = get_settings().transcode_timeout_s + 10 * 60
    keep_result = 600
    health_check_key = "clipmind:heavy:health"
