import uuid

import pytest
from arq import create_pool
from arq.connections import RedisSettings

from clipmind.pipeline import events
from clipmind.worker import JOB, HeavyWorker, LightWorker, make_enqueue, make_publish

pytestmark = pytest.mark.integration


def test_heavy_worker_runs_one_job_at_a_time() -> None:
    assert HeavyWorker.max_jobs == 1
    assert HeavyWorker.queue_name != LightWorker.queue_name
    assert LightWorker.max_tries == HeavyWorker.max_tries == 1  # retries are the runner's


async def test_jobs_land_on_the_queue_of_their_step(redis_url: str) -> None:
    pool = await create_pool(RedisSettings.from_dsn(redis_url))
    try:
        enqueue = make_enqueue(pool)
        vid = uuid.uuid4()
        await enqueue(vid, "transcode", "heavy", None)
        await enqueue(vid, "audio", "light", 30)
        heavy = await pool.queued_jobs(queue_name=HeavyWorker.queue_name)
        light = await pool.queued_jobs(queue_name=LightWorker.queue_name)
        assert [(j.function, j.args) for j in heavy] == [(JOB, (str(vid), "transcode"))]
        assert [(j.function, j.args) for j in light] == [(JOB, (str(vid), "audio"))]
    finally:
        await pool.flushdb()
        await pool.aclose()


async def test_progress_is_published_on_the_video_channel(redis_url: str) -> None:
    pool = await create_pool(RedisSettings.from_dsn(redis_url))
    vid = uuid.uuid4()
    pubsub = pool.pubsub()
    await pubsub.subscribe(events.channel(vid))
    await pubsub.get_message(timeout=1)  # subscription confirmation
    await make_publish(pool)(vid, {"type": "step", "step": "probe", "progress": 0.5})
    message = await pubsub.get_message(ignore_subscribe_messages=True, timeout=2)
    assert message is not None and b'"progress": 0.5' in message["data"]
    await pubsub.aclose()  # type: ignore[no-untyped-call]
    await pool.aclose()
