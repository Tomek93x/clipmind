"""Live progress: every step change is published on a Redis channel per video.

The SSE endpoint subscribes to the channel and forwards the messages to the browser, so the
UI shows status and progress without polling the database.
"""

import json
import uuid
from collections.abc import AsyncIterator
from typing import Any

from redis.asyncio import Redis


def channel(video_id: uuid.UUID | str) -> str:
    return f"clipmind:video:{video_id}"


async def publish(redis: "Redis", video_id: uuid.UUID | str, payload: dict[str, Any]) -> None:
    await redis.publish(channel(video_id), json.dumps(payload, default=str))


async def subscribe(redis: "Redis", video_id: uuid.UUID | str) -> AsyncIterator[dict[str, Any]]:
    pubsub = redis.pubsub()
    await pubsub.subscribe(channel(video_id))
    try:
        async for message in pubsub.listen():
            if message.get("type") == "message":
                yield json.loads(message["data"])
    finally:
        await pubsub.unsubscribe(channel(video_id))
        await pubsub.aclose()  # type: ignore[no-untyped-call]
