"""Semantic search over transcript chunks (pgvector, cosine distance) and RAG retrieval."""

import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from clipmind.ai.providers import Embedder
from clipmind.ai.types import Source
from clipmind.media import format_ts, sprite_position
from clipmind.models import TranscriptChunk, Video


@dataclass(frozen=True)
class Hit:
    video_id: uuid.UUID
    video_title: str
    start: float
    end: float
    text: str
    score: float
    sprite: dict[str, Any] | None
    poster_key: str | None

    @property
    def label(self) -> str:
        return format_ts(self.start)

    @property
    def tile(self) -> tuple[int, int] | None:
        return sprite_position(self.sprite, self.start) if self.sprite else None


def min_score(embedder: Embedder) -> float:
    """Below this cosine similarity a hit is noise (Gemini scores unrelated text ~0.5)."""
    return 0.55 if embedder.name == "gemini" else 0.08


async def search(
    session: AsyncSession,
    embedder: Embedder,
    query: str,
    video_ids: Sequence[uuid.UUID],
    *,
    limit: int = 10,
) -> list[Hit]:
    if not query.strip() or not video_ids:
        return []
    vector = await embedder.embed_query(query.strip()[:500])
    distance = TranscriptChunk.embedding.cosine_distance(vector).label("distance")
    rows = await session.execute(
        select(TranscriptChunk, Video.title, Video.sprite, Video.poster_key, distance)
        .join(Video, Video.id == TranscriptChunk.video_id)
        .where(TranscriptChunk.video_id.in_(video_ids))
        .order_by(distance)
        .limit(limit * 3)
    )
    hits: list[Hit] = []
    threshold = min_score(embedder)
    for chunk, title, sprite, poster, dist in rows:
        score = 1.0 - float(dist)
        if score < threshold:
            continue
        # Overlapping windows of the same moment: keep the best one.
        if any(h.video_id == chunk.video_id and abs(h.start - chunk.start) < 20 for h in hits):
            continue
        hits.append(
            Hit(chunk.video_id, title, chunk.start, chunk.end, chunk.text, score, sprite, poster)
        )
        if len(hits) == limit:
            break
    return hits


async def retrieve_sources(
    session: AsyncSession, embedder: Embedder, question: str, video_id: uuid.UUID, k: int = 5
) -> list[Source]:
    """Top chunks of one video for the chat, in film order, numbered for citation."""
    vector = await embedder.embed_query(question.strip()[:1000])
    rows = await session.scalars(
        select(TranscriptChunk)
        .where(TranscriptChunk.video_id == video_id)
        .order_by(TranscriptChunk.embedding.cosine_distance(vector))
        .limit(k)
    )
    chunks = sorted(rows, key=lambda c: c.start)
    return [
        Source(ref=i + 1, start=c.start, end=c.end, text=c.text, video_id=str(c.video_id))
        for i, c in enumerate(chunks)
    ]
