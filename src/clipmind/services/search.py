"""Search over transcript chunks and RAG retrieval: vectors alone or hybrid with full text.

* ``vector``: cosine distance between the chunk embedding and the query embedding (pgvector);
* ``hybrid``: the same vector ranking fused with PostgreSQL full-text search
  (``search_vector @@ tsquery``, ordered by ``ts_rank_cd``) by Reciprocal Rank Fusion:
  score = sum over the rankings of 1 / (k + rank). A chunk high on both lists wins; one found
  by a single side still gets a place. Names and rare terms ("xpdf", "Okular") are where full
  text helps: an embedding of a short question blurs them.

The mode comes from ``CLIPMIND_SEARCH_MODE``; the evaluation (``clipmind eval``) compares both.
"""

import enum
import re
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from sqlalchemy import ColumnElement, Select, func, literal, literal_column, select
from sqlalchemy.ext.asyncio import AsyncSession

from clipmind.ai.providers import Embedder
from clipmind.ai.types import Source
from clipmind.media import format_ts, sprite_position
from clipmind.models import TranscriptChunk, Video

RRF_K = 60  # the constant from the original RRF paper (Cormack et al., 2009)
CANDIDATES = 50  # how deep each side's ranking goes
MAX_TERMS = 12
_WORD = re.compile(r"\w+", re.UNICODE)


class SearchMode(enum.StrEnum):
    VECTOR = "vector"
    HYBRID = "hybrid"


@dataclass(frozen=True)
class Hit:
    video_id: uuid.UUID
    video_title: str
    start: float
    end: float
    text: str
    score: float  # cosine similarity, shown to the user
    sprite: dict[str, Any] | None
    poster_key: str | None

    @property
    def label(self) -> str:
        return format_ts(self.start)

    @property
    def tile(self) -> tuple[int, int] | None:
        return sprite_position(self.sprite, self.start) if self.sprite else None


@dataclass(frozen=True)
class Ranked:
    chunk_id: int
    score: float  # RRF score (vector mode: RRF of the vector rank alone)
    text_rank: int | None  # 1-based position on the full-text list, None if not on it
    vector_rank: int | None


def min_score(embedder: Embedder) -> float:
    """Below this cosine similarity a hit is noise (Gemini scores unrelated text ~0.5)."""
    return 0.55 if embedder.name == "gemini" else 0.08


def query_terms(text: str) -> list[str]:
    """Lowercase words of a query, at most ``MAX_TERMS``; nothing a tsquery would parse."""
    words = _WORD.findall(text[:500].lower())
    return list(dict.fromkeys(w.strip("_") for w in words if len(w.strip("_")) > 1))[:MAX_TERMS]


def text_query(text: str) -> ColumnElement[Any] | None:
    """Any of the words (English stemming, stop words dropped): a question is not a filter.

    ``ts_rank_cd`` then prefers chunks that match more of the words, close together.
    """
    terms = query_terms(text)
    if not terms:
        return None
    return func.to_tsquery("english", " | ".join(terms))


def _ranked(
    video_ids: Sequence[uuid.UUID], order: ColumnElement[Any], where: ColumnElement[Any] | None
) -> Select[Any]:
    query = select(
        TranscriptChunk.id.label("chunk_id"),
        func.row_number().over(order_by=(order, TranscriptChunk.id)).label("rank"),
    ).where(TranscriptChunk.video_id.in_(video_ids))
    if where is not None:
        query = query.where(where)
    return query.order_by(order, TranscriptChunk.id).limit(CANDIDATES)


async def rank_chunks(
    session: AsyncSession,
    vector: Sequence[float],
    query: str,
    video_ids: Sequence[uuid.UUID],
    *,
    mode: SearchMode,
    limit: int,
) -> list[Ranked]:
    """Chunks of ``video_ids`` best first, in one SQL query (two ranked CTEs, FULL JOIN)."""
    vec = _ranked(video_ids, TranscriptChunk.embedding.cosine_distance(vector), None).cte(
        "vector_ranked"
    )
    tsquery = text_query(query) if mode is SearchMode.HYBRID else None
    if tsquery is None:
        stmt = select(vec.c.chunk_id, (1.0 / (RRF_K + vec.c.rank)).label("score"), vec.c.rank)
        rows = (await session.execute(stmt.order_by(vec.c.rank).limit(limit))).all()
        return [Ranked(int(r[0]), float(r[1]), None, int(r[2])) for r in rows]

    rank = func.ts_rank_cd(TranscriptChunk.search_vector, tsquery)
    text = _ranked(video_ids, rank.desc(), TranscriptChunk.search_vector.op("@@")(tsquery)).cte(
        "text_ranked"
    )
    zero = literal(0.0)
    chunk_id = func.coalesce(text.c.chunk_id, vec.c.chunk_id)
    score = func.coalesce(1.0 / (RRF_K + text.c.rank), zero) + func.coalesce(
        1.0 / (RRF_K + vec.c.rank), zero
    )
    stmt = (
        select(chunk_id.label("chunk_id"), score.label("score"), text.c.rank, vec.c.rank)
        .select_from(text.join(vec, text.c.chunk_id == vec.c.chunk_id, full=True))
        .order_by(literal_column("score").desc(), literal_column("chunk_id"))
        .limit(limit)
    )
    rows = (await session.execute(stmt)).all()
    return [Ranked(int(r[0]), float(r[1]), _rank(r[2]), _rank(r[3])) for r in rows]


def _rank(value: Any) -> int | None:
    return None if value is None else int(value)


async def search(
    session: AsyncSession,
    embedder: Embedder,
    query: str,
    video_ids: Sequence[uuid.UUID],
    *,
    limit: int = 10,
    mode: SearchMode = SearchMode.VECTOR,
) -> list[Hit]:
    """Moments for the search box, best first.

    A hit must be similar enough to the query (``min_score``) unless the full-text side found
    it: then the words themselves match and the similarity threshold would only hide it.
    """
    if not query.strip() or not video_ids:
        return []
    vector = await embedder.embed_query(query.strip()[:500])
    ranked = await rank_chunks(session, vector, query, video_ids, mode=mode, limit=limit * 3)
    if not ranked:
        return []
    similarity = (1 - TranscriptChunk.embedding.cosine_distance(vector)).label("similarity")
    rows = await session.execute(
        select(TranscriptChunk, Video.title, Video.sprite, Video.poster_key, similarity)
        .join(Video, Video.id == TranscriptChunk.video_id)
        .where(TranscriptChunk.id.in_([r.chunk_id for r in ranked]))
    )
    by_id = {
        chunk.id: (chunk, title, sprite, poster, float(sim))
        for chunk, title, sprite, poster, sim in rows
    }
    threshold = min_score(embedder)
    hits: list[Hit] = []
    for r in ranked:
        if r.chunk_id not in by_id:
            continue
        chunk, title, sprite, poster, score = by_id[r.chunk_id]
        if score < threshold and r.text_rank is None:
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


async def retrieve_chunks(
    session: AsyncSession,
    embedder: Embedder,
    question: str,
    video_ids: Sequence[uuid.UUID],
    *,
    k: int = 5,
    mode: SearchMode = SearchMode.VECTOR,
) -> list[TranscriptChunk]:
    """Top ``k`` chunks for a question, best first (RAG retrieval; also the evaluation)."""
    vector = await embedder.embed_query(question.strip()[:1000])
    ranked = await rank_chunks(session, vector, question, video_ids, mode=mode, limit=k)
    rows = await session.scalars(
        select(TranscriptChunk).where(TranscriptChunk.id.in_([r.chunk_id for r in ranked]))
    )
    by_id = {c.id: c for c in rows}
    return [by_id[r.chunk_id] for r in ranked if r.chunk_id in by_id]


async def retrieve_sources(
    session: AsyncSession,
    embedder: Embedder,
    question: str,
    video_id: uuid.UUID,
    k: int = 5,
    *,
    mode: SearchMode = SearchMode.VECTOR,
) -> list[Source]:
    """Top chunks of one video for the chat, in film order, numbered for citation."""
    found = await retrieve_chunks(session, embedder, question, [video_id], k=k, mode=mode)
    chunks = sorted(found, key=lambda c: c.start)
    return [
        Source(ref=i + 1, start=c.start, end=c.end, text=c.text, video_id=str(c.video_id))
        for i, c in enumerate(chunks)
    ]
