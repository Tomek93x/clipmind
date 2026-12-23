"""Transcript search: vectors alone vs hybrid (full text + vectors, Reciprocal Rank Fusion)."""

import uuid
from collections.abc import Sequence

import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from clipmind.models import TranscriptChunk, User, UserKind, Video, VideoStatus
from clipmind.services import search as search_service
from clipmind.services.search import RRF_K, SearchMode

pytestmark = pytest.mark.integration

DIM = 768


def axis(i: int) -> list[float]:
    vec = [0.0] * DIM
    vec[i] = 1.0
    return vec


class AxisEmbedder:
    """Every query points along axis 0, so similarity is set by each chunk's own vector."""

    name = "fake"
    dim = DIM

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        raise AssertionError("not used")

    async def embed_query(self, text: str) -> list[float]:
        return axis(0)


async def make_video(db: AsyncSession, chunks: list[tuple[str, list[float]]]) -> Video:
    owner = User(kind=UserKind.SYSTEM, display_name="ClipMind")
    video = Video(
        id=uuid.uuid4(),
        owner=owner,
        title="Talk",
        original_filename="t.mp4",
        content_type="video/mp4",
        declared_size=1,
        source_key="x",
        status=VideoStatus.READY,
    )
    db.add_all([owner, video])
    await db.flush()
    db.add_all(
        TranscriptChunk(
            video_id=video.id, idx=i, start=i * 30.0, end=i * 30.0 + 25, text=t, embedding=v
        )
        for i, (t, v) in enumerate(chunks)
    )
    await db.commit()
    return video


async def test_generated_column_indexes_the_text_with_english_stemming(db: AsyncSession) -> None:
    await make_video(db, [("The libraries were rendering documents", axis(1))])
    vector = await db.scalar(select(TranscriptChunk.search_vector))
    assert vector is not None
    assert "'render'" in vector and "'librari'" in vector and "'the'" not in vector


async def test_hybrid_finds_a_rare_term_the_embedding_misses(db: AsyncSession) -> None:
    video = await make_video(
        db,
        [
            ("Something semantically close but without the name.", axis(0)),  # similar vector
            ("Poppler started as a fork of xpdf.", axis(1)),  # orthogonal vector, exact word
            *((f"Unrelated remarks number {i}.", axis(2 + i)) for i in range(8)),
        ],
    )
    embedder = AxisEmbedder()

    vector_only = await search_service.search(db, embedder, "xpdf fork", [video.id])
    assert [h.start for h in vector_only] == [0.0]  # the rest falls under the threshold

    hybrid = await search_service.search(
        db, embedder, "xpdf fork", [video.id], mode=SearchMode.HYBRID
    )
    assert [h.start for h in hybrid] == [30.0, 0.0]  # text match on top, kept below threshold
    assert hybrid[0].score == pytest.approx(0.0)  # shown similarity stays the cosine one


async def test_rrf_scores_sum_both_rankings(db: AsyncSession) -> None:
    video = await make_video(
        db,
        [
            ("pgvector stores embeddings", axis(0)),
            ("embeddings in pgvector again pgvector", axis(1)),
            ("nothing to see here", axis(2)),
        ],
    )
    ranked = await search_service.rank_chunks(
        db,
        axis(0),
        "pgvector embeddings",
        [video.id],
        mode=SearchMode.HYBRID,
        limit=10,
        max_df=None,  # every word goes to full text: the fusion arithmetic alone
    )
    assert len(ranked) == 3
    for r in ranked:
        expected = (1 / (RRF_K + r.text_rank) if r.text_rank else 0) + 1 / (
            RRF_K + (r.vector_rank or 0)
        )
        assert r.score == pytest.approx(expected)
    no_text = [r for r in ranked if r.text_rank is None]
    assert len(no_text) == 1  # "nothing to see here" comes from the vector side only
    assert ranked[-1] is no_text[0]
    vector = await search_service.rank_chunks(
        db, axis(0), "pgvector embeddings", [video.id], mode=SearchMode.VECTOR, limit=10
    )
    assert all(r.text_rank is None for r in vector)
    assert [r.vector_rank for r in vector] == [1, 2, 3]


async def test_words_found_in_most_chunks_do_not_go_to_full_text(db: AsyncSession) -> None:
    chunks = [(f"readme tips part {i}", axis(i)) for i in range(9)]
    chunks.append(("a readme for Argilla", axis(9)))
    video = await make_video(db, chunks)
    terms = await search_service.informative_terms(
        db, ["readme", "argilla", "tips", "nothing"], [video.id], max_df=0.2
    )
    assert terms == ["argilla"]  # readme: 10/10 chunks, tips: 9/10, nothing: no match
    ranked = await search_service.rank_chunks(
        db, axis(0), "readme argilla", [video.id], mode=SearchMode.HYBRID, limit=10
    )
    assert [r.chunk_id for r in ranked if r.text_rank is not None] == [10]


async def test_queries_without_words_or_with_tsquery_syntax_are_safe(db: AsyncSession) -> None:
    video = await make_video(db, [("Hello & welcome | everyone", axis(0))])
    for query in ["!!! ??? ", "a & b | !c", "the and of", "foo:* <-> bar"]:
        ranked = await search_service.rank_chunks(
            db, axis(0), query, [video.id], mode=SearchMode.HYBRID, limit=5
        )
        assert [r.vector_rank for r in ranked] == [1]


def test_query_terms_strip_operators_and_dedupe() -> None:
    assert search_service.query_terms("What is XPDF? xpdf & Poppler's fork!") == [
        "what",
        "is",
        "xpdf",
        "poppler",
        "fork",
    ]
    assert search_service.text_query("?? !") is None


def tilted(similarity: float, other: int) -> list[float]:
    """A unit vector with the given cosine similarity to axis 0."""
    vec = [0.0] * DIM
    vec[0] = similarity
    vec[other] = (1 - similarity**2) ** 0.5
    return vec


async def test_relevance_gate_drops_a_question_the_video_does_not_cover(
    db: AsyncSession,
) -> None:
    video = await make_video(
        db, [(f"Remarks about templates number {i}.", tilted(0.5, 1 + i)) for i in range(10)]
    )
    embedder = AxisEmbedder()
    ungated = await search_service.retrieve_sources(db, embedder, "cooking pasta", video.id)
    assert len(ungated) == 5  # without the gate: the five least unrelated chunks
    gated = await search_service.retrieve_sources(
        db, embedder, "cooking pasta", video.id, min_similarity=0.62
    )
    assert gated == []
    loose = await search_service.retrieve_sources(
        db, embedder, "cooking pasta", video.id, min_similarity=0.4
    )
    assert len(loose) == 5  # the gate is on the best hit; the top k stay whole


async def test_relevance_gate_keeps_a_rare_word_found_by_full_text(db: AsyncSession) -> None:
    video = await make_video(
        db,
        [
            ("Poppler started as a fork of xpdf.", tilted(0.3, 1)),
            *((f"Remarks about templates number {i}.", tilted(0.3, 2 + i)) for i in range(9)),
        ],
    )
    embedder = AxisEmbedder()
    vector = await search_service.retrieve_sources(
        db, embedder, "Is it a fork of xpdf?", video.id, min_similarity=0.62
    )
    assert vector == []
    hybrid = await search_service.retrieve_sources(
        db,
        embedder,
        "Is it a fork of xpdf?",
        video.id,
        mode=SearchMode.HYBRID,
        min_similarity=0.62,
    )
    assert any("xpdf" in s.text for s in hybrid)


def test_relevance_floor_per_embedder_and_override() -> None:
    gemini, fake = AxisEmbedder(), AxisEmbedder()
    gemini.name = "gemini"
    assert search_service.relevance_floor(gemini) == search_service.GEMINI_RELEVANCE_FLOOR
    assert search_service.relevance_floor(fake) < search_service.min_score(gemini)
    assert search_service.relevance_floor(gemini, 0.0) == 0.0
