"""The offline evaluation (CI): demo chunks from the snapshot, query embeddings from the cache.

No network and no LLM: retrieval must reproduce the committed results exactly, so a change to
the search that moves the numbers fails here until ``clipmind eval`` is rerun and committed.
"""

import json
from pathlib import Path

import pytest
from sqlalchemy.ext.asyncio import AsyncSession

from clipmind.ai.fake import FakeLLM
from clipmind.evaluation.cache import CachedEmbedder, JsonCache
from clipmind.evaluation.dataset import load_questions
from clipmind.evaluation.judge import LexicalJudge
from clipmind.evaluation.runner import (
    ABLATION,
    VARIANTS,
    evaluate_faithfulness,
    evaluate_gate,
    evaluate_retrieval,
)
from clipmind.evaluation.snapshot import load_snapshot
from clipmind.services.search import GEMINI_RELEVANCE_FLOOR

pytestmark = [pytest.mark.integration, pytest.mark.eval]

EVAL = Path(__file__).resolve().parents[2] / "eval"


def committed() -> dict[str, dict[str, object]]:
    data: dict[str, dict[str, object]] = json.loads(
        (EVAL / "results.json").read_text(encoding="utf-8")
    )["variants"]
    return data


async def test_offline_retrieval_reproduces_the_committed_results(db: AsyncSession) -> None:
    videos = await load_snapshot(db, EVAL / "snapshot.json.gz")
    questions = load_questions(EVAL / "questions.json")
    assert {q.video for q in questions} <= set(videos)
    results = json.loads((EVAL / "results.json").read_text(encoding="utf-8"))
    embedder = CachedEmbedder(
        JsonCache(EVAL / "cache.json", offline=True), results["models"]["embedding"]
    )
    expected = committed()
    for variant in [*VARIANTS, *ABLATION]:
        result = await evaluate_retrieval(db, embedder, questions, videos, variant)
        assert result.ranks == expected[variant.key]["ranks"], variant.key
        for key, value in result.retrieval.as_dict().items():
            assert expected[variant.key][key] == value, (variant.key, key)
    gate = await evaluate_gate(db, embedder, questions, videos)
    assert gate.as_dict() == results["gate"]
    # The chat's default floor lets every question about its own video through.
    assert gate.kept(GEMINI_RELEVANCE_FLOOR) == len(questions)


async def test_faithfulness_pipeline_runs_on_the_snapshot(db: AsyncSession, tmp_path: Path) -> None:
    videos = await load_snapshot(db, EVAL / "snapshot.json.gz")
    questions = load_questions(EVAL / "questions.json")[:4]
    results = json.loads((EVAL / "results.json").read_text(encoding="utf-8"))
    embedder = CachedEmbedder(
        JsonCache(EVAL / "cache.json", offline=True), results["models"]["embedding"]
    )
    cache = JsonCache(tmp_path / "answers.json")
    result = await evaluate_retrieval(db, embedder, questions, videos, VARIANTS[0])
    await evaluate_faithfulness(
        db, embedder, FakeLLM(delay=0), LexicalJudge(), cache, questions, videos, result
    )
    assert set(result.judgments) == {q.id for q in questions}
    assert result.faithfulness is not None and 0 <= result.faithfulness <= 1
    # A rerun is served from the cache: no model calls.
    again = JsonCache(tmp_path / "answers.json", offline=True)
    await evaluate_faithfulness(
        db, embedder, FakeLLM(delay=0), LexicalJudge(), again, questions, videos, result
    )
    assert again.misses == 0
