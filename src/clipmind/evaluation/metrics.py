"""Retrieval metrics over the rank of the first relevant chunk of each question."""

from collections.abc import Sequence
from dataclasses import dataclass

from clipmind.evaluation.dataset import Question

KS = (1, 3, 5)


@dataclass(frozen=True)
class Retrieved:
    video: str
    start: float
    end: float


def first_hit_rank(question: Question, retrieved: Sequence[Retrieved]) -> int | None:
    """1-based position of the first relevant chunk, ``None`` if none was retrieved."""
    for position, chunk in enumerate(retrieved, start=1):
        if question.covers(chunk.video, chunk.start, chunk.end):
            return position
    return None


@dataclass(frozen=True)
class RetrievalScores:
    n: int
    hit_at: dict[int, float]  # share of questions with a relevant chunk in the top k
    mrr: float  # mean reciprocal rank (0 for a miss), cut at the deepest k

    def as_dict(self) -> dict[str, float | int]:
        return {"n": self.n, **{f"hit@{k}": v for k, v in self.hit_at.items()}, "mrr": self.mrr}


def summarize(ranks: Sequence[int | None], ks: Sequence[int] = KS) -> RetrievalScores:
    n = len(ranks)
    if n == 0:
        return RetrievalScores(0, {k: 0.0 for k in ks}, 0.0)
    depth = max(ks)
    hit_at = {k: round(sum(1 for r in ranks if r is not None and r <= k) / n, 4) for k in ks}
    mrr = sum(1 / r for r in ranks if r is not None and r <= depth) / n
    return RetrievalScores(n, hit_at, round(mrr, 4))
