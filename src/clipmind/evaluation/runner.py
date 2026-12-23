"""Running the evaluation and reporting it (results JSON + Markdown tables).

Retrieval is measured across all demo videos at once (the question has to find the right
film and the right moment), with the same ``retrieve_chunks`` the chat and the agent use.
Faithfulness is measured on the chat itself: the top 5 chunks of the question's video, the
chat prompt, the streamed answer, then the judge. Answers and judgments are cached by their
inputs, so both search modes share an answer whenever they retrieve the same fragments.
"""

import asyncio
import logging
import re
import uuid
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession

from clipmind.ai import safety
from clipmind.ai.prompts import CHAT_SYSTEM, ChatRequest
from clipmind.ai.providers import LLM, Embedder
from clipmind.ai.types import Source
from clipmind.evaluation.cache import JsonCache, cache_key
from clipmind.evaluation.dataset import Question
from clipmind.evaluation.judge import JUDGE_SYSTEM, Judge, Judgment
from clipmind.evaluation.metrics import KS, RetrievalScores, Retrieved, first_hit_rank, summarize
from clipmind.services.search import MAX_DF, SearchMode, retrieve_chunks

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Variant:
    """A retrieval configuration under test."""

    key: str
    label: str
    mode: SearchMode
    max_df: float | None = MAX_DF
    judged: bool = True  # also generate and judge answers (costs tokens)


VARIANTS = [
    Variant("vector", "Wektorowe (pgvector, kosinus)", SearchMode.VECTOR),
    Variant(
        "hybrid",
        f"Hybrydowe: pełny tekst + wektory, RRF, słowa z ≤ {MAX_DF:.0%} fragmentów",
        SearchMode.HYBRID,
    ),
    Variant(
        "hybrid_all_words",
        "Hybrydowe bez filtra słów (wszystkie słowa pytania)",
        SearchMode.HYBRID,
        None,
        judged=False,
    ),
]
ABLATION = [
    Variant(
        f"hybrid_df{round(df * 100)}",
        f"Hybrydowe, słowa z ≤ {df:.0%} fragmentów",
        SearchMode.HYBRID,
        df,
        judged=False,
    )
    for df in (0.05, 0.1, 0.2, 0.3, 0.5)
]
LANG_LABELS = {"en": "pytania po angielsku", "pl": "pytania po polsku"}


@dataclass
class ModeResult:
    variant: Variant
    ranks: dict[str, int | None]
    retrieval: RetrievalScores
    by_lang: dict[str, RetrievalScores]
    judgments: dict[str, Judgment] = field(default_factory=dict)

    @property
    def faithfulness(self) -> float | None:
        if not self.judgments:
            return None
        return round(sum(j.faithfulness for j in self.judgments.values()) / len(self.judgments), 4)

    @property
    def unsupported_answers(self) -> int:
        return sum(1 for j in self.judgments.values() if j.supported < j.total)

    @property
    def refusals(self) -> int:
        return sum(1 for j in self.judgments.values() if j.refusal)

    def as_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            **self.retrieval.as_dict(),
            "by_lang": {lang: s.as_dict() for lang, s in self.by_lang.items()},
            "ranks": self.ranks,
        }
        if self.judgments:
            out |= {
                "faithfulness": self.faithfulness,
                "unsupported_answers": self.unsupported_answers,
                "refusals": self.refusals,
                "judgments": {qid: j.as_dict() for qid, j in self.judgments.items()},
            }
        return out


async def with_retries[T](call: Callable[[], Awaitable[T]], attempts: int = 5) -> T:
    """Model overload (503) and quotas (429) come in waves: back off well beyond a request."""
    for attempt in range(attempts):
        try:
            return await call()
        except Exception as exc:
            if attempt == attempts - 1 or not retriable(exc):
                raise
            delay = 10 * (attempt + 1)
            log.warning("eval call failed, retrying", extra={"error": str(exc)[:200]})
            await asyncio.sleep(delay)
    raise AssertionError("unreachable")  # pragma: no cover


def retriable(exc: Exception) -> bool:
    """A client error (HTTP 4xx other than 429) will not pass on a retry."""
    match = re.search(r"HTTP (\d{3})", str(exc))
    return match is None or match.group(1) == "429" or match.group(1).startswith("5")


async def retrieve(
    session: AsyncSession,
    embedder: Embedder,
    question: Question,
    videos: dict[str, uuid.UUID],
    variant: Variant,
    *,
    k: int = max(KS),
) -> list[Retrieved]:
    slug_of = {vid: slug for slug, vid in videos.items()}
    chunks = await retrieve_chunks(
        session,
        embedder,
        question.question,
        list(videos.values()),
        k=k,
        mode=variant.mode,
        max_df=variant.max_df,
    )
    return [Retrieved(slug_of[c.video_id], c.start, c.end) for c in chunks]


async def evaluate_retrieval(
    session: AsyncSession,
    embedder: Embedder,
    questions: Sequence[Question],
    videos: dict[str, uuid.UUID],
    variant: Variant,
) -> ModeResult:
    ranks: dict[str, int | None] = {}
    for q in questions:

        async def call(q: Question = q) -> list[Retrieved]:
            return await retrieve(session, embedder, q, videos, variant)

        ranks[q.id] = first_hit_rank(q, await with_retries(call))
    langs = sorted({q.lang for q in questions})
    return ModeResult(
        variant=variant,
        ranks=ranks,
        retrieval=summarize(list(ranks.values())),
        by_lang={
            lang: summarize([ranks[q.id] for q in questions if q.lang == lang]) for lang in langs
        },
    )


async def answer(llm: LLM, cache: JsonCache, question: str, sources: list[Source]) -> str:
    model = str(getattr(llm, "model", llm.name))
    key = cache_key("answer", model, CHAT_SYSTEM, question, [s.text for s in sources])
    cached = cache.get(key)
    if cached is not None:
        return str(cached)

    async def run() -> str:
        sanitizer = safety.StreamSanitizer()
        parts = [sanitizer.feed(t) async for t in llm.chat_stream(ChatRequest(question, sources))]
        return "".join(parts) + sanitizer.flush()

    text = await with_retries(run)
    cache.set(key, text)
    return text


async def judged(
    judge: Judge, cache: JsonCache, question: str, sources: list[Source], text: str
) -> Judgment:
    key = cache_key(
        "judgment", judge.model, JUDGE_SYSTEM, question, [s.text for s in sources], text
    )
    cached = cache.get(key)
    if cached is not None:
        return Judgment.from_dict(dict(cached))
    result = await with_retries(lambda: judge.judge(question, sources, text))
    cache.set(key, result.as_dict())
    return result


async def evaluate_faithfulness(
    session: AsyncSession,
    embedder: Embedder,
    llm: LLM,
    judge: Judge,
    cache: JsonCache,
    questions: Sequence[Question],
    videos: dict[str, uuid.UUID],
    result: ModeResult,
    *,
    save_every: int = 5,
) -> None:
    try:
        for i, q in enumerate(questions, start=1):
            chunks = await retrieve_chunks(
                session,
                embedder,
                q.question,
                [videos[q.video]],
                k=5,
                mode=result.variant.mode,
                max_df=result.variant.max_df,
            )
            chunks.sort(key=lambda c: c.start)
            sources = [Source(n + 1, c.start, c.end, c.text) for n, c in enumerate(chunks)]
            text = await answer(llm, cache, q.question, sources)
            result.judgments[q.id] = await judged(judge, cache, q.question, sources, text)
            if i % save_every == 0:
                cache.save()
    finally:
        cache.save()  # an interrupted run keeps what it paid for


# --- reporting ---------------------------------------------------------------------------


def _pct(value: float) -> str:
    return f"{value * 100:.1f}%".replace(".", ",")


def _num(value: float) -> str:
    return f"{value:.3f}".replace(".", ",")


def markdown_table(results: Sequence[ModeResult]) -> str:
    with_faith = any(r.judgments for r in results)
    head = ["Wyszukiwanie", *(f"Hit@{k}" for k in KS), "MRR@5"]
    if with_faith:
        head += ["Wierność odpowiedzi", "Odpowiedzi z niepopartą tezą"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in results:
        row = [r.variant.label, *(_pct(r.retrieval.hit_at[k]) for k in KS)]
        row.append(_num(r.retrieval.mrr))
        if with_faith:
            faith = r.faithfulness
            row += [
                _pct(faith) if faith is not None else "–",
                f"{r.unsupported_answers} z {len(r.judgments)}" if r.judgments else "–",
            ]
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def markdown_by_lang(results: Sequence[ModeResult]) -> str:
    langs = sorted({lang for r in results for lang in r.by_lang})
    head = ["Wyszukiwanie", *(f"Hit@5, {LANG_LABELS.get(lang, lang)}" for lang in langs)]
    head += [f"MRR@5, {LANG_LABELS.get(lang, lang)}" for lang in langs]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in results:
        row = [r.variant.label]
        row += [f"{_pct(r.by_lang[lang].hit_at[5])} (n={r.by_lang[lang].n})" for lang in langs]
        row += [_num(r.by_lang[lang].mrr) for lang in langs]
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def replace_between(text: str, marker: str, body: str) -> str:
    """Replace what sits between ``<!-- marker:start -->`` and ``<!-- marker:end -->``."""
    start, end = f"<!-- {marker}:start -->", f"<!-- {marker}:end -->"
    head, sep, rest = text.partition(start)
    if not sep or end not in rest:
        raise ValueError(f"markers {marker} not found")
    _, _, tail = rest.partition(end)
    return f"{head}{start}\n{body}\n{end}{tail}"


def write_markdown(path: Path, marker: str, body: str) -> None:
    text = path.read_text(encoding="utf-8")
    path.write_text(replace_between(text, marker, body), encoding="utf-8", newline="\n")
