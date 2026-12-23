"""The chat about a video as a stream of server-sent events.

Event order: ``sources`` (the retrieved fragments, so the UI can show them at once), then many
``token`` events, then ``done`` with the citations that point inside the sources. ``error`` ends
the stream if the model fails mid-answer; a failure before the first token gets the extractive
answer of ``clipmind.ai.fallback`` instead.
"""

import json
import logging
from collections.abc import AsyncIterator, Sequence
from dataclasses import asdict
from typing import Any

from clipmind.ai import fallback, safety
from clipmind.ai.prompts import ChatRequest, ChatTurn
from clipmind.ai.providers import LLM
from clipmind.ai.types import Source
from clipmind.media import format_ts

log = logging.getLogger(__name__)

MAX_QUESTION = 500
MAX_HISTORY = 6


def sse(event: str, data: Any) -> dict[str, str]:
    """An event for sse-starlette (data as JSON: tokens may contain newlines)."""
    return {"event": event, "data": json.dumps(data, ensure_ascii=False)}


def parse_history(raw: Any) -> list[ChatTurn]:
    turns: list[ChatTurn] = []
    if not isinstance(raw, list):
        return turns
    for item in raw[-MAX_HISTORY:]:
        if isinstance(item, dict) and item.get("role") in {"user", "assistant"}:
            text = str(item.get("text", ""))[:2000]
            if text:
                turns.append(ChatTurn(role=str(item["role"]), text=text))
    return turns


def sources_payload(sources: Sequence[Source]) -> list[dict[str, Any]]:
    return [
        {"ref": s.ref, "start": s.start, "end": s.end, "label": format_ts(s.start), "text": s.text}
        for s in sources
    ]


async def answer_tokens(
    llm: LLM, request: ChatRequest, *, mode: str = "rag"
) -> AsyncIterator[dict[str, str]]:
    """``token`` events of the answer, then ``done`` with the valid citations.

    Paths, logged as ``chat path=...``: ``no_match`` (no fragment and nothing else to go on:
    a fixed answer, no model call), ``llm`` (the model answered), ``extractive`` (the ``fake``
    provider: fragments without a model), ``fallback`` (the model
    failed before its first token: the extractive answer instead). A failure mid-answer ends
    with ``error``: half an answer followed by the fragments would read as one text.
    """
    sources = request.sources
    if not sources and not request.notes and not request.history:
        log.info("chat path=no_match mode=%s llm=%s", mode, llm.name)
        yield sse("token", fallback.NOT_IN_VIDEO)
        yield sse("done", {"citations": []})
        return
    sanitizer = safety.StreamSanitizer()
    answer: list[str] = []
    path = "extractive" if llm.name == "fake" else "llm"
    try:
        async for token in llm.chat_stream(request):
            clean = sanitizer.feed(token)
            if clean:
                answer.append(clean)
                yield sse("token", clean)
        tail = sanitizer.flush()
        if tail:
            answer.append(tail)
            yield sse("token", tail)
    except Exception:
        if answer:
            log.exception("chat path=error mode=%s llm=%s: failed mid-answer", mode, llm.name)
            yield sse("error", "Model nie odpowiedział. Spróbuj ponownie za chwilę.")
            return
        log.exception("chat model failed before answering, extractive fallback")
        path = "fallback"
        text = fallback.extractive_answer(request, lead=fallback.LEAD_MODEL_FAILED)
        answer = [text]
        yield sse("token", text)
    log.info(
        "chat path=%s mode=%s llm=%s sources=%d notes=%d",
        path,
        mode,
        llm.name,
        len(sources),
        len(request.notes),
    )
    citations = safety.valid_citations("".join(answer), sources)
    yield sse("done", {"citations": [asdict(c) for c in citations]})


async def answer_events(
    llm: LLM, question: str, sources: list[Source], history: list[ChatTurn]
) -> AsyncIterator[dict[str, str]]:
    yield sse("sources", sources_payload(sources))
    request = ChatRequest(question=question[:MAX_QUESTION], sources=sources, history=history)
    async for event in answer_tokens(llm, request):
        yield event
