"""The chat about a video as a stream of server-sent events.

Event order: ``sources`` (the retrieved fragments, so the UI can show them at once), then many
``token`` events, then ``done`` with the citations that point inside the sources. ``error`` ends
the stream if the model fails mid-answer.
"""

import json
import logging
from collections.abc import AsyncIterator
from dataclasses import asdict
from typing import Any

from clipmind.ai import safety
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


async def answer_events(
    llm: LLM, question: str, sources: list[Source], history: list[ChatTurn]
) -> AsyncIterator[dict[str, str]]:
    yield sse(
        "sources",
        [
            {
                "ref": s.ref,
                "start": s.start,
                "end": s.end,
                "label": format_ts(s.start),
                "text": s.text,
            }
            for s in sources
        ],
    )
    request = ChatRequest(question=question[:MAX_QUESTION], sources=sources, history=history)
    sanitizer = safety.StreamSanitizer()
    answer: list[str] = []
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
        log.exception("chat stream failed")
        yield sse("error", "Model nie odpowiedział. Spróbuj ponownie za chwilę.")
        return
    text = "".join(answer)
    citations = safety.valid_citations(text, sources)
    yield sse("done", {"citations": [asdict(c) for c in citations]})
