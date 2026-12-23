"""The answer stream shared by the plain chat and the agent: its paths and what they log."""

import json
import logging
from collections.abc import AsyncIterator, Sequence
from typing import Any

import pytest

from clipmind.ai import fallback
from clipmind.ai.prompts import ChatRequest, ChatTurn
from clipmind.ai.types import AgentMessage, AgentReply, Analysis, Segment, Source, ToolSpec
from clipmind.services import chat

SOURCES = [Source(1, 10.0, 25.0, "Embeddings live in pgvector.")]


class StreamLLM:
    name = "stream"

    def __init__(self, tokens: Sequence[str], fail_after: int | None = None) -> None:
        self.tokens = list(tokens)
        self.fail_after = fail_after
        self.calls = 0

    async def analyze(self, title: str, duration: float, segments: Sequence[Segment]) -> Analysis:
        raise AssertionError("not used")

    async def agent_step(
        self, system: str, messages: Sequence[AgentMessage], tools: Sequence[ToolSpec]
    ) -> AgentReply:
        raise AssertionError("not used")

    async def chat_stream(self, request: ChatRequest) -> AsyncIterator[str]:
        self.calls += 1
        for i, token in enumerate(self.tokens):
            if i == self.fail_after:
                raise RuntimeError("HTTP 503")
            yield token


async def collect(llm: StreamLLM, request: ChatRequest) -> list[tuple[str, Any]]:
    return [(e["event"], json.loads(e["data"])) async for e in chat.answer_tokens(llm, request)]


def text(events: list[tuple[str, Any]]) -> str:
    return "".join(data for name, data in events if name == "token")


async def test_model_answer_with_citations(caplog: pytest.LogCaptureFixture) -> None:
    llm = StreamLLM(["W pgvector ", "[00:12]."])
    with caplog.at_level(logging.INFO, logger="clipmind.services.chat"):
        events = await collect(llm, ChatRequest("q", SOURCES))
    assert text(events) == "W pgvector [00:12]."
    assert events[-1] == (
        "done",
        {"citations": [{"time": 12.0, "label": "00:12", "ref": 1, "video_id": None}]},
    )
    assert "chat path=llm mode=rag llm=stream sources=1" in caplog.text


async def test_no_fragments_answers_not_in_video_without_the_model(
    caplog: pytest.LogCaptureFixture,
) -> None:
    llm = StreamLLM(["never"])
    with caplog.at_level(logging.INFO, logger="clipmind.services.chat"):
        events = await collect(llm, ChatRequest("Czym jest Poppler?", []))
    assert text(events) == fallback.NOT_IN_VIDEO
    assert events[-1] == ("done", {"citations": []})
    assert llm.calls == 0
    assert "chat path=no_match" in caplog.text


async def test_no_fragments_but_history_still_asks_the_model() -> None:
    llm = StreamLLM(["Jak mówiłem wcześniej."])
    history = [ChatTurn("user", "a"), ChatTurn("assistant", "b")]
    events = await collect(llm, ChatRequest("A dlaczego?", [], history=history))
    assert llm.calls == 1 and text(events) == "Jak mówiłem wcześniej."


async def test_model_failure_before_the_first_token_falls_back_to_fragments(
    caplog: pytest.LogCaptureFixture,
) -> None:
    llm = StreamLLM(["x"], fail_after=0)
    with caplog.at_level(logging.INFO, logger="clipmind.services.chat"):
        events = await collect(llm, ChatRequest("q", SOURCES))
    answer = text(events)
    assert answer == f"{fallback.LEAD_MODEL_FAILED}\n• [00:10] Embeddings live in pgvector."
    assert events[-1][0] == "done" and events[-1][1]["citations"][0]["label"] == "00:10"
    assert "chat path=fallback" in caplog.text


async def test_model_failure_mid_answer_ends_with_error() -> None:
    llm = StreamLLM(["Najpierw ", "potem"], fail_after=1)
    events = await collect(llm, ChatRequest("q", SOURCES))
    assert [name for name, _ in events] == ["token", "error"]


async def test_fake_provider_is_logged_as_the_extractive_path(
    caplog: pytest.LogCaptureFixture,
) -> None:
    llm = StreamLLM(["x"])
    llm.name = "fake"
    with caplog.at_level(logging.INFO, logger="clipmind.services.chat"):
        await collect(llm, ChatRequest("q", SOURCES))
    assert "chat path=extractive mode=rag llm=fake" in caplog.text
