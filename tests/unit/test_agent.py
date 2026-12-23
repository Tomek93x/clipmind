"""The chat agent (LangGraph) with a scripted LLM and stubbed tools: no database, no network."""

import asyncio
import json
import uuid
from collections.abc import AsyncIterator, Sequence
from typing import Any

import httpx
import pytest
import respx

from clipmind.ai import fallback
from clipmind.ai.fake import FakeEmbedder, FakeLLM
from clipmind.ai.gemini import API_BASE, GeminiClient, agent_contents
from clipmind.ai.prompts import ChatRequest
from clipmind.ai.types import (
    AgentMessage,
    AgentReply,
    Analysis,
    Segment,
    Source,
    ToolCall,
    ToolSpec,
)
from clipmind.services import agent
from clipmind.services import search as search_service

MODEL = "gemini-3.5-flash-lite"


class ScriptedLLM:
    """Replays agent replies in order; records what the agent sent; streams a fixed answer."""

    name = "scripted"

    def __init__(
        self,
        replies: Sequence[AgentReply | Exception],
        answer: str = "Mowa o pgvector [00:10].",
        *,
        step_delay: float = 0.0,
        fail_answer: bool = False,
        fail_after: int = 0,
    ) -> None:
        self.replies = list(replies)
        self.answer = answer
        self.step_delay = step_delay
        self.fail_answer = fail_answer
        self.fail_after = fail_after
        self.seen: list[list[AgentMessage]] = []
        self.requests: list[ChatRequest] = []

    async def analyze(self, title: str, duration: float, segments: Sequence[Segment]) -> Analysis:
        raise AssertionError("not used")

    async def agent_step(
        self, system: str, messages: Sequence[AgentMessage], tools: Sequence[ToolSpec]
    ) -> AgentReply:
        self.seen.append(list(messages))
        if self.step_delay:
            await asyncio.sleep(self.step_delay)
        reply = self.replies.pop(0) if self.replies else AgentReply("GOTOWE", [])
        if isinstance(reply, Exception):
            raise reply
        return reply

    async def chat_stream(self, request: ChatRequest) -> AsyncIterator[str]:
        self.requests.append(request)
        for i, word in enumerate(self.answer.split(" ")):
            if self.fail_answer and i == self.fail_after:
                raise RuntimeError("model down")
            yield word + " "


SEARCH_HIT = Source(ref=1, start=10.0, end=15.0, text="Embeddings are stored with pgvector.")
SEGMENT = Source(ref=1, start=40.0, end=70.0, text="[00:40] HLS renditions.")
QUIZ: list[dict[str, Any]] = [
    {
        "question": "Where are embeddings stored?",
        "options": ["Redis", "PostgreSQL with pgvector", "MinIO"],
        "answer": "PostgreSQL with pgvector",
        "explanation": "Said at the start.",
        "time": "00:10",
    },
    {
        "question": "What does HLS do?",
        "options": ["Adaptive streaming", "Transcription"],
        "answer": "Adaptive streaming",
        "explanation": "",
        "time": None,
    },
]
QUIZ_SOURCE = Source(ref=1, start=5.0, end=30.0, text="[00:05] Embeddings in pgvector.")


@pytest.fixture
def stub_tools(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, dict[str, Any]]]:
    """Tools that return canned material and log their calls; fallback retrieval too."""
    calls: list[tuple[str, dict[str, Any]]] = []

    async def search(ctx: agent.AgentContext, args: dict[str, Any]) -> Any:
        calls.append(("search_transcripts", args))
        return {"fragments": [agent._source_json(SEARCH_HIT)]}, [SEARCH_HIT], []

    async def segment(ctx: agent.AgentContext, args: dict[str, Any]) -> Any:
        calls.append(("get_segment", args))
        return {"fragment": agent._source_json(SEGMENT)}, [SEGMENT], []

    async def quiz(ctx: agent.AgentContext, args: dict[str, Any]) -> Any:
        calls.append(("generate_quiz", args))
        return {"quiz": QUIZ}, [QUIZ_SOURCE], [agent.quiz_note(QUIZ)]

    async def retrieve(*args: Any, **kwargs: Any) -> list[Source]:
        calls.append(("fallback_retrieval", {}))
        return [SEARCH_HIT]

    monkeypatch.setattr(
        agent,
        "TOOL_FUNCTIONS",
        {"search_transcripts": search, "get_segment": segment, "generate_quiz": quiz},
    )
    monkeypatch.setattr(search_service, "retrieve_sources", retrieve)
    return calls


class NullSession:
    """Stands in for a database session: every query of these tests is stubbed."""

    async def __aenter__(self) -> None:
        return None

    async def __aexit__(self, *exc: object) -> None:
        return None


def context(llm: Any, **kwargs: Any) -> agent.AgentContext:
    return agent.AgentContext(
        llm=llm,
        embedder=FakeEmbedder(),
        sessions=NullSession,  # type: ignore[arg-type]
        video_id=uuid.uuid4(),
        **{"question": "Gdzie mowa o pgvector i co jest w 0:40?", **kwargs},
    )


async def run(ctx: agent.AgentContext, budget: float = 5.0) -> list[tuple[str, Any]]:
    return [
        (e["event"], json.loads(e["data"]))
        async for e in agent.agent_events(ctx, budget_seconds=budget)
    ]


def names(events: list[tuple[str, Any]]) -> list[str]:
    return [name for name, _ in events]


async def test_agent_picks_tools_then_streams_a_cited_answer(
    stub_tools: list[tuple[str, dict[str, Any]]],
) -> None:
    llm = ScriptedLLM(
        [
            AgentReply("", [ToolCall("search_transcripts", {"query": "pgvector"}, "c1")]),
            AgentReply("", [ToolCall("get_segment", {"time": 40}, "c2")]),
            AgentReply("GOTOWE", []),
        ],
        answer="Embeddingi trzyma pgvector [00:10], a od [00:40] mowa o HLS [09:59].",
    )
    events = await run(context(llm))
    assert names(events)[:3] == ["tool", "tool", "sources"]
    assert names(events)[-1] == "done"
    assert [n for n, _ in stub_tools] == ["search_transcripts", "get_segment"]
    assert events[0][1]["label"].startswith("Szukam w transkrypcji")
    sources = events[2][1]
    assert [s["label"] for s in sources] == ["00:10", "00:40"]  # film order, renumbered
    assert [s["ref"] for s in sources] == [1, 2]
    answer = "".join(data for name, data in events if name == "token")
    assert "pgvector" in answer
    cited = {c["label"] for c in events[-1][1]["citations"]}
    assert cited == {"00:10", "00:40"}  # [09:59] is outside every source: not a citation
    # The model saw each tool result before deciding the next step.
    second_step = llm.seen[1]
    assert second_step[-1].role == "tool" and second_step[-1].tool_call is not None
    assert second_step[-1].tool_call.call_id == "c1"
    assert second_step[-1].result == {"fragments": [agent._source_json(SEARCH_HIT)]}


async def test_step_limit_stops_tool_calling_and_still_answers(
    stub_tools: list[tuple[str, dict[str, Any]]],
) -> None:
    looping = [AgentReply("", [ToolCall("search_transcripts", {"query": "x"})])] * 10
    llm = ScriptedLLM(looping)
    events = await run(context(llm, max_steps=2))
    assert names(events).count("tool") == 2
    assert names(events)[-1] == "done"
    assert len(llm.seen) == 2


async def test_timeout_falls_back_to_plain_retrieval(
    stub_tools: list[tuple[str, dict[str, Any]]],
) -> None:
    llm = ScriptedLLM([AgentReply("", [ToolCall("search_transcripts", {})])], step_delay=1.0)
    events = await run(context(llm), budget=0.05)
    assert "tool" not in names(events)
    assert [n for n, _ in stub_tools] == ["fallback_retrieval"]
    assert names(events)[0] == "sources" and names(events)[-1] == "done"


async def test_model_error_while_planning_falls_back_to_retrieval(
    stub_tools: list[tuple[str, dict[str, Any]]],
) -> None:
    llm = ScriptedLLM([RuntimeError("quota")])
    events = await run(context(llm))
    assert [n for n, _ in stub_tools] == ["fallback_retrieval"]
    assert names(events)[-1] == "done"


async def test_answer_failure_before_the_first_token_shows_the_fragments(
    stub_tools: list[tuple[str, dict[str, Any]]],
) -> None:
    llm = ScriptedLLM([AgentReply("", [ToolCall("search_transcripts", {})])], fail_answer=True)
    events = await run(context(llm))
    assert names(events)[-1] == "done"
    answer = "".join(data for name, data in events if name == "token")
    assert answer.startswith(fallback.LEAD_MODEL_FAILED)
    assert "• [00:10] Embeddings are stored with pgvector." in answer
    assert [c["label"] for c in events[-1][1]["citations"]] == ["00:10"]


async def test_answer_failure_mid_answer_ends_with_error_event(
    stub_tools: list[tuple[str, dict[str, Any]]],
) -> None:
    llm = ScriptedLLM(
        [AgentReply("", [ToolCall("search_transcripts", {})])], fail_answer=True, fail_after=2
    )
    events = await run(context(llm))
    assert names(events)[-1] == "error"
    assert "done" not in names(events)


async def test_nothing_relevant_found_says_so_without_the_model(
    stub_tools: list[tuple[str, dict[str, Any]]], monkeypatch: pytest.MonkeyPatch
) -> None:
    async def empty_search(ctx: agent.AgentContext, args: dict[str, Any]) -> Any:
        return {"fragments": []}, [], []

    async def gated(*args: Any, **kwargs: Any) -> list[Source]:
        assert kwargs["min_similarity"] == 0.62  # the gate reaches the fallback retrieval
        return []

    monkeypatch.setitem(agent.TOOL_FUNCTIONS, "search_transcripts", empty_search)
    monkeypatch.setattr(search_service, "retrieve_sources", gated)
    llm = ScriptedLLM([AgentReply("", [ToolCall("search_transcripts", {"query": "Poppler"})])])
    events = await run(context(llm, min_similarity=0.62))
    assert ("sources", []) in events
    answer = "".join(data for name, data in events if name == "token")
    assert answer == fallback.NOT_IN_VIDEO
    assert llm.requests == []  # no model call for the answer


async def test_quiz_is_shown_whole_without_a_model(
    stub_tools: list[tuple[str, dict[str, Any]]],
) -> None:
    """Regression: the answer without a model showed only "Quiz:" (the note's first line)."""
    events = await run(context(FakeLLM(delay=0), question="Zrób mi quiz"))
    assert events[0] == ("tool", {"name": "generate_quiz", "label": "Przygotowuję quiz"})
    answer = "".join(data for name, data in events if name == "token")
    assert answer.startswith("Quiz – 2 pytania:")
    assert "1. Where are embeddings stored? [00:10]" in answer
    assert "b) PostgreSQL with pgvector" in answer and "a) Adaptive streaming" in answer
    assert "1. b) PostgreSQL with pgvector – Said at the start." in answer
    assert [c["label"] for c in events[-1][1]["citations"]] == ["00:10"]


def test_quiz_note_numbers_questions_and_letters_options() -> None:
    note = agent.quiz_note(QUIZ)
    lines = note.split("\n")
    assert lines[:5] == [
        "Quiz – 2 pytania:",
        "1. Where are embeddings stored? [00:10]",
        "   a) Redis",
        "   b) PostgreSQL with pgvector",
        "   c) MinIO",
    ]
    assert lines[5] == "2. What does HLS do?"  # no time, no marker
    assert lines[-3:] == [
        "Odpowiedzi:",
        "1. b) PostgreSQL with pgvector – Said at the start.",
        "2. a) Adaptive streaming",
    ]
    assert agent.quiz_note(QUIZ[:1]).startswith("Quiz – 1 pytanie:")
    assert agent.quiz_note(QUIZ * 3).startswith("Quiz – 6 pytań:")


async def test_unknown_tool_and_failing_tool_return_errors_to_the_model(
    stub_tools: list[tuple[str, dict[str, Any]]], monkeypatch: pytest.MonkeyPatch
) -> None:
    async def broken(ctx: agent.AgentContext, args: dict[str, Any]) -> Any:
        raise ValueError("boom")

    monkeypatch.setitem(agent.TOOL_FUNCTIONS, "get_segment", broken)
    llm = ScriptedLLM(
        [AgentReply("", [ToolCall("rm_rf", {}), ToolCall("get_segment", {"time": 3})])]
    )
    events = await run(context(llm))
    results = [m.result for m in llm.seen[1] if m.role == "tool"]
    assert results == [{"error": "Nie ma narzędzia rm_rf."}, {"error": "Narzędzie zgłosiło błąd."}]
    assert names(events)[-1] == "done"


async def test_quiz_notes_reach_the_answer_prompt(
    stub_tools: list[tuple[str, dict[str, Any]]],
) -> None:
    llm = ScriptedLLM([AgentReply("", [ToolCall("generate_quiz", {})])])
    await run(context(llm))
    request = llm.requests[0]
    assert request.notes and request.notes[0].startswith("Quiz – 2 pytania:")
    assert "<note>" in request.context_message()


def test_merge_sources_dedupes_caps_and_orders() -> None:
    many = [
        Source(0, float(t), float(t) + 5, f"t{t}") for t in (50, 10, 11, 30, *range(60, 200, 10))
    ]
    merged = agent.merge_sources(many)
    assert len(merged) == agent.MAX_SOURCES
    starts = [s.start for s in merged]
    assert starts == sorted(starts) and 11.0 not in starts  # 11 is the same moment as 10
    assert [s.ref for s in merged] == list(range(1, agent.MAX_SOURCES + 1))


def test_window_builds_a_timestamped_fragment() -> None:
    segments = [Segment(0, 5, "a"), Segment(5, 10, "b"), Segment(60, 65, "c")]
    source = agent._window(segments, 3, 20)
    assert source is not None
    assert (source.start, source.end) == (0, 10)
    assert source.text == "[00:00] a\n[00:05] b"
    assert agent._window(segments, 20, 50) is None


async def test_fake_llm_policy_picks_one_tool_from_the_question() -> None:
    llm = FakeLLM()

    async def first_call(question: str) -> ToolCall:
        reply = await llm.agent_step("", [AgentMessage("user", question)], agent.TOOLS)
        return reply.tool_calls[0]

    assert (await first_call("Zrób mi quiz")).name == "generate_quiz"
    assert await first_call("Co jest w 1:05?") == ToolCall("get_segment", {"time": 65})
    search = await first_call("What is pgvector?")
    assert search.name == "search_transcripts" and search.args["query"] == "What is pgvector?"
    first = agent.initial_state("What is pgvector?", [])["messages"]
    reply = await llm.agent_step("", first, agent.TOOLS)
    assert reply.tool_calls[0].args["query"] == "What is pgvector?"  # the question alone
    done = await llm.agent_step(
        "", [AgentMessage("user", "q"), AgentMessage("tool", result={})], agent.TOOLS
    )
    assert done.tool_calls == []


def test_gemini_contents_keep_raw_model_parts_and_group_results() -> None:
    raw = [
        {"functionCall": {"name": "a", "args": {}, "id": "1"}, "thoughtSignature": "sig"},
        {"functionCall": {"name": "b", "args": {}, "id": "2"}},
    ]
    calls = [ToolCall("a", {}, "1"), ToolCall("b", {}, "2")]
    contents = agent_contents(
        [
            AgentMessage("user", "q"),
            AgentMessage("model", tool_calls=calls, raw=raw),
            AgentMessage("tool", tool_call=calls[0], result={"x": 1}),
            AgentMessage("tool", tool_call=calls[1], result={"y": 2}),
        ]
    )
    assert [c["role"] for c in contents] == ["user", "model", "user"]
    assert contents[1]["parts"] is raw  # thought signature sent back untouched
    responses = [p["functionResponse"] for p in contents[2]["parts"]]
    assert responses == [
        {"name": "a", "response": {"x": 1}, "id": "1"},
        {"name": "b", "response": {"y": 2}, "id": "2"},
    ]


@respx.mock
async def test_gemini_agent_step_declares_tools_and_parses_calls() -> None:
    payload = {
        "candidates": [
            {
                "content": {
                    "parts": [
                        {"text": "thinking…", "thought": True},
                        {"functionCall": {"name": "get_segment", "args": {"time": 40}}},
                    ]
                }
            }
        ]
    }
    route = respx.post(f"{API_BASE}/models/{MODEL}:generateContent").mock(
        return_value=httpx.Response(200, json=payload)
    )
    async with httpx.AsyncClient() as http:
        client = GeminiClient(http, api_key="k", model=MODEL)
        reply = await client.agent_step("sys", [AgentMessage("user", "q")], agent.TOOLS)
    assert reply.tool_calls == [ToolCall("get_segment", {"time": 40}, None)]
    assert reply.text == ""  # thought parts are not answer text
    assert reply.raw == payload["candidates"][0]["content"]["parts"]
    body = json.loads(route.calls[0].request.content)
    declared = [f["name"] for f in body["tools"][0]["functionDeclarations"]]
    assert declared == ["search_transcripts", "get_segment", "generate_quiz"]
    assert body["toolConfig"]["functionCallingConfig"]["mode"] == "AUTO"
