"""Agent mode of the chat: a LangGraph state graph with tool calling.

The graph::

    START ─► plan ──(tool calls, within the step limit and the deadline)──► tools ─┐
               ▲                                                                   │
               └───────────────────────────────────────────────────────────────────┘
             plan ──(no calls / limit / timeout / model error)──► respond ─► END

* ``plan`` asks the model for one tool-calling step (``LLM.agent_step``);
* ``tools`` runs the calls (``search_transcripts``, ``get_segment``, ``generate_quiz``), keeps
  what they found as citable sources and reports each call to the UI;
* ``respond`` streams the answer with the same prompt, link stripping and citation check as
  the plain RAG chat, over the material the tools collected.

Nodes report to the caller through LangGraph's custom stream (``tool`` / ``sources`` /
``token`` / ``error``), which :func:`agent_events` turns into the chat's server-sent events,
followed by ``done`` exactly like the plain chat.
"""

import asyncio
import json
import logging
import operator
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from typing import Annotated, Any, Literal, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.runtime import Runtime
from sqlalchemy.ext.asyncio import AsyncSession

from clipmind.ai import safety
from clipmind.ai.prompts import AGENT_SYSTEM, QUESTION_LABEL, ChatRequest, ChatTurn
from clipmind.ai.providers import LLM, Embedder
from clipmind.ai.transcript import segments_from_json
from clipmind.ai.types import AgentMessage, Segment, Source, ToolCall, ToolSpec
from clipmind.media import format_ts
from clipmind.models import Transcript, Video
from clipmind.services import search as search_service
from clipmind.services.chat import MAX_QUESTION, answer_tokens, sources_payload, sse

log = logging.getLogger(__name__)

MAX_SOURCES = 8
SEGMENT_BEFORE = 10.0
SEGMENT_AFTER = 40.0

TOOLS: list[ToolSpec] = [
    ToolSpec(
        name="search_transcripts",
        description=(
            "Wyszukiwanie semantyczne w transkrypcji filmu. Zwraca najlepiej pasujące "
            "fragmenty z czasem początku i końca (w sekundach)."
        ),
        parameters={
            "type": "OBJECT",
            "properties": {
                "query": {"type": "STRING", "description": "Czego szukać, własnymi słowami."},
                "k": {"type": "INTEGER", "description": "Liczba fragmentów (1–6), domyślnie 4."},
            },
            "required": ["query"],
        },
    ),
    ToolSpec(
        name="get_segment",
        description=(
            "Dokładny fragment transkrypcji wokół podanego momentu filmu: od 10 s przed do "
            "40 s po nim."
        ),
        parameters={
            "type": "OBJECT",
            "properties": {
                "time": {"type": "NUMBER", "description": "Moment w sekundach od początku."},
            },
            "required": ["time"],
        },
    ),
    ToolSpec(
        name="generate_quiz",
        description=(
            "Pytania kontrolne z odpowiedziami do filmu albo do przedziału czasu (start, end "
            "w sekundach). Używaj tylko na prośbę o quiz lub test wiedzy."
        ),
        parameters={
            "type": "OBJECT",
            "properties": {
                "start": {"type": "NUMBER", "description": "Początek przedziału w sekundach."},
                "end": {"type": "NUMBER", "description": "Koniec przedziału w sekundach."},
            },
        },
    ),
]


# --- what the tools work on ------------------------------------------------------------------


SessionFactory = Callable[[], AsyncSession]


@dataclass
class AgentContext:
    """Everything a run needs; built per request, read by the nodes through ``Runtime``.

    Tools open their own short database sessions (``sessions``): the request's session is
    already closed while the event stream is being sent.
    """

    llm: LLM
    embedder: Embedder
    sessions: SessionFactory
    video_id: uuid.UUID
    question: str
    history: list[ChatTurn] = field(default_factory=list)
    max_steps: int = 4
    search_mode: search_service.SearchMode = search_service.SearchMode.VECTOR
    min_similarity: float | None = None  # relevance gate of the searches (see retrieve_chunks)
    deadline: float = 0.0  # time.monotonic() after which no more tools are called


class AgentState(TypedDict):
    messages: Annotated[list[AgentMessage], operator.add]
    sources: Annotated[list[Source], operator.add]
    notes: Annotated[list[str], operator.add]
    steps: int
    stop_reason: str


Writer = Callable[[Any], None]


async def _transcript(ctx: AgentContext) -> tuple[Video | None, list[Segment]]:
    async with ctx.sessions() as session:
        video = await session.get(Video, ctx.video_id)
        transcript = await session.get(Transcript, ctx.video_id)
    segments = segments_from_json(transcript.segments) if transcript else []
    return video, segments


def _window(segments: Sequence[Segment], start: float, end: float) -> Source | None:
    picked = [s for s in segments if s.end > start and s.start < end]
    if not picked:
        return None
    text = "\n".join(f"[{format_ts(s.start)}] {s.text}" for s in picked)
    return Source(ref=0, start=picked[0].start, end=picked[-1].end, text=text)


def _source_json(source: Source) -> dict[str, Any]:
    return {
        "start": round(source.start, 1),
        "end": round(source.end, 1),
        "label": format_ts(source.start),
        "text": safety.neutralize(source.text)[:1500],
    }


async def tool_search_transcripts(
    ctx: AgentContext, args: dict[str, Any]
) -> tuple[dict[str, Any], list[Source], list[str]]:
    query = str(args.get("query") or ctx.question).strip()[:500]
    k = max(1, min(_int(args.get("k"), 4), 6))
    async with ctx.sessions() as session:
        found = await search_service.retrieve_sources(
            session,
            ctx.embedder,
            query,
            ctx.video_id,
            k=k,
            mode=ctx.search_mode,
            min_similarity=ctx.min_similarity,
        )
    return {"fragments": [_source_json(s) for s in found]}, found, []


async def tool_get_segment(
    ctx: AgentContext, args: dict[str, Any]
) -> tuple[dict[str, Any], list[Source], list[str]]:
    at = max(0.0, _float(args.get("time"), 0.0))
    _, segments = await _transcript(ctx)
    source = _window(segments, at - SEGMENT_BEFORE, at + SEGMENT_AFTER)
    if source is None:
        return {"error": f"Brak transkrypcji w okolicy {format_ts(at)}."}, [], []
    return {"fragment": _source_json(source)}, [source], []


async def tool_generate_quiz(
    ctx: AgentContext, args: dict[str, Any]
) -> tuple[dict[str, Any], list[Source], list[str]]:
    """The quiz from the video's analysis; for a range, its questions or a fresh one.

    A fresh quiz for a range goes through the same ``LLM.analyze`` as the pipeline step, so
    the validation of answers is shared.
    """
    video, segments = await _transcript(ctx)
    if video is None:
        return {"error": "Film nie istnieje."}, [], []
    duration = float(video.duration_s or (segments[-1].end if segments else 0.0))
    start = max(0.0, _float(args.get("start"), 0.0))
    end = min(duration, _float(args.get("end"), duration))
    stored = (video.analysis or {}).get("quiz") or []
    whole = start <= 1 and end >= duration - 1
    questions = [
        q
        for q in stored
        if isinstance(q, dict)
        and (whole or (q.get("time") is not None and start <= float(q["time"]) <= end))
    ]
    if len(questions) < 2 and not whole:
        part = [s for s in segments if s.end > start and s.start < end]
        if part:
            analysis = await ctx.llm.analyze(video.title, duration, part)
            questions = [q.model_dump() for q in analysis.quiz]
    questions = questions[:5]
    sources = [
        src
        for q in questions
        if q.get("time") is not None
        and (src := _window(segments, float(q["time"]) - 5, float(q["time"]) + 20)) is not None
    ]
    quiz = [
        {
            "question": q.get("question"),
            "options": q.get("options"),
            "answer": _answer(q),
            "explanation": q.get("explanation", ""),
            "time": format_ts(float(q["time"])) if q.get("time") is not None else None,
        }
        for q in questions
    ]
    return {"quiz": quiz}, sources, [quiz_note(quiz)] if quiz else []


def quiz_note(quiz: Sequence[dict[str, Any]]) -> str:
    """The quiz as text: numbered questions with lettered options, the answers at the end.

    Readable as it is, so the answer without a model can show it whole; the model gets the
    same text as a note and may rephrase it.
    """
    lines = [f"Quiz – {len(quiz)} {_questions_word(len(quiz))}:"]
    answers: list[str] = []
    for number, q in enumerate(quiz, 1):
        when = f" [{q['time']}]" if q.get("time") else ""
        lines.append(f"{number}. {q.get('question') or ''}{when}")
        options = [str(o) for o in q.get("options") or []]
        lines.extend(f"   {chr(97 + i)}) {option}" for i, option in enumerate(options))
        if q.get("answer") in options:
            letter = chr(97 + options.index(q["answer"]))
            explanation = f" – {q['explanation']}" if q.get("explanation") else ""
            answers.append(f"{number}. {letter}) {q['answer']}{explanation}")
    if answers:
        lines += ["", "Odpowiedzi:", *answers]
    return "\n".join(lines)


def _questions_word(n: int) -> str:
    if n == 1:
        return "pytanie"
    return "pytania" if 2 <= n % 10 <= 4 and not 12 <= n % 100 <= 14 else "pytań"


ToolFn = Callable[
    [AgentContext, dict[str, Any]], Awaitable[tuple[dict[str, Any], list[Source], list[str]]]
]
TOOL_FUNCTIONS: dict[str, ToolFn] = {
    "search_transcripts": tool_search_transcripts,
    "get_segment": tool_get_segment,
    "generate_quiz": tool_generate_quiz,
}


def _answer(question: dict[str, Any]) -> str | None:
    options = question.get("options") or []
    index = _int(question.get("answer_index"), -1)
    return str(options[index]) if 0 <= index < len(options) else None


def _int(value: Any, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _float(value: Any, default: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def tool_label(call: ToolCall) -> str:
    """What the UI shows while a tool runs (Polish, short)."""
    match call.name:
        case "search_transcripts":
            return f"Szukam w transkrypcji: „{str(call.args.get('query', ''))[:80]}”"
        case "get_segment":
            return f"Czytam fragment od {format_ts(_float(call.args.get('time'), 0.0))}"
        case "generate_quiz":
            return "Przygotowuję quiz"
        case _:
            return f"Nieznane narzędzie: {call.name[:40]}"


# --- nodes -------------------------------------------------------------------------------


async def plan(state: AgentState, runtime: Runtime[AgentContext]) -> dict[str, Any]:
    ctx = runtime.context
    if state["steps"] >= ctx.max_steps:
        return {"stop_reason": "step_limit"}
    remaining = ctx.deadline - time.monotonic()
    if remaining <= 0:
        return {"stop_reason": "timeout"}
    try:
        reply = await asyncio.wait_for(
            ctx.llm.agent_step(AGENT_SYSTEM, state["messages"], TOOLS), timeout=remaining
        )
    except TimeoutError:
        return {"stop_reason": "timeout"}
    except Exception:
        log.exception("agent step failed")
        return {"stop_reason": "model_error"}
    message = AgentMessage(
        role="model", text=reply.text, tool_calls=reply.tool_calls, raw=reply.raw
    )
    return {
        "messages": [message],
        "steps": state["steps"] + 1,
        "stop_reason": "" if reply.tool_calls else "answered",
    }


def after_plan(state: AgentState) -> Literal["tools", "respond"]:
    return "respond" if state["stop_reason"] else "tools"


async def tools(state: AgentState, runtime: Runtime[AgentContext]) -> dict[str, Any]:
    ctx = runtime.context
    write = runtime.stream_writer
    calls = state["messages"][-1].tool_calls
    messages: list[AgentMessage] = []
    sources: list[Source] = []
    notes: list[str] = []
    for call in calls:
        write({"event": "tool", "data": {"name": call.name, "label": tool_label(call)}})
        fn = TOOL_FUNCTIONS.get(call.name)
        if fn is None:
            result: dict[str, Any] = {"error": f"Nie ma narzędzia {call.name}."}
        else:
            try:
                result, found, extra = await asyncio.wait_for(
                    fn(ctx, call.args), timeout=max(0.1, ctx.deadline - time.monotonic())
                )
                sources += found
                notes += extra
            except TimeoutError:
                result = {"error": "Przekroczono czas narzędzia."}
            except Exception:
                log.exception("agent tool failed", extra={"tool": call.name})
                result = {"error": "Narzędzie zgłosiło błąd."}
        messages.append(AgentMessage(role="tool", tool_call=call, result=result))
    return {"messages": messages, "sources": sources, "notes": notes}


def merge_sources(sources: Sequence[Source]) -> list[Source]:
    """Distinct fragments in film order, numbered for citation, at most ``MAX_SOURCES``."""
    distinct: list[Source] = []
    for source in sources:
        if any(abs(s.start - source.start) < 5 and abs(s.end - source.end) < 5 for s in distinct):
            continue
        distinct.append(source)
    distinct = distinct[:MAX_SOURCES]
    distinct.sort(key=lambda s: s.start)
    return [
        Source(ref=i + 1, start=s.start, end=s.end, text=s.text, video_id=s.video_id)
        for i, s in enumerate(distinct)
    ]


async def respond(state: AgentState, runtime: Runtime[AgentContext]) -> dict[str, Any]:
    ctx = runtime.context
    write = runtime.stream_writer
    collected = list(state["sources"])
    if not collected and not state["notes"]:
        # The model answered without tools (or failed): plain RAG retrieval of the question.
        async with ctx.sessions() as session:
            collected = await search_service.retrieve_sources(
                session,
                ctx.embedder,
                ctx.question,
                ctx.video_id,
                mode=ctx.search_mode,
                min_similarity=ctx.min_similarity,
            )
    sources = merge_sources(collected)
    write({"event": "sources", "data": sources_payload(sources)})
    request = ChatRequest(
        question=ctx.question, sources=sources, history=ctx.history, notes=state["notes"]
    )
    async for event in answer_tokens(ctx.llm, request, mode="agent"):
        write({"event": event["event"], "data": json.loads(event["data"])})
    return {}


def build_graph() -> CompiledStateGraph[AgentState, AgentContext, AgentState, AgentState]:
    graph = StateGraph(AgentState, context_schema=AgentContext)
    graph.add_node("plan", plan)
    graph.add_node("tools", tools)
    graph.add_node("respond", respond)
    graph.add_edge(START, "plan")
    graph.add_conditional_edges("plan", after_plan, ["tools", "respond"])
    graph.add_edge("tools", "plan")
    graph.add_edge("respond", END)
    return graph.compile()


GRAPH = build_graph()


def initial_state(question: str, history: Sequence[ChatTurn]) -> AgentState:
    context = "".join(
        f"{'Użytkownik' if t.role == 'user' else 'Asystent'}: {t.text}\n" for t in history
    )
    text = (f"Wcześniejsza rozmowa:\n{context}\n" if context else "") + (
        f"{QUESTION_LABEL} {question}"
    )
    return {
        "messages": [AgentMessage(role="user", text=text)],
        "sources": [],
        "notes": [],
        "steps": 0,
        "stop_reason": "",
    }


async def agent_events(
    ctx: AgentContext, *, budget_seconds: float = 30.0
) -> AsyncIterator[dict[str, str]]:
    """Run the graph and yield the chat's server-sent events.

    ``budget_seconds`` bounds tool calling (``ctx.deadline``); the answer then streams under
    the provider's own timeout, as in the plain chat. The recursion limit is a backstop for
    the step limit.
    """
    ctx.question = ctx.question[:MAX_QUESTION]
    ctx.deadline = time.monotonic() + budget_seconds
    finished = False
    try:
        async for item in GRAPH.astream(
            initial_state(ctx.question, ctx.history),
            context=ctx,
            stream_mode="custom",
            config={"recursion_limit": 2 * ctx.max_steps + 4},
        ):
            if not isinstance(item, dict) or "event" not in item:
                continue
            finished = finished or item["event"] in {"done", "error"}
            yield sse(str(item["event"]), item.get("data"))
    except Exception:
        log.exception("agent run failed")
        if not finished:
            yield sse("error", "Agent nie zdołał odpowiedzieć. Spróbuj trybu zwykłego czatu.")
