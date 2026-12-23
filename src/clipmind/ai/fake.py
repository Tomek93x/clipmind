"""Deterministic offline providers: tests, and the demo without a Gemini key.

* ``FakeTranscriber`` – a canned technical monologue spread over the film's duration;
* ``FakeEmbedder`` – the hashing trick on word stems: lexical, but similar texts get similar
  vectors, so search and RAG behave sensibly without a model;
* ``FakeLLM`` – an extractive "analysis" (chapters at the quarters, frequent words as tags), a
  chat answer stitched from the retrieved fragments, streamed word by word, and a rule-based
  agent policy (one tool picked from the question, then done).
"""

import asyncio
import hashlib
import math
import re
from collections import Counter
from collections.abc import AsyncIterator, Sequence
from pathlib import Path

from clipmind.ai.prompts import ChatRequest
from clipmind.ai.types import (
    AgentMessage,
    AgentReply,
    Analysis,
    Chapter,
    KeyMoment,
    QuizQuestion,
    Segment,
    ToolCall,
    ToolSpec,
    TranscriptResult,
)
from clipmind.media import Progress, format_ts

SCRIPT = [
    "Welcome to this short talk about building reliable video pipelines.",
    "First we upload the file in parts, so a broken connection does not mean starting over.",
    "Then ffmpeg transcodes the source into several HLS renditions.",
    "Adaptive streaming lets the player switch quality when the network gets slower.",
    "In parallel we extract the audio track and send it to a speech recognition model.",
    "The transcript comes back with timestamps for every sentence.",
    "We split the transcript into overlapping chunks and compute embeddings.",
    "Embeddings are stored in PostgreSQL with the pgvector extension.",
    "Semantic search finds the exact moment where a topic is discussed.",
    "The chat answers questions and cites timestamps as its sources.",
    "Every step runs as a separate background job that can be retried.",
    "Thank you for watching, and see you in the next video.",
]
_WORD = re.compile(r"\w+", re.UNICODE)
_TIME = re.compile(r"\b(?:(\d{1,2}):)?(\d{1,2}):(\d{2})\b")
_QUIZ = re.compile(r"quiz|test wiedzy|pytania kontrolne|sprawdź mnie|quiz me", re.IGNORECASE)
_STOP = (
    "the and that this with from into when then they them their there what which every "
    "about your have will would could should does were been than also just more most very "
    "oraz jest się które który która przez dla nie tak jak czy ale albo to na w z"
)
STOPWORDS = set(_STOP.split())


class FakeTranscriber:
    name = "fake"

    async def transcribe(
        self, audio: Path, duration: float, progress: Progress | None = None
    ) -> TranscriptResult:
        step = 5.0
        segments: list[Segment] = []
        t = 0.0
        i = 0
        while t < max(duration - 0.5, 0.5):
            end = min(t + step - 0.2, duration)
            segments.append(Segment(round(t, 2), round(end, 2), SCRIPT[i % len(SCRIPT)]))
            t += step
            i += 1
        if progress is not None:
            await progress(1.0, None)
        return TranscriptResult(segments=segments, language="en", provider=self.name)


def _stem(word: str) -> str:
    return word.lower()[:6]


def tokens(text: str) -> list[str]:
    return [_stem(w) for w in _WORD.findall(text) if len(w) > 2 and w.lower() not in STOPWORDS]


class FakeEmbedder:
    name = "fake"

    def __init__(self, dim: int = 768) -> None:
        self.dim = dim

    def _vector(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        for token in tokens(text):
            digest = hashlib.blake2b(token.encode(), digest_size=8).digest()
            index = int.from_bytes(digest[:4], "little") % self.dim
            vec[index] += 1.0 if digest[4] & 1 else -1.0
        norm = math.sqrt(sum(v * v for v in vec))
        if norm == 0:
            vec[0] = 1.0
            return vec
        return [v / norm for v in vec]

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._vector(t) for t in texts]

    async def embed_query(self, text: str) -> list[float]:
        return self._vector(text)


class FakeLLM:
    name = "fake"

    def __init__(self, delay: float = 0.015) -> None:
        self.delay = delay

    async def analyze(self, title: str, duration: float, segments: Sequence[Segment]) -> Analysis:
        if not segments:
            return Analysis(summary="Film nie zawiera mowy.", language=None)

        def at(t: float) -> Segment:
            return min(segments, key=lambda s: abs(s.start - t))

        def short(text: str, words: int = 6) -> str:
            parts = text.rstrip(".").split()
            return " ".join(parts[:words]) + ("…" if len(parts) > words else "")

        quarters = [at(duration * k / 4) for k in range(4)]
        counts = Counter(
            w.lower()
            for s in segments
            for w in _WORD.findall(s.text)
            if len(w) > 4 and w.lower() not in STOPWORDS
        )
        moments = [at(duration * k / 3 + 1) for k in range(3)]
        quiz = []
        for k, seg in enumerate(moments):
            others = [s.text for s in segments if s.text != seg.text][:3]
            options = [seg.text, *others][:4]
            rotation = k % len(options)
            options = options[rotation:] + options[:rotation]
            quiz.append(
                QuizQuestion(
                    question=f"Co pada w filmie około {format_ts(seg.start)}?",
                    options=options,
                    answer_index=options.index(seg.text),
                    explanation="Odpowiedź pochodzi bezpośrednio z transkrypcji.",
                    time=seg.start,
                )
            )
        return Analysis(
            summary=" ".join(s.text for s in segments[:3])[:600],
            chapters=[Chapter(start=s.start, title=short(s.text)) for s in quarters],
            tags=[w for w, _ in counts.most_common(5)],
            key_moments=[
                KeyMoment(time=s.start, title=short(s.text, 5), description=s.text) for s in moments
            ],
            quiz=quiz,
            language="en",
        )

    async def chat_stream(self, request: ChatRequest) -> AsyncIterator[str]:
        if not request.sources:
            answer = "Nie znalazłem w transkrypcji fragmentu, który odpowiada na to pytanie."
        else:
            parts = ["Na podstawie transkrypcji:"]
            for source in request.sources[:2]:
                sentence = source.text.split(". ")[0].strip().rstrip(".")
                parts.append(f"{sentence} [{format_ts(source.start)}].")
            answer = " ".join(parts)
        if request.notes:
            answer += " " + request.notes[0].splitlines()[0]
        for word in answer.split(" "):
            await asyncio.sleep(self.delay)
            yield word + " "

    async def agent_step(
        self, system: str, messages: Sequence[AgentMessage], tools: Sequence[ToolSpec]
    ) -> AgentReply:
        """One tool for the first step, chosen from the question; then done.

        A quiz request calls ``generate_quiz``, a timestamp in the question ``get_segment``,
        anything else ``search_transcripts`` with the question as the query.
        """
        if any(m.role == "tool" for m in messages):
            return AgentReply(text="GOTOWE", tool_calls=[])
        question = next((m.text for m in reversed(messages) if m.role == "user"), "")
        available = {t.name for t in tools}
        time = _TIME.search(question)
        if _QUIZ.search(question) and "generate_quiz" in available:
            call = ToolCall("generate_quiz", {})
        elif time and "get_segment" in available:
            hours, minutes, seconds = time.groups()
            at = int(hours or 0) * 3600 + int(minutes) * 60 + int(seconds)
            call = ToolCall("get_segment", {"time": at})
        elif "search_transcripts" in available:
            call = ToolCall("search_transcripts", {"query": question})
        else:
            return AgentReply(text="GOTOWE", tool_calls=[])
        return AgentReply(text="", tool_calls=[call])
