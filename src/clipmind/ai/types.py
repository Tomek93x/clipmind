"""Data passed between the AI providers and the rest of the app."""

from dataclasses import dataclass, field
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator


@dataclass(frozen=True)
class Segment:
    start: float
    end: float
    text: str

    def as_dict(self) -> dict[str, float | str]:
        return {"start": round(self.start, 2), "end": round(self.end, 2), "text": self.text}


@dataclass(frozen=True)
class TranscriptResult:
    segments: list[Segment]
    language: str | None
    provider: str


@dataclass(frozen=True)
class Chunk:
    idx: int
    start: float
    end: float
    text: str


class Chapter(BaseModel):
    start: float = Field(ge=0)
    title: str = Field(min_length=1, max_length=120)


class KeyMoment(BaseModel):
    time: float = Field(ge=0)
    title: str = Field(min_length=1, max_length=120)
    description: str = Field(default="", max_length=400)


class QuizQuestion(BaseModel):
    question: str = Field(min_length=3, max_length=300)
    options: list[str] = Field(min_length=2, max_length=5)
    answer_index: int = Field(ge=0)
    explanation: str = Field(default="", max_length=500)
    time: float | None = Field(default=None, ge=0)

    @field_validator("answer_index")
    @classmethod
    def _in_range(cls, value: int, info: object) -> int:
        data = getattr(info, "data", {})
        options = data.get("options") or []
        if options and value >= len(options):
            raise ValueError("answer_index outside options")
        return value


class Analysis(BaseModel):
    summary: str = Field(min_length=1, max_length=2000)
    chapters: list[Chapter] = Field(default_factory=list, max_length=30)
    tags: list[str] = Field(default_factory=list, max_length=12)
    key_moments: list[KeyMoment] = Field(default_factory=list, max_length=10)
    quiz: list[QuizQuestion] = Field(default_factory=list, max_length=8)
    language: str | None = None

    def normalized(self, duration: float) -> "Analysis":
        """Clamp times to the film, sort chapters, start the first one at 0, tidy tags."""

        def clamp(t: float) -> float:
            return round(max(0.0, min(t, max(0.0, duration - 0.5))), 1)

        chapters: list[Chapter] = []
        for chapter in sorted(self.chapters, key=lambda c: c.start):
            start = clamp(chapter.start)
            if chapters and start - chapters[-1].start < 5:  # drop near-duplicates
                continue
            chapters.append(Chapter(start=start, title=chapter.title.strip()))
        if chapters:
            chapters[0] = Chapter(start=0, title=chapters[0].title)
        tags: list[str] = []
        for tag in self.tags:
            clean = tag.strip().lstrip("#").lower()[:60]
            if clean and clean not in tags:
                tags.append(clean)
        return self.model_copy(
            update={
                "chapters": chapters,
                "tags": tags,
                "key_moments": [
                    m.model_copy(update={"time": clamp(m.time)})
                    for m in sorted(self.key_moments, key=lambda m: m.time)
                ],
                "quiz": [
                    q.model_copy(update={"time": clamp(q.time) if q.time is not None else None})
                    for q in self.quiz
                ],
            }
        )


@dataclass(frozen=True)
class Source:
    """A retrieved transcript fragment the chat answer may cite."""

    ref: int
    start: float
    end: float
    text: str
    video_id: str | None = None


# --- agent mode (tool calling) -------------------------------------------------------------


@dataclass(frozen=True)
class ToolSpec:
    """A tool the agent may call; ``parameters`` is a JSON schema (the subset Gemini accepts)."""

    name: str
    description: str
    parameters: dict[str, Any]


@dataclass(frozen=True)
class ToolCall:
    name: str
    args: dict[str, Any]
    call_id: str | None = None  # the provider's id, echoed back with the result when present


@dataclass
class AgentMessage:
    """One turn of the agent conversation, independent of the provider.

    ``raw`` keeps the provider's own representation of a model turn (Gemini parts with thought
    signatures), which must be sent back unchanged on the next step.
    """

    role: Literal["user", "model", "tool"]
    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    tool_call: ToolCall | None = None  # role == "tool": the call this result answers
    result: dict[str, Any] | None = None
    raw: Any = None


@dataclass(frozen=True)
class AgentReply:
    text: str
    tool_calls: list[ToolCall]
    raw: Any = None
