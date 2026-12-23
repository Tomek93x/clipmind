"""Test questions: which video and which moments of it answer each one."""

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Question:
    id: str
    video: str  # sample slug of the demo video
    lang: str
    ranges: tuple[tuple[float, float], ...]  # seconds where the answer is said
    question: str
    answer: str = ""

    def covers(self, video: str, start: float, end: float) -> bool:
        """A chunk is relevant when it comes from the video and overlaps an answer range."""
        return video == self.video and any(start < hi and end > lo for lo, hi in self.ranges)


def load_questions(path: Path) -> list[Question]:
    data = json.loads(path.read_text(encoding="utf-8"))
    questions = [
        Question(
            id=str(q["id"]),
            video=str(q["video"]),
            lang=str(q.get("lang", "en")),
            ranges=tuple((float(lo), float(hi)) for lo, hi in q["ranges"]),
            question=str(q["question"]),
            answer=str(q.get("answer", "")),
        )
        for q in data["questions"]
    ]
    ids = [q.id for q in questions]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate question ids")
    for q in questions:
        if not q.ranges or any(lo >= hi for lo, hi in q.ranges):
            raise ValueError(f"{q.id}: empty or inverted answer range")
    return questions
