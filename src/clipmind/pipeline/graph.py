"""The processing graph and the pure rules that drive it (no I/O, unit-tested).

::

    probe ──► transcode                       (heavy queue: ffmpeg HLS, poster, sprite)
      └─────► audio ──► transcribe ──► analyze  (LLM: summary, chapters, tags, quiz)
                              └──────► embed    (pgvector chunks)

A step becomes ready when all its dependencies succeeded (or were skipped as not
applicable). When a step fails for good, everything downstream is skipped. The video is
watchable once ``transcode`` succeeds; AI steps may fail without hiding the film.
"""

from dataclasses import dataclass
from typing import Literal

from clipmind.models import StepStatus, VideoStatus

Queue = Literal["light", "heavy"]
QUEUE_NAMES: dict[Queue, str] = {"light": "clipmind:light", "heavy": "clipmind:heavy"}


@dataclass(frozen=True)
class StepDef:
    name: str
    deps: tuple[str, ...]
    queue: Queue
    label: str  # shown in the UI
    needs_audio: bool = False


STEPS: tuple[StepDef, ...] = (
    StepDef("probe", (), "light", "Analiza pliku"),
    StepDef("transcode", ("probe",), "heavy", "Transkodowanie HLS"),
    StepDef("audio", ("probe",), "light", "Ekstrakcja audio", needs_audio=True),
    StepDef("transcribe", ("audio",), "light", "Transkrypcja", needs_audio=True),
    StepDef("analyze", ("transcribe",), "light", "Analiza AI", needs_audio=True),
    StepDef("embed", ("transcribe",), "light", "Indeks wyszukiwania", needs_audio=True),
)
BY_NAME = {s.name: s for s in STEPS}

DONE_OK = {StepStatus.SUCCEEDED, StepStatus.SKIPPED}


def as_queue(value: str) -> Queue:
    if value not in QUEUE_NAMES:
        raise ValueError(f"unknown queue {value!r}")
    return value


def queue_for(step: str, transcription_provider: str) -> Queue:
    """Whisper on CPU is as heavy as ffmpeg: it goes to the one-at-a-time queue."""
    if step == "transcribe" and transcription_provider == "whisper":
        return "heavy"
    return BY_NAME[step].queue


def ready_steps(statuses: dict[str, StepStatus]) -> list[str]:
    """Pending steps whose dependencies all finished successfully (or were skipped).

    Apply :func:`blocked_steps` first: a step downstream of a failure must be skipped, not run.
    """
    return [
        s.name
        for s in STEPS
        if statuses.get(s.name) == StepStatus.PENDING
        and all(statuses.get(d) in DONE_OK for d in s.deps)
        and not _failed_upstream(s.name, statuses)
    ]


def _failed_upstream(step: str, statuses: dict[str, StepStatus]) -> bool:
    return any(
        statuses.get(d) == StepStatus.FAILED or _failed_upstream(d, statuses)
        for d in BY_NAME[step].deps
    )


def blocked_steps(statuses: dict[str, StepStatus]) -> list[str]:
    """Pending steps that can never run because something upstream failed."""
    return [
        s.name
        for s in STEPS
        if statuses.get(s.name) == StepStatus.PENDING and _failed_upstream(s.name, statuses)
    ]


def audio_steps() -> list[str]:
    return [s.name for s in STEPS if s.needs_audio]


def downstream(step: str) -> list[str]:
    """The step and everything that depends on it, in graph order (for a manual retry)."""
    result = {step}
    for s in STEPS:
        if any(d in result for d in s.deps):
            result.add(s.name)
    return [s.name for s in STEPS if s.name in result]


def video_status(statuses: dict[str, StepStatus]) -> VideoStatus:
    if statuses.get("probe") == StepStatus.FAILED or statuses.get("transcode") == StepStatus.FAILED:
        return VideoStatus.FAILED
    if all(statuses.get(s.name, StepStatus.PENDING).terminal for s in STEPS):
        return VideoStatus.READY
    return VideoStatus.PROCESSING


def backoff_seconds(attempt: int) -> int:
    """Delay before the next try: 5 s, 20 s, 80 s, … capped at 10 minutes."""
    return int(min(600, 5 * 4 ** max(0, attempt - 1)))
