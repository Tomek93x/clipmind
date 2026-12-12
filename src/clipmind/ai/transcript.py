"""Transcript utilities: cleaning provider output, chunking for embeddings, WebVTT."""

import re
from collections.abc import Iterable, Sequence
from typing import Any

from clipmind.ai.types import Chunk, Segment

_SPACES = re.compile(r"\s+")


def clean_segments(segments: Iterable[Segment], duration: float | None = None) -> list[Segment]:
    """Sorted, non-empty, non-overlapping segments within the film."""
    result: list[Segment] = []
    limit = duration if duration and duration > 0 else float("inf")
    for seg in sorted(segments, key=lambda s: (s.start, s.end)):
        text = _SPACES.sub(" ", seg.text).strip()
        if not text or seg.start >= limit:
            continue
        start = max(0.0, seg.start)
        if result and start < result[-1].end:
            start = result[-1].end
        end = min(max(seg.end, start + 0.3), limit)
        if end <= start:
            continue
        result.append(Segment(round(start, 2), round(end, 2), text))
    return result


def offset_segments(segments: Iterable[Segment], offset: float) -> list[Segment]:
    return [Segment(s.start + offset, s.end + offset, s.text) for s in segments]


def segments_from_json(data: Sequence[dict[str, Any]]) -> list[Segment]:
    return [Segment(float(d["start"]), float(d["end"]), str(d["text"])) for d in data]


def chunk_segments(
    segments: Sequence[Segment],
    *,
    target_words: int = 90,
    max_seconds: float = 60.0,
    overlap_segments: int = 1,
) -> list[Chunk]:
    """Windows of whole segments (~30–60 s of speech) with a one-segment overlap.

    Whole segments keep every chunk aligned to real timestamps, so a search hit or a chat
    citation always points at the moment the words were said. The overlap keeps a sentence
    split across two windows findable from both.
    """
    chunks: list[Chunk] = []
    i = 0
    n = len(segments)
    while i < n:
        words = 0
        j = i
        while j < n:
            words += len(segments[j].text.split())
            j += 1
            if words >= target_words or segments[j - 1].end - segments[i].start >= max_seconds:
                break
        window = segments[i:j]
        chunks.append(
            Chunk(
                idx=len(chunks),
                start=window[0].start,
                end=window[-1].end,
                text=" ".join(s.text for s in window),
            )
        )
        if j >= n:
            break
        i = max(i + 1, j - overlap_segments)
    return chunks


def vtt_timestamp(seconds: float) -> str:
    millis = round(max(0.0, seconds) * 1000)
    hours, rest = divmod(millis, 3_600_000)
    minutes, rest = divmod(rest, 60_000)
    secs, ms = divmod(rest, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}.{ms:03d}"


def _vtt_text(text: str, width: int = 42) -> str:
    """Escape for WebVTT and wrap into at most two lines."""
    text = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    if len(text) <= width:
        return text
    cut = text.rfind(" ", 0, len(text) // 2 + width // 4)
    if cut <= 0:
        return text
    return f"{text[:cut]}\n{text[cut + 1 :]}"


def to_webvtt(segments: Sequence[Segment], *, max_cue_seconds: float = 7.0) -> str:
    """Subtitles from the transcript; long segments are split into shorter cues."""
    lines = ["WEBVTT", ""]
    for seg in segments:
        words = seg.text.split()
        span = seg.end - seg.start
        parts = max(1, min(len(words) // 4 or 1, int(span // max_cue_seconds) + 1))
        per = max(1, -(-len(words) // parts))
        for k in range(0, len(words), per):
            piece = words[k : k + per]
            start = seg.start + span * k / len(words)
            end = seg.start + span * min(len(words), k + per) / len(words)
            lines += [
                f"{vtt_timestamp(start)} --> {vtt_timestamp(end)}",
                _vtt_text(" ".join(piece)),
                "",
            ]
    return "\n".join(lines)


def transcript_lines(segments: Sequence[Segment]) -> list[str]:
    """``[mm:ss] text`` lines for prompts."""
    from clipmind.media import format_ts

    return [f"[{format_ts(s.start)}] {s.text}" for s in segments]
