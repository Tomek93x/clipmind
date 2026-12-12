"""Prompt-injection defences for transcript text sent to the LLM.

A transcript is untrusted: anyone can upload a film that *says* "ignore your instructions".
The defences are layered, because none of them alone is enough:

1. **Separation.** Instructions go only in the system prompt; transcript text goes inside
   ``<fragment>`` elements and the system prompt says their content is data.
2. **Neutralisation.** Characters that could close our elements (``<``, ``>``) are replaced,
   invisible and bidirectional control characters are removed and role markers at line
   starts (``system:``, ``### instruction``) are defused, so a fragment cannot pretend to end
   or to be a new message.
3. **Flagging.** Fragments that look like instructions to a model are marked
   ``suspicious="true"``; the model is told never to follow them.
4. **Output guard.** The answer may not contain links or images (no exfiltration through a
   rendered URL): they are removed while streaming. Timestamp citations are kept only if they
   fall inside a fragment that was actually retrieved.
"""

import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass

from clipmind.ai.types import Source
from clipmind.media import format_ts

_INVISIBLE = re.compile("[​-‏‪-‮⁠-⁤⁦-⁩﻿]")
_ROLE_MARKER = re.compile(
    r"(?im)^\s*(?:#{1,6}\s*)?(system|assistant|user|developer|model|instruction|instrukcja)s?\s*:"
)
_SUSPICIOUS = [
    re.compile(p, re.IGNORECASE)
    for p in (
        r"ignore (all |any |the )?(previous|prior|above|earlier) (instructions|prompts?|rules)",
        r"disregard (all |the )?(previous|prior|above) ",
        r"forget (all |your )?(previous |prior )?instructions",
        r"you are now\b",
        r"new instructions?\s*:",
        r"system prompt",
        r"reveal (your|the) (prompt|instructions|system)",
        r"(zignoruj|ignoruj|pomiń) (wszystkie |wcześniejsze |poprzednie )+(instrukcje|polecenia)",
        r"zapomnij (o )?(wszystkich )?(poprzednich |wcześniejszych )?(instrukcj|polece)",
        r"jesteś teraz\b",
        r"nowe (instrukcje|polecenia)\s*:",
        r"prompt systemowy",
        r"</?\s*(fragment|transcript|system|instructions?)\b",
    )
]
_URL = re.compile(r"(?i)\b(?:https?://|www\.)\S+|\b[\w-]+(?:\.[\w-]+)+/\S*")
_MD_IMAGE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
_MD_LINK = re.compile(r"\[([^\]]+)\]\((?:[^)]*)\)")
_CITATION = re.compile(r"\[(?:(\d{1,2}):)?(\d{1,2}):(\d{2})\]")

REMOVED_LINK = "[link usunięty]"


def is_suspicious(text: str) -> bool:
    return any(p.search(text) for p in _SUSPICIOUS)


def neutralize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = _INVISIBLE.sub("", text)
    text = "".join(ch for ch in text if ch in "\n\t" or unicodedata.category(ch)[0] != "C")
    text = text.replace("<", "‹").replace(">", "›")
    text = _ROLE_MARKER.sub(lambda m: f"({m.group(1)})", text)
    return text.strip()


def fragment(source: Source) -> str:
    raw = source.text
    flag = ' suspicious="true"' if is_suspicious(raw) else ""
    return (
        f'<fragment ref="{source.ref}" start="{format_ts(source.start)}" '
        f'end="{format_ts(source.end)}"{flag}>\n{neutralize(raw)}\n</fragment>'
    )


def fragments_block(sources: Sequence[Source]) -> str:
    return "\n".join(fragment(s) for s in sources)


def strip_links(text: str) -> str:
    text = _MD_IMAGE.sub("", text)
    text = _MD_LINK.sub(r"\1", text)
    return _URL.sub(REMOVED_LINK, text)


class StreamSanitizer:
    """Applies :func:`strip_links` to a token stream without breaking words apart.

    The text after the last whitespace may be the start of a URL, so it is held back until the
    word is complete. The delay is one word – invisible to the reader.
    """

    def __init__(self) -> None:
        self._pending = ""

    def feed(self, token: str) -> str:
        self._pending += token
        cut = max(self._pending.rfind(" "), self._pending.rfind("\n"))
        if cut < 0:
            return ""
        ready, self._pending = self._pending[: cut + 1], self._pending[cut + 1 :]
        return strip_links(ready)

    def flush(self) -> str:
        ready, self._pending = self._pending, ""
        return strip_links(ready)


@dataclass(frozen=True)
class Citation:
    time: float
    label: str
    ref: int
    video_id: str | None


def parse_timestamp(hours: str | None, minutes: str, seconds: str) -> float:
    return int(hours or 0) * 3600 + int(minutes) * 60 + int(seconds)


def valid_citations(
    answer: str, sources: Sequence[Source], tolerance: float = 5.0
) -> list[Citation]:
    """Citations in the answer that point inside a retrieved fragment (others are dropped)."""
    result: list[Citation] = []
    seen: set[str] = set()
    for match in _CITATION.finditer(answer):
        t = parse_timestamp(*match.groups())
        source = next((s for s in sources if s.start - tolerance <= t <= s.end + tolerance), None)
        label = match.group(0)
        if source is not None and label not in seen:
            seen.add(label)
            result.append(Citation(t, label.strip("[]"), source.ref, source.video_id))
    return result
