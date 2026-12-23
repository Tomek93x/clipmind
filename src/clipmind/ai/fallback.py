"""Chat answers that need no language model.

* ``NOT_IN_VIDEO`` – nothing in the transcript is close enough to the question;
* ``extractive_answer`` – without a model (the ``fake`` provider, or the model failed before
  answering): a short lead and the closest fragments as a list, each line starting with its
  ``[mm:ss]`` marker so the UI turns it into a link; tool results (a quiz) as they are.
"""

import re

from clipmind.ai.prompts import ChatRequest
from clipmind.media import format_ts

NOT_IN_VIDEO = (
    "W tym filmie nie ma o tym mowy – w transkrypcji nie znalazłem fragmentów, "
    "które pasują do pytania."
)
LEAD_NO_MODEL = (
    "Model językowy nie jest skonfigurowany, więc zamiast odpowiedzi pokazuję fragmenty "
    "transkrypcji najbliższe pytaniu:"
)
LEAD_MODEL_FAILED = (
    "Model nie odpowiedział, więc zamiast odpowiedzi pokazuję fragmenty transkrypcji "
    "najbliższe pytaniu:"
)
MAX_ITEMS = 4
EXCERPT_CHARS = 180

_MARKER = re.compile(r"\[(?:\d{1,2}:)?\d{1,2}:\d{2}\]")
_SPACE = re.compile(r"\s+")


def excerpt(text: str, limit: int = EXCERPT_CHARS) -> str:
    """The start of a fragment: no timestamps of its own, cut at a sentence or a word."""
    clean = _SPACE.sub(" ", _MARKER.sub("", text)).strip()
    if len(clean) <= limit:
        return clean
    head = clean[:limit]
    sentence = head.rfind(". ")
    if sentence >= limit // 2:
        return head[: sentence + 1]
    return head.rsplit(" ", 1)[0].rstrip(",;:–-") + "…"


def extractive_answer(request: ChatRequest, lead: str = LEAD_NO_MODEL) -> str:
    if request.notes:
        return "\n\n".join(note.strip() for note in request.notes)
    if not request.sources:
        return NOT_IN_VIDEO
    items = [f"• [{format_ts(s.start)}] {excerpt(s.text)}" for s in request.sources[:MAX_ITEMS]]
    return "\n".join([lead, *items])
