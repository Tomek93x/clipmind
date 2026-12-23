"""Answers without a language model: the "not in this video" reply and the fragment list."""

from clipmind.ai import fallback
from clipmind.ai.prompts import ChatRequest
from clipmind.ai.types import Source


def test_excerpt_drops_inline_timestamps_and_cuts_cleanly() -> None:
    text = "[00:40] HLS renditions are made.\n[00:45] The player   switches quality."
    assert fallback.excerpt(text) == "HLS renditions are made. The player switches quality."
    long = "word " * 80
    cut = fallback.excerpt(long, limit=50)
    assert cut.endswith("…") and len(cut) <= 51 and "  " not in cut
    sentences = "First sentence is here and long enough. " + "x" * 200
    assert fallback.excerpt(sentences, limit=60) == "First sentence is here and long enough."


def test_extractive_answer_is_a_lead_and_a_list_with_leading_markers() -> None:
    sources = [
        Source(i + 1, 65.0 + 30 * i, 90.0 + 30 * i, f"[01:05] Point {i}. More.") for i in range(6)
    ]
    answer = fallback.extractive_answer(ChatRequest("q", sources))
    lines = answer.split("\n")
    assert lines[0] == fallback.LEAD_NO_MODEL
    assert len(lines) == 1 + fallback.MAX_ITEMS
    assert lines[1] == "• [01:05] Point 0. More."
    assert lines[2].startswith("• [01:35] Point 1")
    assert all(line.count("[") == 1 for line in lines[1:])  # one marker per item, in front
    failed = fallback.extractive_answer(ChatRequest("q", sources), fallback.LEAD_MODEL_FAILED)
    assert failed.startswith(fallback.LEAD_MODEL_FAILED)


def test_extractive_answer_without_sources_or_with_notes() -> None:
    assert fallback.extractive_answer(ChatRequest("q", [])) == fallback.NOT_IN_VIDEO
    note = "Quiz – 1 pytanie:\n1. Q? [00:10]\n   a) A\n\nOdpowiedzi:\n1. a) A"
    request = ChatRequest("q", [Source(1, 5, 30, "text")], notes=[note])
    assert fallback.extractive_answer(request) == note  # the whole tool result, not a line
