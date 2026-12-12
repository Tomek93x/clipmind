import itertools

from clipmind.ai.transcript import (
    chunk_segments,
    clean_segments,
    offset_segments,
    to_webvtt,
    vtt_timestamp,
)
from clipmind.ai.types import Segment


def seg(start: float, end: float, words: int = 10, word: str = "w") -> Segment:
    return Segment(start, end, " ".join(f"{word}{i}" for i in range(words)))


def test_clean_segments_sorts_trims_and_removes_overlap() -> None:
    raw = [
        Segment(5, 9, "  second   part "),
        Segment(0, 6, "first"),
        Segment(8, 8, ""),  # empty
        Segment(-1, 0.1, "before start"),
        Segment(70, 75, "after the end"),
    ]
    cleaned = clean_segments(raw, duration=60)
    assert [s.text for s in cleaned] == ["before start", "first", "second part"]
    assert cleaned[0].start == 0
    assert cleaned[2].start == 6  # pushed past the previous segment's end
    assert all(a.end <= b.start for a, b in itertools.pairwise(cleaned))


def test_offset_segments() -> None:
    assert offset_segments([Segment(1, 2, "a")], 300) == [Segment(301, 302, "a")]


def test_chunks_follow_segment_boundaries_with_overlap() -> None:
    segments = [seg(i * 5, i * 5 + 5, words=30) for i in range(10)]  # 300 words, 50 s
    chunks = chunk_segments(segments, target_words=90, max_seconds=60)
    assert [c.idx for c in chunks] == list(range(len(chunks)))
    starts = {s.start for s in segments}
    assert all(c.start in starts for c in chunks)
    # 3 segments per chunk, one shared with the next chunk
    assert (chunks[0].start, chunks[0].end) == (0, 15)
    assert chunks[1].start == 10
    assert chunks[-1].end == 50
    covered = {s.start for c in chunks for s in segments if c.start <= s.start < c.end}
    assert covered == starts  # nothing lost


def test_chunks_are_cut_by_time_for_sparse_speech() -> None:
    segments = [seg(i * 30, i * 30 + 25, words=3) for i in range(6)]
    chunks = chunk_segments(segments, target_words=90, max_seconds=60)
    assert all(c.end - c.start <= 60 + 25 for c in chunks)
    assert len(chunks) >= 3


def test_chunk_empty_and_single() -> None:
    assert chunk_segments([]) == []
    assert len(chunk_segments([seg(0, 3)])) == 1


def test_webvtt_escapes_and_splits_long_segments() -> None:
    assert vtt_timestamp(3725.5) == "01:02:05.500"
    vtt = to_webvtt([Segment(0, 2, "a <b> & c --> d"), Segment(2, 20, " ".join(["słowo"] * 40))])
    assert vtt.startswith("WEBVTT\n\n00:00:00.000 --> 00:00:02.000\na &lt;b&gt; &amp; c --&gt; d")
    cues = [line for line in vtt.splitlines() if "-->" in line]
    assert len(cues) >= 4  # the 18-second segment became several cues
    assert cues[-1].endswith("00:00:20.000")
