from clipmind.models import StepStatus as S
from clipmind.models import VideoStatus
from clipmind.pipeline import graph


def statuses(**kw: S) -> dict[str, S]:
    base = {s.name: S.PENDING for s in graph.STEPS}
    base.update(kw)
    return base


def test_only_probe_is_ready_at_start() -> None:
    assert graph.ready_steps(statuses()) == ["probe"]


def test_transcode_and_audio_run_in_parallel_after_probe() -> None:
    assert graph.ready_steps(statuses(probe=S.SUCCEEDED)) == ["transcode", "audio"]


def test_analyze_and_embed_fan_out_after_transcription() -> None:
    st = statuses(probe=S.SUCCEEDED, transcode=S.RUNNING, audio=S.SUCCEEDED, transcribe=S.SUCCEEDED)
    assert graph.ready_steps(st) == ["analyze", "embed"]


def test_skipped_audio_steps_do_not_block_the_video() -> None:
    st = statuses(
        probe=S.SUCCEEDED,
        transcode=S.SUCCEEDED,
        audio=S.SKIPPED,
        transcribe=S.SKIPPED,
        analyze=S.SKIPPED,
        embed=S.SKIPPED,
    )
    assert graph.ready_steps(st) == []
    assert graph.video_status(st) == VideoStatus.READY


def test_failure_blocks_everything_downstream_only() -> None:
    st = statuses(probe=S.SUCCEEDED, transcode=S.RUNNING, audio=S.FAILED)
    assert graph.blocked_steps(st) == ["transcribe", "analyze", "embed"]
    assert graph.ready_steps(st) == []
    assert graph.video_status(st) == VideoStatus.PROCESSING  # transcode still running


def test_video_fails_only_when_it_cannot_be_watched() -> None:
    done = {s.name: S.SUCCEEDED for s in graph.STEPS}
    assert graph.video_status(done) == VideoStatus.READY
    assert graph.video_status({**done, "analyze": S.FAILED}) == VideoStatus.READY
    assert graph.video_status({**done, "transcode": S.FAILED}) == VideoStatus.FAILED
    assert graph.video_status(statuses(probe=S.FAILED)) == VideoStatus.FAILED


def test_retry_resets_downstream() -> None:
    assert graph.downstream("audio") == ["audio", "transcribe", "analyze", "embed"]
    assert graph.downstream("analyze") == ["analyze"]
    assert graph.downstream("probe") == [s.name for s in graph.STEPS]


def test_whisper_moves_transcription_to_the_heavy_queue() -> None:
    assert graph.queue_for("transcribe", "whisper") == "heavy"
    assert graph.queue_for("transcribe", "gemini") == "light"
    assert graph.queue_for("transcode", "fake") == "heavy"


def test_backoff_grows_and_is_capped() -> None:
    assert [graph.backoff_seconds(n) for n in (1, 2, 3, 4, 9)] == [5, 20, 80, 320, 600]
