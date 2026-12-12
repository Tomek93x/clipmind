import pytest

from clipmind.media import (
    MediaError,
    ProbeResult,
    check_limits,
    format_ts,
    hls_command,
    parse_probe,
    parse_progress_line,
    pcm_command,
    plan_renditions,
    plan_sprite,
    sniff_container,
    sprite_position,
)


def test_sniff_container_from_magic_bytes() -> None:
    assert sniff_container(b"\x00\x00\x00\x20ftypisom\x00\x00") == "mp4"
    assert sniff_container(b"\x00\x00\x00\x14ftypqt  \x00\x00") == "mov"
    assert sniff_container(b"\x1a\x45\xdf\xa3\x01\x00\x00\x00webm") == "webm"
    assert sniff_container(b"\x1a\x45\xdf\xa3\x01\x00\x00\x00matroska") == "mkv"
    assert sniff_container(b"RIFF\x00\x00\x00\x00AVI ") is None
    assert sniff_container(b"<html>") is None


@pytest.mark.parametrize(
    ("width", "height", "expected"),
    [
        (1920, 1080, ["360p", "720p", "1080p"]),
        (1280, 720, ["360p", "720p"]),
        (1280, 676, ["360p", "720p"]),  # within 10% of 720
        (854, 480, ["360p"]),
        (1080, 1920, ["360p", "720p", "1080p"]),  # portrait: short side decides
        (320, 241, ["240p"]),  # tiny: one rendition, even size, no upscaling
    ],
)
def test_rendition_ladder_never_upscales(width: int, height: int, expected: list[str]) -> None:
    assert [r.name for r in plan_renditions(width, height)] == expected


def test_hls_command_maps_every_rendition_with_audio(tmp_path: object) -> None:
    from pathlib import Path

    renditions = plan_renditions(1280, 720)
    args = hls_command(Path("in.mp4"), Path("out"), renditions, has_audio=True, portrait=False)
    joined = " ".join(args)
    assert "split=2[v0][v1]" in joined
    assert "scale=-2:360" in joined and "scale=-2:720" in joined
    assert args[args.index("-var_stream_map") + 1] == "v:0,a:0,name:360p v:1,a:1,name:720p"
    assert args.count("0:a:0") == 2
    assert "-hls_playlist_type" in args and args[0] == "ffmpeg"


def test_hls_command_without_audio_and_portrait() -> None:
    from pathlib import Path

    renditions = plan_renditions(720, 1280)
    args = hls_command(Path("in.mp4"), Path("out"), renditions, has_audio=False, portrait=True)
    assert "0:a:0" not in args
    assert "scale=720:-2" in " ".join(args)
    assert args[args.index("-var_stream_map") + 1] == "v:0,name:360p v:1,name:720p"


def test_progress_line_parsing() -> None:
    assert parse_progress_line("out_time_us=5000000\n", 10) == 0.5
    assert parse_progress_line("out_time_ms=20000000", 10) == 1.0
    assert parse_progress_line("out_time_us=N/A", 10) is None
    assert parse_progress_line("frame=12", 10) is None


def _probe_data(**video: object) -> dict[str, object]:
    stream = {"codec_type": "video", "codec_name": "h264", "width": 1920, "height": 1080}
    stream.update(video)
    return {
        "format": {"duration": "61.5", "format_name": "mov,mp4"},
        "streams": [stream, {"codec_type": "audio"}],
    }


def test_parse_probe_reads_rotation_and_audio() -> None:
    result = parse_probe(_probe_data(side_data_list=[{"rotation": -90}]))
    assert (result.width, result.height, result.has_audio) == (1080, 1920, True)
    assert result.duration == 61.5


def test_parse_probe_rejects_files_without_video() -> None:
    with pytest.raises(MediaError):
        parse_probe({"format": {"duration": "3"}, "streams": [{"codec_type": "audio"}]})
    with pytest.raises(MediaError):
        parse_probe({"format": {}, "streams": [{"codec_type": "video", "width": 1, "height": 1}]})


def test_duration_limit_message() -> None:
    probe = ProbeResult(400, 1280, 720, True, "h264", "mp4")
    with pytest.raises(MediaError, match=r"06:40.*05:00"):
        check_limits(probe, 300)
    check_limits(probe, 900)


def test_sprite_plan_and_tile_position() -> None:
    plan = plan_sprite(900)  # 15 min -> one frame every 9 s, 100 frames
    assert (plan.interval, plan.count, plan.cols, plan.rows) == (9, 100, 10, 10)
    short = plan_sprite(7)
    assert (short.interval, short.count, short.cols, short.rows) == (2, 4, 4, 1)
    sprite = plan.as_dict()
    assert sprite_position(sprite, 0) == (0, 0)
    assert sprite_position(sprite, 9 * 13 + 1) == (3 * 160, 1 * 90)
    assert sprite_position(sprite, 10_000) == (9 * 160, 9 * 90)  # clamped to the last tile


def test_format_ts() -> None:
    assert format_ts(65.9) == "01:05"
    assert format_ts(3725) == "1:02:05"


def test_pcm_command_decodes_to_raw_16k_mono_float() -> None:
    args = pcm_command("in put.ogg")
    assert args[0] == "ffmpeg" and "in put.ogg" in args  # one argument, no shell
    joined = " ".join(args)
    assert "-ac 1" in joined and "-ar 16000" in joined and "-f f32le pipe:1" in joined
