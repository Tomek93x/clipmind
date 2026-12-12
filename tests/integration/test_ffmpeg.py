"""Real ffmpeg on a short generated clip (runs in CI and in the Docker image)."""

from pathlib import Path

import pytest

from clipmind import media

pytestmark = pytest.mark.ffmpeg


async def test_pipeline_media_steps_on_generated_clip(tmp_path: Path) -> None:
    src = tmp_path / "clip.mp4"
    await media.make_test_clip(src, seconds=7, width=1280, height=720)

    info = await media.probe(src)
    assert (info.width, info.height, info.has_audio) == (1280, 720, True)
    assert 6.5 < info.duration < 7.6
    assert media.sniff_container(src.read_bytes()[:64]) == "mp4"

    seen: list[float] = []

    async def progress(fraction: float, _message: str | None) -> None:
        seen.append(fraction)

    out = tmp_path / "hls"
    renditions = await media.transcode_hls(src, out, info, progress, time_limit=300)
    assert [r["name"] for r in renditions] == ["360p", "720p"]
    master = (out / "master.m3u8").read_text()
    assert "360p/index.m3u8" in master and "720p/index.m3u8" in master
    assert "RESOLUTION=1280x720" in master
    playlist = (out / "720p" / "index.m3u8").read_text()
    assert "#EXT-X-ENDLIST" in playlist and "seg_000.ts" in playlist
    assert seen and max(seen) > 0.8

    poster = tmp_path / "poster.jpg"
    await media.make_poster(src, poster, info)
    assert poster.read_bytes()[:2] == b"\xff\xd8"

    sprite = tmp_path / "sprite.jpg"
    plan = await media.make_sprite(src, sprite, info)
    sprite_info = await media.probe_image(sprite)
    assert sprite_info == (plan.cols * plan.tile_w, plan.rows * plan.tile_h)

    audio = tmp_path / "audio.ogg"
    await media.extract_audio(src, audio)
    assert audio.stat().st_size > 1000
    parts = await media.split_audio(audio, tmp_path / "parts", 3)
    assert len(parts) >= 2


async def test_video_without_audio_and_garbage_file(tmp_path: Path) -> None:
    src = tmp_path / "silent.mp4"
    await media.make_test_clip(src, seconds=3, width=320, height=240, audio=False)
    info = await media.probe(src)
    assert not info.has_audio
    renditions = await media.transcode_hls(src, tmp_path / "hls", info, time_limit=300)
    assert [r["name"] for r in renditions] == ["240p"]

    garbage = tmp_path / "fake.mp4"
    garbage.write_bytes(b"not a video at all" * 100)
    with pytest.raises(media.MediaError):
        await media.probe_or_reject(garbage)


async def test_audio_decodes_to_16k_float_samples_for_whisper(tmp_path: Path) -> None:
    src = tmp_path / "clip.mp4"
    await media.make_test_clip(src, seconds=3, width=320, height=240)
    audio = tmp_path / "audio.ogg"
    await media.extract_audio(src, audio)
    pcm = await media.decode_pcm(audio)
    seconds = len(pcm) / 4 / media.PCM_RATE  # float32 mono
    assert 2.8 < seconds < 3.2
