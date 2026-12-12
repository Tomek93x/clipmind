"""ffmpeg/ffprobe: probing, HLS transcoding, poster, preview sprite, audio extraction.

Commands are built as argument lists by pure functions (unit-tested) and run with
``asyncio.create_subprocess_exec``: no shell, no string interpolation of user input.
"""

import asyncio
import json
import logging
import math
from collections.abc import Awaitable, Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

Progress = Callable[[float, str | None], Awaitable[None]]

SEGMENT_SECONDS = 6
KEYFRAME_SECONDS = 2
SPRITE_TILE_W, SPRITE_TILE_H, SPRITE_COLS, SPRITE_MAX_FRAMES = 160, 90, 10, 100

ALLOWED_CONTAINERS = {"mp4", "mov", "webm", "mkv"}
ALLOWED_CONTENT_TYPES = {
    "video/mp4": "mp4",
    "video/quicktime": "mov",
    "video/webm": "webm",
    "video/x-matroska": "mkv",
}


class MediaError(Exception):
    """A problem with the file itself (shown to the user, never retried)."""


class FfmpegError(Exception):
    """ffmpeg failed for another reason (retried)."""


def sniff_container(header: bytes) -> str | None:
    """Container from the first bytes of the file (the extension and MIME type can lie)."""
    if len(header) >= 12 and header[4:8] == b"ftyp":
        return "mov" if header[8:10] == b"qt" else "mp4"
    if header.startswith(b"\x1a\x45\xdf\xa3"):
        return "webm" if b"webm" in header[:64] else "mkv"
    return None


@dataclass(frozen=True)
class ProbeResult:
    duration: float
    width: int
    height: int
    has_audio: bool
    video_codec: str
    format_name: str


def parse_probe(data: dict[str, Any]) -> ProbeResult:
    streams = data.get("streams", [])
    video = next(
        (
            s
            for s in streams
            if s.get("codec_type") == "video" and not s.get("disposition", {}).get("attached_pic")
        ),
        None,
    )
    if video is None:
        raise MediaError("Plik nie zawiera ścieżki wideo.")
    duration = float(data.get("format", {}).get("duration") or video.get("duration") or 0)
    if duration <= 0:
        raise MediaError("Nie udało się odczytać długości filmu.")
    width, height = int(video.get("width") or 0), int(video.get("height") or 0)
    if width <= 0 or height <= 0:
        raise MediaError("Nie udało się odczytać rozdzielczości filmu.")
    rotation = _rotation(video)
    if rotation in (90, 270):
        width, height = height, width
    return ProbeResult(
        duration=duration,
        width=width,
        height=height,
        has_audio=any(s.get("codec_type") == "audio" for s in streams),
        video_codec=str(video.get("codec_name", "")),
        format_name=str(data.get("format", {}).get("format_name", "")),
    )


def _rotation(stream: dict[str, Any]) -> int:
    for side in stream.get("side_data_list", []):
        if "rotation" in side:
            return abs(int(side["rotation"])) % 360
    return abs(int(stream.get("tags", {}).get("rotate", 0))) % 360


def check_limits(probe: ProbeResult, max_duration_s: int) -> None:
    if probe.duration > max_duration_s + 1:
        raise MediaError(
            f"Film trwa {format_ts(probe.duration)}, a limit dla tego konta to "
            f"{format_ts(max_duration_s)}."
        )
    if max(probe.width, probe.height) > 4096:
        raise MediaError("Maksymalna obsługiwana rozdzielczość to 4K (4096 px).")


def format_ts(seconds: float) -> str:
    """``mm:ss`` or ``h:mm:ss``."""
    total = max(0, int(seconds))
    hours, rest = divmod(total, 3600)
    minutes, secs = divmod(rest, 60)
    return f"{hours}:{minutes:02d}:{secs:02d}" if hours else f"{minutes:02d}:{secs:02d}"


# --- renditions -----------------------------------------------------------------------------


@dataclass(frozen=True)
class Rendition:
    name: str
    short_side: int  # height for landscape, width for portrait
    video_kbps: int
    audio_kbps: int

    def bandwidth(self, has_audio: bool) -> int:
        return (self.video_kbps + (self.audio_kbps if has_audio else 0)) * 1000


LADDER = (
    Rendition("360p", 360, 800, 96),
    Rendition("720p", 720, 2800, 128),
    Rendition("1080p", 1080, 5000, 128),
)


def plan_renditions(width: int, height: int) -> list[Rendition]:
    """Adaptive ladder up to the source quality (never upscale)."""
    short = min(width, height)
    chosen = [r for r in LADDER if short >= r.short_side * 0.9]
    if not chosen:  # tiny source: one rendition at its own size (even number of pixels)
        even = max(2, short - short % 2)
        chosen = [Rendition(f"{even}p", even, 500, 64)]
    return chosen


def hls_command(
    src: Path,
    out_dir: Path,
    renditions: list[Rendition],
    *,
    has_audio: bool,
    portrait: bool,
    threads: int = 2,
) -> list[str]:
    n = len(renditions)
    split = f"[0:v]split={n}" + "".join(f"[v{i}]" for i in range(n))
    scales = []
    for i, r in enumerate(renditions):
        size = f"{r.short_side}:-2" if portrait else f"-2:{r.short_side}"
        scales.append(f"[v{i}]scale={size}:flags=bicubic,format=yuv420p[v{i}o]")
    args = [
        "ffmpeg", "-hide_banner", "-nostdin", "-y", "-i", str(src),
        "-filter_complex", ";".join([split, *scales]),
    ]  # fmt: skip
    stream_map = []
    for i, r in enumerate(renditions):
        kbps = r.video_kbps
        args += [
            "-map", f"[v{i}o]",
            f"-c:v:{i}", "libx264",
            f"-b:v:{i}", f"{kbps}k",
            f"-maxrate:v:{i}", f"{int(kbps * 1.07)}k",
            f"-bufsize:v:{i}", f"{int(kbps * 1.5)}k",
        ]  # fmt: skip
        entry = f"v:{i}"
        if has_audio:
            args += ["-map", "0:a:0", f"-c:a:{i}", "aac", f"-b:a:{i}", f"{r.audio_kbps}k"]
            entry += f",a:{i}"
        stream_map.append(f"{entry},name:{r.name}")
    args += [
        "-preset", "superfast", "-profile:v", "main",
        "-force_key_frames", f"expr:gte(t,n_forced*{KEYFRAME_SECONDS})", "-sc_threshold", "0",
        "-threads", str(threads),
    ]  # fmt: skip
    if has_audio:
        args += ["-ac", "2", "-ar", "48000"]
    args += [
        "-f", "hls",
        "-hls_time", str(SEGMENT_SECONDS),
        "-hls_playlist_type", "vod",
        "-hls_flags", "independent_segments",
        "-hls_segment_filename", str(out_dir / "%v" / "seg_%03d.ts"),
        "-master_pl_name", "master.m3u8",
        "-var_stream_map", " ".join(stream_map),
        "-progress", "pipe:1", "-nostats", "-loglevel", "error",
        str(out_dir / "%v" / "index.m3u8"),
    ]  # fmt: skip
    return args


def parse_progress_line(line: str, duration: float) -> float | None:
    """Fraction done from an ffmpeg ``-progress`` line (``out_time_us=12345678``)."""
    key, _, value = line.strip().partition("=")
    if key not in {"out_time_us", "out_time_ms"} or not value.lstrip("-").isdigit():
        return None
    # Both keys are in microseconds (out_time_ms is misnamed in ffmpeg).
    seconds = int(value) / 1_000_000
    return max(0.0, min(1.0, seconds / duration)) if duration > 0 else None


def _mkdir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def _parts(directory: Path) -> list[Path]:
    return sorted(directory.glob("part_*.ogg"))


# --- running --------------------------------------------------------------------------------


async def run(args: list[str], *, time_limit: float | None = None) -> bytes:
    proc = await asyncio.create_subprocess_exec(
        *args, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE
    )
    try:
        out, err = await asyncio.wait_for(proc.communicate(), time_limit)
    except TimeoutError:
        proc.kill()
        await proc.wait()
        raise FfmpegError(f"{args[0]} timed out after {time_limit}s") from None
    if proc.returncode != 0:
        raise FfmpegError(f"{args[0]} exited with {proc.returncode}: {err.decode()[-800:]}")
    return out


async def run_with_progress(
    args: list[str], duration: float, progress: Progress | None, *, time_limit: float | None
) -> None:
    proc = await asyncio.create_subprocess_exec(
        *args, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE
    )
    assert proc.stdout is not None and proc.stderr is not None
    stderr_task = asyncio.create_task(proc.stderr.read())

    async def pump() -> None:
        assert proc.stdout is not None
        async for raw in proc.stdout:
            fraction = parse_progress_line(raw.decode(errors="replace"), duration)
            if fraction is not None and progress is not None:
                await progress(fraction, None)

    try:
        await asyncio.wait_for(pump(), time_limit)
        await proc.wait()
    except TimeoutError:
        proc.kill()
        await proc.wait()
        raise FfmpegError(f"ffmpeg timed out after {time_limit}s") from None
    err = await stderr_task
    if proc.returncode != 0:
        raise FfmpegError(f"ffmpeg exited with {proc.returncode}: {err.decode()[-800:]}")


async def probe(path: Path | str) -> ProbeResult:
    out = await run(
        [
            "ffprobe", "-v", "error", "-print_format", "json",
            "-show_format", "-show_streams", str(path),
        ],
        time_limit=60,
    )  # fmt: skip
    try:
        data = json.loads(out)
    except json.JSONDecodeError as exc:
        raise MediaError("Nie rozpoznano formatu pliku.") from exc
    return parse_probe(data)


async def probe_image(path: Path) -> tuple[int, int]:
    out = await run(
        [
            "ffprobe", "-v", "error", "-print_format", "json", "-show_streams", str(path),
        ],
        time_limit=30,
    )  # fmt: skip
    stream = json.loads(out)["streams"][0]
    return int(stream["width"]), int(stream["height"])


async def probe_or_reject(path: Path | str) -> ProbeResult:
    """ffprobe that turns "not a media file" into a user-facing error instead of a retry."""
    try:
        return await probe(path)
    except FfmpegError as exc:
        raise MediaError("Plik nie jest obsługiwanym filmem.") from exc


async def transcode_hls(
    src: Path,
    out_dir: Path,
    info: ProbeResult,
    progress: Progress | None = None,
    *,
    threads: int = 2,
    time_limit: float | None = None,
) -> list[dict[str, Any]]:
    renditions = plan_renditions(info.width, info.height)
    for r in renditions:
        _mkdir(out_dir / r.name)
    args = hls_command(
        src,
        out_dir,
        renditions,
        has_audio=info.has_audio,
        portrait=info.height > info.width,
        threads=threads,
    )
    await run_with_progress(args, info.duration, progress, time_limit=time_limit)
    if not (out_dir / "master.m3u8").exists():
        raise FfmpegError("ffmpeg did not write the master playlist")
    return [
        {
            "name": r.name,
            "short_side": r.short_side,
            "bandwidth": r.bandwidth(info.has_audio),
        }
        for r in renditions
    ]


async def make_poster(src: Path, out: Path, info: ProbeResult) -> None:
    at = min(info.duration * 0.1, 10.0)
    await run(
        [
            "ffmpeg", "-hide_banner", "-nostdin", "-y", "-ss", f"{at:.2f}", "-i", str(src),
            "-frames:v", "1", "-vf", "scale='min(1280,iw)':-2", "-q:v", "3", str(out),
        ],
        time_limit=120,
    )  # fmt: skip


@dataclass(frozen=True)
class SpriteInfo:
    interval: float  # seconds between frames
    count: int
    cols: int
    rows: int
    tile_w: int
    tile_h: int

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def plan_sprite(duration: float) -> SpriteInfo:
    interval = max(2.0, math.ceil(duration / SPRITE_MAX_FRAMES))
    count = max(1, math.ceil(duration / interval))
    cols = min(SPRITE_COLS, count)
    rows = math.ceil(count / cols)
    return SpriteInfo(interval, count, cols, rows, SPRITE_TILE_W, SPRITE_TILE_H)


def sprite_position(sprite: dict[str, Any], t: float) -> tuple[int, int]:
    """Pixel offset of the tile showing moment ``t`` (for CSS ``background-position``)."""
    index = min(int(t // sprite["interval"]), sprite["count"] - 1)
    col, row = index % sprite["cols"], index // sprite["cols"]
    return col * sprite["tile_w"], row * sprite["tile_h"]


async def make_sprite(src: Path, out: Path, info: ProbeResult) -> SpriteInfo:
    plan = plan_sprite(info.duration)
    w, h = plan.tile_w, plan.tile_h
    vf = (
        f"fps=1/{plan.interval:g},"
        f"scale={w}:{h}:force_original_aspect_ratio=decrease,"
        f"pad={w}:{h}:(ow-iw)/2:(oh-ih)/2:color=black,"
        f"tile={plan.cols}x{plan.rows}"
    )
    await run(
        [
            "ffmpeg", "-hide_banner", "-nostdin", "-y", "-i", str(src),
            "-vf", vf, "-frames:v", "1", "-q:v", "5", str(out),
        ],
        time_limit=600,
    )  # fmt: skip
    return plan


async def extract_audio(src: Path | str, out: Path) -> None:
    """Mono 16 kHz Opus: small enough to send whole to Gemini, what Whisper expects."""
    await run(
        [
            "ffmpeg", "-hide_banner", "-nostdin", "-y", "-i", str(src), "-vn",
            "-ac", "1", "-ar", "16000", "-c:a", "libopus", "-b:a", "32k", str(out),
        ],
        time_limit=600,
    )  # fmt: skip


PCM_RATE = 16_000


def pcm_command(src: Path | str) -> list[str]:
    """Decode audio to raw 16 kHz mono float32 on stdout (the input format Whisper expects)."""
    return [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin",
        "-i", str(src), "-vn", "-ac", "1", "-ar", str(PCM_RATE), "-f", "f32le", "pipe:1",
    ]  # fmt: skip


async def decode_pcm(src: Path | str, *, time_limit: float = 600) -> bytes:
    """Raw float32 samples of the whole file (~3.8 MB per minute)."""
    return await run(pcm_command(src), time_limit=time_limit)


async def split_audio(src: Path, out_dir: Path, seconds: int) -> list[Path]:
    _mkdir(out_dir)
    await run(
        [
            "ffmpeg", "-hide_banner", "-nostdin", "-y", "-i", str(src), "-c", "copy",
            "-f", "segment", "-segment_time", str(seconds), "-reset_timestamps", "1",
            str(out_dir / "part_%03d.ogg"),
        ],
        time_limit=300,
    )  # fmt: skip
    return _parts(out_dir)


async def make_test_clip(
    out: Path, *, seconds: float = 4, width: int = 640, height: int = 360, audio: bool = True
) -> None:
    """Synthetic clip (test pattern + tone) for tests and smoke checks."""
    args = [
        "ffmpeg", "-hide_banner", "-nostdin", "-y",
        "-f", "lavfi", "-i", f"testsrc2=size={width}x{height}:rate=25:duration={seconds}",
    ]  # fmt: skip
    if audio:
        args += ["-f", "lavfi", "-i", f"sine=frequency=440:duration={seconds}"]
    args += ["-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p"]
    if audio:
        args += ["-c:a", "aac", "-shortest"]
    args.append(str(out))
    await run(args, time_limit=120)
