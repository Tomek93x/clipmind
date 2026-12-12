"""Local transcription with faster-whisper on the CPU (optional extra ``whisper``).

Nothing leaves the server. The model (``base`` by default, ~150 MB) is downloaded on first use
into ``CLIPMIND_WHISPER_CACHE_DIR`` and kept in memory by the worker process. It runs in a
thread (the library is synchronous); progress is reported from the segment timestamps.

Audio is decoded by our own ffmpeg into 16 kHz float32 samples and handed over as an array,
so the transcription does not depend on the PyAV version bundled with faster-whisper
(faster-whisper 1.2 calls an ``av.open`` argument that PyAV 15+ removed).
"""

import asyncio
import logging
import os
from pathlib import Path
from typing import Any

from clipmind.ai.providers import ProviderError
from clipmind.ai.transcript import clean_segments
from clipmind.ai.types import Segment, TranscriptResult
from clipmind.media import Progress, decode_pcm

log = logging.getLogger(__name__)
_MODELS: dict[str, Any] = {}


class WhisperTranscriber:
    name = "whisper"

    def __init__(self, model: str = "base", cache_dir: str | None = None, *, load: bool = True):
        self.model_name = model
        self.cache_dir = cache_dir
        if load:
            self._model()

    def _model(self) -> Any:
        if self.model_name not in _MODELS:
            try:
                from faster_whisper import WhisperModel
            except ImportError as exc:  # pragma: no cover - depends on the extra
                raise ProviderError(
                    "faster-whisper is not installed (pip install .[whisper])"
                ) from exc
            threads = int(os.environ.get("CLIPMIND_WHISPER_THREADS", "2"))
            _MODELS[self.model_name] = WhisperModel(
                self.model_name,
                device="cpu",
                compute_type="int8",
                cpu_threads=threads,
                download_root=self.cache_dir,
            )
            log.info("whisper model loaded", extra={"model": self.model_name})
        return _MODELS[self.model_name]

    async def transcribe(
        self, audio: Path, duration: float, progress: Progress | None = None
    ) -> TranscriptResult:
        import numpy as np

        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[float] = asyncio.Queue()
        samples = np.frombuffer(await decode_pcm(audio), dtype=np.float32)

        def work() -> tuple[list[Segment], str | None]:
            model = self._model()
            segments_iter, info = model.transcribe(samples, vad_filter=True, beam_size=1)
            result: list[Segment] = []
            for seg in segments_iter:
                result.append(Segment(float(seg.start), float(seg.end), str(seg.text)))
                if duration > 0:
                    loop.call_soon_threadsafe(queue.put_nowait, min(1.0, seg.end / duration))
            return result, getattr(info, "language", None)

        task = asyncio.ensure_future(asyncio.to_thread(work))
        while not task.done():
            try:
                fraction = await asyncio.wait_for(queue.get(), timeout=1.0)
            except TimeoutError:
                continue
            if progress is not None:
                await progress(fraction, None)
        segments, language = await task
        return TranscriptResult(clean_segments(segments, duration), language, self.name)
