"""Provider interfaces and the factory that picks implementations from the settings.

* transcription: ``gemini`` (audio sent to Gemini), ``whisper`` (faster-whisper on the CPU,
  nothing leaves the server), ``fake`` (tests);
* LLM (analysis, streamed chat, tool-calling steps of the agent) and embeddings: ``gemini`` or
  ``fake``.
"""

import logging
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import httpx

from clipmind.ai.prompts import ChatRequest
from clipmind.ai.types import (
    AgentMessage,
    AgentReply,
    Analysis,
    Segment,
    ToolSpec,
    TranscriptResult,
)
from clipmind.config import Settings
from clipmind.media import Progress

log = logging.getLogger(__name__)


class Transcriber(Protocol):
    name: str

    async def transcribe(
        self, audio: Path, duration: float, progress: Progress | None = None
    ) -> TranscriptResult: ...


class LLM(Protocol):
    name: str

    async def analyze(
        self, title: str, duration: float, segments: Sequence[Segment]
    ) -> Analysis: ...

    def chat_stream(self, request: ChatRequest) -> AsyncIterator[str]: ...

    async def agent_step(
        self, system: str, messages: Sequence[AgentMessage], tools: Sequence[ToolSpec]
    ) -> AgentReply:
        """One tool-calling step: either tool calls or a final text (agent mode of the chat)."""
        ...


class Embedder(Protocol):
    name: str
    dim: int

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]: ...

    async def embed_query(self, text: str) -> list[float]: ...


class ProviderError(Exception):
    """The provider failed (network, quota, malformed answer); the step will retry."""


@dataclass
class Providers:
    transcriber: Transcriber
    llm: LLM
    embedder: Embedder
    http: httpx.AsyncClient | None = None

    async def aclose(self) -> None:
        if self.http is not None:
            await self.http.aclose()


def build_providers(settings: Settings, *, load_whisper: bool = True) -> Providers:
    from clipmind.ai import fake

    http: httpx.AsyncClient | None = None
    gemini = None
    needs_gemini = "gemini" in {
        settings.effective_transcription_provider,
        settings.effective_llm_provider,
        settings.effective_embedding_provider,
    }
    if needs_gemini:
        if settings.gemini_api_key is None:
            raise RuntimeError("CLIPMIND_GEMINI_API_KEY is required for the gemini provider")
        from clipmind.ai.gemini import GeminiClient

        http = httpx.AsyncClient(timeout=settings.llm_timeout_seconds)
        gemini = GeminiClient(
            http,
            api_key=settings.gemini_api_key.get_secret_value(),
            model=settings.gemini_model,
            embedding_model=settings.gemini_embedding_model,
            dim=settings.embedding_dim,
        )

    transcriber: Transcriber
    match settings.effective_transcription_provider:
        case "gemini":
            assert gemini is not None
            transcriber = gemini
        case "whisper":
            from clipmind.ai.whisper import WhisperTranscriber

            transcriber = WhisperTranscriber(
                settings.whisper_model, settings.whisper_cache_dir, load=load_whisper
            )
        case _:
            transcriber = fake.FakeTranscriber()
    llm: LLM = gemini if settings.effective_llm_provider == "gemini" and gemini else fake.FakeLLM()
    embedder: Embedder = (
        gemini
        if settings.effective_embedding_provider == "gemini" and gemini
        else fake.FakeEmbedder(settings.embedding_dim)
    )
    log.info(
        "AI providers: transcription=%s llm=%s embeddings=%s (configured llm=%s, gemini key %s)",
        transcriber.name,
        llm.name,
        embedder.name,
        settings.llm_provider,
        "set" if settings.gemini_api_key else "missing",
    )
    return Providers(transcriber=transcriber, llm=llm, embedder=embedder, http=http)
