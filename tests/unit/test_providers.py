import json
import math
from pathlib import Path

import httpx
import pytest
import respx

from clipmind.ai.fake import FakeEmbedder, FakeLLM, FakeTranscriber
from clipmind.ai.gemini import API_BASE, GeminiClient
from clipmind.ai.prompts import ChatRequest
from clipmind.ai.providers import ProviderError, build_providers
from clipmind.ai.types import Segment, Source
from clipmind.config import Settings

MODEL = "gemini-3.5-flash-lite"


def cosine(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b, strict=True))


async def test_fake_embedder_is_normalized_and_lexically_similar() -> None:
    emb = FakeEmbedder(768)
    a, b, c = await emb.embed_documents(
        [
            "transcoding video into HLS renditions with ffmpeg",
            "ffmpeg transcodes the video to several HLS renditions",
            "the recipe needs flour, sugar and eggs",
        ]
    )
    assert math.isclose(sum(v * v for v in a), 1.0, rel_tol=1e-6)
    assert cosine(a, b) > cosine(a, c) + 0.3


async def test_fake_transcriber_and_llm_produce_valid_analysis(tmp_path: Path) -> None:
    result = await FakeTranscriber().transcribe(tmp_path / "a.ogg", 62)
    assert result.segments[0].start == 0 and result.segments[-1].end <= 62
    analysis = (await FakeLLM().analyze("t", 62, result.segments)).normalized(62)
    assert analysis.chapters[0].start == 0 and len(analysis.chapters) >= 3
    assert all(0 <= q.answer_index < len(q.options) for q in analysis.quiz)
    assert analysis.tags


async def test_fake_chat_streams_tokens_with_citations() -> None:
    llm = FakeLLM(delay=0)
    request = ChatRequest("q", [Source(1, 65, 80, "HLS lets the player switch quality. More")])
    tokens = [t async for t in llm.chat_stream(request)]
    assert len(tokens) > 3
    assert "[01:05]" in "".join(tokens)


def gemini(http: httpx.AsyncClient) -> GeminiClient:
    return GeminiClient(http, api_key="secret-key", model=MODEL, dim=4, retries=1)


def generate_response(payload: object) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "candidates": [
                {"content": {"parts": [{"text": json.dumps(payload)}]}, "finishReason": "STOP"}
            ]
        },
    )


@respx.mock
async def test_gemini_transcription_parses_segments_and_sends_key_in_header(
    tmp_path: Path,
) -> None:
    audio = tmp_path / "audio.ogg"
    audio.write_bytes(b"OggS fake")
    route = respx.post(f"{API_BASE}/models/{MODEL}:generateContent").mock(
        return_value=generate_response(
            {
                "language": "en",
                "segments": [
                    {"start": 0.0, "end": 2.5, "text": "Hello"},
                    {"start": 2.5, "end": 5, "text": " world "},
                    {"start": "x", "end": 1, "text": "broken"},
                ],
            }
        )
    )
    async with httpx.AsyncClient() as http:
        result = await gemini(http).transcribe(audio, 10)
    assert [s.text for s in result.segments] == ["Hello", "world"]
    assert result.language == "en" and result.provider == "gemini"
    request = route.calls[0].request
    assert request.headers["x-goog-api-key"] == "secret-key"
    assert "secret-key" not in str(request.url)
    body = json.loads(request.content)
    assert body["contents"][0]["parts"][0]["inlineData"]["mimeType"] == "audio/ogg"
    assert body["generationConfig"]["thinkingConfig"] == {"thinkingLevel": "minimal"}


@respx.mock
async def test_gemini_analysis_drops_invalid_quiz_and_retries_429() -> None:
    respx.post(f"{API_BASE}/models/{MODEL}:generateContent").mock(
        side_effect=[
            httpx.Response(429, json={"error": {"message": "quota"}}),
            generate_response(
                {
                    "summary": "S",
                    "chapters": [{"start": 0, "title": "Intro"}],
                    "tags": ["video"],
                    "key_moments": [],
                    "quiz": [
                        {"question": "Ok?", "options": ["a", "b"], "answer_index": 1},
                        {"question": "Bad?", "options": ["a"], "answer_index": 3},
                    ],
                }
            ),
        ]
    )
    async with httpx.AsyncClient() as http:
        client = gemini(http)
        client_sleep = pytest.MonkeyPatch()
        client_sleep.setattr("clipmind.ai.gemini.asyncio.sleep", _no_sleep)
        analysis = await client.analyze("t", 60, [Segment(0, 5, "hello")])
        client_sleep.undo()
    assert analysis.summary == "S" and [q.question for q in analysis.quiz] == ["Ok?"]


async def _no_sleep(_seconds: float) -> None:
    return None


@respx.mock
async def test_gemini_errors_become_provider_errors() -> None:
    respx.post(f"{API_BASE}/models/{MODEL}:generateContent").mock(
        return_value=httpx.Response(400, json={"error": {"message": "bad request"}})
    )
    async with httpx.AsyncClient() as http:
        with pytest.raises(ProviderError, match="400: bad request"):
            await gemini(http).analyze("t", 60, [Segment(0, 5, "x")])


@respx.mock
async def test_gemini_chat_stream_parses_sse() -> None:
    def chunk(text: str) -> str:
        return "data: " + json.dumps({"candidates": [{"content": {"parts": [{"text": text}]}}]})

    sse = "\n\n".join([chunk("Hello "), chunk("world [00:05]"), ""]).encode()
    route = respx.post(f"{API_BASE}/models/{MODEL}:streamGenerateContent").mock(
        return_value=httpx.Response(200, content=sse, headers={"content-type": "text/event-stream"})
    )
    async with httpx.AsyncClient() as http:
        request = ChatRequest("q", [Source(1, 0, 10, "x")])
        tokens = [t async for t in gemini(http).chat_stream(request)]
    assert tokens == ["Hello ", "world [00:05]"]
    assert route.calls[0].request.url.params["alt"] == "sse"


@respx.mock
async def test_gemini_embeddings_are_batched_and_normalized() -> None:
    def reply(request: httpx.Request) -> httpx.Response:
        n = len(json.loads(request.content)["requests"])
        return httpx.Response(200, json={"embeddings": [{"values": [3, 4, 0, 0]}] * n})

    route = respx.post(f"{API_BASE}/models/gemini-embedding-001:batchEmbedContents").mock(
        side_effect=reply
    )
    async with httpx.AsyncClient() as http:
        vectors = await gemini(http).embed_documents([f"t{i}" for i in range(150)])
        query = await gemini(http).embed_query("q")
    assert len(vectors) == 150 and route.call_count == 3
    assert vectors[0] == [0.6, 0.8, 0.0, 0.0] and query == [0.6, 0.8, 0.0, 0.0]
    last = json.loads(route.calls[-1].request.content)["requests"][0]
    assert last["taskType"] == "RETRIEVAL_QUERY" and last["outputDimensionality"] == 4


def test_factory_picks_providers() -> None:
    fake = build_providers(Settings())
    assert (fake.transcriber.name, fake.llm.name, fake.embedder.name) == ("fake",) * 3
    with pytest.raises(RuntimeError):
        build_providers(Settings(llm_provider="gemini"))
    whisper = build_providers(Settings(transcription_provider="auto"), load_whisper=False)
    assert whisper.transcriber.name == "whisper"
    real = build_providers(
        Settings(llm_provider="gemini", embedding_provider="gemini", gemini_api_key="k")
    )
    assert real.llm.name == "gemini" and real.embedder.name == "gemini"


def test_auto_providers_follow_the_gemini_key() -> None:
    def auto(key: str | None = None) -> Settings:
        return Settings(
            transcription_provider="auto",
            llm_provider="auto",
            embedding_provider="auto",
            gemini_api_key=key,
        )

    offline = build_providers(auto(), load_whisper=False)
    assert (offline.transcriber.name, offline.llm.name, offline.embedder.name) == (
        "whisper",
        "fake",
        "fake",
    )
    online = build_providers(auto("k"))
    assert {online.transcriber.name, online.llm.name, online.embedder.name} == {"gemini"}
