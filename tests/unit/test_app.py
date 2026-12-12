from fastapi.testclient import TestClient

from clipmind.config import Settings
from clipmind.web.app import create_app


def test_healthz() -> None:
    with TestClient(create_app()) as client:
        response = client.get("/healthz")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_auto_transcription_uses_gemini_only_with_key() -> None:
    assert Settings(transcription_provider="auto").effective_transcription_provider == "whisper"
    with_key = Settings(transcription_provider="auto", gemini_api_key="k")
    assert with_key.effective_transcription_provider == "gemini"
