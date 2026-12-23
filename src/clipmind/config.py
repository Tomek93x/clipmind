"""Application settings from environment variables (prefix ``CLIPMIND_``) and a local ``.env``."""

from functools import lru_cache
from typing import Literal

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

MB = 1024 * 1024


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="CLIPMIND_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        env_ignore_empty=True,  # compose passes unset variables as ""
    )

    environment: Literal["local", "production", "test"] = "local"
    database_url: str = "postgresql+asyncpg://clipmind:clipmind@localhost:5436/clipmind"
    redis_url: str = "redis://localhost:6383/0"
    public_base_url: str = "http://localhost:8095"
    log_format: Literal["json", "text"] = "text"

    session_secret: SecretStr = SecretStr("dev-only-change-me")
    session_https_only: bool = False

    # Object storage (MinIO / S3). The internal endpoint is used by the app and workers;
    # presigned links handed to browsers are signed for the public endpoint.
    s3_endpoint_url: str = "http://localhost:9010"
    s3_public_endpoint_url: str = "http://localhost:9010"
    s3_access_key: SecretStr = SecretStr("clipmind")
    s3_secret_key: SecretStr = SecretStr("clipmind-secret")
    s3_bucket: str = "clipmind"
    s3_region: str = "us-east-1"
    signed_url_ttl_seconds: int = 2 * 3600
    upload_part_size_mb: int = 5  # S3 minimum; one part fits the 60 s ingress read timeout

    # AI providers. "auto": Gemini when a key is set; otherwise local Whisper for
    # transcription and the offline fake for the LLM and embeddings.
    transcription_provider: Literal["auto", "gemini", "whisper", "fake"] = "fake"
    llm_provider: Literal["auto", "gemini", "fake"] = "fake"
    embedding_provider: Literal["auto", "gemini", "fake"] = "fake"
    gemini_api_key: SecretStr | None = None
    gemini_model: str = "gemini-3.5-flash-lite"  # pinned model id, not a moving alias
    gemini_embedding_model: str = "gemini-embedding-001"
    embedding_dim: int = 768
    whisper_model: str = "base"
    whisper_cache_dir: str | None = None
    llm_timeout_seconds: float = 120.0
    # Transcript search for the search box and the chat: vectors alone, or fused with full text.
    # Vectors by default: on the demo set hybrid did not beat them (docs/evaluation.md).
    search_mode: Literal["vector", "hybrid"] = "vector"
    # Best-hit similarity below which the chat answers "not in this video" without the model.
    # Unset: per embedder (search.relevance_floor); 0 turns the gate off.
    chat_min_similarity: float | None = None
    agent_max_steps: int = 4  # tool-calling rounds of the chat agent before it must answer
    agent_timeout_seconds: float = 30.0  # time for tool calling; the answer streams after it

    # Limits
    guest_max_duration_s: int = 5 * 60
    guest_max_bytes: int = 200 * MB
    user_max_duration_s: int = 15 * 60
    user_max_bytes: int = 600 * MB
    guest_ttl_hours: int = 24
    demo_user_ttl_hours: int = 72
    uploads_per_ip_day: int = 6
    llm_requests_per_ip_hour: int = 30
    searches_per_ip_hour: int = 120
    demo_logins_per_ip_hour: int = 10
    storage_cap_gb: float = 15.0  # refuse new uploads above this (the volume is 20 GB)

    # Pipeline
    step_max_tries: int = 3
    ffmpeg_threads: int = 2
    stale_step_minutes: int = 15
    transcode_timeout_s: int = 45 * 60

    @property
    def upload_part_size(self) -> int:
        return self.upload_part_size_mb * MB

    @property
    def effective_transcription_provider(self) -> Literal["gemini", "whisper", "fake"]:
        if self.transcription_provider == "auto":
            return "gemini" if self.gemini_api_key else "whisper"
        return self.transcription_provider

    @property
    def effective_llm_provider(self) -> Literal["gemini", "fake"]:
        if self.llm_provider == "auto":
            return "gemini" if self.gemini_api_key else "fake"
        return self.llm_provider

    @property
    def effective_embedding_provider(self) -> Literal["gemini", "fake"]:
        if self.embedding_provider == "auto":
            return "gemini" if self.gemini_api_key else "fake"
        return self.embedding_provider


@lru_cache
def get_settings() -> Settings:
    return Settings()
