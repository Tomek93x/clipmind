"""Shared fixtures.

Unit tests need nothing. Integration tests (marker ``integration``) start real services with
testcontainers – PostgreSQL + pgvector, Redis, MinIO – once per session, lazily: a test run
that needs no database starts no container.
"""

import os
import time
import uuid
from collections.abc import AsyncIterator, Iterator
from typing import Any

import pytest

# Tests never talk to Gemini, whatever the developer's .env says.
os.environ.update(
    {
        "CLIPMIND_ENVIRONMENT": "test",
        "CLIPMIND_TRANSCRIPTION_PROVIDER": "fake",
        "CLIPMIND_LLM_PROVIDER": "fake",
        "CLIPMIND_EMBEDDING_PROVIDER": "fake",
        "CLIPMIND_GEMINI_API_KEY": "",
        "CLIPMIND_LOG_FORMAT": "text",
    }
)

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from clipmind import db as db_module
from clipmind.config import Settings, get_settings
from clipmind.storage import Storage, open_storage

PGVECTOR_IMAGE = "pgvector/pgvector:pg17"
REDIS_IMAGE = "redis:7-alpine"
MINIO_IMAGE = (
    "cgr.dev/chainguard/minio"
    "@sha256:8f5871e8b468f4495c6c25abd7823e8b41dd8e74eb3c6befc0447a22bcb24ad5"
)


def reset_caches() -> None:
    get_settings.cache_clear()
    db_module.get_engine.cache_clear()
    db_module.get_sessionmaker.cache_clear()


@pytest.fixture(scope="session")
def postgres_url() -> Iterator[str]:
    from testcontainers.postgres import PostgresContainer

    with PostgresContainer(
        PGVECTOR_IMAGE, username="clipmind", password="clipmind", dbname="clipmind", driver=None
    ) as container:
        host = container.get_container_host_ip()
        port = container.get_exposed_port(5432)
        yield f"postgresql+asyncpg://clipmind:clipmind@{host}:{port}/clipmind"


def run_migrations(url: str, revision: str = "head", *, down: bool = False) -> None:
    from alembic import command
    from alembic.config import Config

    config = Config("alembic.ini")
    config.attributes["database_url"] = url
    config.attributes["configure_logger"] = False
    if down:
        command.downgrade(config, revision)
    else:
        command.upgrade(config, revision)


@pytest.fixture(scope="session")
def migrated_db(postgres_url: str) -> str:
    os.environ["CLIPMIND_DATABASE_URL"] = postgres_url
    reset_caches()
    run_migrations(postgres_url)
    return postgres_url


@pytest.fixture
async def db(migrated_db: str) -> AsyncIterator[AsyncSession]:
    """A session on a clean database (all tables truncated after the test)."""
    sessionmaker = db_module.get_sessionmaker()
    async with sessionmaker() as session:
        yield session
    async with db_module.get_engine().begin() as conn:
        await conn.execute(
            text(
                "TRUNCATE users, videos, pipeline_steps, transcripts, transcript_chunks "
                "RESTART IDENTITY CASCADE"
            )
        )


def _docker_available() -> bool:
    try:
        import docker

        docker.from_env().ping()
    except Exception:
        return False
    return True


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Skip what the machine cannot run, except in CI where everything must run."""
    if os.environ.get("CLIPMIND_REQUIRE_INTEGRATION") == "1":
        return
    import shutil

    no_docker = not _docker_available() and any("integration" in i.keywords for i in items)
    no_ffmpeg = shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None
    for item in items:
        if no_docker and "integration" in item.keywords:
            item.add_marker(pytest.mark.skip(reason="Docker is not available"))
        if no_ffmpeg and "ffmpeg" in item.keywords:
            item.add_marker(pytest.mark.skip(reason="ffmpeg/ffprobe not on PATH"))


@pytest.fixture(scope="session")
def minio_endpoint() -> Iterator[str]:
    import httpx
    from testcontainers.core.container import DockerContainer

    container = (
        DockerContainer(MINIO_IMAGE)
        .with_command("server /data")
        .with_env("MINIO_ROOT_USER", "clipmind")
        .with_env("MINIO_ROOT_PASSWORD", "clipmind-secret")
        .with_exposed_ports(9000)
    )
    with container:
        endpoint = f"http://{container.get_container_host_ip()}:{container.get_exposed_port(9000)}"
        for _ in range(60):
            try:
                if httpx.get(f"{endpoint}/minio/health/live", timeout=1).status_code == 200:
                    break
            except httpx.HTTPError:
                pass
            time.sleep(0.5)
        else:
            raise RuntimeError("MinIO did not start")
        yield endpoint


@pytest.fixture(scope="session")
def redis_url() -> Iterator[str]:
    from testcontainers.redis import RedisContainer

    with RedisContainer(REDIS_IMAGE) as container:
        host = container.get_container_host_ip()
        yield f"redis://{host}:{container.get_exposed_port(6379)}/0"


@pytest.fixture
async def storage(minio_endpoint: str) -> AsyncIterator[Storage]:
    """A fresh bucket per test."""
    settings = Settings(
        s3_endpoint_url=minio_endpoint,
        s3_public_endpoint_url=minio_endpoint,
        s3_bucket=f"test-{uuid.uuid4().hex[:12]}",
    )
    async with open_storage(settings) as opened:
        await opened.ensure_bucket()
        yield opened
        await opened.delete_prefix("")


@pytest.fixture
async def app_client(
    migrated_db: str, redis_url: str, minio_endpoint: str
) -> AsyncIterator["AppClient"]:
    """The whole FastAPI app (real Postgres, Redis, MinIO) with jobs captured, not run."""
    import httpx

    from clipmind.web.app import create_app

    settings = Settings(
        database_url=migrated_db,
        redis_url=redis_url,
        s3_endpoint_url=minio_endpoint,
        s3_public_endpoint_url=minio_endpoint,
        s3_bucket=f"app-{uuid.uuid4().hex[:12]}",
        public_base_url="http://testserver",
    )
    app = create_app(settings)
    async with app.router.lifespan_context(app):
        jobs: list[tuple[uuid.UUID, str, str, int | None]] = []

        async def enqueue(video_id: uuid.UUID, step: str, queue: str, defer: int | None) -> None:
            jobs.append((video_id, step, queue, defer))

        app.state.enqueue = enqueue
        await app.state.redis.flushdb()
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as http:
            yield AppClient(http, app, jobs)
        await app.state.storage.delete_prefix("")
    async with db_module.get_engine().begin() as conn:
        await conn.execute(
            text(
                "TRUNCATE users, videos, pipeline_steps, transcripts, transcript_chunks "
                "RESTART IDENTITY CASCADE"
            )
        )


class AppClient:
    def __init__(self, http: Any, app: Any, jobs: list[Any]) -> None:
        self.http = http
        self.app = app
        self.jobs = jobs
        self._csrf: str | None = None

    async def csrf(self) -> dict[str, str]:
        if self._csrf is None:
            self._csrf = (await self.http.get("/api/session")).json()["csrf_token"]
        return {"X-CSRF-Token": self._csrf}

    @property
    def storage(self) -> Storage:
        storage: Storage = self.app.state.storage
        return storage
