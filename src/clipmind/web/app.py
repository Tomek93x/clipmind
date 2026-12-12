"""FastAPI application factory."""

from fastapi import FastAPI

from clipmind import __version__
from clipmind.config import get_settings
from clipmind.logging_setup import configure_logging


def create_app() -> FastAPI:
    settings = get_settings()
    configure_logging(settings.log_format)
    app = FastAPI(title="ClipMind", version=__version__, docs_url=None, redoc_url=None)

    @app.get("/healthz", include_in_schema=False)
    async def healthz() -> dict[str, str]:
        return {"status": "ok"}

    return app
