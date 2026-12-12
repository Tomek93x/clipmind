"""FastAPI application: sessions, security headers, static files, routes, error pages."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from arq import create_pool
from arq.connections import RedisSettings
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from redis.asyncio import Redis
from sqlalchemy import text
from starlette.middleware.sessions import SessionMiddleware

from clipmind import __version__
from clipmind.ai.providers import build_providers
from clipmind.config import Settings, get_settings
from clipmind.db import get_engine
from clipmind.logging_setup import configure_logging
from clipmind.services.limits import RateLimiter
from clipmind.storage import Storage
from clipmind.web import routes_api, routes_media, routes_pages
from clipmind.worker import make_enqueue, make_publish

STATIC_DIR = Path(__file__).parent / "static"


def origin(url: str) -> str:
    parts = urlsplit(url)
    return f"{parts.scheme}://{parts.netloc}"


def security_headers(settings: Settings) -> dict[str, str]:
    media = origin(settings.s3_public_endpoint_url)
    return {
        "X-Content-Type-Options": "nosniff",
        "X-Frame-Options": "DENY",
        "Referrer-Policy": "strict-origin-when-cross-origin",
        "Permissions-Policy": "camera=(), microphone=(), geolocation=()",
        # hls.js feeds MediaSource from blob: URLs and loads segments from the media host;
        # uploads go to the media host with PUT (connect-src).
        "Content-Security-Policy": (
            "default-src 'self'; "
            f"img-src 'self' data: {media}; "
            f"media-src 'self' blob: {media}; "
            f"connect-src 'self' {media}; "
            "worker-src 'self' blob:; style-src 'self'; script-src 'self'; "
            "frame-ancestors 'none'; base-uri 'self'; form-action 'self'"
        ),
    }


def wants_html(request: Request) -> bool:
    """Page navigations get an HTML error page; API, media and HTMX requests get JSON."""
    path = request.url.path
    if path.startswith(("/api/", "/static/")) or request.headers.get("HX-Request"):
        return False
    if path.startswith("/v/") and path.count("/") > 2:  # /v/<id>/hls/…, /chat, /events
        return False
    return "text/html" in request.headers.get("accept", "")


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        configure_logging(settings.log_format)
        redis: Any = Redis.from_url(settings.redis_url)
        arq = await create_pool(RedisSettings.from_dsn(settings.redis_url))
        storage = await Storage(settings).open()
        await storage.ensure_bucket(cors_origins=[origin(settings.public_base_url)])
        providers = build_providers(settings, load_whisper=False)
        app.state.redis = redis
        app.state.limiter = RateLimiter(redis)
        app.state.arq = arq
        app.state.storage = storage
        app.state.providers = providers
        app.state.enqueue = make_enqueue(arq)
        app.state.publish = make_publish(redis)
        try:
            yield
        finally:
            await providers.aclose()
            await storage.close()
            await arq.aclose()
            await redis.aclose()

    app = FastAPI(
        title="ClipMind", version=__version__, lifespan=lifespan, docs_url=None, redoc_url=None
    )
    app.state.settings = settings
    app.add_middleware(
        SessionMiddleware,
        secret_key=settings.session_secret.get_secret_value(),
        session_cookie="clipmind_session",
        max_age=settings.demo_user_ttl_hours * 3600,
        same_site="lax",
        https_only=settings.session_https_only,
    )
    headers = security_headers(settings)

    @app.middleware("http")
    async def add_security_headers(request: Request, call_next: Any) -> Response:
        response: Response = await call_next(request)
        for key, value in headers.items():
            response.headers.setdefault(key, value)
        if request.url.path.startswith("/static/"):
            response.headers.setdefault("Cache-Control", "public, max-age=3600")
        return response

    @app.get("/healthz", include_in_schema=False)
    async def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/readyz", include_in_schema=False)
    async def readyz(request: Request) -> dict[str, str]:
        async with get_engine().connect() as conn:
            await conn.execute(text("SELECT 1"))
        await request.app.state.redis.ping()
        return {"status": "ready"}

    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
    app.include_router(routes_api.router)
    app.include_router(routes_media.router)
    app.include_router(routes_pages.router)

    @app.exception_handler(HTTPException)
    async def http_error(request: Request, exc: HTTPException) -> Response:
        message = exc.detail if isinstance(exc.detail, str) else "Wystąpił błąd."
        if wants_html(request):
            from clipmind.web.templating import render

            if exc.status_code == 404 and message == "Not Found":
                message = "Nie ma takiej strony."
            return render(
                request,
                "error.html",
                {"status": exc.status_code, "message": message},
                status=exc.status_code,
            )
        return JSONResponse({"detail": message}, status_code=exc.status_code)

    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc: RequestValidationError) -> Response:
        return JSONResponse({"detail": "Niepoprawne dane żądania."}, status_code=422)

    return app
