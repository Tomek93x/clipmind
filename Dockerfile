# syntax=docker/dockerfile:1

# --- assets: Tailwind CSS (scans the templates), htmx and hls.js; no Node in the final image ---
FROM node:24-alpine AS assets
WORKDIR /build
COPY package.json package-lock.json ./
RUN npm ci --no-audit --no-fund --loglevel=error
COPY scripts/copy-vendor.mjs ./scripts/
COPY src/clipmind/web ./src/clipmind/web
RUN npm run build

# --- build: the package and its dependencies in a virtualenv ---
FROM python:3.13-slim AS build
# 1 = include faster-whisper (local CPU transcription, ~150 MB more)
ARG WITH_WHISPER=1
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
RUN python -m venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH
WORKDIR /build
# Dependencies first, so a code change does not reinstall them (layer cache).
COPY pyproject.toml README.md ./
RUN mkdir -p src/clipmind && touch src/clipmind/__init__.py \
    && if [ "$WITH_WHISPER" = "1" ]; then pip install ".[whisper]"; else pip install .; fi \
    && pip uninstall -y clipmind
COPY src ./src
COPY --from=assets /build/src/clipmind/web/static/app.css ./src/clipmind/web/static/
COPY --from=assets /build/src/clipmind/web/static/vendor ./src/clipmind/web/static/vendor
RUN pip install --no-deps .

# --- runtime: virtualenv, ffmpeg, migrations ---
FROM python:3.13-slim AS runtime
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH=/opt/venv/bin:$PATH \
    HF_HOME=/tmp/hf \
    FORWARDED_ALLOW_IPS=127.0.0.1
RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*
# Fixed numeric UID/GID: Kubernetes runAsNonRoot can verify it without /etc/passwd.
RUN groupadd --system --gid 10001 app \
    && useradd --system --uid 10001 --gid app --home-dir /app --shell /usr/sbin/nologin app
WORKDIR /app
COPY --from=build /opt/venv /opt/venv
COPY alembic.ini ./
COPY migrations ./migrations
# Whisper model cache: an empty volume mounted here inherits this owner.
RUN mkdir -p /models && chown 10001:10001 /models
USER 10001:10001
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s --start-period=20s \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/healthz', timeout=2)"]
CMD ["uvicorn", "clipmind.main:app", "--host", "0.0.0.0", "--port", "8000", "--proxy-headers"]
