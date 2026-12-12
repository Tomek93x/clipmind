"""Jinja2 environment and the filters the templates use."""

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from fastapi import Request, Response
from fastapi.templating import Jinja2Templates
from markupsafe import Markup

from clipmind import __version__
from clipmind.media import format_ts
from clipmind.models import StepStatus, VideoStatus
from clipmind.pipeline import graph

TEMPLATES_DIR = Path(__file__).parent / "templates"

VIDEO_STATUS = {
    VideoStatus.UPLOADING: ("Wgrywanie", "bg-slate-100 text-slate-700 ring-slate-300 dark:bg-slate-800 dark:text-slate-300 dark:ring-slate-600"),
    VideoStatus.PROCESSING: ("Przetwarzanie", "bg-amber-50 text-amber-800 ring-amber-300 dark:bg-amber-950 dark:text-amber-200 dark:ring-amber-800"),
    VideoStatus.READY: ("Gotowy", "bg-emerald-50 text-emerald-800 ring-emerald-300 dark:bg-emerald-950 dark:text-emerald-200 dark:ring-emerald-800"),
    VideoStatus.FAILED: ("Błąd", "bg-rose-50 text-rose-800 ring-rose-300 dark:bg-rose-950 dark:text-rose-200 dark:ring-rose-800"),
}  # fmt: skip

STEP_STATUS = {
    StepStatus.PENDING: "Oczekuje",
    StepStatus.QUEUED: "W kolejce",
    StepStatus.RUNNING: "W toku",
    StepStatus.RETRYING: "Ponawianie",
    StepStatus.SUCCEEDED: "Gotowe",
    StepStatus.FAILED: "Błąd",
    StepStatus.SKIPPED: "Pominięto",
}


def ts(value: float | None) -> str:
    return format_ts(value or 0)


def filesize(value: int | None) -> str:
    if not value:
        return "—"
    size = float(value)
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024 or unit == "GB":
            return f"{size:.0f} {unit}" if unit in ("B", "KB") else f"{size:.1f} {unit}"
        size /= 1024
    return f"{size:.1f} GB"  # pragma: no cover


def ago(value: datetime | None) -> str:
    if value is None:
        return ""
    seconds = (datetime.now(UTC) - value).total_seconds()
    if seconds < 60:
        return "przed chwilą"
    if seconds < 3600:
        return f"{int(seconds // 60)} min temu"
    if seconds < 86_400:
        return f"{int(seconds // 3600)} godz. temu"
    return value.strftime("%d.%m.%Y")


def expires_in(value: datetime | None) -> str:
    if value is None:
        return ""
    hours = int((value - datetime.now(UTC)).total_seconds() // 3600)
    if hours < 1:
        return "mniej niż godzinę"
    return f"{hours} {hours_word(hours)}"


def hours_word(n: int) -> str:
    """Polish plural after "za": 1 godzinę, 2–4 godziny (but 12–14 godzin), 5+ godzin."""
    if n == 1:
        return "godzinę"
    if n % 10 in (2, 3, 4) and n % 100 not in (12, 13, 14):
        return "godziny"
    return "godzin"


def tojson_script(value: Any) -> Markup:
    """JSON for a ``<script type="application/json">`` block (no ``</script>`` breakout)."""
    text = json.dumps(value, ensure_ascii=False, default=str)
    text = text.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    return Markup(text)


templates = Jinja2Templates(directory=str(TEMPLATES_DIR))
env = templates.env
env.filters.update(
    ts=ts, filesize=filesize, ago=ago, expires_in=expires_in, json_script=tojson_script
)
env.globals.update(
    VIDEO_STATUS=VIDEO_STATUS,
    STEP_STATUS=STEP_STATUS,
    STEP_LABELS={s.name: s.label for s in graph.STEPS},
    version=__version__,
)


def render(
    request: Request, name: str, context: dict[str, Any] | None = None, status: int = 200
) -> Response:
    from clipmind.web.deps import csrf_token

    ctx: dict[str, Any] = {
        "request": request,
        "csrf_token": csrf_token(request),
        "user": getattr(request.state, "user", None),
        "path": request.url.path,
        "settings": request.app.state.settings,
    }
    ctx.update(context or {})
    response: Response = templates.TemplateResponse(request, name, ctx, status_code=status)
    return response
