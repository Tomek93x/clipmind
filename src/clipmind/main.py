"""ASGI entry point: ``uvicorn clipmind.main:app``."""

from clipmind.web.app import create_app

app = create_app()
