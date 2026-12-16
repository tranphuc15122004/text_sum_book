"""ASGI entrypoint for `uvicorn src.api.asgi:app` using `BOOKSUM_CONFIG` env var."""
from __future__ import annotations

import os

from src.api.app import create_fastapi_app

app = create_fastapi_app(config_path=os.getenv("BOOKSUM_CONFIG"))
