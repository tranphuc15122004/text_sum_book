"""CLI entrypoint to launch the BookSum v3.5 REST API server (FastAPI/uvicorn or stdlib)."""
from __future__ import annotations

import argparse
import signal
import sys
import threading
from pathlib import Path

from src.api.http_server import create_stdlib_http_server
from src.api.worker import BookSumAPIService
from src.core.config import BookSumV3Config


def _has_fastapi_uvicorn() -> bool:
    try:
        import fastapi  # noqa: F401
        import uvicorn  # noqa: F401
        return True
    except ImportError:
        return False


def serve(
    *,
    config_path: Path | None = None,
    host: str = "0.0.0.0",
    port: int = 8000,
    backend: str = "auto",
) -> None:
    cfg = BookSumV3Config.from_yaml(config_path) if config_path else BookSumV3Config()
    use_fastapi = (backend == "fastapi") or (backend == "auto" and _has_fastapi_uvicorn())

    if use_fastapi:
        import uvicorn
        from src.api.app import create_fastapi_app

        app = create_fastapi_app(config_path=config_path)
        print(f"[BookSum v3.5] Starting FastAPI/uvicorn on http://{host}:{port} (think={cfg.think_server}, agent={cfg.agent_server})")
        uvicorn.run(app, host=host, port=port, log_level="info")
        return

    svc = BookSumAPIService(
        cfg,
        db_path=cfg.index_cache_dir / "booksum_api.db",
        storage_dir=cfg.index_cache_dir / "uploads",
    )
    server, url = create_stdlib_http_server(svc, host=host, port=port)
    print(f"[BookSum v3.5] Starting stdlib HTTP server on {url} (think={cfg.think_server}, agent={cfg.agent_server})")

    stop_event = threading.Event()

    def _handle_sig(_signum: int, _frame: object) -> None:
        stop_event.set()

    signal.signal(signal.SIGINT, _handle_sig)
    signal.signal(signal.SIGTERM, _handle_sig)
    try:
        stop_event.wait()
    finally:
        server.shutdown()
        server.server_close()


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, default=None, help="Path to YAML config (e.g. configs/b200_vllm.yaml)")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--backend", choices=["auto", "fastapi", "stdlib"], default="auto")
    args = ap.parse_args(argv)
    serve(config_path=args.config, host=args.host, port=args.port, backend=args.backend)


if __name__ == "__main__":
    main(sys.argv[1:])
