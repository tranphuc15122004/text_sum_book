"""Zero-dependency Python stdlib ThreadingHTTPServer adapter for BookSumAPIService."""
from __future__ import annotations

import base64
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from src.api.worker import BookSumAPIService


def create_stdlib_http_server(
    service: BookSumAPIService,
    host: str = "127.0.0.1",
    port: int = 0,
) -> tuple[ThreadingHTTPServer, str]:
    """Start an HTTP server wrapping `BookSumAPIService` and return `(server, base_url)`."""

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _send(self, code: int, payload: dict[str, Any]) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path == "/health":
                self._send(200, {"status": "ok", "service": "booksum-v3"})
                return
            if self.path.startswith("/api/v1/jobs/"):
                jid = self.path.split("/")[-1]
                job = service.db.get_job(jid)
                if not job:
                    self._send(404, {"error": f"Job not found: {jid}"})
                    return
                self._send(200, job)
                return
            if self.path.startswith("/api/v1/batches/"):
                bid = self.path.split("/")[-1]
                batch = service.db.get_batch(bid)
                if not batch:
                    self._send(404, {"error": f"Batch not found: {bid}"})
                    return
                self._send(200, batch)
                return
            self._send(404, {"error": "Not found"})

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(length).decode("utf-8")) if length else {}

            try:
                if self.path == "/api/v1/books/upload":
                    if body.get("content_b64") is not None:
                        raw_bytes = base64.b64decode(body["content_b64"])
                    elif body.get("content") is not None:
                        raw_bytes = str(body["content"]).encode("utf-8")
                    else:
                        self._send(400, {"error": "Missing content_b64 or content"})
                        return
                    res = service.upload_book(
                        filename=body.get("filename", "book.txt"),
                        raw_bytes=raw_bytes,
                        title=body.get("title"),
                    )
                    self._send(201, res)
                    return

                if self.path == "/api/v1/jobs":
                    res = service.submit_jobs(
                        book_ids=body.get("book_ids"),
                        batch_id=body.get("batch_id"),
                        mode=body.get("mode", "sequential"),
                        query=body.get("query"),
                        custom_aspects=body.get("custom_aspects"),
                        target_words=body.get("target_words"),
                        spoiler_keywords=body.get("spoiler_keywords"),
                        use_agent=body.get("use_agent"),
                    )
                    self._send(202, res)
                    return

                if self.path == "/api/v1/summarize":
                    if body.get("content_b64") is not None:
                        raw_bytes = base64.b64decode(body["content_b64"])
                    else:
                        raw_bytes = str(body.get("content") or "").encode("utf-8")
                    res = service.summarize_sync(
                        filename=body.get("filename", "book.txt"),
                        raw_bytes=raw_bytes,
                        title=body.get("title"),
                        mode=body.get("mode", "sequential"),
                        query=body.get("query"),
                        custom_aspects=body.get("custom_aspects"),
                        target_words=body.get("target_words"),
                        spoiler_keywords=body.get("spoiler_keywords"),
                    )
                    self._send(200, res)
                    return

                self._send(404, {"error": "Not found"})
            except KeyError as exc:
                self._send(404, {"error": str(exc)})
            except ValueError as exc:
                self._send(400, {"error": str(exc)})

    server = ThreadingHTTPServer((host, port), Handler)
    bound_port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, f"http://{host}:{bound_port}"
