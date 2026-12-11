"""Starlette + Uvicorn ASGI web server for the TechQA Agentic RAG live demo."""

from __future__ import annotations

import argparse
import asyncio
import json
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.middleware.cors import CORSMiddleware
from starlette.requests import Request
from starlette.responses import FileResponse, HTMLResponse, JSONResponse, StreamingResponse
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from backend.service import RAGDemoService, normalize_mode


REPO_ROOT = Path(__file__).resolve().parents[1]
FRONTEND_DIST_DIR = REPO_ROOT / "frontend" / "dist"


MISSING_BUILD_HTML = """<!doctype html>
<html lang="en">
<head><meta charset="utf-8"><title>TechQA Agentic RAG</title></head>
<body style="font-family:Inter,system-ui,sans-serif;padding:40px;color:#18181B;background:#F4F4F5;">
  <div style="max-width:560px;margin:0 auto;background:#fff;border:1px solid #E4E4E7;border-radius:6px;padding:24px;">
    <h1 style="font-size:16px;margin:0 0 8px;">TechQA Agentic RAG — React Frontend Not Built</h1>
    <p style="font-size:14px;color:#3F3F46;line-height:1.6;">
      Run <code>cd frontend &amp;&amp; npm install &amp;&amp; npm run build</code> to serve the React UI from port 8000,
      or run <code>npm run dev</code> inside <code>frontend/</code> and open <code>http://127.0.0.1:5173</code>.
    </p>
  </div>
</body>
</html>
"""


def _friendly_error(exc: Exception) -> str:
    name = type(exc).__name__
    msg = str(exc).strip()
    lower = f"{name} {msg}".lower()
    if "connection" in lower and ("postgres" in lower or "5433" in lower or "timeout" in lower or "refused" in lower):
        return (
            "Không kết nối được PostgreSQL (pgvector). "
            "Hãy chạy `docker compose up -d` rồi thử lại."
        )
    if "429" in msg or "resource_exhausted" in lower or "quota" in lower:
        return f"Gemini API đang chạm giới hạn quota: {msg}"
    if "gemini_api_key" in lower:
        return "Thiếu GEMINI_API_KEY trong file .env."
    return msg or name


def _format_sse(event_type: str, payload: dict[str, Any]) -> str:
    data = json.dumps(payload, ensure_ascii=False)
    return f"event: {event_type}\ndata: {data}\n\n"


def _parse_query_body(data: Any) -> tuple[str, str]:
    if not isinstance(data, dict):
        raise ValueError("Payload phải là JSON object gồm 'question' và 'mode'.")
    question = str(data.get("question") or "").strip()
    if not question:
        raise ValueError("Vui lòng nhập câu hỏi.")
    mode = normalize_mode(str(data.get("mode") or "agentic"))
    return mode, question


def create_app(
    service: RAGDemoService | None = None,
    *,
    device: str = "auto",
    auto_load: bool = True,
) -> Starlette:
    demo_service = service or RAGDemoService(device=device)

    @asynccontextmanager
    async def lifespan(_app: Starlette):
        if auto_load:
            demo_service.start_background_load()
        yield

    async def index(_request: Request) -> HTMLResponse | FileResponse:
        dist_index = FRONTEND_DIST_DIR / "index.html"
        if dist_index.is_file():
            return FileResponse(
                dist_index,
                media_type="text/html; charset=utf-8",
                headers={"Cache-Control": "no-store"},
            )
        return HTMLResponse(
            MISSING_BUILD_HTML,
            status_code=200,
            headers={"Cache-Control": "no-store"},
        )

    async def health(_request: Request) -> JSONResponse:
        status = await asyncio.to_thread(demo_service.health, recheck_db=True)
        return JSONResponse(status, headers={"Cache-Control": "no-store"})

    async def query_sync(request: Request) -> JSONResponse:
        try:
            body = await request.json()
            mode, question = _parse_query_body(body)
        except ValueError as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)
        except Exception:
            return JSONResponse({"error": "JSON đầu vào không hợp lệ."}, status_code=400)

        try:
            result = await asyncio.to_thread(demo_service.run_query, mode, question)
            return JSONResponse(result)
        except ValueError as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)
        except Exception as exc:
            return JSONResponse({"error": _friendly_error(exc)}, status_code=500)

    async def query_stream(request: Request) -> StreamingResponse | JSONResponse:
        try:
            body = await request.json()
            mode, question = _parse_query_body(body)
        except ValueError as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)
        except Exception:
            return JSONResponse({"error": "JSON đầu vào không hợp lệ."}, status_code=400)

        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[tuple[str, dict[str, Any]] | None] = asyncio.Queue()

        def worker() -> None:
            try:
                for event in demo_service.stream_query(mode, question):
                    event_type = str(event.get("type") or "message")
                    loop.call_soon_threadsafe(queue.put_nowait, (event_type, event))
            except Exception as exc:
                loop.call_soon_threadsafe(
                    queue.put_nowait,
                    ("error", {"type": "error", "error": _friendly_error(exc)}),
                )
            finally:
                loop.call_soon_threadsafe(queue.put_nowait, None)

        threading.Thread(target=worker, name="rag-query-stream", daemon=True).start()

        async def event_generator():
            while True:
                item = await queue.get()
                if item is None:
                    break
                event_type, payload = item
                yield _format_sse(event_type, payload)

        return StreamingResponse(
            event_generator(),
            media_type="text/event-stream; charset=utf-8",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    routes: list[Route | Mount] = [
        Route("/", index, methods=["GET"]),
        Route("/api/health", health, methods=["GET"]),
        Route("/api/query", query_sync, methods=["POST"]),
        Route("/api/query/stream", query_stream, methods=["POST"]),
    ]
    assets_dir = FRONTEND_DIST_DIR / "assets"
    if assets_dir.is_dir():
        routes.append(Mount("/assets", app=StaticFiles(directory=str(assets_dir)), name="assets"))

    middleware = [
        Middleware(
            CORSMiddleware,
            allow_origins=[
                "http://localhost:5173",
                "http://127.0.0.1:5173",
                "http://localhost:8000",
                "http://127.0.0.1:8000",
            ],
            allow_methods=["GET", "POST", "OPTIONS"],
            allow_headers=["*"],
        )
    ]
    return Starlette(routes=routes, lifespan=lifespan, middleware=middleware)


def main() -> None:
    parser = argparse.ArgumentParser(description="Chạy web demo TechQA Agentic RAG.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    args = parser.parse_args()

    import uvicorn

    app = create_app(device=args.device, auto_load=True)
    print(f"TechQA Agentic RAG Demo: http://{args.host}:{args.port} (device={args.device})", flush=True)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
