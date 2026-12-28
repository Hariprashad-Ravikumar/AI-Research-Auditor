"""The viewer's web server. Recorded runs by default, new questions with `--live`."""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable, Iterator
from pathlib import Path
from threading import Lock
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .cli import STATUS
from .graph import Auditor, _cost
from .pipeline import ROOT

VIEWER = Path(__file__).parent / "viewer"
RUNS = ROOT / "data/viewer/runs.json"


class Question(BaseModel):
    question: str = Field(min_length=3, max_length=1000)


def create_app(*, live: bool = False, auditor: Auditor | None = None, runs: Path = RUNS) -> FastAPI:
    app = FastAPI(title="AI Research Auditor", docs_url=None, redoc_url=None, openapi_url=None)
    busy = Lock()
    if live and auditor is None:
        from .pipeline import build, load_store

        auditor = build(load_store())

    @app.middleware("http")
    async def headers(request: Request, call_next: Callable[[Request], Awaitable[Response]]) -> Response:
        r = await call_next(request)
        # Documents are untrusted. Even if one got markup onto the page, no script of its own could run.
        r.headers["Content-Security-Policy"] = (
            "default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self' data:; connect-src 'self'; "
            "base-uri 'none'; form-action 'self'; frame-ancestors 'none'"
        )
        r.headers["X-Content-Type-Options"] = "nosniff"
        r.headers["Referrer-Policy"] = "no-referrer"
        return r

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        return {"ok": True, "live": auditor is not None, "model": auditor.llm.name if auditor else None}

    @app.get("/data/runs.json")
    def recorded() -> Response:
        if not runs.exists():
            return Response('{"questions":[],"runs":{},"passages":{},"papers":{}}', media_type="application/json")
        return FileResponse(runs, media_type="application/json")

    @app.post("/api/ask")
    def ask(q: Question, request: Request) -> StreamingResponse:
        if auditor is None:
            raise HTTPException(409, "Start the server with --live to ask new questions.")
        if request.headers.get("sec-fetch-site", "same-origin") not in ("same-origin", "none"):
            raise HTTPException(403, "Questions can only come from this page.")
        if not busy.acquire(blocking=False):
            raise HTTPException(429, "One question at a time. The last one is still running.")

        def lines() -> Iterator[str]:
            try:
                state: dict[str, Any] = {}
                for node, update in auditor.stream(q.question):
                    state.update(update)
                    if node in STATUS:
                        yield json.dumps({"step": node, "note": STATUS[node]}) + "\n"
                out = state["answer"] | {"trace": state["trace"], "cost": _cost(state["trace"], 0)}
                yield json.dumps({"answer": out}, ensure_ascii=False) + "\n"
            except Exception as e:
                yield json.dumps({"error": f"{type(e).__name__}: {e}"}) + "\n"
            finally:
                busy.release()

        return StreamingResponse(lines(), media_type="application/x-ndjson")

    app.mount("/", StaticFiles(directory=VIEWER, html=True), name="viewer")
    return app
