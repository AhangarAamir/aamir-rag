"""AgentOS FastAPI runtime: exposes ingest and query agents, plus the query UI.

The corpus index is data/index.db (legal_rag.index). /files/<path> serves the
corpus files for References when the Document Center base URLs are empty.

Folder access (legal_rag.access): the client sends the user's email as user_id
on POST /agents/query-agent/runs; the tools filter documents by that user.
If CLIENT_API_KEY is set, /agents/* and /sessions* need the X-API-Key header.

Run: `uv run python agent_os.py`  or  `uv run python main.py os`

Build the UI first: `cd ui && npm install && npm run build`
Then open http://127.0.0.1:8000 (or HOST:PORT from .env)
"""

from __future__ import annotations

import hmac
from pathlib import Path

from agno.db.sqlite import SqliteDb
from agno.os import AgentOS
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from legal_rag import access
from legal_rag.config import (
    CLIENT_API_KEY,
    CORPUS_DIR,
    CORS_ALLOWED_ORIGINS,
    DATA_DIR,
    HOST,
    PORT,
    require_api_key,
)
from legal_rag.agents.ingest import build_ingest_agent
from legal_rag.learning.api import router as learning_router
from legal_rag.observability.api import router as observability_router
from legal_rag.agents.query import build_query_agent

require_api_key()

UI_DIST = Path(__file__).resolve().parents[1] / "ui" / "dist"
UI_INDEX = UI_DIST / "index.html"
UI_ASSETS = UI_DIST / "assets"

base_app = FastAPI(title="Legal RAG Query UI")
base_app.include_router(observability_router)
base_app.include_router(learning_router)

_PROTECTED_PREFIXES = ("/agents", "/sessions")


@base_app.middleware("http")
async def client_api_key(request: Request, call_next):
    """Require X-API-Key on the agent and session APIs when CLIENT_API_KEY is set.

    user_id decides which folders a user can read, so only the client's backend
    (which knows the key) should be able to choose it.
    """
    if CLIENT_API_KEY and request.method != "OPTIONS" and request.url.path.startswith(_PROTECTED_PREFIXES):
        sent = request.headers.get("x-api-key", "")
        if not hmac.compare_digest(sent.encode(), CLIENT_API_KEY.encode()):
            return JSONResponse({"detail": "Invalid or missing X-API-Key."}, status_code=401)
    return await call_next(request)


def _spa_index():
    if UI_INDEX.is_file():
        return FileResponse(UI_INDEX)
    return HTMLResponse(
        "<!doctype html><html><body style='font-family:sans-serif;padding:2rem'>"
        "<p>Query UI is not built.</p>"
        "<p>Run <code>npm install &amp;&amp; npm run build</code> in <code>ui/</code>, "
        "then restart AgentOS.</p></body></html>",
        status_code=503,
    )


@base_app.get("/files/{path:path}", include_in_schema=False)
def corpus_file(path: str, user_id: str = ""):
    corpus = CORPUS_DIR.resolve()
    target = (corpus / path).resolve()
    if corpus not in target.parents or not target.is_file():
        raise HTTPException(status_code=404, detail="File not found.")
    # Same answer as a missing file, so the folder layout is not revealed.
    if not access.can_access(user_id or None, target.relative_to(corpus).as_posix()):
        raise HTTPException(status_code=404, detail="File not found.")
    media = "application/pdf" if target.suffix.lower() == ".pdf" else "text/plain; charset=utf-8"
    return FileResponse(target, media_type=media, content_disposition_type="inline")


@base_app.get("/", include_in_schema=False)
async def query_ui():
    return _spa_index()


@base_app.get("/observability", include_in_schema=False)
@base_app.get("/observability/", include_in_schema=False)
async def observability_ui():
    return _spa_index()


@base_app.get("/learning", include_in_schema=False)
@base_app.get("/learning/", include_in_schema=False)
async def learning_ui():
    return _spa_index()


if UI_ASSETS.is_dir():
    base_app.mount("/assets", StaticFiles(directory=str(UI_ASSETS)), name="ui-assets")
else:

    @base_app.get("/assets/{asset_path:path}", include_in_schema=False)
    async def query_ui_assets(asset_path: str):
        target = (UI_ASSETS / asset_path).resolve()
        if UI_ASSETS.resolve() not in target.parents or not target.is_file():
            raise HTTPException(status_code=404, detail="UI asset not found")
        return FileResponse(target)


ingest_agent = build_ingest_agent()
query_agent = build_query_agent()

agent_os = AgentOS(
    id="legal-rag-os",
    name="Legal RAG AgentOS",
    description="Ingest agent indexes contracts into data/index.db; query agent researches them with tools.",
    agents=[ingest_agent, query_agent],
    db=SqliteDb(id="agentos-db", db_file=str(DATA_DIR / "agentos.db")),
    base_app=base_app,
    on_route_conflict="preserve_base_app",
    cors_allowed_origins=CORS_ALLOWED_ORIGINS or ["https://cors-disabled.invalid"],
)
app = agent_os.get_app()


if __name__ == "__main__":
    agent_os.serve(app="legal_rag.server:app", reload=True, host=HOST, port=PORT)
