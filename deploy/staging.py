"""HTTP and WebSocket entry point for the public, single-container demo."""

import os
import re
import secrets
from pathlib import Path
from tempfile import TemporaryDirectory

from fastapi import FastAPI, HTTPException, Request, WebSocket
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from loguru import logger
from pipecat.runner.types import WebSocketRunnerArguments

from bot import WEB, bot, control_catalog, valid_tuning
from tyto_demo import history

app = FastAPI(openapi_url=None)
app.mount("/web", StaticFiles(directory=WEB), name="web")
INDEX = (WEB / "index.html").read_text().replace("<html ", '<html data-transport="websocket" ', 1)
STORE = TemporaryDirectory(prefix="tyto-stg-")
COOKIE = "tyto_browser"
MAX_CALLS = 3
ACTIVE: set[Path] = set()
NO_CACHE = {"Cache-Control": "private, no-store"}


def browser(connection) -> str | None:
    token = connection.cookies.get(COOKIE, "")
    if re.fullmatch(r"[0-9a-f]{48}", token):
        return token


@app.get("/")
async def index(request: Request):
    response = HTMLResponse(INDEX, headers=NO_CACHE)
    if not browser(request):
        response.set_cookie(COOKIE, secrets.token_hex(24), httponly=True, samesite="strict",
                            secure=bool(os.environ.get("STAGING_ORIGIN")) or request.url.scheme == "https")
    return response


@app.get("/api/controls")
async def controls():
    return control_catalog(hosted=True)


@app.get("/api/calls")
async def calls(request: Request):
    token = browser(request)
    calls = history.list_calls(Path(STORE.name) / token) if token else []
    return JSONResponse(calls, headers=NO_CACHE)


@app.get("/recordings/{call_id}.wav")
async def recording(call_id: str, request: Request):
    token = browser(request)
    path = history.audio_path(call_id, Path(STORE.name) / token) if token else None
    if not path:
        raise HTTPException(404)
    return FileResponse(path, media_type="audio/wav", headers=NO_CACHE)


@app.websocket("/ws")
async def call(ws: WebSocket, agent: str = "cascade", tyto_acts: bool = True):
    token = browser(ws)
    origin = os.environ.get("STAGING_ORIGIN") or f"http://{ws.headers.get('host')}"
    # Modal publishes the app at its standard and regional URL.
    allowed = {origin, origin.replace(".modal.run", ".us-east.modal.run")}
    if not token or ws.headers.get("origin") not in allowed or agent not in ("cascade", "live"):
        return await ws.close(code=1008)
    await ws.accept()
    directory = Path(STORE.name) / token
    if directory in ACTIVE or len(ACTIVE) >= MAX_CALLS:
        await ws.send_json({"type": "error", "text": "The demo is busy. Try again in a moment."})
        return await ws.close()
    ACTIVE.add(directory)
    try:
        body = {"agent": agent, "tyto_acts": tyto_acts}
        if tuning := valid_tuning(ws.query_params, live=agent == "live"):
            body["tuning"] = tuning
        args = WebSocketRunnerArguments(websocket=ws, transport_type="websocket", body=body)
        await bot(args, recordings=directory)
    except Exception as exc:
        logger.error("Staging call failed ({})", type(exc).__name__)
        raise
    finally:
        ACTIVE.discard(directory)
        # Keep storage bounded even while the public app is warm.
        for old in sorted(Path(STORE.name).glob("*/*.wav"), key=lambda p: p.stat().st_mtime)[:-40]:
            if old.parent not in ACTIVE:
                old.with_suffix(".json").unlink(missing_ok=True)
                old.unlink(missing_ok=True)
