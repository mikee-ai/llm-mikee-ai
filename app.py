"""llm.mikee.ai — authenticated public gateway in front of local Ollama.

Transparent reverse proxy to Ollama (127.0.0.1:11434) that:
  * requires an API key (Authorization: Bearer <key>  OR  X-API-Key: <key>)
  * passes through both the native /api/* and OpenAI-compatible /v1/* surfaces
  * streams responses (NDJSON / SSE) without buffering
  * blocks destructive model-management endpoints from the public surface
"""
import os

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse
from starlette.background import BackgroundTask

OLLAMA = "http://127.0.0.1:11434"
API_KEY = os.environ["LLM_API_KEY"]

# Endpoints that pull/delete/modify models — disabled on the public gateway.
BLOCKED = ("/api/delete", "/api/pull", "/api/push", "/api/create", "/api/copy", "/api/blobs")

# No read timeout: long generations / streaming chats must not be cut off.
client = httpx.AsyncClient(base_url=OLLAMA, timeout=httpx.Timeout(None, connect=10.0))
app = FastAPI(title="llm.mikee.ai Ollama gateway", docs_url=None, redoc_url=None)


def authorized(request: Request) -> bool:
    auth = request.headers.get("authorization", "")
    token = auth[7:].strip() if auth[:7].lower() == "bearer " else request.headers.get("x-api-key", "")
    return bool(token) and token == API_KEY


@app.get("/healthz")
async def healthz():
    return {"ok": True}


@app.api_route("/{path:path}", methods=["GET", "POST", "PUT", "DELETE", "HEAD", "OPTIONS"])
async def proxy(path: str, request: Request):
    if not authorized(request):
        return JSONResponse({"error": "unauthorized"}, status_code=401,
                            headers={"WWW-Authenticate": "Bearer"})

    full_path = "/" + path
    if any(full_path == b or full_path.startswith(b + "/") for b in BLOCKED):
        return JSONResponse({"error": "endpoint disabled on public gateway"}, status_code=403)

    # Drop hop-by-hop / auth / encoding headers; force identity so raw stream == bytes.
    drop = {"host", "authorization", "x-api-key", "content-length",
            "connection", "accept-encoding"}
    fwd_headers = {k: v for k, v in request.headers.items() if k.lower() not in drop}

    upstream = client.build_request(
        request.method, full_path,
        params=request.query_params,
        content=await request.body(),
        headers=fwd_headers,
    )
    resp = await client.send(upstream, stream=True)

    drop_resp = {"content-length", "content-encoding", "transfer-encoding", "connection"}
    resp_headers = {k: v for k, v in resp.headers.items() if k.lower() not in drop_resp}
    return StreamingResponse(
        resp.aiter_raw(),
        status_code=resp.status_code,
        headers=resp_headers,
        background=BackgroundTask(resp.aclose),
    )
