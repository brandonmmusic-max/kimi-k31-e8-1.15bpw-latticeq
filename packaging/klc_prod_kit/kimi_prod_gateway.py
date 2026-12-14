#!/usr/bin/env python3
"""Production HTTP/SSE compatibility gateway for signed Flare Kimi-K3.1-Pro (:8000 -> :8009).

Responsibilities:
- Advertise both `Kimi-K3.1-Pro` and legacy `klc-v4.1-flash` on `/v1/models` and rewrite
  incoming `klc-v4.1-flash` requests to `Kimi-K3.1-Pro` so existing KLC consumer units work
  without modification.
- Strip per-request sampling override fields disallowed by the signed Flare core
  (`temperature`, `top_p`, `top_k`, `min_p`, `repetition_penalty`, `presence_penalty`,
  `frequency_penalty`, `store`) so legacy callers never trigger HTTP 400.
- Normalize thinking controls: when `chat_template_kwargs.enable_thinking` is False (or
  `reasoning_effort` is "none"), enforce `reasoning_effort="none"` and remove conflicting
  `chat_template_kwargs.reasoning_effort`; map `reasoning_effort="high"` to `"max"`.
- Automatically retry transient Flare XTML parser HTTP 500 errors (up to 2 retries before
  response headers are sent to the client).
- Proxy `/health`, `/health/ready`, `/metrics`, `/v1/models`, and OpenAI streaming/non-streaming
  endpoints with zero request-timeout clipping for long-context document generation.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import time
from aiohttp import ClientSession, ClientTimeout, TCPConnector, web

LISTEN_HOST = os.environ.get("KIMI_GW_HOST", "127.0.0.1")
LISTEN_PORT = int(os.environ.get("KIMI_GW_PORT", "8000"))
UPSTREAM_URL = os.environ.get("KIMI_UPSTREAM_URL", "http://127.0.0.1:8009").rstrip("/")
CANONICAL_MODEL = os.environ.get("KIMI_CANONICAL_MODEL", "Kimi-K3.1-Pro")
MODEL_ALIASES = tuple(
    m.strip()
    for m in os.environ.get("KIMI_MODEL_ALIASES", "klc-v4.1-flash,Kimi-K3.1-Pro").split(",")
    if m.strip()
)
XTML_MAX_RETRIES = int(os.environ.get("KIMI_XTML_RETRIES", "2"))

STRIP_SAMPLING_KEYS = (
    "temperature",
    "top_p",
    "top_k",
    "min_p",
    "repetition_penalty",
    "presence_penalty",
    "frequency_penalty",
    "store",
)

HOP_BY_HOP = frozenset({
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailers",
    "transfer-encoding",
    "upgrade",
    "host",
    "content-length",
})


def rewrite_chat_payload(payload: dict) -> dict:
    """Normalize an OpenAI chat/responses payload for signed Flare Kimi-K3.1-Pro."""
    out = dict(payload)

    # Map legacy consumer aliases to the served Flare model name.
    model = out.get("model")
    if isinstance(model, str) and (model in MODEL_ALIASES or model.startswith("klc-")):
        out["model"] = CANONICAL_MODEL

    # Signed Flare Kimi enforces default sampling (temperature=1.0, top_p=0.95).
    for key in STRIP_SAMPLING_KEYS:
        out.pop(key, None)

    ctk = out.get("chat_template_kwargs")
    thinking_disabled = False
    if isinstance(ctk, dict):
        ctk = dict(ctk)
        if ctk.get("enable_thinking") is False or ctk.get("thinking") is False:
            thinking_disabled = True
            ctk["enable_thinking"] = False
            ctk.pop("thinking", None)
            ctk.pop("reasoning_effort", None)
        else:
            if ctk.get("reasoning_effort") == "high":
                ctk["reasoning_effort"] = "max"
            if "thinking" in ctk and "enable_thinking" not in ctk:
                ctk["enable_thinking"] = bool(ctk.pop("thinking"))
        out["chat_template_kwargs"] = ctk

    re_top = out.get("reasoning_effort")
    if thinking_disabled or re_top == "none":
        out["reasoning_effort"] = "none"
    elif re_top == "high":
        out["reasoning_effort"] = "max"

    return out


def is_retryable_xtml_error(status: int, body_bytes: bytes) -> bool:
    if status != 500:
        return False
    low = body_bytes.decode("utf-8", errors="ignore").lower()
    return "xtml" in low


async def handle_models(request: web.Request) -> web.Response:
    session: ClientSession = request.app["session"]
    try:
        async with session.get(f"{UPSTREAM_URL}/v1/models", timeout=ClientTimeout(total=10)) as resp:
            raw = await resp.read()
            if resp.status != 200:
                return web.Response(status=resp.status, body=raw, content_type=resp.content_type)
            data = json.loads(raw)
    except Exception as exc:
        return web.json_response({"error": f"upstream unavailable: {exc}"}, status=503)

    items = list(data.get("data") or [])
    existing_ids = {item.get("id") for item in items if isinstance(item, dict)}
    template = dict(items[0]) if items and isinstance(items[0], dict) else {
        "object": "model",
        "created": int(time.time()),
        "owned_by": "flare",
    }
    for alias in MODEL_ALIASES:
        if alias not in existing_ids:
            entry = dict(template)
            entry["id"] = alias
            items.append(entry)
            existing_ids.add(alias)
    data["data"] = items
    return web.json_response(data)


async def handle_proxy(request: web.Request) -> web.StreamResponse:
    session: ClientSession = request.app["session"]
    path_qs = request.rel_url.path_qs
    target_url = f"{UPSTREAM_URL}{path_qs}"
    method = request.method
    raw_body = await request.read()

    is_json_gen = (
        method == "POST"
        and request.path in ("/v1/chat/completions", "/v1/responses", "/v1/completions")
        and bool(raw_body)
    )
    is_stream_req = False
    if is_json_gen:
        try:
            parsed = json.loads(raw_body)
            if isinstance(parsed, dict):
                is_stream_req = bool(parsed.get("stream", False))
                rewritten = rewrite_chat_payload(parsed)
                raw_body = json.dumps(rewritten).encode("utf-8")
        except Exception:
            pass

    fwd_headers = {
        k: v for k, v in request.headers.items()
        if k.lower() not in HOP_BY_HOP
    }
    if is_json_gen:
        fwd_headers["Content-Type"] = "application/json"

    t0 = time.monotonic()
    max_attempts = 1 + (XTML_MAX_RETRIES if is_json_gen else 0)

    for attempt in range(1, max_attempts + 1):
        try:
            async with session.request(
                method,
                target_url,
                headers=fwd_headers,
                data=raw_body if raw_body else None,
            ) as upstream:
                if upstream.status == 500 and attempt < max_attempts:
                    err_body = await upstream.read()
                    if is_retryable_xtml_error(upstream.status, err_body):
                        print(
                            f"[kimi-gw] retrying transient XTML 500 ({attempt}/{max_attempts}) on {request.path}",
                            file=sys.stderr,
                            flush=True,
                        )
                        await asyncio.sleep(0.25 * attempt)
                        continue
                    resp_headers = {
                        k: v for k, v in upstream.headers.items()
                        if k.lower() not in HOP_BY_HOP
                    }
                    return web.Response(status=upstream.status, headers=resp_headers, body=err_body)

                resp_headers = {
                    k: v for k, v in upstream.headers.items()
                    if k.lower() not in HOP_BY_HOP
                }
                if is_stream_req or "text/event-stream" in upstream.headers.get("Content-Type", ""):
                    stream_resp = web.StreamResponse(status=upstream.status, headers=resp_headers)
                    await stream_resp.prepare(request)
                    async for chunk in upstream.content.iter_any():
                        if chunk:
                            await stream_resp.write(chunk)
                    await stream_resp.write_eof()
                    elapsed = time.monotonic() - t0
                    if request.path != "/health":
                        print(
                            f"[kimi-gw] {method} {request.path} -> HTTP {upstream.status} stream ({elapsed:.2f}s)",
                            flush=True,
                        )
                    return stream_resp

                body = await upstream.read()
                elapsed = time.monotonic() - t0
                if request.path not in ("/health", "/metrics"):
                    print(
                        f"[kimi-gw] {method} {request.path} -> HTTP {upstream.status} ({elapsed:.2f}s)",
                        flush=True,
                    )
                return web.Response(status=upstream.status, headers=resp_headers, body=body)
        except Exception as exc:
            if attempt < max_attempts and not is_stream_req:
                await asyncio.sleep(0.5)
                continue
            return web.json_response({"error": f"gateway error: {exc}"}, status=502)

    return web.json_response({"error": "upstream retries exhausted"}, status=502)


async def on_startup(app: web.Application) -> None:
    connector = TCPConnector(limit=128, keepalive_timeout=60)
    app["session"] = ClientSession(
        connector=connector,
        timeout=ClientTimeout(total=None, sock_connect=15, sock_read=None),
    )


async def on_cleanup(app: web.Application) -> None:
    await app["session"].close()


def create_app() -> web.Application:
    app = web.Application(client_max_size=128 * 1024 * 1024)
    app.on_startup.append(on_startup)
    app.on_cleanup.append(on_cleanup)
    app.router.add_get("/v1/models", handle_models)
    app.router.add_route("*", "/{tail:.*}", handle_proxy)
    return app


if __name__ == "__main__":
    print(
        f"[kimi-gw] listening on http://{LISTEN_HOST}:{LISTEN_PORT} -> {UPSTREAM_URL} "
        f"(canonical={CANONICAL_MODEL}, aliases={','.join(MODEL_ALIASES)})",
        flush=True,
    )
    web.run_app(create_app(), host=LISTEN_HOST, port=LISTEN_PORT, print=None)
