#!/usr/bin/env python3
"""Transparent streaming proxy from KLC backend / KLCBench judge (:18962) to Kimi Flare (:8012).

Strips Flare-fixed sampling parameters (temperature, top_p, top_k, min_p, repetition_penalty,
presence_penalty, frequency_penalty, store) so Kimi's signed core defaults (temperature=1.0,
top_p=0.95) are used cleanly without HTTP 400 rejections. Never swallows or hides HTTP 500s.
"""

import json
import sys
import time
import aiohttp
from aiohttp import web

PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 18962
BACKEND = sys.argv[2].rstrip("/") if len(sys.argv) > 2 else "http://127.0.0.1:8012"

STRIP_FIELDS = (
    "temperature",
    "top_p",
    "top_k",
    "min_p",
    "repetition_penalty",
    "presence_penalty",
    "frequency_penalty",
    "store",
)
HOP = {
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailers",
    "transfer-encoding",
    "upgrade",
    "content-length",
    "host",
    "content-encoding",
}


async def handle(request: web.Request) -> web.StreamResponse:
    t0 = time.perf_counter()
    body = await request.read()
    if request.method == "POST" and request.path.endswith(("/chat/completions", "/responses")):
        try:
            obj = json.loads(body)
            for k in STRIP_FIELDS:
                obj.pop(k, None)
            # KLC's glm-5.3 profile may send reasoning_effort="high"; map cleanly to Kimi's "max"
            if obj.get("reasoning_effort") == "high":
                obj["reasoning_effort"] = "max"
            ctk = obj.get("chat_template_kwargs")
            if isinstance(ctk, dict) and ctk.get("reasoning_effort") == "high":
                ctk["reasoning_effort"] = "max"
            body = json.dumps(obj).encode("utf-8")
        except ValueError:
            pass
    headers = {k: v for k, v in request.headers.items() if k.lower() not in HOP}
    async with request.app["session"].request(
        request.method, BACKEND + request.path_qs, headers=headers, data=body
    ) as r:
        resp = web.StreamResponse(
            status=r.status,
            headers={k: v for k, v in r.headers.items() if k.lower() not in HOP},
        )
        await resp.prepare(request)
        async for chunk in r.content.iter_any():
            await resp.write(chunk)
        await resp.write_eof()
        dt = time.perf_counter() - t0
        print(
            f"[klc-proxy] {time.strftime('%H:%M:%S')} {request.method} {request.path} -> HTTP {r.status} ({dt:.2f}s)",
            flush=True,
        )
        return resp


async def on_start(app: web.Application) -> None:
    app["session"] = aiohttp.ClientSession(
        connector=aiohttp.TCPConnector(limit=0),
        timeout=aiohttp.ClientTimeout(total=None, sock_read=None),
        auto_decompress=False,
    )


async def on_stop(app: web.Application) -> None:
    await app["session"].close()


app = web.Application(client_max_size=1 << 30)
app.router.add_route("*", "/{tail:.*}", handle)
app.on_startup.append(on_start)
app.on_cleanup.append(on_stop)
web.run_app(app, host="127.0.0.1", port=PORT, print=None)
