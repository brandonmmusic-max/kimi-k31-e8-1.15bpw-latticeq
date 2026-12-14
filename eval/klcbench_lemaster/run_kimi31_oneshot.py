#!/usr/bin/env python3
"""KLCBench one-shot ('raw') brief from Kimi-K3.1-Pro E8 1.15bpw on Flare."""

import json
import sys
import time
import urllib.request

out = sys.argv[1]
port = int(sys.argv[2]) if len(sys.argv) > 2 else 8012
prompt = open("/home/brandonmusic/KLC_SANDBOXES/klcbench/prompt/lemaster_prompt.txt", encoding="utf-8").read()
body = {
    "model": "Kimi-K3.1-Pro",
    "messages": [{"role": "user", "content": prompt}],
    "max_tokens": 131072,
    "stream": True,
    "stream_options": {"include_usage": True},
}
req = urllib.request.Request(
    f"http://127.0.0.1:{port}/v1/chat/completions",
    json.dumps(body).encode("utf-8"),
    {"Content-Type": "application/json"},
)
t0 = time.time()
first = first_answer = None
content = reasoning = ""
usage = finish = None
with urllib.request.urlopen(req, timeout=7200) as resp:
    for raw in resp:
        line = raw.decode("utf-8", "replace").strip()
        if not line.startswith("data:") or line == "data: [DONE]":
            continue
        ev = json.loads(line[5:])
        if ev.get("usage"):
            usage = ev["usage"]
        for ch in ev.get("choices") or []:
            d = ch.get("delta") or {}
            c = d.get("content") or ""
            r = d.get("reasoning_content") or d.get("reasoning") or ""
            if (c or r) and first is None:
                first = round(time.time() - t0, 2)
            if c and first_answer is None:
                first_answer = round(time.time() - t0, 2)
            content += c
            reasoning += r
            finish = ch.get("finish_reason") or finish

meta = dict(
    model="Kimi-K3.1-Pro-E8-1.15bpw (Flare v0.7.1 gb202-tp5-202612090047)",
    mode="raw",
    system_prompt=False,
    sampling="server default (temperature 1.0, top_p 0.95)",
    max_tokens=131072,
    seconds=round(time.time() - t0, 1),
    ttft=first,
    answer_starts_at_s=first_answer,
    finish=finish,
    usage=usage,
    answer_chars=len(content),
    answer_words=len(content.split()),
    reasoning_chars=len(reasoning),
)
open(out + ".md", "w", encoding="utf-8").write(content)
open(out + ".reasoning.txt", "w", encoding="utf-8").write(reasoning)
json.dump(meta, open(out + ".meta.json", "w", encoding="utf-8"), indent=1)
print(json.dumps(meta), flush=True)
