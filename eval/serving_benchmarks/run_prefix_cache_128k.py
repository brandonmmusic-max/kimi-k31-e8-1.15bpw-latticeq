#!/usr/bin/env python3
"""Measure 128K cold prefill, VRAM prefix hit, and Host RAM ZKV1 restore hit latency."""

from __future__ import annotations

import argparse
import json
import re
import time
import urllib.request
from pathlib import Path


ANCHOR_CODE = "ZKV1-ANCHOR-94721"


def build_128k_prompt(tag: str, n_lines: int) -> str:
    header = (
        f"Prefix-cache verification archive ({tag}). "
        f"Control code for this archive is {ANCHOR_CODE}.\n"
    )
    lines = [
        f"Entry {i:05d} ({tag}): Routine verification ledger row without control code; "
        "continue scanning archive records deterministically.\n"
        for i in range(n_lines)
    ]
    return header + "".join(lines)


def fetch_metrics(base_url: str) -> dict[str, float]:
    text = urllib.request.urlopen(f"{base_url.rstrip('/')}/metrics", timeout=30).read().decode("utf-8")
    out: dict[str, float] = {}
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        m = re.match(r"^([a-zA-Z_:][a-zA-Z0-9_:]*(?:\{[^}]*\})?)\s+([-+0-9.eE]+)$", line.strip())
        if m:
            out[m.group(1)] = float(m.group(2))
    return out


def sum_metric(metrics: dict[str, float], prefix: str) -> float:
    return sum(v for k, v in metrics.items() if k == prefix or k.startswith(prefix + "{"))


def stream_once(base_url: str, model: str, prompt: str, max_tokens: int = 32) -> dict:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "reasoning_effort": "low",
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/chat/completions",
        data=json.dumps(body, separators=(",", ":")).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    t_first = None
    content_parts = []
    reasoning_parts = []
    usage = {}
    finish_reason = None
    with urllib.request.urlopen(req, timeout=600) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            payload = json.loads(line[5:].strip())
            if payload.get("usage"):
                usage = payload["usage"]
            choices = payload.get("choices") or []
            if choices:
                ch = choices[0]
                if ch.get("finish_reason"):
                    finish_reason = ch["finish_reason"]
                delta = ch.get("delta") or {}
                c = delta.get("content") or ""
                r = delta.get("reasoning_content") or delta.get("reasoning") or ""
                if (c or r) and t_first is None:
                    t_first = time.perf_counter()
                if c:
                    content_parts.append(c)
                if r:
                    reasoning_parts.append(r)
    t_end = time.perf_counter()
    ttft_s = (t_first - t0) if t_first is not None else (t_end - t0)
    prompt_tokens = int(usage.get("prompt_tokens") or 0)
    cached_tokens = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
    comp_tokens = int(usage.get("completion_tokens") or 0)
    return {
        "ttft_s": round(ttft_s, 4),
        "ttft_ms": round(ttft_s * 1000.0, 2),
        "total_s": round(t_end - t0, 4),
        "prompt_tokens": prompt_tokens,
        "cached_tokens": cached_tokens,
        "cold_tokens": prompt_tokens - cached_tokens,
        "completion_tokens": comp_tokens,
        "finish_reason": finish_reason,
        "content": "".join(content_parts),
        "reasoning": "".join(reasoning_parts),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=["prime", "restore"])
    ap.add_argument("--base-url", default="http://127.0.0.1:8012")
    ap.add_argument("--model", default="Kimi-K3.1-Pro")
    ap.add_argument("--lines", type=int, default=4550)
    ap.add_argument(
        "--out-file",
        default="/media/brandonmusic/lawdawg/kimi31-tp5-e8-dev/bench_e8_tp5_opt/step3_prefix_cache_128k.json",
    )
    args = ap.parse_args()

    out_path = Path(args.out_file)
    state = json.loads(out_path.read_text()) if out_path.is_file() else {}
    base_prompt = build_128k_prompt("run8-128k-anchor", args.lines)

    if args.phase == "prime":
        m0 = fetch_metrics(args.base_url)
        cold = stream_once(
            args.base_url,
            args.model,
            base_prompt + "\nQuestion 1: Reply with the exact archive control code only.\n",
            max_tokens=128,
        )
        m1 = fetch_metrics(args.base_url)
        vram_hit = stream_once(
            args.base_url,
            args.model,
            base_prompt + "\nQuestion 2: Confirm the exact archive control code only.\n",
            max_tokens=128,
        )
        m2 = fetch_metrics(args.base_url)
        state["prime"] = {
            "cold": cold,
            "cold_prefill_tok_s": round(cold["cold_tokens"] / max(cold["ttft_s"], 1e-6), 2),
            "vram_hit": vram_hit,
            "host_stored_after_prime": sum_metric(m2, "flare_host_cache_stored_total"),
            "host_memory_bytes_after_prime": sum_metric(m2, "flare_host_cache_memory_bytes"),
            "host_memory_records_after_prime": sum_metric(m2, "flare_host_cache_memory_records"),
            "vram_hits_delta": sum_metric(m2, "flare_cache_hits_total") - sum_metric(m1, "flare_cache_hits_total"),
            "vram_reused_tokens_delta": sum_metric(m2, "flare_cache_reused_tokens_total") - sum_metric(m1, "flare_cache_reused_tokens_total"),
        }
        out_path.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(state["prime"], indent=2), flush=True)
    else:
        m0 = fetch_metrics(args.base_url)
        restore = stream_once(
            args.base_url,
            args.model,
            base_prompt + "\nQuestion 3: Restate the exact archive control code only.\n",
            max_tokens=128,
        )
        m1 = fetch_metrics(args.base_url)
        state["restore"] = {
            "result": restore,
            "host_lookups_delta": sum_metric(m1, "flare_host_cache_lookups_total") - sum_metric(m0, "flare_host_cache_lookups_total"),
            "host_hits_delta": sum_metric(m1, "flare_host_cache_hits_total") - sum_metric(m0, "flare_host_cache_hits_total"),
            "host_reused_tokens_delta": sum_metric(m1, "flare_host_cache_reused_tokens_total") - sum_metric(m0, "flare_host_cache_reused_tokens_total"),
            "host_fetched_delta": sum_metric(m1, "flare_host_cache_fetched_total") - sum_metric(m0, "flare_host_cache_fetched_total"),
            "host_bytes_in_delta": sum_metric(m1, "flare_host_cache_bytes_in_total") - sum_metric(m0, "flare_host_cache_bytes_in_total"),
            "host_inbound_bps": sum_metric(m1, "flare_host_cache_inbound_bytes_per_second"),
            "vram_hits_delta": sum_metric(m1, "flare_cache_hits_total") - sum_metric(m0, "flare_cache_hits_total"),
            "vram_reused_tokens_delta": sum_metric(m1, "flare_cache_reused_tokens_total") - sum_metric(m0, "flare_cache_reused_tokens_total"),
            "host_memory_bytes": sum_metric(m1, "flare_host_cache_memory_bytes"),
            "host_memory_records": sum_metric(m1, "flare_host_cache_memory_records"),
        }
        out_path.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(state["restore"], indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
