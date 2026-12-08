#!/usr/bin/env python3
"""Verify 128K Host RAM ZKV1 restore (multi-turn on evicted anchor) + shared system-prompt reuse."""

from __future__ import annotations

import argparse
import json
import re
import time
import urllib.request
from pathlib import Path

from run_prefix_cache_128k import ANCHOR_CODE, build_128k_prompt, fetch_metrics, sum_metric


def stream_messages(base_url: str, model: str, messages: list[dict], max_tokens: int = 128) -> dict:
    body = {
        "model": model,
        "messages": messages,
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


def delta_metrics(m0: dict[str, float], m1: dict[str, float]) -> dict[str, float]:
    keys = [
        "flare_cache_lookups_total",
        "flare_cache_hits_total",
        "flare_cache_reused_tokens_total",
        "flare_host_cache_lookups_total",
        "flare_host_cache_hits_total",
        "flare_host_cache_reused_tokens_total",
        "flare_host_cache_fetched_total",
        "flare_host_cache_bytes_in_total",
        "flare_host_cache_stored_total",
        "flare_host_cache_bytes_out_total",
        "flare_requests_failed_total",
    ]
    out = {k: round(sum_metric(m1, k) - sum_metric(m0, k), 2) for k in keys}
    out["host_inbound_bps"] = round(sum_metric(m1, "flare_host_cache_inbound_bytes_per_second"), 1)
    out["host_outbound_bps"] = round(sum_metric(m1, "flare_host_cache_outbound_bytes_per_second"), 1)
    out["host_memory_records"] = sum_metric(m1, "flare_host_cache_memory_records")
    out["host_memory_bytes"] = sum_metric(m1, "flare_host_cache_memory_bytes")
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8012")
    ap.add_argument("--model", default="Kimi-K3.1-Pro")
    ap.add_argument("--lines", type=int, default=4550)
    ap.add_argument(
        "--out-file",
        default="/media/brandonmusic/lawdawg/kimi31-tp5-e8-dev/bench_e8_tp5_opt/step3_prefix_cache_128k_multiturn.json",
    )
    args = ap.parse_args()

    base_prompt = build_128k_prompt("run8-128k-anchor", args.lines)
    cold_prompt = base_prompt + "\nQuestion 1: Reply with the exact archive control code only.\n"

    results = {}

    # 1. Exact replay / multi-turn follow-up on evicted 122,980-token anchor -> Host RAM ZKV1 restore!
    m0 = fetch_metrics(args.base_url)
    r_host_restore = stream_messages(
        args.base_url,
        args.model,
        [
            {"role": "user", "content": cold_prompt},
            {"role": "assistant", "content": ANCHOR_CODE},
            {"role": "user", "content": "Confirm the archive control code once more."},
        ],
        max_tokens=128,
    )
    m1 = fetch_metrics(args.base_url)
    results["multiturn_host_ram_restore"] = {
        "result": r_host_restore,
        "metrics_delta": delta_metrics(m0, m1),
        "exact_code_match": ANCHOR_CODE in (r_host_restore["content"] + r_host_restore["reasoning"]),
    }
    print("=== 1. MULTI-TURN HOST RAM RESTORE ===", flush=True)
    print(json.dumps(results["multiturn_host_ram_restore"], indent=2), flush=True)

    # 2. Immediate follow-up turn -> VRAM prefix hit (already restored into GPU KV+KDA!)
    m2 = fetch_metrics(args.base_url)
    r_vram_hit = stream_messages(
        args.base_url,
        args.model,
        [
            {"role": "user", "content": cold_prompt},
            {"role": "assistant", "content": ANCHOR_CODE},
            {"role": "user", "content": "Repeat the archive control code one final time."},
        ],
        max_tokens=128,
    )
    m3 = fetch_metrics(args.base_url)
    results["multiturn_vram_hit"] = {
        "result": r_vram_hit,
        "metrics_delta": delta_metrics(m2, m3),
        "exact_code_match": ANCHOR_CODE in (r_vram_hit["content"] + r_vram_hit["reasoning"]),
    }
    print("=== 2. MULTI-TURN VRAM HIT ===", flush=True)
    print(json.dumps(results["multiturn_vram_hit"], indent=2), flush=True)

    # 3. Shared system-prompt agent reuse (message boundary after system message!)
    sys_prompt = build_128k_prompt("run8-128k-sys-agent", 4850)
    m4 = fetch_metrics(args.base_url)
    r_sys_cold = stream_messages(
        args.base_url,
        args.model,
        [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": "Agent turn 1: What is the archive control code?"},
        ],
        max_tokens=128,
    )
    m5 = fetch_metrics(args.base_url)
    r_sys_warm = stream_messages(
        args.base_url,
        args.model,
        [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": "Agent turn 2: Confirm the exact archive control code only."},
        ],
        max_tokens=128,
    )
    m6 = fetch_metrics(args.base_url)
    results["shared_system_prompt"] = {
        "cold": {
            "result": r_sys_cold,
            "cold_prefill_tok_s": round(r_sys_cold["cold_tokens"] / max(r_sys_cold["ttft_s"], 1e-6), 2),
            "metrics_delta": delta_metrics(m4, m5),
            "exact_code_match": ANCHOR_CODE in (r_sys_cold["content"] + r_sys_cold["reasoning"]),
        },
        "warm_boundary_hit": {
            "result": r_sys_warm,
            "metrics_delta": delta_metrics(m5, m6),
            "exact_code_match": ANCHOR_CODE in (r_sys_warm["content"] + r_sys_warm["reasoning"]),
        },
    }
    print("=== 3. SHARED SYSTEM-PROMPT AGENT REUSE ===", flush=True)
    print(json.dumps(results["shared_system_prompt"], indent=2), flush=True)

    out_path = Path(args.out_file)
    out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
