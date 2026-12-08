#!/usr/bin/env python3
"""Run 5x single-file HTML Tetris with reasoning_effort='low' under default unpinned sampling."""

from __future__ import annotations

import argparse
import json
import statistics
import time
import urllib.request
from pathlib import Path


def count_cjk(text: str) -> int:
    return sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8012")
    ap.add_argument("--model", default="Kimi-K3.1-Pro")
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument(
        "--prompt-source",
        default="/media/brandonmusic/lawdawg/kimi31-tp5-e8-dev/bench_e8_tp5/step2_tetris_max.json",
    )
    ap.add_argument(
        "--out-dir",
        default="/media/brandonmusic/lawdawg/kimi31-tp5-e8-dev/bench_e8_tp5_opt",
    )
    args = ap.parse_args()

    prompt = json.loads(Path(args.prompt_source).read_text())["coding_peak"]["prompt"]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    runs = []
    for idx in range(1, args.runs + 1):
        body = {
            "model": args.model,
            "messages": [{"role": "user", "content": prompt}],
            "reasoning_effort": "low",
            "max_tokens": args.max_tokens,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        req = urllib.request.Request(
            f"{args.base_url.rstrip('/')}/v1/chat/completions",
            data=json.dumps(body, separators=(",", ":")).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        t0 = time.perf_counter()
        t_first = None
        content_parts: list[str] = []
        reasoning_parts: list[str] = []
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
                    choice = choices[0]
                    if choice.get("finish_reason"):
                        finish_reason = choice["finish_reason"]
                    delta = choice.get("delta") or {}
                    c = delta.get("content") or ""
                    r = delta.get("reasoning_content") or delta.get("reasoning") or ""
                    if (c or r) and t_first is None:
                        t_first = time.perf_counter()
                    if c:
                        content_parts.append(c)
                    if r:
                        reasoning_parts.append(r)
        t_end = time.perf_counter()
        content = "".join(content_parts)
        reasoning = "".join(reasoning_parts)
        (out_dir / f"tetris_low_run{idx}.txt").write_text(content, encoding="utf-8")

        ttft_s = (t_first - t0) if t_first is not None else (t_end - t0)
        total_s = t_end - t0
        gen_s = max(total_s - ttft_s, 1e-6)
        comp_toks = int(usage.get("completion_tokens") or 0)
        reas_toks = int((usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0)
        gen_tok_s = comp_toks / gen_s
        e2e_tok_s = comp_toks / max(total_s, 1e-6)
        rec = {
            "run": idx,
            "ttft_s": round(ttft_s, 4),
            "total_s": round(total_s, 4),
            "completion_tokens": comp_toks,
            "reasoning_tokens": reas_toks,
            "generation_tok_s": round(gen_tok_s, 2),
            "e2e_tok_s": round(e2e_tok_s, 2),
            "reasoning_chars": len(reasoning),
            "content_chars": len(content),
            "cjk_chars": count_cjk(content + reasoning),
            "finish_reason": finish_reason,
            "has_html": "<html" in content.lower() or "<!doctype html" in content.lower(),
            "has_canvas": "<canvas" in content.lower(),
            "has_close_html": "</html>" in content.lower(),
        }
        runs.append(rec)
        print(
            f"run {idx}: gen={rec['generation_tok_s']:.2f} tok/s "
            f"e2e={rec['e2e_tok_s']:.2f} tok/s ttft={rec['ttft_s']*1000:.1f}ms "
            f"toks={comp_toks} (reas={reas_toks}) finish={finish_reason} "
            f"html={rec['has_html']} canvas={rec['has_canvas']} close={rec['has_close_html']} cjk={rec['cjk_chars']}",
            flush=True,
        )

    gen_rates = [r["generation_tok_s"] for r in runs]
    e2e_rates = [r["e2e_tok_s"] for r in runs]
    out = {
        "mode": "reasoning_effort_low",
        "runs": runs,
        "median_gen_tok_s": round(statistics.median(gen_rates), 2),
        "best_gen_tok_s": round(max(gen_rates), 2),
        "median_e2e_tok_s": round(statistics.median(e2e_rates), 2),
        "best_e2e_tok_s": round(max(e2e_rates), 2),
    }
    out_path = out_dir / "step2_tetris_low.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(
        f"SUMMARY reasoning_effort=low: median={out['median_gen_tok_s']} tok/s "
        f"best={out['best_gen_tok_s']} tok/s -> {out_path}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
