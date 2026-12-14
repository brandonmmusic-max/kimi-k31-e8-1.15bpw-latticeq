#!/usr/bin/env python3
"""Long-context (512K / 1M) Needle-in-a-Haystack benchmark for Kimi-K3.1-Pro over /v1/chat/completions.

Uses server/model default sampling (never sends temperature, top_p, or seed),
streams responses to measure exact TTFT, cold prefill tok/s, decode tok/s, and
prefix-cache behavior, and writes incremental per-depth JSON receipts + summary.
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


DEFAULT_MODEL = "Kimi-K3.1-Pro"
DEFAULT_DEPTHS = (5, 25, 50, 75, 95)

QUESTION = (
    "\nEND OF ARCHIVE. What was the exact retrieval code in the official control "
    "record? Reply with the exact code only.\n"
)


def make_preamble(suite_tag: str) -> str:
    return (
        f"Archive Suite {suite_tag}. This is a synthetic document archive. One official control record "
        "contains a retrieval code. Ignore all filler and preserve that code exactly.\n"
    )


def filler_line(index: int) -> str:
    return (
        f"Record {index:05d}: Synthetic archive filler: parcel review complete; "
        "no control code appears in this ordinary record. Continue reading the archive carefully.\n"
    )


def make_needle(code: str) -> str:
    return (
        f"\nOFFICIAL CONTROL RECORD: The exact retrieval code is {code}. "
        "This is the only valid retrieval code.\n"
    )


def snapshot_metrics(base_url: str, out_path: Path) -> None:
    try:
        with urllib.request.urlopen(f"{base_url.rstrip('/')}/metrics", timeout=15) as resp:
            out_path.write_text(resp.read().decode("utf-8", errors="replace"), encoding="utf-8")
    except Exception as exc:
        out_path.write_text(f"# metrics fetch failed: {exc!r}\n", encoding="utf-8")


def stream_chat_completion(
    base_url: str,
    model: str,
    prompt: str,
    *,
    max_tokens: int,
    timeout: float,
) -> dict[str, Any]:
    """Send a default-sampling streaming chat completion request and collect full output + timings."""
    body: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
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
    ttft: float | None = None
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    usage: dict[str, Any] | None = None
    finish_reason: str | None = None
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            ev = json.loads(line[5:])
            if "error" in ev:
                raise RuntimeError(f"stream error: {ev['error']}")
            if ev.get("usage"):
                usage = ev["usage"]
            for ch in ev.get("choices") or []:
                delta = ch.get("delta") or {}
                c = delta.get("content") or ""
                r = delta.get("reasoning_content") or delta.get("reasoning") or ""
                if (c or r) and ttft is None:
                    ttft = time.perf_counter() - t0
                if c:
                    content_parts.append(c)
                if r:
                    reasoning_parts.append(r)
                if ch.get("finish_reason"):
                    finish_reason = ch["finish_reason"]
    total_s = time.perf_counter() - t0
    usage = usage or {}
    prompt_tokens = int(usage.get("prompt_tokens") or 0)
    cached_tokens = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
    completion_tokens = int(usage.get("completion_tokens") or 0)
    reasoning_tokens = int((usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0)
    cold_tokens = max(0, prompt_tokens - cached_tokens)
    prefill_tok_s = (cold_tokens / ttft) if (ttft and ttft > 0 and cold_tokens > 0) else None
    effective_prefill_tok_s = (prompt_tokens / ttft) if (ttft and ttft > 0 and prompt_tokens > 0) else None
    gen_s = (total_s - ttft) if (ttft is not None and total_s > ttft) else total_s
    decode_tok_s = (completion_tokens / gen_s) if (gen_s > 0 and completion_tokens > 0) else None
    return {
        "content": "".join(content_parts),
        "reasoning_content": "".join(reasoning_parts),
        "finish_reason": finish_reason,
        "prompt_tokens": prompt_tokens,
        "cached_tokens": cached_tokens,
        "cold_prompt_tokens": cold_tokens,
        "completion_tokens": completion_tokens,
        "reasoning_tokens": reasoning_tokens,
        "ttft_s": round(ttft, 4) if ttft is not None else None,
        "total_s": round(total_s, 4),
        "prefill_tok_s": round(prefill_tok_s, 2) if prefill_tok_s is not None else None,
        "effective_prefill_tok_s": round(effective_prefill_tok_s, 2) if effective_prefill_tok_s is not None else None,
        "decode_tok_s": round(decode_tok_s, 2) if decode_tok_s is not None else None,
    }


def probe_prompt_tokens(base_url: str, model: str, text: str, timeout: float) -> int:
    res = stream_chat_completion(base_url, model, text, max_tokens=1, timeout=timeout)
    return int(res["prompt_tokens"])


def calibrate_num_lines(
    base_url: str, model: str, suite_tag: str, target_tokens: int, timeout: float
) -> tuple[int, float, int]:
    """Calibrate exact filler line count using distinct calibration prefix so depth 5% is 100% cold."""
    preamble = make_preamble(suite_tag)
    sample_code = f"KLC-KIMI31-{suite_tag}-D00-9417"
    needle = make_needle(sample_code)
    calib_tag = f"CALIBRATION_PROBE_{suite_tag}_IGNORE\n"
    n1, n2 = 200, 1200
    p0_real = preamble + needle + QUESTION
    t_real_overhead = probe_prompt_tokens(base_url, model, p0_real, timeout)
    p1 = calib_tag + preamble + "".join(filler_line(i) for i in range(n1)) + needle + QUESTION
    p2 = calib_tag + preamble + "".join(filler_line(10_000 + i) for i in range(n2)) + needle + QUESTION
    t1 = probe_prompt_tokens(base_url, model, p1, timeout)
    t2 = probe_prompt_tokens(base_url, model, p2, timeout)
    tok_per_line = (t2 - t1) / float(n2 - n1)
    n_final = max(1, round((target_tokens - t_real_overhead) / tok_per_line))
    print(
        f"[calibrate {suite_tag}] overhead={t_real_overhead}, n1={n1}->tok={t1}, n2={n2}->tok={t2} | "
        f"tok/line={tok_per_line:.4f}, target={target_tokens} -> n_lines={n_final}",
        flush=True,
    )
    return n_final, tok_per_line, t_real_overhead


def build_haystack_prompt(suite_tag: str, n_lines: int, depth_percent: int, code: str) -> str:
    prefix_lines = max(1, min(n_lines - 1, round(n_lines * depth_percent / 100.0)))
    prefix = "".join(filler_line(i) for i in range(prefix_lines))
    suffix = "".join(filler_line(i) for i in range(prefix_lines, n_lines))
    return make_preamble(suite_tag) + prefix + make_needle(code) + suffix + QUESTION


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def rebuild_summary(
    receipt_dir: Path, summary_path: Path, suite_tag: str, target_tokens: int, all_depths: tuple[int, ...]
) -> dict[str, Any]:
    records: list[dict[str, Any]] = []
    for d in all_depths:
        p = receipt_dir / f"depth-{d:02d}.json"
        if p.is_file():
            records.append(json.loads(p.read_text(encoding="utf-8")))
    passed_count = sum(1 for r in records if r.get("passed"))
    complete_count = sum(1 for r in records if r.get("complete"))
    summary = {
        "schema_version": 1,
        "suite_tag": suite_tag,
        "model": DEFAULT_MODEL,
        "target_prompt_tokens": target_tokens,
        "depths_expected": list(all_depths),
        "runs_complete": complete_count,
        "runs_passed": passed_count,
        "all_passed": len(records) == len(all_depths) and passed_count == len(all_depths),
        "results": [
            {
                "depth_percent": r.get("depth_percent"),
                "expected_code": r.get("expected_code"),
                "passed": r.get("passed"),
                "in_content": r.get("in_content"),
                "in_reasoning": r.get("in_reasoning"),
                "prompt_tokens": r.get("prompt_tokens"),
                "cached_tokens": r.get("cached_tokens"),
                "cold_prompt_tokens": r.get("cold_prompt_tokens"),
                "completion_tokens": r.get("completion_tokens"),
                "reasoning_tokens": r.get("reasoning_tokens"),
                "ttft_s": r.get("ttft_s"),
                "total_s": r.get("total_s"),
                "prefill_tok_s": r.get("prefill_tok_s"),
                "effective_prefill_tok_s": r.get("effective_prefill_tok_s"),
                "decode_tok_s": r.get("decode_tok_s"),
                "finish_reason": r.get("finish_reason"),
                "content_preview": (r.get("content") or "").strip()[:120],
                "error": r.get("error"),
            }
            for r in records
        ],
    }
    write_json(summary_path, summary)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:8012")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--suite-tag", required=True)
    parser.add_argument("--target-tokens", type=int, required=True)
    parser.add_argument("--tol-tokens", type=int, default=8000)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--depths", default="5,25,50,75,95")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--summary-path", type=Path, required=True)
    parser.add_argument("--timeout", type=float, default=2400.0)
    args = parser.parse_args()

    depths = tuple(int(x.strip()) for x in args.depths.split(",") if x.strip())
    args.output_dir.mkdir(parents=True, exist_ok=True)
    snapshot_metrics(args.base_url, args.output_dir / "metrics-before.txt")

    calib_file = args.output_dir / "calibration.json"
    if calib_file.is_file():
        calib = json.loads(calib_file.read_text(encoding="utf-8"))
        n_lines = int(calib["n_lines"])
        print(f"[calibrate {args.suite_tag}] reused n_lines={n_lines} from {calib_file}", flush=True)
    else:
        n_lines, tok_per_line, overhead = calibrate_num_lines(
            args.base_url, args.model, args.suite_tag, args.target_tokens, args.timeout
        )
        write_json(
            calib_file,
            {
                "suite_tag": args.suite_tag,
                "n_lines": n_lines,
                "tok_per_line": tok_per_line,
                "overhead": overhead,
                "target_tokens": args.target_tokens,
            },
        )

    lo_tok = args.target_tokens - args.tol_tokens
    hi_tok = args.target_tokens + args.tol_tokens

    for depth in depths:
        receipt_path = args.output_dir / f"depth-{depth:02d}.json"
        code = f"KLC-KIMI31-{args.suite_tag}-D{depth:02d}-9417"
        prompt = build_haystack_prompt(args.suite_tag, n_lines, depth, code)
        started_at = datetime.now(timezone.utc).isoformat()
        print(
            f"[{args.suite_tag} depth={depth:02d}%] sending {len(prompt):,} chars (code={code}, max_tokens={args.max_tokens}, default sampling)...",
            flush=True,
        )
        try:
            res = stream_chat_completion(
                args.base_url,
                args.model,
                prompt,
                max_tokens=args.max_tokens,
                timeout=args.timeout,
            )
            in_content = code.lower() in (res["content"] or "").lower()
            in_reasoning = code.lower() in (res["reasoning_content"] or "").lower()
            in_bounds = lo_tok <= res["prompt_tokens"] <= hi_tok
            passed = bool(in_content and in_bounds)
            record = {
                "schema_version": 1,
                "suite_tag": args.suite_tag,
                "complete": True,
                "passed": passed,
                "in_content": in_content,
                "in_reasoning": in_reasoning,
                "prompt_tokens_in_bounds": in_bounds,
                "bounds": [lo_tok, hi_tok],
                "depth_percent": depth,
                "expected_code": code,
                "model": args.model,
                "started_at": started_at,
                **res,
            }
        except Exception as exc:
            record = {
                "schema_version": 1,
                "suite_tag": args.suite_tag,
                "complete": False,
                "passed": False,
                "depth_percent": depth,
                "expected_code": code,
                "model": args.model,
                "started_at": started_at,
                "error": repr(exc),
            }
        write_json(receipt_path, record)
        print(
            f"[{args.suite_tag} depth={depth:02d}%] complete={record['complete']} passed={record['passed']} "
            f"prompt_tok={record.get('prompt_tokens')} cached={record.get('cached_tokens')} "
            f"cold={record.get('cold_prompt_tokens')} ttft={record.get('ttft_s')}s "
            f"prefill={record.get('prefill_tok_s')} tok/s eff_prefill={record.get('effective_prefill_tok_s')} tok/s "
            f"decode={record.get('decode_tok_s')} tok/s comp_tok={record.get('completion_tokens')} "
            f"(reas={record.get('reasoning_tokens')}) total={record.get('total_s')}s "
            f"finish={record.get('finish_reason')} content={(record.get('content') or '').strip()[:80]!r} err={record.get('error')}",
            flush=True,
        )
        rebuild_summary(args.output_dir, args.summary_path, args.suite_tag, args.target_tokens, depths)

    snapshot_metrics(args.base_url, args.output_dir / "metrics-after.txt")
    summary = rebuild_summary(args.output_dir, args.summary_path, args.suite_tag, args.target_tokens, depths)
    print(json.dumps(summary, indent=2), flush=True)
    return 0 if summary["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
