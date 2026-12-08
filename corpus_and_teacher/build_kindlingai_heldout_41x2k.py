#!/usr/bin/env python3
"""Build Kimi-K3.1-Pro tokenized KindlingAI exlr8 41x2048 public held-out eval set + 13-gram transparency audit.

Downloads the exact 11 public held-out source JSONLs from https://github.com/kindlingai/exlr8
(calibration/rows.json, calibration/calib-2m.npy.json, calibration/sources/*.jsonl), extracts the
exact held-out document slices (never seen by calibration rows), tokenizes with Kimi-K3.1-Pro
(native XTML apply_chat_template for chat/reasoning/tool records; raw encoding + EOS separator for
prose/code text records; 0.0% [BOS]@0), packs into exact 41 x 2048 windows matching rows.json order,
and audits stride=1 13-gram overlap against our calibration, training, and sealed eval corpora
without dropping any KindlingAI held-out rows.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import AutoTokenizer

BASE_RAW = "https://raw.githubusercontent.com/kindlingai/exlr8/main/calibration"
MODEL_DIR = Path("/mnt/nvme/models/Kimi-K3.1-Pro")
CORPUS_DIR = Path("/mnt/nvme/kimi31/corpus")
SRC_DIR = CORPUS_DIR / "kindlingai_sources"
OUT_PT = CORPUS_DIR / "kindlingai_heldout_41x2k.pt"
OUT_JSON = CORPUS_DIR / "kindlingai_heldout_41x2k_provenance.json"

KIMI_BOS_ID = 163584
KIMI_EOS_ID = 163585
KIMI_EOM_ID = 163586
KIMI_OPEN_ID = 163587
SEQ_LEN = 2048

# 64-bit polynomial rolling hash for exact stride=1 13-gram overlap transparency audit
_BASE = np.uint64(1000003)
_P13 = np.uint64(1)
for _ in range(13):
    _P13 = np.uint64(_P13 * _BASE)


def hash_13grams_u64(arr: np.ndarray) -> np.ndarray:
    a = np.asarray(arr, dtype=np.uint64) + np.uint64(1)
    n = a.size
    if n < 13:
        return np.empty(0, dtype=np.uint64)
    # Vectorized exact polynomial rolling hash over window 13
    h = np.zeros(n - 12, dtype=np.uint64)
    for k in range(13):
        h = h * _BASE + a[k : k + n - 12]
    return h


def fetch_cached(rel_path: str, dst: Path) -> bytes:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and dst.stat().st_size > 0:
        return dst.read_bytes()
    url = f"{BASE_RAW}/{rel_path}"
    req = urllib.request.Request(url, headers={"User-Agent": "kimi31-eval/1.0"})
    with urllib.request.urlopen(req, timeout=60) as r:
        data = r.read()
    dst.write_bytes(data)
    return data


def normalize_msgs(raw_msgs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    clean: list[dict[str, Any]] = []
    for idx, m in enumerate(raw_msgs):
        role = str(m.get("role", "user")).lower()
        if role not in ("system", "user", "assistant", "tool"):
            continue
        content = m.get("content")
        if content is None:
            content = ""
        elif not isinstance(content, str):
            content = json.dumps(content, ensure_ascii=False)
        item: dict[str, Any] = {"role": role, "content": content}
        rc = m.get("reasoning_content")
        if role == "assistant" and isinstance(rc, str) and rc:
            item["reasoning_content"] = rc
        tcs = m.get("tool_calls")
        if role == "assistant" and isinstance(tcs, list) and tcs:
            ntcs = []
            for j, tc in enumerate(tcs):
                if not isinstance(tc, dict):
                    continue
                fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
                name = fn.get("name")
                if not name:
                    continue
                args = fn.get("arguments", {})
                if isinstance(args, str):
                    try:
                        parsed = json.loads(args)
                        if isinstance(parsed, dict):
                            args = parsed
                    except Exception:
                        pass
                ntcs.append({
                    "id": str(tc.get("id") or f"call_{idx}_{j}"),
                    "type": "function",
                    "function": {"name": str(name), "arguments": args},
                })
            if ntcs:
                item["tool_calls"] = ntcs
        clean.append(item)
    return clean


def tokenize_record(tok: Any, obj: dict[str, Any]) -> tuple[list[int], str]:
    if "messages" in obj:
        msgs = normalize_msgs(obj["messages"])
        tools = obj.get("tools")
        has_think = any(m.get("reasoning_content") for m in msgs)
        kw: dict[str, Any] = {"tokenize": True, "add_generation_prompt": False, "thinking": has_think}
        if has_think:
            kw["thinking_effort"] = "high"
        try:
            ids = tok.apply_chat_template(msgs, tools=tools if tools else None, **kw)
            if isinstance(ids, list) and len(ids) > 0:
                return [int(x) for x in ids], "xtml_chat"
        except Exception:
            ids = tok.apply_chat_template(msgs, tools=None, **kw)
            if isinstance(ids, list) and len(ids) > 0:
                return [int(x) for x in ids], "xtml_chat_notools"
    text = str(obj.get("text", ""))
    ids = tok.encode(text, add_special_tokens=False)
    return [int(x) for x in ids], "raw_text"


def load_corpus_13grams(pt_path: Path) -> np.ndarray:
    obj = torch.load(pt_path, weights_only=False)
    tensors = []
    if isinstance(obj, torch.Tensor):
        tensors.append(obj)
    elif isinstance(obj, dict):
        for k in ("long_ids", "short_ids", "ids"):
            if k in obj and isinstance(obj[k], torch.Tensor):
                tensors.append(obj[k])
    chunks = []
    for t in tensors:
        arr = t.numpy()
        for i in range(arr.shape[0]):
            chunks.append(hash_13grams_u64(arr[i]))
    if not chunks:
        return np.empty(0, dtype=np.uint64)
    return np.unique(np.concatenate(chunks))


def overlap_frac(row: np.ndarray, ref_sorted: np.ndarray) -> float:
    if ref_sorted.size == 0:
        return 0.0
    hs = hash_13grams_u64(row)
    if hs.size == 0:
        return 0.0
    idx = np.searchsorted(ref_sorted, hs)
    hits = (idx < ref_sorted.size) & (ref_sorted[np.minimum(idx, ref_sorted.size - 1)] == hs)
    return float(hits.mean())


def main() -> None:
    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(str(MODEL_DIR), trust_remote_code=True)

    meta_bytes = fetch_cached("calib-2m.npy.json", SRC_DIR / "calib-2m.npy.json")
    rows_bytes = fetch_cached("rows.json", SRC_DIR / "rows.json")
    meta = json.loads(meta_bytes.decode("utf-8"))
    all_rows = json.loads(rows_bytes.decode("utf-8"))
    held_rows_meta = [r for r in all_rows if r.get("heldout")]
    assert len(held_rows_meta) == 41, f"Expected 41 heldout rows, got {len(held_rows_meta)}"

    # Pack each source held-out stream using exact docs starting at index cal_docs (disjoint from calibration docs!)
    packed_by_source: dict[str, list[np.ndarray]] = {}
    source_stats: dict[str, dict[str, Any]] = {}
    needed_sources = sorted(set(r["source"] for r in held_rows_meta))

    for src in needed_sources:
        s_info = meta["sources"][src]
        cal_docs = int(s_info["calibration_documents"])
        held_docs = int(s_info["heldout_documents"])
        need_rows = int(s_info["heldout_rows"])
        raw_bytes = fetch_cached(f"sources/{src}", SRC_DIR / "sources" / src)
        exp_sha = s_info.get("sha256")
        got_sha = hashlib.sha256(raw_bytes).hexdigest()
        if exp_sha and got_sha != exp_sha:
            raise RuntimeError(f"SHA256 mismatch for {src}: got {got_sha}, expected {exp_sha}")
        lines = raw_bytes.decode("utf-8").splitlines()

        # Verify exact KindlingAI heldout slice lines[cal_docs : cal_docs + held_docs], extending into
        # unused tail lines[cal_docs + held_docs :] ONLY if Kimi tokenizer compresses tighter than GLM-5.3.
        buf: list[int] = []
        windows: list[np.ndarray] = []
        docs_used = 0
        modes: dict[str, int] = {}
        start_doc = cal_docs
        idx_doc = start_doc
        while len(windows) < need_rows and idx_doc < len(lines):
            obj = json.loads(lines[idx_doc])
            idx_doc += 1
            docs_used += 1
            ids, mode = tokenize_record(tok, obj)
            modes[mode] = modes.get(mode, 0) + 1
            if not ids:
                continue
            buf.extend(ids)
            # Match calib_tokens.py EOS separator between documents (Kimi EOS=163585 for raw text; EOM already ends XTML)
            if mode == "raw_text":
                buf.append(KIMI_EOS_ID)
            while len(buf) >= SEQ_LEN and len(windows) < need_rows:
                win = np.asarray(buf[:SEQ_LEN], dtype=np.int32)
                buf = buf[SEQ_LEN:]
                windows.append(win)

        if len(windows) < need_rows:
            raise RuntimeError(
                f"Source {src} only produced {len(windows)}/{need_rows} 2048-tok windows from lines[{start_doc}:{len(lines)}]!"
            )

        packed_by_source[src] = windows
        source_stats[src] = {
            "sha256": got_sha,
            "total_lines": len(lines),
            "cal_docs_skipped": cal_docs,
            "glm53_held_docs": held_docs,
            "kimi31_held_docs_used": docs_used,
            "doc_range": [start_doc, start_doc + docs_used],
            "held_rows_built": len(windows),
            "modes": modes,
        }
        print(
            f"  [{src:18s}] rows={len(windows):2d}/{need_rows:2d} | docs=[{start_doc}:{start_doc+docs_used}] "
            f"(glm53_held_docs={held_docs}, total={len(lines)}) | modes={modes}",
            flush=True,
        )

    # Assemble the 41 rows in exact rows.json order matching (original_row, source, source_row)
    rows_arr = np.empty((len(held_rows_meta), SEQ_LEN), dtype=np.int32)
    orig_rows: list[int] = []
    sources_list: list[str] = []
    source_rows_list: list[int] = []
    domains_list: list[str] = []
    row_records: list[dict[str, Any]] = []

    for i, r in enumerate(held_rows_meta):
        src = str(r["source"])
        srow = int(r["source_row"])
        win = packed_by_source[src][srow]
        rows_arr[i] = win
        orig_rows.append(int(r["original_row"]))
        sources_list.append(src)
        source_rows_list.append(srow)
        dom = src.replace(".jsonl", "")
        domains_list.append(dom)
        row_records.append({
            "idx": i,
            "public_row": int(r["row"]),
            "original_row": int(r["original_row"]),
            "source": src,
            "domain": dom,
            "source_row": srow,
            "first_token_id": int(win[0]),
            "ids_sha256": hashlib.sha256(win.tobytes()).hexdigest(),
        })

    bos_cnt = int((rows_arr[:, 0] == KIMI_BOS_ID).sum())
    open_cnt = int((rows_arr[:, 0] == KIMI_OPEN_ID).sum())
    assert bos_cnt == 0, f"Unexpected BOS@0 count: {bos_cnt}"
    assert int(rows_arr.min()) >= 0 and int(rows_arr.max()) < 163840

    # Save .pt payload
    payload = {
        "ids": torch.from_numpy(rows_arr),
        "seq_len": SEQ_LEN,
        "num_rows": len(held_rows_meta),
        "original_rows": orig_rows,
        "sources": sources_list,
        "source_rows": source_rows_list,
        "domains": domains_list,
        "model": "moonshotai/Kimi-K3.1-Pro",
        "source_repo": "https://github.com/kindlingai/exlr8",
    }
    torch.save(payload, OUT_PT)
    pt_sha = hashlib.sha256(OUT_PT.read_bytes()).hexdigest()

    # Transparency 13-gram overlap audit against ALL our corpora (NEVER dropping any KindlingAI rows!)
    audit_targets = {
        "kimi31_cal_8k": CORPUS_DIR / "kimi31_cal_8k.pt",
        "kimi31_qad_wave1_8k": CORPUS_DIR / "kimi31_qad_wave1_8k.pt",
        "kimi31_stage2_wave2_nv": CORPUS_DIR / "kimi31_stage2_wave2_nv.pt",
        "kimi31_stage2_wave3_nv": CORPUS_DIR / "kimi31_stage2_wave3_nv.pt",
        "sealed_eval_windows_8k": CORPUS_DIR / "eval_windows_128x8192.pt",
        "sealed_eval_cuts_2k": CORPUS_DIR / "eval_cuts_512x2048.pt",
    }
    overlap_audit: dict[str, Any] = {}
    for name, cpath in audit_targets.items():
        if not cpath.exists():
            continue
        t_a = time.perf_counter()
        ref = load_corpus_13grams(cpath)
        ovs = [overlap_frac(rows_arr[i], ref) for i in range(rows_arr.shape[0])]
        over_05 = [
            {"idx": i, "source": sources_list[i], "original_row": orig_rows[i], "overlap": round(ovs[i], 6)}
            for i in range(len(ovs))
            if ovs[i] > 0.005
        ]
        overlap_audit[name] = {
            "ref_unique_13grams": int(ref.size),
            "max_overlap": round(max(ovs), 6),
            "mean_overlap": round(float(np.mean(ovs)), 6),
            "rows_gt_0p5pct": len(over_05),
            "flagged_rows": over_05,
            "audit_s": round(time.perf_counter() - t_a, 1),
        }
        print(
            f"  [13g audit vs {name:24s}] max={max(ovs):.5f} mean={np.mean(ovs):.5f} "
            f"gt_0.5%={len(over_05)}/41 ({time.perf_counter() - t_a:.1f}s)",
            flush=True,
        )

    prov = {
        "schema": "kindlingai-exlr8-heldout-kimi31.v1",
        "model": "moonshotai/Kimi-K3.1-Pro",
        "source_repo": "https://github.com/kindlingai/exlr8",
        "source_branch": "main",
        "output_pt": str(OUT_PT),
        "output_pt_sha256": pt_sha,
        "shape": [int(rows_arr.shape[0]), int(rows_arr.shape[1])],
        "total_tokens": int(rows_arr.size),
        "starts_with_bos_count": bos_cnt,
        "starts_with_xtml_open_count": open_cnt,
        "rows_dropped": 0,
        "sources": source_stats,
        "overlap_audit_stride1_13gram": overlap_audit,
        "rows": row_records,
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    OUT_JSON.write_text(json.dumps(prov, indent=2))
    print(f"[DONE] Saved {OUT_PT} ({OUT_PT.stat().st_size} B, sha256={pt_sha[:16]}...) + {OUT_JSON} in {time.perf_counter()-t0:.1f}s")


if __name__ == "__main__":
    main()
