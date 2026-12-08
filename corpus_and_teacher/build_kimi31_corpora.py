#!/usr/bin/env python3
"""Build Kimi-K3.1-Pro native-XTML Sealed Eval Pack + strictly 13-gram-screened Cal / 100M QAD / Dev corpora.

Phases:
  --phase eval  (~35s CPU):
      Builds the canonical 11-domain 128x8192 + 512x2048 sealed evaluation token pack:
        * /mnt/nvme/kimi31/corpus/eval_windows_128x8192.pt
        * /mnt/nvme/kimi31/corpus/eval_cuts_512x2048.pt
        * /mnt/nvme/kimi31/corpus/eval_provenance.json
      Uses Kimi-K3.1-Pro native XTML segment tokenization (`apply_chat_template(..., tokenize=True)`),
      zero string round-tripping, zero artificial [BOS] ahead of XTML chat turns.

  --phase train (~6-8m CPU, 16 threads):
      Loads eval_windows_128x8192.pt, eval_cuts_512x2048.pt, and eval_provenance.json, indexes ALL
      content 13-grams (df < 5 across 128 windows) + exact excluded (dataset, file, row_id) rows, and builds
      4 mutually doc-disjoint splits strictly screened at stride=1 (<= 0.5% overlap, 0 violations):
        * kimi31_cal_8k.pt         (256 x 8,192 = 2.10M tok)
        * kimi31_qad_wave1_8k.pt   (4,928 x 8,192 [80%] + 2,464 x 4,096 [20%] = 50.46M tok)
        * kimi31_qad_wave2_8k.pt   (4,928 x 8,192 [80%] + 2,464 x 4,096 [20%] = 50.46M tok)
        * kimi31_dev_canary_8k.pt  (64 x 8,192 + 64 x 4,096 = 786K tok)
        * kimi31_corpus_manifest.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import pyarrow.parquet as pq
import torch
from huggingface_hub import hf_hub_download, hf_hub_url
from transformers import AutoTokenizer

MODEL_DIR = Path("/mnt/nvme/models/Kimi-K3.1-Pro")
HF_CACHE = Path("/mnt/nvme/dsv41/hf_ds_cache")

# Verified Kimi-K3.1-Pro special token IDs (tokenization_kimi.py + encoding_k3.py)
KIMI_BOS_ID = 163584         # [BOS] (NOT prepended to XTML chat)
KIMI_EOS_ID = 163585         # [EOS] (used to delimit raw prose documents)
KIMI_END_OF_MSG_ID = 163586  # <|end_of_msg|> (config.json eos_token_id)
KIMI_OPEN_ID = 163587        # <|open|> (first token of every XTML conversation)
KIMI_CLOSE_ID = 163588       # <|close|>
KIMI_SEP_ID = 163589         # <|sep|>


def hash_13grams_u64(arr_i32: np.ndarray, n: int = 13, step: int = 1) -> np.ndarray:
    L = int(arr_i32.shape[0])
    if L < n:
        return np.empty(0, dtype=np.uint64)
    arr = arr_i32.astype(np.uint64, copy=False)
    m = L - n + 1
    if step == 1:
        h = np.zeros(m, dtype=np.uint64)
        base = np.uint64(1315423911)
        c = np.uint64(0x9E3779B97F4A7C15)
        for k in range(n):
            h = h * base + arr[k : m + k] + c
        return h
    idx = np.arange(0, m, step, dtype=np.int64)
    h = np.zeros(idx.shape[0], dtype=np.uint64)
    base = np.uint64(1315423911)
    c = np.uint64(0x9E3779B97F4A7C15)
    for k in range(n):
        h = h * base + arr[idx + k] + c
    return h


def overlap_fraction(win_i32: np.ndarray, sorted_forbidden: np.ndarray, step: int = 1) -> float:
    h = hash_13grams_u64(win_i32, n=13, step=step)
    if h.size == 0 or sorted_forbidden.size == 0:
        return 0.0
    pos = np.searchsorted(sorted_forbidden, h)
    pos_clamped = np.minimum(pos, sorted_forbidden.size - 1)
    hits = int((sorted_forbidden[pos_clamped] == h).sum())
    return hits / float(h.size)


def _normalize_tools(tools: Any) -> list[dict] | None:
    if not tools or not isinstance(tools, list):
        return None
    out = []
    for t in tools:
        if not isinstance(t, dict):
            continue
        if "function" in t and isinstance(t["function"], dict):
            fn = dict(t["function"])
        elif "name" in t:
            fn = dict(t)
        else:
            continue
        if not fn.get("name"):
            continue
        # Ensure JSON-serializable parameters dict
        if "parameters" in fn and isinstance(fn["parameters"], str):
            try:
                fn["parameters"] = json.loads(fn["parameters"])
            except Exception:
                fn["parameters"] = {"type": "object", "properties": {}}
        out.append({"type": "function", "function": fn})
    return out if out else None


def _normalize_tool_calls(tcs: Any) -> list[dict] | None:
    if not tcs or not isinstance(tcs, list):
        return None
    out = []
    for i, tc in enumerate(tcs):
        if not isinstance(tc, dict):
            continue
        fn = tc.get("function")
        if not isinstance(fn, dict):
            name = tc.get("name")
            args = tc.get("arguments", "{}")
        else:
            name = fn.get("name")
            args = fn.get("arguments", "{}")
        if not name:
            continue
        if not isinstance(args, str):
            args = json.dumps(args, ensure_ascii=False)
        out.append({
            "id": str(tc.get("id") or f"call_{i}"),
            "type": "function",
            "function": {"name": str(name), "arguments": args},
        })
    return out if out else None


def encode_messages_kimi_xtml(
    tok,
    messages: list[dict],
    tools: Any = None,
    *,
    thinking: bool = False,
    thinking_effort: str = "high",
) -> list[int] | None:
    """Directly encode messages to token IDs using Kimi K3 XTML segment encoder (zero string round-trip!)."""
    clean: list[dict[str, Any]] = []
    has_reasoning = bool(thinking)
    last_tool_names: list[str] = []
    tool_pos = 0

    for m in messages:
        if not isinstance(m, dict):
            continue
        # Handle nebius/SWE-agent-trajectories {role, text, system_prompt}
        if "text" in m and "content" not in m:
            sys_p = m.get("system_prompt")
            if isinstance(sys_p, str) and sys_p.strip() and not clean:
                clean.append({"role": "system", "content": sys_p})
            txt = m.get("text")
            if not isinstance(txt, str) or not txt.strip():
                continue
            r_raw = str(m.get("role", "user")).lower()
            if r_raw in ("ai", "assistant", "model"):
                role = "assistant"
            elif r_raw == "system":
                role = "system"
            else:
                role = "user"
            clean.append({"role": role, "content": txt})
            continue

        role = m.get("role", "user")
        if role not in ("system", "user", "assistant", "tool"):
            role = "user"
        content = m.get("content")
        if isinstance(content, list):
            content = "\n".join(
                str(c.get("text", c)) if isinstance(c, dict) else str(c) for c in content
            )
        elif content is None:
            content = ""
        elif not isinstance(content, str):
            content = json.dumps(content, ensure_ascii=False)

        rec: dict[str, Any] = {"role": role, "content": content}
        if role == "assistant":
            rc = m.get("reasoning_content")
            if isinstance(rc, str) and rc:
                rec["reasoning_content"] = rc
                has_reasoning = True
            tcs = _normalize_tool_calls(m.get("tool_calls"))
            if tcs:
                rec["tool_calls"] = tcs
                last_tool_names = [tc["function"]["name"] for tc in tcs]
                tool_pos = 0
            else:
                last_tool_names = []
                tool_pos = 0
        elif role == "tool":
            tname = m.get("name") or m.get("tool")
            if not tname and tool_pos < len(last_tool_names):
                tname = last_tool_names[tool_pos]
            tool_pos += 1
            if not tname:
                # Kimi XTML requires a resolvable tool name on tool messages
                tname = "tool_output"
            rec["name"] = str(tname)
            if m.get("tool_call_id"):
                rec["tool_call_id"] = str(m["tool_call_id"])
        clean.append(rec)

    if not clean or not any(r["role"] == "assistant" for r in clean):
        return None

    # Merge consecutive same-role user/system messages
    merged: list[dict[str, Any]] = []
    for rec in clean:
        if merged and rec["role"] in ("user", "system") and merged[-1]["role"] == rec["role"]:
            merged[-1]["content"] = (merged[-1]["content"] + "\n" + rec["content"]).strip()
        else:
            merged.append(rec)
    clean = merged

    norm_tools = _normalize_tools(tools)
    kw: dict[str, Any] = {
        "tokenize": True,
        "add_generation_prompt": False,
        "thinking": has_reasoning,
    }
    if has_reasoning:
        kw["thinking_effort"] = thinking_effort

    try:
        ids = tok.apply_chat_template(clean, tools=norm_tools, **kw)
        if isinstance(ids, list) and len(ids) >= 64 and int(ids[0]) == KIMI_OPEN_ID:
            return ids
    except Exception:
        pass

    # Retry without tool declarations if a malformed JSONSchema caused rejection
    if norm_tools is not None:
        try:
            ids = tok.apply_chat_template(clean, tools=None, **kw)
            if isinstance(ids, list) and len(ids) >= 64 and int(ids[0]) == KIMI_OPEN_ID:
                return ids
        except Exception:
            pass
    return None


def iter_hf_jsonl_rows(
    repo: str,
    filenames: list[str],
    excluded: set[tuple[str, str, int]],
    *,
    skip_rows: int = 0,
) -> Iterator[tuple[str, str, int, dict[str, Any]]]:
    skipped = 0
    for filename in filenames:
        url = hf_hub_url(repo, filename, repo_type="dataset")
        req = urllib.request.Request(url, headers={"User-Agent": "kimi31-corpus/1.0"})
        try:
            with urllib.request.urlopen(req, timeout=240) as resp:
                for row_id, raw_line in enumerate(resp):
                    if skipped < skip_rows:
                        skipped += 1
                        continue
                    if (repo, filename, row_id) in excluded:
                        continue
                    try:
                        obj = json.loads(raw_line.decode("utf-8"))
                    except Exception:
                        continue
                    yield repo, filename, row_id, obj
        except Exception as exc:
            print(f"  [WARN] jsonl stream {repo}/{filename}: {exc}", flush=True)


def iter_hf_parquet_rows(
    repo: str,
    filenames: list[str],
    excluded: set[tuple[str, str, int]],
    *,
    skip_rows: int = 0,
    columns: list[str] | None = None,
) -> Iterator[tuple[str, str, int, dict[str, Any]]]:
    skipped = 0
    for filename in filenames:
        try:
            local_p = Path(hf_hub_download(repo, filename, repo_type="dataset", cache_dir=str(HF_CACHE)))
            pf = pq.ParquetFile(local_p)
            avail = set(pf.schema_arrow.names)
            read_cols = [c for c in columns if c in avail] if columns else None
            row_id = 0
            for rg in range(pf.num_row_groups):
                tbl = pf.read_row_group(rg, columns=read_cols)
                for obj in tbl.to_pylist():
                    cur = row_id
                    row_id += 1
                    if skipped < skip_rows:
                        skipped += 1
                        continue
                    if (repo, filename, cur) in excluded:
                        continue
                    yield repo, filename, cur, obj
        except Exception as exc:
            print(f"  [WARN] parquet stream {repo}/{filename}: {exc}", flush=True)


def row_to_ids(
    tok,
    obj: dict[str, Any],
    *,
    mode: str,
    thinking_effort: str = "high",
) -> list[int] | None:
    if mode == "text":
        txt = obj.get("text")
        if not isinstance(txt, str) or len(txt) < 128:
            return None
        ids = tok.encode(txt, add_special_tokens=False)
        if len(ids) < 64:
            return None
        ids.append(KIMI_EOS_ID)
        return ids

    use_thinking = (mode == "thinking")
    if "trajectory" in obj and isinstance(obj["trajectory"], list):
        return encode_messages_kimi_xtml(
            tok, obj["trajectory"], obj.get("tools"), thinking=use_thinking, thinking_effort=thinking_effort
        )
    if "messages" in obj and isinstance(obj["messages"], list):
        return encode_messages_kimi_xtml(
            tok, obj["messages"], obj.get("tools"), thinking=use_thinking, thinking_effort=thinking_effort
        )
    if "problem" in obj and "solution" in obj:
        return encode_messages_kimi_xtml(
            tok,
            [{"role": "user", "content": str(obj["problem"])}, {"role": "assistant", "content": str(obj["solution"])}],
            thinking=use_thinking,
            thinking_effort=thinking_effort,
        )
    return None


def iter_czech_ids(tok) -> Iterator[list[int]]:
    # 1. Aya Czech
    try:
        p = Path(hf_hub_download("CohereForAI/aya_dataset", "data/train-00000-of-00001.parquet", repo_type="dataset", cache_dir=str(HF_CACHE)))
        tbl = pq.read_table(p, columns=["inputs", "targets", "language"])
        for inp, tgt, lang in zip(tbl["inputs"].to_pylist(), tbl["targets"].to_pylist(), tbl["language"].to_pylist()):
            if str(lang).lower() in ("czech", "ces", "cs") and inp and tgt:
                ids = encode_messages_kimi_xtml(
                    tok, [{"role": "user", "content": str(inp)}, {"role": "assistant", "content": str(tgt)}], thinking=False
                )
                if ids is not None:
                    yield ids
    except Exception as e:
        print(f"  [WARN aya_cs]: {e}", flush=True)

    # 2. OASST2 Czech
    try:
        p = Path(hf_hub_download("OpenAssistant/oasst2", "data/train-00000-of-00001-88ba0162028a73fc.parquet", repo_type="dataset", cache_dir=str(HF_CACHE)))
        tbl = pq.read_table(p, columns=["message_id", "parent_id", "text", "role", "lang"])
        by_id, cs_leaves = {}, []
        for mid, pid, text, role, lang in zip(
            tbl["message_id"].to_pylist(), tbl["parent_id"].to_pylist(),
            tbl["text"].to_pylist(), tbl["role"].to_pylist(), tbl["lang"].to_pylist(),
        ):
            if str(lang) == "cs" and text:
                r = "user" if role == "prompter" else "assistant"
                by_id[mid] = (pid, r, str(text))
                if r == "assistant" and pid:
                    cs_leaves.append(mid)
        for leaf in cs_leaves:
            chain, cur = [], leaf
            while cur in by_id:
                pid, r, text = by_id[cur]
                chain.append({"role": r, "content": text})
                cur = pid
            chain.reverse()
            if len(chain) >= 2 and chain[0]["role"] == "user":
                ids = encode_messages_kimi_xtml(tok, chain, thinking=False)
                if ids is not None:
                    yield ids
    except Exception as e:
        print(f"  [WARN oasst2_cs]: {e}", flush=True)

    # 3. Czech Wikipedia Q&A (shards 0 & 1)
    wiki_prompts = [
        "Vysvětli podrobně a přesně česky téma: {title}.",
        "Napiš přehledný a fakticky přesný encyklopedický výklad v češtině o tématu {title}.",
        "Shrň hlavní fakta, souvislosti a detaily k pojmu {title} v češtině.",
        "Popiš podrobně ve spisovné češtině, co je {title}.",
    ]
    idx = 0
    for si in (0, 1):
        try:
            p = Path(hf_hub_download("wikimedia/wikipedia", f"20231101.cs/train-{si:05d}-of-00004.parquet", repo_type="dataset", cache_dir=str(HF_CACHE)))
            pf = pq.ParquetFile(p)
            for rg in range(pf.num_row_groups):
                tbl = pf.read_row_group(rg, columns=["title", "text"])
                for title, text in zip(tbl["title"].to_pylist(), tbl["text"].to_pylist()):
                    if not text or len(text) < 400:
                        continue
                    idx += 1
                    q = wiki_prompts[idx % len(wiki_prompts)].format(title=str(title))
                    ids = encode_messages_kimi_xtml(
                        tok, [{"role": "user", "content": q}, {"role": "assistant", "content": str(text)}], thinking=False
                    )
                    if ids is not None:
                        yield ids
        except Exception as e:
            print(f"  [WARN wiki_cs {si}]: {e}", flush=True)

    # 4. FineWeb-2 Czech
    try:
        p = Path(hf_hub_download("HuggingFaceFW/fineweb-2", "data/ces_Latn/train/000_00000.parquet", repo_type="dataset", cache_dir=str(HF_CACHE)))
        pf = pq.ParquetFile(p)
        for rg in range(pf.num_row_groups):
            tbl = pf.read_row_group(rg, columns=["text"])
            for text in tbl["text"].to_pylist():
                if not text or len(text) < 600:
                    continue
                ids = encode_messages_kimi_xtml(
                    tok,
                    [{"role": "user", "content": "Napiš souvislý odborný nebo publicistický text v češtině."}, {"role": "assistant", "content": str(text)}],
                    thinking=False,
                )
                if ids is not None:
                    yield ids
    except Exception as e:
        print(f"  [WARN fineweb2_cs]: {e}", flush=True)


def build_eval_phase(out_dir: Path, workers: int) -> None:
    """Build canonical 128 x 8192 + 512 x 2048 sealed eval token pack in native Kimi XTML."""
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    HF_CACHE.mkdir(parents=True, exist_ok=True)

    # Exact 128-window 11-domain sealed evaluation specification
    eval_specs = [
        ("agentic",      10, "thinking", "high", lambda: iter_hf_jsonl_rows("nvidia/Nemotron-SFT-Agentic-v2", ["data/search.jsonl"], set())),
        ("agentic",       9, "thinking", "high", lambda: iter_hf_jsonl_rows("nvidia/Nemotron-SFT-Agentic-v2", ["data/tool_calling.jsonl"], set())),
        ("swe",          12, "chat",     "high", lambda: iter_hf_parquet_rows("nebius/SWE-agent-trajectories", ["data/train-00000-of-00012.parquet"], set(), columns=["trajectory"])),
        ("math",         19, "thinking", "max",  lambda: iter_hf_parquet_rows("nvidia/Nemotron-SFT-Math-v4", ["data/train-00011-of-00012.parquet"], set())),
        ("science",      12, "thinking", "high", lambda: iter_hf_jsonl_rows("nvidia/Nemotron-SFT-Science-v2", ["syn_mcq.jsonl"], set())),
        ("code",         12, "thinking", "max",  lambda: iter_hf_jsonl_rows("nvidia/Nemotron-SFT-Competitive-Programming-v2", ["data/competitive_programming_python_00.jsonl"], set())),
        ("chat_if",      18, "thinking", "high", lambda: iter_hf_jsonl_rows("nvidia/Nemotron-SFT-Instruction-Following-Chat-v3", ["data/instruction_following.jsonl"], set())),
        ("multilingual", 12, "thinking", "high", lambda: iter_hf_jsonl_rows("nvidia/Nemotron-SFT-Multilingual-v2", ["ultra-v3_stem_ja_translated_postedit_final.jsonl"], set())),
        ("longctx",       6, "chat",     "high", lambda: iter_hf_jsonl_rows("nvidia/Nemotron-SFT-Long-Context-Transduction-v1", ["data/train.jsonl"], set())),
        ("safety",        6, "thinking", "high", lambda: iter_hf_jsonl_rows("nvidia/Nemotron-SFT-Safety-v2", ["data/train.jsonl"], set())),
        ("pretrain",      6, "text",     "high", lambda: iter_hf_parquet_rows("nvidia/Nemotron-Pretraining-Dataset-sample", ["Nemotron-CC-High-Quality/part_000000.parquet"], set(), columns=["text"])),
        ("legal",         5, "text",     "high", lambda: iter_hf_parquet_rows("nvidia/Nemotron-Pretraining-Legal-v1", ["Nemotron-Pretraining-Legal-CaseHOLD/part_000000.parquet"], set(), columns=["text"])),
        ("legal",         1, "text",     "high", lambda: iter_hf_parquet_rows("nvidia/Nemotron-Pretraining-Legal-v1", ["Nemotron-Pretraining-Legal-Case-Law-Summary/part_000000.parquet"], set(), columns=["text"])),
    ]
    assert sum(s[1] for s in eval_specs) == 128

    def _build_one(spec):
        dom, n_win, mode, effort, gen_fn = spec
        tok = AutoTokenizer.from_pretrained(str(MODEL_DIR), trust_remote_code=True)
        windows: list[np.ndarray] = []
        win_metas: list[dict[str, Any]] = []
        seen_hashes: set[bytes] = set()
        seen_eval_grams: set[int] = set()

        cur_ids: list[int] = []
        cur_segs: list[dict[str, Any]] = []
        ts = time.perf_counter()

        for repo, fn, row_id, obj in gen_fn():
            ids = row_to_ids(tok, obj, mode=mode, thinking_effort=effort)
            if ids is None:
                continue
            arr = np.asarray(ids, dtype=np.int32)
            # Deduplicate exact & near-duplicate eval conversations (<= 50% internal 13-gram overlap!)
            dh = hashlib.blake2b(arr.tobytes(), digest_size=12).digest()
            if dh in seen_hashes:
                continue
            grams = hash_13grams_u64(arr[:8192], n=13, step=4)
            if grams.size > 0 and seen_eval_grams:
                hits = sum(1 for g in grams.tolist() if g in seen_eval_grams)
                if hits / float(grams.size) > 0.50:
                    continue
            seen_hashes.add(dh)
            seen_eval_grams.update(grams.tolist())

            if mode != "text" and arr.size >= 8192 and not cur_ids:
                w = arr[:8192].copy()
                windows.append(w)
                win_metas.append({
                    "domain": dom,
                    "tokens": 8192,
                    "ids_sha256": hashlib.sha256(w.tobytes()).hexdigest(),
                    "segments": [{"dataset": repo, "file": fn, "row_id": row_id, "mode": mode, "tokens": 8192}],
                })
                if len(windows) >= n_win:
                    break
                continue

            need = 8192 - len(cur_ids)
            take = min(need, arr.size)
            cur_ids.extend(arr[:take].tolist())
            cur_segs.append({"dataset": repo, "file": fn, "row_id": row_id, "mode": mode, "tokens": int(take)})
            if len(cur_ids) == 8192:
                w = np.asarray(cur_ids, dtype=np.int32)
                windows.append(w)
                win_metas.append({
                    "domain": dom,
                    "tokens": 8192,
                    "ids_sha256": hashlib.sha256(w.tobytes()).hexdigest(),
                    "segments": cur_segs,
                })
                cur_ids = []
                cur_segs = []
                if len(windows) >= n_win:
                    break

        assert len(windows) == n_win, f"Eval source {dom} underfilled: {len(windows)}/{n_win}"
        xtml_pct = 100.0 * sum(1 for w in windows if int(w[0]) == KIMI_OPEN_ID) / n_win
        print(f"  [eval:{dom:12s}] {n_win:2d} x 8192 | starts_with_<|open|>={xtml_pct:5.1f}% ({time.perf_counter()-ts:.1f}s)", flush=True)
        return windows, win_metas

    print("[kimi31-eval] Building 128 x 8192 + 512 x 2048 canonical sealed eval pack...", flush=True)
    all_wins: list[np.ndarray] = []
    all_metas: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=min(workers, len(eval_specs))) as ex:
        for ws, ms in ex.map(_build_one, eval_specs):
            all_wins.extend(ws)
            all_metas.extend(ms)

    assert len(all_wins) == 128
    win_arr = np.stack(all_wins, axis=0)  # [128, 8192] int32
    cuts_list = []
    cuts_metas = []
    for wi in range(128):
        all_metas[wi]["idx"] = wi
        all_metas[wi]["file"] = f"eval-{wi:03d}.safetensors"
        for ci in range(4):
            c_idx = wi * 4 + ci
            off = ci * 2048
            cut = win_arr[wi, off : off + 2048].copy()
            cuts_list.append(cut)
            cuts_metas.append({
                "cut": c_idx,
                "window": wi,
                "offset": off,
                "tokens": 2048,
                "domain": all_metas[wi]["domain"],
                "ids_sha256": hashlib.sha256(cut.tobytes()).hexdigest(),
                "file": f"eval2k-{c_idx:03d}.safetensors",
            })
    cut_arr = np.stack(cuts_list, axis=0)  # [512, 2048] int32

    torch.save(torch.from_numpy(win_arr).contiguous(), out_dir / "eval_windows_128x8192.pt")
    torch.save(torch.from_numpy(cut_arr).contiguous(), out_dir / "eval_cuts_512x2048.pt")
    prov = {
        "schema": "kimi31-sealed-eval-tokens.v1",
        "model": "moonshotai/Kimi-K3.1-Pro",
        "vocab_size": 163840,
        "windows": all_metas,
        "cuts": cuts_metas,
    }
    (out_dir / "eval_provenance.json").write_text(json.dumps(prov, indent=2) + "\n")

    xtml_w = int((win_arr[:, 0] == KIMI_OPEN_ID).sum())
    print(
        f"[kimi31-eval] DONE in {time.perf_counter()-t0:.1f}s -> {out_dir}\n"
        f"  windows={win_arr.shape} (XTML <|open|>@0 = {xtml_w}/128, 12 prose = pretrain+legal)\n"
        f"  cuts={cut_arr.shape} | total eval positions = {win_arr.size + cut_arr.size:,}",
        flush=True,
    )


def load_kimi_sealed_screen(out_dir: Path) -> tuple[np.ndarray, np.ndarray, set[tuple[str, str, int]], int]:
    prov = json.loads((out_dir / "eval_provenance.json").read_text())
    excluded: set[tuple[str, str, int]] = set()
    for w in prov["windows"]:
        for seg in w.get("segments", []):
            excluded.add((seg["dataset"], seg["file"], int(seg["row_id"])))
    win_arr = torch.load(out_dir / "eval_windows_128x8192.pt", map_location="cpu", weights_only=True).numpy()
    cut_arr = torch.load(out_dir / "eval_cuts_512x2048.pt", map_location="cpu", weights_only=True).numpy()

    df: Counter[int] = Counter()
    for i in range(win_arr.shape[0]):
        for g in np.unique(hash_13grams_u64(win_arr[i], n=13, step=1)):
            df[int(g)] += 1
    for i in range(cut_arr.shape[0]):
        for g in np.unique(hash_13grams_u64(cut_arr[i], n=13, step=1)):
            gi = int(g)
            if gi not in df:
                df[gi] = 1
    all_h = np.array(sorted(df.keys()), dtype=np.uint64)
    content_h = np.array(sorted(k for k, v in df.items() if v < 5), dtype=np.uint64)
    return content_h, all_h, excluded, int(all_h.size - content_h.size)


def pack_kimi_windows(
    docs: list[np.ndarray],
    seq_len: int,
    target_n: int,
    sorted_forbidden: np.ndarray,
    max_ov_lim: float,
    *,
    is_prose: bool = False,
) -> tuple[list[np.ndarray], int, float, list[np.ndarray]]:
    accepted: list[np.ndarray] = []
    rejected = 0
    max_ov = 0.0
    idx = 0
    n_docs = len(docs)

    if is_prose:
        buf: list[np.ndarray] = []
        buf_len = 0
        while idx < n_docs and len(accepted) < target_n:
            d = docs[idx]
            idx += 1
            buf.append(d)
            buf_len += d.size
            if buf_len >= seq_len:
                cat = np.concatenate(buf)
                off = 0
                while off + seq_len <= cat.size and len(accepted) < target_n:
                    win = cat[off : off + seq_len].copy()
                    off += seq_len
                    ov = overlap_fraction(win, sorted_forbidden, step=1)
                    if ov > max_ov_lim:
                        rejected += 1
                        continue
                    if ov > max_ov:
                        max_ov = ov
                    accepted.append(win)
                rem = cat[off:]
                buf = [rem] if rem.size > 0 else []
                buf_len = rem.size
        return accepted, rejected, max_ov, docs[idx:]

    # Native XTML conversations: every window starts cleanly at <|open|> (163587), NO [BOS]!
    while idx < n_docs and len(accepted) < target_n:
        d = docs[idx]
        idx += 1
        if d.size == 0 or int(d[0]) != KIMI_OPEN_ID:
            continue
        if d.size >= seq_len:
            win = d[:seq_len].copy()
        else:
            parts = [d]
            cur_len = d.size
            while cur_len < seq_len and idx < n_docs:
                nxt = docs[idx]
                idx += 1
                parts.append(nxt)
                cur_len += nxt.size
            if cur_len < seq_len:
                break
            win = np.concatenate(parts)[:seq_len].copy()
        ov = overlap_fraction(win, sorted_forbidden, step=1)
        if ov > max_ov_lim:
            rejected += 1
            continue
        if ov > max_ov:
            max_ov = ov
        accepted.append(win)
    return accepted, rejected, max_ov, docs[idx:]


def build_train_phase(out_dir: Path, max_ov_lim: float, workers: int, seed: int) -> None:
    """Build strictly 13-gram-screened Cal (2.10M) + QAD Wave1 (50.46M) + QAD Wave2 (50.46M) + Dev (786K)."""
    t0 = time.perf_counter()
    content_forbidden, all_forbidden, excluded, n_bp = load_kimi_sealed_screen(out_dir)
    print(
        f"[kimi31-train] Loaded sealed 13-grams: content={content_forbidden.size:,} "
        f"(all={all_forbidden.size:,}, boilerplate_df>=5={n_bp:,}), excluded_rows={len(excluded):,} "
        f"in {time.perf_counter()-t0:.1f}s",
        flush=True,
    )

    # Exact per-domain plan:
    # (name, group, cal_8k, w1_4k, w1_8k, w2_4k, w2_8k, dv_4k, dv_8k, mode, effort, stream_fn_taking_tok)
    # Totals:
    #   cal:   256 x 8192 = 2,097,152 tok (25% ag / 20% swe / 55% anchor)
    #   wave1: 2,464 x 4096 (20%) + 4,928 x 8192 (80%) = 50,462,720 tok (28% ag / 22% swe / 50% anchor)
    #   wave2: 2,464 x 4096 (20%) + 4,928 x 8192 (80%) = 50,462,720 tok (28% ag / 22% swe / 50% anchor)
    #   dev:   64 x 4096 + 64 x 8192 = 786,432 tok
    specs = [
        # --- AGENTIC (28.0% QAD, 25.0% Cal) ---
        ("agentic_tool",    "agentic", 36, 410, 820, 410, 820, 10, 10, "thinking", "high",
         lambda tok: (row_to_ids(tok, obj, mode="thinking", thinking_effort="high")
                      for _, _, _, obj in iter_hf_jsonl_rows("nvidia/Nemotron-SFT-Agentic-v2", ["data/tool_calling.jsonl"], excluded, skip_rows=400))),
        ("agentic_int",     "agentic", 20, 240, 480, 240, 480,  6,  6, "thinking", "high",
         lambda tok: (row_to_ids(tok, obj, mode="thinking", thinking_effort="high")
                      for _, _, _, obj in iter_hf_jsonl_rows("nvidia/Nemotron-SFT-Agentic-v2", ["data/interactive_agent.jsonl"], excluded))),
        ("agentic_search",  "agentic",  8,  40,  80,  40,  80,  2,  2, "thinking", "high",
         lambda tok: (row_to_ids(tok, obj, mode="thinking", thinking_effort="high")
                      for _, _, _, obj in iter_hf_jsonl_rows("nvidia/Nemotron-SFT-Agentic-v2", ["data/search.jsonl"], excluded, skip_rows=200))),
        # --- SWE (22.0% QAD, 20.3% Cal) ---
        ("swe_agent",       "swe",     26, 271, 542, 271, 542,  7,  7, "chat", "high",
         lambda tok: (row_to_ids(tok, obj, mode="chat")
                      for _, _, _, obj in iter_hf_parquet_rows("nebius/SWE-agent-trajectories", [f"data/train-{i:05d}-of-00012.parquet" for i in range(1, 9)], excluded, columns=["trajectory"]))),
        ("swe_openhands",   "swe",     26, 271, 542, 271, 542,  7,  7, "chat", "high",
         lambda tok: (row_to_ids(tok, obj, mode="chat")
                      for _, _, _, obj in iter_hf_parquet_rows("nebius/SWE-rebench-openhands-trajectories", ["trajectories.parquet"], excluded, columns=["trajectory", "tools"]))),
        # --- BALANCED ANCHOR (50.0% QAD, 54.7% Cal; all 9 remaining domains + Czech) ---
        ("math",            "anchor",  24, 222, 444, 222, 444,  5,  5, "thinking", "max",
         lambda tok: (row_to_ids(tok, obj, mode="thinking", thinking_effort="max")
                      for _, _, _, obj in iter_hf_parquet_rows("nvidia/Nemotron-SFT-Math-v4", [f"data/train-{i:05d}-of-00012.parquet" for i in range(0, 11)], excluded))),
        ("code_py",         "anchor",  16, 148, 296, 148, 296,  4,  4, "thinking", "max",
         lambda tok: (row_to_ids(tok, obj, mode="thinking", thinking_effort="max")
                      for _, _, _, obj in iter_hf_jsonl_rows("nvidia/Nemotron-SFT-Competitive-Programming-v2", ["data/competitive_programming_python_01.jsonl", "data/exercism.jsonl", "data/text_to_sql.jsonl"], excluded))),
        ("code_cpp",        "anchor",  10,  74, 148,  74, 148,  2,  2, "thinking", "max",
         lambda tok: (row_to_ids(tok, obj, mode="thinking", thinking_effort="max")
                      for _, _, _, obj in iter_hf_jsonl_rows("nvidia/Nemotron-SFT-Competitive-Programming-v2", ["data/competitive_programming_cpp_01.jsonl", "data/competitive_programming_cpp_00.jsonl"], excluded))),
        ("chat_if",         "anchor",  22, 198, 396, 198, 396,  5,  5, "thinking", "high",
         lambda tok: (row_to_ids(tok, obj, mode="thinking", thinking_effort="high")
                      for _, _, _, obj in iter_hf_jsonl_rows("nvidia/Nemotron-SFT-Instruction-Following-Chat-v3", ["data/chat.jsonl", "data/instruction_following.jsonl"], excluded, skip_rows=400))),
        ("science",         "anchor",  14, 124, 248, 124, 248,  3,  3, "thinking", "high",
         lambda tok: (row_to_ids(tok, obj, mode="thinking", thinking_effort="high")
                      for _, _, _, obj in iter_hf_jsonl_rows("nvidia/Nemotron-SFT-Science-v2", ["so.jsonl", "vendor.jsonl", "rqa.jsonl"], excluded))),
        ("longctx",         "anchor",  12, 124, 248, 124, 248,  3,  3, "chat", "high",
         lambda tok: (row_to_ids(tok, obj, mode="chat")
                      for _, _, _, obj in iter_hf_jsonl_rows("nvidia/Nemotron-SFT-Long-Context-Transduction-v1", ["data/train.jsonl"], excluded, skip_rows=200))),
        ("multilingual_ja", "anchor",   8,  62, 124,  62, 124,  2,  2, "thinking", "high",
         lambda tok: (row_to_ids(tok, obj, mode="thinking", thinking_effort="high")
                      for _, _, _, obj in iter_hf_jsonl_rows("nvidia/Nemotron-SFT-Multilingual-v2", ["ultra-v3_code_ja_translated_final.jsonl", "ultra-v3_math_ja_translated_final.jsonl"], excluded))),
        ("multilingual_cs", "anchor",   8,  62, 124,  62, 124,  2,  2, "chat", "high",
         lambda tok: iter_czech_ids(tok)),
        ("pretrain",        "anchor",  12,  98, 196,  98, 196,  2,  2, "text", "high",
         lambda tok: (row_to_ids(tok, obj, mode="text")
                      for _, _, _, obj in iter_hf_parquet_rows("HuggingFaceFW/fineweb-edu", ["sample/10BT/004_00000.parquet", "sample/10BT/005_00000.parquet", "sample/10BT/006_00000.parquet"], excluded, columns=["text"]))),
        ("legal",           "anchor",   8,  72, 144,  72, 144,  2,  2, "text", "high",
         lambda tok: (row_to_ids(tok, obj, mode="text")
                      for _, _, _, obj in iter_hf_parquet_rows("nvidia/Nemotron-Pretraining-Legal-v1", [
                          "Nemotron-Pretraining-Legal-CaseHOLD/part_000001.parquet",
                          "Nemotron-Pretraining-Legal-CaseHOLD/part_000002.parquet",
                          "Nemotron-Pretraining-Legal-California-Code-Of-Regulations/part_000000.parquet",
                          "Nemotron-Pretraining-Legal-Case-Law-Summary/part_000000.parquet",
                      ], excluded, skip_rows=200, columns=["text"]))),
        ("safety",          "anchor",   6,  48,  96,  48,  96,  2,  2, "thinking", "high",
         lambda tok: (row_to_ids(tok, obj, mode="thinking", thinking_effort="high")
                      for _, _, _, obj in iter_hf_jsonl_rows("nvidia/Nemotron-SFT-Safety-v2", ["data/train.jsonl"], excluded, skip_rows=300))),
    ]

    assert sum(s[2] for s in specs) == 256
    assert sum(s[3] for s in specs) == 2464
    assert sum(s[4] for s in specs) == 4928
    assert sum(s[5] for s in specs) == 2464
    assert sum(s[6] for s in specs) == 4928
    assert sum(s[7] for s in specs) == 64
    assert sum(s[8] for s in specs) == 64

    def _collect_domain(spec_i_and_spec):
        spec_i, spec = spec_i_and_spec
        name, group, n_cal, w1_s, w1_l, w2_s, w2_l, dv_s, dv_l, mode, _, stream_fn = spec
        is_prose = (mode == "text")
        need_tok = (n_cal + w1_l + w2_l + dv_l) * 8192 + (w1_s + w2_s + dv_s) * 4096
        buf_tok = int(need_tok * 1.45) + 512_000

        tok = AutoTokenizer.from_pretrained(str(MODEL_DIR), trust_remote_code=True)
        gen_iter = iter(stream_fn(tok))
        stream_done = False
        seen_hashes: set[bytes] = set()
        tok_count = 0
        doc_count = 0
        ts = time.perf_counter()

        def _pull_more(target_add: int) -> list[np.ndarray]:
            nonlocal stream_done, tok_count, doc_count
            out_docs: list[np.ndarray] = []
            added = 0
            while added < target_add:
                try:
                    ids = next(gen_iter)
                except StopIteration:
                    stream_done = True
                    break
                if ids is None or len(ids) < 64:
                    continue
                if not is_prose and len(ids) > 8192:
                    ids = ids[:8192]
                arr = np.asarray(ids, dtype=np.int32)
                dh = hashlib.blake2b(arr.tobytes(), digest_size=12).digest()
                if dh in seen_hashes:
                    continue
                seen_hashes.add(dh)
                out_docs.append(arr)
                c = min(arr.size, 8192) if not is_prose else arr.size
                added += c
                tok_count += c
                doc_count += 1
            return out_docs

        rng = np.random.default_rng(seed + 1013 * (spec_i + 1))
        cal_l: list[np.ndarray] = []
        dev_l: list[np.ndarray] = []
        tr1_l: list[np.ndarray] = []
        tr2_l: list[np.ndarray] = []
        dev_s: list[np.ndarray] = []
        tr1_s: list[np.ndarray] = []
        tr2_s: list[np.ndarray] = []
        rej = 0
        max_ov = 0.0
        rem: list[np.ndarray] = []

        for round_i in range(30):
            miss_l = (n_cal - len(cal_l)) + (dv_l - len(dev_l)) + (w1_l - len(tr1_l)) + (w2_l - len(tr2_l))
            miss_s = (dv_s - len(dev_s)) + (w1_s - len(tr1_s)) + (w2_s - len(tr2_s))
            if miss_l == 0 and miss_s == 0:
                break
            if stream_done:
                break
            pull = buf_tok if round_i == 0 else max(2_000_000, int((miss_l * 8192 + miss_s * 4096) * 2.0))
            new_docs = _pull_more(pull)
            pool = rem + new_docs
            if not pool:
                break
            if not is_prose:
                long_d = [d for d in pool if d.size >= 4096]
                short_d = [d for d in pool if d.size < 4096]
                rng.shuffle(long_d)
                rng.shuffle(short_d)
                ordered = long_d + short_d
            else:
                rng.shuffle(pool)
                ordered = pool

            for bucket, tgt, slen in (
                (dev_l, dv_l, 8192),
                (cal_l, n_cal, 8192),
                (tr1_l, w1_l, 8192),
                (tr2_l, w2_l, 8192),
            ):
                if len(bucket) < tgt:
                    got, rr, ov, ordered = pack_kimi_windows(ordered, slen, tgt - len(bucket), content_forbidden, max_ov_lim, is_prose=is_prose)
                    bucket.extend(got); rej += rr; max_ov = max(max_ov, ov)
            rng.shuffle(ordered)
            for bucket, tgt, slen in (
                (dev_s, dv_s, 4096),
                (tr1_s, w1_s, 4096),
                (tr2_s, w2_s, 4096),
            ):
                if len(bucket) < tgt:
                    got, rr, ov, ordered = pack_kimi_windows(ordered, slen, tgt - len(bucket), content_forbidden, max_ov_lim, is_prose=is_prose)
                    bucket.extend(got); rej += rr; max_ov = max(max_ov, ov)
            rem = ordered

        print(
            f"  [{name:15s} | {group:7s}] docs={doc_count:6d} ({tok_count/1e6:5.2f}M) | "
            f"cal={len(cal_l)}/{n_cal} w1=({len(tr1_s)}/{w1_s},{len(tr1_l)}/{w1_l}) "
            f"w2=({len(tr2_s)}/{w2_s},{len(tr2_l)}/{w2_l}) dv=({len(dev_s)}/{dv_s},{len(dev_l)}/{dv_l}) | "
            f"max_ov={max_ov:.5f} rej={rej} ({time.perf_counter()-ts:.1f}s)",
            flush=True,
        )
        if (
            len(cal_l) != n_cal or len(tr1_s) != w1_s or len(tr1_l) != w1_l
            or len(tr2_s) != w2_s or len(tr2_l) != w2_l or len(dev_s) != dv_s or len(dev_l) != dv_l
        ):
            raise RuntimeError(f"Domain {name} underfilled after {doc_count} docs ({tok_count/1e6:.2f}M tok)!")
        return {
            "name": name, "group": group, "is_prose": is_prose,
            "cal_l": cal_l, "tr1_s": tr1_s, "tr1_l": tr1_l, "tr2_s": tr2_s, "tr2_l": tr2_l,
            "dev_s": dev_s, "dev_l": dev_l,
            "docs": doc_count, "tokens": tok_count, "rej": rej, "max_ov": max_ov,
        }

    print(f"[kimi31-train] Launching {len(specs)} domain collectors across {workers} threads...", flush=True)
    results = []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for res in ex.map(_collect_domain, enumerate(specs)):
            results.append(res)

    rng = np.random.default_rng(seed)

    def _assemble(key: str):
        wins, doms, grps = [], [], []
        for r in results:
            for w in r[key]:
                wins.append(w); doms.append(r["name"]); grps.append(r["group"])
        perm = rng.permutation(len(wins))
        arr = np.stack([wins[i] for i in perm], axis=0)
        return torch.from_numpy(arr).contiguous(), [doms[i] for i in perm], [grps[i] for i in perm]

    cal_t, cal_dom, cal_grp = _assemble("cal_l")
    w1_s_t, w1_s_dom, w1_s_grp = _assemble("tr1_s")
    w1_l_t, w1_l_dom, w1_l_grp = _assemble("tr1_l")
    w2_s_t, w2_s_dom, w2_s_grp = _assemble("tr2_s")
    w2_l_t, w2_l_dom, w2_l_grp = _assemble("tr2_l")
    dv_s_t, dv_s_dom, dv_s_grp = _assemble("dev_s")
    dv_l_t, dv_l_dom, dv_l_grp = _assemble("dev_l")

    # Independent strict stride=1 post-pack decontamination audit across ALL splits!
    def _audit(t: torch.Tensor, label: str) -> dict[str, Any]:
        np_t = t.numpy()
        ovs = np.array([overlap_fraction(np_t[i], content_forbidden, step=1) for i in range(np_t.shape[0])], dtype=np.float64)
        n_over = int((ovs > max_ov_lim).sum())
        assert n_over == 0, f"AUDIT FAILED on {label}: {n_over} windows > {max_ov_lim}!"
        xtml_pct = float((np_t[:, 0] == KIMI_OPEN_ID).mean()) * 100.0
        bos_pct = float((np_t[:, 0] == KIMI_BOS_ID).mean()) * 100.0
        assert bos_pct == 0.0, f"AUDIT FAILED on {label}: unexpected [BOS] at pos 0 ({bos_pct:.2f}%)"
        return {
            "shape": list(t.shape),
            "tokens": int(t.numel()),
            "starts_with_xtml_open_pct": round(xtml_pct, 2),
            "starts_with_bos_pct": round(bos_pct, 2),
            "content_13gram_overlap_max": float(ovs.max()),
            "content_13gram_overlap_p99": float(np.percentile(ovs, 99)),
            "content_13gram_overlap_mean": float(ovs.mean()),
            "windows_exceeding_limit": n_over,
        }

    t_aud = time.perf_counter()
    aud = {
        "cal_8k": _audit(cal_t, "cal_8k"),
        "wave1_long_8k": _audit(w1_l_t, "wave1_long_8k"),
        "wave1_short_4k": _audit(w1_s_t, "wave1_short_4k"),
        "wave2_long_8k": _audit(w2_l_t, "wave2_long_8k"),
        "wave2_short_4k": _audit(w2_s_t, "wave2_short_4k"),
        "dev_long_8k": _audit(dv_l_t, "dev_long_8k"),
        "dev_short_4k": _audit(dv_s_t, "dev_short_4k"),
    }
    print(f"[kimi31-train] Independent stride=1 audit PASSED (0 violations) in {time.perf_counter()-t_aud:.1f}s", flush=True)

    grp_toks: Counter[str] = Counter()
    dom_toks: Counter[str] = Counter()
    for d, g in zip(w1_l_dom + w2_l_dom, w1_l_grp + w2_l_grp):
        grp_toks[g] += 8192; dom_toks[d] += 8192
    for d, g in zip(w1_s_dom + w2_s_dom, w1_s_grp + w2_s_grp):
        grp_toks[g] += 4096; dom_toks[d] += 4096
    tot_qad = int(w1_l_t.numel() + w1_s_t.numel() + w2_l_t.numel() + w2_s_t.numel())

    manifest = {
        "schema": "kimi31-qad-corpora.v1",
        "model": "moonshotai/Kimi-K3.1-Pro",
        "sealed_13grams_total": int(all_forbidden.size),
        "sealed_13grams_content_df_lt_5": int(content_forbidden.size),
        "sealed_13grams_boilerplate_df_ge_5": int(n_bp),
        "excluded_eval_rows": len(excluded),
        "max_13gram_overlap_limit": max_ov_lim,
        "cal_total_tokens": int(cal_t.numel()),
        "qad_wave1_tokens": int(w1_l_t.numel() + w1_s_t.numel()),
        "qad_wave2_tokens": int(w2_l_t.numel() + w2_s_t.numel()),
        "qad_combined_tokens": tot_qad,
        "dev_canary_tokens": int(dv_l_t.numel() + dv_s_t.numel()),
        "qad_group_pct": {k: round(100.0 * v / tot_qad, 2) for k, v in grp_toks.items()},
        "qad_domain_pct": {k: round(100.0 * v / tot_qad, 2) for k, v in dom_toks.items()},
        "audit": aud,
        "per_domain_collection": {
            r["name"]: {"group": r["group"], "docs": r["docs"], "tokens": r["tokens"], "rej": r["rej"], "max_ov": r["max_ov"]}
            for r in results
        },
    }

    torch.save({"long_ids": cal_t, "long_domains": cal_dom, "long_groups": cal_grp}, out_dir / "kimi31_cal_8k.pt")
    torch.save({
        "long_ids": w1_l_t, "short_ids": w1_s_t,
        "long_domains": w1_l_dom, "short_domains": w1_s_dom,
        "long_groups": w1_l_grp, "short_groups": w1_s_grp,
    }, out_dir / "kimi31_qad_wave1_8k.pt")
    torch.save({
        "long_ids": w2_l_t, "short_ids": w2_s_t,
        "long_domains": w2_l_dom, "short_domains": w2_s_dom,
        "long_groups": w2_l_grp, "short_groups": w2_s_grp,
    }, out_dir / "kimi31_qad_wave2_8k.pt")
    torch.save({
        "long_ids": dv_l_t, "short_ids": dv_s_t,
        "long_domains": dv_l_dom, "short_domains": dv_s_dom,
        "long_groups": dv_l_grp, "short_groups": dv_s_grp,
    }, out_dir / "kimi31_dev_canary_8k.pt")
    (out_dir / "kimi31_corpus_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    print(
        f"\n[kimi31-train] ALL DONE in {time.perf_counter()-t0:.1f}s -> {out_dir}\n"
        f"  CAL:   {tuple(cal_t.shape)} ({cal_t.numel()/1e6:.2f}M tok)\n"
        f"  WAVE1: {tuple(w1_l_t.shape)} + {tuple(w1_s_t.shape)} ({(w1_l_t.numel()+w1_s_t.numel())/1e6:.2f}M tok)\n"
        f"  WAVE2: {tuple(w2_l_t.shape)} + {tuple(w2_s_t.shape)} ({(w2_l_t.numel()+w2_s_t.numel())/1e6:.2f}M tok)\n"
        f"  DEV:   {tuple(dv_l_t.shape)} + {tuple(dv_s_t.shape)} ({(dv_l_t.numel()+dv_s_t.numel())/1e6:.2f}M tok)\n"
        f"  GROUPS: {manifest["qad_group_pct"]}",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["eval", "train", "all"], required=True)
    ap.add_argument("--out-dir", type=Path, default=Path("/mnt/nvme/kimi31/corpus"))
    ap.add_argument("--max-13gram-overlap", type=float, default=0.005)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--seed", type=int, default=20261206)
    args = ap.parse_args()
    if args.phase in ("eval", "all"):
        build_eval_phase(args.out_dir, args.workers)
    if args.phase in ("train", "all"):
        build_train_phase(args.out_dir, args.max_13gram_overlap, args.workers, args.seed)


if __name__ == "__main__":
    main()
