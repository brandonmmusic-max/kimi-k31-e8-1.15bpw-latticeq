#!/usr/bin/env python3
"""Build Stage 4 OPD prompt pack (/mnt/nvme/kimi31/corpus/kimi31_stage4_opd_prompts.pt).

Constructs 2,560 rich Kimi-K3.1-Pro XTML prompts targeting ~5.2M generated assistant tokens:
  - 35.0% (896) Multi-turn Agentic + Tool Calling
  - 25.0% (640) Multi-turn SWE / Repo Debugging
  - 15.0% (384) Long-Context & Public Legal Reasoning (public datasets only; zero private data)
  - 15.0% (384) Hard Math & Coding (<think> multi-step)
  - 10.0% (256) Chat / Instruction Following / Safety / Multilingual (Japanese + Czech)

Enforces:
  - 0.0% [BOS]@0; 100.0% XTML <|open|> start; 100.0% ends on <|open|>think<|sep|>
  - <= 0.5% stride-1 content 13-gram overlap vs eval_windows_128x8192, eval_cuts_512x2048,
    and kindlingai_heldout_41x2k (separately and combined)
  - Zero overlap vs Stage 1, Wave 2, Stage 3, Wave-4 Replay, Cal, Dev, and internal duplicates.
"""
import hashlib
import json
import os
import random
import re
import time
from collections import Counter
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

import numpy as np
import pyarrow.parquet as pq
import torch
from transformers import AutoTokenizer

SRC_DIR = "/mnt/nvme/scratch/stage4_src_cache"
CORPUS_DIR = "/mnt/nvme/kimi31/corpus"
MODEL_DIR = "/mnt/nvme/models/Kimi-K3.1-Pro"
OUT_PT = os.path.join(CORPUS_DIR, "kimi31_stage4_opd_prompts.pt")
OUT_MANIFEST = os.path.join(CORPUS_DIR, "kimi31_stage4_opd_prompts_manifest.json")

KIMI_BOS_ID = 163584
KIMI_EOS_ID = 163585
KIMI_EOM_ID = 163586
KIMI_OPEN_ID = 163587
KIMI_SEP_ID = 163589
KIMI_PAD_ID = 163839
EXPECTED_TAIL_3 = [163587, 39964, 163589]  # <|open|>think<|sep|>

NGRAM_N = 13
MAX_OVERLAP = 0.005
DEFAULT_MAX_PROMPT_TOK = 5632
LONGCTX_MAX_PROMPT_TOK = 6144
DEFAULT_MAX_NEW_TOK = 2048

# Exact 35 / 25 / 15 / 15 / 10 quotas totaling 2,560 (= 20 * 128 = 40 * 64)
BUCKET_TARGETS = [
    # 1. Agentic + Tool Calling (896 = 35.00%)
    ("nv_agentic_v4_tool", "agentic", "agentic", 352),
    ("nv_agentic_v4_know", "agentic", "agentic", 144),
    ("nv_terminal", "agentic", "agentic", 224),
    ("nv_agentic_v1", "agentic", "agentic", 176),
    # 2. SWE / Repo Debugging (640 = 25.00%)
    ("nv_swe_v3", "swe", "swe", 240),
    ("nv_open_swe", "swe", "swe", 200),
    ("nv_swe_zero", "swe", "swe", 200),
    # 3. Long-Context & Public Legal Reasoning (384 = 15.00%)
    ("longctx", "longctx", "longctx_legal", 216),
    ("legal", "legal", "longctx_legal", 168),
    # 4. Hard Math & Coding (384 = 15.00%)
    ("math", "math", "math_code", 192),
    ("code_py", "code", "math_code", 128),
    ("code_cpp", "code", "math_code", 64),
    # 5. Chat / IF / Safety / Multilingual (256 = 10.00%)
    ("chat_if", "chat_if", "chat_safety_multi", 100),
    ("safety", "safety", "chat_safety_multi", 56),
    ("multilingual_ja", "multilingual", "chat_safety_multi", 50),
    ("multilingual_cs", "multilingual", "chat_safety_multi", 50),
]


def extract_13gram_hashes(arr: np.ndarray) -> np.ndarray:
    arr64 = np.asarray(arr, dtype=np.uint64)
    if arr64.shape[0] < NGRAM_N:
        return np.empty(0, dtype=np.uint64)
    n_win = arr64.shape[0] - NGRAM_N + 1
    h = np.full(n_win, np.uint64(14695981039346656037), dtype=np.uint64)
    prime = np.uint64(1099511628211)
    for k in range(NGRAM_N):
        h = (h ^ (arr64[k : k + n_win] + np.uint64(0x9E3779B97F4A7C15))) * prime
    return h


def build_eval_ngram_sets() -> Tuple[Set[int], Set[int], Set[int], Dict[str, int]]:
    ev_w = torch.load(os.path.join(CORPUS_DIR, "eval_windows_128x8192.pt"), map_location="cpu", weights_only=False)
    ev_c = torch.load(os.path.join(CORPUS_DIR, "eval_cuts_512x2048.pt"), map_location="cpu", weights_only=False)
    kai = torch.load(os.path.join(CORPUS_DIR, "kindlingai_heldout_41x2k.pt"), map_location="cpu", weights_only=False)

    w_ids = ev_w["ids"] if isinstance(ev_w, dict) else ev_w
    c_ids = ev_c["ids"] if isinstance(ev_c, dict) else ev_c
    k_ids = kai["ids"] if isinstance(kai, dict) else kai

    df_eval: Counter = Counter()
    for t in (w_ids, c_ids):
        for row in t.numpy():
            df_eval.update(np.unique(extract_13gram_hashes(row)).tolist())

    df_kai: Counter = Counter()
    for row in k_ids.numpy():
        df_kai.update(np.unique(extract_13gram_hashes(row)).tolist())

    df_combined: Counter = Counter(df_eval)
    df_combined.update(df_kai)

    boilerplate = {h for h, c in df_combined.items() if c >= 5}
    eval_content = {h for h in df_eval if h not in boilerplate}
    kai_content = {h for h in df_kai if h not in boilerplate}
    combined_content = eval_content | kai_content

    stats = {
        "eval_windows_seqs": int(w_ids.shape[0]),
        "eval_cuts_seqs": int(c_ids.shape[0]),
        "kindlingai_seqs": int(k_ids.shape[0]),
        "combined_13grams_total": len(df_combined),
        "combined_13grams_boilerplate_df_ge_5": len(boilerplate),
        "eval_13grams_content": len(eval_content),
        "kindlingai_13grams_content": len(kai_content),
        "combined_13grams_content": len(combined_content),
    }
    return eval_content, kai_content, combined_content, stats


def build_prior_chunk_hashes() -> Set[bytes]:
    """Collect 64-token content hashes across all prior corpora (stride 128 starting at pos 256)."""
    seen: Set[bytes] = set()
    prior_files = [
        "eval_windows_128x8192.pt",
        "eval_cuts_512x2048.pt",
        "kindlingai_heldout_41x2k.pt",
        "kimi31_cal_8k.pt",
        "kimi31_dev_canary_8k.pt",
        "kimi31_qad_wave1_8k.pt",
        "kimi31_qad_wave2_8k.pt",
        "kimi31_stage2_wave2_nv.pt",
        "kimi31_stage2_wave3_nv.pt",
        "kimi31_stage4_replay_w4.pt",
    ]
    for fn in prior_files:
        p = os.path.join(CORPUS_DIR, fn)
        if not os.path.exists(p):
            continue
        obj = torch.load(p, map_location="cpu", weights_only=False)
        tensors = []
        if isinstance(obj, torch.Tensor):
            tensors.append(obj)
        elif isinstance(obj, dict):
            for k in ("ids", "long_ids", "short_ids"):
                if k in obj and isinstance(obj[k], torch.Tensor):
                    tensors.append(obj[k])
        for t in tensors:
            arr = t.to(torch.int32).numpy()
            n_cols = arr.shape[1]
            for row in arr:
                # Sample 64-token chunks past common headers to catch any shared problem/trajectory
                for s in range(256, n_cols - 64, 256):
                    seen.add(hashlib.blake2b(row[s : s + 64].tobytes(), digest_size=12).digest())
                if n_cols >= 128:
                    seen.add(hashlib.blake2b(row[-64:].tobytes(), digest_size=12).digest())
    return seen


def strip_empty_required(obj: Any) -> Any:
    """Recursively remove redundant empty 'required': [] in JSONSchema tool definitions."""
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            if k == "required" and isinstance(v, list) and len(v) == 0:
                continue
            out[k] = strip_empty_required(v)
        return out
    if isinstance(obj, list):
        return [strip_empty_required(x) for x in obj]
    return obj


def normalize_tools_flex(raw_tools: Any) -> Optional[List[Dict[str, Any]]]:
    if not raw_tools:
        return None
    if isinstance(raw_tools, str):
        try:
            raw_tools = json.loads(raw_tools)
        except Exception:
            return None
    if not isinstance(raw_tools, list):
        return None
    norm = []
    for t in raw_tools:
        if isinstance(t, str):
            try:
                t = json.loads(t)
            except Exception:
                continue
        if not isinstance(t, dict):
            continue
        if "function" in t and isinstance(t["function"], dict):
            fn = dict(t["function"])
            if not fn.get("name"):
                continue
            norm.append({"type": "function", "function": strip_empty_required(fn)})
        elif "name" in t:
            norm.append({"type": "function", "function": strip_empty_required(dict(t))})
    return norm if norm else None


def normalize_tool_calls(raw_tcs: Any) -> Optional[List[Dict[str, Any]]]:
    if not raw_tcs:
        return None
    if isinstance(raw_tcs, str):
        try:
            raw_tcs = json.loads(raw_tcs)
        except Exception:
            return None
    if not isinstance(raw_tcs, list):
        return None
    out = []
    for i, tc in enumerate(raw_tcs):
        if isinstance(tc, str):
            try:
                tc = json.loads(tc)
            except Exception:
                continue
        if not isinstance(tc, dict):
            continue
        fn = tc.get("function")
        if isinstance(fn, str):
            try:
                fn = json.loads(fn)
            except Exception:
                continue
        if not isinstance(fn, dict):
            if "name" in tc:
                fn = {"name": tc["name"], "arguments": tc.get("arguments", "{}")}
            else:
                continue
        name = fn.get("name")
        if not name:
            continue
        args = fn.get("arguments", "{}")
        if args is None:
            args = "{}"
        elif not isinstance(args, str):
            try:
                args = json.dumps(args, ensure_ascii=False)
            except Exception:
                args = str(args)
        out.append(
            {
                "id": str(tc.get("id") or f"call_{i}"),
                "type": "function",
                "function": {"name": str(name), "arguments": args},
            }
        )
    return out if out else None


def normalize_messages(raw_msgs: Any) -> List[Dict[str, Any]]:
    if not isinstance(raw_msgs, list):
        return []
    out: List[Dict[str, Any]] = []
    for m in raw_msgs:
        if not isinstance(m, dict):
            continue
        role = m.get("role") or m.get("from") or ""
        role_map = {"human": "user", "gpt": "assistant", "observation": "tool"}
        role = role_map.get(str(role).lower(), str(role).lower())
        if role not in ("system", "user", "assistant", "tool"):
            continue
        content = m.get("content")
        if content is None:
            content = m.get("value", "")
        if not isinstance(content, str):
            try:
                content = json.dumps(content, ensure_ascii=False)
            except Exception:
                content = str(content)
        msg: Dict[str, Any] = {"role": role, "content": content}
        if role == "assistant":
            rc = m.get("reasoning_content")
            if isinstance(rc, str) and rc.strip():
                msg["reasoning_content"] = rc
            tcs = normalize_tool_calls(m.get("tool_calls"))
            if tcs:
                msg["tool_calls"] = tcs
        elif role == "tool":
            if m.get("tool_call_id"):
                msg["tool_call_id"] = str(m["tool_call_id"])
            if m.get("name"):
                msg["name"] = str(m["name"])
        out.append(msg)
    return out


def iter_jsonl(filename: str) -> Iterable[Dict[str, Any]]:
    path = os.path.join(SRC_DIR, filename)
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except Exception:
                continue


def iter_parquet(filename: str, columns: Optional[List[str]] = None) -> Iterable[Dict[str, Any]]:
    path = os.path.join(SRC_DIR, filename)
    pf = pq.ParquetFile(path)
    for rg in range(pf.num_row_groups):
        tbl = pf.read_row_group(rg, columns=columns)
        for row in tbl.to_pylist():
            yield row


def clean_legal_ecfr(text: str) -> Optional[str]:
    m = re.search(r"\n\s*Answer\s*:", text)
    if not m:
        return None
    q = text[: m.start()].strip()
    if len(q) < 120 or len(q) > 8000:
        return None
    return (
        q
        + "\n\nProvide a thorough legal analysis citing the applicable statutory and regulatory "
        "provisions, evaluate each relevant consideration or option, and state your final conclusion clearly."
    )


def clean_legal_caselaw(text: str) -> Optional[str]:
    m = re.search(r"\n\s*Answer\s*:", text)
    if not m:
        return None
    q = text[: m.start()].strip()
    if len(q) < 200 or len(q) > 10000:
        return None
    return (
        q
        + "\n\nAnalyze the legal context of the citing opinion carefully, explain why the incorrect "
        "options do not fit the citation, and identify the exact holding statement."
    )


def clean_legal_func_dec(text: str) -> Optional[str]:
    m = re.search(r"\n\s*(Explanation|Label)\s*:", text)
    if not m:
        return None
    q = text[: m.start()].strip()
    if len(q) < 200 or len(q) > 8000:
        return None
    return (
        q
        + "\n\nExplain your reasoning with reference to the legal role of the excerpt in the judicial "
        "opinion, then state the exact classification label."
    )


def clean_legal_ny_ethics(text: str) -> Optional[str]:
    text = text.strip()
    if len(text) < 800:
        return None
    # Keep first ~10,000 chars cleanly on paragraph boundary
    if len(text) > 10000:
        cut = text.rfind("\n", 0, 10000)
        text = text[: cut if cut > 4000 else 10000].strip()
    return (
        "Read the following public New York Courts Judicial Ethics Advisory Opinion carefully and "
        "prepare a structured legal brief covering:\n"
        "1. The judicial inquiry and material facts.\n"
        "2. The governing sections of the Rules Governing Judicial Conduct (22 NYCRR Part 100) and prior advisory opinions cited.\n"
        "3. The Committee's analytical reasoning and key boundaries/conditions.\n"
        "4. Practical compliance guidance and final disposition.\n\n"
        f"{text}"
    )


CS_PROMPT_TEMPLATES = [
    (
        "Přečti si následující český encyklopedický text o tématu \"{title}\" a vypracuj strukturovaný "
        "odborný rozbor v češtině: (1) hlavní fakta a historický nebo technický kontext, "
        "(2) klíčové souvislosti a význam, (3) tři přesné kontrolní otázky s podrobnými odpověďmi "
        "vycházejícími výhradně z textu.\n\n{body}"
    ),
    (
        "Na základě následujícího českého textu k tématu \"{title}\" napiš v češtině podrobné věcné "
        "shrnutí, vyzdvihni nejdůležitější údaje (data, pojmy, vztahy) a vysvětli širší souvislosti "
        "srozumitelně, ale odborně přesně.\n\n{body}"
    ),
    (
        "Analyzuj níže uvedený text o \"{title}\" v českém jazyce. Rozděl informace do tematických "
        "celků, upozorni na případná omezení nebo nejednoznačnosti v textu a formuluj stručný závěr.\n\n{body}"
    ),
]


def build_candidate_streams(rng: random.Random) -> Dict[str, Iterable[Tuple[List[Dict[str, Any]], Optional[List[Dict[str, Any]]], str]]]:
    """Return lazy candidate streams yielding (messages, tools, dedup_key) per sub-domain."""

    def stream_jsonl_msgs(files: List[str], msg_key: str = "messages", tools_key: Optional[str] = "tools"):
        for fn in files:
            for idx, r in enumerate(iter_jsonl(fn)):
                msgs = normalize_messages(r.get(msg_key))
                if not msgs:
                    continue
                tools = normalize_tools_flex(r.get(tools_key)) if tools_key else None
                uid = str(r.get("uuid") or r.get("question_id") or f"{fn}:{idx}")
                yield (msgs, tools, uid)

    def stream_terminal():
        term_files = [
            "term_mixed_debug.parquet",
            "term_mixed_sec.parquet",
            "term_mixed_file.parquet",
            "term_mixed_ds.parquet",
            "term_mixed_dp.parquet",
            "term_mixed_sci.parquet",
            "term_med_sysadmin.parquet",
        ]
        iters = [iter(iter_parquet(fn, columns=["conversations", "task", "trial_name"])) for fn in term_files]
        active = list(range(len(iters)))
        seen_tasks: Set[str] = set()
        while active:
            nxt = []
            for idx in active:
                try:
                    r = next(iters[idx])
                except StopIteration:
                    continue
                nxt.append(idx)
                task_id = str(r.get("task") or "")
                if task_id and task_id in seen_tasks:
                    continue
                msgs = normalize_messages(r.get("conversations"))
                if len(msgs) >= 2:
                    if task_id:
                        seen_tasks.add(task_id)
                    yield (msgs, None, str(r.get("trial_name") or f"term:{idx}:{task_id}"))
            active = nxt

    def stream_swe_v3():
        for fn in ("swe_v3_093.parquet", "swe_v3_095.parquet"):
            for idx, r in enumerate(iter_parquet(fn, columns=["messages", "uuid"])):
                msgs = normalize_messages(r.get("messages"))
                if len(msgs) >= 3:
                    yield (msgs, None, str(r.get("uuid") or f"{fn}:{idx}"))

    def stream_open_swe():
        # Interleave open_swe_tail (160) and open_swe_cc_tail (40) at 4:1 ratio
        it1 = iter(iter_parquet("open_swe_tail.parquet", columns=["messages", "tools", "instance_id", "trajectory_id"]))
        it2 = iter(iter_parquet("open_swe_cc_tail.parquet", columns=["messages", "tools", "instance_id", "trajectory_id"]))
        seen_inst: Set[str] = set()
        step = 0
        while True:
            use_cc = (step % 5 == 4)
            step += 1
            got = None
            try:
                got = next(it2 if use_cc else it1)
            except StopIteration:
                try:
                    got = next(it1 if use_cc else it2)
                except StopIteration:
                    break
            inst = str(got.get("instance_id") or "")
            if inst and inst in seen_inst:
                continue
            msgs = normalize_messages(got.get("messages"))
            tools = normalize_tools_flex(got.get("tools"))
            if len(msgs) >= 3:
                if inst:
                    seen_inst.add(inst)
                yield (msgs, tools, str(got.get("trajectory_id") or inst))

    def stream_swe_zero():
        seen_inst: Set[str] = set()
        for fn in ("swe_zero_063.parquet", "swe_zero_062.parquet"):
            for idx, r in enumerate(iter_parquet(fn, columns=["trajectory", "instance_id", "trajectory_id"])):
                inst = str(r.get("instance_id") or "")
                if inst and inst in seen_inst:
                    continue
                msgs = normalize_messages(r.get("trajectory"))
                if len(msgs) >= 3:
                    if inst:
                        seen_inst.add(inst)
                    yield (msgs, None, str(r.get("trajectory_id") or f"{fn}:{idx}"))

    def stream_legal():
        # Balanced round-robin across all 4 public legal reasoning sources (ZERO private/Kentucky data!)
        def gen_src(fn: str, cleaner):
            for idx, r in enumerate(iter_parquet(fn, columns=["text", "uuid"])):
                prompt_txt = cleaner(str(r.get("text") or ""))
                if prompt_txt:
                    msgs = [
                        {"role": "user", "content": prompt_txt},
                        {"role": "assistant", "content": "placeholder"},
                    ]
                    yield (msgs, None, str(r.get("uuid") or f"{fn}:{idx}"))

        # Target proportions: 64 eCFR, 36 CaseHOLD, 32 FuncDec, 36 NY Ethics (~ 2:1:1:1)
        g_ecfr = iter(gen_src("legal_ecfr_qa_3.parquet", clean_legal_ecfr))
        g_case = iter(gen_src("legal_caselaw_sum.parquet", clean_legal_caselaw))
        g_func = iter(gen_src("legal_func_dec.parquet", clean_legal_func_dec))
        g_ny = iter(gen_src("legal_ny_ethics.parquet", clean_legal_ny_ethics))
        cycle = [g_ecfr, g_ecfr, g_case, g_func, g_ny]
        idx = 0
        exhausted = 0
        while exhausted < len(cycle):
            g = cycle[idx % len(cycle)]
            idx += 1
            try:
                yield next(g)
                exhausted = 0
            except StopIteration:
                exhausted += 1

    def stream_math():
        for idx, r in enumerate(iter_parquet("math_v4_011.parquet", columns=["messages", "uuid", "problem"])):
            msgs = normalize_messages(r.get("messages"))
            if len(msgs) >= 2:
                yield (msgs, None, str(r.get("uuid") or f"math:{idx}"))

    def stream_code_py():
        it_cp = iter(stream_jsonl_msgs(["code_py_tail.jsonl"], tools_key=None))
        it_ex = iter(stream_jsonl_msgs(["code_exercism_tail.jsonl"], tools_key=None))
        # ~70% competitive programming Python, ~30% multi-turn Exercism
        step = 0
        while True:
            use_ex = (step % 10 in (2, 6, 9))
            step += 1
            try:
                yield next(it_ex if use_ex else it_cp)
            except StopIteration:
                try:
                    yield next(it_cp if use_ex else it_ex)
                except StopIteration:
                    break

    def stream_chat_if():
        it_if = iter(stream_jsonl_msgs(["if_tail.jsonl"], tools_key=None))
        it_ch = iter(stream_jsonl_msgs(["chat_tail.jsonl"], tools_key=None))
        # ~56% instruction following, ~44% general chat
        step = 0
        while True:
            use_if = (step % 9 < 5)
            step += 1
            try:
                yield next(it_if if use_if else it_ch)
            except StopIteration:
                try:
                    yield next(it_ch if use_if else it_if)
                except StopIteration:
                    break

    def stream_multi_ja():
        it_c = iter(stream_jsonl_msgs(["multi_ja_code.jsonl"], tools_key=None))
        it_s = iter(stream_jsonl_msgs(["multi_ja_stem.jsonl"], tools_key=None))
        step = 0
        while True:
            use_c = (step % 2 == 0)
            step += 1
            try:
                yield next(it_c if use_c else it_s)
            except StopIteration:
                try:
                    yield next(it_s if use_c else it_c)
                except StopIteration:
                    break

    def stream_multi_cs():
        for idx, r in enumerate(iter_parquet("multi_cs_wiki3.parquet", columns=["id", "title", "text"])):
            title = str(r.get("title") or "").strip()
            body = str(r.get("text") or "").strip()
            if len(body) < 1200 or not title:
                continue
            if len(body) > 9000:
                cut = body.rfind("\n", 0, 9000)
                body = body[: cut if cut > 4000 else 9000].strip()
            tpl = CS_PROMPT_TEMPLATES[idx % len(CS_PROMPT_TEMPLATES)]
            msgs = [
                {"role": "user", "content": tpl.format(title=title, body=body)},
                {"role": "assistant", "content": "placeholder"},
            ]
            yield (msgs, None, f"wiki_cs:{r.get('id', idx)}")

    def stream_agentic_v1():
        it_t = iter(stream_jsonl_msgs(["agentic_v1_tool.jsonl"]))
        it_i = iter(stream_jsonl_msgs(["agentic_v1_inter.jsonl"]))
        step = 0
        while True:
            use_i = (step % 11 in (2, 5, 8, 10))
            step += 1
            try:
                yield next(it_i if use_i else it_t)
            except StopIteration:
                try:
                    yield next(it_t if use_i else it_i)
                except StopIteration:
                    break

    return {
        "nv_agentic_v4_tool": stream_jsonl_msgs(["agentic_v4_tool.jsonl"]),
        "nv_agentic_v4_know": stream_jsonl_msgs(["agentic_v4_know.jsonl"]),
        "nv_terminal": stream_terminal(),
        "nv_agentic_v1": stream_agentic_v1(),
        "nv_swe_v3": stream_swe_v3(),
        "nv_open_swe": stream_open_swe(),
        "nv_swe_zero": stream_swe_zero(),
        "longctx": stream_jsonl_msgs(["longctx_tail.jsonl"], tools_key=None),
        "legal": stream_legal(),
        "math": stream_math(),
        "code_py": stream_code_py(),
        "code_cpp": stream_jsonl_msgs(["code_cpp_tail.jsonl"], tools_key=None),
        "chat_if": stream_chat_if(),
        "safety": stream_jsonl_msgs(["safety_tail.jsonl"], tools_key=None),
        "multilingual_ja": stream_multi_ja(),
        "multilingual_cs": stream_multi_cs(),
    }


def choose_slice_and_tokenize(
    tok: Any,
    msgs: List[Dict[str, Any]],
    tools: Optional[List[Dict[str, Any]]],
    effort: str,
    want_midturn: bool,
    min_tok: int,
    max_tok: int,
    rng: random.Random,
) -> Optional[Tuple[List[int], int]]:
    """Slice cleanly before a real assistant turn and tokenize with Kimi XTML chat template."""
    valid_ks = [
        k for k in range(1, len(msgs))
        if msgs[k]["role"] == "assistant" and msgs[k - 1]["role"] in ("user", "tool")
    ]
    if not valid_ks:
        return None

    # Build ordered candidate slice points: mix turn-1 and mid-trajectory turns
    if want_midturn and len(valid_ks) > 1:
        later = valid_ks[1:]
        # Prefer assistant turns that invoke tools or follow tool observations, bounded to early-to-mid turns
        preferred = [k for k in later if msgs[k].get("tool_calls") or msgs[k - 1]["role"] == "tool"]
        pool = preferred if preferred else later
        # Pick up to 3 candidate depths (deepest first up to index 16, then shallower fallback)
        bounded = [k for k in pool if k <= 24] or pool[:6]
        picked = rng.choice(bounded)
        cand_ks = [picked]
        # Add shallower fallbacks in case picked exceeds max_tok
        for fb in reversed([k for k in valid_ks if k < picked]):
            if fb not in cand_ks:
                cand_ks.append(fb)
        cand_ks = cand_ks[:4]
    else:
        cand_ks = [valid_ks[0]]

    for k in cand_ks:
        prefix = msgs[:k]
        # Verify tool messages have a preceding assistant tool_call
        try:
            ids = tok.apply_chat_template(
                prefix,
                tools=tools,
                tokenize=True,
                add_generation_prompt=True,
                thinking=True,
                thinking_effort=effort,
            )
        except Exception:
            continue
        if not isinstance(ids, list):
            ids = list(ids)
        n = len(ids)
        if n < min_tok or n > max_tok:
            continue
        if ids[0] == KIMI_BOS_ID or ids[0] != KIMI_OPEN_ID:
            continue
        if ids[-3:] != EXPECTED_TAIL_3:
            continue
        turn_idx = valid_ks.index(k)
        return (ids, turn_idx)
    return None


def main() -> None:
    t0 = time.time()
    rng = random.Random(2026120704)

    print("[opd-prompts] Loading tokenizer...", flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL_DIR, trust_remote_code=True)

    print("[opd-prompts] Building sealed + KindlingAI reference 13-grams...", flush=True)
    eval_content, kai_content, combined_content, ngram_stats = build_eval_ngram_sets()
    print(f"[opd-prompts] Reference 13-grams ready ({time.time()-t0:.1f}s): {ngram_stats}", flush=True)

    print("[opd-prompts] Building prior split content chunk hashes...", flush=True)
    prior_hashes = build_prior_chunk_hashes()
    print(f"[opd-prompts] Prior chunk hashes ready: {len(prior_hashes):,} ({time.time()-t0:.1f}s)", flush=True)

    streams = build_candidate_streams(rng)
    seen_uids: Set[str] = set()
    seen_user_hashes: Set[bytes] = set()
    seen_prompt_chunks: Set[bytes] = set()

    collected: List[Dict[str, Any]] = []
    bucket_stats: Dict[str, Dict[str, Any]] = {}
    global_idx = 0

    for sub_dom, eval_dom, grp, target_n in BUCKET_TARGETS:
        bt0 = time.time()
        min_tok = 1024 if sub_dom == "longctx" else 128
        max_tok = LONGCTX_MAX_PROMPT_TOK if sub_dom == "longctx" else DEFAULT_MAX_PROMPT_TOK
        rej = Counter()
        got = 0
        mid_cnt = 0
        lens_b: List[int] = []
        max_eval_ov = 0.0
        max_kai_ov = 0.0
        max_comb_ov = 0.0

        for msgs, tools, uid in streams[sub_dom]:
            if got >= target_n:
                break
            if uid in seen_uids:
                rej["uid_dup"] += 1
                continue

            # Deduplicate on first user content text
            first_user = next((m["content"] for m in msgs if m["role"] == "user" and m["content"].strip()), "")
            if not first_user:
                rej["empty_user"] += 1
                continue
            uhash = hashlib.blake2b(first_user[:1024].encode("utf-8", errors="ignore"), digest_size=12).digest()
            if uhash in seen_user_hashes:
                rej["user_dup"] += 1
                continue

            effort = "max" if (global_idx % 2 == 0) else "high"
            want_mid = (got % 10 >= 3)  # ~70% mid-turn when multi-turn available
            res = choose_slice_and_tokenize(tok, msgs, tools, effort, want_mid, min_tok, max_tok, rng)
            if res is None:
                rej["slice_or_len"] += 1
                continue
            ids, turn_idx = res
            arr = np.asarray(ids, dtype=np.int32)

            # Check strict disjointness vs all prior splits and already-accepted Stage 4 OPD prompts
            p_chunks: List[bytes] = []
            if len(arr) >= 320:
                for s in range(256, len(arr) - 64, 256):
                    p_chunks.append(hashlib.blake2b(arr[s : s + 64].tobytes(), digest_size=12).digest())
            p_chunks.append(hashlib.blake2b(arr[-64:].tobytes(), digest_size=12).digest())
            if any((c in prior_hashes or c in seen_prompt_chunks) for c in p_chunks):
                rej["prior_or_int_dup"] += 1
                continue

            # Exact stride-1 content 13-gram screen vs sealed eval + KindlingAI
            hashes = extract_13gram_hashes(arr).tolist()
            n_h = len(hashes)
            eval_ov = sum(1 for h in hashes if h in eval_content) / n_h
            if eval_ov > MAX_OVERLAP:
                rej["eval_13g"] += 1
                continue
            kai_ov = sum(1 for h in hashes if h in kai_content) / n_h
            if kai_ov > MAX_OVERLAP:
                rej["kai_13g"] += 1
                continue
            comb_ov = sum(1 for h in hashes if h in combined_content) / n_h
            if comb_ov > MAX_OVERLAP:
                rej["comb_13g"] += 1
                continue

            seen_uids.add(uid)
            seen_user_hashes.add(uhash)
            seen_prompt_chunks.update(p_chunks)

            max_new = min(DEFAULT_MAX_NEW_TOK, 8192 - len(ids))
            collected.append(
                {
                    "ids": torch.tensor(ids, dtype=torch.int32),
                    "domain": sub_dom,
                    "eval_domain": eval_dom,
                    "domain_group": grp,
                    "max_new_tokens": int(max_new),
                    "thinking_effort": effort,
                    "turn_idx": int(turn_idx),
                    "eval_ov": eval_ov,
                    "kai_ov": kai_ov,
                    "comb_ov": comb_ov,
                }
            )
            got += 1
            global_idx += 1
            if turn_idx > 0:
                mid_cnt += 1
            lens_b.append(len(ids))
            if eval_ov > max_eval_ov:
                max_eval_ov = eval_ov
            if kai_ov > max_kai_ov:
                max_kai_ov = kai_ov
            if comb_ov > max_comb_ov:
                max_comb_ov = comb_ov

        if got < target_n:
            raise RuntimeError(f"Bucket {sub_dom} underfilled: {got} < {target_n} (rej={dict(rej)})")

        bucket_stats[sub_dom] = {
            "eval_domain": eval_dom,
            "domain_group": grp,
            "count": got,
            "midturn_count": mid_cnt,
            "midturn_pct": round(100.0 * mid_cnt / got, 1),
            "len_min": min(lens_b),
            "len_p50": int(np.percentile(lens_b, 50)),
            "len_p90": int(np.percentile(lens_b, 90)),
            "len_max": max(lens_b),
            "len_mean": round(float(np.mean(lens_b)), 1),
            "max_eval_13g": round(max_eval_ov, 6),
            "max_kai_13g": round(max_kai_ov, 6),
            "max_comb_13g": round(max_comb_ov, 6),
            "rejections": dict(rej),
            "elapsed_s": round(time.time() - bt0, 1),
        }
        print(
            f"[opd-prompts] {sub_dom:20s}: {got:4d}/{target_n} | mid={mid_cnt:3d} "
            f"| len p50={bucket_stats[sub_dom]['len_p50']:4d} max={bucket_stats[sub_dom]['len_max']:4d} "
            f"| comb13g_max={max_comb_ov:.5f} | rej={dict(rej)} ({time.time()-bt0:.1f}s)",
            flush=True,
        )

    assert len(collected) == 2560
    rng.shuffle(collected)

    prompts = [c["ids"] for c in collected]
    domains = [c["domain"] for c in collected]
    eval_domains = [c["eval_domain"] for c in collected]
    domain_groups = [c["domain_group"] for c in collected]
    prompt_ids = [f"opd_{i:05d}" for i in range(len(collected))]
    max_new_tokens = [c["max_new_tokens"] for c in collected]
    thinking_efforts = [c["thinking_effort"] for c in collected]
    turn_indices = [c["turn_idx"] for c in collected]

    all_lens = [int(p.shape[0]) for p in prompts]
    eval_ovs = [c["eval_ov"] for c in collected]
    kai_ovs = [c["kai_ov"] for c in collected]
    comb_ovs = [c["comb_ov"] for c in collected]

    starts_bos = sum(1 for p in prompts if int(p[0].item()) == KIMI_BOS_ID)
    starts_open = sum(1 for p in prompts if int(p[0].item()) == KIMI_OPEN_ID)
    ends_think = sum(1 for p in prompts if p[-3:].tolist() == EXPECTED_TAIL_3)
    assert starts_bos == 0
    assert starts_open == len(prompts)
    assert ends_think == len(prompts)
    assert max(all_lens) <= LONGCTX_MAX_PROMPT_TOK
    assert all(l + m <= 8192 for l, m in zip(all_lens, max_new_tokens))
    assert max(eval_ovs) <= MAX_OVERLAP
    assert max(kai_ovs) <= MAX_OVERLAP
    assert max(comb_ovs) <= MAX_OVERLAP

    sampling_config = {
        "temperature": 1.0,
        "top_p": 0.95,
        "eos_token_id": KIMI_EOM_ID,
        "stop_token_ids": [KIMI_EOM_ID, KIMI_EOS_ID],
        "pad_token_id": KIMI_PAD_ID,
        "default_thinking_effort": "max",
        "prompt_thinking_effort_mix": dict(sorted(Counter(thinking_efforts).items())),
        "source": "/mnt/nvme/models/Kimi-K3.1-Pro/{generation_config.json,README.md,tokenization_kimi.py}",
    }

    payload = {
        "schema": "kimi31-stage4-opd-prompts.v1",
        "model": "moonshotai/Kimi-K3.1-Pro",
        "prompts": prompts,
        "domains": domains,
        "eval_domains": eval_domains,
        "domain_groups": domain_groups,
        "prompt_ids": prompt_ids,
        "max_new_tokens": max_new_tokens,
        "thinking_efforts": thinking_efforts,
        "turn_indices": turn_indices,
        "sampling_config": sampling_config,
    }
    tmp_pt = OUT_PT + ".tmp"
    torch.save(payload, tmp_pt)
    os.replace(tmp_pt, OUT_PT)

    sha256 = hashlib.sha256(open(OUT_PT, "rb").read()).hexdigest()
    grp_counts = Counter(domain_groups)
    manifest = {
        "schema": "kimi31-stage4-opd-prompts.v1",
        "model": "moonshotai/Kimi-K3.1-Pro",
        "output_pt": OUT_PT,
        "output_sha256": sha256,
        "output_bytes": os.path.getsize(OUT_PT),
        "num_prompts": len(prompts),
        "total_prompt_tokens": sum(all_lens),
        "max_generated_token_budget": sum(max_new_tokens),
        "prompt_len_stats": {
            "min": min(all_lens),
            "p25": int(np.percentile(all_lens, 25)),
            "p50": int(np.percentile(all_lens, 50)),
            "p75": int(np.percentile(all_lens, 75)),
            "p90": int(np.percentile(all_lens, 90)),
            "p99": int(np.percentile(all_lens, 99)),
            "max": max(all_lens),
            "mean": round(float(np.mean(all_lens)), 1),
        },
        "midturn_prompts_count": sum(1 for t in turn_indices if t > 0),
        "midturn_prompts_pct": round(100.0 * sum(1 for t in turn_indices if t > 0) / len(prompts), 2),
        "starts_with_bos_pct": 0.0,
        "starts_with_xtml_open_pct": 100.0,
        "ends_with_open_think_sep_pct": 100.0,
        "sampling_config": sampling_config,
        "group_counts": dict(sorted(grp_counts.items())),
        "group_pct": {k: round(100.0 * v / len(prompts), 2) for k, v in sorted(grp_counts.items())},
        "eval_domain_counts": dict(sorted(Counter(eval_domains).items())),
        "sub_domain_counts": dict(sorted(Counter(domains).items())),
        "max_13gram_overlap_limit": MAX_OVERLAP,
        "ngram_reference_stats": ngram_stats,
        "audit_eval_content_13gram": {
            "max": max(eval_ovs),
            "p99": float(np.percentile(eval_ovs, 99)),
            "mean": float(np.mean(eval_ovs)),
            "prompts_exceeding_limit": 0,
        },
        "audit_kindlingai_content_13gram": {
            "max": max(kai_ovs),
            "p99": float(np.percentile(kai_ovs, 99)),
            "mean": float(np.mean(kai_ovs)),
            "prompts_exceeding_limit": 0,
        },
        "audit_combined_content_13gram": {
            "max": max(comb_ovs),
            "p99": float(np.percentile(comb_ovs, 99)),
            "mean": float(np.mean(comb_ovs)),
            "prompts_exceeding_limit": 0,
        },
        "per_bucket_stats": bucket_stats,
        "elapsed_s": round(time.time() - t0, 1),
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    with open(OUT_MANIFEST + ".tmp", "w") as f:
        json.dump(manifest, f, indent=2)
    os.replace(OUT_MANIFEST + ".tmp", OUT_MANIFEST)

    print(
        f"[opd-prompts] DONE in {time.time()-t0:.1f}s -> {OUT_PT} "
        f"(sha256={sha256[:16]}..., {len(prompts)} prompts, "
        f"prompt_tok={sum(all_lens):,}, max_gen_budget={sum(max_new_tokens):,})",
        flush=True,
    )


if __name__ == "__main__":
    main()
