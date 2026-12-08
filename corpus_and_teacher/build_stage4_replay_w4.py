#!/usr/bin/env python3
"""Build disjoint equal-11 Stage 4 Wave-4 replay corpus (750 x 8192 = 6,144,000 tokens).

Selects strictly unused 8K rows from /mnt/nvme/kimi31/corpus/kimi31_stage2_wave3_nv.pt
(excluding every index used in Stage 3 /mnt/nvme/kimi31/teacher_shards_stage3/manifest.json),
enforces <= 0.5% stride-1 content 13-gram decontamination against eval_windows_128x8192.pt,
eval_cuts_512x2048.pt, and kindlingai_heldout_41x2k.pt (separately and combined), and
verifies zero exact or interior-window hash collision against all prior splits.
"""
import hashlib
import json
import os
import random
import time
from collections import Counter
from typing import Dict, List, Set, Tuple

import numpy as np
import torch

CORPUS_DIR = "/mnt/nvme/kimi31/corpus"
STAGE3_MANIFEST = "/mnt/nvme/kimi31/teacher_shards_stage3/manifest.json"
OUT_PT = os.path.join(CORPUS_DIR, "kimi31_stage4_replay_w4.pt")
OUT_MANIFEST = os.path.join(CORPUS_DIR, "kimi31_stage4_replay_w4_manifest.json")

KIMI_BOS_ID = 163584
KIMI_OPEN_ID = 163587
NGRAM_N = 13
MAX_OVERLAP = 0.005

SUB_TO_EVAL_DOMAIN = {
    "nv_agentic_v4_tool": "agentic",
    "nv_agentic_v4_know": "agentic",
    "nv_terminal": "agentic",
    "nv_agentic_v1": "agentic",
    "nv_swe_v3": "swe",
    "nv_open_swe": "swe",
    "nv_swe_zero": "swe",
    "chat_if": "chat_if",
    "code_py": "code",
    "code_cpp": "code",
    "legal": "legal",
    "longctx": "longctx",
    "math": "math",
    "multilingual_cs": "multilingual",
    "multilingual_ja": "multilingual",
    "pretrain": "pretrain",
    "safety": "safety",
    "science": "science",
}

EVAL_DOMAINS_11 = [
    "agentic",
    "chat_if",
    "code",
    "legal",
    "longctx",
    "math",
    "multilingual",
    "pretrain",
    "safety",
    "science",
    "swe",
]

# Equal-11 targets summing to 750 sequences (9 * 68 + 2 * 69 = 750 -> 6,144,000 tok)
DOMAIN_TARGETS = {d: (69 if d in ("agentic", "swe") else 68) for d in EVAL_DOMAINS_11}


def extract_13gram_hashes(arr: np.ndarray) -> np.ndarray:
    """Exact stride-1 64-bit polynomial rolling hashes for 13-grams (numpy vectorized)."""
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
    """Build sealed eval + KindlingAI content 13-gram sets (df_combined < 5 excludes shared XTML headers)."""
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


def row_fingerprints(row_i32: np.ndarray) -> List[str]:
    """Compute exact full + interior/tail 256-token fingerprints (skipping 0:256 shared system headers)."""
    fps = [hashlib.sha256(row_i32.tobytes()).hexdigest()[:24]]
    n = row_i32.shape[0]
    if n >= 1024:
        for s in (n // 3, (2 * n) // 3 - 128, n - 256):
            fps.append(hashlib.sha256(row_i32[s : s + 256].tobytes()).hexdigest()[:24])
    return fps


def collect_prior_fingerprints(used_s3_long: Set[int], used_s3_short: Set[int]) -> Set[str]:
    fps: Set[str] = set()
    prior_files = [
        "eval_windows_128x8192.pt",
        "eval_cuts_512x2048.pt",
        "kindlingai_heldout_41x2k.pt",
        "kimi31_cal_8k.pt",
        "kimi31_dev_canary_8k.pt",
        "kimi31_qad_wave1_8k.pt",
        "kimi31_qad_wave2_8k.pt",
        "kimi31_stage2_wave2_nv.pt",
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
            for row in t.to(torch.int32).numpy():
                fps.update(row_fingerprints(row))

    w3 = torch.load(os.path.join(CORPUS_DIR, "kimi31_stage2_wave3_nv.pt"), map_location="cpu", weights_only=False)
    w3_long = w3["long_ids"].to(torch.int32).numpy()
    for i in used_s3_long:
        fps.update(row_fingerprints(w3_long[i]))
    w3_short = w3["short_ids"].to(torch.int32).numpy()
    for i in used_s3_short:
        fps.update(row_fingerprints(w3_short[i]))
    return fps


def stratified_pick_subdomains(
    candidates_by_sub: Dict[str, List[int]], target_n: int
) -> List[int]:
    """Largest-remainder proportional stratified selection across sub-domains."""
    total = sum(len(v) for v in candidates_by_sub.values())
    if total < target_n:
        raise RuntimeError(f"Insufficient candidates: {total} < {target_n}")
    quotas: Dict[str, int] = {}
    rems: List[Tuple[float, str]] = []
    for sub in sorted(candidates_by_sub.keys()):
        exact = target_n * len(candidates_by_sub[sub]) / total
        q = int(exact)
        quotas[sub] = q
        rems.append((exact - q, sub))
    rem_need = target_n - sum(quotas.values())
    rems.sort(key=lambda x: (-x[0], x[1]))
    for _, sub in rems[:rem_need]:
        quotas[sub] += 1
    picked: List[int] = []
    for sub in sorted(candidates_by_sub.keys()):
        idxs = candidates_by_sub[sub]
        q = quotas[sub]
        if q <= 0:
            continue
        step = len(idxs) / q
        picked.extend(idxs[int(k * step)] for k in range(q))
    return picked


def main() -> None:
    t0 = time.time()
    print("[replay-w4] Loading Stage 3 manifest and Wave 3 pool...", flush=True)
    m3 = json.load(open(STAGE3_MANIFEST))
    used_s3_long = {int(s["id"].split("_")[1]) for s in m3["shards"] if s["id"].startswith("long_")}
    used_s3_short = {int(s["id"].split("_")[1]) for s in m3["shards"] if s["id"].startswith("short_")}
    print(f"[replay-w4] Excluding Stage 3 used rows: {len(used_s3_long)} long, {len(used_s3_short)} short", flush=True)

    eval_content, kai_content, combined_content, ngram_stats = build_eval_ngram_sets()
    print(f"[replay-w4] Reference 13-grams built in {time.time()-t0:.1f}s: {ngram_stats}", flush=True)

    prior_fps = collect_prior_fingerprints(used_s3_long, used_s3_short)
    print(f"[replay-w4] Prior fingerprints collected: {len(prior_fps):,} ({time.time()-t0:.1f}s)", flush=True)

    w3 = torch.load(os.path.join(CORPUS_DIR, "kimi31_stage2_wave3_nv.pt"), map_location="cpu", weights_only=False)
    long_ids = w3["long_ids"].to(torch.int32).numpy()
    long_domains = [str(d) for d in w3["long_domains"]]
    long_groups = [str(g) for g in w3["long_groups"]]

    clean_by_eval_sub: Dict[str, Dict[str, List[int]]] = {d: {} for d in EVAL_DOMAINS_11}
    rej_dup = 0
    rej_eval_13g = 0
    rej_kai_13g = 0
    rej_comb_13g = 0
    rej_bos = 0
    ov_eval_map: Dict[int, float] = {}
    ov_kai_map: Dict[int, float] = {}
    ov_comb_map: Dict[int, float] = {}

    for i in range(long_ids.shape[0]):
        if i in used_s3_long:
            continue
        row = long_ids[i]
        if int(row[0]) == KIMI_BOS_ID:
            rej_bos += 1
            continue
        fps = row_fingerprints(row)
        if any(fp in prior_fps for fp in fps):
            rej_dup += 1
            continue
        hashes = extract_13gram_hashes(row).tolist()
        n_h = len(hashes)
        eval_ov = sum(1 for h in hashes if h in eval_content) / n_h
        if eval_ov > MAX_OVERLAP:
            rej_eval_13g += 1
            continue
        kai_ov = sum(1 for h in hashes if h in kai_content) / n_h
        if kai_ov > MAX_OVERLAP:
            rej_kai_13g += 1
            continue
        comb_ov = sum(1 for h in hashes if h in combined_content) / n_h
        if comb_ov > MAX_OVERLAP:
            rej_comb_13g += 1
            continue
        sub = long_domains[i]
        edom = SUB_TO_EVAL_DOMAIN[sub]
        clean_by_eval_sub[edom].setdefault(sub, []).append(i)
        ov_eval_map[i] = eval_ov
        ov_kai_map[i] = kai_ov
        ov_comb_map[i] = comb_ov

    print(
        f"[replay-w4] Unused 8K screening complete ({time.time()-t0:.1f}s): "
        f"rej_bos={rej_bos}, rej_dup={rej_dup}, rej_eval_13g={rej_eval_13g}, "
        f"rej_kai_13g={rej_kai_13g}, rej_comb_13g={rej_comb_13g}",
        flush=True,
    )
    for edom in EVAL_DOMAINS_11:
        avail = sum(len(v) for v in clean_by_eval_sub[edom].values())
        print(f"  {edom:14s}: available={avail:4d}, target={DOMAIN_TARGETS[edom]}", flush=True)

    selected_indices: List[int] = []
    for edom in EVAL_DOMAINS_11:
        picked = stratified_pick_subdomains(clean_by_eval_sub[edom], DOMAIN_TARGETS[edom])
        selected_indices.extend(picked)

    assert len(selected_indices) == 750
    assert len(set(selected_indices)) == 750
    assert not (set(selected_indices) & used_s3_long)

    rng = random.Random(20261207)
    rng.shuffle(selected_indices)

    out_ids = torch.from_numpy(long_ids[selected_indices].copy()).to(torch.int32)
    out_domains = [long_domains[i] for i in selected_indices]
    out_eval_domains = [SUB_TO_EVAL_DOMAIN[long_domains[i]] for i in selected_indices]
    out_groups = [long_groups[i] for i in selected_indices]

    seen_internal: Set[str] = set()
    dup_internal = 0
    for row in out_ids.numpy():
        fp = hashlib.sha256(row.tobytes()).hexdigest()
        if fp in seen_internal:
            dup_internal += 1
        seen_internal.add(fp)
    assert dup_internal == 0

    eval_ovs = [ov_eval_map[i] for i in selected_indices]
    kai_ovs = [ov_kai_map[i] for i in selected_indices]
    comb_ovs = [ov_comb_map[i] for i in selected_indices]
    starts_bos = int((out_ids[:, 0] == KIMI_BOS_ID).sum().item())
    starts_xtml = int((out_ids[:, 0] == KIMI_OPEN_ID).sum().item())
    assert starts_bos == 0
    assert max(eval_ovs) <= MAX_OVERLAP
    assert max(kai_ovs) <= MAX_OVERLAP
    assert max(comb_ovs) <= MAX_OVERLAP

    payload = {
        "schema": "kimi31-stage4-replay-w4.v1",
        "model": "moonshotai/Kimi-K3.1-Pro",
        "long_ids": out_ids,
        "long_domains": out_domains,
        "long_eval_domains": out_eval_domains,
        "long_groups": out_groups,
        "source_corpus": "/mnt/nvme/kimi31/corpus/kimi31_stage2_wave3_nv.pt",
        "source_wave3_long_indices": selected_indices,
    }
    tmp_pt = OUT_PT + ".tmp"
    torch.save(payload, tmp_pt)
    os.replace(tmp_pt, OUT_PT)

    sha256 = hashlib.sha256(open(OUT_PT, "rb").read()).hexdigest()
    manifest = {
        "schema": "kimi31-stage4-replay-w4.v1",
        "model": "moonshotai/Kimi-K3.1-Pro",
        "output_pt": OUT_PT,
        "output_sha256": sha256,
        "output_bytes": os.path.getsize(OUT_PT),
        "num_sequences": int(out_ids.shape[0]),
        "seq_len": int(out_ids.shape[1]),
        "total_tokens": int(out_ids.numel()),
        "source_corpus": "/mnt/nvme/kimi31/corpus/kimi31_stage2_wave3_nv.pt",
        "excluded_stage3_long_count": len(used_s3_long),
        "excluded_stage3_short_count": len(used_s3_short),
        "overlap_with_stage3_indices": 0,
        "dup_vs_all_prior_splits": 0,
        "dup_internal": dup_internal,
        "starts_with_bos_pct": round(100.0 * starts_bos / len(selected_indices), 4),
        "starts_with_xtml_open_pct": round(100.0 * starts_xtml / len(selected_indices), 2),
        "max_13gram_overlap_limit": MAX_OVERLAP,
        "ngram_reference_stats": ngram_stats,
        "candidate_rejections": {
            "bos": rej_bos,
            "prior_dup": rej_dup,
            "eval_13gram_gt_0p5pct": rej_eval_13g,
            "kindlingai_13gram_gt_0p5pct": rej_kai_13g,
            "combined_13gram_gt_0p5pct": rej_comb_13g,
        },
        "audit_eval_content_13gram": {
            "max": max(eval_ovs),
            "p99": float(np.percentile(eval_ovs, 99)),
            "mean": float(np.mean(eval_ovs)),
            "windows_exceeding_limit": sum(1 for x in eval_ovs if x > MAX_OVERLAP),
        },
        "audit_kindlingai_content_13gram": {
            "max": max(kai_ovs),
            "p99": float(np.percentile(kai_ovs, 99)),
            "mean": float(np.mean(kai_ovs)),
            "windows_exceeding_limit": sum(1 for x in kai_ovs if x > MAX_OVERLAP),
        },
        "audit_combined_content_13gram": {
            "max": max(comb_ovs),
            "p99": float(np.percentile(comb_ovs, 99)),
            "mean": float(np.mean(comb_ovs)),
            "windows_exceeding_limit": sum(1 for x in comb_ovs if x > MAX_OVERLAP),
        },
        "eval_domain_counts": dict(sorted(Counter(out_eval_domains).items())),
        "sub_domain_counts": dict(sorted(Counter(out_domains).items())),
        "group_counts": dict(sorted(Counter(out_groups).items())),
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    with open(OUT_MANIFEST + ".tmp", "w") as f:
        json.dump(manifest, f, indent=2)
    os.replace(OUT_MANIFEST + ".tmp", OUT_MANIFEST)

    print(f"[replay-w4] DONE in {time.time()-t0:.1f}s -> {OUT_PT} (sha256={sha256[:16]}...)", flush=True)
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
