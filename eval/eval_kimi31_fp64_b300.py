#!/usr/bin/env python3
"""Official IEEE-754 FP64 sealed evaluator for Kimi-K3.1-Pro E8 sub-2-bit checkpoints.

Evaluates any Contract C encoded E8 checkpoint (`encoded_init/`, `stage2_committed/`) with
optional Stage 1 / Stage 3 dense+scale delta (`--delta-ckpt`) and optional Regime B
`MXFP4-CSF` dense STE (`--mxfp4-dense-ste`) against `/mnt/nvme/kimi31/sealed_teacher_logits/`.

Supports:
  - `--suite canary`: 16 x 8,192 windows + 16 x 2,048 cuts spanning all 11 domains (domain-weighted
    to exact 128-window proportions + p99.9 tail monitoring for Stage 2 block commit gates)
  - `--suite full`: complete 128 x 8,192 windows + 512 x 2,048 cuts (2,097,152 positions over
    all 163,840 vocabulary tokens, exact IEEE-754 FP64, bootstrap 95% CI, median, p90, p99, p99.9,
    Top-1%, and all 11 per-domain KLDs).
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from safetensors.torch import load_file

from kimi31_e8_modules import (
    Kimi31Config,
    Kimi31E8QADModel,
    compute_xtml_assistant_next_token_mask,
    tokenwise_kld_fp64,
)

# Entropy bucket thresholds (nats) for assistant-turn decision-point stratification:
#   low_H : H < 0.2 nats (forced syntax/boilerplate)
#   mid_H : 0.2 <= H < 1.0 nats (moderate branching)
#   high_H: H >= 1.0 nats (decision points: tool choice, logic branch, code edits)
ENTROPY_LOW_MAX_NATS: float = 0.2
ENTROPY_MID_MAX_NATS: float = 1.0
ENTROPY_BUCKET_NAMES: tuple[str, str, str] = ("low_H", "mid_H", "high_H")


def tokenwise_kld_entropy_fp64(
    teacher_logits: torch.Tensor,
    student_logits: torch.Tensor,
    chunk: int = 256,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact IEEE-754 FP64 KL(P_T || Q_S), teacher entropy H(P_T), and Top-1 agreement over full vocab.

    Uses the exact same FP64 `log_softmax` and `p_t` tensors computed for KLD (zero extra forward/softmax cost),
    with a `p_t > 0.0` guard so `-inf` masked logits never produce `0 * -inf = NaN`.
    """
    assert teacher_logits.shape == student_logits.shape
    n = teacher_logits.shape[0]
    klds = torch.empty((n,), dtype=torch.float64, device=student_logits.device)
    entropies = torch.empty((n,), dtype=torch.float64, device=student_logits.device)
    agrees = torch.empty((n,), dtype=torch.bool, device=student_logits.device)
    for st in range(0, n, chunk):
        en = min(st + chunk, n)
        tl = teacher_logits[st:en].to(device=student_logits.device, dtype=torch.float64)
        sl = student_logits[st:en].to(dtype=torch.float64)
        lp_t = F.log_softmax(tl, dim=-1)
        lp_s = F.log_softmax(sl, dim=-1)
        p_t = torch.exp(lp_t)
        zero = torch.zeros_like(p_t)
        klds[st:en] = torch.where(p_t > 0.0, p_t * (lp_t - lp_s), zero).sum(dim=-1).clamp(min=0.0)
        entropies[st:en] = torch.where(p_t > 0.0, -(p_t * lp_t), zero).sum(dim=-1).clamp(min=0.0)
        agrees[st:en] = tl.argmax(dim=-1) == sl.argmax(dim=-1)
    return klds, entropies, agrees


def _empty_entropy_bucket_acc() -> dict[str, list[float]]:
    """Per-bucket accumulator: [n, kld_sum, H_sum, top1_sum]."""
    return {bk: [0.0, 0.0, 0.0, 0.0] for bk in ENTROPY_BUCKET_NAMES}


def _finalize_entropy_buckets(acc: dict[str, list[float]], total_asst_n: int) -> dict[str, dict[str, Any]]:
    """Convert raw bucket sums into KLD, mean_H, nkl=sum(kl)/sum(H), top1_pct, tok_frac, and count."""
    out_b: dict[str, dict[str, Any]] = {}
    denom_tot = float(max(total_asst_n, 1))
    for bk in ENTROPY_BUCKET_NAMES:
        n_f, k_s, h_s, t1_s = acc[bk]
        n_i = int(round(n_f))
        out_b[bk] = {
            "kld": round(k_s / n_f, 6) if n_i > 0 else float("nan"),
            "mean_H": round(h_s / n_f, 6) if n_i > 0 else float("nan"),
            "nkl": round(k_s / h_s, 6) if (n_i > 0 and h_s > 1e-12) else float("nan"),
            "top1_pct": round(100.0 * t1_s / n_f, 2) if n_i > 0 else float("nan"),
            "tok_frac": round(n_f / denom_tot, 4) if total_asst_n > 0 else float("nan"),
            "n": n_i,
        }
    return out_b

# 11-domain full 128-window counts (exact match to brandonmusic/Kimi-K3.1-Pro-Teacher-Logits)
FULL_DOMAIN_COUNTS: dict[str, int] = {
    "agentic": 19,
    "math": 19,
    "chat_if": 18,
    "swe": 12,
    "science": 12,
    "code": 12,
    "multilingual": 12,
    "longctx": 6,
    "safety": 6,
    "pretrain": 6,
    "legal": 6,
}


def select_16_canary_items(all_items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Deterministically pick 16 items covering all 11 domains (3 agentic, 3 swe, 2 math, 1 each of remaining 8)."""
    by_dom: dict[str, list[dict[str, Any]]] = {}
    for it in all_items:
        by_dom.setdefault(it["domain"], []).append(it)
    quotas = [
        ("agentic", 3),
        ("swe", 3),
        ("math", 2),
        ("chat_if", 1),
        ("science", 1),
        ("code", 1),
        ("multilingual", 1),
        ("longctx", 1),
        ("safety", 1),
        ("pretrain", 1),
        ("legal", 1),
    ]
    picked: list[dict[str, Any]] = []
    for dom, q in quotas:
        avail = by_dom.get(dom, [])
        picked.extend(avail[:q])
    if len(picked) < 16:
        seen = {id(x) for x in picked}
        for it in all_items:
            if id(it) not in seen:
                picked.append(it)
                if len(picked) >= 16:
                    break
    return picked[:16]


def summarize_sealed_split(
    records: list[dict[str, Any]],
    tok_klds_list: list[np.ndarray],
    *,
    full_suite: bool,
    bootstrap_iters: int = 2000,
    seed: int = 20261205,
) -> dict[str, Any]:
    """Compute exact FP64 summary metrics (mean, 95% CI, percentiles, Top-1%, all 11 per-domain KLDs)."""
    if not records:
        return {"n_items": 0, "mean_kld": float("nan"), "equal_11_domain_kld": float("nan"), "weighted_kld": float("nan")}

    dom_vals: dict[str, list[float]] = {}
    # Per-domain span sums: [asst_kld, n_asst, prm_kld, n_prm, all_kld, n_all, all_H, asst_H, prm_H, asst_top1, prm_top1]
    dom_span_acc: dict[str, list[float]] = {}
    dom_bkt_acc: dict[str, dict[str, list[float]]] = {}
    tot_all_kld_sum = 0.0
    tot_all_n = 0
    tot_all_H_sum = 0.0
    tot_asst_sum = 0.0
    tot_asst_n = 0
    tot_asst_H_sum = 0.0
    tot_asst_top1 = 0
    tot_prompt_sum = 0.0
    tot_prompt_n = 0
    tot_prompt_H_sum = 0.0
    tot_prompt_top1 = 0
    tot_bkt_acc = _empty_entropy_bucket_acc()
    has_entropy = False
    for r in records:
        d = r["domain"]
        dom_vals.setdefault(d, []).append(float(r["kld"]))
        if "n_asst" in r and "n_prompt" in r:
            na = int(r["n_asst"])
            np_tok = int(r["n_prompt"])
            n_all_r = int(r.get("n_all", na + np_tok))
            as_sum = float(r.get("asst_kld_sum", 0.0))
            pr_sum = float(r.get("prompt_kld_sum", 0.0))
            all_sum = float(r.get("all_kld_sum", as_sum + pr_sum))
            acc = dom_span_acc.setdefault(d, [0.0] * 11)
            acc[0] += as_sum
            acc[1] += float(na)
            acc[2] += pr_sum
            acc[3] += float(np_tok)
            acc[4] += all_sum
            acc[5] += float(n_all_r)
            tot_asst_sum += as_sum
            tot_asst_n += na
            tot_prompt_sum += pr_sum
            tot_prompt_n += np_tok
            tot_all_kld_sum += all_sum
            tot_all_n += n_all_r
            if "all_H_sum" in r:
                has_entropy = True
                ah_all = float(r["all_H_sum"])
                ah_asst = float(r.get("asst_H_sum", 0.0))
                ah_prm = float(r.get("prompt_H_sum", 0.0))
                at1 = float(r.get("asst_top1_sum", 0))
                pt1 = float(r.get("prompt_top1_sum", 0))
                acc[6] += ah_all
                acc[7] += ah_asst
                acc[8] += ah_prm
                acc[9] += at1
                acc[10] += pt1
                tot_all_H_sum += ah_all
                tot_asst_H_sum += ah_asst
                tot_prompt_H_sum += ah_prm
                tot_asst_top1 += int(round(at1))
                tot_prompt_top1 += int(round(pt1))
            if "asst_H_buckets" in r:
                db = dom_bkt_acc.setdefault(d, _empty_entropy_bucket_acc())
                rb = r["asst_H_buckets"]
                for bk in ENTROPY_BUCKET_NAMES:
                    b = rb.get(bk)
                    if b:
                        bn = float(b.get("n", 0))
                        bk_s = float(b.get("kld_sum", 0.0))
                        bh_s = float(b.get("H_sum", 0.0))
                        bt1 = float(b.get("top1_sum", 0))
                        db[bk][0] += bn
                        db[bk][1] += bk_s
                        db[bk][2] += bh_s
                        db[bk][3] += bt1
                        tot_bkt_acc[bk][0] += bn
                        tot_bkt_acc[bk][1] += bk_s
                        tot_bkt_acc[bk][2] += bh_s
                        tot_bkt_acc[bk][3] += bt1
    per_domain = {d: round(float(np.mean(vs)), 6) for d, vs in sorted(dom_vals.items())}
    equal_11_domain_kld = float(np.mean([float(np.mean(vs)) for vs in dom_vals.values()]))

    per_domain_spans: dict[str, dict[str, Any]] = {}
    for d, acc in sorted(dom_span_acc.items()):
        as_sum, na_f, pr_sum, np_f, all_sum, nall_f, h_all_s, h_as_s, h_pr_s, at1_s, pt1_s = acc
        na_i, np_i, nall_i = int(round(na_f)), int(round(np_f)), int(round(nall_f))
        span_d: dict[str, Any] = {
            "all_kld": per_domain[d],
            "asst_kld": round(as_sum / na_f, 6) if na_i > 0 else float("nan"),
            "prompt_kld": round(pr_sum / np_f, 6) if np_i > 0 else float("nan"),
            "asst_frac": round(na_f / max(na_f + np_f, 1.0), 4),
            "n_asst": na_i,
            "n_prompt": np_i,
        }
        if has_entropy:
            span_d["H_all"] = round(h_all_s / nall_f, 6) if nall_i > 0 else float("nan")
            span_d["H_asst"] = round(h_as_s / na_f, 6) if na_i > 0 else float("nan")
            span_d["H_prompt"] = round(h_pr_s / np_f, 6) if np_i > 0 else float("nan")
            span_d["nkl_all"] = round(all_sum / h_all_s, 6) if (nall_i > 0 and h_all_s > 1e-12) else float("nan")
            span_d["nkl_asst"] = round(as_sum / h_as_s, 6) if (na_i > 0 and h_as_s > 1e-12) else float("nan")
            span_d["nkl_prompt"] = round(pr_sum / h_pr_s, 6) if (np_i > 0 and h_pr_s > 1e-12) else float("nan")
            span_d["asst_top1_pct"] = round(100.0 * at1_s / na_f, 2) if na_i > 0 else float("nan")
            span_d["prompt_top1_pct"] = round(100.0 * pt1_s / np_f, 2) if np_i > 0 else float("nan")
            span_d["asst_entropy_buckets"] = _finalize_entropy_buckets(
                dom_bkt_acc.get(d, _empty_entropy_bucket_acc()), na_i
            )
        per_domain_spans[d] = span_d
    asst_kld = float(tot_asst_sum / float(tot_asst_n)) if tot_asst_n > 0 else float("nan")
    prompt_kld = float(tot_prompt_sum / float(tot_prompt_n)) if tot_prompt_n > 0 else float("nan")
    asst_token_frac = float(tot_asst_n) / float(max(tot_asst_n + tot_prompt_n, 1))
    H_all = float(tot_all_H_sum / float(tot_all_n)) if (has_entropy and tot_all_n > 0) else float("nan")
    H_asst = float(tot_asst_H_sum / float(tot_asst_n)) if (has_entropy and tot_asst_n > 0) else float("nan")
    H_prompt = float(tot_prompt_H_sum / float(tot_prompt_n)) if (has_entropy and tot_prompt_n > 0) else float("nan")
    nkl_all = float(tot_all_kld_sum / tot_all_H_sum) if (has_entropy and tot_all_H_sum > 1e-12) else float("nan")
    nkl_asst = float(tot_asst_sum / tot_asst_H_sum) if (has_entropy and tot_asst_H_sum > 1e-12) else float("nan")
    nkl_prompt = float(tot_prompt_sum / tot_prompt_H_sum) if (has_entropy and tot_prompt_H_sum > 1e-12) else float("nan")
    asst_top1_pct = float(100.0 * tot_asst_top1 / float(tot_asst_n)) if (has_entropy and tot_asst_n > 0) else float("nan")
    prompt_top1_pct = float(100.0 * tot_prompt_top1 / float(tot_prompt_n)) if (has_entropy and tot_prompt_n > 0) else float("nan")
    asst_entropy_buckets = _finalize_entropy_buckets(tot_bkt_acc, tot_asst_n) if has_entropy else {}

    item_klds = np.array([float(r["kld"]) for r in records], dtype=np.float64)
    item_top1 = np.array([float(r["top1"]) for r in records], dtype=np.float64)

    # Domain-weighted mean aligned to the canonical 128-window domain proportions (legacy reference only)
    total_w = 0.0
    w_sum = 0.0
    for d, m in per_domain.items():
        w = float(FULL_DOMAIN_COUNTS.get(d, 1))
        w_sum += w * m
        total_w += w
    weighted_kld = w_sum / max(total_w, 1.0)

    # Token-level percentiles (always computed so Stage 2 p99.9 tail regression gate has exact numbers!)
    tok_all = np.concatenate(tok_klds_list, axis=0) if tok_klds_list else item_klds
    med = float(np.median(tok_all))
    p90 = float(np.percentile(tok_all, 90.0))
    p99 = float(np.percentile(tok_all, 99.0))
    p99_9 = float(np.percentile(tok_all, 99.9))

    out: dict[str, Any] = {
        "n_items": len(records),
        "n_positions": int(tok_all.size),
        "mean_kld": float(item_klds.mean()),
        "equal_11_domain_kld": float(equal_11_domain_kld),
        "weighted_kld": float(weighted_kld),
        "median": med,
        "p90": p90,
        "p99": p99,
        "p99_9": p99_9,
        "top1_pct": float(item_top1.mean() * 100.0),
        "agentic_kld": float(per_domain.get("agentic", float("nan"))),
        "swe_kld": float(per_domain.get("swe", float("nan"))),
        "longctx_kld": float(per_domain.get("longctx", float("nan"))),
        "per_domain": per_domain,
        # Strictly additive XTML assistant-span vs prompt-span FP64 diagnostics
        "asst_kld": asst_kld,
        "prompt_kld": prompt_kld,
        "asst_token_frac": round(asst_token_frac, 4),
        "n_asst_positions": int(tot_asst_n),
        "n_prompt_positions": int(tot_prompt_n),
        "agentic_asst_kld": float(per_domain_spans.get("agentic", {}).get("asst_kld", float("nan"))),
        "agentic_prompt_kld": float(per_domain_spans.get("agentic", {}).get("prompt_kld", float("nan"))),
        "swe_asst_kld": float(per_domain_spans.get("swe", {}).get("asst_kld", float("nan"))),
        "swe_prompt_kld": float(per_domain_spans.get("swe", {}).get("prompt_kld", float("nan"))),
        "per_domain_spans": per_domain_spans,
        # Strictly additive Teacher-Entropy & Decision-Point Stratification (exact FP64)
        "H_all": H_all,
        "H_asst": H_asst,
        "H_prompt": H_prompt,
        "nkl_all": nkl_all,
        "nkl_asst": nkl_asst,
        "nkl_prompt": nkl_prompt,
        "asst_top1_pct": asst_top1_pct,
        "prompt_top1_pct": prompt_top1_pct,
        "asst_entropy_buckets": asst_entropy_buckets,
        "asst_high_H_kld": float(asst_entropy_buckets.get("high_H", {}).get("kld", float("nan"))),
        "asst_high_H_top1_pct": float(asst_entropy_buckets.get("high_H", {}).get("top1_pct", float("nan"))),
        "asst_high_H_frac": float(asst_entropy_buckets.get("high_H", {}).get("tok_frac", float("nan"))),
        "agentic_asst_nkl": float(per_domain_spans.get("agentic", {}).get("nkl_asst", float("nan"))),
        "agentic_asst_high_H_kld": float(
            per_domain_spans.get("agentic", {}).get("asst_entropy_buckets", {}).get("high_H", {}).get("kld", float("nan"))
        ),
        "agentic_asst_high_H_top1_pct": float(
            per_domain_spans.get("agentic", {}).get("asst_entropy_buckets", {}).get("high_H", {}).get("top1_pct", float("nan"))
        ),
        "swe_asst_nkl": float(per_domain_spans.get("swe", {}).get("nkl_asst", float("nan"))),
        "swe_asst_high_H_kld": float(
            per_domain_spans.get("swe", {}).get("asst_entropy_buckets", {}).get("high_H", {}).get("kld", float("nan"))
        ),
        "swe_asst_high_H_top1_pct": float(
            per_domain_spans.get("swe", {}).get("asst_entropy_buckets", {}).get("high_H", {}).get("top1_pct", float("nan"))
        ),
    }
    anchor_doms = [d for d in per_domain if d not in ("agentic", "swe")]
    if anchor_doms:
        aw_num = sum(FULL_DOMAIN_COUNTS.get(d, 1) * per_domain[d] for d in anchor_doms)
        aw_den = sum(FULL_DOMAIN_COUNTS.get(d, 1) for d in anchor_doms)
        out["anchor9_kld"] = float(aw_num / max(aw_den, 1))

    if full_suite and len(item_klds) > 1:
        rng = np.random.default_rng(seed)
        idx = rng.integers(0, len(item_klds), size=(bootstrap_iters, len(item_klds)))
        boots = item_klds[idx].mean(axis=1)
        out["ci95"] = [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]
    return out


def _extract_manifest_items(manifest: Any) -> list[dict[str, Any]]:
    if isinstance(manifest, list):
        return manifest
    if isinstance(manifest, dict):
        for key in ("files", "windows", "cuts", "items"):
            if key in manifest and isinstance(manifest[key], list):
                return manifest[key]
    raise KeyError(f"Unrecognized sealed manifest keys: {list(manifest.keys()) if isinstance(manifest, dict) else type(manifest)}")


def _window_index_of(item: dict[str, Any], fallback: int) -> int:
    if item.get("window") is not None:
        return int(item["window"])
    if item.get("idx") is not None:
        return int(item["idx"])
    item_id = str(item.get("id", ""))
    if "-" in item_id and item_id.rsplit("-", 1)[-1].isdigit():
        return int(item_id.rsplit("-", 1)[-1])
    return fallback


@torch.no_grad()
def run_sealed_eval_kimi31(
    model: Kimi31E8QADModel,
    sealed_dir: Path,
    *,
    device: torch.device,
    tp_rank: int = 0,
    tp_size: int = 1,
    tp_group=None,
    full_suite: bool = False,
    include_2k: bool = True,
    max_items_override: int = 0,
    resume_cache_dir: Optional[Path] = None,
) -> dict[str, Any]:
    """Run exact IEEE-754 FP64 sealed evaluation on TP=8/EP=8 Kimi-K3.1-Pro model.

    Strictly disables TF32 and uses highest FP32 matmul precision on lm_head + FP64 KLD.
    """
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32 if torch.cuda.is_available() else False
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    t0 = time.perf_counter()

    wins_manifest = json.loads((sealed_dir / "windows-8192.json").read_text())
    wins_all = _extract_manifest_items(wins_manifest)
    cuts_all: list[dict[str, Any]] = []
    cuts_path = sealed_dir / "cuts-2048.json"
    if include_2k and cuts_path.is_file():
        cuts_manifest = json.loads(cuts_path.read_text())
        cuts_all = _extract_manifest_items(cuts_manifest)

    if full_suite:
        wins_sel = wins_all
        cuts_sel = cuts_all
    else:
        wins_sel = select_16_canary_items(wins_all)
        if cuts_all:
            c_by_win: dict[int, list[dict[str, Any]]] = {}
            for ci, c in enumerate(cuts_all):
                wkey = int(c["window"]) if c.get("window") is not None else (int(c.get("cut", ci)) // 4)
                c_by_win.setdefault(wkey, []).append(c)
            cuts_sel = []
            for k, w in enumerate(wins_sel):
                widx = _window_index_of(w, k)
                cands = c_by_win.get(widx, [])
                if cands:
                    cuts_sel.append(cands[k % len(cands)])
            if not cuts_sel:
                cuts_sel = select_16_canary_items(cuts_all)
        else:
            cuts_sel = []

    if max_items_override > 0:
        wins_sel = wins_sel[:max_items_override]
        cuts_sel = cuts_sel[:max_items_override]

    if resume_cache_dir is not None and tp_rank == 0:
        resume_cache_dir.mkdir(parents=True, exist_ok=True)

    def _score_split(items: list[dict[str, Any]], subdir: str) -> tuple[list[dict[str, Any]], list[np.ndarray]]:
        recs: list[dict[str, Any]] = []
        toks_list: list[np.ndarray] = []
        t_sp = time.perf_counter()
        n_resumed = 0
        for ii, it in enumerate(items):
            cache_f = (resume_cache_dir / f"{subdir}_{ii:04d}.pt") if resume_cache_dir is not None else None
            hit_t = torch.tensor(
                [1 if (tp_rank == 0 and cache_f is not None and cache_f.is_file()) else 0],
                dtype=torch.int32,
                device=device,
            )
            if tp_group is not None and tp_size > 1:
                dist.broadcast(hit_t, src=0, group=tp_group)
            if int(hit_t.item()) == 1:
                if tp_rank == 0 and cache_f is not None:
                    cached = torch.load(cache_f, map_location="cpu", weights_only=False)
                    recs.append(cached["rec"])
                    toks_list.append(cached["toks"])
                    n_resumed += 1
                    if (ii + 1) % 64 == 0 or (ii + 1) == len(items):
                        print(f"  [EVAL {subdir}] {ii+1:3d}/{len(items):3d} | resumed {n_resumed} cached items", flush=True)
                continue

            fpath = sealed_dir / subdir / it["file"]
            if tp_rank == 0:
                ref = load_file(str(fpath))
                ids = ref["input_ids"].to(device=device, dtype=torch.int32).unsqueeze(0)
                seqlen_t = torch.tensor([ids.shape[1]], dtype=torch.int64, device=device)
            else:
                ref = None
                seqlen_t = torch.zeros((1,), dtype=torch.int64, device=device)
            if tp_group is not None and tp_size > 1:
                dist.broadcast(seqlen_t, src=0, group=tp_group)
                seqlen = int(seqlen_t.item())
                if tp_rank != 0:
                    ids = torch.empty((1, seqlen), dtype=torch.int32, device=device)
                dist.broadcast(ids, src=0, group=tp_group)
            lg = model.forward_full_logits_fp32(ids)
            if tp_rank == 0:
                assert ref is not None
                k_f64, h_f64, ag = tokenwise_kld_entropy_fp64(ref["logits"][:-1], lg[0, :-1], chunk=256)
                k_np64 = k_f64.cpu().numpy()
                h_np64 = h_f64.cpu().numpy()
                ag_np = ag.cpu().numpy()
                asst_m = compute_xtml_assistant_next_token_mask(ref["input_ids"].unsqueeze(0))[0].numpy()
                prm_m = ~asst_m
                n_all = int(asst_m.size)
                n_asst = int(asst_m.sum())
                n_prompt = int(n_all - n_asst)
                all_sum = float(k_np64.sum())
                asst_sum = float(k_np64[asst_m].sum()) if n_asst > 0 else 0.0
                prompt_sum = float(k_np64[prm_m].sum()) if n_prompt > 0 else 0.0
                all_H_sum = float(h_np64.sum())
                asst_H_sum = float(h_np64[asst_m].sum()) if n_asst > 0 else 0.0
                prompt_H_sum = float(h_np64[prm_m].sum()) if n_prompt > 0 else 0.0
                asst_top1_sum = int(ag_np[asst_m].sum()) if n_asst > 0 else 0
                prompt_top1_sum = int(ag_np[prm_m].sum()) if n_prompt > 0 else 0

                asst_bkt: dict[str, dict[str, Any]] = {}
                if n_asst > 0:
                    k_a = k_np64[asst_m]
                    h_a = h_np64[asst_m]
                    ag_a = ag_np[asst_m]
                    masks_b = (
                        ("low_H", h_a < ENTROPY_LOW_MAX_NATS),
                        ("mid_H", (h_a >= ENTROPY_LOW_MAX_NATS) & (h_a < ENTROPY_MID_MAX_NATS)),
                        ("high_H", h_a >= ENTROPY_MID_MAX_NATS),
                    )
                    for bk, bm in masks_b:
                        bn = int(bm.sum())
                        asst_bkt[bk] = {
                            "n": bn,
                            "kld_sum": float(k_a[bm].sum()) if bn > 0 else 0.0,
                            "H_sum": float(h_a[bm].sum()) if bn > 0 else 0.0,
                            "top1_sum": int(ag_a[bm].sum()) if bn > 0 else 0,
                        }
                else:
                    for bk in ENTROPY_BUCKET_NAMES:
                        asst_bkt[bk] = {"n": 0, "kld_sum": 0.0, "H_sum": 0.0, "top1_sum": 0}

                rec = {
                    "id": it.get("idx", it.get("cut", it["file"])),
                    "domain": it["domain"],
                    "kld": float(k_np64.mean()),
                    "top1": float(ag_np.mean()),
                    "n_all": n_all,
                    "n_asst": n_asst,
                    "n_prompt": n_prompt,
                    "all_kld_sum": all_sum,
                    "asst_kld_sum": asst_sum,
                    "prompt_kld_sum": prompt_sum,
                    "all_H_sum": all_H_sum,
                    "asst_H_sum": asst_H_sum,
                    "prompt_H_sum": prompt_H_sum,
                    "asst_top1_sum": asst_top1_sum,
                    "prompt_top1_sum": prompt_top1_sum,
                    "asst_H_buckets": asst_bkt,
                }
                toks_f32 = k_np64.astype(np.float32)
                recs.append(rec)
                toks_list.append(toks_f32)
                if cache_f is not None:
                    tmp_c = cache_f.with_suffix(".pt.tmp")
                    torch.save({"rec": rec, "toks": toks_f32}, tmp_c)
                    os.replace(tmp_c, cache_f)
                del ref
                if (ii + 1) % 8 == 0 or (ii + 1) == len(items):
                    tot_a_n = sum(r["n_asst"] for r in recs)
                    tot_p_n = sum(r["n_prompt"] for r in recs)
                    tot_a_k = sum(r["asst_kld_sum"] for r in recs)
                    tot_a_h = sum(r["asst_H_sum"] for r in recs)
                    a_mean = tot_a_k / max(tot_a_n, 1) if tot_a_n > 0 else float("nan")
                    p_mean = sum(r["prompt_kld_sum"] for r in recs) / max(tot_p_n, 1) if tot_p_n > 0 else float("nan")
                    a_nkl = tot_a_k / tot_a_h if tot_a_h > 1e-12 else float("nan")
                    hi_n = sum(r["asst_H_buckets"]["high_H"]["n"] for r in recs)
                    hi_k = sum(r["asst_H_buckets"]["high_H"]["kld_sum"] for r in recs) / max(hi_n, 1) if hi_n > 0 else float("nan")
                    hi_t1 = 100.0 * sum(r["asst_H_buckets"]["high_H"]["top1_sum"] for r in recs) / max(hi_n, 1) if hi_n > 0 else float("nan")
                    print(
                        f"  [EVAL {subdir}] {ii+1:3d}/{len(items):3d} | "
                        f"running_mean={np.mean([r['kld'] for r in recs]):.6f} "
                        f"asst={a_mean:.4f} (nkl={a_nkl:.3f} hiH={hi_k:.3f}/{hi_t1:.1f}%) prompt={p_mean:.4f} "
                        f"top1={np.mean([r['top1'] for r in recs])*100:.2f}% ({time.perf_counter()-t_sp:.1f}s)",
                        flush=True,
                    )
            del lg
        return recs, toks_list

    recs_8k, toks_8k = _score_split(wins_sel, "windows-8192")
    recs_2k, toks_2k = _score_split(cuts_sel, "cuts-2048") if cuts_sel else ([], [])

    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32
    dt = time.perf_counter() - t0

    if tp_rank != 0:
        return {}

    s8 = summarize_sealed_split(recs_8k, toks_8k, full_suite=full_suite)
    res: dict[str, Any] = {
        "eval_type": "full_128x8k_512x2k" if full_suite else "canary_16x8k_16x2k",
        "eval_sec": round(dt, 1),
    }
    if full_suite:
        res["windows_8192"] = s8
        if recs_2k:
            res["cuts_2048"] = summarize_sealed_split(recs_2k, toks_2k, full_suite=True)
    else:
        res["canary_8k"] = s8
        if recs_2k:
            s2 = summarize_sealed_split(recs_2k, toks_2k, full_suite=False)
            res["canary_2k"] = s2
            res["composite_score"] = 0.6 * s8["weighted_kld"] + 0.4 * s2["weighted_kld"]
        else:
            res["composite_score"] = s8["weighted_kld"]
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description="Official IEEE-754 FP64 sealed evaluator for Kimi-K3.1-Pro E8")
    ap.add_argument("--model-dir", type=str, default="/mnt/nvme/models/Kimi-K3.1-Pro")
    ap.add_argument("--encoded-dir", type=str, required=True, help="Contract C layer-{001..092}.safetensors dir")
    ap.add_argument("--delta-ckpt", type=str, default="", help="Optional Stage 1 / Stage 3 delta ckpt dir")
    ap.add_argument("--sealed-dir", type=str, default="/mnt/nvme/kimi31/sealed_teacher_logits")
    ap.add_argument("--suite", choices=["canary", "full"], default="full")
    ap.add_argument("--mxfp4-dense-ste", action="store_true", help="Evaluate with Stage 3 Regime B MXFP4-CSF dense STE")
    ap.add_argument("--no-sglang-kda", action="store_true", help="Force differentiable PyTorch chunk-64 KDA")
    ap.add_argument("--out-json", type=str, required=True)
    ap.add_argument("--max-items", type=int, default=0, help="Optional item cap for smoke tests")
    ap.add_argument("--resume-cache-dir", type=str, default="", help="Optional per-item atomic resume cache dir")
    args = ap.parse_args()

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))

    if world_size > 1:
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        dist.init_process_group(backend=backend)
        tp_group = dist.group.WORLD
    else:
        tp_group = None

    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
    else:
        device = torch.device("cpu")

    cfg = Kimi31Config.from_model_dir(Path(args.model_dir))
    model = Kimi31E8QADModel(
        cfg,
        tp_group=tp_group,
        tp_rank=rank,
        tp_size=world_size,
        use_sglang_kda_eval=not args.no_sglang_kda,
    ).to(device)

    t_load = time.perf_counter()
    model.load_base_non_routed_weights(Path(args.model_dir), device, absorb_hadamard_on_load=True)
    model.load_encoded_e8_dir(Path(args.encoded_dir), device)
    if args.delta_ckpt:
        model.load_delta_checkpoint(Path(args.delta_ckpt), device)
    if args.mxfp4_dense_ste:
        model.set_mxfp4_dense_ste(True)
    model.eval()

    if rank == 0:
        print(
            f"[EVAL-INIT] Loaded Kimi-K3.1-Pro E8 (encoded={args.encoded_dir}, delta={args.delta_ckpt or 'none'}, "
            f"mxfp4_dense_ste={args.mxfp4_dense_ste}, world={world_size}) in {time.perf_counter() - t_load:.1f}s",
            flush=True,
        )

    res = run_sealed_eval_kimi31(
        model,
        Path(args.sealed_dir),
        device=device,
        tp_rank=rank,
        tp_size=world_size,
        tp_group=tp_group,
        full_suite=(args.suite == "full"),
        include_2k=True,
        max_items_override=args.max_items,
        resume_cache_dir=Path(args.resume_cache_dir) if args.resume_cache_dir else None,
    )

    if rank == 0:
        res["encoded_dir"] = args.encoded_dir
        res["delta_ckpt"] = args.delta_ckpt
        res["mxfp4_dense_ste"] = bool(args.mxfp4_dense_ste)
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        tmp_p = out_p.with_suffix(".json.tmp")
        tmp_p.write_text(json.dumps(res, indent=2) + "\n")
        os.chmod(tmp_p, 0o644)
        os.replace(tmp_p, out_p)
        print(json.dumps(res, indent=2), flush=True)

    if world_size > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
