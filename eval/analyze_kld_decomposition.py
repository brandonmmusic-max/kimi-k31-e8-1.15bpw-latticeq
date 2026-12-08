#!/usr/bin/env python3
"""Reproduce the exact KLD mass, role-span, and entropy-bucket tables from saved FP64 eval receipts."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
KLD_DIR = ROOT / "results" / "kld"


def summarize_split(name: str, split: dict) -> None:
    n_pos = int(split["n_positions"])
    mean_kld = float(split["mean_kld"])
    eq11 = float(split["equal_11_domain_kld"])
    top1 = float(split["top1_pct"])

    n_asst = int(split["n_asst_positions"])
    n_prm = int(split["n_prompt_positions"])
    asst_kl_mass = float(split["asst_kld"]) * n_asst
    prm_kl_mass = float(split["prompt_kld"]) * n_prm
    tot_mass = asst_kl_mass + prm_kl_mass

    spans = split.get("per_domain_spans", {})
    asst_domains = [float(v["asst_kld"]) for v in spans.values() if int(v.get("n_asst", 0)) > 0]
    eq9_asst = sum(asst_domains) / len(asst_domains) if asst_domains else float("nan")
    asst_top1s = [float(v["asst_top1_pct"]) for v in spans.values() if int(v.get("n_asst", 0)) > 0]
    eq9_asst_top1 = sum(asst_top1s) / len(asst_top1s) if asst_top1s else float("nan")

    print(f"\n=== {name} ({n_pos:,} positions) ===")
    print(f"  Equal-11 Mean KLD : {eq11:.6f} nats")
    print(f"  Raw Mean KLD      : {mean_kld:.6f} nats (Top-1 {top1:.2f}%, H={split['H_all']:.4f}, nKL={split['nkl_all']:.4f})")
    print(f"  Median / p90 / p99 / p99.9 : {split['median']:.4f} / {split['p90']:.4f} / {split['p99']:.4f} / {split['p99_9']:.4f}")
    print(
        f"  Assistant span    : {n_asst:,} tok ({100.0 * n_asst / n_pos:.2f}%), "
        f"weighted KLD={split['asst_kld']:.6f}, Equal-9 KLD={eq9_asst:.6f}, "
        f"Top-1={split['asst_top1_pct']:.2f}% (Eq-9 {eq9_asst_top1:.2f}%), "
        f"H={split['H_asst']:.4f}, nKL={split['nkl_asst']:.4f}, "
        f"KL mass share={100.0 * asst_kl_mass / tot_mass:.2f}%"
    )
    print(
        f"  Prompt/tool span  : {n_prm:,} tok ({100.0 * n_prm / n_pos:.2f}%), "
        f"weighted KLD={split['prompt_kld']:.6f}, Top-1={split['prompt_top1_pct']:.2f}%, "
        f"H={split['H_prompt']:.4f}, nKL={split['nkl_prompt']:.4f}, "
        f"KL mass share={100.0 * prm_kl_mass / tot_mass:.2f}%"
    )
    eb = split.get("asst_entropy_buckets", {})
    if eb:
        print("  Assistant entropy buckets:")
        for bname in ("low_H", "mid_H", "high_H"):
            b = eb.get(bname)
            if not b:
                continue
            print(
                f"    {bname:6s}: n={b['n']:7,d} ({100.0 * b['tok_frac']:5.2f}%) | "
                f"KLD={b['kld']:.6f} | mean_H={b['mean_H']:.4f} | nKL={b['nkl']:.4f} | Top-1={b['top1_pct']:.2f}%"
            )


def main() -> None:
    full = json.loads((KLD_DIR / "eval_final_128x8k_512x2k.json").read_text())
    summarize_split("Sealed windows-8192 (128 x 8K)", full["windows_8192"])
    summarize_split("Sealed cuts-2048 (512 x 2K)", full["cuts_2048"])

    kai = json.loads((KLD_DIR / "eval_final_kindlingai_41x2k.json").read_text())
    print("\n=== Public KindlingAI 41 x 2K Held-Out ===")
    for key in ("opt_b_plus_plus", "bf16_dense"):
        s = kai[key]
        print(
            f"  {key:15s}: mean={s['mean_kld']:.6f} CI95={s['ci95']} "
            f"med={s['median']:.4f} p99={s['p99']:.4f} Top-1={s['top1_pct']:.2f}% "
            f"reasoning={s['per_domain']['reasoning']:.6f}"
        )

    optb = json.loads((KLD_DIR / "eval_final_optb_vs_bf16_canary.json").read_text())
    print("\n=== Serving Precision Delta (mixed_nvfp4_mxfp8 vs BF16 dense, 16x8K + 16x2K canary) ===")
    for sp in ("canary_8k", "canary_2k"):
        o = optb["opt_b_plus_plus"][sp]
        b = optb["bf16_dense"][sp]
        print(
            f"  {sp}: equal-11 {b['equal_11_domain_kld']:.6f} -> {o['equal_11_domain_kld']:.6f} "
            f"(delta={o['equal_11_domain_kld'] - b['equal_11_domain_kld']:+.6f} nats)"
        )


if __name__ == "__main__":
    main()
