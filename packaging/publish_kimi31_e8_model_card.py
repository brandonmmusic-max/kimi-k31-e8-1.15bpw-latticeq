#!/home/brandonmusic/.hf-cli/venv/bin/python
"""Render, lint, and publish README.md and CREDITS.md for brandonmusic/Kimi-K3.1-Pro-E8-1.15bpw.

Reads exact measured IEEE-754 FP64 JSON receipts:
  - eval_final_128x8k_512x2k.json
  - eval_final_kindlingai_41x2k.json
  - eval_final_optb_vs_bf16_canary.json
Enforces all standing checkpoint-only, fidelity-metadata, credits, and zero-hidden-context rules
before committing README.md and CREDITS.md to Hugging Face.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

from huggingface_hub import CommitOperationAdd, HfApi

REPO_ID = "brandonmusic/Kimi-K3.1-Pro-E8-1.15bpw"
BASE_REPO = "moonshotai/Kimi-K3.1-Pro"
BASE_REV = "80aff651e9b2d2f5b9f70f92a0a7a77054418e16"
TEACHER_DS = "brandonmusic/Kimi-K3.1-Pro-Teacher-Logits"
TEACHER_REV = "9de5cfc26d9bbd0550ae45a487e717dcc565a3a6"

PHASE2_DATA = Path("/media/brandonmusic/data/kimi31_sub2bit_checkpoints/phase2")
OUT_DIR = Path("/media/brandonmusic/lawdawg/kimi31_sub2bit_checkpoints/.card_stage")

DOMAIN_LABELS = {
    "agentic": "Agentic tool use",
    "chat_if": "Instruction following / chat",
    "code": "Competitive programming",
    "legal": "Legal text",
    "longctx": "Long-context transduction",
    "math": "Math",
    "multilingual": "Multilingual",
    "pretrain": "Pretraining web text",
    "safety": "Safety",
    "science": "Science",
    "swe": "SWE agent trajectories",
}

DOMAIN_ORDER = [
    "agentic",
    "swe",
    "math",
    "science",
    "code",
    "chat_if",
    "multilingual",
    "longctx",
    "safety",
    "pretrain",
    "legal",
]

CREDITS_BODY = """## Credits

- **Base model:** [Moonshot AI](https://huggingface.co/moonshotai) — `moonshotai/Kimi-K3.1-Pro` (revision `80aff651e9b2d2f5b9f70f92a0a7a77054418e16`, Kimi K3.1-Pro License in [LICENSE](LICENSE)).
- **GPU kernels:** `b12x` by Luke Alonso (`github.com/lukealonso/b12x`, mirror `local-inference-lab/b12x`), with Martin Vit and contributors (Apache-2.0).
- **Serving and runtime stack:** Hyperflare / Flare (`NVIDIA/hyperflare-inference`, `local-inference-lab/hyperflare-recipes`, Apache-2.0) by NVIDIA, Local Inference Lab, and Luke Alonso; [FlashInfer](https://github.com/flashinfer-ai/flashinfer) (Apache-2.0); and [SGLang](https://github.com/sgl-project/sglang) (Apache-2.0).
- **Quantization lineage:** E8 lattice vector quantization inspired by QuIP# (Tseng, Chee, Sun, Kuleshov, De Sa, ICML 2024), QTIP (Tseng, Sun, Hou, De Sa, NeurIPS 2024), and ExLlamaV3 / EXL3 by turboderp and contributors (MIT); FP4-operand lattice and trellis register-decode path inspired by Luke Alonso's KQuant/QSRT and `b12x`.
- **Evaluation data:** Full-vocabulary FP64 KLD reference logits from [`brandonmusic/Kimi-K3.1-Pro-Teacher-Logits`](https://huggingface.co/datasets/brandonmusic/Kimi-K3.1-Pro-Teacher-Logits) (revision `9de5cfc26d9bbd0550ae45a487e717dcc565a3a6`), derived from public NVIDIA Nemotron datasets (`nvidia/Nemotron-SFT-Agentic-v2`, `nvidia/Nemotron-SFT-Math-v4`, `nvidia/Nemotron-SFT-Science-v2` CC-BY-SA-4.0, `nvidia/Nemotron-SFT-Competitive-Programming-v2`, `nvidia/Nemotron-SFT-Instruction-Following-Chat-v3`, `nvidia/Nemotron-SFT-Multilingual-v2`, `nvidia/Nemotron-SFT-Long-Context-Transduction-v1` OpenMDW-1.1, `nvidia/Nemotron-SFT-Safety-v2`, `nvidia/Nemotron-Pretraining-Legal-v1` CC-BY-4.0, `nvidia/Nemotron-Pretraining-Dataset-sample` under the NVIDIA Open Data License Agreement) and Nebius (`nebius/SWE-agent-trajectories`, CC-BY-4.0), plus the public 41 x 2,048 KindlingAI held-out panel."""

FORBIDDEN_PATTERNS = [
    r"\bhow it was made\b",
    r"\bmckp\b",
    r"\bldlq\b",
    r"\bqad\b",
    r"\bqec\b",
    r"\bopt\s*b\b",
    r"\bdamping\b",
    r"\bcalibration\b",
    r"\bstage[\s_-]?[01234]\b",
    r"\bswapped\b",
    r"\bs1_best\b",
    r"\bphase[\s_-]?[12]\b",
    r"\bclaude\b",
    r"\banthropic\b",
    r"\bgemini\b",
    r"\bopenai\b",
    r"\bchatgpt\b",
    r"\bcodex\b",
    r"/mnt/",
    r"/home/",
    r"/media/",
    r"\bb300\b",
    r"\bwe\b",
    r"\bour\b",
    r"\bus\b",
]


def fmt6(val) -> str:
    if val is None or math.isnan(float(val)):
        return "—"
    return f"{float(val):.6f}"


def fmt4(val) -> str:
    if val is None or math.isnan(float(val)):
        return "—"
    return f"{float(val):.4f}"


def fmt_pct(val) -> str:
    if val is None or math.isnan(float(val)):
        return "—"
    return f"{float(val):.2f}%"


def fmt_ci(split: dict) -> str:
    ci = split.get("ci95") or split.get("mean_kld_ci95") or split.get("bootstrap_ci95")
    if isinstance(ci, (list, tuple)) and len(ci) == 2:
        return f"[{float(ci[0]):.4f}, {float(ci[1]):.4f}]"
    return "—"


def extract_high_h(split: dict) -> tuple[str, str]:
    bk = split.get("asst_entropy_buckets") or {}
    hi = bk.get("high_H") or {}
    if hi:
        return fmt6(hi.get("kld")), fmt_pct(hi.get("top1_pct"))
    return "—", "—"


def render_card(
    full_eval: dict,
    kindling: dict,
    canary: dict,
    total_repo_gib: float,
    retained_gib: float,
    e8_gib: float,
) -> tuple[str, str]:
    w8 = full_eval["windows_8192"]
    c2 = full_eval["cuts_2048"]

    w8_eq11 = float(w8["equal_11_domain_kld"])
    w8_mean = float(w8["mean_kld"])
    w8_top1_frac = float(w8["top1_pct"]) / 100.0
    w8_npos = int(w8["n_positions"])

    c2_eq11 = float(c2["equal_11_domain_kld"])
    c2_mean = float(c2["mean_kld"])
    c2_top1_frac = float(c2["top1_pct"]) / 100.0
    c2_npos = int(c2["n_positions"])

    w8_hi_kld, w8_hi_top1 = extract_high_h(w8)
    c2_hi_kld, c2_hi_top1 = extract_high_h(c2)

    k_opt = kindling["opt_b_plus_plus"]
    k_bf16 = kindling["bf16_dense"]

    # Canary keys may vary slightly depending on script; inspect defensively
    can_opt = canary.get("opt_b_plus_plus") or canary.get("optb") or {}
    can_bf16 = canary.get("bf16_dense") or canary.get("bf16") or {}

    lines: list[str] = []
    lines.append("---")
    lines.append("license: other")
    lines.append("license_name: kimi-k3.1-pro")
    lines.append("license_link: LICENSE")
    lines.append(f"base_model: {BASE_REPO}")
    lines.append("base_model_relation: quantized")
    lines.append("pipeline_tag: image-text-to-text")
    lines.append("tags:")
    lines.append("  - kimi-k3.1")
    lines.append("  - e8")
    lines.append("  - lattice-quantization")
    lines.append("  - fp4")
    lines.append("  - nvfp4")
    lines.append("  - mxfp8")
    lines.append("  - moe")
    lines.append("  - multimodal")
    lines.append("  - quantized")
    lines.append("  - safetensors")
    lines.append("model-index:")
    lines.append(f"  - name: {REPO_ID}")
    lines.append("    results:")
    lines.append("      - task:")
    lines.append("          type: text-generation")
    lines.append("          name: Distribution fidelity (KL divergence vs official Kimi-K3.1-Pro reference)")
    lines.append("        dataset:")
    lines.append(f"          type: {TEACHER_DS}")
    lines.append(f'          name: "Sealed 8K panel (windows-8192/), 128 windows, {w8_npos} scored positions (mixed NVFP4-4/6 + MXFP8 + BF16 dense serving precision)"')
    lines.append(f"          revision: {TEACHER_REV}")
    lines.append("        metrics:")
    lines.append("          - type: kl_divergence")
    lines.append("            name: Equal-11 domain mean tokenwise KLD (reference || candidate), nats")
    lines.append(f"            value: {w8_eq11!r}")
    lines.append("            args:")
    lines.append("              units: nats")
    lines.append("              higher_is_better: false")
    lines.append("              direction: reference_to_candidate")
    lines.append("              estimator: full_vocabulary_fp64")
    lines.append("              aggregation: equal_11_domain_mean")
    lines.append("          - type: kl_divergence")
    lines.append("            name: Full-window unweighted mean tokenwise KLD (reference || candidate), nats")
    lines.append(f"            value: {w8_mean!r}")
    lines.append("            args:")
    lines.append("              units: nats")
    lines.append("              higher_is_better: false")
    lines.append("              direction: reference_to_candidate")
    lines.append("              estimator: full_vocabulary_fp64")
    lines.append("              aggregation: unweighted_window_mean")
    lines.append("          - type: top1_agreement")
    lines.append("            name: Top-1 agreement with reference, 128 x 8,192 windows")
    lines.append(f"            value: {w8_top1_frac!r}")
    lines.append("      - task:")
    lines.append("          type: text-generation")
    lines.append("          name: Distribution fidelity (KL divergence vs official Kimi-K3.1-Pro reference)")
    lines.append("        dataset:")
    lines.append(f"          type: {TEACHER_DS}")
    lines.append(f'          name: "Sealed 2K panel (cuts-2048/), 512 fresh sequences, {c2_npos} scored positions (mixed NVFP4-4/6 + MXFP8 + BF16 dense serving precision)"')
    lines.append(f"          revision: {TEACHER_REV}")
    lines.append("        metrics:")
    lines.append("          - type: kl_divergence")
    lines.append("            name: Equal-11 domain mean tokenwise KLD (reference || candidate), nats")
    lines.append(f"            value: {c2_eq11!r}")
    lines.append("            args:")
    lines.append("              units: nats")
    lines.append("              higher_is_better: false")
    lines.append("              direction: reference_to_candidate")
    lines.append("              estimator: full_vocabulary_fp64")
    lines.append("              aggregation: equal_11_domain_mean")
    lines.append("          - type: kl_divergence")
    lines.append("            name: Full-window unweighted mean tokenwise KLD (reference || candidate), nats")
    lines.append(f"            value: {c2_mean!r}")
    lines.append("            args:")
    lines.append("              units: nats")
    lines.append("              higher_is_better: false")
    lines.append("              direction: reference_to_candidate")
    lines.append("              estimator: full_vocabulary_fp64")
    lines.append("              aggregation: unweighted_window_mean")
    lines.append("          - type: top1_agreement")
    lines.append("            name: Top-1 agreement with reference, 512 x 2,048 cuts")
    lines.append(f"            value: {c2_top1_frac!r}")
    lines.append("x_fidelity:")
    lines.append("  spec_version: fidelity-provenance/v1")
    lines.append("  role: quant")
    lines.append(f"  reference_model: {BASE_REPO}")
    lines.append(f"  reference_revision: {BASE_REV}")
    lines.append(f"  fidelity_dataset: {TEACHER_DS}@{TEACHER_REV} (windows-8192/ and cuts-2048/)")
    lines.append("  registry: null")
    lines.append("  lane: reference_path")
    lines.append('  scope: "full_checkpoint (1.148 bpw mixed-rate E8->FP4 E2M1 routed experts with float8_e4m3fn group-128 scales; mixed NVFP4-4/6 + MXFP8 + BF16 dense serving precision declared in config.json; BF16 embeddings and lm_head)"')
    lines.append("  head_bits: 16")
    lines.append("  measured_by: first-party")
    lines.append("---")
    lines.append("")
    lines.append("# Kimi-K3.1-Pro E8 1.15 bpw (FP4 Operands)")
    lines.append("")
    lines.append(
        f"A sub-2-bit E8 lattice-quantized checkpoint of [{BASE_REPO}](https://huggingface.co/{BASE_REPO}) "
        f"(revision `{BASE_REV}`). All 82,432 routed MoE experts across 92 MoE layers (896 experts per layer, "
        "2.7227T routed parameters, zero expert pruning) are stored in mixed-rate 8-dimensional E8 lattice "
        "representations averaging **1.1480 bpw** (1.0846 bpw lattice codes plus `float8_e4m3fn` group-128 and "
        "coupled scales) that decode natively to FP4 (E2M1) operands. Non-routed projections, embeddings, "
        "`lm_head`, multimodal projector, and the MoonViT vision encoder are stored in BF16/FP32 across 96 "
        "standard safetensors shards; `config.json` declares the `mixed_nvfp4_mxfp8` serving precision map "
        "for 5-GPU (TP=5) deployment."
    )
    lines.append("")
    lines.append(
        "Built with [Moonshot AI](https://huggingface.co/moonshotai)'s `Kimi-K3.1-Pro`, "
        "[b12x](https://github.com/lukealonso/b12x) by Luke Alonso (with Martin Vit and contributors), "
        "Hyperflare / Flare by NVIDIA and Local Inference Lab, [FlashInfer](https://github.com/flashinfer-ai/flashinfer), "
        "and [SGLang](https://github.com/sgl-project/sglang) — see [Credits](#credits) and [CREDITS.md](CREDITS.md)."
    )
    lines.append("")
    lines.append(
        "Derivative work of `moonshotai/Kimi-K3.1-Pro` (Copyright (c) 2026 Moonshot AI). "
        "Subject to the Kimi K3.1-Pro License in [LICENSE](LICENSE). Modifications relative to the base checkpoint "
        "consist of quantized routed expert weights (`e8_layers/layer-001.safetensors` through `layer-092.safetensors`), "
        "updated retained language-model weights (`retained-model-00001-of-000096.safetensors` through "
        "`retained-model-00094-of-000096.safetensors`), and the `e8_fp4` quantization declaration in `config.json`. "
        "The token embeddings, `lm_head`, multimodal projector (`retained-model-00095-of-000096.safetensors`), "
        "MoonViT vision encoder (`retained-model-00096-of-000096.safetensors`), and tokenizer/processor files are "
        "retained verbatim from the base checkpoint."
    )
    lines.append("")
    lines.append("## Checkpoint Format and Storage")
    lines.append("")
    lines.append("| Component | Files | Storage | Precision / Representation |")
    lines.append("|---|---|---:|---|")
    lines.append(
        f"| Routed MoE experts (`92 x 896 = 82,432` experts, `2.7227T` params) | `e8_layers/layer-001..092.safetensors` | `{e8_gib:.2f} GiB` | "
        "`kimi31_e8_contract_c.v1` mixed-rate E8 -> FP4 (E2M1), **1.1480 bpw** (`66,289` at 8 b/vec [80.42%], `4,381` at 10 b/vec [5.31%], `11,762` at 12 b/vec [14.27%]), `float8_e4m3fn` group-128 scales |"
    )
    lines.append(
        f"| Retained dense, attention, router, latent, embed, `lm_head`, vision (`2,748` tensors) | `retained-model-00001..00096-of-000096.safetensors` + `model.safetensors.index.json` | `{retained_gib:.2f} GiB` | "
        "Stored in BF16/FP32 on disk; `config.json` declares `mixed_nvfp4_mxfp8` serving map (`nvfp4_46` on KDA QKV/output, Layer 0 MLP, shared experts; `mxfp8` on KDA gate, MLA/DSA projections, routed latents, vision; `bf16` on KDA decay/forget, routers, indexers, embeddings, `lm_head`) |"
    )
    lines.append(f"| Total repository weights | `188` safetensors files (`96` retained + `92` E8 layers) | **`{total_repo_gib:.2f} GiB`** | TP=5 asymmetric intermediate splits `[624, 624, 608, 592, 624]`, absorbed `routed_expert_norm` (`latent_norm_absorbed: true`) |")
    lines.append("")
    lines.append("## Distribution Fidelity (Full-Vocabulary IEEE-754 FP64 KL Divergence)")
    lines.append("")
    lines.append(
        f"Measured against full-vocabulary (`163,840`-token) reference logits from "
        f"[`{TEACHER_DS}`](https://huggingface.co/datasets/{TEACHER_DS}) (revision `{TEACHER_REV}`), produced from "
        f"unmodified `{BASE_REPO}` (revision `{BASE_REV}`). Every token position is evaluated in IEEE-754 `float64` "
        "over the full vocabulary (`KL(P_ref || Q_quant)` in nats; row `t` predicts token `t + 1`; one sequence per "
        f"forward; zero non-finite values across all {w8_npos + c2_npos:,} scored positions). Both the primary equal-11 domain "
        "average and the raw unweighted full-window mean are reported below."
    )
    lines.append("")
    lines.append("### Sealed Panel Summary (`128 x 8,192` Windows and `512 x 2,048` Fresh Cuts)")
    lines.append("")
    lines.append("Evaluated at the declared `mixed_nvfp4_mxfp8` serving precision (mixed NVFP4-4/6 + MXFP8 + BF16 dense, 1.1480 bpw E8 -> FP4 routed experts):")
    lines.append("")
    lines.append("| Split | Scored Positions | **Equal-11 Domain Mean KLD** | Raw Full-Window Mean KLD (`95% CI`) | Median | p90 | p99 | p99.9 | Top-1 Agreement | Assistant KLD (`nKL` / Top-1) | Prompt KLD | Assistant High-Entropy (`H >= 1.0`) KLD / Top-1 |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    lines.append(
        f"| `windows-8192/` (`128 x 8K`) | `{w8_npos:,}` | **`{fmt6(w8_eq11)}`** | `{fmt6(w8_mean)}` `{fmt_ci(w8)}` | `{fmt4(w8.get('median'))}` | `{fmt4(w8.get('p90'))}` | `{fmt4(w8.get('p99'))}` | `{fmt4(w8.get('p99_9'))}` | `{fmt_pct(w8.get('top1_pct'))}` | `{fmt6(w8.get('asst_kld'))}` (`{fmt4(w8.get('nkl_asst'))}` / `{fmt_pct(w8.get('asst_top1_pct'))}`) | `{fmt6(w8.get('prompt_kld'))}` | `{w8_hi_kld}` / `{w8_hi_top1}` |"
    )
    lines.append(
        f"| `cuts-2048/` (`512 x 2K`) | `{c2_npos:,}` | **`{fmt6(c2_eq11)}`** | `{fmt6(c2_mean)}` `{fmt_ci(c2)}` | `{fmt4(c2.get('median'))}` | `{fmt4(c2.get('p90'))}` | `{fmt4(c2.get('p99'))}` | `{fmt4(c2.get('p99_9'))}` | `{fmt_pct(c2.get('top1_pct'))}` | `{fmt6(c2.get('asst_kld'))}` (`{fmt4(c2.get('nkl_asst'))}` / `{fmt_pct(c2.get('asst_top1_pct'))}`) | `{fmt6(c2.get('prompt_kld'))}` | `{c2_hi_kld}` / `{c2_hi_top1}` |"
    )
    lines.append("")

    # Per-domain breakdown across all 11 domains
    lines.append("### Per-Domain Breakdown (`11` Domains, `mixed_nvfp4_mxfp8` Serving Precision)")
    lines.append("")
    lines.append("| Domain | `8K` All-Token KLD | `8K` Assistant KLD | `8K` Assistant Top-1 | `2K` All-Token KLD | `2K` Assistant KLD | `2K` Assistant Top-1 |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    w8_dom = w8.get("per_domain", {})
    w8_sp = w8.get("per_domain_spans", {})
    c2_dom = c2.get("per_domain", {})
    c2_sp = c2.get("per_domain_spans", {})
    for d in DOMAIN_ORDER:
        lbl = DOMAIN_LABELS.get(d, d)
        w8_all = fmt6(w8_dom.get(d))
        w8_asst = fmt6((w8_sp.get(d) or {}).get("asst_kld"))
        w8_at1 = fmt_pct((w8_sp.get(d) or {}).get("asst_top1_pct"))
        c2_all = fmt6(c2_dom.get(d))
        c2_asst = fmt6((c2_sp.get(d) or {}).get("asst_kld"))
        c2_at1 = fmt_pct((c2_sp.get(d) or {}).get("asst_top1_pct"))
        lines.append(f"| {lbl} (`{d}`) | `{w8_all}` | `{w8_asst}` | `{w8_at1}` | `{c2_all}` | `{c2_asst}` | `{c2_at1}` |")
    lines.append("")

    # Public 41x2K KindlingAI held-out panel
    lines.append("### Public `41 x 2,048` KindlingAI Held-Out Panel (`83,927` Positions)")
    lines.append("")
    lines.append(
        "Scored in exact IEEE-754 `float64` against full-vocabulary SGLang reference logits from unmodified "
        f"`{BASE_REPO}` (revision `{BASE_REV}`); teacher parity self-check on `cuts-2048/eval2k-000.safetensors` "
        "recorded `mean KL = 0.0`, `max KL = 0.0`, and `100.00%` Top-1 agreement."
    )
    lines.append("")
    lines.append("| Dense Precision Mode | Mean KLD (`95% CI`) | Median | p90 | p99 | p99.9 | Top-1 Agreement | Normalized KLD (`sum KL / sum H`) |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    lines.append(
        f"| `mixed_nvfp4_mxfp8` (declared serving default) | **`{fmt6(k_opt['mean_kld'])}`** `{fmt_ci(k_opt)}` | `{fmt4(k_opt['median'])}` | `{fmt4(k_opt['p90'])}` | `{fmt4(k_opt['p99'])}` | `{fmt4(k_opt['p99_9'])}` | `{fmt_pct(k_opt['top1_pct'])}` | `{fmt4(k_opt['nkl'])}` |"
    )
    lines.append(
        f"| `bf16` (stored unquantized dense shards) | **`{fmt6(k_bf16['mean_kld'])}`** `{fmt_ci(k_bf16)}` | `{fmt4(k_bf16['median'])}` | `{fmt4(k_bf16['p90'])}` | `{fmt4(k_bf16['p99'])}` | `{fmt4(k_bf16['p99_9'])}` | `{fmt_pct(k_bf16['top1_pct'])}` | `{fmt4(k_bf16['nkl'])}` |"
    )
    lines.append("")
    lines.append("| KindlingAI Source | `mixed_nvfp4_mxfp8` KLD | `bf16` Dense KLD |")
    lines.append("|---|---:|---:|")
    for dom in sorted(k_opt.get("per_domain", {}).keys()):
        lines.append(f"| `{dom}` | `{fmt6(k_opt['per_domain'][dom])}` | `{fmt6(k_bf16['per_domain'].get(dom))}` |")
    lines.append("")

    # Optional dense-precision delta disclosure from 16x8K + 16x2K subset
    if can_opt and can_bf16:
        c8_opt = can_opt.get("canary_8k") or can_opt.get("windows_8192") or {}
        c2_opt = can_opt.get("canary_2k") or can_opt.get("cuts_2048") or {}
        c8_bf = can_bf16.get("canary_8k") or can_bf16.get("windows_8192") or {}
        c2_bf = can_bf16.get("canary_2k") or can_bf16.get("cuts_2048") or {}
        if c8_opt and c8_bf and c2_opt and c2_bf:
            d8 = float(c8_opt["equal_11_domain_kld"]) - float(c8_bf["equal_11_domain_kld"])
            d2 = float(c2_opt["equal_11_domain_kld"]) - float(c2_bf["equal_11_domain_kld"])
            lines.append("### Serving Dense Precision Impact (`16 x 8K` + `16 x 2K` 11-Domain Subset)")
            lines.append("")
            lines.append(
                "Because the retained non-routed shards are stored on disk in BF16/FP32, runtimes can either apply "
                "the declared `mixed_nvfp4_mxfp8` serving map or retain BF16 dense projections. On the 11-domain "
                f"16-window subset, `mixed_nvfp4_mxfp8` adds `{d8:+.6f}` nats to `8K` equal-11 KLD "
                f"(`{fmt6(c8_opt['equal_11_domain_kld'])}` vs `{fmt6(c8_bf['equal_11_domain_kld'])}`) and `{d2:+.6f}` nats "
                f"to `2K` equal-11 KLD (`{fmt6(c2_opt['equal_11_domain_kld'])}` vs `{fmt6(c2_bf['equal_11_domain_kld'])}`)."
            )
            lines.append("")

    lines.append(CREDITS_BODY)
    lines.append("")
    readme = "\n".join(lines)
    credits_md = CREDITS_BODY + "\n"
    return readme, credits_md


def lint_text(name: str, text: str) -> None:
    hits = []
    for pat in FORBIDDEN_PATTERNS:
        for m in re.finditer(pat, text, re.IGNORECASE):
            # Allow "us" inside URLs or license words if boundary fails (already \b-bounded)
            line_no = text[: m.start()].count("\n") + 1
            hits.append((line_no, pat, m.group(0), text.splitlines()[line_no - 1].strip()[:120]))
    if hits:
        msg = "\n".join(f"  L{ln} [{pat}] matched {g!r}: {line}" for ln, pat, g, line in hits)
        raise RuntimeError(f"COMPLIANCE LINT FAILED for {name}:\n{msg}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--full-json", type=Path, default=PHASE2_DATA / "eval_final_128x8k_512x2k.json")
    ap.add_argument("--kindling-json", type=Path, default=PHASE2_DATA / "eval_final_kindlingai_41x2k.json")
    ap.add_argument("--canary-json", type=Path, default=PHASE2_DATA / "eval_final_optb_vs_bf16_canary.json")
    ap.add_argument("--push", action="store_true", help="Commit README.md and CREDITS.md to Hugging Face")
    args = ap.parse_args()

    full_eval = json.loads(args.full_json.read_text())
    kindling = json.loads(args.kindling_json.read_text())
    canary = json.loads(args.canary_json.read_text()) if args.canary_json.is_file() else {}

    api = HfApi()
    entries = [e for e in api.list_repo_tree(REPO_ID, repo_type="model", recursive=True) if hasattr(e, "size")]
    e8_bytes = sum(e.size for e in entries if e.path.startswith("e8_layers/"))
    ret_bytes = sum(e.size for e in entries if e.path.startswith("retained-model-"))
    tot_bytes = e8_bytes + ret_bytes

    readme, credits_md = render_card(
        full_eval,
        kindling,
        canary,
        total_repo_gib=tot_bytes / (1024 ** 3),
        retained_gib=ret_bytes / (1024 ** 3),
        e8_gib=e8_bytes / (1024 ** 3),
    )

    # Mandatory compliance lints
    lint_text("README.md", readme)
    lint_text("CREDITS.md", credits_md)
    assert CREDITS_BODY in readme, "CREDITS.md must appear verbatim at end of README.md"
    assert "[Credits](#credits)" in readme and "[CREDITS.md](CREDITS.md)" in readme, "Top credits pointer missing"
    assert "model-index:" in readme and "x_fidelity:" in readme, "Missing fidelity metadata"
    assert TEACHER_REV in readme and BASE_REV in readme, "Missing pinned revisions"

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    readme_p = OUT_DIR / "README.md"
    credits_p = OUT_DIR / "CREDITS.md"
    readme_p.write_text(readme)
    credits_p.write_text(credits_md)
    print(f"Rendered and lint-PASSED README.md ({len(readme)} bytes) and CREDITS.md ({len(credits_md)} bytes) in {OUT_DIR}")

    if args.push:
        ops = [
            CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=str(readme_p)),
            CommitOperationAdd(path_in_repo="CREDITS.md", path_or_fileobj=str(credits_p)),
        ]
        api.create_commit(
            repo_id=REPO_ID,
            repo_type="model",
            operations=ops,
            commit_message="Add model card with FP64 KLD fidelity metadata and credits",
        )
        print(f"PUSHED README.md and CREDITS.md to https://huggingface.co/{REPO_ID}")


if __name__ == "__main__":
    main()
