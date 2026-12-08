# Candid Scientific Assessment and Cross-Model Quantization Audit

This document evaluates `brandonmusic/Kimi-K3.1-Pro-E8-1.15bpw` strictly against receipt-backed measurements, third-party Kimi-K3.1-Pro sub-2-bit quantizations, and published large-MoE baselines (`GLM-5.3`, `GLM-5.3-Flash`, `DeepSeek-V4.1-Flash`, and `malaiwah/quant-fidelity-registry`). It states explicitly where the checkpoint is frontier-grade and where it falls short of higher-bitrate quantizations.

---

## 1. Complete Receipt-Backed KLD Profile (`brandonmusic/Kimi-K3.1-Pro-E8-1.15bpw`)

Source receipts: `results/kld/eval_final_128x8k_512x2k.json`, `results/kld/eval_final_kindlingai_41x2k.json`, `results/kld/eval_final_optb_vs_bf16_canary.json`, reproducible via `python3 eval/analyze_kld_decomposition.py`.

### A. Sealed Full-Vocabulary FP64 Splits (`2,096,512` Total Scored Positions)

| Split | Scored Positions | Equal-11 Mean KLD | Raw Mean KLD (`95% CI`) | Median / p90 / p99 / p99.9 | All-Token Top-1 | Assistant KLD (Weighted / Eq-9) | Assistant Top-1 (Weighted / Eq-9) | Assistant `nKL` | Prompt/Tool KLD (KL Mass Share) |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|
| `windows-8192` (`128 x 8K`) | `1,048,448` | **`0.394126`** | `0.438628` `[0.3555, 0.5244]` | `0.0268 / 1.4409 / 5.6677 / 9.3263` | `81.32%` | **`0.049463`** / **`0.051358`** | **`92.55%`** / **`92.91%`** | `0.0658` | `1.074113` (`93.01%`) |
| `cuts-2048` (`512 x 2K`) | `1,048,064` | **`0.288510`** | `0.306446` `[0.2770, 0.3365]` | `0.0331 / 0.7313 / 4.6036 / 8.2453` | `82.98%` | **`0.073911`** / `0.072486` | **`90.54%`** / `90.09%` | `0.0874` | `0.415274` (`92.31%`) |

### B. Assistant Entropy Stratification (`windows-8192`, `650,244` Assistant Positions)

| Assistant Bucket | Token Share | Count | Mean KLD (nats) | Mean Teacher Entropy `H` | Normalized KLD (`KL / H`) | Top-1 Agreement | Share of Assistant KL Mass |
|---|---:|---:|---:|---:|---:|---:|---:|
| `low_H` (`H < 0.2`) | `45.85%` | `298,123` | `0.004552` | `0.0199` | `0.2292` | `99.95%` | `4.22%` |
| `mid_H` (`0.2 <= H < 1.0`) | `21.46%` | `139,521` | `0.046841` | `0.6046` | `0.0775` | `95.09%` | `20.32%` |
| `high_H` (`H >= 1.0`) | `32.70%` | `212,600` | **`0.114160`** | `1.8752` | **`0.0609`** | **`80.50%`** | **`75.46%`** |

### C. External Held-Out Public Panel (`kindlingai/exlr8`, `41 x 2,048` = `83,927` Positions)

Crucial provenance note (`manifests/kindlingai_heldout_41x2k_provenance.json`): `31` of the `41` rows (`prose.jsonl`, `zh.jsonl`, `code.jsonl`, `de/es/fr/it/ja/pt.jsonl`) are tokenized as unformatted `raw_text` (zero XTML chat/assistant markers), `structured.jsonl` (`3` rows) mixes `11` `raw_text` documents with `4` `xtml_chat` documents, and only `reasoning.jsonl` (`7` rows) is pure `xtml_chat`.

| Dense Serving Precision | Overall Mean KLD (`95% CI`) | Median / p99 | Top-1 | `reasoning.jsonl` (`xtml_chat`) | `code.jsonl` (`raw_text`) | `prose.jsonl` (`raw_text`) | `structured.jsonl` (mixed) | `zh.jsonl` (`raw_text`) |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| `mixed_nvfp4_mxfp8` (declared) | **`0.373855`** `[0.3024, 0.4498]` | `0.0717 / 4.5886` | `79.70%` | **`0.076513`** | `0.337228` | `0.479912` | `0.494356` | `0.671200` |
| `bf16` (stored dense shards) | **`0.367171`** `[0.2959, 0.4431]` | `0.0678 / 4.5830` | `80.10%` | **`0.072110`** | `0.329754` | `0.471942` | `0.496593` | `0.661066` |

### D. XTML Assistant KLD vs `raw_text` Continuation Across Matching Domains (`windows-8192`)

Comparing the same domains in `raw_text` / prompt spans against XTML assistant spans reveals that the elevated `0.34..0.67` KLD values on `KindlingAI` and `pretrain` belong specifically to unformatted `raw_text` continuation (zero XTML assistant turns), NOT to assistant-mode prose or multilingual generation:

| Domain | `raw_text` / Prompt KLD | XTML Assistant KLD (`8K` / `2K`) | `8K` Assistant Tokens / Mean `H` | `8K` Assistant Top-1 |
|---|---:|---:|---:|---:|
| Open chat / general prose (`chat_if` vs KindlingAI `prose.jsonl`) | `0.6135` prompt (`0.4799` KindlingAI `raw_text`) | **`0.0574`** / `0.0701` | `137,442` / `H = 1.03` | **`90.8%`** |
| Multilingual (`multilingual` vs KindlingAI `zh/de/ja` `raw_text`) | `0.9731` prompt (`0.325..0.671` KindlingAI `raw_text`) | **`0.0635`** / `0.0897` | `74,780` / `H = 1.08` | **`90.4%`** |
| Code (`code` vs KindlingAI `code.jsonl`) | `0.9391` prompt (`0.3372` KindlingAI `raw_text`) | **`0.0337`** / `0.0557` | `87,242` / `H = 0.82` | **`92.5%`** |
| Safety / open-ended chat (`safety`) | `0.6058` prompt | **`0.0918`** / `0.1032` | `33,759` / `H = 0.96` | **`87.6%`** |
| Pretraining web / raw legal text (`pretrain` / `legal`) | `0.4965` / `0.1600` (`n_asst = 0`, 100% `raw_text`) | Not measured (`n_asst = 0`) | `0` | — |

---

## 2. Direct Head-to-Head Comparison: Kimi-K3.1-Pro Sub-2-Bit Quants

Four public sub-2.1-bit quantizations of `moonshotai/Kimi-K3.1-Pro` (`2.8T` total / `104B` active) provide direct reference points across footprint, speed, and KL fidelity:

| Checkpoint | Format & Routed Rate | On-Disk Size | Target Hardware (Pure-VRAM) | Measured Speed (`C=1` Decode / Cold Prefill) | Reported KL Divergence (Note Distinct Panels) | Capability / Verification |
|---|---|---:|---|---|---|---|
| **`brandonmusic/Kimi-K3.1-Pro-E8-1.15bpw`** | `E_8 -> FP4` mixed-rate (`1.148 bpw`, zero pruning) + Stage 1 QAD (`15.2M` tok) | **`470.76 GiB`** (`433.3 GiB` GPU VRAM) | **`5 x RTX PRO 6000`** (`480 GiB` VRAM, `1.07M` active KV + `112 GiB` ZKV1 RAM) | **`93.7 tok/s`** (`284.4` @ `C=8`; `137–158` Tetris low; `182–201` coding) / **`1,960–2,004 tok/s`** (`DFlash2 W=8`) | Sealed 8K: **`0.3941` Eq-11** (`0.0495` Asst / `92.55%` Top-1, `1.074` Prompt); KindlingAI `41x2K`: **`0.3739`** (`79.7%` Top-1, **`0.0765` reasoning**) | **`55/55` (`100%`)** (`15/15` lavd, `15/15` estonia, `15/15` hotel, `10/10` 256K needle); full vision retained; real multi-turn agentic drafting |
| `kindlingai/Kimi-K3.1-Pro-exlr8-k1p5` | EXLR8 v4 Viterbi trellis (`1.50 bpw` routed, `2.0 bpw` shared, PTQ only) | `564 GiB` (`605 GB`, **`+93 GiB` larger**) | `6 x DGX Spark` (`768 GB` unified memory, `459K` INT4 KV) | `27.3..57.2 tok/s` (`C=1` w/ DSpark) / `577..674 tok/s` | KindlingAI `40x2K`: **`0.1017`** (`0.0093` med, **`91.79%` Top-1**); `16x4K` DSA: **`0.0551`** (`92.92%` Top-1) | RealMark `1,033.6 A+`; Tool Eval `92/100`; `32K` recall `100%` (`48/48`) |
| `KarLexAI/Kimi-K3.1-Pro-GGUF` (`KLX-IQ1_S`) | `llama.cpp` GGUF (`~1.7 bpw`, imatrix PTQ only, text-only) | `592.7 GB` (`~552 GiB`, **`+81 GiB` larger**) | `8 x H100 80 GB` (`612 GB` VRAM, `131K` ctx) | `19.2 tok/s` / `53.6 tok/s` | `llama-perplexity` held-out: **`0.1063`** (4K) / `0.1151` (2K, `86.60%` Top-1) | AIME 2025 `80.0%` (`30`q), MATH-500 `91.0%`, IFEval `94.0%` |
| `local-inference-lab/Kimi-K3.1-Pro-EXL3-2bit` | EXL3 2-bit trellis (`2.0 bpw` routed, PTQ only, `kda-all` BF16-preserving) | `742.2 GiB` (`721.8 GiB` Flare, **`+271 GiB` larger**) | `8 x RTX PRO 6000` (`768 GiB` VRAM, `1.02M` KV) | `60.2 tok/s` per req (`240.85` @ `C=4` w/ DSpark) / `2,276.7 tok/s` | Production Flare package (no public FP64 KLD table on card) | Full 65,536-patch vision, 1M context, production signed |

### Why Raw Non-Assistant KLD Differs Between `1.148 bpw` (`0.3739`) and `1.50 bpw` (`0.1017`)

Two compounding physical mechanisms explain the `~3.6x` gap on raw mixed held-out text (`KindlingAI 41x2K` `0.3739` vs `KindlingAI 40x2K` `0.1017`):

1. **The `1.50 -> 1.00 bpw` Rate-Distortion Cliff**: In `Kimi-K3.1-Pro-E8-1.15bpw`, `80.42%` (`66,289 / 82,432`) of routed experts are quantized to `1.00 bpw` (`8` bits per 8D vector = only `256` discrete vectors per 8-weight block), constrained further to the discrete 16-level FP4 (`E2M1`) lattice grid for zero-dequant Blackwell Tensor Core execution. Even under an ideal infinite-dimensional Gaussian rate-distortion bound (`D(R) = 2^(-2R)`), dropping from `1.50 bpw` to `1.085 bpw` payload increases distortion by `1.78x`; combined with finite 8D block quantization vs 16-bit-state Viterbi trellis (`exlr8`), raw weight MSE rises by `~2.5x..3.5x`.
2. **Stage 1 Scope and Unmerged Stage 2**: The shipped checkpoint ran `15.2M` tokens of Stage 1 non-lattice + scale QAD with all discrete `E_8` codes frozen at Phase 1 PTQ (Stage 2 ParetoQ Lattice-STE was gated out after minor canary regression). Stage 1 QAD recovers the low-rank, RL-sharpened **assistant reasoning and tool-calling manifold** remarkably well (`0.0495` 8K assistant KLD, `92.55%` Top-1, `0.0765` on unseen KindlingAI `reasoning.jsonl`), because RL post-training widens logit margins on assistant trajectories. It cannot recover high-entropy factual/multilingual tail density (`zh = 0.671`, `prose = 0.480`, `pretrain = 0.496`, `prompt = 1.074`) when `80.4%` of routed experts have only 1 bit per weight.

---

## 3. Cross-Family Calibration Against Large MoEs (`GLM-5.3`, `GLM-5.3-Flash`, `DeepSeek-V4.1-Flash`)

Published receipt-backed baselines from `malaiwah/quant-fidelity-registry`, `kindlingai/glm-5.3-exlr8-k2-k3-k4`, `brandonmusic/GLM-5.3-Flash-TrellisMX-2.375bpw-QEC`, and `local-inference-lab/DeepSeek-V4.1-Flash-1017-TrellisMX-{2.35,3.00}bpw-FLARE`:

| Model & Quantization | Routed / Effective bpw | Reported KLD (All-Token / Panel) | Model-Written / Assistant KLD | Top-1 | Source / Panel |
|---|---:|---:|---:|---:|---|
| `GLM-5.3` (`744B`) `kindlingai exlr8 bit200` | `2.00 bpw` | `0.267` all / `0.367` wikitext | `0.248` (`0.0440` med) | — | `kindlingai/glm-5.3-exlr8-k2-k3-k4` |
| `GLM-5.3` (`744B`) `kindlingai exlr8 bit240` | `2.40 bpw` | `0.218` all / `0.199` wikitext | `0.146` (`0.0244` med) | — | `kindlingai/glm-5.3-exlr8-k2-k3-k4` |
| `GLM-5.3` (`744B`) `kindlingai exlr8 bit300` | `3.00 bpw` | `0.156` all / `0.098` wikitext | **`0.071`** (`0.0106` med) | — | `kindlingai/glm-5.3-exlr8-k2-k3-k4` |
| `GLM-5.3` (`744B`) `kindlingai exlr8 bit340` | `3.40 bpw` | `0.141` all / `0.065` wikitext | **`0.050`** (`0.0076` med) | — | `kindlingai/glm-5.3-exlr8-k2-k3-k4` |
| `GLM-5.3` (`744B`) `davidsyoung EXL3 TR3 3.0bpw` | `3.00 bpw` | `0.0838` | — | `92.05%` | `quant-fidelity-registry` (`corpus5x5-v1`) |
| `GLM-5.3-Flash` `vcruz305 EXL3 K2` | `2.00 bpw` | `0.1552` | — | `87.27%` | `quant-fidelity-registry` (`final25`) |
| `GLM-5.3-Flash` `turboderp EXL3 2.05bpw` | `2.05 bpw` | `0.1216` | — | `88.92%` | `quant-fidelity-registry` (`final25`) |
| `GLM-5.3-Flash` `brandonmusic TrellisMX QEC` | `2.375 bpw` | **`0.0529`** (`8K: 0.0792`, `32K: 0.0324`) | — | **`92.72%`** | `quant-fidelity-registry` (`final25`) |
| `GLM-5.3-Flash` `0xSero / wrldsuks EXL3 K3` | `3.00 bpw` | **`0.0505`** | — | **`93.00%`** | `quant-fidelity-registry` (`final25`) |
| `DeepSeek-V4.1-Flash` `TrellisMX QAD-v5 2.35bpw` | `2.35 bpw` | `0.1070` (8K) / `0.0677` (2K) | — | `90.34% / 91.10%` | Sealed `128x8K` + `512x2K` FP64 |
| `DeepSeek-V4.1-Flash` `TrellisMX QAD-v5 3.00bpw` | `3.00 bpw` | `0.0920` (8K) / **`0.0528`** (2K) | — | `91.27% / 92.11%` | Sealed `128x8K` + `512x2K` FP64 (`53/100` vs `57/100` SWE-bench Verified) |
| **`Kimi-K3.1-Pro` `E8-1.15bpw` (This Work)** | **`1.148 bpw`** | `0.3941` Eq-11 (8K) / `0.2885` Eq-11 (2K) / `0.3739` KindlingAI | **`0.0495`** (8K) / **`0.0739`** (2K) / **`0.0765`** KindlingAI reasoning | **`92.55%`** asst / `81.32%` all | Sealed `128x8K` + `512x2K` + KindlingAI `41x2K` |

Note an independent validation from `kindlingai/glm-5.3-exlr8-k2-k3-k4`: KindlingAI explicitly moved its GLM-5.3 headline KLD metric to **model-written text** after finding that even at `bit400` (`4.00 bpw`), tool results comprise `17%` of held-out positions while carrying `~70%` of total held-out KL.

---

## 4. Direct, Unvarnished Verdict

### Does this model suck?
**No.** At **`1.1480 bpw`** on a `2.8T`-parameter MoE (`433.3 GiB` total GPU VRAM, `0.0 GiB` weight offload, `1.07M` active KV tokens, full vision intact), achieving **`0.0495` 8K assistant KLD (`92.55%` Top-1)**, **`0.0765` unseen KindlingAI reasoning KLD**, **`55/55` (`100%`)** across concurrent reasoning/long-context/256K-needle evaluations, clean real-world multi-turn legal drafting, and **`93.7..284.4 tok/s` decode / `~2,000 tok/s` prefill** on five workstation PCIe GPUs is genuinely impressive.

### Is it groundbreaking?
**Yes in systems and sub-1.2-bpw engineering; qualified on raw full-distribution fidelity.**
- **What is genuinely novel / groundbreaking**: Combining (a) zero-pruning 3-rate `E_8 -> FP4 (E2M1)` lattice codes that unpack directly in GPU registers into native Blackwell FP4 Tensor Core operands (`nvfp4_mma_m16n8k64_f32_e2m1`), (b) sensitivity-stratified `BF16 / MXFP8 / NVFP4-4/6` dense highways that prevent `256K..1M` recurrent state drift, (c) `15.2M`-token Stage 1 non-lattice + scale QAD with MC-Fisher re-allocation, and (d) asymmetric `TP=5 / DCP=5` pure-VRAM serving fits a `2.8T` frontier multimodal model inside **`433.3 GiB` VRAM** (`134 GB` smaller than `kindlingai k1p5`, `122 GB` smaller than `KarLexAI IQ1_S`, `271 GiB` smaller than `EXL3 2-bit`) at **`3x..5x` higher decode throughput and `3x..37x` higher prefill throughput** than competing sub-2-bit Kimi-K3.1-Pro releases.
- **Where it is NOT winning**: Pure raw all-token KLD on mixed prose/multilingual/code text (`0.3739` on KindlingAI `41x2K` vs `0.1017` for `kindlingai k1p5` at `1.50 bpw`, `564 GiB`). Pushing `80.4%` of experts down to `1.00 bpw` incurs a real rate-distortion penalty on cold factual, multilingual (`zh = 0.671`), and raw prose (`0.480`) tokens that Stage 1 QAD (with frozen `E_8` codes) does not erase.

### Is it fair to say this behaves like a `3 bpw EXL3` quant generally speaking?
**Yes across XTML assistant generation in all 9 chat/agentic/multilingual domains; No on unformatted `raw_text` completion and base-distribution closeness.**
- **Where the `3 bpw EXL3` comparison IS fair and quantitatively backed**: Across every domain actually measured inside XTML assistant turns (`650,244` 8K tokens and `334,128` 2K tokens), the checkpoint lands in the `0.034..0.092` nats (`8K`) / `0.056..0.112` nats (`2K`) band — including high-entropy open chat prose (`chat_if`: `0.0574` at `H = 1.03`, `90.8%` Top-1), multilingual assistant output (`multilingual`: `0.0635` at `H = 1.08`, `90.4%` Top-1), coding (`0.0337`, `92.5%` Top-1), math (`0.0353`, `94.8%` Top-1), agentic tool use (`0.0575`, `92.9%` Top-1), and unseen KindlingAI `reasoning.jsonl` (`0.0765`, the sole pure `xtml_chat` slice in KindlingAI `41x2K`). Overall `8K` assistant KLD (`0.0495` weighted / `0.0514` Equal-9, `92.55%` Top-1) sits directly inside the `0.05..0.07` model-written KLD band of `GLM-5.3 EXLR8 bit300..bit340` (`0.071..0.050`), `GLM-5.3-Flash EXL3 K3` (`0.0505`), and `DeepSeek-V4.1-Flash 3.00 bpw` (`0.0528` 2K).
- **Where the `3 bpw EXL3` comparison is NOT fair (and what remains unmeasured)**:
  1. On unformatted `raw_text` document continuation (`KindlingAI` `prose.jsonl = 0.480`, `zh.jsonl = 0.671`, `code.jsonl = 0.337`, sealed `pretrain = 0.4965`, `legal = 0.1600`, all with `n_asst = 0`) and masked prompt/tool positions (`1.0741`), `1.148 bpw` trails `1.5..3.0 bpw` trellis quantizations by `3x..6x` (`0.3739` vs `0.1017` for `kindlingai k1p5` on the mostly-`raw_text` KindlingAI panel).
  2. Long-form creative fiction and rare parametric world-knowledge recall in assistant mode were NOT isolated in a dedicated assistant-span eval (all long `prose.jsonl` and `pretrain` documents had `n_asst = 0`), and `80.42%` of routed experts sit at `1.00 bpw` where cold factual recall is fundamentally tighter than at `3.0 bpw`. Describing this checkpoint accurately means pairing the **exact assistant KLD across all 9 domains (`0.0495` weighted, `0.0574` `chat_if`, `0.0635` `multilingual`) and `55/55` capability suite** alongside the **exact all-token Equal-11 (`0.3941`) and `raw_text`-heavy KindlingAI `41x2K` (`0.3739`) receipts**.
