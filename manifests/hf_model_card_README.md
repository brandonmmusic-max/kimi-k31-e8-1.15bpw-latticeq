---
license: other
license_name: kimi-k3.1-pro
license_link: LICENSE
base_model: moonshotai/Kimi-K3.1-Pro
base_model_relation: quantized
pipeline_tag: image-text-to-text
tags:
  - kimi-k3.1
  - e8
  - lattice-quantization
  - fp4
  - nvfp4
  - mxfp8
  - moe
  - multimodal
  - quantized
  - safetensors
model-index:
  - name: brandonmusic/Kimi-K3.1-Pro-E8-1.15bpw
    results:
      - task:
          type: text-generation
          name: Distribution fidelity (KL divergence vs official Kimi-K3.1-Pro reference)
        dataset:
          type: brandonmusic/Kimi-K3.1-Pro-Teacher-Logits
          name: "Sealed 8K panel (windows-8192/), 128 windows, 1048448 scored positions (mixed NVFP4-4/6 + MXFP8 + BF16 dense serving precision)"
          revision: 9de5cfc26d9bbd0550ae45a487e717dcc565a3a6
        metrics:
          - type: kl_divergence
            name: Equal-11 domain mean tokenwise KLD (reference || candidate), nats
            value: 0.39412587710259
            args:
              units: nats
              higher_is_better: false
              direction: reference_to_candidate
              estimator: full_vocabulary_fp64
              aggregation: equal_11_domain_mean
          - type: kl_divergence
            name: Full-window unweighted mean tokenwise KLD (reference || candidate), nats
            value: 0.4386281817089706
            args:
              units: nats
              higher_is_better: false
              direction: reference_to_candidate
              estimator: full_vocabulary_fp64
              aggregation: unweighted_window_mean
          - type: top1_agreement
            name: Top-1 agreement with reference, 128 x 8,192 windows
            value: 0.8132201120131852
      - task:
          type: text-generation
          name: Distribution fidelity (KL divergence vs official Kimi-K3.1-Pro reference)
        dataset:
          type: brandonmusic/Kimi-K3.1-Pro-Teacher-Logits
          name: "Sealed 2K panel (cuts-2048/), 512 fresh sequences, 1048064 scored positions (mixed NVFP4-4/6 + MXFP8 + BF16 dense serving precision)"
          revision: 9de5cfc26d9bbd0550ae45a487e717dcc565a3a6
        metrics:
          - type: kl_divergence
            name: Equal-11 domain mean tokenwise KLD (reference || candidate), nats
            value: 0.28850992974962253
            args:
              units: nats
              higher_is_better: false
              direction: reference_to_candidate
              estimator: full_vocabulary_fp64
              aggregation: equal_11_domain_mean
          - type: kl_divergence
            name: Full-window unweighted mean tokenwise KLD (reference || candidate), nats
            value: 0.30644586563644277
            args:
              units: nats
              higher_is_better: false
              direction: reference_to_candidate
              estimator: full_vocabulary_fp64
              aggregation: unweighted_window_mean
          - type: top1_agreement
            name: Top-1 agreement with reference, 512 x 2,048 cuts
            value: 0.8297556256106497
x_fidelity:
  spec_version: fidelity-provenance/v1
  role: quant
  reference_model: moonshotai/Kimi-K3.1-Pro
  reference_revision: 80aff651e9b2d2f5b9f70f92a0a7a77054418e16
  fidelity_dataset: brandonmusic/Kimi-K3.1-Pro-Teacher-Logits@9de5cfc26d9bbd0550ae45a487e717dcc565a3a6 (windows-8192/ and cuts-2048/)
  registry: null
  lane: reference_path
  scope: "full_checkpoint (1.148 bpw mixed-rate E8->FP4 E2M1 routed experts with float8_e4m3fn group-128 scales; mixed NVFP4-4/6 + MXFP8 + BF16 dense serving precision declared in config.json; BF16 embeddings and lm_head)"
  head_bits: 16
  measured_by: first-party
---

# Kimi-K3.1-Pro E8 1.15 bpw (FP4 Operands)

A sub-2-bit E8 lattice-quantized checkpoint of [moonshotai/Kimi-K3.1-Pro](https://huggingface.co/moonshotai/Kimi-K3.1-Pro) (revision `80aff651e9b2d2f5b9f70f92a0a7a77054418e16`). All 82,432 routed MoE experts across 92 MoE layers (896 experts per layer, 2.7227T routed parameters, zero expert pruning) are stored in mixed-rate 8-dimensional E8 lattice representations averaging **1.1480 bpw** (1.0846 bpw lattice codes plus `float8_e4m3fn` group-128 and coupled scales) that decode natively to FP4 (E2M1) operands. Non-routed projections, embeddings, `lm_head`, multimodal projector, and the MoonViT vision encoder are stored in BF16/FP32 across 96 standard safetensors shards; `config.json` declares the `mixed_nvfp4_mxfp8` serving precision map for 5-GPU (TP=5) deployment.

Built with [Moonshot AI](https://huggingface.co/moonshotai)'s `Kimi-K3.1-Pro`, [b12x](https://github.com/lukealonso/b12x) by Luke Alonso (with Martin Vit and contributors), Hyperflare / Flare by NVIDIA and Local Inference Lab, [FlashInfer](https://github.com/flashinfer-ai/flashinfer), and [SGLang](https://github.com/sgl-project/sglang) — see [Credits](#credits) and [CREDITS.md](CREDITS.md).

Derivative work of `moonshotai/Kimi-K3.1-Pro` (Copyright (c) 2026 Moonshot AI). Subject to the Kimi K3.1-Pro License in [LICENSE](LICENSE). Modifications relative to the base checkpoint consist of quantized routed expert weights (`e8_layers/layer-001.safetensors` through `layer-092.safetensors`), updated retained language-model weights (`retained-model-00001-of-000096.safetensors` through `retained-model-00094-of-000096.safetensors`), and the `e8_fp4` quantization declaration in `config.json`. The token embeddings, `lm_head`, multimodal projector (`retained-model-00095-of-000096.safetensors`), MoonViT vision encoder (`retained-model-00096-of-000096.safetensors`), and tokenizer/processor files are retained verbatim from the base checkpoint.

## Quantization Architecture & Methodology

### Zero-Pruning Adaptive Mixed-Rate E8 -> FP4 (E2M1) Routed Experts (`kimi31_e8_contract_c.v1`)

- **Zero expert pruning:** All 82,432 routed MoE experts across 92 MoE layers (896 experts per layer, 2.7227T routed parameters) are preserved intact, avoiding the irreversible routing-capacity loss introduced by expert-pruning (e.g., REAP-style) compression.
- **Register-direct E8 -> FP4 (E2M1) decode:** Eight-dimensional weight vectors are quantized onto structured sub-codebooks of the optimal 8D E8 root lattice whose codewords decode directly in GPU registers into native FP4 (`E2M1`) Tensor Core operands (`nvfp4_mma_m16n8k64_f32_e2m1` on Blackwell SM120). This pairs the 8-dimensional sphere-packing rate-distortion advantage of E8 vector quantization with native FP4 Tensor Core throughput and zero FP16/BF16 dequantization expansion in the routed MoE compute path.
- **Per-expert adaptive mixed-rate bit allocation:** Each routed expert is assigned one of three E8 sub-codebook rates according to expert sensitivity:
  - `66,289` experts (`80.42%`) at `8` bits/vec (`1.00 bpw`, rate ID `0`)
  - `4,381` experts (`5.31%`) at `10` bits/vec (`1.25 bpw`, rate ID `2`)
  - `11,762` experts (`14.27%`) at `12` bits/vec (`1.50 bpw`, rate ID `3`)
  - Across all 82,432 experts, lattice codes average **`1.0846 bpw`**, plus `float8_e4m3fn` group-128 block scales and coupled scales (`+0.0634 bpw`) for **`1.1480 bpw` effective** (`363.88 GiB` on disk across `e8_layers/layer-001.safetensors` through `layer-092.safetensors`).
- **Norm absorption and TP=5 layout:** The MoE latent normalization (`routed_expert_norm`) is absorbed offline (`latent_norm_absorbed: true`), and routed intermediate channels follow 16-aligned asymmetric TP=5 splits `[624, 624, 608, 592, 624]` (exact sum `3,072`). Combined with the sub-2-bit routed footprint, the complete 93-layer model runs pure-VRAM on five 96 GB GPUs (`433.3 GiB` fixed GPU VRAM, `0.0 GiB` weight offload).

### Sensitivity-Stratified Mixed-Precision Non-Routed Serving Map (`mixed_nvfp4_mxfp8`)

All non-routed projections, embeddings, `lm_head`, multimodal projector, and the MoonViT vision encoder are stored unquantized in BF16/FP32 (`106.88 GiB` across 96 retained shards) on disk so runtimes can serve either BF16 dense weights or the sensitivity-stratified `mixed_nvfp4_mxfp8` serving map declared in `config.json`. The serving map matches the numerical sensitivity of Kimi-K3.1-Pro's 69-layer KDA recurrent and 24-layer MLA/DSA sparse-attention hybrid architecture:

- **BF16 retained:** KDA recurrent decay and forget projections (`kda_decay_in`, `kda_forget`), MoE routers, DSA sparse indexers, token embeddings, and `lm_head` stay in BF16/FP32 to prevent recurrent-state drift over 256K–1M token contexts.
- **MXFP8:** KDA output gates (`kda_gate`), MLA/DSA attention projections (`mla_latent_gate`, `mla_q_b`, `mla_output`), routed expert latent projections (`routed_latent`), and the MoonViT vision encoder (`vision_precision: "mxfp8"`).
- **NVFP4-4/6 (`W4A16` / lossless BF16 prefill):** KDA QKV and output projections (`kda_qkv`, `kda_output`), Layer 0 dense MLP (`dense_mlp`), and shared experts (`shared_experts`).

Relative to unquantized BF16 dense projections, the declared `mixed_nvfp4_mxfp8` serving map adds **`+0.010901` nats** (`8K` equal-11: `0.432245` vs `0.421344`) and **`+0.004461` nats** (`2K` equal-11: `0.226081` vs `0.221620`) on the 11-domain 16-window subset, and **`+0.006684` nats** (`0.373855` vs `0.367171`) on the `41 x 2,048` KindlingAI held-out panel.

## Checkpoint Format and Storage

| Component | Files | Storage | Precision / Representation |
|---|---|---:|---|
| Routed MoE experts (`92 x 896 = 82,432` experts, `2.7227T` params) | `e8_layers/layer-001..092.safetensors` | `363.88 GiB` | `kimi31_e8_contract_c.v1` mixed-rate E8 -> FP4 (E2M1), **1.1480 bpw** (`66,289` at 8 b/vec [80.42%], `4,381` at 10 b/vec [5.31%], `11,762` at 12 b/vec [14.27%]), `float8_e4m3fn` group-128 scales |
| Retained dense, attention, router, latent, embed, `lm_head`, vision (`2,748` tensors) | `retained-model-00001..00096-of-000096.safetensors` + `model.safetensors.index.json` | `106.88 GiB` | Stored in BF16/FP32 on disk; `config.json` declares `mixed_nvfp4_mxfp8` serving map (`nvfp4_46` on KDA QKV/output, Layer 0 MLP, shared experts; `mxfp8` on KDA gate, MLA/DSA projections, routed latents, vision; `bf16` on KDA decay/forget, routers, indexers, embeddings, `lm_head`) |
| Total repository weights | `188` safetensors files (`96` retained + `92` E8 layers) | **`470.76 GiB`** | TP=5 asymmetric intermediate splits `[624, 624, 608, 592, 624]`, absorbed `routed_expert_norm` (`latent_norm_absorbed: true`) |

## Distribution Fidelity (Full-Vocabulary IEEE-754 FP64 KL Divergence)

Measured against full-vocabulary (`163,840`-token) reference logits from [`brandonmusic/Kimi-K3.1-Pro-Teacher-Logits`](https://huggingface.co/datasets/brandonmusic/Kimi-K3.1-Pro-Teacher-Logits) (revision `9de5cfc26d9bbd0550ae45a487e717dcc565a3a6`), produced from unmodified `moonshotai/Kimi-K3.1-Pro` (revision `80aff651e9b2d2f5b9f70f92a0a7a77054418e16`). Every token position is evaluated in IEEE-754 `float64` over the full vocabulary (`KL(P_ref || Q_quant)` in nats; row `t` predicts token `t + 1`; one sequence per forward; zero non-finite values across all 2,096,512 scored positions). Both the primary equal-11 domain average and the raw unweighted full-window mean are reported below.

### Sealed Panel Summary (`128 x 8,192` Windows and `512 x 2,048` Fresh Cuts)

Evaluated at the declared `mixed_nvfp4_mxfp8` serving precision (mixed NVFP4-4/6 + MXFP8 + BF16 dense, 1.1480 bpw E8 -> FP4 routed experts):

| Split | Scored Positions | **Equal-11 Domain Mean KLD** | Raw Full-Window Mean KLD (`95% CI`) | Median | p90 | p99 | p99.9 | Top-1 Agreement | Assistant KLD (`nKL` / Top-1) | Prompt KLD | Assistant High-Entropy (`H >= 1.0`) KLD / Top-1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `windows-8192/` (`128 x 8K`) | `1,048,448` | **`0.394126`** | `0.438628` `[0.3555, 0.5244]` | `0.0268` | `1.4409` | `5.6677` | `9.3263` | `81.32%` | `0.049463` (`0.0658` / `92.55%`) | `1.074113` | `0.114160` / `80.50%` |
| `cuts-2048/` (`512 x 2K`) | `1,048,064` | **`0.288510`** | `0.306446` `[0.2770, 0.3365]` | `0.0331` | `0.7313` | `4.6036` | `8.2453` | `82.98%` | `0.073911` (`0.0874` / `90.54%`) | `0.415274` | `0.156133` / `77.43%` |

### Per-Domain Breakdown (`11` Domains, `mixed_nvfp4_mxfp8` Serving Precision)

| Domain | `8K` All-Token KLD | `8K` Assistant KLD | `8K` Assistant Top-1 | `2K` All-Token KLD | `2K` Assistant KLD | `2K` Assistant Top-1 |
|---|---:|---:|---:|---:|---:|---:|
| Agentic tool use (`agentic`) | `1.294280` | `0.057495` | `92.88%` | `0.769026` | `0.079873` | `91.02%` |
| SWE agent trajectories (`swe`) | `1.119755` | `0.067133` | `94.53%` | `0.576470` | `0.111569` | `91.51%` |
| Math (`math`) | `0.137076` | `0.035292` | `94.76%` | `0.148558` | `0.058053` | `93.31%` |
| Science (`science`) | `0.194286` | `0.050593` | `92.88%` | `0.185674` | `0.072660` | `90.81%` |
| Competitive programming (`code`) | `0.135451` | `0.033661` | `92.53%` | `0.148640` | `0.055692` | `91.23%` |
| Instruction following / chat (`chat_if`) | `0.095102` | `0.057402` | `90.84%` | `0.093840` | `0.070056` | `89.51%` |
| Multilingual (`multilingual`) | `0.281051` | `0.063461` | `90.42%` | `0.277342` | `0.089738` | `89.53%` |
| Long-context transduction (`longctx`) | `0.169126` | `0.005373` | `99.73%` | `0.058977` | `0.011577` | `87.20%` |
| Safety (`safety`) | `0.252750` | `0.091811` | `87.63%` | `0.241986` | `0.103158` | `86.69%` |
| Pretraining web text (`pretrain`) | `0.496468` | `—` | `—` | `0.503881` | `—` | `—` |
| Legal text (`legal`) | `0.160041` | `—` | `—` | `0.169217` | `—` | `—` |

### Public `41 x 2,048` KindlingAI Held-Out Panel (`83,927` Positions)

Scored in exact IEEE-754 `float64` against full-vocabulary SGLang reference logits from unmodified `moonshotai/Kimi-K3.1-Pro` (revision `80aff651e9b2d2f5b9f70f92a0a7a77054418e16`); teacher parity self-check on `cuts-2048/eval2k-000.safetensors` recorded `mean KL = 0.0`, `max KL = 0.0`, and `100.00%` Top-1 agreement.

| Dense Precision Mode | Mean KLD (`95% CI`) | Median | p90 | p99 | p99.9 | Top-1 Agreement | Normalized KLD (`sum KL / sum H`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `mixed_nvfp4_mxfp8` (declared serving default) | **`0.373855`** `[0.3024, 0.4498]` | `0.0717` | `0.9529` | `4.5886` | `8.1401` | `79.70%` | `0.3310` |
| `bf16` (stored unquantized dense shards) | **`0.367171`** `[0.2959, 0.4431]` | `0.0678` | `0.9327` | `4.5830` | `8.1108` | `80.10%` | `0.3251` |

| KindlingAI Source | `mixed_nvfp4_mxfp8` KLD | `bf16` Dense KLD |
|---|---:|---:|
| `code` | `0.337228` | `0.329754` |
| `de` | `0.355386` | `0.346351` |
| `es` | `0.232027` | `0.226222` |
| `fr` | `0.266687` | `0.259735` |
| `it` | `0.317971` | `0.311076` |
| `ja` | `0.324753` | `0.316470` |
| `prose` | `0.479912` | `0.471942` |
| `pt` | `0.285177` | `0.277303` |
| `reasoning` | `0.076513` | `0.072110` |
| `structured` | `0.494356` | `0.496593` |
| `zh` | `0.671200` | `0.661066` |

### Serving Dense Precision Impact (`16 x 8K` + `16 x 2K` 11-Domain Subset)

Because the retained non-routed shards are stored on disk in BF16/FP32, runtimes can either apply the declared `mixed_nvfp4_mxfp8` serving map or retain BF16 dense projections. On the 11-domain 16-window subset, `mixed_nvfp4_mxfp8` adds `+0.010901` nats to `8K` equal-11 KLD (`0.432245` vs `0.421344`) and `+0.004461` nats to `2K` equal-11 KLD (`0.226081` vs `0.221620`).

## Serving & Capability Verification (Flare v0.7.1, Pure-VRAM TP=5 / DCP=5)

Verified end-to-end under unpinned default sampling (no `temperature=0`) on five NVIDIA RTX PRO 6000 Blackwell (SM120) GPUs using Flare `v0.7.1` (`--autotune-effort off`, `433.3 GiB` fixed GPU VRAM, `0.0 GiB` host/NVMe weight offload, `DFlash2 W=8` speculative decoding, `1,048,320` max sequence length). Active GPU VRAM holds **`1,073,920` KV tokens** (`21.1 GiB`, `1,678` pages across `DCP=5`), backed by a `112.0 GiB` Tier-2 Host RAM ZKV1-compressed prefix cache (`10,637` slots: `6.81M` raw / `~9–11M` ZKV1-compressed KV token capacity). Raw JSON receipts are archived in [`brandonmusic/Kimi-K3.1-Pro-QAD-Teacher-Shards`](https://huggingface.co/datasets/brandonmusic/Kimi-K3.1-Pro-QAD-Teacher-Shards/tree/main/eval_receipts/flare_tp5_run8_opt_20261208) (`eval_receipts/flare_tp5_run8_opt_20261208/` and `eval_receipts/flare_tp5_baseline_20261207/`).

### Serving Throughput (`llm-inference-bench v0.9.2`, Flare `v0.7.1`, `--autotune-effort off`)

| Workload | Metric | Measured Result |
|---|---|---|
| Cold Prefill (`C=1`) | Client tok/s (`8k / 64k / 128k / 256k`) | **`1,960` / `2,004` / `1,972` / `1,902.5` tok/s** |
| Sustained Decode (`ctx=0`, `DFlash2 W=8`) | Aggregate tok/s (`C=1 / C=2 / C=4 / C=8`) | **`93.7` / `150.1` / `210.9` / `284.4` tok/s** |
| Single-File HTML Tetris (`reasoning_effort="max"`, `5` runs, `max_tokens=8192`) | Median / Best tok/s | **`108.89` / `109.96` tok/s** (`0` CJK, `2.507` tok/round DFlash2) |
| Single-File HTML Tetris (`reasoning_effort="low"`, `5` runs, `max_tokens=8192`) | Median / Best tok/s | **`137.27` / `158.26` tok/s** (`5/5` valid HTML, `0` CJK, `3.278` tok/round DFlash2) |
| Concurrent KLC Benchmarks (`C=5`, `5x` each) | Aggregate generation tok/s (`lavd-test` / `estonia` / `hotel-lights`) | **`73.3` / `64.2` / `60.6` tok/s** |
| Coding Peak (Sieve of Eratosthenes, `5` runs, `max_tokens=8192`) | Median / Best tok/s | **`181.84` / `200.66` tok/s** (`5/5` stop, `0` CJK) |
| Tier-2 Host RAM ZKV1 Prefix-Cache Restore (`123,031` prompt tokens evicted from VRAM) | End-to-end TTFT / Net restore overhead / Bandwidth | **`691.9 ms`** (`~130 ms` net vs `561.7 ms` VRAM hit; **`122,902`** tokens / **`2.52 GiB`** restored at **`13.12 GB/s`**, exact code match) |

### Capability & Long-Context Suite (`55 / 55` = `100.0%` Cumulative, `0` Server Errors)

Verified across two independent pure-VRAM Flare `TP=5 / DCP=5` evaluation suites (`20 / 20 = 100.0%` on Flare `v0.7.1` across `3,038,780` prefill + `374,943` generated tokens, plus `35 / 35 = 100.0%` on Flare `v0.7.0` across `2,506,482` prefill + `416,730` generated tokens; `flare_requests_failed_total = 0`):

| Evaluation | Flare `v0.7.1` Suite | Cumulative Total (`v0.7.0` + `v0.7.1`) | Notes |
|---|---:|---:|---|
| `lavd-test` (`C=5`) | **`5 / 5` (`100.0%`) EXACT** | **`15 / 15` (`100.0%`) EXACT** | `0` fail, `0` `max_tokens` hits; `73.3 tok/s` agg (`69.3%` DFlash2 accept) |
| `estonia` (`C=5`) | **`5 / 5` (`100.0%`) PASS** | **`15 / 15` (`100.0%`) PASS** | `0` decoy, `0` fail; `64.2 tok/s` agg |
| `hotel-lights` (`C=5`) | **`5 / 5` (`100.0%`) EXACT** | **`15 / 15` (`100.0%`) EXACT** | `0` fail, `0` `max_tokens` hits; `60.6 tok/s` agg |
| `256k` Needle-in-a-Haystack (`5%`, `25%`, `50%`, `75%`, `95%`) | **`5 / 5` (`100.0%`) PASS** | **`10 / 10` (`100.0%`) PASS** | `262,138` prompt tokens (`262,071` cold); `1,902.5 tok/s` mean cold prefill, `146.3 tok/s` mean decode at `256k` |

## Credits

- **Base model:** [Moonshot AI](https://huggingface.co/moonshotai) — `moonshotai/Kimi-K3.1-Pro` (revision `80aff651e9b2d2f5b9f70f92a0a7a77054418e16`, Kimi K3.1-Pro License in [LICENSE](LICENSE)).
- **GPU kernels:** `b12x` by Luke Alonso (`github.com/lukealonso/b12x`, mirror `local-inference-lab/b12x`), with Martin Vit and contributors (Apache-2.0).
- **Serving and runtime stack:** Hyperflare / Flare (`NVIDIA/hyperflare-inference`, `local-inference-lab/hyperflare-recipes`, Apache-2.0) by NVIDIA, Local Inference Lab, and Luke Alonso; [FlashInfer](https://github.com/flashinfer-ai/flashinfer) (Apache-2.0); and [SGLang](https://github.com/sgl-project/sglang) (Apache-2.0).
- **Quantization lineage:** E8 lattice vector quantization inspired by QuIP# (Tseng, Chee, Sun, Kuleshov, De Sa, ICML 2024), QTIP (Tseng, Sun, Hou, De Sa, NeurIPS 2024), and ExLlamaV3 / EXL3 by turboderp and contributors (MIT); FP4-operand lattice and trellis register-decode path inspired by Luke Alonso's KQuant/QSRT and `b12x`.
- **Evaluation data:** Full-vocabulary FP64 KLD reference logits from [`brandonmusic/Kimi-K3.1-Pro-Teacher-Logits`](https://huggingface.co/datasets/brandonmusic/Kimi-K3.1-Pro-Teacher-Logits) (revision `9de5cfc26d9bbd0550ae45a487e717dcc565a3a6`), derived from public NVIDIA Nemotron datasets (`nvidia/Nemotron-SFT-Agentic-v2`, `nvidia/Nemotron-SFT-Math-v4`, `nvidia/Nemotron-SFT-Science-v2` CC-BY-SA-4.0, `nvidia/Nemotron-SFT-Competitive-Programming-v2`, `nvidia/Nemotron-SFT-Instruction-Following-Chat-v3`, `nvidia/Nemotron-SFT-Multilingual-v2`, `nvidia/Nemotron-SFT-Long-Context-Transduction-v1` OpenMDW-1.1, `nvidia/Nemotron-SFT-Safety-v2`, `nvidia/Nemotron-Pretraining-Legal-v1` CC-BY-4.0, `nvidia/Nemotron-Pretraining-Dataset-sample` under the NVIDIA Open Data License Agreement) and Nebius (`nebius/SWE-agent-trajectories`, CC-BY-4.0), plus the public 41 x 2,048 KindlingAI held-out panel.
