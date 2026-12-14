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
  - flare
  - hyperflare
  - gb202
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

## Prepared Hyperflare (`flare`) Checkpoint (`gb202` Revision)

![Kimi-K3.1-Pro E8 1.15 bpw Autotuned Flare Speed Summary](assets/flare_kimi31_speed_tui.png)

This repository publishes a signed, ready-to-run **Hyperflare (Flare) `gb202` runtime package** (`gb202-tp5-202612131435`) on the [`gb202` branch](https://huggingface.co/brandonmusic/Kimi-K3.1-Pro-E8-1.15bpw/tree/gb202) (`420 GiB`, `491` files) for **five NVIDIA RTX PRO 6000 Blackwell (SM120, 96 GB) GPUs** (`TP=5 / DCP=5`, pure-VRAM, zero weight offload, zero expert pruning across all 82,432 routed experts). Exported with full `b12x` kernel autotuning (`--autotune-effort default`, `9,498` measured candidates across dense, MoE, attention, PCIe collectives, fused row-reduction epilogues, and sparse candidate selection), it supports `8` concurrent requests, `1,048,320`-token context, MoonViT vision (`4` concurrent image requests), DFlash2 speculative decoding (`7` draft tokens, `MXFP8` draft body), and `128 GiB` host RAM ZKV1 prefix-cache offload (`1,128,320` active GPU VRAM KV tokens plus `6.81M` raw / `~9–11M` ZKV1 host KV tokens). Use `CUDA_DEVICE_MAX_CONNECTIONS=32` on Flare `v0.7.1–v0.7.4` (defaulted automatically on `v0.7.5+`).

```sh
hf download brandonmusic/Kimi-K3.1-Pro-E8-1.15bpw \
  --revision gb202 --local-dir ./kimi31-e8-1.15bpw-flare
mkdir -p flare-state

ulimit -l unlimited
CUDA_DEVICE_MAX_CONNECTIONS=32 flare run ./kimi31-e8-1.15bpw-flare/model.safetensors \
  --publisher-keys ./kimi31-e8-1.15bpw-flare/publisher.json \
  --trust-store ./flare-state/trust.toml \
  --gpus 0,1,2,3,4 \
  --host 127.0.0.1 --port 8000 \
  --served-model-name Kimi-K3.1-Pro \
  --memory-limit -1536M \
  --prefix-cache-memory 128G \
  --lossless-kv-compression cpu
```

See the [`gb202` platform card](https://huggingface.co/brandonmusic/Kimi-K3.1-Pro-E8-1.15bpw/blob/gb202/README.md) for prepared settings, hardware notes, and `publisher.json` signature verification details.

### Four-GPU Tiered RAM Offload Revision (`gb202-tp4-offload`)

For **four NVIDIA RTX PRO 6000 Blackwell (SM120, 96 GB) GPUs plus host RAM**, the [`gb202-tp4-offload` branch](https://huggingface.co/brandonmusic/Kimi-K3.1-Pro-E8-1.15bpw/tree/gb202-tp4-offload) publishes a signed zero-requantization **TP=4 / DCP=4 tiered VRAM+RAM offload package** (`gb202-tp4-202612132237`, `424.64 GiB`, `501` files, `13,907` autotuned candidates). All 82,432 routed MoE experts (`372.27 GiB` as 4 KiB-aligned external extents across asymmetric `752 / 752 / 752 / 848` rank splits) are repacked losslessly from the `TP=5` checkpoint without modifying quantized weights, keeping non-routed fixed VRAM at `15.67–15.68 GiB` per GPU (`62.7 GiB` total) and supporting `16` concurrent requests, `1,048,576`-token context, MoonViT vision (`4` concurrent image requests), DFlash2 speculative decoding (`5` draft tokens, `widths 1, 6`, `MXFP8` draft body), and a learned 91-layer `ShadowRecurDepthAttn` prefetch predictor with 92-layer knapsack VRAM prioritization.

Measured on 4x RTX PRO 6000 Blackwell (`--pool-vram 64G` = `256.00 GiB` hot VRAM pool holding `68.8%` of routed experts + `--pool-ram 412G` = `372.27 GiB` pinned RAM holding `100%` of extents + `2,330,112` active GPU KV tokens + `14.0 GiB` `ZKV1` host prefix cache, default sampling `temperature = 1.0`, `top_p = 0.95`, `0` server errors): cold prefill `1,090 / 1,110 / 1,101 / 1,087 tok/s` across `8k / 32k / 64k / 128k` (peak `95.4 GB/s` PCIe Gen5 DMA), sustained `0k` decode `40.4 / 87.6 / 100.9 / 139.2 / 194.4 tok/s` across `C=1 / 2 / 4 / 8 / 16` (`973 W` avg GPU), and sustained `32k` decode `47.9 / 117.9 / 127.7 tok/s` across `C=1 / 4 / 8` (`988 W` avg GPU).

```sh
hf download brandonmusic/Kimi-K3.1-Pro-E8-1.15bpw   --revision gb202-tp4-offload --local-dir ./kimi31-e8-1.15bpw-flare-tp4
mkdir -p flare-state

ulimit -l unlimited
CUDA_DEVICE_MAX_CONNECTIONS=32 flare run ./kimi31-e8-1.15bpw-flare-tp4/model.safetensors   --publisher-keys ./kimi31-e8-1.15bpw-flare-tp4/publisher.json   --trust-store ./flare-state/trust.toml   --gpus 0,1,2,3   --host 127.0.0.1 --port 8000   --served-model-name Kimi-K3.1-Pro   --memory-limit -1536M   --pool-vram 64G   --pool-ram 412G   --prefix-cache-memory 16G   --lossless-kv-compression cpu
```

See the [`gb202-tp4-offload` platform card](https://huggingface.co/brandonmusic/Kimi-K3.1-Pro-E8-1.15bpw/blob/gb202-tp4-offload/README.md) for complete TP=4 settings, pool sizing guidance, and measurements.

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

![Kimi-K3.1-Pro E8 1.15 bpw Prompt vs. Assistant KLD Anatomy (128 x 8,192 Windows)](assets/kld_prompt_vs_assistant_8k.png)

Measured against full-vocabulary (`163,840`-token) reference logits from [`brandonmusic/Kimi-K3.1-Pro-Teacher-Logits`](https://huggingface.co/datasets/brandonmusic/Kimi-K3.1-Pro-Teacher-Logits) (revision `9de5cfc26d9bbd0550ae45a487e717dcc565a3a6`), produced from unmodified `moonshotai/Kimi-K3.1-Pro` (revision `80aff651e9b2d2f5b9f70f92a0a7a77054418e16`). Every token position is evaluated in IEEE-754 `float64` over the full vocabulary (`KL(P_ref || Q_quant)` in nats; row `t` predicts token `t + 1`; one sequence per forward; zero non-finite values across all 2,096,512 scored positions). Both the canonical equal-11 domain average and the raw unweighted full-window mean are reported alongside the Prompt vs. Assistant span decomposition below.

### Why All-Token Headline KLD Overstates Generation Drift

Across the `1,048,448` scored `8K` positions (`windows-8192/`), ungenerated prompt spans (`398,204` positions, `38.0%`) average **`1.074113` nats** (`62.99%` Top-1, `0.6040` `nKL`) and account for **`93.01%`** of total KL divergence mass. Generated assistant spans (`650,244` positions, `62.0%`) average **`0.049463` nats** (**`21.7x` lower**, `92.55%` Top-1 agreement, `0.0658` normalized KLD `sum KL / sum H`) and account for **`6.99%`** of total KL mass. The largest all-token values sit in `agentic` (`1.294280` all-token: `1.891368` prompt vs. **`0.057495`** assistant, `32.9x` lower) and `swe` (`1.119755` all-token: `1.363922` prompt vs. **`0.067133`** assistant, `20.3x` lower), where multi-kilotoken tool logs and repository dumps dominate prompt positions that are prefilled into KV state rather than sampled from `lm_head`. Across all nine conversational domains on `8K`, Assistant KLD remains between **`0.005373`** (`longctx`) and **`0.091811`** (`safety`), with `0.033661` on competitive programming (`code`) and `0.035292` on mathematics (`math`). The same pattern holds on `cuts-2048/` (`92.31%` of total KL mass on prompt spans at `0.415274` nats vs. **`0.073911`** assistant, `5.6x` lower, `90.54%` Top-1).

### Sealed Panel Summary (`128 x 8,192` Windows and `512 x 2,048` Fresh Cuts)

Evaluated at the declared `mixed_nvfp4_mxfp8` serving precision (mixed NVFP4-4/6 + MXFP8 + BF16 dense, 1.1480 bpw E8 -> FP4 routed experts):

| Split | Scored Positions | **Equal-11 Domain Mean KLD** | Raw Full-Window Mean KLD (`95% CI`) | Median | p90 | p99 | p99.9 | Top-1 Agreement | **Assistant KLD (`nKL` / Top-1)** | Prompt KLD (Top-1) | Assistant High-Entropy (`H >= 1.0`) KLD / Top-1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `windows-8192/` (`128 x 8K`) | `1,048,448` | **`0.394126`** | `0.438628` `[0.3555, 0.5244]` | `0.0268` | `1.4409` | `5.6677` | `9.3263` | `81.32%` | **`0.049463`** (`0.0658` / `92.55%`) | `1.074113` (`62.99%`) | `0.114160` / `80.50%` |
| `cuts-2048/` (`512 x 2K`) | `1,048,064` | **`0.288510`** | `0.306446` `[0.2770, 0.3365]` | `0.0331` | `0.7313` | `4.6036` | `8.2453` | `82.98%` | **`0.073911`** (`0.0874` / `90.54%`) | `0.415274` (`79.44%`) | `0.156133` / `77.43%` |

### Assistant Entropy-Stratified Fidelity (`8K` and `2K`)

Stratifying generated assistant positions by teacher Shannon entropy `H(P_ref)` confirms that low Assistant KLD is not confined to predictable syntax or formatting tokens. On the hardest branching tokens (`H >= 1.0` nats, representing `32.70%` of all `8K` assistant positions with mean teacher entropy `1.8752` nats), KLD stays at **`0.114160` nats** (`80.50%` Top-1, **`0.0609`** normalized KLD):

| Split | Entropy Bucket (`H(P_ref)`) | Assistant Positions | Share | Mean Teacher `H` | **Assistant KLD** | Normalized KLD (`nKL`) | Top-1 Agreement |
|---|---|---:|---:|---:|---:|---:|---:|
| `windows-8192/` (`8K`) | Low (`H < 0.1`) | `298,123` | `45.85%` | `0.0199` | **`0.004552`** | `0.2292` | `99.95%` |
| `windows-8192/` (`8K`) | Mid (`0.1 <= H < 1.0`) | `139,521` | `21.46%` | `0.6046` | **`0.046841`** | `0.0775` | `95.09%` |
| `windows-8192/` (`8K`) | High (`H >= 1.0`) | `212,600` | `32.70%` | `1.8752` | **`0.114160`** | `0.0609` | `80.50%` |
| `cuts-2048/` (`2K`) | Low (`H < 0.1`) | `140,952` | `42.19%` | `0.0232` | **`0.008790`** | `0.3796` | `99.86%` |
| `cuts-2048/` (`2K`) | Mid (`0.1 <= H < 1.0`) | `72,678` | `21.75%` | `0.6030` | **`0.063885`** | `0.1060` | `94.18%` |
| `cuts-2048/` (`2K`) | High (`H >= 1.0`) | `120,498` | `36.06%` | `1.9529` | **`0.156133`** | `0.0799` | `77.43%` |

### Per-Domain Breakdown: `128 x 8,192` Sealed Windows (`mixed_nvfp4_mxfp8`)

| Domain | All-Token KLD | Prompt KLD (Top-1) | **Assistant KLD** | Prompt / Asst | Asst Top-1 | Asst `nKL` | Asst `H >= 1.0` KLD / Top-1 (`n`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Agentic tool use (`agentic`) | `1.294280` | `1.891368` (`44.19%`) | **`0.057495`** | `32.9x` | `92.88%` | `0.0899` | `0.157482` / `78.68%` (`14,051`) |
| SWE agent trajectories (`swe`) | `1.119755` | `1.363922` (`56.49%`) | **`0.067133`** | `20.3x` | `94.53%` | `0.1491` | `0.282439` / `75.90%` (`3,328`) |
| Math (`math`) | `0.137076` | `1.085858` (`60.25%`) | **`0.035292`** | `30.8x` | `94.76%` | `0.0736` | `0.109566` / `80.44%` (`29,085`) |
| Science (`science`) | `0.194286` | `1.039589` (`59.27%`) | **`0.050593`** | `20.5x` | `92.88%` | `0.0792` | `0.120567` / `80.09%` (`24,252`) |
| Competitive programming (`code`) | `0.135451` | `0.939104` (`61.61%`) | **`0.033661`** | `27.9x` | `92.53%` | `0.0411` | `0.065680` / `83.19%` (`33,344`) |
| Instruction following / chat (`chat_if`) | `0.095102` | `0.613469` (`71.97%`) | **`0.057402`** | `10.7x` | `90.84%` | `0.0556` | `0.109007` / `80.68%` (`59,014`) |
| Multilingual (`multilingual`) | `0.281051` | `0.973095` (`63.22%`) | **`0.063461`** | `15.3x` | `90.42%` | `0.0585` | `0.109405` / `81.63%` (`35,181`) |
| Long-context transduction (`longctx`) | `0.169126` | `0.316519` (`84.92%`) | **`0.005373`** | `58.9x` | `99.73%` | `0.4425` | `0.999807` / `38.89%` (`90`) |
| Safety (`safety`) | `0.252750` | `0.605848` (`71.24%`) | **`0.091811`** | `6.6x` | `87.63%` | `0.0957` | `0.171511` / `74.65%` (`14,255`) |
| Pretraining web text (`pretrain`, prompt-only) | `0.496468` | `0.496468` (`76.50%`) | N/A | N/A | N/A | N/A | N/A |
| Legal text (`legal`, prompt-only) | `0.160041` | `0.160041` (`86.37%`) | N/A | N/A | N/A | N/A | N/A |

### Per-Domain Breakdown: `512 x 2,048` Fresh Cuts (`mixed_nvfp4_mxfp8`)

| Domain | All-Token KLD | Prompt KLD (Top-1) | **Assistant KLD** | Prompt / Asst | Asst Top-1 | Asst `nKL` | Asst `H >= 1.0` KLD / Top-1 (`n`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Agentic tool use (`agentic`) | `0.769026` | `1.013962` (`64.20%`) | **`0.079873`** | `12.7x` | `91.02%` | `0.0984` | `0.186754` / `77.03%` (`13,872`) |
| SWE agent trajectories (`swe`) | `0.576470` | `0.675289` (`76.18%`) | **`0.111569`** | `6.1x` | `91.51%` | `0.1835` | `0.266883` / `73.68%` (`4,206`) |
| Math (`math`) | `0.148558` | `0.220918` (`87.64%`) | **`0.058053`** | `3.8x` | `93.31%` | `0.1031` | `0.166894` / `77.58%` (`16,533`) |
| Science (`science`) | `0.185674` | `0.302505` (`82.19%`) | **`0.072660`** | `4.2x` | `90.81%` | `0.0943` | `0.157268` / `77.32%` (`17,139`) |
| Competitive programming (`code`) | `0.148640` | `0.163462` (`86.93%`) | **`0.055692`** | `2.9x` | `91.23%` | `0.0616` | `0.107041` / `81.40%` (`5,641`) |
| Instruction following / chat (`chat_if`) | `0.093840` | `0.114143` (`87.03%`) | **`0.070056`** | `1.6x` | `89.51%` | `0.0605` | `0.121479` / `80.10%` (`32,588`) |
| Multilingual (`multilingual`) | `0.277342` | `0.388793` (`79.07%`) | **`0.089738`** | `4.3x` | `89.53%` | `0.0920` | `0.171076` / `78.05%` (`15,299`) |
| Long-context transduction (`longctx`) | `0.058977` | `0.071611` (`76.74%`) | **`0.011577`** | `6.2x` | `87.20%` | `0.0231` | `0.042129` / `51.08%` (`2,232`) |
| Safety (`safety`) | `0.241986` | `0.437046` (`75.65%`) | **`0.103158`** | `4.2x` | `86.69%` | `0.0994` | `0.182624` / `74.38%` (`12,988`) |
| Pretraining web text (`pretrain`, prompt-only) | `0.503881` | `0.503881` (`75.98%`) | N/A | N/A | N/A | N/A | N/A |
| Legal text (`legal`, prompt-only) | `0.169217` | `0.169217` (`85.67%`) | N/A | N/A | N/A | N/A | N/A |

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

## Serving & Capability Verification (Hyperflare, Pure-VRAM TP=5 / DCP=5)

Verified end-to-end under unpinned default sampling (`temperature = 1.0`, `top_p = 0.95`, no `temperature = 0`) on five NVIDIA RTX PRO 6000 Blackwell (SM120) GPUs serving the autotuned `gb202-tp5-202612131435` package (`430.1 GiB` fixed GPU VRAM, `0.0 GiB` weight offload, `--memory-limit -1536M` giving `22.0 GiB` / `1,128,320` active GPU KV tokens + `--prefix-cache-memory 128G --lossless-kv-compression cpu` giving `112.0 GiB` / `10,637` host prefix-cache slots = `6.81M` raw / `~9–11M` ZKV1-compressed KV tokens; GPUs 0, 2, 3 Max-Q at `300 W`, `+6000 MHz` mem, `+250 MHz` GPC; GPUs 1, 4 Workstation at `450 W`, `+6000 MHz` mem, `+150 MHz` GPC). All 470 weight shards (`418.64 GiB`) are SHA-256 identical to `gb202-tp5-202612090047`.

### Serving Throughput (`llm-inference-bench v0.9.2`, Autotuned `gb202-tp5-202612131435`)

| Workload | Metric | Measured Result |
|---|---|---|
| Cold Prefill (`C=1`, `gb202-tp5-202612131435`) | Client tok/s (`8k / 64k / 128k`) | **`2,813` / `3,016` / `2,910` tok/s** (`2.91s` / `21.73s` / `45.03s` TTFT; prior `133k` scout: `2,807 tok/s`) |
| Sustained Decode (`ctx=0`, `DFlash2 W=8`, `gb202-tp5-202612131435`) | Aggregate tok/s (`C=1 / C=2 / C=4 / C=8`) | **`102.7` / `154.3` / `248.7` / `325.7` tok/s** |
| Verification Step Latency (`ctx=0`, `DFlash2 W=8`, `gb202-tp5-202612131435`) | Mean ms/step (`C=1 / C=2 / C=4 / C=8`) | **`20.44` / `23.40` / `32.88` / `48.44` ms** (`97.8` / `170.9` / `243.3` / `330.3 tok/s` at `2.0` accept) |
| Single-File HTML Tetris (`reasoning_effort="none"`, `5` runs, `gb202-tp5-202612131435`) | Median / Best tok/s | **`217.57` / `221.97` tok/s** (`5/5` valid HTML, `0` reasoning tokens, `0` CJK, `0` errors) |
| Agentic Multi-Turn & Tool Suite (`gb202-tp5-202612131435`, streamed) | `agentic_suite.py` (`3` trials x `8` cases) | **`24 / 24` (`100.0%`) PASS** (`3/3` tool calls on all `5` tool cases; `0` HTTP/stream errors) |
| `BFCL v4` Verification Slice (`gb202-tp5-202612131435`, `temp=1.0`, `C=8`) | `multiple` / `live_simple` / `irrelevance` | **`88.50%`** (`200`) / **`80.62%`** (`258`) / **`84.58%`** (`240`); **`0`** inference errors, **`0`** HTTP `500`s |
| Single-File HTML Tetris (`reasoning_effort="low"` / `"max"`, `5` runs, prior identical-weight build) | Median / Best tok/s | `137.27` / `158.26 tok/s` (`low`); `108.89` / `109.96 tok/s` (`max`) |
| Concurrent KLC Benchmarks (`C=5`, `5x` each, `gb202-tp5-202612090047`) | Aggregate generation tok/s (`lavd-test` / `estonia` / `hotel-lights`) | **`74.6` / `67.8` / `59.9` tok/s** (`73.9` / `66.8` / `59.7` mean per-request tok/s) |
| Tier-2 Host RAM ZKV1 Prefix-Cache Restore (`123,031` prompt tokens evicted from VRAM) | End-to-end TTFT / Net restore overhead / Bandwidth | **`691.9 ms`** (`~130 ms` net vs `561.7 ms` VRAM hit; **`122,902`** tokens / **`2.52 GiB`** restored at **`13.12 GB/s`**, exact code match) |

### Capability & Long-Context Suite (`80 / 80` = `100.0%` Cumulative Through `1.032M` Context)

Verified under default sampling (`temperature = 1.0`, `top_p = 0.95`, never `temperature = 0`) on five NVIDIA RTX PRO 6000 Blackwell (SM120) GPUs running stock **Flare `v0.7.1`** (`a2606642`) serving `gb202-tp5-202612090047` (plus prior `v0.7.0` and `v0.7.1` suites for cumulative `lavd-test`, `estonia`, `hotel-lights`, and `256k` needle):

| Evaluation | Published `gb202-tp5-202612090047` | Cumulative Total (`v0.7.0` + `v0.7.1`) | Notes |
|---|---:|---:|---|
| `lavd-test` (`C=5`) | **`5 / 5` (`100.0%`) EXACT** | **`20 / 20` (`100.0%`) EXACT** | `0` fail, `0` `max_tokens` hits; `74.6 tok/s` agg |
| `estonia` (`C=5`) | **`5 / 5` (`100.0%`) PASS** | **`20 / 20` (`100.0%`) PASS** | `0` decoy, `0` fail; `67.8 tok/s` agg, `2,807 tok/s` `133k` prefill scout |
| `hotel-lights` (`C=5`) | **`5 / 5` (`100.0%`) EXACT** | **`20 / 20` (`100.0%`) EXACT** | `0` fail, `0` `max_tokens` hits; `59.9 tok/s` agg |
| `256k` Needle-in-a-Haystack (`5%`, `25%`, `50%`, `75%`, `95%`) | *(validated on prior `v0.7.1` & `v0.7.0`)* | **`10 / 10` (`100.0%`) PASS** | `262,138` prompt tokens (`262,071` cold); `1,902.5 tok/s` mean cold prefill, `146.3 tok/s` mean decode |
| `512k` Needle-in-a-Haystack (`5%`, `25%`, `50%`, `75%`, `95%`) | **`5 / 5` (`100.0%`) PASS** | **`5 / 5` (`100.0%`) PASS** | `524,281` prompt tokens (`524,214` cold); **`2,470.13 tok/s`** mean cold prefill (`210.2–213.0s` TTFT), **`134.68 tok/s`** mean decode |
| **`1M` Needle-in-a-Haystack** (`5%`, `25%`, `50%`, `75%`, `95%`) | **`5 / 5` (`100.0%`) PASS** | **`5 / 5` (`100.0%`) PASS** | `1,032,201` prompt tokens (`1,032,134` cold, `98.5%` of `1,048,320` limit; `99.80%` DSA sparse pruning); **`2,098.03 tok/s`** mean cold prefill (`490.9–493.2s` TTFT), **`125.91 tok/s`** mean decode; `0` KV or ZKV1 errors |

### Reasoning Accuracy & Tool-Calling Verification (`gb202-tp5-202612090047`, Stock Flare `v0.7.1`, `temperature = 1.0`)

Measured on the published `gb202-tp5-202612090047` package under default sampling (`temperature = 1.0`, `top_p = 0.95`) at `300 W` Max-Q (GPUs 0, 2, 3) and `450 W` Workstation (GPUs 1, 4) during a continuous `6+`-hour `100%`-GPU-utilization soak (`8,811+` requests, `12.3M+` prefill tokens, `3.16M+` generated tokens, `0` OOMs, `0` KV codec failures, `0` host-cache failures):

| Benchmark | Harness & Scope | Score | Details |
|---|---|---:|---|
| **`GSM8K`** | `llm-inference-bench v0.9.2`, `200` pinned test problems (`C=8`, `temp=1.0`, `top_p=0.95`) | **`97.00%` (`194 / 200`)** | Wilson 95% CI `[93.61%, 98.62%]`, `0` `max_tokens` hits, `254` median / `293` mean completion tokens |
| **`MMLU-Pro`** | `llm-inference-bench v0.9.2`, `200` stratified items from `mmlu_pro_1000` (`C=8`, `temp=1.0`, `top_p=0.95`) | **`85.50%` (`171 / 200`)** | Wilson 95% CI `[79.95%, 89.71%]`, `0` `max_tokens` hits, `452` median tokens; `100.0%` Bio (`12/12`), CS (`7/7`), Psych (`13/13`); `95.5%` Math (`21/22`); `95.2%` Physics (`20/21`); `88.9%` Chem (`16/18`); `87.5%` Eng (`14/16`); `85.7%` Biz/Econ/Health (`12/14` each); `80.0%` Other (`12/15`); `66.7%` Hist/Phil; `52.6%` Law (`10/19`) |
| **Agentic Multi-Turn & Tool Suite** | Streamed `agentic_suite.py`, `8` cases x `3` trials (`/v1/chat/completions` + `/v1/responses`, default sampling) | **`24 / 24` (`100.0%`) PASS** | `3/3` valid tool calls on chat round-trip, Responses API round-trip, tool error result, free-text custom `apply_patch`, and parallel tool calls; `0` HTTP or stream errors |
| **`BFCL v4` Non-Live AST** | Unmodified `bfcl-eval` FC (`1,150` AST cases, `temp=1.0`, `C=8`) | **`82.31%`** | `90.00%` `parallel` (`200`), `89.25%` `simple_python` (`400`), `88.50%` `multiple` (`200`), `78.00%` `parallel_multiple` (`200`), `66.00%` `simple_javascript` (`50`), `63.00%` `simple_java` (`100`) |
| **`BFCL v4` Live AST** | Unmodified `bfcl-eval` FC (`1,351` real-world cases, `temp=1.0`, `C=8`) | **`75.87%`** | `79.84%` `live_simple` (`258`), `75.31%` `live_multiple` (`1,053`), `75.00%` `live_parallel` (`16`), `58.33%` `live_parallel_multiple` (`24`) |
| **`BFCL v4` Restraint / Relevance** | Unmodified `bfcl-eval` FC (`1,140` cases, `temp=1.0`, `C=8`) | **`83.26%` Irrel / `68.75%` Rel** | `85.42%` `irrelevance` (`240`), `81.11%` `live_irrelevance` (`884`), `68.75%` `live_relevance` (`16`) |
| **`BFCL v4` Multi-Turn Base** | Unmodified `bfcl-eval` FC (`200` stateful multi-step trajectories, `temp=1.0`, `C=8`) | **`62.00%` (`124 / 200`)** | Stateful multi-turn tool execution under `temperature = 1.0` (`0` failed result rows) |
| **`BFCL v4` Multi-Turn Long Context** | Unmodified `bfcl-eval` FC (`200` long-context stateful trajectories, `temp=1.0`, `C=8`) | **`54.00%` (`108 / 200`)** | `4,041` total BFCL v4 cases scored (`single_turn` + `multi_turn_base` + `multi_turn_long_context`; `miss_func`, `miss_param`, `web_search`, and `memory` not run). Across `8,811` requests, stock Flare `v0.7.1`'s strict XTML parser (`helios/src/output/xtml.rs`) returned `3` transient HTTP `500` errors (`0.034%`) on rare malformed `temp=1.0` XTML emissions, all recovered on client retry (`0` failed BFCL rows) |

## Credits

- **Base model:** [Moonshot AI](https://huggingface.co/moonshotai) — `moonshotai/Kimi-K3.1-Pro` (revision `80aff651e9b2d2f5b9f70f92a0a7a77054418e16`, Kimi K3.1-Pro License in [LICENSE](LICENSE)).
- **GPU kernels:** `b12x` by Luke Alonso (`github.com/lukealonso/b12x`, mirror `local-inference-lab/b12x`), with Martin Vit and contributors (Apache-2.0).
- **Serving and runtime stack:** Hyperflare / Flare (`NVIDIA/hyperflare-inference`, `local-inference-lab/hyperflare-recipes`, Apache-2.0) by NVIDIA, Local Inference Lab, and Luke Alonso; [FlashInfer](https://github.com/flashinfer-ai/flashinfer) (Apache-2.0); and [SGLang](https://github.com/sgl-project/sglang) (Apache-2.0).
- **Quantization lineage:** E8 lattice vector quantization inspired by QuIP# (Tseng, Chee, Sun, Kuleshov, De Sa, ICML 2024), QTIP (Tseng, Sun, Hou, De Sa, NeurIPS 2024), and ExLlamaV3 / EXL3 by turboderp and contributors (MIT); FP4-operand lattice and trellis register-decode path inspired by Luke Alonso's KQuant/QSRT and `b12x`.
- **Evaluation data:** Full-vocabulary FP64 KLD reference logits from [`brandonmusic/Kimi-K3.1-Pro-Teacher-Logits`](https://huggingface.co/datasets/brandonmusic/Kimi-K3.1-Pro-Teacher-Logits) (revision `9de5cfc26d9bbd0550ae45a487e717dcc565a3a6`), derived from public NVIDIA Nemotron datasets (`nvidia/Nemotron-SFT-Agentic-v2`, `nvidia/Nemotron-SFT-Math-v4`, `nvidia/Nemotron-SFT-Science-v2` CC-BY-SA-4.0, `nvidia/Nemotron-SFT-Competitive-Programming-v2`, `nvidia/Nemotron-SFT-Instruction-Following-Chat-v3`, `nvidia/Nemotron-SFT-Multilingual-v2`, `nvidia/Nemotron-SFT-Long-Context-Transduction-v1` OpenMDW-1.1, `nvidia/Nemotron-SFT-Safety-v2`, `nvidia/Nemotron-Pretraining-Legal-v1` CC-BY-4.0, `nvidia/Nemotron-Pretraining-Dataset-sample` under the NVIDIA Open Data License Agreement) and Nebius (`nebius/SWE-agent-trajectories`, CC-BY-4.0), plus the public 41 x 2,048 KindlingAI held-out panel.
