---
base_model: moonshotai/Kimi-K3.1-Pro
base_model_relation: quantized
license: other
license_name: kimi-k3.1-pro
license_link: LICENSE
pipeline_tag: image-text-to-text
tags:
  - flare
  - hyperflare
  - kimi-k3.1
  - e8
  - lattice-quantization
  - fp4
  - nvfp4
  - mxfp8
  - gb202
  - tensor-parallel
  - vision
---

# Kimi-K3.1-Pro E8 1.15 bpw on five RTX PRO 6000 Blackwell GPUs (Flare `gb202`)

Run this prepared **Hyperflare (Flare)** runtime package (`gb202-tp5-202612131435`) on **five NVIDIA SM120 GPUs with 96 GB VRAM each** (`TP=5 / DCP=5`, pure-VRAM, zero weight offload, zero expert pruning across all 82,432 routed MoE experts). It supports **8 concurrent requests**, **DFlash2 speculative decoding (7 draft tokens per round, verification widths 1 and 8)**, **text and MoonViT image input (4 concurrent image requests)**, and a **1,048,320-token per-request context limit**, exported with full `b12x` kernel autotuning (`--autotune-effort default`, 9,498 measured candidates across dense, MoE, attention, PCIe collectives, fused row-reduction epilogues, and sparse candidate selection). Serving runs with zero Python runtime and zero runtime compilation.

Requirements: Linux x86-64 with `flare` (`v0.7.5+` or `v0.7.1–v0.7.4` with `CUDA_DEVICE_MAX_CONNECTIONS=32`), working CUDA peer access across all five SM120 GPUs, `NVreg_EnablePCIERelaxedOrderingMode=1` for PCIe P2P relaxed ordering (`RO=1`), and **420 GiB of local NVMe storage** plus download headroom. Adding `--prefix-cache-memory 128G --lossless-kv-compression cpu` adds a **112.0 GiB CUDA-registered host RAM prefix cache (`10,637` slots = `6.81M` raw / `~9–11M` ZKV1-compressed KV tokens)** alongside **`22.0 GiB` (`1,128,320` tokens, `1,763` pages, `29` shared snapshot slots)** in active GPU VRAM at zero GPU VRAM cost for compression.

This revision contains the `gb202` runtime package (`model.safetensors`, `weights/`, `deployments/`, `publisher.json`, `LICENSE`, `CREDITS.md`). See the [main model card](https://huggingface.co/brandonmusic/Kimi-K3.1-Pro-E8-1.15bpw/blob/main/README.md) for the full-vocabulary FP64 KLD tables, quantization methodology, and complete credits. Keep `model.safetensors`, `weights/`, `deployments/`, and `publisher.json` together.

## Download and run

Using released `flare` (`CUDA_DEVICE_MAX_CONNECTIONS=32` is required on `v0.7.1–v0.7.4` and defaulted automatically on `v0.7.5+`):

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

On first start, Flare verifies the package signatures against `publisher.json`, displays the publisher namespace (`brandonmusic`) and model license (`kimi-k3.1-pro`), and prompts to accept `brandonmusic` into the trust store.

## Prepared settings

| Setting | Value |
|---|---|
| Prepared package | `gb202-tp5-202612131435` (`--autotune-effort default`, 58 graphs, 19,810 kernels, `320 B` stack) |
| Flare runtime compatibility | `flare` (`v0.7.5+`, or `v0.7.1–v0.7.4` with `CUDA_DEVICE_MAX_CONNECTIONS=32`) |
| Tensor / context parallelism | `TP=5 / DCP=5`, `8` concurrent requests |
| Context limit / prefill chunk | `1,048,320` tokens / `3,840` tokens (row-sharded prefill over `i8_ring` CE DMA) |
| Speculation | `DFlash2`, `7` draft tokens (`widths 1, 8`), `MXFP8` draft body, `17` packed graphs |
| Routed MoE experts (`92 x 896 = 82,432`) | Zero-pruning mixed-rate `E8 -> FP4 (E2M1)` (`1.1480 bpw` effective, `float8_e4m3fn` g=128) |
| Non-routed serving precision | `mixed_nvfp4_mxfp8` (BF16 KDA decay/forget, routers, indexers, embed, `lm_head`; MXFP8 MLA/latent/MoonViT; lossless NVFP4->MXFP8/BF16 prefill) |
| Per-rank fixed VRAM | `86.56 / 87.09 / 85.32 / 84.03 / 87.09 GiB` (`430.1 GiB` total fixed, `0 B` host weight offload) |
| Active GPU KV cache (`--memory-limit -1536M`) | `22.0 GiB` (`1,128,320` FP8 KV tokens, `1,763` pages, `29` shared snapshot slots) |
| Host RAM prefix cache (`--prefix-cache-memory 128G`) | `112.0 GiB` host slab (`10,637` slots = `6.81M` raw / `~9–11M` ZKV1 tokens) + `16.0 GiB` CPU input staging |
| Sampling defaults (signed core) | `temperature = 1.0`, `top_p = 0.95`, `top_k = -1`, `min_p = 0.0`, `seed` request-controlled |

## Measured performance and validation

### Throughput (`gb202-tp5-202612131435`, autotuned)

Measured on 5x NVIDIA RTX PRO 6000 Blackwell (GPUs 0, 2, 3 Max-Q at `300 W`, `+6000 MHz` mem, `+250 MHz` GPC; GPUs 1, 4 Workstation at `450 W`, `+6000 MHz` mem, `+150 MHz` GPC) with `--prefix-cache-memory 128G --lossless-kv-compression cpu` active and default sampling (`temperature = 1.0`, `top_p = 0.95`):

| Workload | Metric | Measured Result |
|---|---|---|
| Cold Prefill (`C=1`, `llm-inference-bench v0.9.2`) | Client tok/s (`8k / 64k / 128k`) | **`2,813` / `3,016` / `2,910` tok/s** (`2.91s` / `21.73s` / `45.03s` TTFT) |
| Sustained Decode (`ctx=0`, `DFlash2 W=8`) | Aggregate tok/s (`C=1 / C=2 / C=4 / C=8`) | **`102.7` / `154.3` / `248.7` / `325.7` tok/s** |
| Verification Step Latency (`ctx=0`, `DFlash2 W=8`) | Mean ms/step (`C=1 / C=2 / C=4 / C=8`) | **`20.44` / `23.40` / `32.88` / `48.44` ms** (`97.8 / 170.9 / 243.3 / 330.3 tok/s` at `2.0` accept) |
| Single-File HTML Tetris (`reasoning_effort="none"`, `5` runs) | Median / Best tok/s | **`217.57` / `221.97` tok/s** (`5/5` valid HTML, `0` reasoning tokens, `0` CJK, `0` errors) |
| Agentic Multi-Turn & Tool Suite (`agentic_suite.py`) | Streamed Chat + Responses API (`3` trials x `8` cases) | **`24/24` (`100.0%`) PASS** (`3/3` tool calls on all `5` tool cases; `0` HTTP/stream errors) |
| `BFCL v4` Verification Slice (`temp=1.0`, `C=8`, `gb202-tp5-202612131435`) | Completed categories before push (`728` cases) | **`88.50%`** `multiple` (`200`), **`80.62%`** `live_simple` (`258`), **`84.58%`** `irrelevance` (`240`); **`0`** inference errors, **`0`** HTTP `500`s |

### Long-Context, Reasoning & Full `BFCL v4` Validation (Identical 470 Weight Shards)

All 470 weight shards (`418.64 GiB`) in `gb202-tp5-202612131435` are SHA-256 identical to `gb202-tp5-202612090047`. Full capability and soak measurements verified on those identical weights under default sampling (`temperature = 1.0`, `top_p = 0.95`):

| Workload | Metric | Measured Result |
|---|---|---|
| Concurrent KLC Sanity (`C=5`, `5x` each) | Score & aggregate tok/s | **`5/5 EXACT` `lavd-test` (`74.6 tok/s`)**, **`5/5 PASS` `estonia` (`67.8 tok/s`, `2,807 tok/s` `133k` scout)**, **`5/5 EXACT` `hotel-lights` (`59.9 tok/s`)**, `0` errors |
| Long-Context Needle (`512k` & `1.032M`, `5` depths each, `99.99%` cold) | Pass rate & throughput | **`5/5` (`100%`) at `524K`** (`2,470.1 tok/s` prefill, `134.7 tok/s` decode); **`5/5` (`100%`) at `1.032M`** (`2,098.0 tok/s` prefill, `125.9 tok/s` decode); **`80/80`** cumulative KLC + Needle |
| Reasoning Accuracy (`C=8`, `temp=1.0`, `top_p=0.95`) | `GSM8K` (`200`) / `MMLU-Pro` (`200`) | **`97.00%` (`194/200`)** `GSM8K` / **`85.50%` (`171/200`)** `MMLU-Pro` (`0` truncations; `95.5%` Math, `95.2%` Physics, `100%` Bio/CS/Psych) |
| Full `BFCL v4` (`4,041` cases, `temp=1.0`, `C=8`) | Single-turn + Multi-turn FC | **`82.31%`** Non-Live AST (`90.0%` parallel, `89.3%` Python, `88.5%` multiple), **`75.87%`** Live AST, **`83.26%`** Irrelevance, **`62.00%`** `multi_turn_base`, **`54.00%`** `multi_turn_long_context` |

## Distribution Fidelity (Prompt vs. Assistant KLD)

![Kimi-K3.1-Pro E8 1.15 bpw Prompt vs. Assistant KLD Anatomy (128 x 8,192 Windows)](https://huggingface.co/brandonmusic/Kimi-K3.1-Pro-E8-1.15bpw/resolve/main/assets/kld_prompt_vs_assistant_8k.png)

Evaluated in full-vocabulary IEEE-754 `float64` against unmodified `moonshotai/Kimi-K3.1-Pro` reference logits (`brandonmusic/Kimi-K3.1-Pro-Teacher-Logits@9de5cfc2`). On the `128 x 8,192` sealed panel (`1,048,448` positions), ungenerated prompt spans (`38.0%` of positions) average `1.074113` nats and account for `93.01%` of total KL mass, whereas generated assistant spans (`62.0%` of positions) average **`0.049463` nats** (`21.7x` lower, `92.55%` Top-1, `0.0658` `nKL`), with **`0.114160` nats** (`80.50%` Top-1) on high-entropy (`H >= 1.0`) branching decisions.

| Sealed Split | Equal-11 All-Token KLD | Prompt KLD (Top-1) | **Assistant KLD (Top-1 / `nKL`)** | Asst `H >= 1.0` KLD / Top-1 |
|---|---:|---:|---:|---:|
| `windows-8192/` (`128 x 8K`) | **`0.394126`** | `1.074113` (`62.99%`) | **`0.049463`** (`92.55%` / `0.0658`) | `0.114160` / `80.50%` |
| `cuts-2048/` (`512 x 2K`) | **`0.288510`** | `0.415274` (`79.44%`) | **`0.073911`** (`90.54%` / `0.0874`) | `0.156133` / `77.43%` |

See the [main model card](https://huggingface.co/brandonmusic/Kimi-K3.1-Pro-E8-1.15bpw/blob/main/README.md) for the complete 11-domain Prompt, Assistant, `nKL`, and high-entropy tables for both `8K` and `2K` splits.
