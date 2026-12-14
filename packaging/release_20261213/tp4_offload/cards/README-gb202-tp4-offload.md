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
  - ram-offload
  - vision
---

# Kimi-K3.1-Pro E8 1.15 bpw on four RTX PRO 6000 Blackwell GPUs with Tiered RAM Offload (Flare `gb202-tp4-offload`)

Run this prepared **Hyperflare (Flare)** runtime package (`gb202-tp4-202612132237`) on **four NVIDIA SM120 GPUs with 96 GB VRAM each plus host RAM** (`TP=4 / DCP=4`, tiered VRAM + pinned DDR5 RAM async expert offload, zero expert pruning, zero re-quantization across all 82,432 routed MoE experts). The 92 mixed-rate `E8 -> FP4 (E2M1)` routed expert layers (`372.27 GiB` as 4 KiB-aligned external extents across asymmetric `752 / 752 / 752 / 848` rank splits) are repacked losslessly from the base `TP=5` checkpoint without modifying quantized weights, keeping non-routed fixed GPU VRAM at **`15.67–15.68 GiB` per GPU** (`62.7 GiB` total).

It supports **16 concurrent requests**, **DFlash2 speculative decoding (`5` draft tokens per round, verification widths `1` and `6`, `MXFP8` draft body)**, a **learned 91-layer `ShadowRecurDepthAttn` prefetch predictor with 92-layer knapsack VRAM prioritization**, **text and MoonViT image input (`4` concurrent image requests)**, and a **1,048,576-token per-request context limit**, exported with full `b12x` kernel autotuning (`--autotune-effort default`, `13,907` measured candidates across dense, attention, and PCIe collective operations). Serving runs with zero Python runtime and zero runtime compilation.

Requirements: Linux x86-64 with `flare` (`v0.7.5+`, or `v0.7.1–v0.7.4` with `CUDA_DEVICE_MAX_CONNECTIONS=32`), four SM120 GPUs with working CUDA peer access, `NVreg_EnablePCIERelaxedOrderingMode=1` for PCIe P2P relaxed ordering (`RO=1`), **425 GiB of local NVMe storage** plus download headroom, and host RAM sized for the pinned expert tier (`--pool-ram`). Sizing `--pool-vram 64G` per GPU (`256.00 GiB` total hot VRAM expert pool, holding `68.8%` of all 82,432 routed experts in GPU VRAM) and `--pool-ram 412G` per host (`372.27 GiB` pinned DDR5 RAM covering `100%` of external extents with zero NVMe reads) leaves **`44.3 GiB` (`2,330,112` active FP8 KV tokens, `4,551` pages, `65` shared snapshot slots)** in active GPU VRAM plus **`14.0 GiB` (`1,662` slots)** of CPU-compressed `ZKV1` host prefix cache. Hosts with less RAM can reduce `--pool-ram` to spill cold experts seamlessly to NVMe.

This revision contains the `gb202-tp4-offload` runtime package (`model.safetensors`, `weights/`, `deployments/`, `publisher.json`, `LICENSE`, `CREDITS.md`). For pure-VRAM five-GPU serving (`TP=5 / DCP=5`, zero offload), use the [`gb202` revision](https://huggingface.co/brandonmusic/Kimi-K3.1-Pro-E8-1.15bpw/tree/gb202). See the [main model card](https://huggingface.co/brandonmusic/Kimi-K3.1-Pro-E8-1.15bpw/blob/main/README.md) for the full-vocabulary FP64 KLD tables, quantization methodology, and complete credits. Keep `model.safetensors`, `weights/`, `deployments/`, and `publisher.json` together.

## Download and run

Using released `flare` (`CUDA_DEVICE_MAX_CONNECTIONS=32` is required on `v0.7.1–v0.7.4` and defaulted automatically on `v0.7.5+`):

```sh
hf download brandonmusic/Kimi-K3.1-Pro-E8-1.15bpw \
  --revision gb202-tp4-offload --local-dir ./kimi31-e8-1.15bpw-flare-tp4
mkdir -p flare-state

ulimit -l unlimited
CUDA_DEVICE_MAX_CONNECTIONS=32 flare run ./kimi31-e8-1.15bpw-flare-tp4/model.safetensors \
  --publisher-keys ./kimi31-e8-1.15bpw-flare-tp4/publisher.json \
  --trust-store ./flare-state/trust.toml \
  --gpus 0,1,2,3 \
  --host 127.0.0.1 --port 8000 \
  --served-model-name Kimi-K3.1-Pro \
  --memory-limit -1536M \
  --pool-vram 64G \
  --pool-ram 412G \
  --prefix-cache-memory 16G \
  --lossless-kv-compression cpu
```

On first start, Flare verifies the package signatures against `publisher.json`, displays the publisher namespace (`brandonmusic`) and model license (`kimi-k3.1-pro`), and prompts to accept `brandonmusic` into the trust store. Adjust `--pool-vram` (per GPU) and `--pool-ram` (per host) for available GPU VRAM and host RAM budgets.

## Prepared settings

| Setting | Value |
|---|---|
| Prepared package | `gb202-tp4-202612132237` (`--autotune-effort default`, `64` graphs/rank, `14,944` total kernels, `32 B` stack, `424.64 GiB`, `501` files) |
| Flare runtime compatibility | `flare` (`v0.7.5+`, or `v0.7.1–v0.7.4` with `CUDA_DEVICE_MAX_CONNECTIONS=32`) |
| Tensor / context parallelism | `TP=4 / DCP=4`, `16` concurrent requests, `4` concurrent image requests |
| Context limit / prefill chunk | `1,048,576` tokens / `4,096` tokens |
| Speculation | `DFlash2`, `5` draft tokens (`widths 1, 6`), `MXFP8` draft body, `17` packed graphs (`64` token capacity) |
| Routed MoE experts (`92 x 896 = 82,432`) | Zero-pruning, zero-requantization mixed-rate `E8 -> FP4 (E2M1)` (`1.1480 bpw` effective, `float8_e4m3fn` g=128) repacked to asymmetric TP=4 (`752 / 752 / 752 / 848` padded, neutralised Rank 3 tail padding) |
| External extent pool | `372.27 GiB` (`89.93 GiB` × 3 ranks + `102.48 GiB` Rank 3), 4 KiB-aligned slabs, `1.9 MiB` directory/rank |
| Offload predictor | Learned 91-layer `ShadowRecurDepthAttn` (`d_model=1024`, `d_attn=256`) + 92-layer knapsack VRAM residency priority |
| Per-rank fixed VRAM | `15.68 / 15.67 / 15.67 / 15.67 GiB` (`62.7 GiB` total fixed) |
| Verified runtime pool config | `--pool-vram 64G` (`256.00 GiB` VRAM pool, `68.8%` hot in VRAM) + `--pool-ram 412G` (`372.27 GiB` pinned RAM, `100%` RAM-resident) |
| Active GPU KV cache (at `--pool-vram 64G`) | `44.3 GiB` (`2,330,112` FP8 KV tokens, `4,551` pages, `65` shared snapshot slots) |
| Host RAM prefix cache (`--prefix-cache-memory 16G`) | `14.0 GiB` host slab (`1,662` slots, `ZKV1` CPU compression) + `2.0 GiB` CPU input staging |
| Sampling defaults (signed core) | `temperature = 1.0`, `top_p = 0.95`, `top_k = -1`, `min_p = 0.0`, `seed` request-controlled |

## Measured performance (`gb202-tp4-202612132237`)

Measured with `llm-inference-bench v0.9.2` on 4x NVIDIA RTX PRO 6000 Blackwell (GPUs 0, 2 Max-Q at `300 W`, `+6000 MHz` mem; GPUs 1, 4 Workstation at `450 W`, `+6000 MHz` mem) with `--pool-vram 64G --pool-ram 412G --prefix-cache-memory 16G --lossless-kv-compression cpu` and default sampling (`temperature = 1.0`, `top_p = 0.95`), `113.0 s` startup, `0` server or CUDA errors:

| Workload | Metric | Measured Result |
|---|---|---|
| Cold Prefill (`C=1`, `llm-inference-bench v0.9.2`) | Client tok/s (`8k / 32k / 64k / 128k`) | **`1,090` / `1,110` / `1,101` / `1,087` tok/s** (`7.52s` / `29.52s` / `59.51s` / `120.59s` TTFT; peak `95.4 GB/s` PCIe Gen5 DMA) |
| Sustained Decode (`ctx=0`, `DFlash2 W=6`, `30s/cell`) | Aggregate tok/s (`C=1 / C=2 / C=4 / C=8 / C=16`) | **`40.4` / `87.6` / `100.9` / `139.2` / `194.4` tok/s** (`40.4 / 43.8 / 25.2 / 17.4 / 12.1` per user; avg `973 W` GPU) |
| Sustained Decode (`ctx=32k`, `DFlash2 W=6`, `30s/cell`) | Aggregate tok/s (`C=1 / C=4 / C=8`) | **`47.9` / `117.9` / `127.7` tok/s** (`47.9 / 29.5 / 16.0` per user; avg `988 W` GPU) |

## Zero-requantization parity & distribution fidelity

The TP=4 routed expert slabs are exact block permutations of the TP=5 E8 checkpoint weights (`rel_l2 = 2.19e-3` to `2.22e-3` between 4-rank TP=4 BF16 partial sums and 5-rank TP=5 BF16 partial sums on `layer-003.safetensors` across all three rates, with bit-exact `max_abs = 0.0` parity between tiered slab and resident SM120 kernels at `M = 1, 8, 16, 64`). Distribution fidelity against unmodified `moonshotai/Kimi-K3.1-Pro` reference logits (`brandonmusic/Kimi-K3.1-Pro-Teacher-Logits@9de5cfc2`) is unchanged from the underlying checkpoint: `0.394126` nats equal-11 all-token KLD (`0.049463` nats assistant KLD, `92.55%` assistant Top-1) on `windows-8192/` (`128 x 8K`), and `0.288510` nats (`0.073911` nats assistant KLD, `90.54%` Top-1) on `cuts-2048/` (`512 x 2K`). See the [main model card](https://huggingface.co/brandonmusic/Kimi-K3.1-Pro-E8-1.15bpw/blob/main/README.md) for complete fidelity, reasoning, and tool-calling results.
