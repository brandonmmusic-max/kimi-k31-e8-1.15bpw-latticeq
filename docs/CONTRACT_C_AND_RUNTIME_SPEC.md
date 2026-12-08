# Binary Storage Contract (`kimi31_e8_contract_c.v1`) and SM120 TP=5 Runtime Specification

This specification documents the on-disk checkpoint format, register-direct `E_8 -> FP4 (E2M1)` decode math, tensor-parallel sharding geometry, and sensitivity-stratified dense serving precision map for `brandonmusic/Kimi-K3.1-Pro-E8-1.15bpw`.

## 1. Model Geometry (`moonshotai/Kimi-K3.1-Pro`)

- Base checkpoint: `moonshotai/Kimi-K3.1-Pro` (`rev 80aff651e9b2d2f5b9f70f92a0a7a77054418e16`)
- Total parameters: `2.8T` total / `104B` active per token (`2.7227T` routed MoE parameters across `82,432` routed experts)
- Layers: `93` decoder layers (`1` dense prefix layer `L0` + `92` MoE layers `L1..L92`)
- Attention hybrid: `69` Kimi Delta Attention (KDA) linear-recurrent layers + `24` Gated DeepSeek Sparse Attention (MLA + DSA) layers (`L in {4, 8, 12, ..., 92, 93}` in 1-based layer numbering)
- Depth routing: `AttnRes` (`attn_res_block_size = 12`, `16` canonical depth-routing sites including `output_attn_res`)
- MoE topology: `896` routed experts per layer, `top-16` routing, `2` shared experts, latent routed projections (`routed_expert_down_proj`: `7168 -> 3584`, `routed_expert_up_proj`: `3584 -> 7168`, `routed_expert_norm` absorbed offline), routed intermediate width `I = 3,072`, `SiTU` gated activation (`activation_situ_beta = 4.0`, `activation_situ_linear_beta = 25.0`)
- Vocabulary: `163,840` tokens; native context length `1,048,576` tokens; MoonViT vision encoder (`65,536` max patches)

## 2. Three-Rate Hardware-Isomorphic `E_8 -> FP4 (E2M1)` Codebook

Routed MoE weight vectors are grouped into 8-dimensional blocks (`VECTOR_DIM = 8`) along the matrix reduction dimension and quantized onto structured sub-codebooks of the 8-dimensional Gosset lattice `E_8` whose decoded coordinates lie natively on the 16-level IEEE/Blackwell FP4 (`E2M1`) grid:

```text
E2M1_TABLE = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)
```

Three active rates are defined in `encoder/e8_mckp_codec.py` (rate ID `1` is intentionally omitted because the 9-bit sub-codebook is non-convex on the rate-distortion hull):

| Rate ID | Name | Codebook Size | Bits / 8D Vector | Code Payload bpw | Scale Overhead bpw | Effective bpw | Shipped Expert Count (of 82,432) | Share |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `0` | `e8_8b` | `256` | `8` | `1.0000` | `0.0634` | `1.0634` | `66,289` | `80.42%` |
| `2` | `e8_10b_shell` | `1,024` | `10` | `1.2500` | `0.0634` | `1.3134` | `4,381` | `5.31%` |
| `3` | `e8h_12b_shfl` | `4,096` | `12` | `1.5000` | `0.0634` | `1.5634` | `11,762` | `14.27%` |
| **Total** | **Mixed-rate MCKP** | — | — | **`1.0846`** | **`0.0634`** | **`1.1480`** | **`82,432`** | **`100.00%`** |

### Scale Representation and Exact Overhead Math

- Block scales: `float8_e4m3fn` (UE4M3 raw `uint8` bits) with group size `128` along `K` (`16` consecutive 8D lattice vectors per scale block).
- Per-matrix coupled scales: FP32 scalar multipliers (`scale_component_packed[e, 0..4]`) shared across `(w1, w3, w2)` for each expert.
- Exact per-expert scale overhead across `(w1, w3, w2)`:
  - `w1` and `w3` (`[3072, 3584]`): `K = 3,584 = 28 * 128`, yielding `28` scale bytes per row (`8 / 128 = 0.062500 bpw`).
  - `w2` (`[3584, 3072]`): partitioned across TP=5 ranks `[624, 624, 608, 592, 624]` with `5` scale blocks per rank (`4 * 128 + tail`, tail in `{80, 96, 112}`), yielding `25` scale bytes per row (`8 * 25 / 3072 = 0.065104 bpw`).
  - Combined scale overhead: `(2/3) * 0.0625 + (1/3) * (200/3072) = 0.063368 bpw`.

## 3. Offline Orthonormal Rotations and Asymmetric TP=5 Alignment

To eliminate runtime Hadamard transforms on the routed hidden path and prevent scale blocks from splitting across GPUs:

1. **Latent normalization absorption (`latent_norm_absorbed = true`)**: `routed_expert_norm` weights are absorbed offline into `routed_expert_up_proj` prior to encoding.
2. **Input-side offline `FWHT_128`**: Block-128 Fast Walsh-Hadamard Transforms on the `K = 3,584` (`28 * 128`) input dimension of `w1` and `w3` are fused offline into `routed_expert_down_proj`, so no runtime Hadamard runs before FC1.
3. **Output-side offline `FWHT_128`**: Block-128 Fast Walsh-Hadamard Transforms on the `M = 3,584` output dimension of `w2` are fused offline into `routed_expert_up_proj`, so no runtime Hadamard runs after FC2.
4. **Intermediate-side per-rank `FWHT` for TP=5**: The `I = 3,072` intermediate dimension is partitioned into 16-aligned asymmetric TP=5 shards `[624, 624, 608, 592, 624]` (`sum = 3,072`). Each rank applies `4 * FWHT_128 + tail * FWHT_16` locally (`tail in {112, 112, 96, 80, 112}` = `{7, 7, 6, 5, 7}` blocks of 16) with zero cross-GPU scale splitting.

## 4. On-Disk Repository Layout (`470.76 GiB`)

- `e8_layers/layer-001.safetensors` through `layer-092.safetensors` (`363.88 GiB`): Contract C (`kimi31_e8_contract_c.v1`) variable-rate packed `codes_blob`, `rate_ids`, `ue4m3_scales`, and FP32 coupled scales for all `82,432` routed experts.
- `retained-model-00001-of-00096.safetensors` through `retained-model-00096-of-00096.safetensors` (`106.88 GiB`): All `2,748` non-routed tensors stored unquantized in BF16/FP32 (`retained-model-00095` holds the multimodal projector; `retained-model-00096` holds the MoonViT vision encoder; embeddings and `lm_head` are preserved verbatim from base).
- `packaging/config.json`: Declares `quantization_config.quant_method = "e8_fp4"` and the `mixed_nvfp4_mxfp8` serving precision map.

## 5. Sensitivity-Stratified Non-Routed Serving Precision Map (`mixed_nvfp4_mxfp8`)

Because non-routed weights are archived in BF16/FP32 on disk, runtimes can serve either unquantized BF16 dense projections or the declared `mixed_nvfp4_mxfp8` TP=5 serving map:

| Precision Tier | Modules | Rationale |
|---|---|---|
| **BF16 / FP32 retained** | KDA recurrent decay and forget projections (`kda_decay_in`, `kda_forget`), `AttnRes` depth weights/norms, MoE routers, DSA sparse indexers, token embeddings, `lm_head`, RMSNorms | Prevents long-context recurrent state drift, routing collapse, and output distribution distortion across `256K..1M` token contexts |
| **MXFP8** | KDA output gates (`kda_gate`), MLA/DSA attention projections (`mla_latent_gate`, `mla_q_b`, `mla_output`), routed latent projections (`routed_latent`), MoonViT vision encoder | High-dynamic-range linear bottlenecks sensitive to 4-bit truncation |
| **NVFP4-4/6 (`W4A16` / lossless BF16 prefill)** | KDA QKV and output projections (`kda_qkv`, `kda_output`), Layer 0 dense MLP (`dense_mlp`), shared experts (`shared_experts`) | Large dense matrices resilient to block-16 FP4-4/6; uses lossless NVFP4 A16 dequant GEMM during prefill |

Measured serving-precision cost of `mixed_nvfp4_mxfp8` relative to stored BF16 dense shards:
- Sealed `16 x 8K` canary equal-11 KLD: `0.421344 -> 0.432245` (`+0.010901` nats)
- Sealed `16 x 2K` canary equal-11 KLD: `0.221620 -> 0.226081` (`+0.004461` nats)
- Public KindlingAI `41 x 2K` held-out KLD: `0.367171 -> 0.373855` (`+0.006684` nats)

## 6. SM120 `b12x` Kernel and Hyperflare Runtime Patches

Three unified git patches under `runtime/patches/` contain the complete SM120 serving implementation verified on `5 x NVIDIA RTX PRO 6000 Blackwell` (`433.3 GiB` fixed GPU VRAM, `0.0 GiB` weight offload, `1,073,920` active VRAM KV tokens, `112.0 GiB` Tier-2 Host RAM ZKV1 prefix cache, `DFlash2 W=8` speculative decoding):

1. `runtime/patches/flashinfer_b12x_e8_tp5.patch` (base `324a9c1b`, head `c6140f06`, `28` files): SM120 CuTe-DSL `e8_fp4_moe.py` (`3,440` lines, register-direct `E_8 -> FP4 E2M1` decode feeding `nvfp4_mma_m16n8k64_f32_e2m1`), lossless NVFP4 A16 prefill GEMM, TP5/DCP5 PCIe collectives with Copy-Engine DMA ring, interleaved top-k, and `test_e8_fp4_moe_gpu.py`.
2. `runtime/patches/hyperflare_inference_v071_e8_tp5.patch` (base `v0.7.1` / `a2606642`, `3` files): `ignition/preparation/aot.py`, `ignition/preparation/core_storage.py`, and `ignition/runtime_patches/dynamo.py` support for zero-offset `CoreStorage` packing and custom-op export.
3. `runtime/patches/hyperflare_recipes_kimi31_e8_tp5.patch` (base `511312bd`, head `cfb72dec`, `30` files): `hyperflare_recipes/components/e8_fp4_moe.py`, `four_six_quantization.py`, TP=5/DCP=5 `kimi3` / `kimi31` recipe integration, `DFlash2` padded channel width support, and four CUDA preflight/scaffolding test suites.
