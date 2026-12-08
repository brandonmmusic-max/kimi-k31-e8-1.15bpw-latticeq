# Porting Guide: Applying LatticeQ (`E_8 -> FP4` + QAD) to Other Large MoE Architectures

This guide provides step-by-step architectural checklists and concrete code-level adaptation points for transferring the three-rate `E_8 -> FP4 (E2M1)` + Stage 1/MC-Fisher QAD pipeline from `moonshotai/Kimi-K3.1-Pro` to other frontier Mixture-of-Experts models, specifically **GLM-5.3 / GLM-5.3-Flash / GLM-5.4**, **DeepSeek-V4 / V4.1 / V4.1-Flash**, and **MiniMax M2.5 / M3 / M3.1-Flash**.

---

## 1. Pre-Campaign Feasibility Gate (Run Before Encoding)

Before spending multi-GPU hours on Hessian calibration or QAD distillation for any target MoE model, execute a 15-minute teacher-distribution audit on `16 x 8,192` mixed-domain sequences:

1. **Measure teacher prompt-versus-assistant entropy (`H_prompt` vs `H_asst`) and high-entropy assistant fraction (`H >= 1.0`)**:
   - Models heavily post-trained with verifiable-reward RL and aggressive KL relaxation (Kimi-K3.1-Pro, DeepSeek-V4.1) exhibit sharp assistant distributions (`H_asst ~ 0.70..0.85` nats, `45%+` of assistant positions below `H = 0.2`) and large prompt-versus-assistant entropy gaps. These tolerate `1.15..1.35 bpw` routed experts with strong assistant fidelity (`~0.05..0.08` nats after Stage 1 QAD).
   - Models whose RL pipelines explicitly preserve assistant fork-token entropy (MiniMax `CISPO`, or entropy-regularized GLM `slime` runs) often retain wider `high_H` distributions (`H_asst > 1.0` nats). Target a slightly higher MCKP budget (`1.30..1.55 bpw`, shifting more experts from `e8_8b` into `e8_10b_shell` and `e8h_12b_shfl`) unless a 16-window post-PTQ + 10-step Stage 1 probe confirms `high_H` assistant KLD stays below `0.15` nats.
2. **Verify routed-vs-dense parameter ratio**:
   - `E_8 -> FP4` compresses routed MoE weights (`w1`, `w3`, `w2`) by `~14x` vs BF16 (`~3.5x` vs FP4). The memory savings scale with the routed share (`97.2%` on Kimi-K3.1-Pro, `~94..96%` on GLM-5.3 / DeepSeek-V4 / MiniMax-M3). Models with oversized dense/attention trunks benefit less from pushing routed experts below `1.25 bpw`.
3. **Check `intermediate_size` and `hidden_size` divisibility**:
   - `E_8` vectorization requires the reduction dimension `K` of every encoded matrix to be divisible by `8` (`VECTOR_DIM = 8`), and SM120 `nvfp4_mma_m16n8k64_f32_e2m1` requires `K` per rank to be divisible by `64` (or padded cleanly) and `N` per rank divisible by `16`.
   - Group-128 UE4M3 block scales align cleanly when `K % 128 == 0`; when a tensor-parallel shard is not a multiple of `128` (as on Kimi TP=5 `[624, 624, 608, 592, 624]`), decompose each rank's `K_rank` into `floor(K_rank / 128) * FWHT_128 + tail * FWHT_16` (`K_rank % 16 == 0`) BEFORE encoding so no scale block ever crosses a GPU boundary.

---

## 2. Architecture-by-Architecture Porting Specifications

### A. GLM-5.3, GLM-5.3-Flash, and GLM-5.4 (Z.ai)

| Architectural Axis | Kimi-K3.1-Pro Reference | GLM-5.3 / GLM-5.3-Flash / GLM-5.4 | Required Adaptation |
|---|---|---|---|
| **Attention stack** | `69` KDA linear-recurrent + `24` MLA+DSA | MLA + DSA sparse indexer (no KDA; GLM-5.4 introduces looped transformer blocks) | Remove `kimi31_kda_triton.py` and KDA decay/forget paths from `qad/kimi31_e8_modules.py`; retain `kimi31_dsa_triton.py` and `idx_aux` KL loss (`lambda_idx = 0.02`) |
| **Depth routing** | `16`-site `AttnRes` (`block_size = 12`) | Standard residual stream (no `AttnRes`; on GLM-5.4 looped layers, preserve loop-step norms/projections) | Drop `attn_res_routing_probs` from `corpus_and_teacher/kimi31_qad_hooks.py` and `AttnRes` deduplication logic in `pinned_boundary_offload.py` |
| **MoE routing & latent wrapper** | `896` experts, top-16, latent `down/up` projections + `routed_expert_norm` | `256` experts (`GLM-5.3` / `GLM-5.3-Flash`), direct `hidden_size` entry (no `routed_expert_down/up` latent bottleneck) | **Key difference**: Without `routed_expert_down/up`, offline `FWHT_128` cannot be absorbed into a dedicated latent projection. Either fuse the input `FWHT_128` into a single per-layer online `FWHT_128` over the routed hidden input (paid once per token per layer, shared across all top-k experts, as in `exlr8`) or absorb into the preceding norm/residual path only where mathematically exact. Remove `routed_expert_up_proj` `w_rms` LR scaling (not needed without `routed_expert_norm` absorption) |
| **Expert activation** | `SiTU` (`beta=4.0, linear_beta=25.0`) | Standard `SwiGLU` (`SiLU(gate) * up`) | Replace `SiTU` in `qad/kimi31_e8_modules.py` and in `runtime/patches/flashinfer_b12x_e8_tp5.patch` (`E8GroupedFC1Kernel`) with standard `SiLU(x) * y` |
| **DSA Indexer freeze rule** | DSA indexers retained in BF16 | **CRITICAL**: Freeze `q_a_proj` AND DSA indexer weights during QAD (validated on `GLM-5.3-Flash-TrellisMX-2.375bpw-QEC`) | Modifying `q_a_proj` shifts the query latent subspace relative to the frozen DSA top-k indexer, degrading long-context (`32K..128K`) sparse retrieval. Exclude `q_a_proj` and all indexer tensors from trainable Stage 1 QAD parameter groups |
| **MTP / speculative layer** | External `DFlash2` / `DSpark` drafter | Native MTP layer (e.g., Layer 78 on GLM-5.3) or `DFlash2` | Keep the native MTP layer unquantized in BF16/MXFP8 (tiny parameter count) and exclude from `E_8` encoding |
| **Chat template role parser** | Kimi XTML (`compute_xtml_assistant_next_token_mask`) | GLM chat template (`<|assistant|>`, `<think>...</think>`) | Implement `compute_glm_assistant_next_token_mask(input_ids)` in `eval/eval_kimi31_fp64_b300.py` to report `assistant` vs `prompt/tool` KLD and `high_H` buckets accurately |
| **Recommended bitrate & TP** | `1.148 bpw` on `TP=5` (`2.8T -> 433 GiB`) | `GLM-5.3` (`744B`): `1.50..2.00 bpw` fits `2 x 96 GB` (`TP=2`, `~150..190 GiB`) or `1.25..1.50 bpw` with huge KV on `TP=2`; `GLM-5.3-Flash`: `1.50..2.00 bpw` fits single `96 GB` card (`TP=1`) | For `TP=1/2/4`, `I / TP` is usually already divisible by `128`, eliminating Kimi's asymmetric tail splits and reducing scale overhead to an exact `0.0625 bpw` |

### B. DeepSeek-V4, DeepSeek-V4.1, and DeepSeek-V4.1-Flash

| Architectural Axis | Kimi-K3.1-Pro Reference | DeepSeek-V4 / V4.1 / V4.1-Flash | Required Adaptation |
|---|---|---|---|
| **Attention & sparse routing** | `69` KDA + `24` MLA+DSA | MLA + DSA sparse indexer (plus Engram / dense prefix layers) | Drop KDA and `AttnRes`; keep MLA + DSA with `idx_aux` KL loss (`lambda_idx = 0.02`) and freeze DSA indexer / `q_a_proj` alignment |
| **MoE topology** | `896` experts, latent projections, `SiTU` | `256..384` routed experts, direct hidden entry, `SwiGLU`, dense prefix layers | Same online per-layer `FWHT_128` input rotation and `SwiGLU` swap as GLM-5.3; keep dense prefix layers and shared experts in BF16 or NVFP4-4/6 |
| **Scale & bitrate tradeoff** | `2.8T` -> `1.148 bpw` required for 5x96 GB | `DeepSeek-V4.1-Flash` already fits `1..2 x 96 GB` at `2.35..3.00 bpw` TrellisMX (`0.053..0.068` 2K KLD); `E_8 -> FP4` (`1.15..1.50 bpw`) is most compelling on **full-size 1T+ DeepSeek-V4 Pro** to fit `2..4 x 96 GB` pure-VRAM, or single-card `96 GB` deployment of `V4.1-Flash` with multi-million-token KV | On models where `2.35..3.00 bpw` already fits target VRAM, TrellisMX/EXL3 gives lower raw KLD; use `1.15..1.50 bpw` LatticeQ (`E_8 -> FP4`) specifically when crossing a GPU-count cliff (e.g., `8 -> 4` GPUs or `4 -> 2` GPUs) |
| **Stage 1 QAD stability** | Router warmup freeze `10` steps, `lambda_rtr = 0.02` | Identical (`Keep Routing` alignment is critical on large DeepSeek MoEs) | Retain `router_kl` (`lambda_rtr = 0.02`), `float8_e5m2` `Blockwise8BitAdamW`, and `129`-bucket cancellation-free sparse KL |

### C. MiniMax M2.5, MiniMax M3 (`~428B`), and MiniMax M3.1-Flash

| Architectural Axis | Kimi-K3.1-Pro Reference | MiniMax M2.5 / M3 / M3.1-Flash | Required Adaptation |
|---|---|---|---|
| **Attention stack** | `69` KDA + `24` MLA+DSA | MiniMax Lightning Attention / MiniMax Sparse Attention (`MSA`) | Replace KDA/DSA modules with the model's native Lightning / MSA forward+backward; retain all decay/gating parameters and MSA sparse routers/indexers in **BF16/FP32** to prevent long-context state drift |
| **Post-training RL entropy profile (`CISPO`)** | Aggressive RLVR sharpening (`H_asst = 0.752`, `low_H = 45.9%`) | `CISPO` avoids hard-zero token gradient clipping so reflective fork tokens (`"wait"`, `"however"`, `"aha"`) preserve higher entropy and multi-modal probability mass | **Do NOT blindly copy Kimi's `80%` `e8_8b` (`1.00 bpw`) allocation.** Run the pre-campaign entropy audit first; allocate a larger fraction of routed experts to `e8_10b_shell` (`1.25 bpw`) and `e8h_12b_shfl` (`1.50 bpw`) — target **`1.35..1.55 bpw`** — and monitor `asst_high_H_kld` (`H >= 1.0`) as a primary commit gate during Stage 1 QAD and MC-Fisher rate-swapping |
| **Native multimodality** | Separate MoonViT encoder (`retained-model-00096`) | Native mixed-modality (text + image + video) fusion | Retain all vision/video patch embedders, projectors, and cross-modal norms in BF16/MXFP8; never include vision weights in `E_8` encoding |
| **Chat template role parser** | Kimi XTML | MiniMax chat/tool schema | Implement MiniMax assistant-span token masking in `eval/eval_kimi31_fp64_b300.py` so prompt/tool vs assistant KLD and `high_H` buckets are separated cleanly |

---

## 3. Exact File-by-File Porting Checklist

To port this codebase to a new MoE model `MODEL_X`, modify exactly six modules in order:

1. **`corpus_and_teacher/build_kimi31_corpora.py` + `kimi31_qad_hooks.py`**:
   - Swap tokenizer and chat template renderer to `MODEL_X`'s native format (zero fallback templates).
   - Hook `MODEL_X`'s SGLang `ForCausalLM` forward pass to dump full-vocab FP32 top-128 + `tail_mass` + `teacher_lse`, plus MoE router logits and sparse-attention indexer logits (if DSA/MSA is present).
   - Pass the teacher self-check canary (`fp64_mean_kl == 0.0`, `top1 == 100.0%`).
2. **`encoder/e8_mckp_codec.py`**:
   - Update `TP_I_SPLITS` and `W2_SCALES_PER_RANK` for `MODEL_X`'s `(hidden_size, intermediate_size, TP)`.
   - Keep the three active `E_8 -> FP4 (E2M1)` codebooks (`rate_id in {0, 2, 3}`), `UE4M3 g=128` scales, and `O(N log N)` global MCKP solver untouched.
3. **`encoder/phase1_stream_encode_b300.py`**:
   - Point weight tensor names (`gate_proj`, `up_proj`, `down_proj`, norms, optional latent projections) to `MODEL_X`'s safetensors layout.
   - Choose offline absorption vs online shared per-layer `FWHT_128` depending on whether `MODEL_X` has Kimi-style latent projections.
   - Start at `+0.05 bpw` above the final VRAM-fit target (e.g., `1.20 bpw` initial for a `1.15 bpw` final target, or `1.45 bpw` initial for a `1.40 bpw` final target) to give MC-Fisher re-allocation headroom.
4. **`qad/kimi31_e8_modules.py` + `qad/train_kimi31_e8_qad_b300.py`**:
   - Swap the layer block (`KDA`/`MLA+DSA`/`MSA`, `SiTU`/`SwiGLU`, `AttnRes`/standard residual) while preserving:
     - `_VocabParallelSparseKLFn` (129-bucket cancellation-free sparse KL)
     - `Blockwise8BitAdamW` (`float8_e5m2` block-scaled second moments + `upd.clamp_(-10, 10)`)
     - Independent per-family gradient clipping and router warmup freeze
     - Frozen `q_a_proj` + frozen sparse indexer on DSA models
   - Run Stage 1 non-lattice + scale QAD (`15M..30M` tokens, uniform token weighting, `asst_weight = 1.0`, verified via a 10-step LR line search before launching full Stage 1).
5. **`encoder/post_s1_mcfisher_swap_b300.py`**:
   - Run unbiased MC-Fisher sensitivity estimation (`64` sequences) on the Stage 1 aligned model to tighten to the exact final VRAM bitrate with zero expert pruning.
6. **`eval/eval_kimi31_fp64_b300.py` + `runtime/patches/`**:
   - Wire `MODEL_X`'s role-span mask into the FP64 evaluator so every run reports **all four metrics together**: Equal-domain all-token KLD, raw all-token KLD, assistant-only KLD (`low_H / mid_H / high_H` + `nKL` + Top-1), and external held-out KLD (`KindlingAI 41x2K`).
   - Update `e8_fp4_moe.py` activation (`SiTU` vs `SwiGLU`) and `hyperflare_recipes` config/sharding for `MODEL_X`'s layer count, expert count, and TP topology; pass a 2-layer multi-rank AOT preflight test before full export.

## 4. Lessons Learned and Failure Modes to Avoid

- **Never use linear `uint8` second moments in 8-bit AdamW**: Outlier gradients inside block-scaled linear `uint8` quantizers collapse small `sqrt(v)` elements to exact `0`, causing sudden `m / eps` spikes around Steps 5–10. Always use `float8_e5m2` block-scaled `v` (`4.5e15:1` dynamic range) plus elementwise update clamping.
- **Always check per-layer `w_rms` after offline norm absorption**: Absorbing a small RMSNorm vector into a projection can shrink `|w|_mean` by `100x..300x` in middle layers, turning a safe flat LR (`4e-6`) into an explosive relative step. Scale LR proportionally to `w_rms` on any norm-absorbed tensor.
- **Do not apply aggressive blockwise discrete lattice flips (`Stage 2 ParetoQ`) without a strict canary rollback gate**: Discrete codebook flips in early blocks can break downstream scale/dense co-adaptation established in Stage 1. Gate every block commit on strict equal-domain KLD improvement without tail (`p99.9`) regression.
- **Never quantize recurrent decay/forget gates, MoE routers, sparse indexers, or `lm_head` below BF16/FP32**: On `100K..1M` contexts, small quantization perturbations in state-transition or routing gates compound geometrically across sequence length while saving negligible VRAM.
- **Always measure serving precision (`mixed_nvfp4_mxfp8`) directly in FP64**: Storing dense shards in BF16 on disk and evaluating the exact serving precision map against BF16 dense (`eval_final_optb_vs_bf16_canary.json`) isolates the exact KLD cost of runtime dense quantization (`+0.004..0.011` nats) from routed-expert error.
