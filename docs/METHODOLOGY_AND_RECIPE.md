# End-to-End Quantization, QAD, Evaluation, and Export Recipe (`Kimi-K3.1-Pro` at `1.1480 bpw`)

This runbook documents the complete, receipt-backed procedure that produced `brandonmusic/Kimi-K3.1-Pro-E8-1.15bpw` from `moonshotai/Kimi-K3.1-Pro` (`rev 80aff651e9b2d2f5b9f70f92a0a7a77054418e16`) on an `8 x NVIDIA B300` (`275 GiB` HBM/GPU, `2.7 TiB` host RAM) training node and deployed it on `5 x NVIDIA RTX PRO 6000 Blackwell` (`96 GiB` VRAM/GPU) under Hyperflare `v0.7.1`.

## Pipeline Overview

| Stage | Script(s) | Compute Profile | Status in Shipped Artifact |
|---|---|---|---|
| 1. Corpus curation & disjointness screen | `corpus_and_teacher/build_kimi31_corpora.py`, `build_kindlingai_heldout_41x2k.py` | CPU + HF download | Shipped (`manifests/*.json`) |
| 2. Teacher logit & sparse routing extraction | `corpus_and_teacher/install_all_hooks.py`, `kimi31_qad_hooks.py`, `drive_qad_sparse.py`, `launch_stage2_teacher_dump.sh` | `8 x B300`, SGLang `TP=8/EP=8` (`flashinfer_mxfp4`) | Shipped (`brandonmusic/Kimi-K3.1-Pro-Teacher-Logits` + `QAD-Teacher-Shards`) |
| 3. Phase 1 Hessian calibration & 3-rate `E_8 -> FP4` MCKP encode | `encoder/e8_mckp_codec.py`, `encoder/phase1_stream_encode_b300.py` | `8 x B300` streaming layer-by-layer | Shipped (initial `1.1950 bpw` base) |
| 4. Stage 1 global 93-layer non-lattice + scale QAD | `qad/train_kimi31_e8_qad_b300.py`, `qad/kimi31_e8_modules.py` | `8 x B300`, `58` steps (`15.2M` tokens), E8 codes frozen | **Shipped** (`stage1/best` -> `swapped_delta`) |
| 5. Post-Stage-1 MC-Fisher sensitivity swap | `encoder/post_s1_mcfisher_swap_b300.py` | `8 x B300` (`64` seqs MC-Fisher) | **Shipped** (`1.1950 -> 1.1480 bpw`, `encoded_swapped` + `swapped_delta`) |
| 6. Stage 2 ParetoQ E8 Lattice-STE & Stage 3 cooldown | `qad/train_kimi31_e8_qad_b300.py` (`--stage stage2`, `--stage stage3`) | `8 x B300` | Implemented, **not merged** (blockwise ParetoQ `B00`/`B01` did not clear strict canary gate; global run paused at step 10) |
| 7. Exact IEEE-754 FP64 KLD verification | `eval/eval_kimi31_fp64_b300.py`, `eval/eval_final_kindlingai_and_optb_b300.py`, `eval/analyze_kld_decomposition.py` | `8 x B300`, `batch_size=1`, full `163,840` vocab FP64 | Shipped (`results/kld/*.json`) |
| 8. Packaging, HF upload, & Flare TP=5 export | `packaging/*.py`, `runtime/patches/*.patch`, `runtime/flare-v070-export.toml` | Local `5 x RTX PRO 6000 Blackwell` | Shipped (`470.76 GiB` HF repo, `433.3 GiB` Flare TP=5 VRAM) |

---

## Step 1: Curate Disjoint Evaluation and QAD Corpora

1. Build the sealed evaluation splits (`128 x 8,192` windows and `512 x 2,048` cuts across 11 domains: `agentic`, `swe`, `math`, `science`, `code`, `chat_if`, `multilingual`, `longctx`, `safety`, `pretrain`, `legal`) and the QAD distillation pools (`85%` `8,192`-token sequences and `15%` `4,096`-token sequences; `50%` anchor / `28%` agentic+terminal / `22%` SWE domain mix) in native Kimi XTML format:
   ```bash
   python3 corpus_and_teacher/build_kimi31_corpora.py
   ```
2. Build the independent third-party `41 x 2,048` KindlingAI held-out panel (`83,968` tokens from `kindlingai/exlr8` `calibration/sources/*.jsonl`):
   ```bash
   python3 corpus_and_teacher/build_kindlingai_heldout_41x2k.py
   ```
3. Verify zero leakage: `build_kimi31_corpora.py` executes a stride-1 13-gram overlap screen against all `640` sealed evaluation sequences (`<= 0.5%` ceiling, zero exact duplicates) and emits `manifests/kimi31_corpus_manifest.json` and `manifests/kimi31_stage2_nv_manifest.json`.

## Step 2: Extract Teacher Logits and Internal Routing Targets

Run unmodified `moonshotai/Kimi-K3.1-Pro` (`rev 80aff651e9b2d2f5b9f70f92a0a7a77054418e16`) under SGLang `TP=8 / EP=8` (`flashinfer_mxfp4`) with hooks installed via `corpus_and_teacher/install_all_hooks.py`:

1. **Sealed FP32 full-vocabulary evaluation logits (`128 x 8K` + `512 x 2K`)**: Captured over all `163,840` vocabulary entries and archived at `brandonmusic/Kimi-K3.1-Pro-Teacher-Logits` (`rev 9de5cfc26d9bbd0550ae45a487e717dcc565a3a6`).
2. **Sparse QAD teacher shards (`stage2_wave2`: `7,036` seqs / `50.12M` tokens; `stage3_1500`: `1,500` seqs / `10.69M` tokens)**: Launch `corpus_and_teacher/launch_stage2_teacher_dump.sh` driving `corpus_and_teacher/drive_qad_sparse.py` + `kimi31_qad_hooks.py`. Each `.pt` shard stores:
   - Exact FP32-computed `topk_ids` (`[L, 128]`), `topk_probs` (`[L, 128]`, FP16), `tail_mass` (`[L]`), and `teacher_lse` (`[L]`, FP32).
   - `24`-layer DSA sparse indexer `idx_topk_ids` / `idx_topk_probs` (`idx_stride = 4`, `top-32`, `softmax_scale = 128**-0.5`).
   - `92`-layer MoE router `router_topk_ids` / `router_topk_biased_scores` (`router_stride = 8`, `top-24`, centered sigmoid scores including `e_score_correction_bias`).
   - `16`-site `AttnRes` depth-routing softmax distributions (`attn_res_stride = 8`, `R_max = 9`).
3. Verify teacher self-check parity before using any extracted logits (`fp64_mean_kl == 0.0`, `fp64_max_kl == 0.0`, `top1_agree == 100.0%`).

## Step 3: Phase 1 Streaming Hessian Calibration and 3-Rate `E_8 -> FP4` Global MCKP Encoding

1. Verify codec invariants and SM120 bit-packing parity locally before spending GPU time:
   ```bash
   pytest encoder/test_e8_mckp_codec.py
   ```
2. Run streaming layer-by-layer Hessian capture (`H = X^T X`), offline `routed_expert_norm` absorption into `routed_expert_up_proj`, offline `FWHT_128` fusion into `routed_expert_down_proj` and `routed_expert_up_proj`, TP=5 `[624, 624, 608, 592, 624]` local `FWHT_128`/`FWHT_16` rotation of `w2`, Hessian-weighted LDLQ quantization across all three rates (`e8_8b`, `e8_10b_shell`, `e8h_12b_shfl`), and global `O(N log N)` convex-hull + boundary-DP MCKP allocation:
   ```bash
   python3 encoder/phase1_stream_encode_b300.py \
     --model-dir /mnt/nvme/models/Kimi-K3.1-Pro \
     --out-dir /mnt/nvme/kimi31_sub2bit/encoded_init \
     --target-bpw 1.1950
   ```
3. Run the post-PTQ FP64 sealed canary (`16 x 8K` + `16 x 2K`) to establish the baseline before QAD (`8K equal-11 = 0.753429`, `8K raw = 1.1978`, `2K equal-11 = 0.306753`, `2K raw = 0.4424`).

## Step 4: Stage 1 Global 93-Layer Non-Lattice + Scale QAD (`15.2M` Tokens)

Stage 1 freezes the discrete `E_8` codebook indices and jointly optimizes all non-routed dense/attention/latent/shared/router weights (`54.585B` params), all `float8_e4m3fn` group-128 block scales (`21.271B` params), and all `82,432` FP32 coupled expert scales over `58` global steps (`262,144` tokens/step = `15.2M` tokens, exact 50/50 shuffled domain balance).

Critical numerical safeguards implemented in `qad/kimi31_e8_modules.py` and `qad/train_kimi31_e8_qad_b300.py`:
- **Exact 129-bucket cancellation-free sparse KL (`_VocabParallelSparseKLFn`)**: Computes `log_q_tail` via a separate `tail_max + log(sum_exp_tail)` over non-top-128 logits so `dL/dz` sums to exact `0` without `1 / (1 - Q_S)` FP32 cancellation.
- **Per-layer `w_rms`-scaled LR for norm-absorbed projections**: Absorbing `routed_expert_norm` shrinks `|w|_mean` of `routed_expert_up_proj` down to `~6.2e-5` in middle layers (`L36..L51`); scaling LR by `min(lr, (lr / 0.02) * w_rms)` with an independent gradient-clip bucket prevents step-1/step-2 divergence.
- **`float8_e5m2` block-scaled 8-bit AdamW (`Blockwise8BitAdamW`)**: Replaces linear `uint8` second-moment quantization (`255:1` dynamic range, which zeros small `sqrt(v)` inside outlier blocks and fires `m / eps` spikes) with FP32-block-scaled `float8_e5m2` (`4.5e15:1` dynamic range) plus `upd.clamp_(-10.0, 10.0)`.
- **Deduplicated pinned Host-RAM activation checkpointing (`pinned_boundary_offload.py`)**: Deduplicates live `AttnRes` `committed_blocks` by Python object identity so `mb_8k = 2` / `mb_4k = 4` runs comfortably inside `218 GiB` HBM with zero OOM warnings.
- **Calibrated 93-layer learning rates** (line-search verified): `latent = 1.0e-5`, `ue4m3 = 1.0e-3`, `coupled = 1.0e-4`, `attn = 5.0e-6`, `dsa = 5.0e-6`, `res = 2.5e-6`, `kda_decay = 1.0e-6`, `router = 2.0e-6` (router frozen for first 10 steps, then `lambda_rtr = 0.02`; 24-layer DSA indexer auxiliary KL `lambda_idx = 0.02`).
- **Triton accelerators**: `kimi31_e8_triton_v2.py` (`F.grouped_mm` batched experts), `kimi31_dsa_triton.py`, and `kimi31_kda_triton.py`.

Result at `stage1/best` (`1.1950 bpw`, BF16 dense, `16 x 8K` + `16 x 2K` canary):
- `8K equal-11`: `0.753429 -> 0.407475` (`-45.9%`); `8K raw`: `1.1978 -> 0.624048` (`-47.9%`); `8K assistant`: `0.0408` (`93.72%` Top-1).
- `2K equal-11`: `0.306753 -> 0.204833` (`-33.2%`); `2K raw`: `0.4424 -> 0.296659`; `2K assistant`: `0.0584` (`92.67%` Top-1).

## Step 5: Post-Stage-1 Monte Carlo Fisher Rate Swap (`1.1950 -> 1.1480 bpw`)

To fit the entire 93-layer model pure-VRAM on five 96 GB Blackwell GPUs with `>1.0M` active KV tokens (`0.0 GiB` weight offload), run `encoder/post_s1_mcfisher_swap_b300.py`:

```bash
python3 encoder/post_s1_mcfisher_swap_b300.py \
  --model-dir /mnt/nvme/models/Kimi-K3.1-Pro \
  --encoded-dir /mnt/nvme/kimi31_sub2bit/encoded_init \
  --init-delta /mnt/nvme/kimi31_sub2bit/qad_run/stage1/best \
  --teacher-dir /mnt/nvme/kimi31/teacher_shards_wave1 \
  --sealed-dir /mnt/nvme/kimi31/sealed_teacher_logits \
  --out-dir /mnt/nvme/kimi31_sub2bit/encoded_swapped \
  --target-bpw 1.1480 \
  --mcfisher-seqs 64 \
  --promote-hysteresis 2.0 \
  --max-promote-frac 0.08
```

This estimates per-expert output sensitivity after Stage 1 alignment via unbiased Monte Carlo Fisher sampling (`y ~ P_T`), re-solves global MCKP at `1.1480 bpw` (`66,289` at `8b`, `4,381` at `10b`, `11,762` at `12b`, zero expert pruning), and produces the final shipped artifact pair (`encoded_swapped/` + `swapped_delta/`). On the `16 x 8K` canary (BF16 dense), the `-0.047 bpw` compression step moves equal-11 KLD from `0.407475` to `0.421344` (`+0.0139` nats) and `2K` equal-11 from `0.204833` to `0.221620` (`+0.0168` nats).

## Step 6: Stage 2 Lattice-STE & Stage 3 Cooldown (Implemented, Excluded from Shipped Artifact)

`qad/train_kimi31_e8_qad_b300.py` also implements Stage 2 blockwise Voronoi-interior ParetoQ `E_8` Lattice-STE (with EMA code-locking hysteresis and strict canary commit/rollback gating) and Stage 3 global low-LR cooldown with dense QAT STE, plus Stage 4 on-policy distillation (`qad/stage4_opd/`).

In the Kimi-K3.1-Pro campaign, Stage 2 blockwise updates on blocks `B00` and `B01` (`asst_weight = 1.5` and `1.0`) showed minor canary drift (`0.4212 -> 0.4229` and `0.4212 -> 0.4234`) and were automatically rejected by the commit gate; a global Stage 2 run on Wave 2 shards was stopped at Step 10 (`0.4287` during peak warmup) at campaign end. Consequently, the published checkpoint is strictly `encoded_swapped + swapped_delta` (Phase 1 + Stage 1 15.2M-token QAD + MC-Fisher swap). Future campaigns intending to unlock additional KLD reduction from Stage 2 Lattice-STE should reduce initial ParetoQ LR below `1e-5` and train end-to-end with longer cosine decay rather than blockwise discrete flips.

## Step 7: Full-Vocabulary IEEE-754 FP64 KLD Verification

Score the shipped checkpoint at both declared `mixed_nvfp4_mxfp8` serving precision and stored `bf16` dense precision:

```bash
python3 eval/eval_final_kindlingai_and_optb_b300.py \
  --encoded-dir /mnt/nvme/kimi31_sub2bit/encoded_swapped \
  --delta-ckpt /mnt/nvme/kimi31_sub2bit/encoded_swapped/swapped_delta

python3 eval/eval_kimi31_fp64_b300.py \
  --encoded-dir /mnt/nvme/kimi31_sub2bit/encoded_swapped \
  --delta-ckpt /mnt/nvme/kimi31_sub2bit/encoded_swapped/swapped_delta \
  --suite full \
  --out-json results/kld/eval_final_128x8k_512x2k.json
```

To reproduce all role-span (`prompt` vs `assistant`), KL-mass-share, and entropy-bucket (`low_H`, `mid_H`, `high_H`) tables from the saved receipts locally:

```bash
python3 eval/analyze_kld_decomposition.py
```

## Step 8: Package Checkpoint and Export Pure-VRAM TP=5 / DCP=5 Flare Core

1. Assemble the local Hugging Face snapshot (`92` E8 layers + `96` retained BF16/FP32 shards + `packaging/config.json`) using `packaging/build_local_hyperflare_snapshot.py` and publish via `packaging/upload_kimi31_e8_checkpoint_to_hf.py` and `packaging/publish_kimi31_e8_model_card.py`.
2. Apply the three runtime patches in `runtime/patches/` onto their pinned base commits (`flashinfer/b12x`, `hyperflare-inference v0.7.1`, `hyperflare-recipes`).
3. Run the 2-layer multi-rank AOT preflight tests (`tests/models/test_kimi31_tp5_opt_b_pp_aot_preflight_cuda.py`) before full 93-layer export using `runtime/flare-v070-export.toml`.
4. Verify end-to-end serving under unpinned default sampling (never `temperature = 0`) across decode/prefill throughput, `lavd-test`, `estonia`, `hotel-lights`, `256K` Needle-in-a-Haystack, and `128K` Tier-2 ZKV1 prefix-cache restore (`eval/serving_benchmarks/`).
