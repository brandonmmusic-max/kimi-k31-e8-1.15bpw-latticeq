---
license: other
license_name: kimi-k3.1-pro
base_model: moonshotai/Kimi-K3.1-Pro
tags:
- distillation
- qad
- logits
- teacher
- kimi
- kimi-k3.1
---

# Kimi-K3.1-Pro QAD Sparse Teacher Shards

Sparse next-token teacher supervision and internal routing targets extracted from the official release of
[moonshotai/Kimi-K3.1-Pro](https://huggingface.co/moonshotai/Kimi-K3.1-Pro)
(revision `80aff651e9b2d2f5b9f70f92a0a7a77054418e16`) for quantization-aware distillation (QAD) of
Kimi-K3.1-Pro.

Built with [Moonshot AI](https://huggingface.co/moonshotai)'s `Kimi-K3.1-Pro`,
[SGLang](https://github.com/sgl-project/sglang), [FlashInfer](https://github.com/flashinfer-ai/flashinfer), and
public ungated datasets from NVIDIA and KindlingAI — see [Credits](#credits) and [CREDITS.md](CREDITS.md).

Released under the license of the base model (`kimi-k3.1-pro`). Upstream token sequences originate from public
datasets that retain their respective dataset-card licenses (see [Data sources and licenses](#data-sources-and-licenses)).

## Contents

- `stage2_wave2/` (7,036 sequences, 50,118,656 tokens, 46 uncompressed PAX tarballs of ~2.75 GiB each + `manifest.json`):
  85% 8,192-token sequences and 15% 4,096-token sequences with a 50% anchor / 28% agentic+terminal / 22% software-engineering domain mix.
- `stage3_1500/` (1,500 sequences, 10,686,464 tokens, 10 uncompressed PAX tarballs of ~2.75 GiB each + `manifest.json`):
  stratified disjoint sequences from the same 50% anchor / 28% agentic+terminal / 22% software-engineering distribution for cooldown distillation.
- `corpora/`:
  - `kindlingai_heldout_41x2k.pt` and `kindlingai_heldout_41x2k_provenance.json`: 41 public held-out 2,048-token evaluation sequences from `kindlingai/exlr8` tokenized with the `moonshotai/Kimi-K3.1-Pro` tokenizer.
  - `kimi31_stage2_nv_manifest.json` and `kimi31_corpus_manifest.json`: domain composition, sequence shapes, and 13-gram disjointness audit manifests.
- `SHA256SUMS.json`: complete file inventory with exact byte counts and SHA-256 digests for every tarball and metadata file.

## Per-Shard Tensor Schema (`.pt` Files Inside Tarballs)

Each sequence shard (`long_XXXXX.pt` for `S = 8192`, `short_XXXXX.pt` for `S = 4096`) is a PyTorch dictionary with
exact next-token targets (`row t` predicts `input_ids[t + 1]`, `L = S - 1` next-token positions):

| Key | Dtype | Shape | Description |
| :--- | :--- | :--- | :--- |
| `input_ids` | `int32` | `[S]` | Native Kimi XTML token IDs (`0` `[BOS]`@0) |
| `topk_ids` | `int32` | `[L, 128]` | Top-128 exact vocabulary token IDs across the 163,840-token vocabulary |
| `topk_probs` | `float16` | `[L, 128]` | Exact probabilities for `topk_ids` computed in FP32 from full-vocabulary `logsumexp` |
| `tail_mass` | `float16` | `[L]` | Remaining probability mass `clamp(1 - sum(topk_probs), min=0)` outside top-128 |
| `teacher_lse` | `float32` | `[L]` | Exact FP32 full-vocabulary `logsumexp` normalization constant |
| `idx_layer_ids` | `int32` | `[24]` | Layer indices of all 24 MLA+DSA full-attention layers |
| `idx_topk_ids` | `int16` | `[24, ceil(S/4), 32]` | Top-32 causal DSA indexer key positions (`idx_stride = 4`, canonical scale `128**-0.5`) |
| `idx_topk_probs` | `float16` | `[24, ceil(S/4), 32]` | Exact softmax probabilities for `idx_topk_ids` |
| `router_layer_ids` | `int32` | `[92]` | Layer indices of all 92 MoE layers (`L1..L92`) |
| `router_topk_ids` | `int16` | `[92, ceil(S/8), 24]` | Top-24 routed expert IDs per MoE layer (`router_stride = 8`) |
| `router_topk_biased_scores` | `float16` | `[92, ceil(S/8), 24]` | Centered teacher sigmoid router scores (including `e_score_correction_bias`) |
| `attn_res_routing_probs` | `float16` | `[16, S//8, 9]` | Exact FP32-computed `AttnRes` depth-routing softmax distributions across the 16 canonical sites (`L in {12,24,36,48,60,72,84}` pre-commit `attn_res` and post-commit `mlp_res`, `L92.mlp_res`, and `output_attn_res`; zero-padded to `R_max = 9`, `attn_res_stride = 8`) |
| `attn_res_site_layers` | `int32` | `[16]` | Layer index for each of the 16 `AttnRes` sites (`93` denotes final `output_attn_res`) |
| `attn_res_site_kinds` | `int8` | `[16]` | Site kind (`0 = pre-commit attn_res`, `1 = post-commit mlp_res`, `2 = output_attn_res`) |
| `attn_res_site_valid_r` | `int8` | `[16]` | Active candidate depth count `R` per site (`[2,3,3,4,4,5,5,6,6,7,7,8,8,9,9,9]`) |
| `domain` / `domain_group` | `str` | scalar | Fine-grained domain name and group (`anchor`, `agentic`, `swe`) |

## Generation and Disjointness Verification

- **Teacher execution**: official `moonshotai/Kimi-K3.1-Pro` MXFP4 checkpoint (`rev 80aff651e9b2d2f5b9f70f92a0a7a77054418e16`)
  served with SGLang `TP=8 / EP=8` (`flashinfer_mxfp4`) on an 8x NVIDIA B300 node, extracting full-vocabulary FP32
  top-128 distributions, 24-layer DSA top-32 indexers (`softmax_scale = 128**-0.5`), 92-layer centered MoE routers,
  and 16-site `AttnRes` depth-routing softmax distributions.
- **Evaluation disjointness**: all training sequences pass an independent stride-1 13-gram overlap screen against the
  entire sealed evaluation suite (`brandonmusic/Kimi-K3.1-Pro-Teacher-Logits`: 128 x 8,192 windows and 512 x 2,048 cuts)
  with zero sequences exceeding the 0.5% content 13-gram ceiling and zero exact document duplicates across splits.

## Data sources and licenses

Token sequences in `stage2_wave2/` and `stage3_1500/` are rendered natively in Kimi XTML from public ungated datasets;
each dataset retains the license on its respective dataset card:

- **NVIDIA Agentic and Terminal (28%)**: `nvidia/Nemotron-SFT-Agentic-v4` (`tool_calling.jsonl`, `knowledge_agent.jsonl`),
  `nvidia/Nemotron-Terminal-Corpus`, and `nvidia/Nemotron-Agentic-v1` (`interactive_agent.jsonl`, `tool_calling.jsonl`).
- **NVIDIA Software Engineering (22%)**: `nvidia/Nemotron-SFT-SWE-v3`, `nvidia/SWE-Zero-openhands-trajectories`, and
  `nvidia/Open-SWE-Traces`.
- **NVIDIA Anchor Domains (50%)**: `nvidia/Nemotron-SFT-Math-v4`, `nvidia/Nemotron-SFT-Instruction-Following-Chat-v3`,
  `nvidia/Nemotron-SFT-Competitive-Programming-v2`, `nvidia/Nemotron-SFT-Science-v2`,
  `nvidia/Nemotron-SFT-Long-Context-Transduction-v1`, `nvidia/Nemotron-SFT-Multilingual-v2`,
  `nvidia/Nemotron-SFT-Safety-v2`, `nvidia/Nemotron-Pretraining-Legal-v1`, and
  `nvidia/Nemotron-Pretraining-Dataset-sample`.
- **KindlingAI Held-Out Evaluation Pack (`corpora/kindlingai_heldout_41x2k.pt`)**: derived from the 41 public held-out
  rows in `kindlingai/exlr8` (`calibration/sources/*.jsonl`, `rows.json`).

## Credits

- **Base model**: [Moonshot AI](https://huggingface.co/moonshotai) — `moonshotai/Kimi-K3.1-Pro` (`kimi-k3.1-pro`
  license, revision `80aff651e9b2d2f5b9f70f92a0a7a77054418e16`).
- **Inference engine and kernels**: [SGLang](https://github.com/sgl-project/sglang) (Apache-2.0) and
  [FlashInfer](https://github.com/flashinfer-ai/flashinfer) (Apache-2.0).
- **Source training datasets (NVIDIA)**: `nvidia/Nemotron-SFT-Agentic-v4`, `nvidia/Nemotron-Terminal-Corpus`,
  `nvidia/Nemotron-Agentic-v1`, `nvidia/Nemotron-SFT-SWE-v3`, `nvidia/SWE-Zero-openhands-trajectories`,
  `nvidia/Open-SWE-Traces`, `nvidia/Nemotron-SFT-Math-v4`, `nvidia/Nemotron-SFT-Instruction-Following-Chat-v3`,
  `nvidia/Nemotron-SFT-Competitive-Programming-v2`, `nvidia/Nemotron-SFT-Science-v2`,
  `nvidia/Nemotron-SFT-Long-Context-Transduction-v1`, `nvidia/Nemotron-SFT-Multilingual-v2`,
  `nvidia/Nemotron-SFT-Safety-v2`, `nvidia/Nemotron-Pretraining-Legal-v1`, and
  `nvidia/Nemotron-Pretraining-Dataset-sample`.
- **Included held-out evaluation corpus**: tokenized from the 41 public held-out rows of
  [kindlingai/exlr8](https://github.com/kindlingai/exlr8) (`calibration/sources/*.jsonl`, `rows.json`) with the
  official `moonshotai/Kimi-K3.1-Pro` tokenizer.
