# LatticeQ (`Kimi-K3.1-Pro` at `1.1480 bpw` `E_8 -> FP4` + QAD)

Complete quantization encoder, QAD distillation engine, corpus and SGLang teacher-extraction pipeline, IEEE-754 FP64 KLD evaluation harness, SM120 Blackwell `b12x` + Hyperflare TP=5/DCP=5 runtime patches, raw evaluation receipts, and large-MoE porting guide for [`brandonmusic/Kimi-K3.1-Pro-E8-1.15bpw`](https://huggingface.co/brandonmusic/Kimi-K3.1-Pro-E8-1.15bpw).

## Summary of Shipped Artifact

- **Base model**: `moonshotai/Kimi-K3.1-Pro` (`rev 80aff651e9b2d2f5b9f70f92a0a7a77054418e16`, `2.8T` total / `104B` active, `93` layers, `896` routed experts/layer, `2.7227T` routed parameters, `69` KDA + `24` MLA/DSA, `16`-site `AttnRes`, MoonViT vision).
- **Routed expert quantization (`kimi31_e8_contract_c.v1`)**: Zero expert pruning (`82,432 / 82,432` experts retained) encoded in three mixed-rate 8-dimensional Gosset lattice (`E_8`) sub-codebooks that decode directly in GPU registers into native Blackwell FP4 (`E2M1`) Tensor Core operands:
  - `66,289` experts (`80.42%`) at `8` bits/vec (`1.00 bpw`, `e8_8b`)
  - `4,381` experts (`5.31%`) at `10` bits/vec (`1.25 bpw`, `e8_10b_shell`)
  - `11,762` experts (`14.27%`) at `12` bits/vec (`1.50 bpw`, `e8h_12b_shfl`)
  - Effective routed bitrate: **`1.1480 bpw`** (`1.0846 bpw` codes + `0.0634 bpw` `float8_e4m3fn` group-128 & coupled scales; `363.88 GiB` on disk).
- **Non-routed weights (`mixed_nvfp4_mxfp8`)**: Stored unquantized in BF16/FP32 on disk (`106.88 GiB` across `96` shards, **`470.76 GiB`** total checkpoint); `packaging/config.json` declares a sensitivity-stratified TP=5 serving map retaining KDA decay/forget, `AttnRes`, routers, DSA indexers, embeddings, and `lm_head` in BF16/FP32, MLA/DSA/KDA-gate/routed-latent/MoonViT in MXFP8, and KDA QKV/output, Layer 0 MLP, and shared experts in NVFP4-4/6 (`+0.004..0.011` nats vs BF16 dense).
- **Post-quantization distillation**: `15.2M`-token Stage 1 global non-lattice + scale QAD (`58` steps on `8 x NVIDIA B300`, E8 codes frozen) followed by unbiased Monte Carlo Fisher sensitivity re-allocation (`1.1950 -> 1.1480 bpw`, `encoded_swapped + swapped_delta`). Stage 2 blockwise ParetoQ Lattice-STE is implemented in `qad/` but was excluded from the shipped checkpoint by the strict canary commit gate.

## Key Measurements

### Full-Vocabulary IEEE-754 FP64 KLD (`results/kld/`, reproducible via `python3 eval/analyze_kld_decomposition.py`)

| Evaluation Panel | Positions | Equal-11 Mean KLD | Raw Mean KLD | All-Token Top-1 | Assistant KLD (Weighted / Eq-9) | Assistant Top-1 | Prompt/Tool KLD (KL Mass Share) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Sealed `windows-8192` (`128 x 8K`, `mixed_nvfp4_mxfp8`) | `1,048,448` | **`0.394126`** | `0.438628` | `81.32%` | **`0.049463`** / **`0.051358`** | **`92.55%`** | `1.074113` (`93.01%`) |
| Sealed `cuts-2048` (`512 x 2K`, `mixed_nvfp4_mxfp8`) | `1,048,064` | **`0.288510`** | `0.306446` | `82.98%` | **`0.073911`** / `0.072486` | **`90.54%`** | `0.415274` (`92.31%`) |
| Public KindlingAI `41 x 2K` (`mixed_nvfp4_mxfp8` / `bf16`) | `83,927` | — | **`0.373855`** / `0.367171` | `79.70%` / `80.10%` | **`0.076513`** / `0.072110` (`reasoning.jsonl`, sole pure `xtml_chat` slice) | — | `31/41` rows are unformatted `raw_text` (`zh = 0.671`, `prose = 0.480`, `n_asst = 0`); in XTML assistant mode, `chat_if = 0.0574` and `multilingual = 0.0635` |

### Pure-VRAM Serving Verification (`5 x RTX PRO 6000 Blackwell`, Flare `v0.7.1`, `TP=5 / DCP=5`, `results/serving/`)

- **Footprint**: `433.3 GiB` fixed GPU VRAM (`0.0 GiB` weight offload), **`1,073,920`** active GPU VRAM KV tokens (`21.1 GiB`), `112.0 GiB` Tier-2 Host RAM ZKV1 prefix cache (`~9..11M` compressed KV tokens), `DFlash2 W=8` speculative decoding, full `1,048,320` max sequence length.
- **Throughput**: Cold prefill `1,960 / 2,004 / 1,972 / 1,902.5 tok/s` (`8K / 64K / 128K / 256K`); sustained decode `93.7 / 150.1 / 210.9 / 284.4 tok/s` (`C=1 / C=2 / C=4 / C=8`); coding peak `181.84 / 200.66 tok/s` (median / best); `123K` Tier-2 ZKV1 host-RAM restore in `691.9 ms` (`13.12 GB/s`).
- **Capability & long-context suite**: **`55 / 55` (`100.0%`)** cumulative across Flare `v0.7.0` and `v0.7.1` (`15/15` `lavd-test`, `15/15` `estonia`, `15/15` `hotel-lights`, `10/10` `256K` Needle-in-a-Haystack across depths `5%..95%`, `0` server errors, unpinned default sampling).

## Repository Layout

| Path | Contents |
|---|---|
| `docs/METHODOLOGY_AND_RECIPE.md` | End-to-end 8-stage reproduction runbook (corpus -> teacher extraction -> Phase 1 MCKP -> Stage 1 QAD -> MC-Fisher swap -> FP64 eval -> Flare export) |
| `docs/PORTING_GUIDE_LARGE_MOE.md` | Architecture-specific porting guide for **GLM-5.3 / GLM-5.3-Flash / GLM-5.4**, **DeepSeek-V4 / V4.1**, and **MiniMax M2.5 / M3 / M3.1-Flash** |
| `docs/KLD_AND_BENCHMARK_AUDIT.md` | Candid scientific assessment and head-to-head comparison against `kindlingai/Kimi-K3.1-Pro-exlr8-k1p5`, `KarLexAI/Kimi-K3.1-Pro-GGUF`, `EXL3 2-bit`, `GLM-5.3`, and `DeepSeek-V4.1` |
| `docs/CONTRACT_C_AND_RUNTIME_SPEC.md` | Binary storage contract (`kimi31_e8_contract_c.v1`), `E_8 -> FP4` codebooks, offline FWHT / TP=5 splits, and `mixed_nvfp4_mxfp8` serving map |
| `encoder/` | 3-rate `E_8 -> FP4` codec, `O(N log N)` global MCKP solver, Phase 1 streaming B300 encoder, post-Stage-1 MC-Fisher rate-swapper, and codec tests |
| `qad/` | 93-layer Kimi-K3.1-Pro QAD engine (`Stage 1/2/3`), `float8_e5m2` `Blockwise8BitAdamW`, exact 129-bucket `vocab_parallel_sparse_kl`, Triton E8/DSA/KDA kernels, pinned Host-RAM offload, Stage 4 OPD prep, and diagnostic/parity tests |
| `corpus_and_teacher/` | XTML corpus builders, 13-gram disjointness verifier, SGLang `TP=8/EP=8` teacher logit & routing/indexer/AttnRes extraction hooks, shard packer, and HF relay utility |
| `eval/` | Full-vocabulary IEEE-754 FP64 KLD evaluators (`128x8K`, `512x2K`, KindlingAI `41x2K`, `Opt B++` vs `BF16`), reproducible receipt analyzer (`analyze_kld_decomposition.py`), and Flare serving benchmark drivers |
| `packaging/` | Local snapshot assembler, Xet HF uploader, model card publisher, and canonical `config.json` |
| `runtime/` | Unified git patches for SM120 `b12x` (`e8_fp4_moe.py`, TP5/DCP5 collectives), `hyperflare-inference v0.7.1`, and `hyperflare-recipes`, plus `flare-v070-export.toml` |
| `manifests/` | Corpus disjointness manifests, KindlingAI `41x2K` SHA-256 provenance, and published HF card snapshots |
| `results/` | Raw FP64 KLD JSON receipts (`eval_final_*.json`, `stage_progression_summary.json`) and Flare `v0.7.0` / `v0.7.1` serving receipts |

## Companion Public Hugging Face Artifacts

- Quantized checkpoint (`470.76 GiB`): [`brandonmusic/Kimi-K3.1-Pro-E8-1.15bpw`](https://huggingface.co/brandonmusic/Kimi-K3.1-Pro-E8-1.15bpw)
- Sealed full-vocabulary FP32 teacher logits (`128 x 8K` + `512 x 2K`): [`brandonmusic/Kimi-K3.1-Pro-Teacher-Logits`](https://huggingface.co/datasets/brandonmusic/Kimi-K3.1-Pro-Teacher-Logits) (`rev 9de5cfc26d9bbd0550ae45a487e717dcc565a3a6`)
- Sparse QAD teacher shards (`60.8M` tokens + KindlingAI `41x2K` + serving receipts): [`brandonmusic/Kimi-K3.1-Pro-QAD-Teacher-Shards`](https://huggingface.co/datasets/brandonmusic/Kimi-K3.1-Pro-QAD-Teacher-Shards)

## Credits

- **Base model**: Moonshot AI (`moonshotai/Kimi-K3.1-Pro`, `rev 80aff651e9b2d2f5b9f70f92a0a7a77054418e16`).
- **GPU kernels & serving stack**: `b12x` by Luke Alonso (with Martin Vit and contributors), Hyperflare / Flare (`NVIDIA/hyperflare-inference`, `local-inference-lab/hyperflare-recipes`), FlashInfer, and SGLang.
- **Quantization lineage**: E8 lattice vector quantization builds on QuIP# (Tseng et al., ICML 2024), QTIP (Tseng et al., NeurIPS 2024), ExLlamaV3 / EXL3 (turboderp and contributors), and FP4-operand register-decode patterns from KQuant / QSRT and `b12x`.
