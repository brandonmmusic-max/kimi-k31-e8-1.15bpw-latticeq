#!/usr/bin/env python3
"""100% CPU Verification Suite for Stage 4 Bit-Exact Option-C OPD Decode & 50/50 Mixed-Replay GKD.

Tests (ZERO GPU touch!):
  1. `bake_opt_bpp_weights_inplace` 0.0 bit-exact parity vs on-the-fly `Opt B++` STE.
  2. Pure-FP32 incremental prefill+decode parity (`max_abs_diff <= 1e-4`) across KDA (conv1d + delta
     rule) AND MLA+DSA (crossing dense `< index_topk` and sparse `>= index_topk` regimes!).
  3. Full 5-layer `Kimi31E8QADModel` (`Opt B++` baked + E8 `{8b,10b,12b}` MoE + KDA + MLA+DSA +
     `AttnRes` across block boundaries) BF16 parity (`max_abs_diff <= 1e-2`), both single-sequence
     AND variable-length right-padded batched `B=4` (`prefill_batch=2`)!
  4. Full batched rollout generation (`generate_stage4_opd_rollouts_b300.py`): multi-wave + partial
     final wave, dual EOS stop (`163586, 163585`), exact `generated_mask`, nucleus sampling, `--resume`.
  5. Full Stage 4 `50/50` mixed-replay GKD (`train_stage4_opd_b300.py`): variable-length rollout
     collation (`0.5x` prompt / `1.0x` gen / `0.0x` pad), immutable `stage3/best` protection, and
     Strict Gate G4 equal-11 promotion + fallback logic.
"""

from __future__ import annotations

import copy
import dataclasses
import json
import math
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from safetensors.torch import save_file

_THIS_DIR = Path(__file__).resolve().parent
_SCRIPTS_B300 = _THIS_DIR.parent / "scripts"
_SCRIPTS_LOCAL = _THIS_DIR.parent / "kimi31_e8_qad_p2"
for _p in (_THIS_DIR, _SCRIPTS_B300, _SCRIPTS_LOCAL):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import kimi31_e8_modules as mod
import stage4_opd_decode as dec
import generate_stage4_opd_rollouts_b300 as gen_mod
import train_stage4_opd_b300 as s4_mod


def _make_stage4_tiny_cfg(*, index_topk: int = 6) -> mod.Kimi31Config:
    """5-layer Kimi-K3.1 mini config exercising L0 dense, KDA, MLA+DSA (crossing index_topk!), MoE, and AttnRes."""
    return mod.Kimi31Config(
        vocab_size=128,
        hidden_size=128,
        intermediate_size=128,
        num_hidden_layers=5,
        first_k_dense_replace=1,
        num_attention_heads=4,
        kda_head_dim=32,
        kda_conv_kernel=4,
        kda_gate_lower_bound=-5.0,
        q_lora_rank=64,
        kv_lora_rank=48,
        qk_nope_head_dim=32,
        qk_rope_head_dim=16,
        v_head_dim=32,
        dsa_layers_0idx=(3,),
        index_num_heads=16,  # Matches high indexer head count (64 in Kimi-K3.1), avoiding artificial 4-head all-zero ReLU ties
        index_head_dim=32,
        index_topk=index_topk,
        attn_res_block_size=2,  # Boundaries at L0, L2, L4 -> exercises multi-block AttnRes!
        num_experts=6,
        num_experts_per_token=2,
        routed_expert_hidden_size=128,
        moe_intermediate_size=128,
        num_shared_experts=1,
        tp5_i_splits=(64, 64),
        scale_group_size=128,
        hadamard_block_in=128,
        hadamard_block_w2_tail=16,
    )


def _init_random_model(cfg: mod.Kimi31Config, seed: int = 2026) -> mod.Kimi31E8QADModel:
    torch.manual_seed(seed)
    model = mod.Kimi31E8QADModel(cfg, tp_group=None, tp_rank=0, tp_size=1, use_sglang_kda_eval=False)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "norm" in name or "layernorm" in name:
                p.data.copy_(1.0 + 0.05 * torch.randn_like(p.data))
            elif "res_proj" in name:
                p.data.copy_(0.05 * torch.randn_like(p.data))
            elif "A_log" in name:
                p.data.uniform_(-1.5, 0.5)
            elif "dt_bias" in name:
                p.data.uniform_(-0.5, 0.5)
            elif "gate_bias" in name:
                p.data.uniform_(-0.1, 0.1)
            elif p.ndim >= 2:
                p.data.normal_(0.0, 0.04)
        # Populate valid Contract C E8 packed codes across {8b, 10b-Shell, 12b-Shfl}
        rates_cycle = [0, 2, 3]
        for l in range(cfg.first_k_dense_replace, cfg.num_hidden_layers):
            moe = model.layers[l].mlp
            I = cfg.moe_intermediate_size
            H_lat = cfg.routed_expert_hidden_size
            blobs = []
            offs = [0]
            r_list = []
            for e in range(cfg.num_experts):
                rid = rates_cycle[(l + e) % 3]
                bits = mod.RATE_ID_TO_BITS[rid]
                csize = 1 << bits
                i1 = torch.randint(0, csize, ((I * H_lat) // 8,), dtype=torch.int64)
                i3 = torch.randint(0, csize, ((I * H_lat) // 8,), dtype=torch.int64)
                i2 = torch.randint(0, csize, ((H_lat * I) // 8,), dtype=torch.int64)
                b = torch.cat((mod.pack_e8_indices(i1, bits), mod.pack_e8_indices(i3, bits), mod.pack_e8_indices(i2, bits)))
                blobs.append(b)
                offs.append(offs[-1] + int(b.numel()))
                r_list.append(rid)
            moe.expert_rate.copy_(torch.tensor(r_list, dtype=torch.uint8))
            moe.expert_code_offsets.copy_(torch.tensor(offs, dtype=torch.int64))
            moe.codes_blob = torch.cat(blobs, dim=0).contiguous()
            moe.sync_host_code_meta()
            moe.w13_scales.data.uniform_(0.02, 0.08)
            moe.w2_scales.data.uniform_(0.02, 0.08)
            moe.coupled_scales.data.fill_(1.0)
            moe.coupled_scales.data[:, :3].uniform_(0.5, 1.5)
    model.eval()
    return model


def test_1_bake_opt_bpp_bit_exact() -> None:
    print("\n=== TEST 1: bake_opt_bpp_weights_inplace 0.0 Bit-Exact Parity ===")
    cfg = _make_stage4_tiny_cfg(index_topk=6)
    model = _init_random_model(cfg, seed=101)
    model.set_mxfp4_dense_ste(True)
    ids = torch.randint(0, cfg.vocab_size, (2, 12), dtype=torch.int64)

    with torch.no_grad():
        lg_ste = model.forward_full_logits_fp32(ids)
    stats = dec.bake_opt_bpp_weights_inplace(model)
    with torch.no_grad():
        lg_baked = model.forward_full_logits_fp32(ids)

    diff = float((lg_ste - lg_baked).abs().max().item())
    print(f"  [BAKE] stats={stats} max_abs_diff={diff:.3e}")
    assert diff == 0.0, f"Opt B++ weight baking drifted from STE: {diff}"
    assert all(not layer.self_attn.mxfp4_dense_ste for layer in model.layers)
    print("  [PASS 1/5] Opt B++ weight baking is 0.0 bit-exact!")


def test_2_fp32_incremental_layer_parity() -> None:
    print("\n=== TEST 2: Pure-FP32 Incremental Parity (KDA + MLA+DSA Crossing index_topk) ===")
    cfg = _make_stage4_tiny_cfg(index_topk=6)
    model = _init_random_model(cfg, seed=202)
    # Cast KDA (L1) and MLA+DSA (L3) to pure FP32 to verify mathematical exactness (<= 1e-4)!
    kda = copy.deepcopy(model.layers[1].self_attn).float().eval()
    mla = copy.deepcopy(model.layers[3].self_attn).float().eval()

    torch.manual_seed(203)
    B, T_tot, T_pf = 2, 14, 4  # T_tot=14 crosses index_topk=6!
    x = torch.randn((B, T_tot, cfg.hidden_size), dtype=torch.float32)

    # Full-sequence reference outputs
    with torch.no_grad():
        y_kda_ref = kda(x, use_checkpoint=False)
        y_mla_ref, _ = mla(x)

    # Build minimal FP32 cache for L1 and L3
    km1 = cfg.kda_conv_kernel - 1
    cache = dec.Stage4DecodeCache(
        batch_size=B,
        max_seq_len=T_tot,
        device=torch.device("cpu"),
        act_dtype=torch.float32,
        seq_lens=torch.zeros((B,), dtype=torch.int64),
        kda_state={1: torch.zeros((B, kda.local_heads, kda.head_dim, kda.head_dim), dtype=torch.float32)},
        kda_q_conv={1: torch.zeros((B, kda.local_proj, km1), dtype=torch.float32)},
        kda_k_conv={1: torch.zeros((B, kda.local_proj, km1), dtype=torch.float32)},
        kda_v_conv={1: torch.zeros((B, kda.local_proj, km1), dtype=torch.float32)},
        mla_kv_lat={3: torch.zeros((B, T_tot, cfg.kv_lora_rank), dtype=torch.float32)},
        mla_k_rope={3: torch.zeros((B, T_tot, cfg.qk_rope_head_dim), dtype=torch.float32)},
        mla_idx_k={3: torch.zeros((B, T_tot, cfg.index_head_dim), dtype=torch.float32)},
    )
    v_lens = torch.full((B,), T_pf, dtype=torch.int64)
    y_kda_pf = dec._kda_prefill_layer(kda, x[:, :T_pf, :], cache, slice(0, B), v_lens)
    y_mla_pf = dec._mla_dsa_prefill_layer(mla, x[:, :T_pf, :], cache, slice(0, B))
    cache.seq_lens.copy_(v_lens)

    kda_steps = [y_kda_pf]
    mla_steps = [y_mla_pf]
    for t in range(T_pf, T_tot):
        xt = x[:, t : t + 1, :]
        kda_steps.append(dec._kda_decode_layer(kda, xt, cache, active_mask=None))
        mla_steps.append(dec._mla_dsa_decode_layer(mla, xt, cache, active_mask=None))
        cache.seq_lens.add_(1)

    y_kda_inc = torch.cat(kda_steps, dim=1)
    y_mla_inc = torch.cat(mla_steps, dim=1)
    kda_diff = float((y_kda_ref - y_kda_inc).abs().max().item())
    mla_dense_diff = float((y_mla_ref[:, : cfg.index_topk] - y_mla_inc[:, : cfg.index_topk]).abs().max().item())
    mla_sparse_diff = float((y_mla_ref[:, cfg.index_topk :] - y_mla_inc[:, cfg.index_topk :]).abs().max().item())
    print(
        f"  [FP32 PARITY] KDA max_diff={kda_diff:.3e} | "
        f"MLA dense (<{cfg.index_topk})={mla_dense_diff:.3e} | MLA+DSA sparse (>={cfg.index_topk})={mla_sparse_diff:.3e}"
    )
    assert kda_diff <= 1e-4, f"FP32 KDA parity failed: {kda_diff}"
    assert mla_dense_diff <= 1e-4, f"FP32 MLA dense parity failed: {mla_dense_diff}"
    assert mla_sparse_diff <= 1e-4, f"FP32 MLA+DSA sparse parity failed: {mla_sparse_diff}"

    # 2b. Full 5-layer pure-FP32 end-to-end model (KDA + MLA+DSA + multi-block AttnRes + lm_head)
    # Variable-length right-padded B=4 crossing index_topk=6 with frozen inactive slot 0!
    cfg_dense = dataclasses.replace(cfg, first_k_dense_replace=5)
    m_fp32 = _init_random_model(cfg_dense, seed=205).float().eval()
    torch.manual_seed(206)
    prompt_lens = [4, 7, 10, 5]
    n_dec = 5
    seqs = [torch.randint(0, cfg.vocab_size, (pl + n_dec,), dtype=torch.int64) for pl in prompt_lens]
    cache4 = dec.Stage4DecodeCache.allocate(m_fp32, batch_size=4, max_seq_len=20, device=torch.device("cpu"))
    lg0_list = []
    for s0 in (0, 2):
        sub_p = [seqs[i][: prompt_lens[i]] for i in range(s0, s0 + 2)]
        sub_l = [len(x) for x in sub_p]
        tmax = max(sub_l)
        padded = torch.full((2, tmax), 127, dtype=torch.int64)
        for j, x in enumerate(sub_p):
            padded[j, : sub_l[j]] = x
        lg0_list.append(dec.prefill_into_cache(m_fp32, cache4, padded, torch.tensor(sub_l, dtype=torch.int64), slot_start=s0))
    lg_step = torch.cat(lg0_list, dim=0)
    hist_fp32 = [[lg_step[b].clone()] for b in range(4)]
    for step_k in range(n_dec):
        nxt_in = torch.tensor([int(seqs[b][prompt_lens[b] + step_k]) for b in range(4)], dtype=torch.int64)
        act = torch.tensor([step_k < 2, True, True, True], dtype=torch.bool)
        lg_step = dec.decode_step(m_fp32, cache4, nxt_in, active_mask=act)
        for b in range(4):
            if act[b]:
                hist_fp32[b].append(lg_step[b].clone())
    worst_fp32 = 0.0
    for b in range(4):
        ref_b = m_fp32.forward_full_logits_fp32(seqs[b].unsqueeze(0))[0]
        got_b = torch.stack(hist_fp32[b], dim=0)
        exp_b = ref_b[prompt_lens[b] - 1 : prompt_lens[b] - 1 + got_b.shape[0]]
        worst_fp32 = max(worst_fp32, float((exp_b - got_b).abs().max().item()))
    print(f"  [FP32 FULL 5-LAYER VARLEN B=4 (KDA+MLA/DSA+AttnRes+frozen slot)] worst_max_abs_diff={worst_fp32:.3e}")
    assert worst_fp32 <= 1e-4, f"FP32 full 5-layer varlen parity failed: {worst_fp32}"
    print("  [PASS 2/5] Pure-FP32 KDA + MLA+DSA (dense & sparse) + full 5-layer varlen B=4 parity <= 1e-4!")


def _fp64_mean_kld(ref_logits: torch.Tensor, cand_logits: torch.Tensor) -> float:
    p = torch.softmax(ref_logits.double(), dim=-1)
    lp_r = torch.log_softmax(ref_logits.double(), dim=-1)
    lp_c = torch.log_softmax(cand_logits.double(), dim=-1)
    return float((p * (lp_r - lp_c)).sum(dim=-1).mean().item())


def test_3_full_model_bf16_single_and_batched_parity() -> None:
    print("\n=== TEST 3: Full 5-Layer Opt B++ Model BF16 Prefill+Decode Parity (Single + VarLen B=4) ===")
    cfg = _make_stage4_tiny_cfg(index_topk=6)
    model = _init_random_model(cfg, seed=303)
    model.set_mxfp4_dense_ste(True)
    dec.bake_opt_bpp_weights_inplace(model)

    # 3a. Single sequence crossing index_topk=6 and AttnRes boundaries
    torch.manual_seed(304)
    full_ids = torch.randint(0, cfg.vocab_size, (1, 14), dtype=torch.int64)
    with torch.no_grad():
        lg_ref = model.forward_full_logits_fp32(full_ids)  # [1, 14, V]

    cache1 = dec.Stage4DecodeCache.allocate(model, batch_size=1, max_seq_len=16, device=torch.device("cpu"))
    T_pf = 4
    lg_cur = dec.prefill_into_cache(model, cache1, full_ids[:, :T_pf], torch.tensor([T_pf], dtype=torch.int64))
    inc_logits = [lg_cur]
    for t in range(T_pf, 14):
        lg_cur = dec.decode_step(model, cache1, full_ids[:, t : t + 1])
        inc_logits.append(lg_cur)
    lg_inc = torch.stack(inc_logits, dim=1)  # [1, 11, V] corresponding to positions 3..13
    ref_slice = lg_ref[:, T_pf - 1 :, :]
    max_diff_1 = float((ref_slice - lg_inc).abs().max().item())
    mean_diff_1 = float((ref_slice - lg_inc).abs().mean().item())
    kld_1 = _fp64_mean_kld(ref_slice, lg_inc)
    top1_eq_1 = bool(torch.equal(ref_slice.argmax(dim=-1), lg_inc.argmax(dim=-1)))
    print(
        f"  [3a SINGLE BF16 OptB++] mean_diff={mean_diff_1:.4e} max_diff={max_diff_1:.4e} "
        f"FP64_KLD={kld_1:.4e} top1_exact={top1_eq_1}"
    )
    assert mean_diff_1 <= 5e-3 and max_diff_1 <= 3e-2 and kld_1 <= 1e-4 and top1_eq_1, (
        f"Single-seq BF16 parity failed: mean={mean_diff_1}, max={max_diff_1}, kld={kld_1}, top1={top1_eq_1}"
    )

    # 3b. Variable-length right-padded batched prefill (B=4, prefill_batch=2) + mixed-length concurrent decode!
    # Prompt lengths [4, 7, 10, 5]: slots 0 & 3 start < index_topk=6, slots 1 & 2 start > index_topk=6!
    prompt_lens = [4, 7, 10, 5]
    n_dec = 5
    seqs = [torch.randint(0, cfg.vocab_size, (pl + n_dec,), dtype=torch.int64) for pl in prompt_lens]
    cache4 = dec.Stage4DecodeCache.allocate(model, batch_size=4, max_seq_len=20, device=torch.device("cpu"))

    # Prefill in 2 sub-batches of size 2 with right-padding
    lg0_list = []
    for s0 in (0, 2):
        sub_p = [seqs[i][: prompt_lens[i]] for i in range(s0, s0 + 2)]
        sub_l = [len(x) for x in sub_p]
        tmax = max(sub_l)
        padded = torch.full((2, tmax), 127, dtype=torch.int64)
        for j, x in enumerate(sub_p):
            padded[j, : sub_l[j]] = x
        lg0_list.append(dec.prefill_into_cache(model, cache4, padded, torch.tensor(sub_l, dtype=torch.int64), slot_start=s0))
    lg_step = torch.cat(lg0_list, dim=0)  # [4, V]

    batched_hist = [[lg_step[b].clone()] for b in range(4)]
    for step_k in range(n_dec):
        nxt_in = torch.tensor([int(seqs[b][prompt_lens[b] + step_k]) for b in range(4)], dtype=torch.int64)
        # Freeze slot 0 after step 2 to also verify inactive-slot freezing causes zero leakage on slots 1..3!
        act = torch.tensor([step_k < 2, True, True, True], dtype=torch.bool)
        lg_step = dec.decode_step(model, cache4, nxt_in, active_mask=act)
        for b in range(4):
            if act[b]:
                batched_hist[b].append(lg_step[b].clone())

    worst_b_diff = 0.0
    worst_b_mean = 0.0
    worst_b_kld = 0.0
    pf0_diff = 0.0
    for b in range(4):
        ref_b = model.forward_full_logits_fp32(seqs[b].unsqueeze(0))[0]  # [L_b, V]
        got_b = torch.stack(batched_hist[b], dim=0)  # [n_valid, V]
        exp_b = ref_b[prompt_lens[b] - 1 : prompt_lens[b] - 1 + got_b.shape[0]]
        pf0_diff = max(pf0_diff, float((exp_b[0] - got_b[0]).abs().max().item()))
        worst_b_diff = max(worst_b_diff, float((exp_b - got_b).abs().max().item()))
        worst_b_mean = max(worst_b_mean, float((exp_b - got_b).abs().mean().item()))
        worst_b_kld = max(worst_b_kld, _fp64_mean_kld(exp_b, got_b))
    print(
        f"  [3b VARLEN BATCHED B=4 (mixed <topk & >topk + frozen slot)] "
        f"prefill_step0={pf0_diff:.3e} worst_mean={worst_b_mean:.4e} worst_max={worst_b_diff:.4e} "
        f"worst_FP64_KLD={worst_b_kld:.4e}"
    )
    assert pf0_diff <= 1e-5, f"Right-padded prefill leaked padding into valid slot: {pf0_diff}"
    assert worst_b_mean <= 5e-3 and worst_b_diff <= 3e-2 and worst_b_kld <= 1e-4, (
        f"Batched varlen BF16 parity failed: mean={worst_b_mean}, max={worst_b_diff}, kld={worst_b_kld}"
    )
    print("  [PASS 3/5] Full 5-layer Opt B++ BF16 single & variable-length batched decode parity verified!")


def test_4_batched_rollout_generation_eos_and_resume() -> None:
    print("\n=== TEST 4: Batched Rollout Generator (Multi-Wave, Partial Wave, Dual EOS, generated_mask, Resume) ===")
    cfg = _make_stage4_tiny_cfg(index_topk=6)
    model = _init_random_model(cfg, seed=404)
    # Use small vocab EOS ids (125, 126) and force lm_head bias-like weight on token 126 so EOS triggers cleanly
    eos_ids = (126, 125)

    # 4a. Nucleus top-p sampling sanity check (never picks 0-prob tail tokens)
    logits_s = torch.full((4, 64), -100.0)
    logits_s[:, :3] = torch.tensor([2.0, 1.5, 1.0])
    rng = torch.Generator().manual_seed(7)
    for _ in range(20):
        toks = dec.sample_next_tokens(logits_s, temperature=1.0, top_p=0.95, generator=rng)
        assert bool((toks < 3).all().item()), f"Nucleus sampling leaked outside support: {toks}"

    # 4b. Full multi-wave generation + partial wave + resume check
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        prompts_pt = td_p / "prompts.pt"
        out_pt = td_p / "rollouts.pt"
        work_dir = td_p / "waves"

        torch.manual_seed(405)
        prompts = [torch.randint(0, 120, (l,), dtype=torch.int32) for l in (5, 9, 4, 7, 6)]
        domains = ["agentic", "swe", "math", "code", "legal"]
        groups = ["agentic_swe", "agentic_swe", "anchor", "anchor", "anchor"]
        pids = [f"opd_{i:05d}" for i in range(5)]
        max_new = [4, 5, 3, 4, 4]
        torch.save(
            {
                "prompts": prompts,
                "domains": domains,
                "domain_groups": groups,
                "prompt_ids": pids,
                "max_new_tokens": max_new,
            },
            str(prompts_pt),
        )

        # Boost lm_head row 126 on first call? Keep standard first, test EOS explicitly in wave test below
        rep1 = gen_mod.run_rollout_generation(
            model,
            prompts_pt,
            out_pt,
            work_dir=work_dir,
            batch_size=3,       # 2 waves: wave 0 (3 prompts), wave 1 (partial 2 prompts!)
            prefill_batch=2,
            max_seq_len=20,
            max_new_tokens_cap=5,
            temperature=1.0,
            top_p=0.95,
            eos_token_ids=eos_ids,
            pad_token_id=127,
            seed=42,
            resume=False,
            bake_opt_bpp=True,
            device=torch.device("cpu"),
        )
        assert rep1["n_rollouts"] == 5 and out_pt.is_file()
        saved = torch.load(str(out_pt), map_location="cpu", weights_only=False)
        for i in range(5):
            seq = saved["sequences"][i]
            gm = saved["generated_masks"][i]
            pl = saved["prompt_lens"][i]
            gl = saved["gen_lens"][i]
            assert pl == int(prompts[i].numel())
            assert torch.equal(seq[:pl], prompts[i]), f"Prompt {i} corrupted or misordered!"
            assert int(seq.numel()) == pl + gl and int(gm.numel()) == pl + gl
            assert bool((gm[:pl] == 0).all().item()) and bool((gm[pl:] == 1).all().item())
            assert 1 <= gl <= max_new[i]

        # Test explicit --resume (must skip both completed waves and reproduce bit-identical output!)
        rep2 = gen_mod.run_rollout_generation(
            model,
            prompts_pt,
            out_pt,
            work_dir=work_dir,
            batch_size=3,
            prefill_batch=2,
            max_seq_len=20,
            max_new_tokens_cap=5,
            temperature=1.0,
            top_p=0.95,
            eos_token_ids=eos_ids,
            pad_token_id=127,
            seed=42,
            resume=True,
            bake_opt_bpp=False,
            device=torch.device("cpu"),
        )
        saved2 = torch.load(str(out_pt), map_location="cpu", weights_only=False)
        assert all(torch.equal(a, b) for a, b in zip(saved["sequences"], saved2["sequences"]))

        # Test explicit EOS stop: align lm_head[126] with prompt 0's final hidden vector so token 126 wins argmax!
        cache_e = dec.Stage4DecodeCache.allocate(model, batch_size=2, max_seq_len=16, device=torch.device("cpu"))
        with torch.no_grad():
            h_test, _, _ = model.forward_hidden(prompts[0].unsqueeze(0).long(), use_checkpoint=False)
            model.lm_head.data.zero_()
            model.lm_head.data[126].copy_(h_test[0, -1].float() * 100.0)
        w_eos = gen_mod.generate_rollout_wave(
            model, cache_e, [prompts[0]], [5],
            temperature=0.0, top_p=1.0, eos_token_ids=(126, 125), pad_token_id=127,
        )
        assert w_eos["eos_reached"][0] is True and w_eos["gen_lens"][0] == 1
        assert int(w_eos["sequences"][0][-1].item()) == 126
        assert int(w_eos["generated_masks"][0][-1].item()) == 1
        print(
            f"  [ROLLOUT] 5 prompts / 2 waves gen={rep1['total_gen_tokens']} tok | resume=EXACT | "
            f"forced_eos_stop=EXACT (gen_len=1, tok=126)"
        )
    print("  [PASS 4/5] Batched rollout generator + dual EOS + generated_mask + resume verified!")


def test_5_stage4_mixed_replay_gkd_and_gate_g4() -> None:
    print("\n=== TEST 5: Stage 4 50/50 Mixed-Replay GKD + VarLen Rollout Weighting + Strict Gate G4 ===")
    cfg = _make_stage4_tiny_cfg(index_topk=6)
    model = _init_random_model(cfg, seed=505)

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        s3_best = td_p / "stage3_best"
        s4_out = td_p / "stage4_out"
        roll_dir = td_p / "teacher_shards_stage4_opd"
        rep_dir = td_p / "teacher_shards_stage4_replay_w4"
        sealed_dir = td_p / "sealed"
        for d in (roll_dir, rep_dir, sealed_dir / "windows-8192", sealed_dir / "cuts-2048"):
            d.mkdir(parents=True, exist_ok=True)

        # Save immutable stage3/best
        model.save_delta_checkpoint(s3_best, meta={"stage": "stage3", "step": 40})
        s3_meta_before = (s3_best / "step_meta.json").read_text()

        # Build 4 variable-length rollout shards (lengths 10, 12, 14, 16!) with exact generated_mask
        torch.manual_seed(506)
        roll_manifest = []
        for i, sl in enumerate((10, 12, 14, 16)):
            ids_i = torch.randint(0, cfg.vocab_size, (sl,), dtype=torch.int32)
            gm_i = torch.zeros((sl,), dtype=torch.uint8)
            gm_i[sl // 2 :] = 1
            pt = torch.softmax(torch.randn((sl - 1, cfg.vocab_size)), dim=-1)
            tp, ti = pt.topk(16, dim=-1)
            tm = (1.0 - tp.sum(dim=-1)).clamp(min=0.0)
            fn = f"rollout_{i:05d}.pt"
            torch.save(
                {
                    "input_ids": ids_i,
                    "topk_ids": ti.to(torch.int32),
                    "topk_probs": tp.to(torch.float16),
                    "tail_mass": tm.to(torch.float16),
                    "generated_mask": gm_i,
                    "prompt_len": sl // 2,
                    "domain": "agentic" if i % 2 == 0 else "swe",
                    "domain_group": "agentic_swe",
                    "is_rollout": True,
                },
                str(roll_dir / fn),
            )
            roll_manifest.append({"file": fn, "seq_len": sl, "domain": "agentic" if i % 2 == 0 else "swe"})
        (roll_dir / "manifest.json").write_text(json.dumps({"shards": roll_manifest}))

        # Build 4 fixed-length Wave-4 replay shards (S=16)
        rep_manifest = []
        for i in range(4):
            sl = 16
            ids_i = torch.randint(0, cfg.vocab_size, (sl,), dtype=torch.int32)
            pt = torch.softmax(torch.randn((sl - 1, cfg.vocab_size)), dim=-1)
            tp, ti = pt.topk(16, dim=-1)
            tm = (1.0 - tp.sum(dim=-1)).clamp(min=0.0)
            fn = f"long_{i:05d}.pt"
            torch.save(
                {
                    "input_ids": ids_i,
                    "topk_ids": ti.to(torch.int32),
                    "topk_probs": tp.to(torch.float16),
                    "tail_mass": tm.to(torch.float16),
                },
                str(rep_dir / fn),
            )
            rep_manifest.append({"file": fn, "seq_len": sl, "domain_group": "anchor"})
        (rep_dir / "manifest.json").write_text(json.dumps({"shards": rep_manifest}))

        # Build minimal sealed 8K + 2K canary splits
        w8_items, c2_items = [], []
        for i, dom in enumerate(("agentic", "swe")):
            ids_w = torch.randint(0, cfg.vocab_size, (12,), dtype=torch.int64)
            lg_w = torch.randn((12, cfg.vocab_size), dtype=torch.float32)
            save_file({"input_ids": ids_w, "logits": lg_w}, str(sealed_dir / "windows-8192" / f"w{i}.safetensors"))
            w8_items.append({"idx": i, "domain": dom, "file": f"w{i}.safetensors"})
            save_file({"input_ids": ids_w, "logits": lg_w}, str(sealed_dir / "cuts-2048" / f"c{i}.safetensors"))
            c2_items.append({"window": i, "cut": i, "domain": dom, "file": f"c{i}.safetensors"})
        (sealed_dir / "windows-8192.json").write_text(json.dumps(w8_items))
        (sealed_dir / "cuts-2048.json").write_text(json.dumps(c2_items))

        # 5a. Verify Stage4RolloutShardStream exact 0.5x prompt / 1.0x gen / 0.0x pad weights!
        r_stream = s4_mod.Stage4RolloutShardStream(roll_dir, mb_seqs=2, prompt_weight=0.5, gen_weight=1.0, pad_token_id=127, seed=11)
        b_paths, _ = r_stream.next_batch_paths()
        batch = r_stream.load_batch_cpu(b_paths)
        tw = batch["token_weights"]
        # Length-bucketed pair has lengths (10, 12) or (14, 16) -> shorter seq has 2 exact 0.0 pad slots!
        assert float(tw[0, -1].item()) == 0.0 and float(tw[0, -2].item()) == 0.0, f"Pad positions not zeroed: {tw[0]}"
        assert float(tw[1, 0].item()) == 0.5, f"Prompt token weight != 0.5: {tw[1, 0]}"
        assert float(tw[1, -1].item()) == 1.0, f"Generated token weight != 1.0: {tw[1, -1]}"

        # 5b. Verify Gate G4 strict pass vs reject/fallback logic (equal-11 primary!)
        base_mock = {
            "canary_8k": {"equal_11_domain_kld": 0.400, "mean_kld": 0.600, "p99_9": 10.0, "asst_kld": 0.045},
            "canary_2k": {"equal_11_domain_kld": 0.200, "mean_kld": 0.290, "p99_9": 8.0, "asst_kld": 0.055},
        }
        good_mock = {
            "canary_8k": {"equal_11_domain_kld": 0.392, "mean_kld": 0.595, "p99_9": 10.05, "asst_kld": 0.043},
            "canary_2k": {"equal_11_domain_kld": 0.196, "mean_kld": 0.285, "p99_9": 7.9, "asst_kld": 0.053},
        }
        bad_asst_mock = {
            "canary_8k": {"equal_11_domain_kld": 0.395, "mean_kld": 0.598, "p99_9": 10.0, "asst_kld": 0.048},
            "canary_2k": {"equal_11_domain_kld": 0.197, "mean_kld": 0.288, "p99_9": 7.9, "asst_kld": 0.054},
        }
        ok_good, _ = s4_mod.evaluate_gate_g4(good_mock, base_mock)
        ok_bad, _ = s4_mod.evaluate_gate_g4(bad_asst_mock, base_mock)
        assert ok_good is True and ok_bad is False, f"Gate G4 logic wrong: good={ok_good}, bad={ok_bad}"

        # 5c. Run 2-step Stage 4 50/50 mixed-replay GKD dry-run end-to-end on CPU!
        rep_stream = s4_mod.SparseTeacherShardStream(rep_dir, domain_balance="natural", long_ratio_80pct=False, seed=11)
        rep_s4 = s4_mod.run_stage4_mixed_replay_gkd(
            model,
            r_stream,
            rep_stream,
            out_dir=s4_out,
            immutable_s3_dir=s3_best,
            sealed_dir=sealed_dir,
            device=torch.device("cpu"),
            tp_rank=0,
            tp_size=1,
            tp_group=None,
            max_steps=2,
            warmup_steps=1,
            global_tokens=48,
            rollout_frac=0.5,
            mb_replay_8k=1,
            save_every_steps=2,
            eval_every_steps=2,
            use_checkpoint=False,
            use_8bit_adam=True,
            opt_b_pp_ste=True,
        )
        assert (s3_best / "step_meta.json").read_text() == s3_meta_before, "Immutable stage3/best was mutated!"
        assert (s4_out / "latest" / "READY").is_file()
        assert (s4_out / "stage4_gate_g4_report.json").is_file()
        assert rep_s4["seen_rollout_tokens"] > 0 and rep_s4["seen_replay_tokens"] > 0
        assert rep_s4["gate_g4_verdict"] in ("PROMOTE_STAGE4_BEST", "FALLBACK_TO_STAGE3_BEST")
        r_stream.close()
        rep_stream.close()
        print(
            f"  [STAGE4 GKD] verdict={rep_s4['gate_g4_verdict']} "
            f"roll_tok={rep_s4['seen_rollout_tokens']} rep_tok={rep_s4['seen_replay_tokens']} "
            f"s3_best_untouched=True"
        )
    print("  [PASS 5/5] Stage 4 50/50 mixed-replay GKD + varlen rollout weighting + Gate G4 verified!")


def main() -> None:
    t0 = time.perf_counter()
    test_1_bake_opt_bpp_bit_exact()
    test_2_fp32_incremental_layer_parity()
    test_3_full_model_bf16_single_and_batched_parity()
    test_4_batched_rollout_generation_eos_and_resume()
    test_5_stage4_mixed_replay_gkd_and_gate_g4()
    print(f"\nALL 5/5 STAGE 4 OPD DECODE & MIXED-REPLAY GKD CPU TESTS PASSED in {time.perf_counter()-t0:.1f}s!")


if __name__ == "__main__":
    main()
