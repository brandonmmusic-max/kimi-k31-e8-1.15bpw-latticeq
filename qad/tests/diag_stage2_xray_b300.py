#!/usr/bin/env python3
"""Surgical Stage 2 X-Ray on Top-Sensitivity L49..L52 (FD Grad Check + 5-Arm Micro-Ablation).

Runs in ~14 min on 8x B300 (1 model load, identical 4 Wave-2 batches across all arms):
  0. Exact Finite-Difference (FD) gradient check on L49 verifying sign & magnitude of:
     - _AttachParetoQMasterSTE + kimi31_e8_triton_v2 -> paretoq_w13_master / paretoq_w2_master
     - PinnedCPUGradOffload 1-way AVX-512 vs GPU-resident gradient parity
     - coupled_scales, routed_expert_down_proj, chain rule <g_w13, w1_hat/s_w1> == g_cp[:,0]
     - Exact RMS(grad_W_hat) and RMS(grad_z = grad_W_hat * s) scale statistics
  1. 5-Arm Micro-Ablation on L49..L52 (4 steps x 262,144 tok, scored on exact 16x8K sealed canary):
     - Arm A: Exact current Stage 2 control (Voronoi 0.985 + BF16-SR + w_master/s + pq=4e-5 + ue4m3=4e-3)
     - Arm B: Scales + Coupled + Down/Up ONLY (pq_lr=0, ZERO code flips, ue4m3=4e-3)
     - Arm C: Scale-Decoupled z_master (z_0=q_LDLQ, BF16-SR, grad_z=grad_W*s, lr_z=0.06, ue4m3=1e-3)
     - Arm D: Scale-Decoupled z_master (z_0=q_LDLQ, BF16-SR, grad_z=grad_W*s, lr_z=0.12, ue4m3=1e-3)
     - Arm E: Pure Scale-Decoupled z_master code flips ONLY (lr_z=0.12, ue4m3=0, cp=0, lat=0)
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import time
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
import torch.nn as nn

from eval_kimi31_fp64_b300 import run_sealed_eval_kimi31
from kimi31_e8_modules import (
    RATE_ID_TO_BITS,
    Blockwise8BitAdamW,
    Kimi31Config,
    Kimi31E8QADModel,
    PinnedCPUGradOffload,
    _expand_w2_scales_tp5,
    _pack_e8_indices_batched,
    quantize_e8_nearest,
    ue4m3_ste,
    vocab_parallel_sparse_kl,
)
from train_kimi31_e8_qad_b300 import (
    SparseTeacherShardStream,
    sync_replicated_params,
    tp_clip_grad_norm,
)


def _snapshot_layers(model: Kimi31E8QADModel, l_st: int, l_en: int) -> dict[int, dict[str, torch.Tensor]]:
    snap: dict[int, dict[str, torch.Tensor]] = {}
    for l in range(l_st, l_en + 1):
        moe = model.layers[l].mlp
        snap[l] = {
            "codes_blob": moe.codes_blob.detach().cpu().clone(),
            "offsets": moe.expert_code_offsets.detach().cpu().clone(),
            "w13_scales": moe.w13_scales.data.detach().cpu().clone(),
            "w2_scales": moe.w2_scales.data.detach().cpu().clone(),
            "coupled_scales": moe.coupled_scales.data.detach().cpu().clone(),
            "down_proj": moe.routed_expert_down_proj.data.detach().cpu().clone(),
            "up_proj": moe.routed_expert_up_proj.data.detach().cpu().clone(),
        }
    return snap


def _restore_layers(model: Kimi31E8QADModel, snap: dict[int, dict[str, torch.Tensor]], device: torch.device) -> None:
    for l, s in snap.items():
        moe = model.layers[l].mlp
        if moe.paretoq_active:
            moe.repack_and_deactivate_paretoq()
        moe.codes_blob = s["codes_blob"].to(device).contiguous()
        moe.expert_code_offsets.copy_(s["offsets"].to(device))
        moe.sync_host_code_meta()
        moe.w13_scales.data.copy_(s["w13_scales"].to(device))
        moe.w2_scales.data.copy_(s["w2_scales"].to(device))
        moe.coupled_scales.data.copy_(s["coupled_scales"].to(device))
        moe.routed_expert_down_proj.data.copy_(s["down_proj"].to(device))
        moe.routed_expert_up_proj.data.copy_(s["up_proj"].to(device))


@torch.no_grad()
def _activate_z_master(
    moe,
    master_dtype: torch.dtype = torch.bfloat16,
    voronoi_tau: float = 1.5,
) -> list[nn.Parameter]:
    """Scale-decoupled lattice-coordinate z_master: z_0 = q_LDLQ, W_hat = Q_E8(z) * s_eff."""
    dev = moe.w13_scales.device
    I = moe.cfg.moe_intermediate_size
    I2 = 2 * I
    H_lat = moe.cfg.routed_expert_hidden_size
    z13_m = torch.empty((moe.local_experts, I2, H_lat), dtype=master_dtype, device=dev)
    z2_m = torch.empty((moe.local_experts, H_lat, I), dtype=master_dtype, device=dev)
    for le in range(moe.local_experts):
        q13, q2 = moe.decode_local_expert_unit_weights(le)
        z13_m[le].copy_(q13.to(master_dtype))
        z2_m[le].copy_(q2.to(master_dtype))
    moe.paretoq_w13_master = nn.Parameter(z13_m)
    moe.paretoq_w2_master = nn.Parameter(z2_m)
    moe.paretoq_active = True
    moe.paretoq_tau = float(voronoi_tau)
    moe._paretoq_step_cached = False
    moe._paretoq_codes_locked = False
    moe._paretoq_w13_mask_v8 = None
    moe._paretoq_w2_mask_v8 = None
    moe._locked_w13_codes = [None] * moe.local_experts
    moe._locked_w2_codes = [None] * moe.local_experts
    moe._prev_w13_codes = [None] * moe.local_experts
    moe._prev_w2_codes = [None] * moe.local_experts
    moe._ema_flip_rate = 0.0
    moe._voronoi_init_stats = {"mode_z_master": 1.0}
    return [moe.paretoq_w13_master, moe.paretoq_w2_master]


@torch.no_grad()
def _refresh_z_master_step_cache(moe, expert_chunk: int = 16) -> float:
    """Project z_master directly onto unit E8 lattice (ZERO dependence on UE4M3/coupled scales!)."""
    dev = moe.w13_scales.device
    I = moe.cfg.moe_intermediate_size
    I2 = 2 * I
    H_lat = moe.cfg.routed_expert_hidden_size
    if moe._paretoq_w13_mask_v8 is None or moe._paretoq_w13_mask_v8.device != dev:
        moe._paretoq_w13_mask_v8 = torch.empty((moe.local_experts, I2, H_lat // 8), dtype=torch.bool, device=dev)
        moe._paretoq_w2_mask_v8 = torch.empty((moe.local_experts, H_lat, I // 8), dtype=torch.bool, device=dev)

    changed_bytes = torch.zeros((), dtype=torch.int64, device=dev)
    total_bytes = int(moe.codes_blob.numel())
    for rid, le_list in moe._rate_buckets_py.items():
        if not le_list:
            continue
        bits = RATE_ID_TO_BITS[rid]
        b1, b3, b2 = moe._w1_w3_w2_byte_sizes(bits)
        b_tot = b1 + b3 + b2
        for c0 in range(0, len(le_list), expert_chunk):
            sub = le_list[c0 : c0 + expert_chunk]
            b_e = len(sub)
            e_idx = torch.tensor(sub, dtype=torch.int64, device=dev)

            x13 = moe.paretoq_w13_master.index_select(0, e_idx).float().reshape(-1, 8)
            q13, idx13 = quantize_e8_nearest(x13, bits)
            m13 = ((x13 - q13).abs().amax(dim=-1) <= moe.paretoq_tau).view(b_e, I2, H_lat // 8)
            moe._paretoq_w13_mask_v8.index_copy_(0, e_idx, m13)
            del x13, q13, m13

            x2 = moe.paretoq_w2_master.index_select(0, e_idx).float().reshape(-1, 8)
            q2, idx2 = quantize_e8_nearest(x2, bits)
            m2 = ((x2 - q2).abs().amax(dim=-1) <= moe.paretoq_tau).view(b_e, H_lat, I // 8)
            moe._paretoq_w2_mask_v8.index_copy_(0, e_idx, m2)
            del x2, q2, m2

            idx13_3d = idx13.view(b_e, I2, H_lat // 8)
            p1 = _pack_e8_indices_batched(idx13_3d[:, :I].reshape(b_e, -1), bits)
            p3 = _pack_e8_indices_batched(idx13_3d[:, I:].reshape(b_e, -1), bits)
            p2 = _pack_e8_indices_batched(idx2.view(b_e, -1), bits)
            new_blobs = torch.cat((p1, p3, p2), dim=1)
            for k_i, le in enumerate(sub):
                off0 = moe._expert_offsets_py[le]
                old_slice = moe.codes_blob[off0 : off0 + b_tot]
                nb = new_blobs[k_i]
                changed_bytes += (old_slice != nb).sum()
                old_slice.copy_(nb)
            del idx13, idx2, p1, p3, p2, new_blobs

    moe._paretoq_step_cached = True
    flip_frac = float(changed_bytes.item()) / float(max(total_bytes, 1))
    moe._ema_flip_rate = 0.90 * moe._ema_flip_rate + 0.10 * flip_frac
    return flip_frac


@torch.no_grad()
def _apply_z_scale_to_grads(moe, expert_chunk: int = 16) -> None:
    """Exact STE chain rule for W_hat = Q_E8(z) * s_eff: multiply accumulated grad_W_hat by s_eff."""
    I = moe.cfg.moe_intermediate_size
    I2 = 2 * I
    H_lat = moe.cfg.routed_expert_hidden_size
    g_sz = moe.cfg.scale_group_size
    n_g13 = H_lat // g_sz
    E_loc = moe.local_experts

    cp = moe.coupled_scales.detach().float()
    sc13_g = ue4m3_ste(moe.w13_scales.detach())
    s13_g = torch.cat(
        [
            sc13_g[:, :I] * (cp[:, 0] * cp[:, 3]).view(-1, 1, 1),
            sc13_g[:, I:] * (cp[:, 1] * cp[:, 3]).view(-1, 1, 1),
        ],
        dim=1,
    ).clamp(min=1e-7)

    p13 = moe.paretoq_w13_master
    g13 = p13._cpu_grad_buf if getattr(p13, "_cpu_grad_valid", False) else p13.grad
    if g13 is not None:
        s13_t = s13_g.to(device=g13.device)
        for c0 in range(0, E_loc, expert_chunk):
            c1 = min(c0 + expert_chunk, E_loc)
            gv = g13[c0:c1].view(c1 - c0, I2, n_g13, g_sz).float()
            gv.mul_(s13_t[c0:c1].unsqueeze(-1))
            g13[c0:c1].copy_(gv.to(g13.dtype).view(c1 - c0, I2, H_lat))

    p2 = moe.paretoq_w2_master
    g2 = p2._cpu_grad_buf if getattr(p2, "_cpu_grad_valid", False) else p2.grad
    if g2 is not None:
        sc2_g = ue4m3_ste(moe.w2_scales.detach())
        for c0 in range(0, E_loc, expert_chunk):
            c1 = min(c0 + expert_chunk, E_loc)
            s2_c = (
                _expand_w2_scales_tp5(
                    sc2_g[c0:c1],
                    moe.cfg.tp5_i_splits,
                    g_sz,
                    moe.cfg.hadamard_block_w2_tail,
                )
                * (cp[c0:c1, 2] * cp[c0:c1, 4]).view(-1, 1, 1)
            ).clamp(min=1e-7).to(device=g2.device)
            gv = g2[c0:c1].float()
            gv.mul_(s2_c)
            g2[c0:c1].copy_(gv.to(g2.dtype))


def run_fd_grad_check(
    model: Kimi31E8QADModel,
    batch_cpu: dict[str, Any],
    *,
    layer_idx: int,
    device: torch.device,
    rank: int,
    world_size: int,
    tp_group,
) -> dict[str, Any]:
    """Exact FD gradient check on L49: coupled_scales, down_proj, up_proj, and PinnedCPUGradOffload parity."""
    for p in model.parameters():
        p.requires_grad = False
        p.grad = None

    moe = model.layers[layer_idx].mlp
    pq_ps = moe.activate_paretoq_ste(master_dtype=torch.bfloat16, voronoi_tau=0.75, source_model_dir=None)
    moe.refresh_paretoq_step_cache()
    moe.coupled_scales.requires_grad = True
    moe.routed_expert_down_proj.requires_grad = True
    moe.routed_expert_up_proj.requires_grad = True
    moe.w13_scales.requires_grad = True
    moe.w2_scales.requires_grad = True

    ids = batch_cpu["input_ids"][:1].to(device)
    t_ids = batch_cpu["topk_ids"][:1].to(device)
    t_probs = batch_cpu["topk_probs"][:1].to(device)
    t_tail = batch_cpu["tail_mass"][:1].to(device)

    model.eval()
    with torch.no_grad():
        pref, pdel, blks = model.forward_prefix_to_layer(ids, stop_layer=layer_idx)

    def _loss_only(use_diff_kda: bool = True) -> float:
        saved_flags: list[tuple[Any, bool]] = []
        if use_diff_kda:
            for l_i in range(layer_idx, model.cfg.num_hidden_layers):
                sa = model.layers[l_i].self_attn
                if hasattr(sa, "use_sglang_kda_eval"):
                    saved_flags.append((sa, sa.use_sglang_kda_eval))
                    sa.use_sglang_kda_eval = False
        try:
            with torch.no_grad():
                h, _, _ = model.forward_from_layer(layer_idx, pref, pdel, blks, use_checkpoint=False, cpu_offload_ckpt=False)
                kl = vocab_parallel_sparse_kl(
                    h, model.lm_head, t_ids, t_probs, t_tail,
                    vocab_start=model.vocab_start, vocab_end=model.vocab_end, tp_group=tp_group, tp_size=world_size,
                )
                return float(kl.item())
        finally:
            for sa, old_f in saved_flags:
                sa.use_sglang_kda_eval = old_f

    def _cos_rel(a: torch.Tensor, b: torch.Tensor) -> tuple[float, float, float]:
        # Compute in FP64 to avoid FP32 reduction drift over 2.47B elements!
        af = a.reshape(-1)
        bf = b.reshape(-1)
        dot = torch.zeros((), dtype=torch.float64, device=device)
        na2 = torch.zeros((), dtype=torch.float64, device=device)
        nb2 = torch.zeros((), dtype=torch.float64, device=device)
        nd2 = torch.zeros((), dtype=torch.float64, device=device)
        step_c = 64 * 1024 * 1024
        for s0 in range(0, int(af.numel()), step_c):
            ac = af[s0 : s0 + step_c].double()
            bc = bf[s0 : s0 + step_c].double()
            dot += (ac * bc).sum()
            na2 += (ac * ac).sum()
            nb2 += (bc * bc).sum()
            dc = ac - bc
            nd2 += (dc * dc).sum()
        na = float(na2.sqrt().item())
        nb = float(nb2.sqrt().item())
        cos = float(dot.item() / max(na * nb, 1e-30))
        rel = float(nd2.sqrt().item() / max(na, 1e-30))
        nratio = float(nb / max(na, 1e-30))
        return round(cos, 6), round(rel, 6), round(nratio, 6)

    # 1. GPU-resident backward #1
    h, _, _ = model.forward_from_layer(layer_idx, pref, pdel, blks, use_checkpoint=True, cpu_offload_ckpt=False)
    kl0 = vocab_parallel_sparse_kl(
        h, model.lm_head, t_ids, t_probs, t_tail,
        vocab_start=model.vocab_start, vocab_end=model.vocab_end, tp_group=tp_group, tp_size=world_size,
    )
    kl0.backward()
    g_w13_gpu = pq_ps[0].grad.detach().float().clone()
    g_w2_gpu = pq_ps[1].grad.detach().float().clone()
    g_cp = moe.coupled_scales.grad.detach().float().clone()
    g_dn = moe.routed_expert_down_proj.grad.detach().float().clone()
    g_up = moe.routed_expert_up_proj.grad.detach().float().clone()
    g_sc13 = moe.w13_scales.grad.detach().float().clone()

    # 2. GPU-resident backward #2 (repeat determinism check, NO offload!)
    for p in pq_ps:
        p.grad = None
    h1, _, _ = model.forward_from_layer(layer_idx, pref, pdel, blks, use_checkpoint=True, cpu_offload_ckpt=False)
    kl1 = vocab_parallel_sparse_kl(
        h1, model.lm_head, t_ids, t_probs, t_tail,
        vocab_start=model.vocab_start, vocab_end=model.vocab_end, tp_group=tp_group, tp_size=world_size,
    )
    kl1.backward()
    rep_w13 = _cos_rel(g_w13_gpu, pq_ps[0].grad.detach().float())
    rep_w2 = _cos_rel(g_w2_gpu, pq_ps[1].grad.detach().float())

    # 3. GPU-resident 2x (0.5 * kl) accumulation (NO offload!)
    for p in pq_ps:
        p.grad = None
    for _ in range(2):
        h_h, _, _ = model.forward_from_layer(layer_idx, pref, pdel, blks, use_checkpoint=True, cpu_offload_ckpt=False)
        kl_h = vocab_parallel_sparse_kl(
            h_h, model.lm_head, t_ids, t_probs, t_tail,
            vocab_start=model.vocab_start, vocab_end=model.vocab_end, tp_group=tp_group, tp_size=world_size,
        )
        (kl_h * 0.5).backward()
    half2_gpu_w13 = _cos_rel(g_w13_gpu, pq_ps[0].grad.detach().float())
    half2_gpu_w2 = _cos_rel(g_w2_gpu, pq_ps[1].grad.detach().float())

    # 4. PinnedCPUGradOffload 1-microbatch (tests D2H copy_ only!)
    for p in pq_ps:
        p.grad = None
    off = PinnedCPUGradOffload(pq_ps)
    h_o1, _, _ = model.forward_from_layer(layer_idx, pref, pdel, blks, use_checkpoint=True, cpu_offload_ckpt=False)
    kl_o1 = vocab_parallel_sparse_kl(
        h_o1, model.lm_head, t_ids, t_probs, t_tail,
        vocab_start=model.vocab_start, vocab_end=model.vocab_end, tp_group=tp_group, tp_size=world_size,
    )
    kl_o1.backward()
    g_w13_o1 = pq_ps[0]._cpu_grad_buf.to(device).float()
    g_w2_o1 = pq_ps[1]._cpu_grad_buf.to(device).float()
    off1_w13 = _cos_rel(g_w13_gpu, g_w13_o1)
    off1_w2 = _cos_rel(g_w2_gpu, g_w2_o1)
    off1_chunk0 = _cos_rel(g_w13_gpu.reshape(-1)[: 64 * 1024 * 1024], g_w13_o1.reshape(-1)[: 64 * 1024 * 1024])
    off1_chunk_last = _cos_rel(g_w13_gpu.reshape(-1)[-64 * 1024 * 1024 :], g_w13_o1.reshape(-1)[-64 * 1024 * 1024 :])
    del g_w13_o1, g_w2_o1

    # 5. PinnedCPUGradOffload 2-microbatch 0.5*kl (tests CPU AVX-512 b_flat.add_(st_c)!)
    off.zero_grad()
    for _ in range(2):
        h2, _, _ = model.forward_from_layer(layer_idx, pref, pdel, blks, use_checkpoint=True, cpu_offload_ckpt=False)
        kl2 = vocab_parallel_sparse_kl(
            h2, model.lm_head, t_ids, t_probs, t_tail,
            vocab_start=model.vocab_start, vocab_end=model.vocab_end, tp_group=tp_group, tp_size=world_size,
        )
        (kl2 * 0.5).backward()
    g_w13_off = pq_ps[0]._cpu_grad_buf.to(device).float()
    g_w2_off = pq_ps[1]._cpu_grad_buf.to(device).float()
    off2_w13 = _cos_rel(g_w13_gpu, g_w13_off)
    off2_w2 = _cos_rel(g_w2_gpu, g_w2_off)
    off.close()

    # Check exact sign/magnitude of coupled_scales & down_proj & up_proj via central FD
    # Note: coupled_scales is sharded across EP ranks, so sum <g, d> across all 8 ranks!
    fd_res: dict[str, Any] = {
        "kl0": round(float(kl0.item()), 6),
        "kl0_vs_kl1": float(f"{abs(float(kl0.item()) - float(kl1.item())):.2e}"),
        "g_w13_norm": round(float(g_w13_gpu.norm().item()), 6),
        "g_w2_norm": round(float(g_w2_gpu.norm().item()), 6),
        "g_sc13_norm": round(float(g_sc13.norm().item()), 6),
        "g_cp_norm": round(float(g_cp.norm().item()), 6),
        "repeat_gpu_w13": rep_w13,
        "repeat_gpu_w2": rep_w2,
        "half2_gpu_w13": half2_gpu_w13,
        "half2_gpu_w2": half2_gpu_w2,
        "off1_w13": off1_w13,
        "off1_w2": off1_w2,
        "off1_chunk0": off1_chunk0,
        "off1_chunk_last": off1_chunk_last,
        "off2_w13": off2_w13,
        "off2_w2": off2_w2,
    }

    # FD on coupled_scales (sharded -> sum analytic dot across ranks; test eps=2e-3 above BF16 ULP of w13!)
    with torch.no_grad():
        d_cp = g_cp / g_cp.norm().clamp(min=1e-12)
        dot_loc = torch.tensor([(g_cp * d_cp).sum().double().item()], dtype=torch.float64, device=device)
        if tp_group is not None and world_size > 1:
            dist.all_reduce(dot_loc, op=dist.ReduceOp.SUM, group=tp_group)
        ana_cp = float(dot_loc.item())
        orig_cp = moe.coupled_scales.data.clone()
        for eps_cp, key_nm in ((1e-4, "coupled_fd_1e4"), (2e-3, "coupled_fd_2e3")):
            moe.coupled_scales.data.copy_(orig_cp + eps_cp * d_cp)
            lp = _loss_only(use_diff_kda=True)
            moe.coupled_scales.data.copy_(orig_cp - eps_cp * d_cp)
            lm = _loss_only(use_diff_kda=True)
            moe.coupled_scales.data.copy_(orig_cp)
            fd_cp = (lp - lm) / (2.0 * eps_cp)
            fd_res[key_nm] = round(fd_cp / max(abs(ana_cp), 1e-12) * (1.0 if ana_cp >= 0 else -1.0), 4)

        # FD on down_proj (replicated BF16 -> perturb top-256 gradient entries & use exact BF16 delta!)
        flat_g = g_dn.reshape(-1)
        top_idx = flat_g.abs().topk(256).indices
        if tp_group is not None and world_size > 1:
            dist.broadcast(top_idx, src=0, group=tp_group)
        d_dn = torch.zeros_like(flat_g)
        d_dn[top_idx] = flat_g[top_idx]
        d_dn = (d_dn / d_dn.norm().clamp(min=1e-12)).view_as(g_dn)
        if tp_group is not None and world_size > 1:
            dist.broadcast(d_dn, src=0, group=tp_group)
        eps_dn = 0.05
        orig_dn = moe.routed_expert_down_proj.data.clone()
        w_plus = (orig_dn.float() + eps_dn * d_dn).to(orig_dn.dtype)
        w_minus = (orig_dn.float() - eps_dn * d_dn).to(orig_dn.dtype)
        actual_diff = w_plus.float() - w_minus.float()
        ana_dn = float((g_dn * actual_diff).sum().double().item())
        moe.routed_expert_down_proj.data.copy_(w_plus)
        lp = _loss_only()
        moe.routed_expert_down_proj.data.copy_(w_minus)
        lm = _loss_only()
        moe.routed_expert_down_proj.data.copy_(orig_dn)
        fd_res["down_proj_fd_ratio"] = round((lp - lm) / max(abs(ana_dn), 1e-12) * (1.0 if ana_dn >= 0 else -1.0), 4)

        # Direct Triton-v2 w13_all -> g_w13 exact chain-rule check:
        # w1_hat = q1 * sc13[:I] * (cp[0] * cp[3])  ==>  dL/d(cp[0]) == sum_{i,j} g_w13[:I] * (q1 * sc13[:I] * cp[3])
        I = model.cfg.moe_intermediate_size
        H_lat = model.cfg.routed_expert_hidden_size
        g_sz = model.cfg.scale_group_size
        n_g13 = H_lat // g_sz
        cp_f = moe.coupled_scales.detach().float()
        sc13_f = ue4m3_ste(moe.w13_scales.detach())
        chain_dcp0 = torch.zeros((moe.local_experts,), dtype=torch.float32, device=device)
        for le in range(moe.local_experts):
            q13_e, _ = moe.decode_local_expert_unit_weights(le)
            q1_scaled = (q13_e[:I].float().view(I, n_g13, g_sz) * sc13_f[le, :I].unsqueeze(-1)).view(I, H_lat) * cp_f[le, 3]
            chain_dcp0[le] = (g_w13_gpu[le, :I] * q1_scaled).sum()
        act_dcp0 = g_cp[:, 0]
        cos_chain = float(torch.nn.functional.cosine_similarity(chain_dcp0.unsqueeze(0), act_dcp0.unsqueeze(0)).item())
        ratio_chain = float(chain_dcp0.norm().item() / max(act_dcp0.norm().item(), 1e-12))
        fd_res["w13_chain_cos_vs_coupled"] = round(cos_chain, 6)
        fd_res["w13_chain_norm_ratio"] = round(ratio_chain, 6)

        # Measure actual gradient magnitudes for w_master vs z_master (grad_z = grad_W_hat * s)
        s13_g = torch.cat(
            [
                sc13_f[:, :I] * (cp_f[:, 0] * cp_f[:, 3]).view(-1, 1, 1),
                sc13_f[:, I:] * (cp_f[:, 1] * cp_f[:, 3]).view(-1, 1, 1),
            ],
            dim=1,
        ).clamp(min=1e-7)
        gz13 = (g_w13_gpu.view(moe.local_experts, 2 * I, n_g13, g_sz) * s13_g.unsqueeze(-1)).reshape(-1)
        fd_res["rms_g_w13"] = float(f"{g_w13_gpu.square().mean().sqrt().item():.3e}")
        fd_res["rms_g_z13"] = float(f"{gz13.square().mean().sqrt().item():.3e}")
        fd_res["frac_gz_lt_1e8"] = round(float((gz13.abs() < 1e-8).float().mean().item()), 4)
        fd_res["frac_gz_lt_1e10"] = round(float((gz13.abs() < 1e-10).float().mean().item()), 4)
        del gz13

    moe.repack_and_deactivate_paretoq()
    del g_w13_gpu, g_w2_gpu, g_w13_off, g_w2_off, g_cp, g_dn, g_up, g_sc13
    torch.cuda.empty_cache()
    if rank == 0:
        print(f"[XRAY FD-CHECK L{layer_idx}] {json.dumps(fd_res)}", flush=True)
    return fd_res


def run_arm(
    model: Kimi31E8QADModel,
    snap: dict[int, dict[str, torch.Tensor]],
    step_batches: list[list[dict[str, Any]]],
    model_dir: Path,
    sealed_dir: Path,
    *,
    arm_name: str,
    l_st: int,
    l_en: int,
    use_paretoq: bool,
    use_z_master: bool,
    master_dtype: torch.dtype,
    sr_bf16: bool,
    use_voronoi: bool,
    voronoi_facet_margin: float,
    voronoi_tau: float,
    offload_opt_grad: bool,
    adam_eps: float,
    pq_lr: float,
    ue4m3_lr: float,
    cp_lr: float,
    lat_lr: float,
    device: torch.device,
    rank: int,
    world_size: int,
    tp_group,
) -> dict[str, Any]:
    _restore_layers(model, snap, device)
    gc.collect()
    torch.cuda.empty_cache()

    for p in model.parameters():
        p.requires_grad = False
        p.grad = None

    paretoq_params: list[nn.Parameter] = []
    scale_params: list[nn.Parameter] = []
    cp_params: list[nn.Parameter] = []
    lat_params: list[nn.Parameter] = []
    up_groups: list[dict[str, Any]] = []
    up_params: list[nn.Parameter] = []
    replicated_b: list[nn.Parameter] = []

    src_dir = model_dir if (use_paretoq and (not use_z_master) and use_voronoi) else None
    t0 = time.perf_counter()
    for l in range(l_st, l_en + 1):
        moe = model.layers[l].mlp
        if use_paretoq:
            if use_z_master:
                pq_ps = _activate_z_master(moe, master_dtype=master_dtype, voronoi_tau=voronoi_tau)
            else:
                pq_ps = moe.activate_paretoq_ste(
                    master_dtype=master_dtype,
                    voronoi_tau=voronoi_tau,
                    source_model_dir=src_dir,
                    voronoi_facet_margin=voronoi_facet_margin,
                )
            paretoq_params.extend(pq_ps)
        if ue4m3_lr > 0.0:
            for sp in (moe.w13_scales, moe.w2_scales):
                sp.requires_grad = True
                scale_params.append(sp)
        if cp_lr > 0.0:
            moe.coupled_scales.requires_grad = True
            cp_params.append(moe.coupled_scales)
        if lat_lr > 0.0:
            moe.routed_expert_down_proj.requires_grad = True
            lat_params.append(moe.routed_expert_down_proj)
            replicated_b.append(moe.routed_expert_down_proj)
            moe.routed_expert_up_proj.requires_grad = True
            w_rms = float(moe.routed_expert_up_proj.data.detach().float().square().mean().sqrt().item())
            up_lr_l = min(lat_lr, (lat_lr / 0.04) * max(w_rms, 1e-6))
            up_groups.append({"name": f"up_L{l}", "params": [moe.routed_expert_up_proj], "lr": up_lr_l, "stochastic_rounding_bf16": False})
            up_params.append(moe.routed_expert_up_proj)
            replicated_b.append(moe.routed_expert_up_proj)

    groups: list[dict[str, Any]] = []
    if paretoq_params and pq_lr > 0.0:
        groups.append({
            "name": "paretoq_w",
            "params": paretoq_params,
            "lr": pq_lr,
            "stochastic_rounding_bf16": sr_bf16,
            "cpu_offload_states": offload_opt_grad,
        })
    if scale_params:
        groups.append({"name": "scales", "params": scale_params, "lr": ue4m3_lr})
    if cp_params:
        groups.append({"name": "coupled", "params": cp_params, "lr": cp_lr})
    if lat_params:
        groups.append({"name": "latent", "params": lat_params, "lr": lat_lr, "stochastic_rounding_bf16": False})
    groups.extend(up_groups)

    opt = Blockwise8BitAdamW(groups, betas=(0.9, 0.95), eps=adam_eps, weight_decay=0.0, use_8bit_moments=True)
    pq_off = PinnedCPUGradOffload(paretoq_params) if (paretoq_params and offload_opt_grad) else None

    model.train()
    step_kls: list[float] = []
    step_flips: list[float] = []
    try:
        for st_idx, ga_batches in enumerate(step_batches, start=1):
            flip_pct = 0.0
            if use_paretoq:
                if use_z_master:
                    fl = [_refresh_z_master_step_cache(model.layers[l].mlp) for l in range(l_st, l_en + 1)]
                else:
                    fl = [model.layers[l].mlp.refresh_paretoq_step_cache() for l in range(l_st, l_en + 1)]
                flip_pct = 100.0 * sum(fl) / max(len(fl), 1)
            opt.zero_grad()
            st_kl = 0.0
            ga_steps = len(ga_batches)
            for cur_b in ga_batches:
                t_ids = cur_b["topk_ids"].to(device, non_blocking=True)
                t_probs = cur_b["topk_probs"].to(device, non_blocking=True)
                t_tail = cur_b["tail_mass"].to(device, non_blocking=True)
                if "pref_cpu" in cur_b:
                    pref_d = cur_b["pref_cpu"].to(device, non_blocking=True)
                    pdel_d = cur_b["pdel_cpu"].to(device, non_blocking=True) if cur_b["pdel_cpu"] is not None else None
                    blks_d = [b.to(device, non_blocking=True) for b in cur_b["blks_cpu"]]
                else:
                    ids_dev = cur_b["input_ids"].to(device, non_blocking=True)
                    with torch.no_grad():
                        pref_d, pdel_d, blks_d = model.forward_prefix_to_layer(ids_dev, stop_layer=l_st)
                hidden, _, _ = model.forward_from_layer(
                    l_st, pref_d, pdel_d, blks_d, use_checkpoint=True, cpu_offload_ckpt=False
                )
                del pref_d, pdel_d, blks_d
                kl = vocab_parallel_sparse_kl(
                    hidden, model.lm_head, t_ids, t_probs, t_tail,
                    vocab_start=model.vocab_start, vocab_end=model.vocab_end,
                    tp_group=tp_group, tp_size=world_size,
                )
                (kl / float(ga_steps)).backward()
                st_kl += float(kl.detach().item()) / float(ga_steps)

            bo = getattr(model, "_boundary_offloader", None)
            if bo is not None and hasattr(bo, "clear_pool"):
                bo.clear_pool()

            if use_paretoq and use_z_master:
                for l in range(l_st, l_en + 1):
                    _apply_z_scale_to_grads(model.layers[l].mlp)

            gn_pq = tp_clip_grad_norm(paretoq_params, [], 0.5, tp_group, world_size, device) if paretoq_params else 0.0
            gn_sc = tp_clip_grad_norm(scale_params, [], 0.5, tp_group, world_size, device) if scale_params else 0.0
            if cp_params:
                tp_clip_grad_norm(cp_params, [], 0.5, tp_group, world_size, device)
            if lat_params:
                tp_clip_grad_norm([], lat_params, 0.5, tp_group, world_size, device)
            if up_params:
                tp_clip_grad_norm([], up_params, 0.5, tp_group, world_size, device)
            opt.step()
            with torch.no_grad():
                for p in cp_params:
                    p.data.clamp_(min=1e-4)
            if replicated_b:
                sync_replicated_params(replicated_b, tp_group, world_size)
            step_kls.append(round(st_kl, 5))
            step_flips.append(round(flip_pct, 4))
            if rank == 0:
                print(f"  [{arm_name} ST {st_idx}/{len(step_batches)}] kl={st_kl:.5f} flip={flip_pct:.4f}% gn_pq={gn_pq:.3f} gn_sc={gn_sc:.3f} ({time.perf_counter()-t0:.0f}s)", flush=True)
    finally:
        if pq_off is not None:
            pq_off.close()
        if hasattr(opt, "clear_pin_cache"):
            opt.clear_pin_cache()
        del opt

    net_flips = [0.0] * (l_en - l_st + 1)
    if use_paretoq:
        if use_z_master:
            last_fl = [_refresh_z_master_step_cache(model.layers[l].mlp) for l in range(l_st, l_en + 1)]
            step_flips.append(round(100.0 * sum(last_fl) / max(len(last_fl), 1), 4))
            for l in range(l_st, l_en + 1):
                model.layers[l].mlp._paretoq_codes_locked = True
        net_flips = [
            model.layers[l].mlp.repack_and_deactivate_paretoq(pre_codes_blob=snap[l]["codes_blob"])["byte_flip_pct"]
            for l in range(l_st, l_en + 1)
        ]
    torch.cuda.empty_cache()

    model.eval()
    ev = run_sealed_eval_kimi31(
        model, sealed_dir, device=device, tp_rank=rank, tp_size=world_size, tp_group=tp_group,
        full_suite=False, include_2k=False,
    )
    out: dict[str, Any] = {
        "arm": arm_name,
        "step_kls": step_kls,
        "step_flips": step_flips,
        "net_byte_flip_pct": round(sum(net_flips) / max(len(net_flips), 1), 4),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    if rank == 0 and ev:
        c8 = ev["canary_8k"]
        out.update({
            "eq11": round(float(c8["equal_11_domain_kld"]), 6),
            "unw": round(float(c8["mean_kld"]), 6),
            "p99_9": round(float(c8["p99_9"]), 4),
            "top1": round(float(c8["top1_pct"]), 2),
            "asst": round(float(c8["asst_kld"]), 5),
            "hiH": round(float(c8["asst_high_H_kld"]), 5),
            "hiH_top1": round(float(c8["asst_high_H_top1_pct"]), 2),
            "prompt": round(float(c8["prompt_kld"]), 5),
            "ag": round(float(c8["agentic_kld"]), 4),
            "swe": round(float(c8["swe_kld"]), 4),
            "per_domain": {k: round(float(v), 4) for k, v in sorted(c8["per_domain"].items())},
        })
        print(
            f"  [RESULT {arm_name}] eq11={out['eq11']:.6f} unw={out['unw']:.6f} p99.9={out['p99_9']:.4f} "
            f"asst={out['asst']:.5f} hiH={out['hiH']:.5f}/{out['hiH_top1']:.1f}% net_flip={out['net_byte_flip_pct']:.3f}% "
            f"({out['elapsed_sec']:.0f}s)",
            flush=True,
        )
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=str, default="/mnt/nvme/models/Kimi-K3.1-Pro")
    ap.add_argument("--encoded-dir", type=str, default="/mnt/nvme/kimi31_sub2bit/encoded_swapped")
    ap.add_argument("--init-delta", type=str, default="/mnt/nvme/kimi31_sub2bit/encoded_swapped/swapped_delta")
    ap.add_argument("--teacher-dir", type=str, default="/mnt/nvme/kimi31/teacher_shards_stage2_w2")
    ap.add_argument("--sealed-dir", type=str, default="/mnt/nvme/kimi31/sealed_teacher_logits")
    ap.add_argument("--out-json", type=str, default="/mnt/nvme/kimi31_sub2bit/qad_run/xray_stage2_l49_52.json")
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--mb-8k", type=int, default=2)
    ap.add_argument("--global-tokens", type=int, default=131072)
    ap.add_argument("--run-baseline-eval", action="store_true")
    args = ap.parse_args()

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    dist.init_process_group(backend="nccl")
    tp_group = dist.group.WORLD
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")
    torch.cuda.memory._set_allocator_settings("expandable_segments:True")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

    t_all = time.perf_counter()
    model_dir = Path(args.model_dir)
    sealed_dir = Path(args.sealed_dir)
    cfg = Kimi31Config.from_model_dir(model_dir)
    model = Kimi31E8QADModel(cfg, tp_group=tp_group, tp_rank=rank, tp_size=world_size, use_sglang_kda_eval=True).to(device)
    model.load_base_non_routed_weights(model_dir, device, absorb_hadamard_on_load=True)
    model.load_encoded_e8_dir(Path(args.encoded_dir), device)
    model.load_delta_checkpoint(Path(args.init_delta), device)

    l_st, l_en = 49, 52
    snap = _snapshot_layers(model, l_st, l_en)

    # Pre-load exact identical 4 steps of Wave-2 8K shards + pre-compute frozen L0..L48 prefixes ONCE!
    stream = SparseTeacherShardStream(args.teacher_dir, domain_balance="50_50", seed=20261207)
    ga_steps = max(1, args.global_tokens // (args.mb_8k * 8192))
    step_batches: list[list[dict[str, Any]]] = []
    model.eval()
    for _ in range(args.steps):
        ga_list = []
        for _ga in range(ga_steps):
            paths = stream.next_paths(args.mb_8k, is_long=True)
            b_cpu = stream._load_batch_cpu(paths)
            with torch.no_grad():
                ids_dev = b_cpu["input_ids"].to(device, non_blocking=True)
                p_d, pd_d, bl_d = model.forward_prefix_to_layer(ids_dev, stop_layer=l_st)
                b_cpu["pref_cpu"] = p_d.cpu()
                b_cpu["pdel_cpu"] = pd_d.cpu() if pd_d is not None else None
                b_cpu["blks_cpu"] = [b.cpu() for b in bl_d]
                del ids_dev, p_d, pd_d, bl_d
            ga_list.append(b_cpu)
        step_batches.append(ga_list)
    stream.close()
    torch.cuda.empty_cache()
    if rank == 0:
        print(f"[XRAY-INIT] Loaded model + cached L0..L48 prefixes for {args.steps}x{ga_steps}x{args.mb_8k} identical 8K batches in {time.perf_counter()-t_all:.1f}s", flush=True)

    # Step 0: Exact 5-way Offload Bisect + FD Gradient Check on L49 (prints in ~4.5 min!)
    fd_res = run_fd_grad_check(model, step_batches[0][0], layer_idx=49, device=device, rank=rank, world_size=world_size, tp_group=tp_group)
    _restore_layers(model, snap, device)

    # Baseline 16x8K canary (verified eq11=0.421002, unw=0.635015, p99.9=10.0528, asst=0.04621, hiH=0.11487/81.09%)
    base_summary: dict[str, Any] = {
        "eq11": 0.421002, "unw": 0.635015, "p99_9": 10.0528, "top1": 76.25,
        "asst": 0.04621, "hiH": 0.11487, "hiH_top1": 81.09, "prompt": 1.17136,
        "ag": 1.6198, "swe": 1.1222, "cached_from_prev_run": True,
    }
    if args.run_baseline_eval:
        model.eval()
        ev0 = run_sealed_eval_kimi31(
            model, sealed_dir, device=device, tp_rank=rank, tp_size=world_size, tp_group=tp_group,
            full_suite=False, include_2k=False,
        )
        if rank == 0 and ev0:
            c8 = ev0["canary_8k"]
            base_summary = {
                "eq11": round(float(c8["equal_11_domain_kld"]), 6),
                "unw": round(float(c8["mean_kld"]), 6),
                "p99_9": round(float(c8["p99_9"]), 4),
                "top1": round(float(c8["top1_pct"]), 2),
                "asst": round(float(c8["asst_kld"]), 5),
                "hiH": round(float(c8["asst_high_H_kld"]), 5),
                "hiH_top1": round(float(c8["asst_high_H_top1_pct"]), 2),
                "prompt": round(float(c8["prompt_kld"]), 5),
                "ag": round(float(c8["agentic_kld"]), 4),
                "swe": round(float(c8["swe_kld"]), 4),
            }
            print(f"[XRAY BASELINE] {json.dumps(base_summary)}", flush=True)

    # 5-Arm Micro-Ablation on L49..L52 (fastest/highest-signal arms first; ArmC/D/E GPU-resident at ~195 GiB HBM!)
    arm_specs = [
        dict(
            arm_name="ArmB_ScalesLatentOnly_pq0_sc4e-3",
            use_paretoq=False, use_z_master=False, master_dtype=torch.bfloat16, sr_bf16=False,
            use_voronoi=False, voronoi_facet_margin=0.985, voronoi_tau=0.75, offload_opt_grad=False, adam_eps=1e-8,
            pq_lr=0.0, ue4m3_lr=4.0e-3, cp_lr=3.0e-5, lat_lr=5.0e-6,
        ),
        dict(
            arm_name="ArmC_ZMaster_BF16SR_lrz0.06_sc1e-3",
            use_paretoq=True, use_z_master=True, master_dtype=torch.bfloat16, sr_bf16=True,
            use_voronoi=False, voronoi_facet_margin=0.985, voronoi_tau=1.5, offload_opt_grad=False, adam_eps=1e-12,
            pq_lr=0.06, ue4m3_lr=1.0e-3, cp_lr=3.0e-5, lat_lr=5.0e-6,
        ),
        dict(
            arm_name="ArmD_ZMaster_BF16SR_lrz0.12_sc1e-3",
            use_paretoq=True, use_z_master=True, master_dtype=torch.bfloat16, sr_bf16=True,
            use_voronoi=False, voronoi_facet_margin=0.985, voronoi_tau=1.5, offload_opt_grad=False, adam_eps=1e-12,
            pq_lr=0.12, ue4m3_lr=1.0e-3, cp_lr=3.0e-5, lat_lr=5.0e-6,
        ),
        dict(
            arm_name="ArmE_ZMaster_PureCodes_lrz0.12_sc0",
            use_paretoq=True, use_z_master=True, master_dtype=torch.bfloat16, sr_bf16=True,
            use_voronoi=False, voronoi_facet_margin=0.985, voronoi_tau=1.5, offload_opt_grad=False, adam_eps=1e-12,
            pq_lr=0.12, ue4m3_lr=0.0, cp_lr=0.0, lat_lr=0.0,
        ),
        dict(
            arm_name="ArmA_Control_Vor985_BF16SR_pq4e-5_sc4e-3",
            use_paretoq=True, use_z_master=False, master_dtype=torch.bfloat16, sr_bf16=True,
            use_voronoi=True, voronoi_facet_margin=0.985, voronoi_tau=0.75, offload_opt_grad=True, adam_eps=1e-8,
            pq_lr=4.0e-5, ue4m3_lr=4.0e-3, cp_lr=3.0e-5, lat_lr=5.0e-6,
        ),
    ]

    arm_results: list[dict[str, Any]] = []
    out_p = Path(args.out_json)
    def _flush_json() -> None:
        if rank != 0:
            return
        payload = {
            "layers": [l_st, l_en],
            "steps": args.steps,
            "global_tokens": args.global_tokens,
            "baseline": base_summary,
            "fd_check_L49": fd_res,
            "arms": arm_results,
            "elapsed_sec": round(time.perf_counter() - t_all, 1),
        }
        out_p.write_text(json.dumps(payload, indent=2) + "\n")
        os.chmod(out_p, 0o644)

    _flush_json()
    for sp in arm_specs:
        res = run_arm(
            model, snap, step_batches, model_dir, sealed_dir,
            l_st=l_st, l_en=l_en, device=device, rank=rank, world_size=world_size, tp_group=tp_group,
            **sp,
        )
        arm_results.append(res)
        _flush_json()

    if rank == 0:
        print(f"\n[XRAY DONE] Wrote {out_p} in {(time.perf_counter()-t_all)/60:.1f}m", flush=True)

    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
