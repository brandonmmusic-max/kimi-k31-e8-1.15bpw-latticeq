#!/usr/bin/env python3
"""Post-Stage-1 Unbiased MC-Fisher Sensitivity + Opt B++ (1.1480 bpw) MCKP Rate Swap & Gate G1.

Executes four tightly integrated post-Stage-1 steps in ~12-16 minutes on 8x B300:
  1. Single-pass unbiased Monte Carlo Teacher Fisher (`y_t ~ P_T`, centered score `e_{y_t} - p_t`
     with exact zero cross-token covariance!) over `64 x 8K` (`524K` tokens) while simultaneously
     accumulating exact post-Stage-1 layer input Hessians `H_in[l]` and `H_w2[l]` in Contract C
     Hadamard coordinates (0 B GPU Hessian footprint; 7.8 GiB CPU RAM).
  2. Global `82,432`-expert 3-rate `{E8-8b, E8-10b-Shell, E8H-12b-Shfl}` MCKP re-solve at
     `--target-bpw 1.1480` (funding `Opt B++` zero-W4A4 dense + `C=16` + Vision + `1M` KV on
     `5x RTX PRO 6000` while fixing Phase 1's `L01/L02/L50` zero-12b depth skew) with convex
     promotion hysteresis (`--promote-hysteresis`, `--max-promote-frac`).
  3. Exact post-Stage-1 layer `H_in`/`H_w2` LDLQ re-encoding of ONLY changed experts (`r_new != r_old`)
     from source MXFP4 weights in Contract C Hadamard basis, followed by a 1st-order KL directional
     guard `<G_KL, W_new - W_old> < 0` over `16 x 8K` that vetoes any promotion fighting Stage 1
     dense compensation and recycles the freed bit budget to un-demote the highest-damage demotions.
  4. Emits exact MC-Fisher Stage 2 `K=4` block sensitivity (`stage1_block_sensitivity.json`,
     replacing the RMSNorm-cancelled `1.01x` probe), writes atomic `encoded_swapped/`, and runs
     Gate G1 sealed FP64 canary (`16x8K + 16x2K`) with optional 3-step dense+scale settle and
     strict rollback metadata.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
import torch
import torch.distributed as dist

import e8_mckp_codec as codec
from eval_kimi31_fp64_b300 import run_sealed_eval_kimi31
from kimi31_e8_modules import (
    BITS_TO_RATE_ID,
    RATE_ID_TO_BITS,
    Kimi31Config,
    Kimi31E8QADModel,
    _dequantize_mxfp4_matrix,
    fwht_block_last_dim,
    fwht_tp5_w2_last_dim,
    ue4m3_decode_bytes,
    ue4m3_encode_bytes,
    vocab_parallel_mcfisher_surrogate,
    vocab_parallel_sparse_kl,
)
from train_kimi31_e8_qad_b300 import (
    SparseTeacherShardStream,
    _fmt_span_diag,
    partition_stage2_blocks,
    run_global_qad_stage,
)

# Empirical Contract A-Final E8 -> FP4 NMSE by rate_id (convex Pareto frontier: 8b -> 10b-Shell -> 12b-Shfl)
RATE_ID_TO_NMSE: dict[int, float] = {
    0: 0.3160,  # E8-8b
    2: 0.2360,  # E8-10b-Shell
    3: 0.1780,  # E8H-12b-Shfl
}
RATE_IDX_TO_ID: tuple[int, int, int] = (0, 2, 3)
RATE_ID_TO_IDX: dict[int, int] = {0: 0, 2: 1, 3: 2}
NMSE_VEC: np.ndarray = np.array([0.3160, 0.2360, 0.1780], dtype=np.float64)


def _rank0_print(rank: int, msg: str) -> None:
    if rank == 0:
        print(msg, flush=True)


def _compute_bpw_from_rates(rate_ids: np.ndarray, scale_overhead_bpw: float = codec.KIMI31_SCALE_BPW_EXACT) -> float:
    bits_map = {0: 1.00, 2: 1.25, 3: 1.50}
    flat = rate_ids.reshape(-1)
    payload = float(sum(bits_map[int(r)] for r in flat)) / float(max(flat.size, 1))
    return payload + float(scale_overhead_bpw)


@torch.no_grad()
def compute_current_expert_wnorm2(
    model: Kimi31E8QADModel,
    device: torch.device,
    tp_group,
    tp_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact decoded Frobenius norm^2 `[L_moe, E, 3]` and current rate map `[L_moe, E]`."""
    cfg = model.cfg
    n_moe = cfg.num_hidden_layers - cfg.first_k_dense_replace
    e_loc = cfg.num_experts // tp_size
    I = cfg.moe_intermediate_size
    H_lat = cfg.routed_expert_hidden_size

    wn2_loc = torch.zeros((n_moe, e_loc, 3), dtype=torch.float64, device=device)
    rates_loc = torch.zeros((n_moe, e_loc), dtype=torch.int64, device=device)

    for mi in range(n_moe):
        l = cfg.first_k_dense_replace + mi
        moe = model.layers[l].mlp
        rates_loc[mi].copy_(moe.expert_rate.to(device=device, dtype=torch.int64))
        for le in range(e_loc):
            w13, w2 = moe._effective_expert_weights(le)
            w13_f = w13.float()
            w2_f = w2.float()
            wn2_loc[mi, le, 0] = w13_f[:I].square().sum().double()
            wn2_loc[mi, le, 1] = w13_f[I:].square().sum().double()
            wn2_loc[mi, le, 2] = w2_f.square().sum().double()

    if tp_group is not None and tp_size > 1:
        wn2_list = [torch.empty_like(wn2_loc) for _ in range(tp_size)]
        r_list = [torch.empty_like(rates_loc) for _ in range(tp_size)]
        dist.all_gather(wn2_list, wn2_loc, group=tp_group)
        dist.all_gather(r_list, rates_loc, group=tp_group)
        wn2_full = torch.cat(wn2_list, dim=1).cpu().numpy()
        rates_full = torch.cat(r_list, dim=1).cpu().numpy().astype(np.uint8)
    else:
        wn2_full = wn2_loc.cpu().numpy()
        rates_full = rates_loc.cpu().numpy().astype(np.uint8)
    return wn2_full, rates_full


def capture_mcfisher_and_hessians(
    model: Kimi31E8QADModel,
    shard_stream: SparseTeacherShardStream,
    *,
    n_seqs: int,
    mb_seqs: int,
    device: torch.device,
    tp_rank: int,
    tp_size: int,
    tp_group,
    use_checkpoint: bool = True,
    cpu_offload_ckpt: bool = False,
    seed: int = 20261206,
) -> tuple[np.ndarray, dict[int, torch.Tensor], dict[int, torch.Tensor]]:
    """Run 1-pass unbiased Monte Carlo Teacher Fisher (`y_t ~ P_T`) + exact layer `H_in`/`H_w2` capture.

    Only `coupled_scales` (`224 KB` total across 92 layers) carries `requires_grad=True`, keeping
    all dense/scale weight gradients off GPU while delivering exact `dL/dW13` and `dL/dW2` into
    per-layer backward hooks. Returns:
      - `fisher_full`: `[L_moe, E, 3]` float64 unbiased MC-Fisher trace per `(layer, expert, matrix)`
      - `H_in_by_layer`: `{l: [H_lat, H_lat] float32 CPU}` normalized post-Stage-1 rotated input Hessian
      - `H_w2_by_layer`: `{l: [I, I] float32 CPU}` normalized post-Stage-1 rotated w2 input Hessian
    """
    cfg = model.cfg
    first_moe = cfg.first_k_dense_replace
    n_moe = cfg.num_hidden_layers - first_moe
    e_loc = cfg.num_experts // tp_size
    I = cfg.moe_intermediate_size
    H_lat = cfg.routed_expert_hidden_size

    # Freeze all parameters except tiny coupled_scales so w13_all/w2_all stay in autograd with ~0 grad HBM!
    saved_req = [(p, p.requires_grad) for p in model.parameters()]
    for p in model.parameters():
        p.requires_grad = False
        p.grad = None
    for l in range(first_moe, cfg.num_hidden_layers):
        model.layers[l].mlp.coupled_scales.requires_grad = True

    fisher_loc = torch.zeros((n_moe, e_loc, 3), dtype=torch.float64, device=device)
    H_in_cpu = {l: torch.zeros((H_lat, H_lat), dtype=torch.float32) for l in range(first_moe, cfg.num_hidden_layers)}
    H_w2_cpu = {l: torch.zeros((I, I), dtype=torch.float32) for l in range(first_moe, cfg.num_hidden_layers)}
    n_in = {l: 0 for l in range(first_moe, cfg.num_hidden_layers)}
    n_w2 = {l: 0 for l in range(first_moe, cfg.num_hidden_layers)}
    h_acc: dict[str, Any] = {"H_in": H_in_cpu, "H_w2": H_w2_cpu, "n_in": n_in, "n_w2": n_w2, "seen_mb": set()}

    def _mcfisher_hook(layer_idx: int, kind: str, g: torch.Tensor) -> None:
        mi = layer_idx - first_moe
        if kind == "w13":
            gf = g.detach().float()
            fisher_loc[mi, :, 0].add_(gf[:, :I, :].square().sum(dim=(1, 2)).double())
            fisher_loc[mi, :, 1].add_(gf[:, I:, :].square().sum(dim=(1, 2)).double())
        elif kind == "w2":
            gf = g.detach().float()
            fisher_loc[mi, :, 2].add_(gf.square().sum(dim=(1, 2)).double())
        elif kind.startswith("w13_e"):
            le = int(kind[5:])
            gf = g.detach().float()
            fisher_loc[mi, le, 0] += float(gf[:I].square().sum().double().item())
            fisher_loc[mi, le, 1] += float(gf[I:].square().sum().double().item())
        elif kind.startswith("w2_e"):
            le = int(kind[4:])
            gf = g.detach().float()
            fisher_loc[mi, le, 2] += float(gf.square().sum().double().item())

    for l in range(first_moe, cfg.num_hidden_layers):
        moe = model.layers[l].mlp
        moe._grad_hook_fn = _mcfisher_hook
        moe._hessian_accum = h_acc

    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    n_mbs = max(1, (n_seqs + mb_seqs - 1) // mb_seqs)
    t0 = time.perf_counter()
    model.train()

    try:
        for mb in range(n_mbs):
            cur_n = min(mb_seqs, n_seqs - mb * mb_seqs)
            paths = shard_stream.next_paths(cur_n, is_long=True)
            batch = shard_stream._load_batch_cpu(paths)
            ids = batch["input_ids"].to(device, non_blocking=True)
            t_ids = batch["topk_ids"].to(device, non_blocking=True)
            t_probs = batch["topk_probs"].to(device, non_blocking=True)

            h_acc["seen_mb"].clear()
            hidden, _, _ = model.forward_hidden(
                ids, use_checkpoint=use_checkpoint, cpu_offload_ckpt=cpu_offload_ckpt
            )
            surr = vocab_parallel_mcfisher_surrogate(
                hidden,
                model.lm_head,
                t_ids,
                t_probs,
                vocab_start=model.vocab_start,
                vocab_end=model.vocab_end,
                tp_group=tp_group,
                tp_size=tp_size,
                generator=gen,
            )
            surr.backward()
            for l in range(first_moe, cfg.num_hidden_layers):
                model.layers[l].mlp.coupled_scales.grad = None

            if tp_rank == 0 and (mb == 0 or (mb + 1) % 8 == 0 or mb + 1 == n_mbs):
                dt = time.perf_counter() - t0
                _rank0_print(tp_rank, f"[MC-FISHER] mb {mb+1:02d}/{n_mbs:02d} ({dt:.1f}s)")
    finally:
        for l in range(first_moe, cfg.num_hidden_layers):
            moe = model.layers[l].mlp
            moe._grad_hook_fn = None
            moe._hessian_accum = None
            moe.coupled_scales.grad = None
        for p, rg in saved_req:
            p.requires_grad = rg

    fisher_loc.div_(float(n_mbs))
    if tp_group is not None and tp_size > 1:
        f_list = [torch.empty_like(fisher_loc) for _ in range(tp_size)]
        dist.all_gather(f_list, fisher_loc, group=tp_group)
        fisher_full = torch.cat(f_list, dim=1).cpu().numpy()
    else:
        fisher_full = fisher_loc.cpu().numpy()

    # Normalize H_in and all-reduce H_w2 across EP ranks so layer-level H_w2 covers all 896 experts
    for l in range(first_moe, cfg.num_hidden_layers):
        H_in_cpu[l].div_(float(max(n_in[l], 1)))
        if tp_group is not None and tp_size > 1:
            hw2_g = H_w2_cpu[l].to(device)
            nw2_g = torch.tensor([n_w2[l]], dtype=torch.int64, device=device)
            dist.all_reduce(hw2_g, op=dist.ReduceOp.SUM, group=tp_group)
            dist.all_reduce(nw2_g, op=dist.ReduceOp.SUM, group=tp_group)
            H_w2_cpu[l] = (hw2_g / float(max(int(nw2_g.item()), 1))).cpu()
            del hw2_g, nw2_g
        else:
            H_w2_cpu[l].div_(float(max(n_w2[l], 1)))

    return fisher_full, H_in_cpu, H_w2_cpu


def compute_expert_kl_fisher_weights(
    fisher_full: np.ndarray,
    wn2_full: np.ndarray,
    old_rates: np.ndarray,
    cfg: Kimi31Config,
) -> np.ndarray:
    """Compute scalar expected KL-Fisher curvature weight `S[L_moe, E]` per expert.

    Expected end-to-end KL damage at candidate rate `r` is `D(l, e, r) = S[l, e] * NMSE(r)`, where:
        S[l, e] = 0.5 * sum_{m in {w1,w3,w2}} (F_{l,e,m} / d_m) * (||W_q||_F^2 / (1 - NMSE(r_old)))
    """
    d_m = float(cfg.moe_intermediate_size * cfg.routed_expert_hidden_size)
    old_nmse = np.vectorize(lambda r: RATE_ID_TO_NMSE[int(r)], otypes=[np.float64])(old_rates)
    w_src_n2 = wn2_full / np.clip(1.0 - old_nmse[..., None], 0.1, 1.0)
    S = 0.5 * np.sum((fisher_full / d_m) * w_src_n2, axis=-1)
    # Tiny positive floor prevents zero-hit experts from dividing by zero while ranking them lowest
    return np.maximum(S, 1e-18)


def solve_hysteresis_mckp(
    expert_S: np.ndarray,
    old_rates: np.ndarray,
    *,
    target_bpw: float,
    promote_hysteresis: float = 2.0,
    max_promote_frac: float = 0.08,
    scale_overhead_bpw: float = codec.KIMI31_SCALE_BPW_EXACT,
) -> dict[str, Any]:
    """Solve convex global 3-rate MCKP at `target_bpw` with hysteresis discounting on promotions.

    Demotions below `r_old` pay full Fisher cost `1.0x`; promotions above `r_old` are discounted
    by `1 / h` (`h >= promote_hysteresis`), preserving strict convexity on every item while capping
    promoted experts at `<= max_promote_frac * N` via exact bisection on `h`.
    """
    S_flat = expert_S.reshape(-1).astype(np.float64)
    old_flat = old_rates.reshape(-1).astype(np.int64)
    N = int(S_flat.size)
    max_prom = int(math.floor(max_promote_frac * N))

    def _solve_for_h(h: float) -> tuple[dict[str, Any], int]:
        inv_h = 1.0 / max(h, 1.0)
        L = np.empty((N, 3), dtype=np.float64)
        # Base distortion at 8b, 10b, 12b
        L[:, 0] = S_flat * NMSE_VEC[0]
        L[:, 1] = S_flat * NMSE_VEC[1]
        L[:, 2] = S_flat * NMSE_VEC[2]

        # Discount gains strictly above r_old by inv_h (strictly convex!)
        m0 = old_flat == 0  # currently 8b: both 8->10 and 10->12 are promotions
        L[m0, 1] = L[m0, 0] - (L[m0, 0] - S_flat[m0] * NMSE_VEC[1]) * inv_h
        L[m0, 2] = L[m0, 0] - (L[m0, 0] - S_flat[m0] * NMSE_VEC[2]) * inv_h

        m2 = old_flat == 2  # currently 10b: 8->10 keeps full loss, 10->12 is a promotion
        L[m2, 2] = L[m2, 1] - (L[m2, 1] - S_flat[m2] * NMSE_VEC[2]) * inv_h

        res = codec.solve_mckp_3rate_exact(L, target_total_bpw=target_bpw, scale_overhead_bpw=scale_overhead_bpw)
        r_new = res["rate_ids"]
        n_prom = int((r_new > old_flat).sum())
        return res, n_prom

    h_used = max(float(promote_hysteresis), 1.0)
    res, n_prom = _solve_for_h(h_used)
    if n_prom > max_prom:
        lo_h = h_used
        hi_h = h_used * 2.0
        for _ in range(12):
            res_hi, np_hi = _solve_for_h(hi_h)
            if np_hi <= max_prom:
                break
            lo_h = hi_h
            hi_h *= 2.0
        for _ in range(14):
            mid_h = 0.5 * (lo_h + hi_h)
            res_m, np_m = _solve_for_h(mid_h)
            if np_m <= max_prom:
                hi_h = mid_h
                res, n_prom = res_m, np_m
            else:
                lo_h = mid_h
        h_used = hi_h
        res, n_prom = _solve_for_h(h_used)

    new_rates = res["rate_ids"].reshape(old_rates.shape).astype(np.uint8)
    n_dem = int((new_rates < old_rates).sum())
    return {
        "new_rates": new_rates,
        "achieved_bpw": float(res["achieved_bpw"]),
        "counts": res["counts"],
        "fracs": res["fracs"],
        "hysteresis_used": float(h_used),
        "n_promoted": int(n_prom),
        "n_demoted": int(n_dem),
        "n_changed": int(n_prom + n_dem),
    }


def _default_source_expert_loader(
    model_dir: Path,
    cfg: Kimi31Config,
    layer_idx: int,
    global_expert_ids: list[int],
    device: torch.device,
    hadamard_absorbed: bool,
) -> dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Load and Contract-C-rotate ONLY `global_expert_ids` from `model_dir` for `layer_idx`."""
    idx_p = Path(model_dir) / "model.safetensors.index.json"
    wmap = json.loads(idx_p.read_text(encoding="utf-8"))["weight_map"]
    prefix = f"language_model.model.layers.{layer_idx}.block_sparse_moe.experts."
    by_shard: dict[str, list[int]] = {}
    for e in global_expert_ids:
        sf = wmap[f"{prefix}{e}.w1.weight_packed"]
        by_shard.setdefault(sf, []).append(e)

    out: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    from safetensors import safe_open

    for sf, exps in by_shard.items():
        with safe_open(str(Path(model_dir) / sf), framework="pt", device="cpu") as fh:
            for c0 in range(0, len(exps), 16):
                sub = exps[c0 : c0 + 16]
                w1_d = _dequantize_mxfp4_matrix(
                    torch.stack([fh.get_tensor(f"{prefix}{e}.w1.weight_packed") for e in sub], dim=0),
                    torch.stack([fh.get_tensor(f"{prefix}{e}.w1.weight_scale") for e in sub], dim=0),
                    device,
                )
                w3_d = _dequantize_mxfp4_matrix(
                    torch.stack([fh.get_tensor(f"{prefix}{e}.w3.weight_packed") for e in sub], dim=0),
                    torch.stack([fh.get_tensor(f"{prefix}{e}.w3.weight_scale") for e in sub], dim=0),
                    device,
                )
                w2_d = _dequantize_mxfp4_matrix(
                    torch.stack([fh.get_tensor(f"{prefix}{e}.w2.weight_packed") for e in sub], dim=0),
                    torch.stack([fh.get_tensor(f"{prefix}{e}.w2.weight_scale") for e in sub], dim=0),
                    device,
                )
                if hadamard_absorbed:
                    w1_d = fwht_block_last_dim(w1_d, cfg.hadamard_block_in)
                    w3_d = fwht_block_last_dim(w3_d, cfg.hadamard_block_in)
                    w2_d = fwht_block_last_dim(w2_d.transpose(-1, -2), cfg.hadamard_block_in).transpose(-1, -2)
                    w2_d = fwht_tp5_w2_last_dim(
                        w2_d, cfg.tp5_i_splits, cfg.scale_group_size, cfg.hadamard_block_w2_tail
                    )
                for k_i, e in enumerate(sub):
                    out[e] = (w1_d[k_i].contiguous(), w3_d[k_i].contiguous(), w2_d[k_i].contiguous())
    return out


@torch.no_grad()
def reencode_changed_experts_with_ldlq(
    model: Kimi31E8QADModel,
    old_rates: np.ndarray,
    new_rates: np.ndarray,
    H_in_by_layer: dict[int, torch.Tensor],
    H_w2_by_layer: dict[int, torch.Tensor],
    *,
    model_dir: Optional[Path],
    device: torch.device,
    tp_rank: int,
    source_loader: Optional[Callable[[int, list[int], torch.device], dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]]] = None,
    ldlq_damp: float = 0.01,
    scale_refit_iters: int = 2,
) -> dict[int, dict[int, dict[str, Any]]]:
    """Re-encode ONLY changed EP-local experts (`r_new != r_old`) using exact post-S1 layer `H_in`/`H_w2` LDLQ.

    Returns CPU-compact candidate map `cands[layer_idx][local_e] = {rate_id, blob, w13_scales_u8, w2_scales_u8, coupled}`.
    """
    cfg = model.cfg
    first_moe = cfg.first_k_dense_replace
    n_moe = cfg.num_hidden_layers - first_moe
    H_lat = cfg.routed_expert_hidden_size
    g13_bounds = codec.w13_group_bounds(H_lat) if (H_lat % 128 == 0) else [(0, H_lat)]
    g2_bounds = (
        codec.w2_group_bounds(cfg.tp5_i_splits)
        if sum(cfg.tp5_i_splits) == cfg.moe_intermediate_size
        else [(0, cfg.moe_intermediate_size)]
    )

    cands: dict[int, dict[int, dict[str, Any]]] = {}
    t0 = time.perf_counter()
    total_reenc = 0

    for mi in range(n_moe):
        l = first_moe + mi
        moe = model.layers[l].mlp
        changed_local: list[tuple[int, int, int]] = []  # (local_e, global_e, new_rid)
        for le in range(moe.local_experts):
            ge = moe.e_start + le
            ro = int(old_rates[mi, ge])
            rn = int(new_rates[mi, ge])
            if rn != ro:
                changed_local.append((le, ge, rn))
        if not changed_local:
            continue

        # Build ONE exact post-S1 layer LDLQ plan for w13 and ONE for w2
        plan_w13 = codec.prepare_ldlq_plan(H_in_by_layer[l].to(device), g13_bounds, damp=ldlq_damp)
        plan_w2 = codec.prepare_ldlq_plan(H_w2_by_layer[l].to(device), g2_bounds, damp=ldlq_damp)

        ge_ids = [ge for _, ge, _ in changed_local]
        if source_loader is not None:
            src_map = source_loader(l, ge_ids, device)
        else:
            assert model_dir is not None, "model_dir or source_loader is required"
            src_map = _default_source_expert_loader(model_dir, cfg, l, ge_ids, device, moe.hadamard_absorbed)

        # Group changed experts by target rate_id to batch shared-plan LDLQ calls cleanly
        by_rate: dict[int, list[tuple[int, int]]] = {}
        for le, ge, rn in changed_local:
            by_rate.setdefault(rn, []).append((le, ge))

        layer_cands: dict[int, dict[str, Any]] = {}
        for rn, pairs in by_rate.items():
            for c0 in range(0, len(pairs), 8):
                sub = pairs[c0 : c0 + 8]
                w13_list: list[torch.Tensor] = []
                w2_list: list[torch.Tensor] = []
                for _, ge in sub:
                    w1, w3, w2 = src_map[ge]
                    w13_list.append(w1)
                    w13_list.append(w3)
                    w2_list.append(w2)

                enc13 = codec.encode_matrices_shared_plan_e8(
                    w13_list, rn, g13_bounds, ldlq_plan=plan_w13, scale_refit_iters=scale_refit_iters
                )
                enc2 = codec.encode_matrices_shared_plan_e8(
                    w2_list, rn, g2_bounds, ldlq_plan=plan_w2, scale_refit_iters=scale_refit_iters
                )
                for idx_k, (le, _ge) in enumerate(sub):
                    e1 = enc13[2 * idx_k]
                    e3 = enc13[2 * idx_k + 1]
                    e2 = enc2[idx_k]
                    b1 = codec.pack_codes_flat_bytes(e1.codes, rn)
                    b3 = codec.pack_codes_flat_bytes(e3.codes, rn)
                    b2 = codec.pack_codes_flat_bytes(e2.codes, rn)
                    blob = torch.cat((b1, b3, b2), dim=0).cpu().contiguous()
                    w13_u8 = torch.cat((e1.scales_u8, e3.scales_u8), dim=0).cpu().contiguous()
                    w2_u8 = e2.scales_u8.cpu().contiguous()
                    cp = torch.tensor(
                        [e1.matrix_scale, e3.matrix_scale, e2.matrix_scale, 1.0, 1.0],
                        dtype=torch.float32,
                    )
                    layer_cands[le] = {
                        "rate_id": int(rn),
                        "blob": blob,
                        "w13_scales_u8": w13_u8,
                        "w2_scales_u8": w2_u8,
                        "coupled": cp,
                    }
                    total_reenc += 1

        cands[l] = layer_cands
        del plan_w13, plan_w2, src_map
        if tp_rank == 0 and (mi % 16 == 0 or mi == n_moe - 1):
            _rank0_print(tp_rank, f"[LDLQ-REENC] L{l:02d} done (rank0_reencoded={total_reenc}, {time.perf_counter()-t0:.1f}s)")

    return cands


@torch.no_grad()
def _decode_candidate_expert(
    cand: dict[str, Any],
    cfg: Kimi31Config,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Decode compact CPU candidate into `(w13_new [2I, H_lat], w2_new [H_lat, I])` FP32 on `device`."""
    rn = int(cand["rate_id"])
    I = cfg.moe_intermediate_size
    H_lat = cfg.routed_expert_hidden_size
    g13_bounds = codec.w13_group_bounds(H_lat) if (H_lat % 128 == 0) else [(0, H_lat)]
    g2_bounds = (
        codec.w2_group_bounds(cfg.tp5_i_splits)
        if sum(cfg.tp5_i_splits) == I
        else [(0, I)]
    )
    b1 = codec.expected_flat_code_bytes(I, H_lat, rn)
    b2 = codec.expected_flat_code_bytes(H_lat, I, rn)
    blob = cand["blob"].to(device)
    c1 = codec.unpack_codes_flat_bytes(blob[:b1], rn, (I, H_lat // 8))
    c3 = codec.unpack_codes_flat_bytes(blob[b1 : 2 * b1], rn, (I, H_lat // 8))
    c2 = codec.unpack_codes_flat_bytes(blob[2 * b1 : 2 * b1 + b2], rn, (H_lat, I // 8))
    s13_u8 = cand["w13_scales_u8"].to(device)
    s2_u8 = cand["w2_scales_u8"].to(device)
    cp = cand["coupled"]
    w1 = codec.dequantize_matrix_e8(c1, s13_u8[:I], float(cp[0].item()), rn, g13_bounds)
    w3 = codec.dequantize_matrix_e8(c3, s13_u8[I:], float(cp[1].item()), rn, g13_bounds)
    w2 = codec.dequantize_matrix_e8(c2, s2_u8, float(cp[2].item()), rn, g2_bounds)
    return torch.cat((w1, w3), dim=0), w2


def run_directional_kl_guard(
    model: Kimi31E8QADModel,
    shard_stream: SparseTeacherShardStream,
    cands: dict[int, dict[int, dict[str, Any]]],
    old_rates: np.ndarray,
    new_rates: np.ndarray,
    expert_S: np.ndarray,
    *,
    n_seqs: int,
    mb_seqs: int,
    target_bpw: float,
    device: torch.device,
    tp_rank: int,
    tp_size: int,
    tp_group,
    use_checkpoint: bool = True,
    cpu_offload_ckpt: bool = False,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Compute 1st-order KL directional inner product `<G_KL, W_new - W_old>` and enforce guard `< 0` on promotions.

    Any promoted expert with `<G_KL, W_new - W_old> >= 0` is vetoed (kept at exact untouched Stage 1 codes+scales),
    and the freed bit budget is recycled to un-demote the highest-damage demoted experts so realized bpw stays
    strictly `<= target_bpw`.
    """
    cfg = model.cfg
    first_moe = cfg.first_k_dense_replace
    n_moe = cfg.num_hidden_layers - first_moe
    e_loc = cfg.num_experts // tp_size

    dir_dot_loc = torch.zeros((n_moe, e_loc), dtype=torch.float64, device=device)

    saved_req = [(p, p.requires_grad) for p in model.parameters()]
    for p in model.parameters():
        p.requires_grad = False
        p.grad = None
    for l in range(first_moe, cfg.num_hidden_layers):
        model.layers[l].mlp.coupled_scales.requires_grad = True

    def _dir_hook(layer_idx: int, kind: str, g: torch.Tensor) -> None:
        lc = cands.get(layer_idx)
        if not lc:
            return
        mi = layer_idx - first_moe
        moe = model.layers[layer_idx].mlp
        with torch.no_grad():
            if kind == "w13":
                for le, cand in lc.items():
                    w13_new, _ = _decode_candidate_expert(cand, cfg, g.device)
                    w13_old, _ = moe._effective_expert_weights(le)
                    dw = w13_new - w13_old.float()
                    dir_dot_loc[mi, le] += float((g[le].detach().float() * dw).sum().double().item())
            elif kind == "w2":
                for le, cand in lc.items():
                    _, w2_new = _decode_candidate_expert(cand, cfg, g.device)
                    _, w2_old = moe._effective_expert_weights(le)
                    dw = w2_new - w2_old.float()
                    dir_dot_loc[mi, le] += float((g[le].detach().float() * dw).sum().double().item())
            elif kind.startswith("w13_e"):
                le = int(kind[5:])
                if le in lc:
                    w13_new, _ = _decode_candidate_expert(lc[le], cfg, g.device)
                    w13_old, _ = moe._effective_expert_weights(le)
                    dir_dot_loc[mi, le] += float((g.detach().float() * (w13_new - w13_old.float())).sum().double().item())
            elif kind.startswith("w2_e"):
                le = int(kind[4:])
                if le in lc:
                    _, w2_new = _decode_candidate_expert(lc[le], cfg, g.device)
                    _, w2_old = moe._effective_expert_weights(le)
                    dir_dot_loc[mi, le] += float((g.detach().float() * (w2_new - w2_old.float())).sum().double().item())

    for l in range(first_moe, cfg.num_hidden_layers):
        model.layers[l].mlp._grad_hook_fn = _dir_hook

    n_mbs = max(1, (n_seqs + mb_seqs - 1) // mb_seqs)
    t0 = time.perf_counter()
    model.train()
    try:
        for mb in range(n_mbs):
            cur_n = min(mb_seqs, n_seqs - mb * mb_seqs)
            paths = shard_stream.next_paths(cur_n, is_long=True)
            batch = shard_stream._load_batch_cpu(paths)
            ids = batch["input_ids"].to(device, non_blocking=True)
            t_ids = batch["topk_ids"].to(device, non_blocking=True)
            t_probs = batch["topk_probs"].to(device, non_blocking=True)
            t_tail = batch["tail_mass"].to(device, non_blocking=True)

            hidden, _, _ = model.forward_hidden(
                ids, use_checkpoint=use_checkpoint, cpu_offload_ckpt=cpu_offload_ckpt
            )
            kl = vocab_parallel_sparse_kl(
                hidden,
                model.lm_head,
                t_ids,
                t_probs,
                t_tail,
                vocab_start=model.vocab_start,
                vocab_end=model.vocab_end,
                tp_group=tp_group,
                tp_size=tp_size,
            )
            (kl / float(n_mbs)).backward()
            for l in range(first_moe, cfg.num_hidden_layers):
                model.layers[l].mlp.coupled_scales.grad = None
            if tp_rank == 0 and (mb == 0 or mb + 1 == n_mbs):
                _rank0_print(tp_rank, f"[DIR-GUARD] mb {mb+1:02d}/{n_mbs:02d} ({time.perf_counter()-t0:.1f}s)")
    finally:
        for l in range(first_moe, cfg.num_hidden_layers):
            model.layers[l].mlp._grad_hook_fn = None
            model.layers[l].mlp.coupled_scales.grad = None
        for p, rg in saved_req:
            p.requires_grad = rg

    if tp_group is not None and tp_size > 1:
        d_list = [torch.empty_like(dir_dot_loc) for _ in range(tp_size)]
        dist.all_gather(d_list, dir_dot_loc, group=tp_group)
        dir_dot_full = torch.cat(d_list, dim=1).cpu().numpy()
    else:
        dir_dot_full = dir_dot_loc.cpu().numpy()

    # Enforce directional guard `<G_KL, W_new - W_old> < 0` on all promotions!
    final_rates = new_rates.copy()
    freed_units = 0  # 1 unit = 0.25 bpw (2 bits/vec8)
    n_prom_total = 0
    n_prom_vetoed = 0

    for mi in range(n_moe):
        for ge in range(cfg.num_experts):
            ro = int(old_rates[mi, ge])
            rn = int(new_rates[mi, ge])
            if rn > ro:
                n_prom_total += 1
                if float(dir_dot_full[mi, ge]) >= 0.0:
                    final_rates[mi, ge] = ro
                    n_prom_vetoed += 1
                    freed_units += RATE_ID_TO_IDX[rn] - RATE_ID_TO_IDX[ro]

    # Recycle freed units to un-demote the highest-damage demotions (preserving exact <= target_bpw!)
    demoted_cands: list[tuple[float, int, int, int]] = []
    for mi in range(n_moe):
        for ge in range(cfg.num_experts):
            ro = int(old_rates[mi, ge])
            rn = int(final_rates[mi, ge])
            if rn < ro:
                du = RATE_ID_TO_IDX[ro] - RATE_ID_TO_IDX[rn]
                # Combined 1st-order + 2nd-order KL damage avoided per bit-unit if we undo this demotion
                fisher_dmg = float(expert_S[mi, ge] * (RATE_ID_TO_NMSE[rn] - RATE_ID_TO_NMSE[ro]))
                first_ord_dmg = max(0.0, float(dir_dot_full[mi, ge]))
                score_per_u = (fisher_dmg + first_ord_dmg) / float(du)
                demoted_cands.append((score_per_u, du, mi, ge))

    demoted_cands.sort(key=lambda t: t[0], reverse=True)
    n_undemoted = 0
    for _sc, du, mi, ge in demoted_cands:
        if freed_units >= du:
            final_rates[mi, ge] = old_rates[mi, ge]
            freed_units -= du
            n_undemoted += 1
        if freed_units <= 0:
            break

    guard_stats = {
        "n_prom_candidates": int(n_prom_total),
        "n_prom_vetoed": int(n_prom_vetoed),
        "n_prom_kept": int(n_prom_total - n_prom_vetoed),
        "n_demotions_undone": int(n_undemoted),
        "achieved_bpw_after_guard": round(_compute_bpw_from_rates(final_rates), 6),
    }
    return final_rates, guard_stats


@torch.no_grad()
def apply_swapped_experts_to_model(
    model: Kimi31E8QADModel,
    old_rates: np.ndarray,
    final_rates: np.ndarray,
    cands: dict[int, dict[int, dict[str, Any]]],
    device: torch.device,
) -> list[int]:
    """Patch changed EP-local experts into `model` in-place while leaving unchanged experts bit-identical."""
    cfg = model.cfg
    first_moe = cfg.first_k_dense_replace
    n_moe = cfg.num_hidden_layers - first_moe
    changed_layers: list[int] = []

    for mi in range(n_moe):
        l = first_moe + mi
        moe = model.layers[l].mlp
        lc = cands.get(l, {})
        layer_dirty = False
        new_blobs: list[torch.Tensor] = []
        new_rates_loc: list[int] = []
        new_offs_loc: list[int] = [0]

        for le in range(moe.local_experts):
            ge = moe.e_start + le
            ro = int(old_rates[mi, ge])
            rn = int(final_rates[mi, ge])
            if rn != ro:
                cand = lc[le]
                assert int(cand["rate_id"]) == rn
                b_new = cand["blob"].to(device=device, dtype=torch.uint8)
                new_blobs.append(b_new)
                new_rates_loc.append(rn)
                new_offs_loc.append(new_offs_loc[-1] + int(b_new.numel()))
                moe.w13_scales.data[le].copy_(ue4m3_decode_bytes(cand["w13_scales_u8"], torch.float32).to(device))
                moe.w2_scales.data[le].copy_(ue4m3_decode_bytes(cand["w2_scales_u8"], torch.float32).to(device))
                moe.coupled_scales.data[le].copy_(cand["coupled"].to(device=device, dtype=torch.float32))
                layer_dirty = True
            else:
                o0 = moe._expert_offsets_py[le]
                o1 = moe._expert_offsets_py[le + 1]
                b_old = moe.codes_blob[o0:o1].clone()
                new_blobs.append(b_old)
                new_rates_loc.append(ro)
                new_offs_loc.append(new_offs_loc[-1] + int(b_old.numel()))

        if layer_dirty:
            moe.expert_rate.copy_(torch.tensor(new_rates_loc, dtype=torch.uint8, device=device))
            moe.expert_code_offsets.copy_(torch.tensor(new_offs_loc, dtype=torch.int64, device=device))
            moe.codes_blob = torch.cat(new_blobs, dim=0).contiguous()
            moe.sync_host_code_meta()
            changed_layers.append(l)

    return changed_layers


def build_stage2_sensitivity_json(
    expert_S: np.ndarray,
    final_rates: np.ndarray,
    cfg: Kimi31Config,
    block_k: int,
) -> dict[str, Any]:
    """Build exact `stage1_block_sensitivity.json` for `K=4` Stage 2 from post-swap MC-Fisher residual error."""
    blocks = partition_stage2_blocks(cfg.num_hidden_layers, cfg.first_k_dense_replace, block_k)
    first_moe = cfg.first_k_dense_replace
    nmse_map = np.vectorize(lambda r: RATE_ID_TO_NMSE[int(r)], otypes=[np.float64])(final_rates)
    expert_dmg = expert_S * nmse_map  # [L_moe, E]

    block_recs: list[dict[str, Any]] = []
    for bi, (l_st, l_en) in enumerate(blocks):
        dmg = float(expert_dmg[l_st - first_moe : l_en - first_moe + 1].sum())
        block_recs.append(
            {
                "block_idx": bi,
                "layers": [int(l_st), int(l_en)],
                "delta_kl": dmg,
                "mc_fisher_residual_kl": dmg,
            }
        )
    ranked = sorted(block_recs, key=lambda r: r["delta_kl"], reverse=True)
    top4 = [r["block_idx"] for r in ranked[:4]]
    layer_dmg = {
        str(l): float(expert_dmg[l - first_moe].sum())
        for l in range(first_moe, cfg.num_hidden_layers)
    }
    return {
        "method": "unbiased_mc_fisher_y_sim_pt",
        "block_k": int(block_k),
        "top4_sensitivity_blocks": top4,
        "layer_mc_fisher_residual_kl": layer_dmg,
        "blocks": block_recs,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Post-Stage-1 MC-Fisher Sensitivity + Opt B++ (1.1480 bpw) MCKP Swap")
    ap.add_argument("--model-dir", type=str, default="/mnt/nvme/models/Kimi-K3.1-Pro")
    ap.add_argument("--encoded-dir", type=str, default="/mnt/nvme/kimi31_sub2bit/encoded_init")
    ap.add_argument("--init-delta", type=str, default="/mnt/nvme/kimi31_sub2bit/qad_run/stage1/best")
    ap.add_argument("--teacher-dir", type=str, default="/mnt/nvme/kimi31/teacher_shards_wave1")
    ap.add_argument("--sealed-dir", type=str, default="/mnt/nvme/kimi31/sealed_teacher_logits")
    ap.add_argument("--out-dir", type=str, default="/mnt/nvme/kimi31_sub2bit/encoded_swapped")
    ap.add_argument("--sensitivity-out", type=str, default="/mnt/nvme/kimi31_sub2bit/qad_run/stage1/stage1_block_sensitivity.json")
    ap.add_argument("--target-bpw", type=float, default=1.1480, help="Target routed bpw (1.1480 locks Opt B++ pure-VRAM fit)")
    ap.add_argument("--block-k", type=int, default=4)
    ap.add_argument("--mcfisher-seqs", type=int, default=64)
    ap.add_argument("--guard-seqs", type=int, default=16)
    ap.add_argument("--mb-8k", type=int, default=2)
    ap.add_argument("--promote-hysteresis", type=float, default=2.0)
    ap.add_argument("--max-promote-frac", type=float, default=0.08)
    ap.add_argument("--skip-directional-guard", action="store_true")
    ap.add_argument("--settle-steps", type=int, default=3, help="Optional dense+scale settle steps if Gate G1 shock is +0.002..+0.025")
    ap.add_argument("--cpu-offload-ckpt", action="store_true")
    ap.add_argument("--no-grad-checkpoint", action="store_true")
    ap.add_argument("--seed", type=int, default=20261206)
    args = ap.parse_args()

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world_size > 1:
        dist.init_process_group(backend="nccl" if torch.cuda.is_available() else "gloo")
        tp_group = dist.group.WORLD
    else:
        tp_group = None

    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
        torch.cuda.memory._set_allocator_settings("expandable_segments:True")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
    else:
        device = torch.device("cpu")

    t_all = time.perf_counter()
    model_dir = Path(args.model_dir)
    encoded_dir = Path(args.encoded_dir)
    out_dir = Path(args.out_dir)
    sealed_dir = Path(args.sealed_dir) if args.sealed_dir else None

    cfg = Kimi31Config.from_model_dir(model_dir)
    model = Kimi31E8QADModel(
        cfg, tp_group=tp_group, tp_rank=rank, tp_size=world_size, use_sglang_kda_eval=True
    ).to(device)
    model.load_base_non_routed_weights(model_dir, device, absorb_hadamard_on_load=True)
    model.load_encoded_e8_dir(encoded_dir, device)
    if args.init_delta and Path(args.init_delta).is_dir():
        model.load_delta_checkpoint(Path(args.init_delta), device)
        _rank0_print(rank, f"[INIT] Loaded Stage 1 delta from {args.init_delta}")

    shard_stream = SparseTeacherShardStream(args.teacher_dir, domain_balance="50_50", seed=args.seed)

    # Baseline Gate G1 canary on untouched Stage 1 checkpoint
    base_eq11_score = float("inf")
    base_p999 = float("inf")
    ev_base: dict[str, Any] = {}
    if sealed_dir is not None and (sealed_dir / "windows-8192.json").is_file():
        model.eval()
        ev_base = run_sealed_eval_kimi31(
            model, sealed_dir, device=device, tp_rank=rank, tp_size=world_size, tp_group=tp_group,
            full_suite=False, include_2k=True,
        )
        if rank == 0 and ev_base:
            c8 = ev_base["canary_8k"]
            c2 = ev_base.get("canary_2k")
            e8 = float(c8.get("equal_11_domain_kld", c8["mean_kld"]))
            e2 = float(c2.get("equal_11_domain_kld", c2["mean_kld"])) if c2 else e8
            base_eq11_score = 0.6 * e8 + 0.4 * e2
            base_p999 = float(c8["p99_9"])
            _rank0_print(
                rank,
                f"[GATE G1 BASELINE] 8K_unw={c8['mean_kld']:.6f} 8K_eq11={e8:.6f} "
                f"2K_eq11={e2:.6f} p99.9={base_p999:.4f} eq11_score={base_eq11_score:.6f}{_fmt_span_diag(c8)}",
            )

    # Step 1: Current weight norms + unbiased 1-pass MC-Fisher + exact post-S1 layer Hessians
    wn2_full, old_rates = compute_current_expert_wnorm2(model, device, tp_group, world_size)
    old_bpw = _compute_bpw_from_rates(old_rates)
    fisher_full, H_in_by_layer, H_w2_by_layer = capture_mcfisher_and_hessians(
        model,
        shard_stream,
        n_seqs=args.mcfisher_seqs,
        mb_seqs=args.mb_8k,
        device=device,
        tp_rank=rank,
        tp_size=world_size,
        tp_group=tp_group,
        use_checkpoint=not args.no_grad_checkpoint,
        cpu_offload_ckpt=args.cpu_offload_ckpt,
        seed=args.seed,
    )

    # Step 2: Global 82,432-expert convex hysteresis MCKP re-solve at --target-bpw
    expert_S = compute_expert_kl_fisher_weights(fisher_full, wn2_full, old_rates, cfg)
    mckp_res = solve_hysteresis_mckp(
        expert_S,
        old_rates,
        target_bpw=args.target_bpw,
        promote_hysteresis=args.promote_hysteresis,
        max_promote_frac=args.max_promote_frac,
    )
    cand_rates = mckp_res["new_rates"]
    if tp_group is not None and world_size > 1:
        cr_t = torch.from_numpy(cand_rates.copy()).to(device)
        dist.broadcast(cr_t, src=0, group=tp_group)
        cand_rates = cr_t.cpu().numpy()
    _rank0_print(
        rank,
        f"[MCKP] {old_bpw:.4f} -> {mckp_res['achieved_bpw']:.4f} bpw | "
        f"promoted={mckp_res['n_promoted']} demoted={mckp_res['n_demoted']} "
        f"(h={mckp_res['hysteresis_used']:.2f}) | counts={mckp_res['counts']}",
    )

    # Step 3: Exact post-S1 layer H_in/H_w2 LDLQ re-encoding of ONLY changed experts
    cands = reencode_changed_experts_with_ldlq(
        model,
        old_rates,
        cand_rates,
        H_in_by_layer,
        H_w2_by_layer,
        model_dir=model_dir,
        device=device,
        tp_rank=rank,
    )
    del H_in_by_layer, H_w2_by_layer

    # Step 4: 1st-Order KL Directional Guard <G_KL, W_new - W_old> < 0 on promotions
    if args.skip_directional_guard or args.guard_seqs <= 0:
        final_rates = cand_rates
        guard_stats = {"skipped": True, "achieved_bpw_after_guard": round(_compute_bpw_from_rates(final_rates), 6)}
    else:
        final_rates, guard_stats = run_directional_kl_guard(
            model,
            shard_stream,
            cands,
            old_rates,
            cand_rates,
            expert_S,
            n_seqs=args.guard_seqs,
            mb_seqs=args.mb_8k,
            target_bpw=args.target_bpw,
            device=device,
            tp_rank=rank,
            tp_size=world_size,
            tp_group=tp_group,
            use_checkpoint=not args.no_grad_checkpoint,
            cpu_offload_ckpt=args.cpu_offload_ckpt,
        )
        if tp_group is not None and world_size > 1:
            fr_t = torch.from_numpy(final_rates.copy()).to(device)
            dist.broadcast(fr_t, src=0, group=tp_group)
            final_rates = fr_t.cpu().numpy()
        _rank0_print(rank, f"[DIR-GUARD RESULT] {guard_stats}")

    # Step 5: Patch changed experts into model & write MC-Fisher Stage 2 sensitivity JSON
    apply_swapped_experts_to_model(model, old_rates, final_rates, cands, device)
    del cands
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Global changed layer set (identical on ALL 8 ranks so collective save_contract_c_layer never deadlocks!)
    first_moe = cfg.first_k_dense_replace
    n_moe = cfg.num_hidden_layers - first_moe
    changed_layers = [first_moe + mi for mi in range(n_moe) if bool((final_rates[mi] != old_rates[mi]).any())]

    sens_payload = build_stage2_sensitivity_json(expert_S, final_rates, cfg, args.block_k)
    if rank == 0:
        sp = Path(args.sensitivity_out)
        sp.parent.mkdir(parents=True, exist_ok=True)
        tmp_sp = sp.with_suffix(".json.tmp")
        tmp_sp.write_text(json.dumps(sens_payload, indent=2) + "\n")
        os.chmod(tmp_sp, 0o644)
        os.replace(tmp_sp, sp)
        _rank0_print(rank, f"[SENSITIVITY] Wrote exact MC-Fisher K={args.block_k} sensitivity to {sp} (top4={sens_payload['top4_sensitivity_blocks']})")

    # Atomically materialize encoded_swapped/ (hard-linking unchanged layers, saving changed layers!)
    if rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)
        for extra_name in ("rotated_latent_projections.safetensors", "encoded_manifest.json"):
            esrc = encoded_dir / extra_name
            edst = out_dir / extra_name
            if esrc.is_file() and not edst.exists():
                try:
                    os.link(esrc, edst)
                except OSError:
                    shutil.copy2(esrc, edst)
        np.save(str(out_dir / "rate_map_92x896.npy"), final_rates)
    if tp_group is not None and world_size > 1:
        dist.barrier(group=tp_group)

    changed_set = set(changed_layers)
    for l in range(cfg.first_k_dense_replace, cfg.num_hidden_layers):
        dst = out_dir / f"layer-{l:03d}.safetensors"
        if l in changed_set:
            model.layers[l].mlp.save_contract_c_layer(dst, stage_tag="post_s1_mcfisher_swap", dense_regime="opt_b_pp")
        elif rank == 0:
            src = encoded_dir / f"layer-{l:03d}.safetensors"
            if dst.exists():
                dst.unlink()
            try:
                os.link(src, dst)
            except OSError:
                shutil.copy2(src, dst)
    if tp_group is not None and world_size > 1:
        dist.barrier(group=tp_group)

    # Save updated post-swap scales delta (so Stage 2 starts with exact swapped expert scales + Stage 1 dense weights!)
    model.save_delta_checkpoint(
        out_dir / "swapped_delta",
        meta={"stage": "post_s1_mcfisher_swap", "target_bpw": args.target_bpw, "achieved_bpw": _compute_bpw_from_rates(final_rates)},
    )

    # Gate G1 Canary Check (+ optional 3-step dense+scale settle if moderate transient shock!)
    ev_after: dict[str, Any] = {}
    verdict = "NO_SEALED_EVAL"
    after_eq11_score = float("inf")
    after_p999 = float("inf")
    if sealed_dir is not None and (sealed_dir / "windows-8192.json").is_file():
        model.eval()
        ev_after = run_sealed_eval_kimi31(
            model, sealed_dir, device=device, tp_rank=rank, tp_size=world_size, tp_group=tp_group,
            full_suite=False, include_2k=True,
        )
        if rank == 0 and ev_after:
            c8 = ev_after["canary_8k"]
            c2 = ev_after.get("canary_2k")
            e8 = float(c8.get("equal_11_domain_kld", c8["mean_kld"]))
            e2 = float(c2.get("equal_11_domain_kld", c2["mean_kld"])) if c2 else e8
            after_eq11_score = 0.6 * e8 + 0.4 * e2
            after_p999 = float(c8["p99_9"])
            delta_s = after_eq11_score - base_eq11_score
            if delta_s <= 0.002 and after_p999 <= base_p999 * 1.01:
                verdict = "PASS_DIRECT"
            elif delta_s <= 0.025 and args.settle_steps > 0:
                verdict = "NEED_SETTLE"
            else:
                verdict = "SHOCK_FAIL_ROLLBACK"
            _rank0_print(
                rank,
                f"[GATE G1 SWAP CANARY] 8K_unw={c8['mean_kld']:.6f} 8K_eq11={e8:.6f} 2K_eq11={e2:.6f} "
                f"p99.9={after_p999:.4f} eq11_score={after_eq11_score:.6f} (delta={delta_s:+.6f}){_fmt_span_diag(c8)} -> {verdict}",
            )

        if tp_group is not None and world_size > 1:
            need_settle_t = torch.tensor([1 if verdict == "NEED_SETTLE" else 0], dtype=torch.int32, device=device)
            dist.broadcast(need_settle_t, src=0, group=tp_group)
            need_settle = bool(need_settle_t.item())
        else:
            need_settle = verdict == "NEED_SETTLE"

        if need_settle and args.settle_steps > 0:
            _rank0_print(rank, f"[GATE G1 SETTLE] Running {args.settle_steps}-step dense+scale settle...")
            run_global_qad_stage(
                model,
                shard_stream,
                stage_name="G1_SETTLE",
                out_dir=out_dir / "settle_run",
                sealed_dir=sealed_dir,
                device=device,
                tp_rank=rank,
                tp_size=world_size,
                tp_group=tp_group,
                max_steps=args.settle_steps,
                warmup_steps=1,
                router_freeze_steps=args.settle_steps,
                global_tokens=262144,
                mb_seqs_8k=args.mb_8k,
                mb_seqs_4k=args.mb_8k * 2,
                latent_scale_lr=6.0e-6,
                ue4m3_scale_lr=1.5e-3,
                coupled_scale_lr=3.0e-5,
                attn_lr=3.0e-6,
                router_lr=0.0,
                dsa_lr=2.0e-6,
                attn_res_norm_lr=1.5e-6,
                kda_decay_lr=5.0e-7,
                min_lr_ratio=0.2,
                lambda_idx=0.02,
                lambda_router=0.0,
                router_aux_tau=0.25,
                grad_clip=0.5,
                save_every_steps=args.settle_steps,
                eval_every_steps=args.settle_steps,
                mxfp4_dense_start_step=-1,
                use_checkpoint=not args.no_grad_checkpoint,
                cpu_offload_ckpt=args.cpu_offload_ckpt,
                use_8bit_adam=True,
                skip_step0_eval=True,
                init_best_score=after_eq11_score,
            )
            model.eval()
            ev_settle = run_sealed_eval_kimi31(
                model, sealed_dir, device=device, tp_rank=rank, tp_size=world_size, tp_group=tp_group,
                full_suite=False, include_2k=True,
            )
            if rank == 0 and ev_settle:
                c8 = ev_settle["canary_8k"]
                c2 = ev_settle.get("canary_2k")
                e8 = float(c8.get("equal_11_domain_kld", c8["mean_kld"]))
                e2 = float(c2.get("equal_11_domain_kld", c2["mean_kld"])) if c2 else e8
                s_score = 0.6 * e8 + 0.4 * e2
                s_p999 = float(c8["p99_9"])
                verdict = "PASS_SETTLED" if (s_score <= base_eq11_score and s_p999 <= base_p999 * 1.01) else "SETTLE_FAIL_ROLLBACK"
                ev_after = ev_settle
                after_eq11_score = s_score
                after_p999 = s_p999
                _rank0_print(
                    rank,
                    f"[GATE G1 POST-SETTLE] eq11_score={s_score:.6f} (vs base {base_eq11_score:.6f}) "
                    f"p99.9={s_p999:.4f} -> {verdict}",
                )
            model.save_delta_checkpoint(
                out_dir / "swapped_delta",
                meta={"stage": "post_s1_mcfisher_swap_settled", "verdict": verdict, "achieved_bpw": _compute_bpw_from_rates(final_rates)},
            )

    if rank == 0:
        report = {
            "target_bpw": float(args.target_bpw),
            "old_bpw": round(old_bpw, 6),
            "final_bpw": round(_compute_bpw_from_rates(final_rates), 6),
            "n_changed_layers": len(changed_layers),
            "mckp": {k: v for k, v in mckp_res.items() if k != "new_rates"},
            "directional_guard": guard_stats,
            "verdict": verdict,
            "base_eq11_score": base_eq11_score,
            "after_eq11_score": after_eq11_score,
            "base_p999": base_p999,
            "after_p999": after_p999,
            "eval_base": ev_base,
            "eval_after": ev_after,
            "elapsed_sec": round(time.perf_counter() - t_all, 1),
        }
        rp = out_dir / "mcfisher_swap_report.json"
        rp.write_text(json.dumps(report, indent=2) + "\n")
        os.chmod(rp, 0o644)
        _rank0_print(rank, f"[DONE] MC-Fisher swap complete in {(time.perf_counter()-t_all)/60:.1f} min -> {rp}")

    shard_stream.close()
    if world_size > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
