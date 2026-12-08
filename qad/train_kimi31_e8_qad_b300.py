#!/usr/bin/env python3
"""8x B300 Hybrid QAD Engine for Zero-Pruning 1.1950 bpw E8 Kimi-K3.1-Pro (Option c).

Implements the full three-stage preemption-safe QAD campaign from
`kimi31_sub2bit_training_systems_plan.md` + Contract A-Final / Contract C:

  Stage 1 (`--stage stage1`): Global 93-Layer Non-Lattice Warm Alignment (~15M tok, 58 steps)
    - Co-trains all 54.585B dense/latent/shared/KDA/MLA/router weights + all 21.271B UE4M3 g=128
      scales + all 82,432 coupled 5-scales (E8 codes frozen).
    - Router warmup freeze (first 10 steps), then 0.1x LR with router_kl (lambda=0.02);
      24-layer DSA idx_aux (lambda=0.02); FP32 stability guards on AttnRes, KDA A_log/dt_bias,
      routers, and norms.
    - Exports `stage1_block_sensitivity.json` ranking all 16 half-AttnRes (K=6) blocks for Stage 2.

  Stage 2 (`--stage stage2`): Bottom-Up K=6 Half-AttnRes Block-Wise ParetoQ E8 Lattice-STE (32M-48M tok)
    - Partitions L1..L92 into 16 half-AttnRes blocks (L1..6, L7..12, ..., L85..90, L91..92).
    - Host-RAM Prefix Caching: caches (prefix, prev_delta, committed_blocks) at l_start in CPU RAM
      (<= 392 GiB out of 2.6 TiB RAM), cutting Stage 2 compute ~45% with exact L92->l_start gradients.
    - Differentiable bounded-Voronoi E8 {8b, 10b-Shell, 12b-Shfl} Lattice-STE + EMA code-locking
      hysteresis over final 25% of block steps + BF16-SR 8-bit AdamW.
    - Strict per-block 16x8K sealed-canary commit/rollback gate (commits ONLY on strict 8K_w
      improvement without >1% p99.9 tail regression!).

  Stage 3 (`--stage stage3`): Global Ultra-Low-LR Cooldown + Final 10M-Tok MXFP4-CSF Dense QAT STE (20M tok)
    - Balanced 50/50 curriculum, cosine 6e-6 -> 1e-7 across 76 steps (E8 codes permanently locked).
    - Enables MXFP4-CSF dense QAT STE on attention + shared_experts + L0 MLP for steps 38..76
      (strictly keeping routed_expert_{down,up}_proj, kv_b_proj, routers, DSA indexers, norms,
      AttnRes, KDA A_log/dt_bias, embed, lm_head BF16/FP32).
    - Optional automatic full 128x8K + 512x2K IEEE-754 FP64 sealed evaluation at end!
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Optional

import torch
import torch.distributed as dist
import torch.nn as nn

from eval_kimi31_fp64_b300 import run_sealed_eval_kimi31
from kimi31_e8_modules import (
    Blockwise8BitAdamW,
    Kimi31Config,
    Kimi31E8QADModel,
    PinnedCPUGradOffload,
    compute_xtml_assistant_token_weights,
    vocab_parallel_sparse_kl,
)


# ---------------------------------------------------------------------------
# Teacher Shard Dataset Loader (Exact Contract B: 80% 8K / 20% 4K, 50/50 Balance)
# ---------------------------------------------------------------------------


class SparseTeacherShardStream:
    """Async-prefetched stream of `--mode qad_sparse` teacher shards with 50/50 domain balance.

    Supports one or multiple comma-separated teacher shard directories (e.g., Wave 2_nv + Wave 3_nv for
    the 100M-token Bigger Stage 2 curriculum) with deterministic shuffling and exact checkpointable cursor state.
    """

    def __init__(
        self,
        teacher_dirs: Path | list[Path],
        *,
        domain_balance: str = "50_50",
        long_ratio_80pct: bool = True,
        seed: int = 20261205,
    ):
        if isinstance(teacher_dirs, (str, Path)):
            dirs = [Path(p.strip()) for p in str(teacher_dirs).split(",") if p.strip()]
        else:
            dirs = [Path(p) for p in teacher_dirs]
        self.teacher_dirs = dirs
        self.teacher_dir = dirs[0]
        self.domain_balance = domain_balance
        self.long_ratio_80pct = long_ratio_80pct

        all_long: list[Path] = []
        all_short: list[Path] = []
        dom_by_path: dict[Path, str] = {}
        for tdir in dirs:
            all_long.extend(sorted(tdir.glob("long_*.pt")))
            all_short.extend(sorted(tdir.glob("short_*.pt")))
            manifest_p = tdir / "manifest.json"
            if manifest_p.is_file():
                m = json.loads(manifest_p.read_text())
                entries = m.get("shards") or m.get("files") or (m if isinstance(m, list) else [])
                for rec in entries:
                    if isinstance(rec, dict) and "file" in rec:
                        dom_by_path[tdir / rec["file"]] = rec.get("domain_group", "anchor")

        if not all_long and not all_short:
            raise FileNotFoundError(f"No long_*.pt or short_*.pt teacher shards found in {dirs}")

        def _split_groups(paths: list[Path]) -> tuple[list[Path], list[Path]]:
            if domain_balance != "50_50" or not dom_by_path:
                return paths, paths
            ag_swe = [p for p in paths if dom_by_path.get(p, "anchor") in ("agentic", "swe")]
            anchor = [p for p in paths if dom_by_path.get(p, "anchor") not in ("agentic", "swe")]
            if not ag_swe or not anchor:
                return paths, paths
            return ag_swe, anchor

        self.long_hi, self.long_lo = _split_groups(all_long if all_long else all_short)
        self.short_hi, self.short_lo = _split_groups(all_short if all_short else all_long)
        import random

        rng = random.Random(seed)
        self.long_hi = list(self.long_hi)
        self.long_lo = list(self.long_lo)
        self.short_hi = list(self.short_hi)
        self.short_lo = list(self.short_lo)
        rng.shuffle(self.long_hi)
        rng.shuffle(self.long_lo)
        rng.shuffle(self.short_hi)
        rng.shuffle(self.short_lo)
        self._ptr_l_hi = 0
        self._ptr_l_lo = 0
        self._ptr_s_hi = 0
        self._ptr_s_lo = 0
        self._draw_idx = 0
        self._rng_seed = seed
        self._pool = ThreadPoolExecutor(max_workers=2)

    def state_dict(self) -> dict[str, int]:
        return {
            "ptr_l_hi": self._ptr_l_hi,
            "ptr_l_lo": self._ptr_l_lo,
            "ptr_s_hi": self._ptr_s_hi,
            "ptr_s_lo": self._ptr_s_lo,
            "draw_idx": self._draw_idx,
        }

    def load_state_dict(self, st: dict[str, int]) -> None:
        self._ptr_l_hi = int(st.get("ptr_l_hi", 0))
        self._ptr_l_lo = int(st.get("ptr_l_lo", 0))
        self._ptr_s_hi = int(st.get("ptr_s_hi", 0))
        self._ptr_s_lo = int(st.get("ptr_s_lo", 0))
        self._draw_idx = int(st.get("draw_idx", 0))

    def next_paths(self, n_seqs: int, is_long: bool) -> list[Path]:
        paths: list[Path] = []
        hi_list = self.long_hi if is_long else self.short_hi
        lo_list = self.long_lo if is_long else self.short_lo
        for _ in range(n_seqs):
            use_hi = (self._draw_idx % 2 == 0)
            self._draw_idx += 1
            if use_hi:
                if is_long:
                    p = hi_list[self._ptr_l_hi % len(hi_list)]
                    self._ptr_l_hi += 1
                else:
                    p = hi_list[self._ptr_s_hi % len(hi_list)]
                    self._ptr_s_hi += 1
            else:
                if is_long:
                    p = lo_list[self._ptr_l_lo % len(lo_list)]
                    self._ptr_l_lo += 1
                else:
                    p = lo_list[self._ptr_s_lo % len(lo_list)]
                    self._ptr_s_lo += 1
            paths.append(p)
        return paths

    @staticmethod
    def _load_batch_cpu(paths: list[Path]) -> dict[str, Any]:
        samples = [torch.load(p, map_location="cpu", weights_only=True) for p in paths]
        out: dict[str, Any] = {
            "input_ids": torch.stack([s["input_ids"] for s in samples], dim=0),
            "topk_ids": torch.stack([s["topk_ids"] for s in samples], dim=0),
            "topk_probs": torch.stack([s["topk_probs"] for s in samples], dim=0),
            "tail_mass": torch.stack([s["tail_mass"] for s in samples], dim=0),
        }
        if "idx_topk_ids" in samples[0]:
            out["idx_topk_ids"] = torch.stack([s["idx_topk_ids"] for s in samples], dim=0)
            out["idx_topk_probs"] = torch.stack([s["idx_topk_probs"] for s in samples], dim=0)
            out["idx_stride"] = int(samples[0].get("idx_stride", 4))
        if "router_topk_ids" in samples[0]:
            out["router_topk_ids"] = torch.stack([s["router_topk_ids"] for s in samples], dim=0)
            out["router_topk_biased_scores"] = torch.stack(
                [s["router_topk_biased_scores"] for s in samples], dim=0
            )
            out["router_stride"] = int(samples[0].get("router_stride", 8))
        return out

    def submit_load(self, paths: list[Path]):
        return self._pool.submit(self._load_batch_cpu, paths)

    def close(self) -> None:
        self._pool.shutdown(wait=True)


# ---------------------------------------------------------------------------
# Parameter Grouping, Cosine LR Schedule, & TP-Exact Global Grad Norm Clipping
# ---------------------------------------------------------------------------


def build_global_param_groups(
    model: Kimi31E8QADModel,
    *,
    latent_scale_lr: float,
    attn_lr: float,
    router_lr: float,
    dsa_lr: float,
    attn_res_norm_lr: float,
    kda_decay_lr: float,
    ue4m3_scale_lr: Optional[float] = None,
    coupled_scale_lr: Optional[float] = None,
) -> tuple[list[dict[str, Any]], list[nn.Parameter], list[nn.Parameter]]:
    """Build Stages 1 & 3 parameter groups with exact sharded vs replicated classification.

    Returns:
        (param_groups, sharded_params, replicated_params)
    """
    latent_shared_scale: list[nn.Parameter] = []
    ue4m3_scale_params: list[nn.Parameter] = []
    coupled_scale_params: list[nn.Parameter] = []
    up_proj_groups: list[dict[str, Any]] = []
    attn_proj: list[nn.Parameter] = []
    router_params: list[nn.Parameter] = []
    dsa_idx_params: list[nn.Parameter] = []
    attn_res_norm: list[nn.Parameter] = []
    kda_decay: list[nn.Parameter] = []
    eff_ue4m3_lr = float(ue4m3_scale_lr) if ue4m3_scale_lr is not None else float(latent_scale_lr)
    eff_coupled_lr = float(coupled_scale_lr) if coupled_scale_lr is not None else float(latent_scale_lr)

    sharded: list[nn.Parameter] = []
    replicated: list[nn.Parameter] = []

    # Top-level replicated FP32 norms / output_attn_res
    for p in (model.norm, model.output_attn_res.res_norm, model.output_attn_res.res_proj):
        p.requires_grad = True
        attn_res_norm.append(p)
        replicated.append(p)

    for layer in model.layers:
        for p in (
            layer.input_layernorm,
            layer.post_attention_layernorm,
            layer.attn_res.res_norm,
            layer.attn_res.res_proj,
            layer.mlp_res.res_norm,
            layer.mlp_res.res_proj,
        ):
            p.requires_grad = True
            attn_res_norm.append(p)
            replicated.append(p)

        sa = layer.self_attn
        if not layer.is_dsa:
            for p in (sa.q_proj, sa.k_proj, sa.v_proj, sa.f_b_proj, sa.b_proj, sa.g_proj, sa.o_proj, sa.q_conv1d, sa.k_conv1d, sa.v_conv1d):
                p.requires_grad = True
                attn_proj.append(p)
                sharded.append(p)
            sa.f_a_proj.requires_grad = True
            attn_proj.append(sa.f_a_proj)
            replicated.append(sa.f_a_proj)
            sa.o_norm.requires_grad = True
            attn_res_norm.append(sa.o_norm)
            replicated.append(sa.o_norm)
            for p in (sa.A_log, sa.dt_bias):
                p.requires_grad = True
                kda_decay.append(p)
                sharded.append(p)
        else:
            for p in (sa.q_a_proj, sa.kv_a_proj_with_mqa):
                p.requires_grad = True
                attn_proj.append(p)
                replicated.append(p)
            for p in (sa.q_a_layernorm, sa.kv_a_layernorm):
                p.requires_grad = True
                attn_res_norm.append(p)
                replicated.append(p)
            for p in (sa.q_b_proj, sa.kv_b_proj, sa.g_proj, sa.o_proj):
                p.requires_grad = True
                attn_proj.append(p)
                sharded.append(p)
            for p in (sa.idx_wq_b, sa.idx_wk, sa.idx_weights_proj, sa.idx_k_norm_weight, sa.idx_k_norm_bias):
                p.requires_grad = True
                dsa_idx_params.append(p)
                replicated.append(p)

        if not layer.is_moe:
            for p in (layer.mlp.gate_proj, layer.mlp.up_proj, layer.mlp.down_proj):
                p.requires_grad = True
                latent_shared_scale.append(p)
                sharded.append(p)
        else:
            moe = layer.mlp
            for p in (moe.gate_weight, moe.gate_bias):
                p.requires_grad = True
                router_params.append(p)
                replicated.append(p)
            moe.routed_expert_down_proj.requires_grad = True
            latent_shared_scale.append(moe.routed_expert_down_proj)
            replicated.append(moe.routed_expert_down_proj)
            # Gamma-absorbed routed_expert_up_proj spans 3 orders of magnitude across layers
            # (|w|_mean down to 6e-5 at L36..L51 with 1e7 grad norms): scale per-layer LR to w_rms
            # and keep in an independent clip bucket so it never explodes or crushes other grads!
            moe.routed_expert_up_proj.requires_grad = True
            w_rms = float(moe.routed_expert_up_proj.data.detach().float().square().mean().sqrt().item())
            up_lr_l = min(latent_scale_lr, (latent_scale_lr / 0.04) * max(w_rms, 1e-6))
            up_proj_groups.append(
                {
                    "name": f"routed_up_L{layer.layer_idx}",
                    "params": [moe.routed_expert_up_proj],
                    "lr": up_lr_l,
                    "stochastic_rounding_bf16": False,
                }
            )
            replicated.append(moe.routed_expert_up_proj)
            # Keep routed_expert_norm frozen at ones when gamma+H_128 is absorbed into up_proj!
            moe.routed_expert_norm.requires_grad = not moe.hadamard_absorbed
            if moe.routed_expert_norm.requires_grad:
                attn_res_norm.append(moe.routed_expert_norm)
                replicated.append(moe.routed_expert_norm)
            for p in (moe.shared_experts.gate_proj, moe.shared_experts.up_proj, moe.shared_experts.down_proj):
                p.requires_grad = True
                latent_shared_scale.append(p)
                sharded.append(p)
            for p in (moe.w13_scales, moe.w2_scales):
                p.requires_grad = True
                ue4m3_scale_params.append(p)
                sharded.append(p)
            moe.coupled_scales.requires_grad = True
            coupled_scale_params.append(moe.coupled_scales)
            sharded.append(moe.coupled_scales)

    groups = [
        {
            "name": "latent_shared_scales",
            "params": latent_shared_scale,
            "lr": latent_scale_lr,
            "stochastic_rounding_bf16": False,
        },
        {
            "name": "ue4m3_scales",
            "params": ue4m3_scale_params,
            "lr": eff_ue4m3_lr,
            "stochastic_rounding_bf16": False,
        },
        {
            "name": "coupled_scales",
            "params": coupled_scale_params,
            "lr": eff_coupled_lr,
            "stochastic_rounding_bf16": False,
        },
        *up_proj_groups,
        {
            "name": "attn_proj",
            "params": attn_proj,
            "lr": attn_lr,
            "stochastic_rounding_bf16": False,
        },
        {"name": "router", "params": router_params, "lr": router_lr},
        {
            "name": "dsa_indexer",
            "params": dsa_idx_params,
            "lr": dsa_lr,
            "stochastic_rounding_bf16": False,
        },
        {"name": "attn_res_norms", "params": attn_res_norm, "lr": attn_res_norm_lr},
        {"name": "kda_decay", "params": kda_decay, "lr": kda_decay_lr},
    ]
    groups = [g for g in groups if g["params"]]
    return groups, sharded, replicated


def cosine_lr_multiplier(step: int, total_steps: int, warmup_steps: int, min_ratio: float) -> float:
    if step < warmup_steps:
        return float(step + 1) / float(max(warmup_steps, 1))
    progress = float(step - warmup_steps) / float(max(total_steps - warmup_steps, 1))
    progress = min(max(progress, 0.0), 1.0)
    return min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * progress))


def read_host_mem_gib() -> tuple[float, float]:
    """Read `(MemTotal_GiB, MemAvailable_GiB)` from `/proc/meminfo` (returns `(inf, inf)` on non-Linux)."""
    mem_total_kb = 0.0
    mem_avail_kb = 0.0
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemTotal:"):
                    mem_total_kb = float(line.split()[1])
                elif line.startswith("MemAvailable:"):
                    mem_avail_kb = float(line.split()[1])
                if mem_total_kb > 0.0 and mem_avail_kb > 0.0:
                    break
    except OSError:
        return float("inf"), float("inf")
    if mem_total_kb <= 0.0:
        return float("inf"), float("inf")
    return mem_total_kb / (1024.0 * 1024.0), mem_avail_kb / (1024.0 * 1024.0)


def guard_host_mem_available(
    min_free_gib: float,
    *,
    expected_alloc_gib: float = 0.0,
    tag: str = "",
    tp_group=None,
    tp_size: int = 1,
    device: Optional[torch.device] = None,
) -> float:
    """Hard pre-step Host RAM guard synchronized across all TP ranks to prevent kernel OOM lockup.

    Returns the minimum `MemAvailable` (GiB) across ranks, or raises `MemoryError` cleanly BEFORE
    a large allocation (e.g., `opt_b.step()`) can push Linux `MemAvailable` below `min_free_gib`.
    """
    mem_total_gib, mem_avail_gib = read_host_mem_gib()
    if tp_group is not None and tp_size > 1 and device is not None:
        t = torch.tensor([mem_avail_gib], dtype=torch.float64, device=device)
        dist.all_reduce(t, op=dist.ReduceOp.MIN, group=tp_group)
        mem_avail_gib = float(t.item())
    if min_free_gib <= 0.0 or not math.isfinite(mem_total_gib):
        return mem_avail_gib
    # Strictly enforce configured floor on big servers (>=512 GiB); scale proportionally for small dev workstations unless forced
    eff_floor = float(min_free_gib) if (mem_total_gib >= 512.0 or min_free_gib >= 1e5) else min(float(min_free_gib), 0.10 * mem_total_gib)
    projected_after = mem_avail_gib - max(float(expected_alloc_gib), 0.0)
    if projected_after < eff_floor:
        raise MemoryError(
            f"[HOST-RAM-GUARD] {tag}: MemAvailable={mem_avail_gib:.1f} GiB, "
            f"expected_alloc={expected_alloc_gib:.1f} GiB -> projected={projected_after:.1f} GiB "
            f"< floor={eff_floor:.1f} GiB (total={mem_total_gib:.1f} GiB). "
            f"Aborting cleanly BEFORE allocation to prevent kernel lockup!"
        )
    return mem_avail_gib


def _grad_sq_norm_chunked(
    g: torch.Tensor,
    device: torch.device,
    chunk_elems: int = 64 * 1024 * 1024,
) -> torch.Tensor:
    """Compute exact FP32 squared L2 norm of a GPU or CPU grad tensor with <= 0.5 GiB peak HBM."""
    g_flat = g.detach().reshape(-1)
    n = int(g_flat.numel())
    if n <= chunk_elems and g_flat.device == device:
        return g_flat.float().square().sum()
    acc = torch.zeros((), dtype=torch.float32, device=device)
    on_cpu = not g_flat.is_cuda and device.type == "cuda"
    nb = bool(g_flat.is_pinned()) if on_cpu else False
    for s0 in range(0, n, chunk_elems):
        s1 = min(s0 + chunk_elems, n)
        sl = g_flat[s0:s1]
        gf = sl.to(device, non_blocking=nb).float() if on_cpu else sl.float()
        acc.add_(gf.square().sum())
        del gf
    return acc


def tp_clip_grad_norm(
    sharded_params: list[nn.Parameter],
    replicated_params: list[nn.Parameter],
    max_norm: float,
    tp_group,
    tp_size: int,
    device: torch.device,
) -> float:
    sq_sh = torch.zeros((), dtype=torch.float32, device=device)
    for p in sharded_params:
        if p.grad is not None:
            sq_sh.add_(_grad_sq_norm_chunked(p.grad, device))
        elif getattr(p, "_cpu_grad_valid", False) and getattr(p, "_cpu_grad_buf", None) is not None:
            sc = float(getattr(p, "_cpu_grad_scale", 1.0))
            sq_sh.add_(_grad_sq_norm_chunked(p._cpu_grad_buf, device) * (sc * sc))  # type: ignore[attr-defined]
    sq_rep = torch.zeros((), dtype=torch.float32, device=device)
    for p in replicated_params:
        if p.grad is not None:
            sq_rep.add_(_grad_sq_norm_chunked(p.grad, device))
        elif getattr(p, "_cpu_grad_valid", False) and getattr(p, "_cpu_grad_buf", None) is not None:
            sc = float(getattr(p, "_cpu_grad_scale", 1.0))
            sq_rep.add_(_grad_sq_norm_chunked(p._cpu_grad_buf, device) * (sc * sc))  # type: ignore[attr-defined]
    gn_sq = sq_sh + sq_rep / float(max(tp_size, 1))
    if tp_group is not None and tp_size > 1:
        dist.all_reduce(gn_sq, op=dist.ReduceOp.SUM, group=tp_group)
    grad_norm = float(gn_sq.sqrt().item())
    if grad_norm > max_norm:
        coef = max_norm / (grad_norm + 1e-6)
        for p in sharded_params:
            if p.grad is not None:
                p.grad.mul_(coef)
            elif getattr(p, "_cpu_grad_valid", False) and getattr(p, "_cpu_grad_buf", None) is not None:
                p._cpu_grad_scale = float(getattr(p, "_cpu_grad_scale", 1.0)) * coef  # type: ignore[attr-defined]
        for p in replicated_params:
            if p.grad is not None:
                p.grad.mul_(coef)
            elif getattr(p, "_cpu_grad_valid", False) and getattr(p, "_cpu_grad_buf", None) is not None:
                p._cpu_grad_scale = float(getattr(p, "_cpu_grad_scale", 1.0)) * coef  # type: ignore[attr-defined]
    return grad_norm


def sync_replicated_params(replicated_params: list[nn.Parameter], tp_group, tp_size: int) -> None:
    if tp_group is None or tp_size <= 1:
        return
    for p in replicated_params:
        dist.broadcast(p.data, src=0, group=tp_group)


def partition_stage2_blocks(num_layers: int, first_moe: int = 1, block_k: int = 6) -> list[tuple[int, int]]:
    """Partition L1..L92 into K=6 half-AttnRes blocks: (1,6), (7,12), ..., (85,90), (91,92)."""
    blocks: list[tuple[int, int]] = []
    l = first_moe
    while l < num_layers:
        end = min(l + block_k - 1, num_layers - 1)
        blocks.append((l, end))
        l = end + 1
    return blocks


def _fmt_span_diag(c8: dict[str, Any]) -> str:
    """Format strictly additive XTML assistant-span vs prompt-span FP64 KLD diagnostic suffix."""
    if "asst_kld" not in c8:
        return ""
    ak = float(c8.get("asst_kld", float("nan")))
    pk = float(c8.get("prompt_kld", float("nan")))
    ag_a = float(c8.get("agentic_asst_kld", float("nan")))
    ag_p = float(c8.get("agentic_prompt_kld", float("nan")))
    sw_a = float(c8.get("swe_asst_kld", float("nan")))
    sw_p = float(c8.get("swe_prompt_kld", float("nan")))
    return f" | spans[asst={ak:.4f} prm={pk:.4f} | ag={ag_a:.4f}/{ag_p:.4f} swe={sw_a:.4f}/{sw_p:.4f}]"


# ---------------------------------------------------------------------------
# Stage 1 & Stage 3 Global QAD Runner
# ---------------------------------------------------------------------------


def run_global_qad_stage(
    model: Kimi31E8QADModel,
    shard_stream: SparseTeacherShardStream,
    *,
    stage_name: str,
    out_dir: Path,
    sealed_dir: Optional[Path],
    device: torch.device,
    tp_rank: int,
    tp_size: int,
    tp_group,
    max_steps: int,
    warmup_steps: int,
    router_freeze_steps: int,
    global_tokens: int,
    mb_seqs_8k: int,
    mb_seqs_4k: int,
    latent_scale_lr: float,
    attn_lr: float,
    router_lr: float,
    dsa_lr: float,
    attn_res_norm_lr: float,
    kda_decay_lr: float,
    ue4m3_scale_lr: Optional[float] = None,
    coupled_scale_lr: Optional[float] = None,
    min_lr_ratio: float,
    lambda_idx: float,
    lambda_router: float,
    router_aux_tau: float,
    grad_clip: float,
    save_every_steps: int,
    eval_every_steps: int,
    mxfp4_dense_start_step: int = -1,
    use_checkpoint: bool = True,
    cpu_offload_ckpt: bool = False,
    use_8bit_adam: bool = True,
    eval_max_items: int = 0,
    skip_step0_eval: bool = False,
    init_best_score: float = float("inf"),
) -> dict[str, Any]:
    """Run Stage 1 (warm alignment) or Stage 3 (cooldown + optional MXFP4-CSF dense QAT STE)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    groups, sharded, replicated = build_global_param_groups(
        model,
        latent_scale_lr=latent_scale_lr,
        attn_lr=attn_lr,
        router_lr=router_lr,
        dsa_lr=dsa_lr,
        attn_res_norm_lr=attn_res_norm_lr,
        kda_decay_lr=kda_decay_lr,
        ue4m3_scale_lr=ue4m3_scale_lr,
        coupled_scale_lr=coupled_scale_lr,
    )
    opt = Blockwise8BitAdamW(groups, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.0, use_8bit_moments=use_8bit_adam)
    history: list[dict[str, Any]] = []
    history_p = out_dir / "qad_history.json"
    best_score = float(init_best_score)
    seen_tokens = 0
    t_stage0 = time.perf_counter()

    # Optional resume from latest READY step checkpoint inside out_dir
    start_step = 0
    existing = sorted(out_dir.glob("step_*"))
    for cand in reversed(existing):
        if (cand / "READY").is_file():
            rmeta = model.load_delta_checkpoint(cand, device)
            start_step = int(rmeta.get("step", 0))
            seen_tokens = int(rmeta.get("seen_tokens", 0))
            best_score = float(rmeta.get("best_score", best_score))
            if "stream_state" in rmeta:
                shard_stream.load_state_dict(rmeta["stream_state"])
            if tp_rank == 0:
                print(f"[{stage_name}] Resumed from {cand} at step={start_step} (tok={seen_tokens/1e6:.2f}M)", flush=True)
            break

    # Step 0 baseline canary if starting fresh and sealed_dir is present
    if not skip_step0_eval and start_step == 0 and sealed_dir is not None and (sealed_dir / "windows-8192.json").is_file():
        model.eval()
        ev0 = run_sealed_eval_kimi31(
            model, sealed_dir, device=device, tp_rank=tp_rank, tp_size=tp_size, tp_group=tp_group,
            full_suite=False, include_2k=True, max_items_override=eval_max_items,
        )
        if tp_rank == 0 and ev0:
            c8 = ev0["canary_8k"]
            c2 = ev0.get("canary_2k")
            eq11_8 = float(c8.get("equal_11_domain_kld", c8["mean_kld"]))
            unw_8 = float(c8["mean_kld"])
            if c2:
                eq11_2 = float(c2.get("equal_11_domain_kld", c2["mean_kld"]))
                best_score = 0.6 * eq11_8 + 0.4 * eq11_2
            else:
                eq11_2 = float("nan")
                best_score = eq11_8
            history.append({"step": 0, "tokens": 0, "eq11_composite": best_score, **ev0})
            history_p.write_text(json.dumps(history, indent=2) + "\n")
            print(
                f"[{stage_name} STEP 0000 CANARY] 8K_unw={unw_8:.6f} 8K_eq11={eq11_8:.6f} "
                f"(p99.9={c8['p99_9']:.4f} ag={c8['agentic_kld']:.4f} swe={c8['swe_kld']:.4f}) "
                f"| 2K_eq11={eq11_2:.6f} | eq11_score={best_score:.6f}{_fmt_span_diag(c8)} ({ev0['eval_sec']}s)",
                flush=True,
            )

    model.train()
    for step in range(start_step + 1, max_steps + 1):
        # Gate G3a: right before enabling Stage 3 Opt B++ dense QAT STE, freeze immutable best_bf16!
        if mxfp4_dense_start_step >= 0 and step == mxfp4_dense_start_step:
            best_bf16_dir = out_dir / "best_bf16"
            if not (best_bf16_dir / "READY").is_file():
                best_src = out_dir / "best"
                if tp_rank == 0 and (best_src / "READY").is_file():
                    tmp_bf16 = out_dir / ".best_bf16.tmp"
                    if tmp_bf16.exists():
                        shutil.rmtree(tmp_bf16)
                    tmp_bf16.mkdir(parents=True, exist_ok=True)
                    for fn in os.listdir(best_src):
                        s_f = best_src / fn
                        d_f = tmp_bf16 / fn
                        try:
                            os.link(s_f, d_f)
                        except OSError:
                            shutil.copy2(s_f, d_f)
                    os.replace(tmp_bf16, best_bf16_dir)
                    print(f"[{stage_name} GATE G3a] Froze immutable best_bf16 from {best_src}", flush=True)
                elif not (best_src / "READY").is_file():
                    model.save_delta_checkpoint(
                        best_bf16_dir,
                        meta={
                            "stage": stage_name,
                            "tag": "best_bf16",
                            "step": step - 1,
                            "seen_tokens": seen_tokens,
                            "best_score": best_score,
                            "stream_state": shard_stream.state_dict(),
                        },
                    )
                if tp_group is not None and tp_size > 1:
                    dist.barrier(group=tp_group)

        # Stage 3 Opt B++ dense QAT STE (NVFP4-4/6 W4A16 + MXFP8 W8A16 + pure BF16 KDA decay!)
        if mxfp4_dense_start_step >= 0 and step >= mxfp4_dense_start_step:
            model.set_mxfp4_dense_ste(True)
        else:
            model.set_mxfp4_dense_ste(False)

        mult = cosine_lr_multiplier(step - 1, max_steps, warmup_steps, min_lr_ratio)
        if start_step > 0 and (step - start_step) <= 2:
            # Gentle 2-step micro-warmup on checkpoint resume (fresh Adam moments)
            mult *= float(step - start_step) / 2.0
        for g in opt.param_groups:
            if g["name"] == "router" and step <= router_freeze_steps:
                g["lr"] = 0.0
            else:
                g["lr"] = g["base_lr"] * mult

        is_long = (step % 5) != 0  # 80% 8K / 20% 4K
        mb_seqs = mb_seqs_8k if is_long else mb_seqs_4k
        # Infer seqlen from first planned shard so tiny CPU dry-runs and 8K runs both work cleanly
        first_paths = shard_stream.next_paths(mb_seqs, is_long)
        first_batch = shard_stream._load_batch_cpu(first_paths)
        seqlen = int(first_batch["input_ids"].shape[1])
        toks_per_mb = max(mb_seqs * seqlen, 1)
        ga_steps = max(1, global_tokens // toks_per_mb)

        opt.zero_grad()
        step_kl = 0.0
        step_idx = 0.0
        step_rtr = 0.0
        step_toks = 0

        # Async double-buffered microbatch loop
        cur_batch = first_batch
        for ga in range(ga_steps):
            nxt_fut = None
            if ga + 1 < ga_steps:
                nxt_fut = shard_stream.submit_load(shard_stream.next_paths(mb_seqs, is_long))

            ids = cur_batch["input_ids"].to(device=device, non_blocking=True)
            topk_ids = cur_batch["topk_ids"].to(device=device, non_blocking=True)
            topk_probs = cur_batch["topk_probs"].to(device=device, non_blocking=True)
            tail_mass = cur_batch["tail_mass"].to(device=device, non_blocking=True)
            d_ids = cur_batch["idx_topk_ids"].to(device=device, non_blocking=True) if "idx_topk_ids" in cur_batch else None
            d_probs = cur_batch["idx_topk_probs"].to(device=device, non_blocking=True) if "idx_topk_probs" in cur_batch else None
            r_ids = cur_batch["router_topk_ids"].to(device=device, non_blocking=True) if "router_topk_ids" in cur_batch else None
            r_sc = (
                cur_batch["router_topk_biased_scores"].to(device=device, non_blocking=True)
                if "router_topk_biased_scores" in cur_batch
                else None
            )

            hidden, idx_loss, rtr_loss = model.forward_hidden(
                ids,
                dsa_target_ids=d_ids,
                dsa_target_probs=d_probs,
                dsa_stride=int(cur_batch.get("idx_stride", 4)),
                router_target_ids=r_ids,
                router_target_scores=r_sc,
                router_stride=int(cur_batch.get("router_stride", 8)),
                router_aux_tau=router_aux_tau,
                use_checkpoint=use_checkpoint,
                cpu_offload_ckpt=cpu_offload_ckpt,
            )
            kl_loss = vocab_parallel_sparse_kl(
                hidden,
                model.lm_head,
                topk_ids,
                topk_probs,
                tail_mass,
                vocab_start=model.vocab_start,
                vocab_end=model.vocab_end,
                tp_group=tp_group,
                tp_size=tp_size,
            )
            eff_rtr_w = 0.0 if step <= router_freeze_steps else lambda_router
            loss = (kl_loss + lambda_idx * idx_loss + eff_rtr_w * rtr_loss) / float(ga_steps)
            loss.backward()

            step_kl += float(kl_loss.detach().item()) / float(ga_steps)
            step_idx += float(idx_loss.detach().item()) / float(ga_steps)
            step_rtr += float(rtr_loss.detach().item()) / float(ga_steps)
            step_toks += int(ids.numel())

            if nxt_fut is not None:
                cur_batch = nxt_fut.result()

        # Clip each logical parameter family independently so high-leverage scale/latent grads
        # never crush smaller-norm groups (DSA indexer, KDA decay, router, AttnRes) below Adam eps!
        sharded_ids = {id(p) for p in sharded}
        replicated_ids = {id(p) for p in replicated}
        bucket_sh: dict[str, list[nn.Parameter]] = {}
        bucket_rep: dict[str, list[nn.Parameter]] = {}
        for g in opt.param_groups:
            bkey = "routed_up" if g["name"].startswith("routed_up_") else g["name"]
            for p in g["params"]:
                if id(p) in sharded_ids:
                    bucket_sh.setdefault(bkey, []).append(p)
                elif id(p) in replicated_ids:
                    bucket_rep.setdefault(bkey, []).append(p)
        grad_norm = 0.0
        for bkey in sorted(set(bucket_sh) | set(bucket_rep)):
            bgn = tp_clip_grad_norm(
                bucket_sh.get(bkey, []),
                bucket_rep.get(bkey, []),
                grad_clip,
                tp_group,
                tp_size,
                device,
            )
            if bkey == "attn_proj":
                grad_norm = bgn
        if grad_norm == 0.0:
            grad_norm = tp_clip_grad_norm(sharded, replicated, grad_clip, tp_group, tp_size, device)
        if step == start_step + 1 and torch.cuda.is_available():
            torch.cuda.empty_cache()
        opt.step()
        # Keep coupled_scales strictly positive and sync replicated params every step (<30ms on NVLink)
        with torch.no_grad():
            for l_mod in model.layers:
                if l_mod.is_moe:
                    l_mod.mlp.coupled_scales.data.clamp_(min=1e-4)
        sync_replicated_params(replicated, tp_group, tp_size)
        seen_tokens += step_toks

        if tp_rank == 0 and (step % 5 == 0 or step <= 12 or step == max_steps):
            dt = time.perf_counter() - t_stage0
            peak_gib = torch.cuda.max_memory_allocated(device) / (1024**3) if torch.cuda.is_available() else 0.0
            print(
                f"[{stage_name} STEP {step:04d}/{max_steps:04d} {'8K' if is_long else '4K'}] "
                f"tok={seen_tokens/1e6:6.2f}M kl={step_kl:.5f} idx={step_idx:.4f} rtr={step_rtr:.4f} "
                f"gn={grad_norm:.3f} lr={opt.param_groups[0]['lr']:.2e} mxfp4={int(mxfp4_dense_start_step>=0 and step>=mxfp4_dense_start_step)} "
                f"peak={peak_gib:.1f}GiB ({seen_tokens/max(dt,1e-6):.0f} tok/s, {dt/60:.1f}m)",
                flush=True,
            )

        saved_best_this_step = False
        # Periodic canary eval (also always evaluate right at BF16 cooldown boundary `mxfp4_dense_start_step - 1`!)
        is_bf16_freeze_step = (mxfp4_dense_start_step > 1) and (step == mxfp4_dense_start_step - 1)
        if (
            sealed_dir is not None
            and (sealed_dir / "windows-8192.json").is_file()
            and eval_every_steps > 0
            and (step % eval_every_steps == 0 or step == max_steps or is_bf16_freeze_step)
        ):
            opt.zero_grad()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            model.eval()
            ev = run_sealed_eval_kimi31(
                model, sealed_dir, device=device, tp_rank=tp_rank, tp_size=tp_size, tp_group=tp_group,
                full_suite=False, include_2k=True, max_items_override=eval_max_items,
            )
            model.train()
            is_best = False
            if tp_rank == 0 and ev:
                c8 = ev["canary_8k"]
                c2 = ev.get("canary_2k")
                eq11_8 = float(c8.get("equal_11_domain_kld", c8["mean_kld"]))
                unw_8 = float(c8["mean_kld"])
                if c2:
                    eq11_2 = float(c2.get("equal_11_domain_kld", c2["mean_kld"]))
                    score = 0.6 * eq11_8 + 0.4 * eq11_2
                else:
                    eq11_2 = float("nan")
                    score = eq11_8
                is_best = score < best_score
                if is_best:
                    best_score = score
                history.append({"step": step, "tokens": seen_tokens, "kl": step_kl, "eq11_composite": score, **ev})
                history_p.write_text(json.dumps(history, indent=2) + "\n")
                print(
                    f"[{stage_name} EVAL {step:04d}] 8K_unw={unw_8:.6f} 8K_eq11={eq11_8:.6f} "
                    f"(p99.9={c8['p99_9']:.4f} ag={c8['agentic_kld']:.4f} swe={c8['swe_kld']:.4f}) "
                    f"| 2K_eq11={eq11_2:.6f} | eq11_score={score:.6f}{_fmt_span_diag(c8)}{' *** NEW BEST ***' if is_best else ''}",
                    flush=True,
                )
            if tp_group is not None and tp_size > 1:
                ib_t = torch.tensor([1 if is_best else 0], dtype=torch.int32, device=device)
                dist.broadcast(ib_t, src=0, group=tp_group)
                is_best = bool(ib_t.item())
            if is_best:
                model.save_delta_checkpoint(
                    out_dir / "best",
                    meta={
                        "stage": stage_name,
                        "tag": "best",
                        "step": step,
                        "seen_tokens": seen_tokens,
                        "best_score": best_score,
                        "stream_state": shard_stream.state_dict(),
                    },
                )
                saved_best_this_step = True

        # Periodic atomic checkpoint (hard-link from best/ when already saved on this step to avoid 123 GiB double-write!)
        if save_every_steps > 0 and (step % save_every_steps == 0 or step == max_steps):
            step_dir = out_dir / f"step_{step:04d}"
            if saved_best_this_step and (out_dir / "best" / "READY").is_file():
                if tp_rank == 0:
                    tmp_sd = out_dir / f".step_{step:04d}.tmp"
                    if tmp_sd.exists():
                        shutil.rmtree(tmp_sd)
                    tmp_sd.mkdir(parents=True, exist_ok=True)
                    for fn in os.listdir(out_dir / "best"):
                        src_f = out_dir / "best" / fn
                        dst_f = tmp_sd / fn
                        try:
                            os.link(src_f, dst_f)
                        except OSError:
                            shutil.copy2(src_f, dst_f)
                    if step_dir.exists():
                        shutil.rmtree(step_dir)
                    os.replace(tmp_sd, step_dir)
                if tp_group is not None and tp_size > 1:
                    dist.barrier(group=tp_group)
            else:
                model.save_delta_checkpoint(
                    step_dir,
                    meta={
                        "stage": stage_name,
                        "tag": f"step_{step:04d}",
                        "step": step,
                        "seen_tokens": seen_tokens,
                        "best_score": best_score,
                        "stream_state": shard_stream.state_dict(),
                    },
                )
            # Keep latest 2 periodic step_XXXX checkpoints (best/, best_bf16/, final/ untouched)
            if tp_rank == 0:
                old_steps = sorted(p for p in out_dir.glob("step_*") if (p / "READY").is_file())
                for stale_p in old_steps[:-2]:
                    shutil.rmtree(stale_p, ignore_errors=True)
            if tp_group is not None and tp_size > 1:
                dist.barrier(group=tp_group)

    # Save final checkpoint of stage
    model.save_delta_checkpoint(
        out_dir / "final",
        meta={
            "stage": stage_name,
            "tag": "final",
            "step": max_steps,
            "seen_tokens": seen_tokens,
            "best_score": best_score,
            "stream_state": shard_stream.state_dict(),
        },
    )
    return {"stage": stage_name, "best_score": best_score, "seen_tokens": seen_tokens}


@torch.no_grad()
def compute_stage1_block_sensitivity(
    model: Kimi31E8QADModel,
    shard_stream: SparseTeacherShardStream,
    *,
    block_k: int,
    device: torch.device,
    tp_rank: int,
    tp_size: int,
    tp_group,
    out_path: Path,
    n_probe_seqs: int = 4,
    noise_std: float = 0.01,
) -> dict[str, Any]:
    """Measure per-block dKLD / dScale_noise across all K=6 half-AttnRes blocks for Stage 2 budget allocation."""
    model.eval()
    paths = shard_stream.next_paths(n_probe_seqs, is_long=True)
    batch = shard_stream._load_batch_cpu(paths)
    ids = batch["input_ids"].to(device)
    t_ids = batch["topk_ids"].to(device)
    t_probs = batch["topk_probs"].to(device)
    t_tail = batch["tail_mass"].to(device)

    h0, _, _ = model.forward_hidden(ids, use_checkpoint=False)
    base_kl = float(
        vocab_parallel_sparse_kl(
            h0, model.lm_head, t_ids, t_probs, t_tail,
            vocab_start=model.vocab_start, vocab_end=model.vocab_end, tp_group=tp_group, tp_size=tp_size,
        ).item()
    )

    blocks = partition_stage2_blocks(model.cfg.num_hidden_layers, model.cfg.first_k_dense_replace, block_k)
    scores: list[dict[str, Any]] = []
    for bi, (l_st, l_en) in enumerate(blocks):
        backups = []
        for l in range(l_st, l_en + 1):
            moe = model.layers[l].mlp
            backups.append((l, moe.coupled_scales.data.clone()))
            moe.coupled_scales.data.mul_(1.0 + noise_std)
        h_p, _, _ = model.forward_hidden(ids, use_checkpoint=False)
        pert_kl = float(
            vocab_parallel_sparse_kl(
                h_p, model.lm_head, t_ids, t_probs, t_tail,
                vocab_start=model.vocab_start, vocab_end=model.vocab_end, tp_group=tp_group, tp_size=tp_size,
            ).item()
        )
        for l, orig in backups:
            model.layers[l].mlp.coupled_scales.data.copy_(orig)
        scores.append({
            "block_idx": bi,
            "layers": [l_st, l_en],
            "base_kl": base_kl,
            "perturbed_kl": pert_kl,
            "delta_kl": pert_kl - base_kl,
        })

    ranked = sorted(scores, key=lambda r: abs(r["delta_kl"]), reverse=True)
    top4 = [r["block_idx"] for r in ranked[:4]]
    payload = {
        "base_kl": base_kl,
        "noise_std": noise_std,
        "top4_sensitivity_blocks": top4,
        "blocks": scores,
    }
    if tp_rank == 0:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2) + "\n")
        os.chmod(out_path, 0o644)
        print(f"[STAGE1-SENSITIVITY] Top-4 sensitivity blocks (1.5x budget): {top4}", flush=True)
    return payload


# ---------------------------------------------------------------------------
# Stage 2: Bottom-Up K=6 Block-Wise ParetoQ E8 Lattice-STE with Host-RAM Prefix Cache
# ---------------------------------------------------------------------------


def parse_stage2_block_indices(spec: Optional[str], n_blocks: int) -> list[int]:
    """Parse optional `--s2-block-indices` spec (e.g. '0,2,4,...,22' or '0-11') into sorted unique canonical indices."""
    if not spec or not str(spec).strip():
        return list(range(n_blocks))
    out: list[int] = []
    seen: set[int] = set()
    for tok in str(spec).split(","):
        tok = tok.strip()
        if not tok:
            continue
        if "-" in tok:
            parts = tok.split("-", 1)
            lo, hi = int(parts[0].strip()), int(parts[1].strip())
            if lo > hi:
                raise ValueError(f"Invalid block index range '{tok}' (lo > hi)")
            rng = range(lo, hi + 1)
        else:
            rng = [int(tok)]
        for bi in rng:
            if bi < 0 or bi >= n_blocks:
                raise ValueError(f"Block index {bi} out of valid range [0, {n_blocks - 1}]")
            if bi not in seen:
                seen.add(bi)
                out.append(bi)
    if not out:
        raise ValueError(f"Empty --s2-block-indices spec: {spec!r}")
    return sorted(out)


def allocate_stage2_block_steps(
    blocks: list[tuple[int, int]],
    *,
    sensitivity_json: Optional[Path],
    total_tokens: int,
    min_block_tokens: int,
    max_block_tokens: int,
    global_tokens: int,
    base_steps_per_block: int,
    active_block_indices: Optional[list[int]] = None,
) -> tuple[list[int], set[int], list[float]]:
    """Allocate per-block step budgets for Stage 2 across `active_block_indices` (default: all blocks).

    Weights each canonical block `bi` by its Stage 1 MC-Fisher sensitivity (`abs(delta_kl)` in
    `stage1_block_sensitivity.json`) with bounded water-filling inside `[min_steps, max_steps]`
    so the exact integer sum across the active blocks matches `round(total_tokens / global_tokens)`.
    Returned `steps` and `raw_sens` lists are aligned 1-to-1 with `active_block_indices` (or `range(len(blocks))`).
    """
    n_all = len(blocks)
    act_idx = list(active_block_indices) if active_block_indices is not None else list(range(n_all))
    n_blk = len(act_idx)
    top4_blocks: set[int] = set()
    raw_sens_all = [1.0] * n_all
    if sensitivity_json is not None and sensitivity_json.is_file():
        sdata = json.loads(sensitivity_json.read_text())
        saved_blocks = sdata.get("blocks", [])
        layer_map = sdata.get("layer_mc_fisher_residual_kl")
        exact_match = (
            len(saved_blocks) == n_all
            and all(
                isinstance(rec, dict)
                and int(rec.get("block_idx", -1)) == bi
                and (not rec.get("layers") or list(rec["layers"]) == [blocks[bi][0], blocks[bi][1]])
                for bi, rec in enumerate(saved_blocks)
            )
        )
        if exact_match:
            top4_blocks = set(int(x) for x in sdata.get("top4_sensitivity_blocks", []))
            for rec in saved_blocks:
                bi = int(rec.get("block_idx", -1))
                if 0 <= bi < n_all:
                    raw_sens_all[bi] = max(abs(float(rec.get("delta_kl", 0.0))), 1e-8)
        elif isinstance(layer_map, dict) and len(layer_map) > 0:
            # Re-aggregate exact per-layer MC-Fisher residual KL onto the active K-layer partition (K=4,8,12,16)!
            for bi, (l_st, l_en) in enumerate(blocks):
                s_sum = sum(abs(float(layer_map.get(str(l), 0.0))) for l in range(l_st, l_en + 1))
                raw_sens_all[bi] = max(s_sum, 1e-8)
            ranked_bi = sorted(range(n_all), key=lambda bi: raw_sens_all[bi], reverse=True)
            top4_blocks = set(ranked_bi[: min(4, n_all)])
        elif saved_blocks:
            # Fallback if an older sensitivity JSON lacks per-layer map: distribute saved block delta_kl over its layers
            per_layer_fb: dict[int, float] = {}
            for rec in saved_blocks:
                lays = rec.get("layers")
                if isinstance(lays, list) and len(lays) == 2:
                    s_l0, s_l1 = int(lays[0]), int(lays[1])
                    val = abs(float(rec.get("delta_kl", 0.0))) / float(max(s_l1 - s_l0 + 1, 1))
                    for l in range(s_l0, s_l1 + 1):
                        per_layer_fb[l] = val
            if per_layer_fb:
                for bi, (l_st, l_en) in enumerate(blocks):
                    s_sum = sum(per_layer_fb.get(l, 0.0) for l in range(l_st, l_en + 1))
                    raw_sens_all[bi] = max(s_sum, 1e-8)
                ranked_bi = sorted(range(n_all), key=lambda bi: raw_sens_all[bi], reverse=True)
                top4_blocks = set(ranked_bi[: min(4, n_all)])

    raw_sens = [raw_sens_all[bi] for bi in act_idx]

    if total_tokens <= 0:
        steps = [
            int(round(base_steps_per_block * 1.5)) if bi in top4_blocks else int(base_steps_per_block)
            for bi in act_idx
        ]
        return steps, top4_blocks, raw_sens

    target_total_steps = max(n_blk, int(round(float(total_tokens) / float(max(global_tokens, 1)))))
    min_st = max(1, int(round(float(min_block_tokens) / float(max(global_tokens, 1)))))
    max_st = max(min_st, int(round(float(max_block_tokens) / float(max(global_tokens, 1)))))
    block_k_inferred = max((l_en - l_st + 1 for l_st, l_en in blocks), default=4)
    if block_k_inferred > 4 or (n_blk * max_st < target_total_steps):
        auto_max_st = int(math.ceil(1.5 * float(target_total_steps) / float(max(n_blk, 1))))
        max_st = max(max_st, auto_max_st)
    # Clamp total_steps into feasible range [n_blk * min_st, n_blk * max_st]
    total_steps = max(n_blk * min_st, min(n_blk * max_st, target_total_steps))

    # Smooth weights with a floor at 25% of median sensitivity so every block gets meaningful signal
    sorted_s = sorted(raw_sens)
    med_s = sorted_s[n_blk // 2] if n_blk > 0 else 1.0
    weights = [max(s, 0.25 * med_s) for s in raw_sens]

    # Exact monotonic bounded water-filling: find alpha >= 0 s.t. sum(clamp(min_st + alpha*w_i, min_st, max_st)) == total_steps
    lo_a, hi_a = 0.0, float(total_steps) / max(min(weights), 1e-12)
    for _ in range(64):
        mid_a = 0.5 * (lo_a + hi_a)
        tot_mid = sum(min(float(max_st), float(min_st) + mid_a * w) for w in weights)
        if tot_mid < float(total_steps):
            lo_a = mid_a
        else:
            hi_a = mid_a
    alpha = 0.5 * (lo_a + hi_a)
    exact = [min(float(max_st), float(min_st) + alpha * w) for w in weights]
    steps = [int(math.floor(v)) for v in exact]
    rem = total_steps - sum(steps)
    if rem > 0:
        order = sorted(
            [pos for pos in range(n_blk) if steps[pos] < max_st],
            key=lambda pos: (round(exact[pos] - steps[pos], 9), raw_sens[pos]),
            reverse=True,
        )
        for pos in order[:rem]:
            steps[pos] += 1
    return steps, top4_blocks, raw_sens


def run_stage2_blockwise_paretoq(
    model: Kimi31E8QADModel,
    shard_stream: SparseTeacherShardStream,
    *,
    encoded_init_dir: Path,
    committed_dir: Path,
    sealed_dir: Optional[Path],
    sensitivity_json: Optional[Path],
    device: torch.device,
    tp_rank: int,
    tp_size: int,
    tp_group,
    model_dir: Optional[Path] = None,
    block_k: int = 4,
    block_indices: Optional[str] = None,
    base_steps_per_block: int = 16,
    total_tokens: int = 100_000_000,
    min_block_tokens: int = 2_621_440,
    max_block_tokens: int = 6_291_456,
    long_frac: float = 0.85,
    global_tokens: int = 262144,
    mb_seqs_8k: int = 2,
    mb_seqs_4k: int = 4,
    paretoq_lr: float = 4.0e-5,
    scale_lr: float = 4.0e-3,
    coupled_lr: float = 3.0e-5,
    latent_lr: float = 5.0e-6,
    voronoi_tau: float = 0.75,
    asst_weight: float = 1.5,
    use_voronoi_init: bool = True,
    use_z_lattice: bool = False,
    grad_clip: float = 0.5,
    max_p999_regress_ratio: float = 1.01,
    max_domain_regress_ratio: float = 1.015,
    use_checkpoint: bool = True,
    cpu_offload_ckpt: bool = False,
    cpu_offload_opt: bool = False,
    cpu_offload_grad: bool = False,
    smoke_steps: int = 0,
    min_host_ram_gib: float = 250.0,
    use_8bit_adam: bool = True,
    eval_max_items: int = 0,
) -> dict[str, Any]:
    """Bottom-up K=4 block-wise Voronoi-Interior ParetoQ E8 {8b, 10b-Shell, 12b-Shfl} Lattice-STE QAD.

    Uses Voronoi-clamped continuous residual initialization `W_master := proj_{V(q_LDLQ)}(W_src_rot)`
    (0.0 Step-0 parity, smooth 1.4%-4.5% discrete flips at `paretoq_lr=4e-5`), pure `beta=1.0`,
    vectorized 3-rate step-cached `kimi31_e8_triton_v2`, chunked 64M-elem 8-bit AdamW, per-sequence
    normalized `1.5x` XTML assistant weighting, split grad-clip buckets, and strict Gate G2b commit/rollback.
    """
    from safetensors.torch import load_file as st_load_file, save_file as st_save_file

    committed_dir.mkdir(parents=True, exist_ok=True)
    # Seed committed_dir with hardlink/copy of all initial layers on rank 0 so committed_dir is always complete
    if tp_rank == 0:
        for l in range(model.cfg.first_k_dense_replace, model.cfg.num_hidden_layers):
            dst = committed_dir / f"layer-{l:03d}.safetensors"
            src = encoded_init_dir / f"layer-{l:03d}.safetensors"
            if not dst.exists() and src.is_file():
                try:
                    os.link(src, dst)
                except OSError:
                    shutil.copy2(src, dst)
        for extra_name in ("rotated_latent_projections.safetensors", "encoded_manifest.json"):
            esrc = encoded_init_dir / extra_name
            edst = committed_dir / extra_name
            if not edst.exists() and esrc.is_file():
                try:
                    os.link(esrc, edst)
                except OSError:
                    shutil.copy2(esrc, edst)
    if tp_group is not None and tp_size > 1:
        dist.barrier(group=tp_group)

    blocks = partition_stage2_blocks(model.cfg.num_hidden_layers, model.cfg.first_k_dense_replace, block_k)
    active_indices = parse_stage2_block_indices(block_indices, len(blocks))
    block_steps_plan, top4_blocks, raw_sens = allocate_stage2_block_steps(
        blocks,
        sensitivity_json=sensitivity_json,
        total_tokens=total_tokens,
        min_block_tokens=min_block_tokens,
        max_block_tokens=max_block_tokens,
        global_tokens=global_tokens,
        base_steps_per_block=base_steps_per_block,
        active_block_indices=active_indices,
    )
    if smoke_steps > 0:
        block_steps_plan = [int(smoke_steps)] * len(active_indices)
    if tp_rank == 0:
        plan_payload = {
            "block_k": int(block_k),
            "total_blocks_model": int(len(blocks)),
            "active_block_indices": [int(bi) for bi in active_indices],
            "smoke_steps": int(smoke_steps),
            "total_steps": int(sum(block_steps_plan)),
            "total_tokens_planned": int(sum(block_steps_plan) * global_tokens),
            "long_frac": float(long_frac),
            "paretoq_lr": float(paretoq_lr),
            "ue4m3_lr": float(scale_lr),
            "coupled_lr": float(coupled_lr),
            "latent_lr": float(latent_lr),
            "asst_weight": float(asst_weight),
            "use_voronoi_init": bool(use_voronoi_init and model_dir is not None and not use_z_lattice),
            "use_z_lattice": bool(use_z_lattice),
            "cpu_offload_opt": bool(cpu_offload_opt),
            "cpu_offload_grad": bool(cpu_offload_grad),
            "top4_sensitivity_blocks": sorted(top4_blocks),
            "blocks": [
                {
                    "block_idx": int(bi),
                    "layers": [blocks[bi][0], blocks[bi][1]],
                    "steps": int(block_steps_plan[pos]),
                    "tokens_planned": int(block_steps_plan[pos] * global_tokens),
                    "sensitivity": float(raw_sens[pos]),
                }
                for pos, bi in enumerate(active_indices)
            ],
        }
        plan_p = committed_dir / "stage2_curriculum_plan.json"
        plan_p.write_text(json.dumps(plan_payload, indent=2) + "\n")
        os.chmod(plan_p, 0o644)
        print(
            f"[STAGE2 PLAN] {len(active_indices)}/{len(blocks)} K={block_k} blocks (indices={active_indices}) | "
            f"total_steps={sum(block_steps_plan)} ({sum(block_steps_plan)*global_tokens/1e6:.2f}M tok) | "
            f"min={min(block_steps_plan)} max={max(block_steps_plan)} | "
            f"pq_lr={paretoq_lr:.1e} ue4m3_lr={scale_lr:.1e} cp_lr={coupled_lr:.1e} "
            f"asst_w={asst_weight:.2f} z_lattice={bool(use_z_lattice)} "
            f"voronoi={bool(use_voronoi_init and model_dir is not None and not use_z_lattice)} "
            f"offload_opt={int(cpu_offload_opt)} offload_grad={int(cpu_offload_grad)} | "
            f"top4={sorted(top4_blocks)}",
            flush=True,
        )

    # Establish initial sealed canary baseline before Block 0 (strictly equal-11 + unweighted + p99.9 + ag/swe!)
    best_eq11 = float("inf")
    best_unw = float("inf")
    best_p999 = float("inf")
    best_ag = float("inf")
    best_swe = float("inf")
    if sealed_dir is not None and (sealed_dir / "windows-8192.json").is_file():
        model.eval()
        ev_init = run_sealed_eval_kimi31(
            model, sealed_dir, device=device, tp_rank=tp_rank, tp_size=tp_size, tp_group=tp_group,
            full_suite=False, include_2k=False, max_items_override=eval_max_items,
        )
        if tp_rank == 0 and ev_init:
            c8 = ev_init["canary_8k"]
            best_eq11 = float(c8.get("equal_11_domain_kld", c8["mean_kld"]))
            best_unw = float(c8["mean_kld"])
            best_p999 = float(c8["p99_9"])
            best_ag = float(c8["agentic_kld"])
            best_swe = float(c8["swe_kld"])
            init_ev_p = committed_dir / "eval_block_init.json"
            init_ev_p.write_text(json.dumps(ev_init, indent=2) + "\n")
            os.chmod(init_ev_p, 0o644)
            print(
                f"[STAGE2 INIT CANARY] 8K_unw={best_unw:.6f} 8K_eq11={best_eq11:.6f} "
                f"p99.9={best_p999:.4f} ag={best_ag:.4f} swe={best_swe:.4f}{_fmt_span_diag(c8)}",
                flush=True,
            )
        if tp_group is not None and tp_size > 1:
            b_t = torch.tensor([best_eq11, best_unw, best_p999, best_ag, best_swe], dtype=torch.float64, device=device)
            dist.broadcast(b_t, src=0, group=tp_group)
            best_eq11, best_unw, best_p999, best_ag, best_swe = [float(x) for x in b_t.tolist()]

    summary_blocks: list[dict[str, Any]] = []
    # 85% 8K / 15% 4K step pattern (long_frac=0.85 -> 1 short step every ~7 steps)
    short_period = max(2, int(round(1.0 / max(1.0 - long_frac, 1e-3)))) if long_frac < 0.999 else 0

    for pos, bi in enumerate(active_indices):
        l_st, l_en = blocks[bi]
        done_marker = committed_dir / f"block_{bi:02d}.done.json"
        if done_marker.is_file():
            # Preemption resume: reload committed Contract C layers + updated latent projections + stream state!
            for l in range(l_st, l_en + 1):
                model.layers[l].mlp.load_contract_c_layer(committed_dir / f"layer-{l:03d}.safetensors", device)
            lat_p = committed_dir / f"block_{bi:02d}_latent.safetensors"
            if lat_p.is_file():
                lat_t = st_load_file(str(lat_p), device="cpu")
                for l in range(l_st, l_en + 1):
                    moe = model.layers[l].mlp
                    kd = f"L{l}.down_proj"
                    ku = f"L{l}.up_proj"
                    if kd in lat_t:
                        moe.routed_expert_down_proj.data.copy_(lat_t[kd].to(device=device, dtype=moe.routed_expert_down_proj.dtype))
                    if ku in lat_t:
                        moe.routed_expert_up_proj.data.copy_(lat_t[ku].to(device=device, dtype=moe.routed_expert_up_proj.dtype))
            rec = json.loads(done_marker.read_text())
            best_eq11 = float(rec.get("best_eq11_after", best_eq11))
            best_unw = float(rec.get("best_unw_after", best_unw))
            best_p999 = float(rec.get("best_p999_after", best_p999))
            best_ag = float(rec.get("best_ag_after", best_ag))
            best_swe = float(rec.get("best_swe_after", best_swe))
            if "stream_state" in rec:
                shard_stream.load_state_dict(rec["stream_state"])
            summary_blocks.append(rec)
            if tp_rank == 0:
                print(
                    f"[STAGE2] Skipping already-done block {bi:02d} (L{l_st}..L{l_en}, "
                    f"committed={rec.get('committed')}, eq11={best_eq11:.6f}, unw={best_unw:.6f})",
                    flush=True,
                )
            continue

        block_steps = int(block_steps_plan[pos])
        if smoke_steps > 0 and block_steps <= 3:
            # Keep short smoke benchmarks (N=1..3) unlocked so Step 2 exercises steady-state H2D+D2H AdamW + real flips!
            lock_start_step = block_steps + 1
        else:
            lock_start_step = min(block_steps, max(1, int(math.floor(block_steps * 0.75)) + 1))

        if tp_rank == 0:
            print(
                f"\n[STAGE2 BLOCK {bi:02d}/{len(blocks)-1:02d} ({pos+1}/{len(active_indices)})] L{l_st}..L{l_en} | "
                f"steps={block_steps} ({block_steps*global_tokens/1e6:.2f}M tok, code_lock_from={lock_start_step}) "
                f"| high_sens={bi in top4_blocks} | sens={raw_sens[pos]:.5f}",
                flush=True,
            )

        # 1. Snapshot exact pre-block state for guaranteed rollback if canary gate fails
        pre_block_snapshot: dict[int, dict[str, Any]] = {}
        for l in range(l_st, l_en + 1):
            moe = model.layers[l].mlp
            pre_block_snapshot[l] = {
                "codes_blob": moe.codes_blob.detach().cpu().clone(),
                "offsets": moe.expert_code_offsets.detach().cpu().clone(),
                "w13_scales": moe.w13_scales.data.detach().cpu().clone(),
                "w2_scales": moe.w2_scales.data.detach().cpu().clone(),
                "coupled_scales": moe.coupled_scales.data.detach().cpu().clone(),
                "down_proj": moe.routed_expert_down_proj.data.detach().cpu().clone(),
                "up_proj": moe.routed_expert_up_proj.data.detach().cpu().clone(),
            }

        # 2. Freeze ALL model params, then activate Voronoi-clamped ParetoQ master weights ONLY on L[l_st..l_en]
        for p in model.parameters():
            p.requires_grad = False

        paretoq_params: list[nn.Parameter] = []
        block_scale_params: list[nn.Parameter] = []
        block_cp_params: list[nn.Parameter] = []
        block_latent_params: list[nn.Parameter] = []
        block_up_groups: list[dict[str, Any]] = []
        block_up_params: list[nn.Parameter] = []
        replicated_b: list[nn.Parameter] = []

        pq_param_space = "z_lattice" if use_z_lattice else "w_weight"
        src_dir_for_init = model_dir if (use_voronoi_init and model_dir is not None and not use_z_lattice) else None
        for l in range(l_st, l_en + 1):
            moe = model.layers[l].mlp
            pq_ps = moe.activate_paretoq_ste(
                master_dtype=torch.bfloat16,
                voronoi_tau=voronoi_tau,
                source_model_dir=src_dir_for_init,
                param_space=pq_param_space,
            )
            paretoq_params.extend(pq_ps)
            for sp in (moe.w13_scales, moe.w2_scales):
                sp.requires_grad = True
                block_scale_params.append(sp)
            moe.coupled_scales.requires_grad = True
            block_cp_params.append(moe.coupled_scales)

            moe.routed_expert_down_proj.requires_grad = True
            block_latent_params.append(moe.routed_expert_down_proj)
            replicated_b.append(moe.routed_expert_down_proj)

            moe.routed_expert_up_proj.requires_grad = True
            w_rms = float(moe.routed_expert_up_proj.data.detach().float().square().mean().sqrt().item())
            up_lr_l = min(latent_lr, (latent_lr / 0.04) * max(w_rms, 1e-6))
            block_up_groups.append(
                {
                    "name": f"block_up_L{l}",
                    "params": [moe.routed_expert_up_proj],
                    "lr": up_lr_l,
                    "stochastic_rounding_bf16": False,
                }
            )
            block_up_params.append(moe.routed_expert_up_proj)
            replicated_b.append(moe.routed_expert_up_proj)

        if tp_rank == 0 and use_z_lattice:
            print(
                f"  [B{bi:02d} Z-LATTICE-INIT] z_0=q_LDLQ (scale-decoupled BF16 exact, 0.00% scale-jump flips, d_facet=0.7071)",
                flush=True,
            )
        elif tp_rank == 0 and src_dir_for_init is not None:
            v_stats = [model.layers[l].mlp._voronoi_init_stats for l in range(l_st, l_en + 1)]
            mean_t = sum(s.get("mean_t", 0.0) for s in v_stats) / max(len(v_stats), 1)
            mean_fc = sum(s.get("facet_clamped_pct", 0.0) for s in v_stats) / max(len(v_stats), 1)
            mean_sn = sum(s.get("snapped_pct", 0.0) for s in v_stats) / max(len(v_stats), 1)
            mean_nz = sum(s.get("nonzero_resid_pct", 0.0) for s in v_stats) / max(len(v_stats), 1)
            print(
                f"  [B{bi:02d} VORONOI-INIT] mean_t={mean_t:.3f} nonzero_resid={mean_nz:.1f}% "
                f"facet_clamped={mean_fc:.1f}% bf16_snapped={mean_sn:.3f}%",
                flush=True,
            )

        opt_b = Blockwise8BitAdamW(
            [
                {
                    "name": "paretoq_w",
                    "params": paretoq_params,
                    "lr": paretoq_lr,
                    "eps": 1e-12 if use_z_lattice else 1e-8,
                    "stochastic_rounding_bf16": True,
                    "cpu_offload_states": cpu_offload_opt,
                },
                {"name": "block_scales", "params": block_scale_params, "lr": scale_lr},
                {"name": "block_coupled", "params": block_cp_params, "lr": coupled_lr},
                {"name": "block_latent", "params": block_latent_params, "lr": latent_lr, "stochastic_rounding_bf16": False},
                *block_up_groups,
            ],
            betas=(0.9, 0.95),
            eps=1e-8,
            weight_decay=0.0,
            use_8bit_moments=use_8bit_adam,
        )

        pq_grad_offload: Optional[PinnedCPUGradOffload] = (
            PinnedCPUGradOffload(paretoq_params) if cpu_offload_grad else None
        )
        guard_host_mem_available(
            min_host_ram_gib,
            tag=f"Stage2 B{bi:02d} post-init",
            tp_group=tp_group,
            tp_size=tp_size,
            device=device,
        )

        # 3. Block-Wise ParetoQ Lattice-STE Training (inline no_grad prefix + vectorized 3-rate Triton v2 ParetoQ!)
        model.train()
        codes_locked = False
        last_kl = 0.0
        t_blk0 = time.perf_counter()
        blk_toks = 0
        try:
            for st in range(1, block_steps + 1):
                step_flip_pct = 0.0
                if st >= lock_start_step and not codes_locked:
                    for l in range(l_st, l_en + 1):
                        model.layers[l].mlp.lock_paretoq_codes_for_cooldown()
                    codes_locked = True
                    if pq_grad_offload is not None:
                        pq_grad_offload.close()
                        pq_grad_offload = None
                    for p_pq in paretoq_params:
                        opt_b.state.pop(id(p_pq), None)
                    opt_b.clear_pin_cache()
                    bo = getattr(model, "_boundary_offloader", None)
                    if bo is not None and hasattr(bo, "clear_pool"):
                        bo.clear_pool()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    if tp_rank == 0:
                        print(f"  [CODE-LOCK] Hysteresis locked E8 codes for L{l_st}..L{l_en} at step {st}/{block_steps}", flush=True)
                elif not codes_locked:
                    # Project active master weights onto E8 ONCE per optimizer step (vectorized 3-rate!)
                    flips_l = [model.layers[l].mlp.refresh_paretoq_step_cache() for l in range(l_st, l_en + 1)]
                    step_flip_pct = 100.0 * sum(flips_l) / float(max(len(flips_l), 1))

                mult = cosine_lr_multiplier(st - 1, block_steps, warmup_steps=min(2, block_steps), min_ratio=0.05)
                for g in opt_b.param_groups:
                    if g["name"] == "paretoq_w" and codes_locked:
                        g["lr"] = 0.0
                    else:
                        g["lr"] = g["base_lr"] * mult

                is_long = True if short_period == 0 else ((st % short_period) != 0)
                mb_seqs = mb_seqs_8k if is_long else mb_seqs_4k
                first_paths = shard_stream.next_paths(mb_seqs, is_long=is_long)
                first_batch = shard_stream._load_batch_cpu(first_paths)
                seqlen = int(first_batch["input_ids"].shape[1])
                ga_steps = max(1, global_tokens // max(mb_seqs * seqlen, 1))

                opt_b.zero_grad()
                st_kl = 0.0
                st_toks = 0
                next_fut = shard_stream.submit_load(shard_stream.next_paths(mb_seqs, is_long=is_long)) if ga_steps > 1 else None
                for ga in range(ga_steps):
                    cur_b = first_batch if ga == 0 else next_fut.result()
                    if ga + 1 < ga_steps:
                        next_fut = shard_stream.submit_load(shard_stream.next_paths(mb_seqs, is_long=is_long))
                    ids_dev = cur_b["input_ids"].to(device, non_blocking=True)
                    t_ids = cur_b["topk_ids"].to(device, non_blocking=True)
                    t_probs = cur_b["topk_probs"].to(device, non_blocking=True)
                    t_tail = cur_b["tail_mass"].to(device, non_blocking=True)
                    tok_w = (
                        compute_xtml_assistant_token_weights(cur_b["input_ids"], asst_weight=asst_weight).to(
                            device=device, non_blocking=True
                        )
                        if abs(float(asst_weight) - 1.0) > 1e-6
                        else None
                    )

                    with torch.no_grad():
                        pref_d, pdel_d, blks_d = model.forward_prefix_to_layer(ids_dev, stop_layer=l_st)
                    hidden, _, _ = model.forward_from_layer(
                        l_st, pref_d, pdel_d, blks_d, use_checkpoint=use_checkpoint, cpu_offload_ckpt=cpu_offload_ckpt
                    )
                    kl = vocab_parallel_sparse_kl(
                        hidden, model.lm_head, t_ids, t_probs, t_tail,
                        vocab_start=model.vocab_start, vocab_end=model.vocab_end, tp_group=tp_group, tp_size=tp_size,
                        token_weights=tok_w,
                    )
                    (kl / float(ga_steps)).backward()
                    st_kl += float(kl.detach().item()) / float(ga_steps)
                    st_toks += int(ids_dev.numel())

                # Release pageable boundary checkpoint slabs back to Linux BEFORE opt_b.step()!
                bo = getattr(model, "_boundary_offloader", None)
                if bo is not None and hasattr(bo, "clear_pool"):
                    bo.clear_pool()

                # Split Stage 2 grad clip buckets: each parameter family clipped independently!
                gn_pq = tp_clip_grad_norm(paretoq_params, [], grad_clip, tp_group, tp_size, device) if not codes_locked else 0.0
                gn_sc = tp_clip_grad_norm(block_scale_params, [], grad_clip, tp_group, tp_size, device)
                if block_cp_params:
                    tp_clip_grad_norm(block_cp_params, [], grad_clip, tp_group, tp_size, device)
                if block_latent_params:
                    tp_clip_grad_norm([], block_latent_params, grad_clip, tp_group, tp_size, device)
                if block_up_params:
                    tp_clip_grad_norm([], block_up_params, grad_clip, tp_group, tp_size, device)

                # Hard pre-step Host RAM guard (prevents kernel OOM lockup before opt_b.step()!)
                est_new_opt_gib = 0.0
                if cpu_offload_opt and not codes_locked:
                    est_new_opt_gib = (
                        sum(2 * int(p.numel()) for p in paretoq_params if id(p) not in opt_b.state)
                        * float(max(tp_size, 1))
                        / float(1024**3)
                    )
                ram_avail_gib = guard_host_mem_available(
                    min_host_ram_gib,
                    expected_alloc_gib=est_new_opt_gib,
                    tag=f"Stage2 B{bi:02d} step {st} pre-opt_b.step",
                    tp_group=tp_group,
                    tp_size=tp_size,
                    device=device,
                )
                opt_b.step()
                with torch.no_grad():
                    for p in block_cp_params:
                        p.data.clamp_(min=1e-4)
                sync_replicated_params(replicated_b, tp_group, tp_size)
                last_kl = st_kl
                blk_toks += st_toks
                if tp_rank == 0 and (st <= 4 or st % 4 == 0 or st == block_steps):
                    dt_b = time.perf_counter() - t_blk0
                    peak_gib = torch.cuda.max_memory_allocated(device) / (1024**3) if torch.cuda.is_available() else 0.0
                    res_gib = torch.cuda.max_memory_reserved(device) / (1024**3) if torch.cuda.is_available() else 0.0
                    _, ram_post_gib = read_host_mem_gib()
                    print(
                        f"  [B{bi:02d} STEP {st:02d}/{block_steps:02d} {'8K' if is_long else '4K'}] "
                        f"kl={st_kl:.5f} flip={step_flip_pct:.3f}% gn_pq={gn_pq:.3f} gn_sc={gn_sc:.3f} "
                        f"lr={opt_b.param_groups[0]['lr']:.2e} locked={codes_locked} "
                        f"peak={peak_gib:.1f}/{res_gib:.1f}GiB ram_avail={ram_post_gib:.0f}GiB "
                        f"({blk_toks/max(dt_b,1e-6):.0f} tok/s, {dt_b/60:.1f}m)",
                        flush=True,
                    )
        finally:
            if pq_grad_offload is not None:
                pq_grad_offload.close()
                pq_grad_offload = None
            bo = getattr(model, "_boundary_offloader", None)
            if bo is not None and hasattr(bo, "clear_pool"):
                bo.clear_pool()
            opt_b.clear_pin_cache()
            del opt_b

        sync_replicated_params(replicated_b, tp_group, tp_size)

        # 4. Finalize exact Contract C packed uint8 E8 codes (0.0 drift when code-locked!) and free master weights
        flip_stats: dict[int, dict[str, float]] = {}
        for l in range(l_st, l_en + 1):
            flip_stats[l] = model.layers[l].mlp.repack_and_deactivate_paretoq(
                pre_codes_blob=pre_block_snapshot[l]["codes_blob"]
            )
        if tp_rank == 0:
            net_flips = [flip_stats[l]["byte_flip_pct"] for l in range(l_st, l_en + 1)]
            print(
                f"  [B{bi:02d} NET FLIP] mean={sum(net_flips)/max(len(net_flips),1):.3f}% "
                f"per_layer={[round(x, 3) for x in net_flips]}",
                flush=True,
            )
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # 5. Strict Per-Block 16x8K Sealed Canary Commit / Rollback Gate (Gate G2b: eq11 + unw + p99.9 + ag/swe!)
        committed = True
        new_eq11 = best_eq11
        new_unw = best_unw
        new_p999 = best_p999
        new_ag = best_ag
        new_swe = best_swe
        ev_b_summary: dict[str, Any] = {}
        if sealed_dir is not None and (sealed_dir / "windows-8192.json").is_file():
            model.eval()
            ev_b = run_sealed_eval_kimi31(
                model, sealed_dir, device=device, tp_rank=tp_rank, tp_size=tp_size, tp_group=tp_group,
                full_suite=False, include_2k=False, max_items_override=eval_max_items,
            )
            if tp_rank == 0 and ev_b:
                c8 = ev_b["canary_8k"]
                new_eq11 = float(c8.get("equal_11_domain_kld", c8["mean_kld"]))
                new_unw = float(c8["mean_kld"])
                new_p999 = float(c8["p99_9"])
                new_ag = float(c8["agentic_kld"])
                new_swe = float(c8["swe_kld"])
                committed = (
                    (new_eq11 < best_eq11)
                    and (new_unw <= best_unw * 1.005)
                    and (new_p999 <= best_p999 * max_p999_regress_ratio)
                    and (new_ag <= best_ag * max_domain_regress_ratio)
                    and (new_swe <= best_swe * max_domain_regress_ratio)
                )
                ev_b_summary = {
                    "mean_kld": new_unw,
                    "equal_11_domain_kld": new_eq11,
                    "p99_9": new_p999,
                    "agentic_kld": new_ag,
                    "swe_kld": new_swe,
                    "asst_kld": float(c8.get("asst_kld", float("nan"))),
                    "prompt_kld": float(c8.get("prompt_kld", float("nan"))),
                    "agentic_asst_kld": float(c8.get("agentic_asst_kld", float("nan"))),
                    "agentic_prompt_kld": float(c8.get("agentic_prompt_kld", float("nan"))),
                    "swe_asst_kld": float(c8.get("swe_asst_kld", float("nan"))),
                    "swe_prompt_kld": float(c8.get("swe_prompt_kld", float("nan"))),
                    "top1_pct": float(c8["top1_pct"]),
                    "per_domain": c8["per_domain"],
                    "per_domain_spans": c8.get("per_domain_spans", {}),
                }
                ev_p = committed_dir / f"eval_block_{bi:02d}.json"
                ev_p.write_text(json.dumps({**ev_b, "block_idx": bi, "committed": committed}, indent=2) + "\n")
                os.chmod(ev_p, 0o644)
                print(
                    f"  [B{bi:02d} CANARY GATE] 8K_eq11: {best_eq11:.6f} -> {new_eq11:.6f} | "
                    f"8K_unw: {best_unw:.6f} -> {new_unw:.6f} | p99.9: {best_p999:.4f} -> {new_p999:.4f} | "
                    f"ag: {best_ag:.4f} -> {new_ag:.4f} | swe: {best_swe:.4f} -> {new_swe:.4f}"
                    f"{_fmt_span_diag(c8)} | VERDICT={'COMMIT' if committed else 'ROLLBACK'}",
                    flush=True,
                )
            if tp_group is not None and tp_size > 1:
                dec_t = torch.tensor(
                    [1.0 if committed else 0.0, new_eq11, new_unw, new_p999, new_ag, new_swe],
                    dtype=torch.float64,
                    device=device,
                )
                dist.broadcast(dec_t, src=0, group=tp_group)
                committed = bool(dec_t[0].item() > 0.5)
                new_eq11, new_unw, new_p999, new_ag, new_swe = [float(x) for x in dec_t[1:].tolist()]

        if committed:
            best_eq11 = new_eq11
            best_unw = new_unw
            best_p999 = new_p999
            best_ag = new_ag
            best_swe = new_swe
            for l in range(l_st, l_en + 1):
                model.layers[l].mlp.save_contract_c_layer(
                    committed_dir / f"layer-{l:03d}.safetensors", stage_tag=f"stage2_b{bi:02d}"
                )
            if tp_rank == 0:
                lat_save: dict[str, torch.Tensor] = {}
                for l in range(l_st, l_en + 1):
                    moe = model.layers[l].mlp
                    lat_save[f"L{l}.down_proj"] = moe.routed_expert_down_proj.data.detach().cpu().contiguous()
                    lat_save[f"L{l}.up_proj"] = moe.routed_expert_up_proj.data.detach().cpu().contiguous()
                lat_tmp = committed_dir / f"block_{bi:02d}_latent.safetensors.tmp"
                lat_dst = committed_dir / f"block_{bi:02d}_latent.safetensors"
                st_save_file(lat_save, str(lat_tmp))
                os.chmod(lat_tmp, 0o644)
                os.replace(lat_tmp, lat_dst)
        else:
            # Exact rollback to pre-block state
            for l in range(l_st, l_en + 1):
                moe = model.layers[l].mlp
                snap = pre_block_snapshot[l]
                moe.codes_blob = snap["codes_blob"].to(device).contiguous()
                moe.expert_code_offsets.copy_(snap["offsets"].to(device))
                moe.sync_host_code_meta()
                moe.w13_scales.data.copy_(snap["w13_scales"].to(device))
                moe.w2_scales.data.copy_(snap["w2_scales"].to(device))
                moe.coupled_scales.data.copy_(snap["coupled_scales"].to(device))
                moe.routed_expert_down_proj.data.copy_(snap["down_proj"].to(device))
                moe.routed_expert_up_proj.data.copy_(snap["up_proj"].to(device))

        rec = {
            "block_idx": bi,
            "layers": [l_st, l_en],
            "steps": block_steps,
            "tokens_seen": blk_toks,
            "last_kl": last_kl,
            "committed": committed,
            "best_eq11_after": best_eq11,
            "best_unw_after": best_unw,
            "best_p999_after": best_p999,
            "best_ag_after": best_ag,
            "best_swe_after": best_swe,
            "eval_summary": ev_b_summary,
            "flip_stats": {str(k): v for k, v in flip_stats.items()},
            "stream_state": shard_stream.state_dict(),
        }
        summary_blocks.append(rec)
        if tp_rank == 0:
            done_marker.write_text(json.dumps(rec, indent=2) + "\n")
            os.chmod(done_marker, 0o644)
        if tp_group is not None and tp_size > 1:
            dist.barrier(group=tp_group)

    # Save post-Stage-2 dense+scale delta alongside committed layers
    model.save_delta_checkpoint(
        committed_dir / "stage2_dense_scales",
        meta={
            "stage": "stage2",
            "best_eq11": best_eq11,
            "best_unw": best_unw,
            "best_p999": best_p999,
            "stream_state": shard_stream.state_dict(),
        },
    )
    return {
        "stage": "stage2",
        "best_eq11": best_eq11,
        "best_unw": best_unw,
        "best_p999": best_p999,
        "blocks": summary_blocks,
    }


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def main() -> None:
    ap = argparse.ArgumentParser(description="8x B300 Hybrid QAD Engine for 1.1950 bpw E8 Kimi-K3.1-Pro")
    ap.add_argument("--stage", choices=["stage1", "stage2", "stage3", "all"], default="all")
    ap.add_argument("--model-dir", type=str, default="/mnt/nvme/models/Kimi-K3.1-Pro")
    ap.add_argument("--encoded-dir", type=str, default="/mnt/nvme/kimi31_sub2bit/encoded_init")
    ap.add_argument("--teacher-dir", type=str, default="/mnt/nvme/kimi31/teacher_shards_wave1", help="Teacher shard dir or comma-separated list of dirs")
    ap.add_argument("--sealed-dir", type=str, default="/mnt/nvme/kimi31/sealed_teacher_logits")
    ap.add_argument("--out-dir", type=str, default="/mnt/nvme/kimi31_sub2bit/qad_run")
    ap.add_argument("--init-delta", type=str, default="", help="Optional starting delta ckpt (e.g. Stage 1 -> Stage 2)")
    ap.add_argument("--init-stream-state", type=str, default="", help="Optional delta_meta.json path to advance shard stream (e.g. Stage 3 skips Stage 1 Wave-1 shards)")
    ap.add_argument("--domain-balance", choices=["50_50", "natural"], default="50_50")

    # Stage 1 hyperparams (15M tok default: 58 steps x 262,144 tok)
    ap.add_argument("--s1-steps", type=int, default=58)
    ap.add_argument("--s1-warmup", type=int, default=6)
    ap.add_argument("--s1-router-freeze", type=int, default=10)
    ap.add_argument("--s1-latent-lr", type=float, default=1.0e-5)
    ap.add_argument("--s1-ue4m3-lr", type=float, default=1.5e-4, help="Separate LR for 21.27B UE4M3 g=128 scales (needs ~1e-4 to cross 3-bit mantissa grid)")
    ap.add_argument("--s1-coupled-lr", type=float, default=1.0e-4, help="Separate LR for 82,432 FP32 coupled 5-scales")
    ap.add_argument("--s1-attn-lr", type=float, default=5.0e-6)
    ap.add_argument("--s1-router-lr", type=float, default=2.0e-6)
    ap.add_argument("--s1-dsa-lr", type=float, default=5.0e-6)
    ap.add_argument("--s1-res-lr", type=float, default=2.5e-6)
    ap.add_argument("--s1-kda-decay-lr", type=float, default=1.0e-6)

    # Stage 2 hyperparams (Full Zero-Shortcut K=4 Voronoi-Interior ParetoQ: 100M tok across 23 K=4 blocks)
    ap.add_argument("--s2-block-k", type=int, default=4)
    ap.add_argument("--s2-block-indices", type=str, default="", help="Optional subset of canonical block indices (e.g. '0,2,4,...,22' or '0-11') for 2-box parallel Stage 2")
    ap.add_argument("--s2-steps-per-block", type=int, default=16, help="Fallback base steps when --s2-total-tokens=0")
    ap.add_argument("--s2-total-tokens", type=int, default=100_000_000, help="Total Stage 2 token budget across active K=4 blocks (0 = use --s2-steps-per-block)")
    ap.add_argument("--s2-min-block-tokens", type=int, default=2_621_440)
    ap.add_argument("--s2-max-block-tokens", type=int, default=6_291_456)
    ap.add_argument("--s2-long-frac", type=float, default=0.85, help="8K vs 4K step ratio in Stage 2 (matches 85/15 Wave 2+3 corpus)")
    ap.add_argument("--s2-paretoq-lr", type=float, default=4.0e-5)
    ap.add_argument("--s2-ue4m3-lr", "--s2-scale-lr", dest="s2_ue4m3_lr", type=float, default=4.0e-3, help="UE4M3 g=128 scale LR in Stage 2 (4e-3 clears E4M3 mantissa step!)")
    ap.add_argument("--s2-coupled-lr", type=float, default=3.0e-5, help="Separate FP32 coupled 5-scale LR in Stage 2")
    ap.add_argument("--s2-latent-lr", type=float, default=5.0e-6)
    ap.add_argument("--s2-voronoi-tau", type=float, default=0.75)
    ap.add_argument("--s2-asst-weight", type=float, default=1.5, help="Per-sequence mean-normalized XTML assistant span weight in Stage 2 (1.0 disables)")
    ap.add_argument("--s2-no-voronoi-init", action="store_true", help="Disable Voronoi-clamped continuous residual init (fallback to center-of-cell init)")
    ap.add_argument("--s2-z-lattice", action="store_true", help="Scale-decoupled unit E8 lattice-coordinate z_master (z_0=q_LDLQ, W_hat=Q_E8(z)*s, grad_z=grad_W_hat*s)")
    ap.add_argument("--s2-cpu-offload-opt", action="store_true", help="Offload Stage 2 ParetoQ 8-bit AdamW moments (m_q,m_s,v_q,v_s) to pinned Host RAM (-6.95 GiB/active layer, unlocks K=8!)")
    ap.add_argument("--s2-cpu-offload-grad", action="store_true", help="Offload Stage 2 ParetoQ master gradients to pinned Host RAM via post-accumulate hook (-6.89 GiB/active layer, unlocks K=12!)")
    ap.add_argument("--s2-smoke-steps", type=int, default=0, help="If >0, override active Stage 2 block step count to N for fast G2a throughput/HBM smoke benchmarks (e.g. N=2)")
    ap.add_argument("--s2-min-host-ram-gib", type=float, default=250.0, help="Hard pre-step Host MemAvailable floor (GiB) aborting cleanly BEFORE opt_b.step() if breached")
    ap.add_argument("--s2-sensitivity-json", type=str, default="", help="Optional explicit path to MC-Fisher stage1_block_sensitivity.json")

    # Stage 3 hyperparams (Full Zero-Shortcut default: 40 steps = 10.5M tok; Steps 1..16 BF16 -> best_bf16, Steps 17..40 Opt B++ STE!)
    ap.add_argument("--s3-steps", type=int, default=40)
    ap.add_argument("--s3-warmup", type=int, default=4)
    ap.add_argument("--s3-latent-lr", type=float, default=3.0e-6)
    ap.add_argument("--s3-ue4m3-lr", type=float, default=1.5e-3)
    ap.add_argument("--s3-coupled-lr", type=float, default=3.0e-5)
    ap.add_argument("--s3-attn-lr", type=float, default=1.5e-6)
    ap.add_argument("--s3-router-lr", type=float, default=5.0e-7)
    ap.add_argument("--s3-dsa-lr", type=float, default=2.0e-6)
    ap.add_argument("--s3-res-lr", type=float, default=1.0e-6)
    ap.add_argument("--s3-kda-decay-lr", type=float, default=3.0e-7)
    ap.add_argument("--s3-mxfp4-start-step", type=int, default=17, help="Step to enable Stage 3 Opt B++ dense QAT STE (-1 disables; 17 = Steps 1..16 BF16, Steps 17..40 Opt B++)")
    ap.add_argument("--s3-eval-every", type=int, default=8, help="Canary eval cadence in Stage 3 (auto-evals at BF16 freeze boundary Step 16 too)")

    # Common batching, loss weights, checkpointing
    ap.add_argument("--global-tokens", type=int, default=262144)
    ap.add_argument("--mb-8k", type=int, default=4)
    ap.add_argument("--mb-4k", type=int, default=8)
    ap.add_argument("--lambda-idx", type=float, default=0.02)
    ap.add_argument("--lambda-router", type=float, default=0.02)
    ap.add_argument("--router-aux-tau", type=float, default=0.25)
    ap.add_argument("--grad-clip", type=float, default=0.5)
    ap.add_argument("--save-every", type=int, default=15)
    ap.add_argument("--eval-every", type=int, default=20)
    ap.add_argument("--no-grad-checkpoint", action="store_true")
    ap.add_argument("--cpu-offload-ckpt", action="store_true", help="Offload per-layer checkpoint boundaries to pinned Host RAM (unlocks mb=2..4!)")
    ap.add_argument("--no-8bit-adam", action="store_true")
    ap.add_argument("--eval-full-at-end", action="store_true")
    ap.add_argument("--skip-step0-eval", action="store_true", help="Skip Step 0 canary eval when baseline is already measured")
    ap.add_argument("--init-best-score", type=float, default=float("inf"), help="Initial best composite score when --skip-step0-eval is set")
    args = ap.parse_args()

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))

    if world_size > 1:
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        dist.init_process_group(backend=backend)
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

    out_root = Path(args.out_dir)
    if rank == 0:
        out_root.mkdir(parents=True, exist_ok=True)
        (out_root / "config_run.json").write_text(json.dumps(vars(args), indent=2) + "\n")
    if world_size > 1:
        dist.barrier()

    cfg = Kimi31Config.from_model_dir(Path(args.model_dir))
    model = Kimi31E8QADModel(
        cfg, tp_group=tp_group, tp_rank=rank, tp_size=world_size, use_sglang_kda_eval=True
    ).to(device)
    model.load_base_non_routed_weights(Path(args.model_dir), device, absorb_hadamard_on_load=True)
    model.load_encoded_e8_dir(Path(args.encoded_dir), device)
    if args.init_delta:
        model.load_delta_checkpoint(Path(args.init_delta), device)

    shard_stream = SparseTeacherShardStream(args.teacher_dir, domain_balance=args.domain_balance)
    if args.init_stream_state:
        sp = Path(args.init_stream_state)
        if sp.is_dir():
            sp = (sp / "step_meta.json") if (sp / "step_meta.json").is_file() else (sp / "delta_meta.json")
        if sp.is_file():
            smeta = json.loads(sp.read_text())
            ss = smeta.get("stream_state", smeta)
            if isinstance(ss, dict) and "draw_idx" in ss:
                shard_stream.load_state_dict(ss)
                if rank == 0:
                    print(f"[STREAM-INIT] Loaded shard stream state from {sp}: {shard_stream.state_dict()}", flush=True)
    sealed_dir = Path(args.sealed_dir) if args.sealed_dir else None
    use_ckpt = not args.no_grad_checkpoint
    use_8b = not args.no_8bit_adam

    sens_path = Path(args.s2_sensitivity_json) if args.s2_sensitivity_json else (out_root / "stage1" / "stage1_block_sensitivity.json")
    s2_committed = out_root / "stage2_committed"

    if args.stage in ("stage1", "all"):
        run_global_qad_stage(
            model,
            shard_stream,
            stage_name="STAGE1",
            out_dir=out_root / "stage1",
            sealed_dir=sealed_dir,
            device=device,
            tp_rank=rank,
            tp_size=world_size,
            tp_group=tp_group,
            max_steps=args.s1_steps,
            warmup_steps=args.s1_warmup,
            router_freeze_steps=args.s1_router_freeze,
            global_tokens=args.global_tokens,
            mb_seqs_8k=args.mb_8k,
            mb_seqs_4k=args.mb_4k,
            latent_scale_lr=args.s1_latent_lr,
            ue4m3_scale_lr=args.s1_ue4m3_lr,
            coupled_scale_lr=args.s1_coupled_lr,
            attn_lr=args.s1_attn_lr,
            router_lr=args.s1_router_lr,
            dsa_lr=args.s1_dsa_lr,
            attn_res_norm_lr=args.s1_res_lr,
            kda_decay_lr=args.s1_kda_decay_lr,
            min_lr_ratio=0.2,
            lambda_idx=args.lambda_idx,
            lambda_router=args.lambda_router,
            router_aux_tau=args.router_aux_tau,
            grad_clip=args.grad_clip,
            save_every_steps=args.save_every,
            eval_every_steps=args.eval_every,
            mxfp4_dense_start_step=-1,
            use_checkpoint=use_ckpt,
            cpu_offload_ckpt=args.cpu_offload_ckpt,
            use_8bit_adam=use_8b,
            skip_step0_eval=args.skip_step0_eval,
            init_best_score=args.init_best_score,
        )
        compute_stage1_block_sensitivity(
            model,
            shard_stream,
            block_k=args.s2_block_k,
            device=device,
            tp_rank=rank,
            tp_size=world_size,
            tp_group=tp_group,
            out_path=sens_path,
        )

    if args.stage in ("stage2", "all"):
        run_stage2_blockwise_paretoq(
            model,
            shard_stream,
            encoded_init_dir=Path(args.encoded_dir),
            committed_dir=s2_committed,
            sealed_dir=sealed_dir,
            sensitivity_json=sens_path if sens_path.is_file() else None,
            device=device,
            tp_rank=rank,
            tp_size=world_size,
            tp_group=tp_group,
            model_dir=Path(args.model_dir),
            block_k=args.s2_block_k,
            block_indices=args.s2_block_indices or None,
            base_steps_per_block=args.s2_steps_per_block,
            total_tokens=args.s2_total_tokens,
            min_block_tokens=args.s2_min_block_tokens,
            max_block_tokens=args.s2_max_block_tokens,
            long_frac=args.s2_long_frac,
            global_tokens=args.global_tokens,
            mb_seqs_8k=args.mb_8k,
            mb_seqs_4k=args.mb_4k,
            paretoq_lr=args.s2_paretoq_lr,
            scale_lr=args.s2_ue4m3_lr,
            coupled_lr=args.s2_coupled_lr,
            latent_lr=args.s2_latent_lr,
            voronoi_tau=args.s2_voronoi_tau,
            asst_weight=args.s2_asst_weight,
            use_voronoi_init=not args.s2_no_voronoi_init,
            use_z_lattice=args.s2_z_lattice,
            grad_clip=args.grad_clip,
            use_checkpoint=use_ckpt,
            cpu_offload_ckpt=args.cpu_offload_ckpt,
            cpu_offload_opt=args.s2_cpu_offload_opt,
            cpu_offload_grad=args.s2_cpu_offload_grad,
            smoke_steps=args.s2_smoke_steps,
            min_host_ram_gib=args.s2_min_host_ram_gib,
            use_8bit_adam=use_8b,
        )

    if args.stage in ("stage3", "all"):
        run_global_qad_stage(
            model,
            shard_stream,
            stage_name="STAGE3",
            out_dir=out_root / "stage3",
            sealed_dir=sealed_dir,
            device=device,
            tp_rank=rank,
            tp_size=world_size,
            tp_group=tp_group,
            max_steps=args.s3_steps,
            warmup_steps=args.s3_warmup,
            router_freeze_steps=0,
            global_tokens=args.global_tokens,
            mb_seqs_8k=args.mb_8k,
            mb_seqs_4k=args.mb_4k,
            latent_scale_lr=args.s3_latent_lr,
            ue4m3_scale_lr=args.s3_ue4m3_lr,
            coupled_scale_lr=args.s3_coupled_lr,
            attn_lr=args.s3_attn_lr,
            router_lr=args.s3_router_lr,
            dsa_lr=args.s3_dsa_lr,
            attn_res_norm_lr=args.s3_res_lr,
            kda_decay_lr=args.s3_kda_decay_lr,
            min_lr_ratio=1.0 / 60.0,
            lambda_idx=args.lambda_idx,
            lambda_router=args.lambda_router,
            router_aux_tau=args.router_aux_tau,
            grad_clip=args.grad_clip,
            save_every_steps=args.save_every,
            eval_every_steps=args.s3_eval_every,
            mxfp4_dense_start_step=args.s3_mxfp4_start_step,
            use_checkpoint=use_ckpt,
            cpu_offload_ckpt=args.cpu_offload_ckpt,
            use_8bit_adam=use_8b,
            skip_step0_eval=args.skip_step0_eval,
            init_best_score=args.init_best_score,
        )

        if args.eval_full_at_end and sealed_dir is not None and (sealed_dir / "windows-8192.json").is_file():
            model.eval()
            ev_full = run_sealed_eval_kimi31(
                model, sealed_dir, device=device, tp_rank=rank, tp_size=world_size, tp_group=tp_group,
                full_suite=True, include_2k=True,
            )
            if rank == 0 and ev_full:
                fp = out_root / "stage3" / "eval_full_128_512_final.json"
                fp.write_text(json.dumps(ev_full, indent=2) + "\n")
                os.chmod(fp, 0o644)
                w8 = ev_full["windows_8192"]
                c2 = ev_full.get("cuts_2048", {})
                print(
                    f"[FINAL FULL 128x8K + 512x2K] 8K={w8['mean_kld']:.6f} eq11={w8['equal_11_domain_kld']:.6f} ({w8['top1_pct']:.2f}%) "
                    f"| 2K={c2.get('mean_kld', float('nan')):.6f} ({c2.get('top1_pct', float('nan')):.2f}%)"
                    f"{_fmt_span_diag(w8)}",
                    flush=True,
                )

    shard_stream.close()
    if world_size > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
