#!/usr/bin/env python3
"""Bit-exact Option-C incremental KV + KDA + DSA decode engine for Kimi-K3.1-Pro E8 Opt B++.

Operates directly on a loaded `Kimi31E8QADModel` (`stage3/best` `1.148 bpw` E8 routed experts
with `FWHT_TP5`, `NVFP4-4/6 W4A16`, `MXFP8 W8A16`, and BF16/FP32 protected projections) without
mutating `kimi31_e8_modules.py` or introducing any repack/quantization mismatch.

Key components:
  1. `bake_opt_bpp_weights_inplace(model)`: Pre-quantizes all `Opt B++` dense projections once
     at load time (`NVFP4-4/6 g=16` on KDA `q/k/v/o` + shared experts + L0 dense MLP; `MXFP8
     g=32` on KDA `g_proj`, MLA `q_a/kv_a/q_b/g/o`, MoE `routed_expert_{down,up}_proj`; pure
     BF16/FP32 preserved on KDA `f_a/f_b/b_proj`, MLA `kv_b_proj`, DSA indexers, routers,
     norms, and `AttnRes`) and snaps E8 `w13/w2` scales to exact UE4M3 — 0.0 bit-exact with
     `model.set_mxfp4_dense_ste(True)` while eliminating per-token weight re-quantization.
  2. `Stage4DecodeCache`: Pre-allocated per-batch incremental state for:
       - 69 KDA layers: FP32 recurrent state `S [B, H_loc, D, D]` + causal conv1d state
         `[B, C_loc, K-1]` for `q, k, v` (~6.9 GiB/GPU at B=128).
       - 24 MLA+DSA layers: compressed latent `kv_lat [B, max_seq, 512]` + NoPE `k_rope
         [B, max_seq, 64]` + LayerNormed DSA indexer key `idx_k [B, max_seq, 128]` (~33 GiB/GPU
         at B=128, max_seq=8192).
       - Exact weight-absorbed MLA decode (`W_UK` absorbed into `q_nope`, `W_UV` applied after
         latent V mixing) with unified dense (`<= index_topk`) and sparse top-k (`> index_topk`)
         causal DSA selection over mixed-length sequences in the same batch.
       - 8-anchor `AttnRes` depth skips computed identically across layer depth per token.
  3. `prefill_into_cache` + `decode_step` + `sample_next_tokens`: Variable-length right-padded
     batched prefill (strictly masked so padding never perturbs KDA state, conv1d state, or
     MLA/DSA cache), concurrent TP=8 batched decode, and exact temperature + nucleus (`top_p`)
     sampling synchronized from TP rank 0.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

from kimi31_e8_modules import (
    Kimi31Config,
    Kimi31E8QADModel,
    Kimi31KDAAttention,
    Kimi31MLADSAAttention,
    kda_safe_gate,
    quantize_mxfp8_weight,
    quantize_nvfp4_four_six_weight,
    rms_norm_canonical,
    tp_all_reduce,
    tp_copy,
    ue4m3_decode_bytes,
    ue4m3_encode_bytes,
)


# ---------------------------------------------------------------------------
# 1. Exact One-Time Opt B++ Weight Baking (0.0 Bit-Exact vs On-the-Fly STE)
# ---------------------------------------------------------------------------


@torch.no_grad()
def bake_opt_bpp_weights_inplace(model: Kimi31E8QADModel) -> dict[str, int]:
    """Pre-quantize all Opt B++ dense linear weights in-place and disable per-step STE overhead.

    Matches `Kimi31E8QADModel` with `set_mxfp4_dense_ste(True)` bit-for-bit during `no_grad()`
    inference while avoiding repeated weight quantization on every decode token.
    """
    n_nvfp4 = 0
    n_mxfp8 = 0
    n_ue4m3 = 0

    for layer in model.layers:
        sa = layer.self_attn
        if not layer.is_dsa:
            # KDA: q/k/v/o -> NVFP4-4/6 W4A16; g_proj -> MXFP8 W8A16; f_a/f_b/b_proj -> pure BF16!
            for p in (sa.q_proj, sa.k_proj, sa.v_proj, sa.o_proj):
                p.data.copy_(quantize_nvfp4_four_six_weight(p.data, group_size=16).to(p.dtype))
                n_nvfp4 += 1
            sa.g_proj.data.copy_(quantize_mxfp8_weight(sa.g_proj.data, group_size=32).to(sa.g_proj.dtype))
            n_mxfp8 += 1
        else:
            # MLA: q_a/kv_a/q_b/g/o -> MXFP8 W8A16; kv_b_proj & DSA indexer -> pure BF16!
            for p in (sa.q_a_proj, sa.kv_a_proj_with_mqa, sa.q_b_proj, sa.g_proj, sa.o_proj):
                p.data.copy_(quantize_mxfp8_weight(p.data, group_size=32).to(p.dtype))
                n_mxfp8 += 1

        if not layer.is_moe:
            # Layer 0 dense SiTU MLP -> NVFP4-4/6 W4A16
            for p in (layer.mlp.gate_proj, layer.mlp.up_proj, layer.mlp.down_proj):
                p.data.copy_(quantize_nvfp4_four_six_weight(p.data, group_size=16).to(p.dtype))
                n_nvfp4 += 1
        else:
            moe = layer.mlp
            # MoE routed latent down/up -> MXFP8 W8A16; shared experts -> NVFP4-4/6 W4A16
            for p in (moe.routed_expert_down_proj, moe.routed_expert_up_proj):
                p.data.copy_(quantize_mxfp8_weight(p.data, group_size=32).to(p.dtype))
                n_mxfp8 += 1
            for p in (
                moe.shared_experts.gate_proj,
                moe.shared_experts.up_proj,
                moe.shared_experts.down_proj,
            ):
                p.data.copy_(quantize_nvfp4_four_six_weight(p.data, group_size=16).to(p.dtype))
                n_nvfp4 += 1
            # Snap FP32 UE4M3 master scales to exact UE4M3 grid
            moe.w13_scales.data.copy_(ue4m3_decode_bytes(ue4m3_encode_bytes(moe.w13_scales.data), moe.w13_scales.dtype))
            moe.w2_scales.data.copy_(ue4m3_decode_bytes(ue4m3_encode_bytes(moe.w2_scales.data), moe.w2_scales.dtype))
            n_ue4m3 += 2

    model.set_mxfp4_dense_ste(False)
    return {"nvfp4_baked": n_nvfp4, "mxfp8_baked": n_mxfp8, "ue4m3_snapped": n_ue4m3}


# ---------------------------------------------------------------------------
# 2. Exact Chunked + Single-Step KDA Recurrence Helpers
# ---------------------------------------------------------------------------


@torch.no_grad()
def chunk_kda_prefill_with_state(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: float,
    *,
    valid_lens: Optional[torch.Tensor] = None,
    chunk_size: int = 16,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact midpoint-factorized chunked KDA prefill returning `(output [B, T, H, D], final_S [B, H, D, D] FP32)`.

    When `valid_lens` (`[B]` int64) is provided for right-padded prompts, forces `g = 0.0` and
    `beta = 0.0` at every padded position `t >= valid_lens[b]`, freezing `S[b]` bit-for-bit at
    the exact last prompt token `valid_lens[b] - 1`.
    """
    B, T, H, D = q.shape
    g_f = g.float()
    beta_f = beta.float()
    if valid_lens is not None:
        t_idx = torch.arange(T, device=q.device).unsqueeze(0)  # [1, T]
        v_mask = t_idx < valid_lens.to(device=q.device).unsqueeze(1)  # [B, T]
        g_f = torch.where(v_mask.unsqueeze(-1).unsqueeze(-1), g_f, torch.zeros_like(g_f))
        beta_f = torch.where(v_mask.unsqueeze(-1), beta_f, torch.zeros_like(beta_f))

    C = min(chunk_size, 16)
    pad = (C - (T % C)) % C
    if pad > 0:
        q = F.pad(q, (0, 0, 0, 0, 0, pad))
        k = F.pad(k, (0, 0, 0, 0, 0, pad))
        v = F.pad(v, (0, 0, 0, 0, 0, pad))
        g_f = F.pad(g_f, (0, 0, 0, 0, 0, pad))
        beta_f = F.pad(beta_f, (0, 0, 0, pad))
    T_pad = q.shape[1]
    NC = T_pad // C

    qc = (q.float() * scale).transpose(1, 2).reshape(B, H, NC, C, D)
    kc = k.float().transpose(1, 2).reshape(B, H, NC, C, D)
    vc = v.float().transpose(1, 2).reshape(B, H, NC, C, D)
    gc = g_f.transpose(1, 2).reshape(B, H, NC, C, D)
    bc = beta_f.transpose(1, 2).reshape(B, H, NC, C)

    G = torch.cumsum(gc, dim=-2)  # [B, H, NC, C, D]
    m = G[:, :, :, C // 2 : C // 2 + 1, :]
    E_pos = torch.exp(G - m)
    E_neg = torch.exp(m - G)
    exp_G = torch.exp(G.clamp(max=0.0))

    kb = kc * bc.unsqueeze(-1)
    vb = vc * bc.unsqueeze(-1)

    strict_lo = torch.tril(torch.ones((C, C), dtype=torch.bool, device=q.device), diagonal=-1)
    causal_lo = torch.tril(torch.ones((C, C), dtype=torch.bool, device=q.device), diagonal=0)
    eye_c = torch.eye(C, dtype=torch.float32, device=q.device)

    A_kk = torch.matmul(kb * E_pos, (kc * E_neg).transpose(-1, -2)).masked_fill(~strict_lo, 0.0)
    L = eye_c + A_kk
    rhs = torch.cat([kb * exp_G, vb], dim=-1)
    sol = torch.linalg.solve_triangular(L, rhs, upper=False, unitriangular=True)
    W, U = sol.split(D, dim=-1)

    A_qk = torch.matmul(qc * E_pos, (kc * E_neg).transpose(-1, -2)).masked_fill(~causal_lo, 0.0)
    G_last = G[:, :, :, -1:, :]
    exp_G_last = torch.exp(G_last.clamp(max=0.0)).squeeze(-2)  # [B, H, NC, D]
    k_dec = kc * torch.exp((G_last - G).clamp(max=0.0))        # [B, H, NC, C, D]
    q_exp = qc * exp_G

    S = torch.zeros((B, H, D, D), dtype=torch.float32, device=q.device)
    v_news: list[torch.Tensor] = []
    o_inters: list[torch.Tensor] = []
    for ci in range(NC):
        vn = U[:, :, ci] - torch.matmul(W[:, :, ci], S)
        v_news.append(vn)
        o_inters.append(torch.matmul(q_exp[:, :, ci], S))
        S = S * exp_G_last[:, :, ci].unsqueeze(-1) + torch.matmul(k_dec[:, :, ci].transpose(-1, -2), vn)
    v_new = torch.stack(v_news, dim=2)
    o_inter = torch.stack(o_inters, dim=2)
    o_all = o_inter + torch.matmul(A_qk, v_new)
    o_all = o_all.reshape(B, H, T_pad, D)[:, :, :T, :].transpose(1, 2).contiguous()
    return o_all.to(q.dtype), S


@torch.no_grad()
def step_kda_recurrent(
    q_t: torch.Tensor,      # [B, H, D]
    k_t: torch.Tensor,      # [B, H, D]
    v_t: torch.Tensor,      # [B, H, D]
    g_t: torch.Tensor,      # [B, H, D] FP32 in (lower_bound, 0)
    beta_t: torch.Tensor,   # [B, H] FP32 in (0, 1)
    scale: float,
    state_S: torch.Tensor,  # [B, H, D, D] FP32 (updated in-place!)
    active_mask: Optional[torch.Tensor] = None,  # [B] bool
) -> torch.Tensor:
    """Exact single-token KDA delta-rule recurrence step matching `chunk_kda_differentiable`."""
    qf = q_t.float() * scale
    kf = k_t.float()
    vf = v_t.float()
    gf = g_t.float()
    bf = beta_t.float()

    if active_mask is not None:
        am_b = active_mask.to(device=q_t.device)
        gf = torch.where(am_b.view(-1, 1, 1), gf, torch.zeros_like(gf))
        bf = torch.where(am_b.view(-1, 1), bf, torch.zeros_like(bf))

    state_S.mul_(torch.exp(gf.clamp(max=0.0)).unsqueeze(-1))
    v_pred = torch.einsum("bhd,bhdv->bhv", kf, state_S)
    delta = bf.unsqueeze(-1) * (vf - v_pred)
    state_S.add_(torch.einsum("bhd,bhv->bhdv", kf, delta))
    o_t = torch.einsum("bhd,bhdv->bhv", qf, state_S)
    return o_t.to(q_t.dtype)


def _extract_last_conv_state(
    x_pre: torch.Tensor,         # [B, T, C]
    conv_k_minus_1: int,
    valid_lens: Optional[torch.Tensor] = None,  # [B] int64
) -> torch.Tensor:
    """Extract exact FP32 pre-conv history `[B, C, K-1]` ending at `valid_lens[b]` (left-zero-padded)."""
    B, T, C = x_pre.shape
    km1 = conv_k_minus_1
    out = torch.zeros((B, C, km1), dtype=torch.float32, device=x_pre.device)
    if km1 <= 0 or T == 0:
        return out
    xf = x_pre.float()
    if valid_lens is None:
        take = min(T, km1)
        out[:, :, km1 - take :].copy_(xf[:, T - take : T, :].transpose(1, 2))
        return out
    lens = valid_lens.tolist()
    for b, lb in enumerate(lens):
        lb_i = min(max(int(lb), 0), T)
        take = min(lb_i, km1)
        if take > 0:
            out[b, :, km1 - take :].copy_(xf[b, lb_i - take : lb_i, :].transpose(0, 1))
    return out


def _step_causal_conv1d_silu(
    x_t: torch.Tensor,          # [B, C]
    conv_state: torch.Tensor,   # [B, C, K-1] FP32 (updated in-place!)
    weight: torch.Tensor,       # [C, 1, K] FP32
    active_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Exact single-token causal depthwise conv1d + SiLU matching `_causal_conv1d_silu`."""
    B, C = x_t.shape
    K = int(weight.shape[-1])
    km1 = K - 1
    xf = x_t.float()
    w = weight.float().squeeze(1)  # [C, K]
    # y = sum_{j=0}^{K-2} state[:, :, j] * w[:, j] + xf * w[:, K-1]
    if km1 > 0:
        y = (conv_state * w[:, :km1].unsqueeze(0)).sum(dim=-1) + xf * w[:, km1].unsqueeze(0)
        if active_mask is None:
            if km1 > 1:
                conv_state[:, :, :-1].copy_(conv_state[:, :, 1:].clone())
            conv_state[:, :, -1].copy_(xf)
        else:
            am = active_mask.to(device=x_t.device).view(B, 1, 1)
            new_state = (
                torch.cat((conv_state[:, :, 1:], xf.unsqueeze(-1)), dim=-1)
                if km1 > 1
                else xf.unsqueeze(-1)
            )
            conv_state.copy_(torch.where(am, new_state, conv_state))
    else:
        y = xf * w[:, 0].unsqueeze(0)
    return F.silu(y).to(x_t.dtype)


# ---------------------------------------------------------------------------
# 3. Unified Pre-Allocated KV + KDA + DSA Decode Cache
# ---------------------------------------------------------------------------


@dataclass
class Stage4DecodeCache:
    """Pre-allocated batched incremental cache across all 69 KDA + 24 MLA/DSA layers."""

    batch_size: int
    max_seq_len: int
    device: torch.device
    act_dtype: torch.dtype
    seq_lens: torch.Tensor  # [B] int64
    kda_state: dict[int, torch.Tensor] = field(default_factory=dict)       # layer -> [B, H_loc, D, D] FP32
    kda_q_conv: dict[int, torch.Tensor] = field(default_factory=dict)      # layer -> [B, C_loc, K-1] FP32
    kda_k_conv: dict[int, torch.Tensor] = field(default_factory=dict)      # layer -> [B, C_loc, K-1] FP32
    kda_v_conv: dict[int, torch.Tensor] = field(default_factory=dict)      # layer -> [B, C_loc, K-1] FP32
    mla_kv_lat: dict[int, torch.Tensor] = field(default_factory=dict)      # layer -> [B, max_seq, kv_lora_rank]
    mla_k_rope: dict[int, torch.Tensor] = field(default_factory=dict)      # layer -> [B, max_seq, qk_rope_head_dim]
    mla_idx_k: dict[int, torch.Tensor] = field(default_factory=dict)       # layer -> [B, max_seq, index_head_dim]

    @classmethod
    def allocate(
        cls,
        model: Kimi31E8QADModel,
        batch_size: int,
        max_seq_len: int,
        device: torch.device,
        act_dtype: Optional[torch.dtype] = None,
    ) -> "Stage4DecodeCache":
        cfg = model.cfg
        dt = act_dtype if act_dtype is not None else model.embed_tokens.dtype
        km1 = max(int(cfg.kda_conv_kernel) - 1, 0)
        cache = cls(
            batch_size=int(batch_size),
            max_seq_len=int(max_seq_len),
            device=torch.device(device),
            act_dtype=dt,
            seq_lens=torch.zeros((batch_size,), dtype=torch.int64, device=device),
        )
        for layer in model.layers:
            l = layer.layer_idx
            sa = layer.self_attn
            if not layer.is_dsa:
                cache.kda_state[l] = torch.zeros(
                    (batch_size, sa.local_heads, sa.head_dim, sa.head_dim), dtype=torch.float32, device=device
                )
                cache.kda_q_conv[l] = torch.zeros((batch_size, sa.local_proj, km1), dtype=torch.float32, device=device)
                cache.kda_k_conv[l] = torch.zeros((batch_size, sa.local_proj, km1), dtype=torch.float32, device=device)
                cache.kda_v_conv[l] = torch.zeros((batch_size, sa.local_proj, km1), dtype=torch.float32, device=device)
            else:
                cache.mla_kv_lat[l] = torch.zeros(
                    (batch_size, max_seq_len, cfg.kv_lora_rank), dtype=dt, device=device
                )
                cache.mla_k_rope[l] = torch.zeros(
                    (batch_size, max_seq_len, cfg.qk_rope_head_dim), dtype=dt, device=device
                )
                cache.mla_idx_k[l] = torch.zeros(
                    (batch_size, max_seq_len, cfg.index_head_dim), dtype=dt, device=device
                )
        return cache

    def reset(self) -> None:
        self.seq_lens.zero_()
        for d in (self.kda_state, self.kda_q_conv, self.kda_k_conv, self.kda_v_conv):
            for t in d.values():
                t.zero_()

    def memory_gib(self) -> float:
        tot = int(self.seq_lens.numel() * self.seq_lens.element_size())
        for d in (
            self.kda_state,
            self.kda_q_conv,
            self.kda_k_conv,
            self.kda_v_conv,
            self.mla_kv_lat,
            self.mla_k_rope,
            self.mla_idx_k,
        ):
            for t in d.values():
                tot += int(t.numel() * t.element_size())
        return float(tot) / float(1024 ** 3)


# ---------------------------------------------------------------------------
# 4. Exact Cached Layer Forward: Prefill & Single-Token Decode
# ---------------------------------------------------------------------------


@torch.no_grad()
def _kda_prefill_layer(
    sa: Kimi31KDAAttention,
    x: torch.Tensor,            # [b, T, H]
    cache: Stage4DecodeCache,
    slots: slice,
    valid_lens: torch.Tensor,   # [b] int64
) -> torch.Tensor:
    B, T, _ = x.shape
    l = sa.layer_idx
    x_tp = tp_copy(x, sa.tp_group, sa.tp_size)
    ste = sa.mxfp4_dense_ste
    # Note: after bake_opt_bpp_weights_inplace, ste=False so F.linear runs directly on baked Opt B++ weights!
    from kimi31_e8_modules import linear_maybe_mxfp8_ste, linear_maybe_nvfp4_ste

    q_pre = linear_maybe_nvfp4_ste(x_tp, sa.q_proj, ste)
    k_pre = linear_maybe_nvfp4_ste(x_tp, sa.k_proj, ste)
    v_pre = linear_maybe_nvfp4_ste(x_tp, sa.v_proj, ste)
    fa = F.linear(x, sa.f_a_proj.to(x.dtype))
    raw_g = F.linear(tp_copy(fa, sa.tp_group, sa.tp_size), sa.f_b_proj.to(x.dtype))
    raw_beta = F.linear(x_tp, sa.b_proj.to(x.dtype))
    o_gate = linear_maybe_mxfp8_ste(x_tp, sa.g_proj, ste)

    km1 = int(sa.q_conv1d.shape[-1]) - 1
    cache.kda_q_conv[l][slots].copy_(_extract_last_conv_state(q_pre, km1, valid_lens))
    cache.kda_k_conv[l][slots].copy_(_extract_last_conv_state(k_pre, km1, valid_lens))
    cache.kda_v_conv[l][slots].copy_(_extract_last_conv_state(v_pre, km1, valid_lens))

    q = sa._causal_conv1d_silu(q_pre, sa.q_conv1d).view(B, T, sa.local_heads, sa.head_dim)
    k = sa._causal_conv1d_silu(k_pre, sa.k_conv1d).view(B, T, sa.local_heads, sa.head_dim)
    v = sa._causal_conv1d_silu(v_pre, sa.v_conv1d).view(B, T, sa.local_heads, sa.head_dim)

    q = F.normalize(q.float(), p=2, dim=-1, eps=1e-6).to(x.dtype)
    k = F.normalize(k.float(), p=2, dim=-1, eps=1e-6).to(x.dtype)

    raw_g_h = raw_g.view(B, T, sa.local_heads, sa.head_dim)
    dt_b_h = sa.dt_bias.view(sa.local_heads, sa.head_dim)
    scale = sa.head_dim ** -0.5
    g_act = kda_safe_gate(raw_g_h, sa.A_log, dt_b_h, sa.cfg.kda_gate_lower_bound)
    beta = raw_beta.float().sigmoid()

    core, final_S = chunk_kda_prefill_with_state(
        q, k, v, g_act, beta, scale, valid_lens=valid_lens, chunk_size=16
    )
    cache.kda_state[l][slots].copy_(final_S)

    normed = rms_norm_canonical(core, sa.o_norm, sa.cfg.rms_norm_eps)
    gate_sig = torch.sigmoid(o_gate.float()).to(x.dtype).view(B, T, sa.local_heads, sa.head_dim)
    gated = (normed.float() * gate_sig.float()).to(x.dtype).reshape(B, T, sa.local_proj)
    out_loc = linear_maybe_nvfp4_ste(gated, sa.o_proj, ste)
    return tp_all_reduce(out_loc, sa.tp_group, sa.tp_size)


@torch.no_grad()
def _kda_decode_layer(
    sa: Kimi31KDAAttention,
    x: torch.Tensor,            # [B, 1, H]
    cache: Stage4DecodeCache,
    active_mask: Optional[torch.Tensor],
) -> torch.Tensor:
    B = int(x.shape[0])
    l = sa.layer_idx
    x2 = x.squeeze(1)  # [B, H]
    x_tp = tp_copy(x2, sa.tp_group, sa.tp_size)
    ste = sa.mxfp4_dense_ste
    from kimi31_e8_modules import linear_maybe_mxfp8_ste, linear_maybe_nvfp4_ste

    q_pre = linear_maybe_nvfp4_ste(x_tp, sa.q_proj, ste)
    k_pre = linear_maybe_nvfp4_ste(x_tp, sa.k_proj, ste)
    v_pre = linear_maybe_nvfp4_ste(x_tp, sa.v_proj, ste)
    fa = F.linear(x2, sa.f_a_proj.to(x.dtype))
    raw_g = F.linear(tp_copy(fa, sa.tp_group, sa.tp_size), sa.f_b_proj.to(x.dtype))
    raw_beta = F.linear(x_tp, sa.b_proj.to(x.dtype))
    o_gate = linear_maybe_mxfp8_ste(x_tp, sa.g_proj, ste)

    q = _step_causal_conv1d_silu(q_pre, cache.kda_q_conv[l], sa.q_conv1d, active_mask).view(B, sa.local_heads, sa.head_dim)
    k = _step_causal_conv1d_silu(k_pre, cache.kda_k_conv[l], sa.k_conv1d, active_mask).view(B, sa.local_heads, sa.head_dim)
    v = _step_causal_conv1d_silu(v_pre, cache.kda_v_conv[l], sa.v_conv1d, active_mask).view(B, sa.local_heads, sa.head_dim)

    q = F.normalize(q.float(), p=2, dim=-1, eps=1e-6).to(x.dtype)
    k = F.normalize(k.float(), p=2, dim=-1, eps=1e-6).to(x.dtype)

    raw_g_h = raw_g.view(B, 1, sa.local_heads, sa.head_dim)
    dt_b_h = sa.dt_bias.view(sa.local_heads, sa.head_dim)
    g_t = kda_safe_gate(raw_g_h, sa.A_log, dt_b_h, sa.cfg.kda_gate_lower_bound).squeeze(1)  # [B, H, D]
    beta_t = raw_beta.float().sigmoid()  # [B, H]
    scale = sa.head_dim ** -0.5

    core = step_kda_recurrent(q, k, v, g_t, beta_t, scale, cache.kda_state[l], active_mask=active_mask)  # [B, H, D]
    normed = rms_norm_canonical(core, sa.o_norm, sa.cfg.rms_norm_eps)
    gate_sig = torch.sigmoid(o_gate.float()).to(x.dtype).view(B, sa.local_heads, sa.head_dim)
    gated = (normed.float() * gate_sig.float()).to(x.dtype).reshape(B, 1, sa.local_proj)
    out_loc = linear_maybe_nvfp4_ste(gated, sa.o_proj, ste)
    return tp_all_reduce(out_loc, sa.tp_group, sa.tp_size)


@torch.no_grad()
def _mla_dsa_prefill_layer(
    sa: Kimi31MLADSAAttention,
    x: torch.Tensor,            # [b, T, H]
    cache: Stage4DecodeCache,
    slots: slice,
) -> torch.Tensor:
    """Exact MLA+DSA causal prefill populating compressed `kv_lat`, `k_rope`, and `idx_k` cache."""
    B, T, _ = x.shape
    l = sa.layer_idx
    ste = sa.mxfp4_dense_ste
    from kimi31_e8_modules import linear_maybe_mxfp8_ste

    q_a = linear_maybe_mxfp8_ste(x, sa.q_a_proj, ste)
    q_norm = rms_norm_canonical(q_a, sa.q_a_layernorm, sa.cfg.rms_norm_eps)

    kv_a = linear_maybe_mxfp8_ste(x, sa.kv_a_proj_with_mqa, ste)
    kv_lat = rms_norm_canonical(kv_a[..., : sa.cfg.kv_lora_rank], sa.kv_a_layernorm, sa.cfg.rms_norm_eps)
    k_rope_raw = kv_a[..., sa.cfg.kv_lora_rank :]  # [B, T, 64] (NoPE)

    # Always populate compressed MLA KV cache + LayerNormed DSA indexer keys for future decode steps!
    D_i = sa.cfg.index_head_dim
    ik_raw = F.linear(x, sa.idx_wk.to(x.dtype))
    ik = F.layer_norm(
        ik_raw.float(),
        (D_i,),
        sa.idx_k_norm_weight.float(),
        sa.idx_k_norm_bias.float(),
        eps=sa.cfg.rms_norm_eps,
    ).to(x.dtype)

    cache.mla_kv_lat[l][slots, :T, :].copy_(kv_lat.to(cache.act_dtype))
    cache.mla_k_rope[l][slots, :T, :].copy_(k_rope_raw.to(cache.act_dtype))
    cache.mla_idx_k[l][slots, :T, :].copy_(ik.to(cache.act_dtype))

    need_sparse = T > sa.cfg.index_topk
    idx_scores: Optional[torch.Tensor] = sa.compute_dsa_scores(x, q_norm) if need_sparse else None

    q_norm_tp = tp_copy(q_norm, sa.tp_group, sa.tp_size)
    kv_lat_tp = tp_copy(kv_lat, sa.tp_group, sa.tp_size)
    k_rope_tp = tp_copy(k_rope_raw, sa.tp_group, sa.tp_size)
    x_tp = tp_copy(x, sa.tp_group, sa.tp_size)

    q = linear_maybe_mxfp8_ste(q_norm_tp, sa.q_b_proj, ste).view(B, T, sa.local_heads, sa.qk_head_dim)
    kv_b = F.linear(kv_lat_tp, sa.kv_b_proj.to(x.dtype)).view(
        B, T, sa.local_heads, sa.cfg.qk_nope_head_dim + sa.cfg.v_head_dim
    )
    k_nope, v = kv_b.split([sa.cfg.qk_nope_head_dim, sa.cfg.v_head_dim], dim=-1)
    k_rope_exp = k_rope_tp.unsqueeze(2).expand(B, T, sa.local_heads, sa.cfg.qk_rope_head_dim)
    k = torch.cat([k_nope, k_rope_exp], dim=-1)

    qh = q.transpose(1, 2)
    kh = k.transpose(1, 2)
    vh = v.transpose(1, 2)
    scale = sa.qk_head_dim ** -0.5

    if not need_sparse:
        attn_out = F.scaled_dot_product_attention(qh, kh, vh, is_causal=True, scale=scale)
    else:
        assert idx_scores is not None
        k_sel = min(sa.cfg.index_topk, T)
        q_blk = 1024
        out_chunks: list[torch.Tensor] = []
        k_pos = torch.arange(T, device=x.device).view(1, 1, T)
        for st in range(0, T, q_blk):
            en = min(st + q_blk, T)
            q_c = qh[:, :, st:en, :]
            sc_c = idx_scores[:, st:en, :]
            topk_idx = sc_c.topk(k_sel, dim=-1).indices
            sparse_m = torch.zeros((B, en - st, T), dtype=torch.bool, device=x.device)
            sparse_m.scatter_(2, topk_idx, True)
            q_pos = torch.arange(st, en, device=x.device).view(1, en - st, 1)
            causal_m = k_pos <= q_pos
            short_rows = q_pos < sa.cfg.index_topk
            mask_c = torch.where(short_rows, causal_m, sparse_m & causal_m)
            out_chunks.append(F.scaled_dot_product_attention(q_c, kh, vh, attn_mask=mask_c.unsqueeze(1), scale=scale))
        attn_out = torch.cat(out_chunks, dim=2)

    attn_flat = attn_out.transpose(1, 2).contiguous().view(B, T, sa.local_heads * sa.cfg.v_head_dim)
    o_gate = linear_maybe_mxfp8_ste(x_tp, sa.g_proj, ste)
    gated = (attn_flat.float() * torch.sigmoid(o_gate.float()).to(x.dtype).float()).to(x.dtype)
    out_loc = linear_maybe_mxfp8_ste(gated, sa.o_proj, ste)
    return tp_all_reduce(out_loc, sa.tp_group, sa.tp_size)


@torch.no_grad()
def _mla_dsa_decode_layer(
    sa: Kimi31MLADSAAttention,
    x: torch.Tensor,            # [B, 1, H]
    cache: Stage4DecodeCache,
    active_mask: Optional[torch.Tensor],
) -> torch.Tensor:
    """Exact weight-absorbed single-token MLA + DSA decode over compressed `kv_lat`/`k_rope`/`idx_k` cache.

    Handles mixed-length sequences in the same batch seamlessly, including batches spanning both
    dense causal (`cur_len <= index_topk`) and sparse top-k DSA (`cur_len > index_topk`) regimes!
    """
    B = int(x.shape[0])
    l = sa.layer_idx
    x2 = x.squeeze(1)  # [B, H]
    ste = sa.mxfp4_dense_ste
    from kimi31_e8_modules import linear_maybe_mxfp8_ste

    q_a = linear_maybe_mxfp8_ste(x2, sa.q_a_proj, ste)
    q_norm = rms_norm_canonical(q_a, sa.q_a_layernorm, sa.cfg.rms_norm_eps)

    kv_a = linear_maybe_mxfp8_ste(x2, sa.kv_a_proj_with_mqa, ste)
    kv_lat_t = rms_norm_canonical(kv_a[..., : sa.cfg.kv_lora_rank], sa.kv_a_layernorm, sa.cfg.rms_norm_eps)  # [B, 512]
    k_rope_t = kv_a[..., sa.cfg.kv_lora_rank :]  # [B, 64]

    D_i = sa.cfg.index_head_dim
    H_i = sa.cfg.index_num_heads
    ik_raw = F.linear(x2, sa.idx_wk.to(x.dtype))
    ik_t = F.layer_norm(
        ik_raw.float(),
        (D_i,),
        sa.idx_k_norm_weight.float(),
        sa.idx_k_norm_bias.float(),
        eps=sa.cfg.rms_norm_eps,
    ).to(x.dtype)  # [B, 128]

    # Write current token into each active sequence's next cache slot `pos_b = cache.seq_lens[b]`
    b_idx = torch.arange(B, device=x.device)
    write_pos = cache.seq_lens.clamp(max=cache.max_seq_len - 1)
    if active_mask is None:
        cache.mla_kv_lat[l][b_idx, write_pos, :] = kv_lat_t.to(cache.act_dtype)
        cache.mla_k_rope[l][b_idx, write_pos, :] = k_rope_t.to(cache.act_dtype)
        cache.mla_idx_k[l][b_idx, write_pos, :] = ik_t.to(cache.act_dtype)
        cur_lens = (cache.seq_lens + 1).clamp(max=cache.max_seq_len)
    else:
        am = active_mask.to(device=x.device)
        if am.any():
            act_b = b_idx[am]
            act_p = write_pos[am]
            cache.mla_kv_lat[l][act_b, act_p, :] = kv_lat_t[am].to(cache.act_dtype)
            cache.mla_k_rope[l][act_b, act_p, :] = k_rope_t[am].to(cache.act_dtype)
            cache.mla_idx_k[l][act_b, act_p, :] = ik_t[am].to(cache.act_dtype)
        cur_lens = (cache.seq_lens + am.long()).clamp(max=cache.max_seq_len)

    max_len = max(1, int(cur_lens.max().item()))
    kv_lat_all = cache.mla_kv_lat[l][:, :max_len, :]  # [B, L, 512]
    k_rope_all = cache.mla_k_rope[l][:, :max_len, :]  # [B, L, 64]

    # Exact MLA weight absorption: split kv_b_proj [H_loc*(D_nope+D_v), D_lat] -> W_UK, W_UV (pure BF16!)
    q_norm_tp = tp_copy(q_norm, sa.tp_group, sa.tp_size)
    x_tp = tp_copy(x2, sa.tp_group, sa.tp_size)
    q = linear_maybe_mxfp8_ste(q_norm_tp, sa.q_b_proj, ste).view(B, sa.local_heads, sa.qk_head_dim)
    q_nope, q_rope = q.split([sa.cfg.qk_nope_head_dim, sa.cfg.qk_rope_head_dim], dim=-1)

    kv_b_w = sa.kv_b_proj.to(x.dtype).view(
        sa.local_heads, sa.cfg.qk_nope_head_dim + sa.cfg.v_head_dim, sa.cfg.kv_lora_rank
    )
    w_uk, w_uv = kv_b_w.split([sa.cfg.qk_nope_head_dim, sa.cfg.v_head_dim], dim=1)  # [H_loc, D, D_lat]

    # Absorb W_UK into q_nope: q_lat = q_nope @ W_UK -> [B, H_loc, D_lat]
    q_lat = torch.einsum("bhd,hdl->bhl", q_nope.float(), w_uk.float())
    q_rope_f = q_rope.float()
    scale = sa.qk_head_dim ** -0.5

    k_pos = torch.arange(max_len, device=x.device).unsqueeze(0)  # [1, L]
    valid_pos = k_pos < cur_lens.unsqueeze(1)  # [B, L]

    if max_len <= sa.cfg.index_topk:
        # All sequences in batch have cur_len <= index_topk -> exact dense causal attention
        scores = (
            torch.bmm(q_lat, kv_lat_all.float().transpose(1, 2))
            + torch.bmm(q_rope_f, k_rope_all.float().transpose(1, 2))
        ) * scale  # [B, H_loc, L]
        scores = scores.masked_fill(~valid_pos.unsqueeze(1), float("-inf"))
        probs = torch.softmax(scores, dim=-1)
        # Guard against all-masked inactive slots (seq_len == 0)
        probs = torch.nan_to_num(probs, nan=0.0)
        o_lat = torch.bmm(probs, kv_lat_all.float())  # [B, H_loc, D_lat]
    else:
        # Compute exact FP32 DSA indexer scores for new token against cached ik_all [B, L, D_i]
        iq = F.linear(q_norm, sa.idx_wq_b.to(q_norm.dtype)).view(B, H_i, D_i).float()
        iw = (F.linear(x2, sa.idx_weights_proj.to(x.dtype)) * (H_i ** -0.5)).float() * (D_i ** -0.5)  # [B, H_i]
        ik_all = cache.mla_idx_k[l][:, :max_len, :].float()  # [B, L, D_i]
        # Chunk over B if needed to cap intermediate [b_c, H_i, L] <= 128 MiB
        b_step = max(1, (32 * 1024 * 1024) // max(H_i * max_len, 1))
        sc_chunks: list[torch.Tensor] = []
        for b0 in range(0, B, b_step):
            b1 = min(b0 + b_step, B)
            dots = torch.einsum("bhd,bsd->bhs", iq[b0:b1], ik_all[b0:b1])
            sc_chunks.append((F.relu(dots) * iw[b0:b1].unsqueeze(-1)).sum(dim=1))
        sc = torch.cat(sc_chunks, dim=0)  # [B, L]
        sc = sc.masked_fill(~valid_pos, float("-inf"))

        k_sel = min(sa.cfg.index_topk, max_len)
        topk_idx = sc.topk(k_sel, dim=-1).indices  # [B, k_sel]
        valid_sel = topk_idx < cur_lens.unsqueeze(1)  # [B, k_sel]

        # Gather compressed kv_lat [B, k_sel, 512] and k_rope [B, k_sel, 64]
        kv_lat_sel = kv_lat_all.gather(1, topk_idx.unsqueeze(-1).expand(B, k_sel, sa.cfg.kv_lora_rank)).float()
        k_rope_sel = k_rope_all.gather(1, topk_idx.unsqueeze(-1).expand(B, k_sel, sa.cfg.qk_rope_head_dim)).float()

        scores = (
            torch.bmm(q_lat, kv_lat_sel.transpose(1, 2))
            + torch.bmm(q_rope_f, k_rope_sel.transpose(1, 2))
        ) * scale  # [B, H_loc, k_sel]
        scores = scores.masked_fill(~valid_sel.unsqueeze(1), float("-inf"))
        probs = torch.softmax(scores, dim=-1)
        probs = torch.nan_to_num(probs, nan=0.0)
        o_lat = torch.bmm(probs, kv_lat_sel)  # [B, H_loc, D_lat]

    # Apply W_UV to recover [B, H_loc, D_v]
    attn_out = torch.einsum("bhl,hvl->bhv", o_lat, w_uv.float()).to(x.dtype)
    attn_flat = attn_out.reshape(B, sa.local_heads * sa.cfg.v_head_dim)
    o_gate = linear_maybe_mxfp8_ste(x_tp, sa.g_proj, ste)
    gated = (attn_flat.float() * torch.sigmoid(o_gate.float()).to(x.dtype).float()).to(x.dtype).unsqueeze(1)
    out_loc = linear_maybe_mxfp8_ste(gated, sa.o_proj, ste)
    return tp_all_reduce(out_loc, sa.tp_group, sa.tp_size)


@torch.no_grad()
def _lm_head_logits_fp32(model: Kimi31E8QADModel, hidden_last: torch.Tensor) -> torch.Tensor:
    """Compute exact FP32 lm_head logits `[B, V]` gathered to rank 0 (matching `forward_full_logits_fp32`)."""
    lg_loc = F.linear(hidden_last.float(), model.lm_head.float())  # [B, V_loc]
    if model.tp_group is not None and model.tp_size > 1:
        g = [torch.empty_like(lg_loc) for _ in range(model.tp_size)]
        dist.all_gather(g, lg_loc, group=model.tp_group)
        return torch.cat(g, dim=-1) if model.tp_rank == 0 else lg_loc
    return lg_loc


@torch.no_grad()
def prefill_into_cache(
    model: Kimi31E8QADModel,
    cache: Stage4DecodeCache,
    prompt_ids_padded: torch.Tensor,  # [b_pf, T_p] int64/int32
    prompt_lens: torch.Tensor,        # [b_pf] int64
    slot_start: int = 0,
) -> torch.Tensor:
    """Run exact causal prefill on `b_pf` right-padded prompts, populating `cache[slot_start:slot_start+b_pf]`.

    Returns exact FP32 next-token logits `[b_pf, V]` (full vocab on rank 0) evaluated at each
    sequence's exact last prompt position `prompt_lens[b] - 1`.
    """
    b_pf, T_p = int(prompt_ids_padded.shape[0]), int(prompt_ids_padded.shape[1])
    assert T_p <= cache.max_seq_len, f"Prompt length {T_p} exceeds cache.max_seq_len={cache.max_seq_len}"
    slots = slice(slot_start, slot_start + b_pf)
    v_lens = prompt_lens.to(device=cache.device, dtype=torch.int64)

    prefix = model.embed(prompt_ids_padded.to(cache.device))
    prev_delta: Optional[torch.Tensor] = None
    blocks: list[torch.Tensor] = []
    size = model.cfg.attn_res_block_size

    for layer in model.layers:
        boundary = (layer.layer_idx % size) == 0
        if prev_delta is not None:
            prefix = (prefix.float() + prev_delta.float()).to(prefix.dtype)
        blocks_pre = blocks
        blocks_post = [*blocks, prefix] if boundary else blocks

        mixed_attn = layer.attn_res(prefix, blocks_pre)
        attn_in = rms_norm_canonical(mixed_attn, layer.input_layernorm, model.cfg.rms_norm_eps)

        if layer.is_dsa:
            attn_out = _mla_dsa_prefill_layer(layer.self_attn, attn_in, cache, slots)
        else:
            attn_out = _kda_prefill_layer(layer.self_attn, attn_in, cache, slots, v_lens)

        if boundary:
            prefix_post = attn_out
        else:
            prefix_post = (prefix.float() + attn_out.float()).to(prefix.dtype)

        mixed_mlp = layer.mlp_res(prefix_post, blocks_post)
        mlp_in = rms_norm_canonical(mixed_mlp, layer.post_attention_layernorm, model.cfg.rms_norm_eps)

        if layer.is_moe:
            mlp_delta, _ = layer.mlp(mlp_in)
        else:
            mlp_delta = layer.mlp(mlp_in)

        prefix, prev_delta, blocks = prefix_post, mlp_delta, blocks_post

    if prev_delta is not None:
        prefix = (prefix.float() + prev_delta.float()).to(prefix.dtype)
    final_mixed = model.output_attn_res(prefix, blocks)
    hidden = rms_norm_canonical(final_mixed, model.norm, model.cfg.rms_norm_eps)  # [b_pf, T_p, H]

    cache.seq_lens[slots].copy_(v_lens)
    b_idx = torch.arange(b_pf, device=cache.device)
    last_pos = (v_lens - 1).clamp(min=0)
    hidden_last = hidden[b_idx, last_pos, :]  # [b_pf, H]
    return _lm_head_logits_fp32(model, hidden_last)


@torch.no_grad()
def decode_step(
    model: Kimi31E8QADModel,
    cache: Stage4DecodeCache,
    input_ids_1: torch.Tensor,  # [B, 1] or [B] int64/int32
    active_mask: Optional[torch.Tensor] = None,  # [B] bool (False = frozen finished slot)
) -> torch.Tensor:
    """Advance all `B` cached sequences by 1 token, returning exact FP32 next-token logits `[B, V]` on rank 0."""
    ids = input_ids_1.to(cache.device)
    if ids.ndim == 1:
        ids = ids.unsqueeze(1)
    assert ids.shape == (cache.batch_size, 1), f"Expected [{cache.batch_size}, 1], got {tuple(ids.shape)}"

    prefix = model.embed(ids)  # [B, 1, H]
    prev_delta: Optional[torch.Tensor] = None
    blocks: list[torch.Tensor] = []
    size = model.cfg.attn_res_block_size

    for layer in model.layers:
        boundary = (layer.layer_idx % size) == 0
        if prev_delta is not None:
            prefix = (prefix.float() + prev_delta.float()).to(prefix.dtype)
        blocks_pre = blocks
        blocks_post = [*blocks, prefix] if boundary else blocks

        mixed_attn = layer.attn_res(prefix, blocks_pre)
        attn_in = rms_norm_canonical(mixed_attn, layer.input_layernorm, model.cfg.rms_norm_eps)

        if layer.is_dsa:
            attn_out = _mla_dsa_decode_layer(layer.self_attn, attn_in, cache, active_mask)
        else:
            attn_out = _kda_decode_layer(layer.self_attn, attn_in, cache, active_mask)

        if boundary:
            prefix_post = attn_out
        else:
            prefix_post = (prefix.float() + attn_out.float()).to(prefix.dtype)

        mixed_mlp = layer.mlp_res(prefix_post, blocks_post)
        mlp_in = rms_norm_canonical(mixed_mlp, layer.post_attention_layernorm, model.cfg.rms_norm_eps)

        if layer.is_moe:
            mlp_delta, _ = layer.mlp(mlp_in)
        else:
            mlp_delta = layer.mlp(mlp_in)

        prefix, prev_delta, blocks = prefix_post, mlp_delta, blocks_post

    if prev_delta is not None:
        prefix = (prefix.float() + prev_delta.float()).to(prefix.dtype)
    final_mixed = model.output_attn_res(prefix, blocks)
    hidden = rms_norm_canonical(final_mixed, model.norm, model.cfg.rms_norm_eps).squeeze(1)  # [B, H]

    # Advance sequence lengths cleanly after all 24 MLA layers have written to `cache.seq_lens`
    if active_mask is None:
        cache.seq_lens.add_(1).clamp_(max=cache.max_seq_len)
    else:
        cache.seq_lens.add_(active_mask.to(device=cache.device, dtype=torch.int64)).clamp_(max=cache.max_seq_len)

    return _lm_head_logits_fp32(model, hidden)


# ---------------------------------------------------------------------------
# 5. Exact Kimi Default Sampling (temperature=1.0, top_p=0.95, TP-Synced)
# ---------------------------------------------------------------------------


@torch.no_grad()
def sample_next_tokens(
    logits_fp32: torch.Tensor,          # [B, V] on rank 0 (ignored on rank > 0)
    *,
    temperature: float = 1.0,
    top_p: float = 0.95,
    top_k: int = 0,
    tp_rank: int = 0,
    tp_size: int = 1,
    tp_group=None,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """Sample `[B]` int64 next tokens on rank 0 with exact temperature + nucleus top-p and broadcast to TP group."""
    B = int(logits_fp32.shape[0])
    dev = logits_fp32.device
    if tp_rank == 0:
        if temperature <= 0.0:
            next_tok = logits_fp32.argmax(dim=-1).to(torch.int64)
        else:
            scaled = logits_fp32.float() / float(temperature)
            if top_k > 0 and top_k < scaled.shape[-1]:
                vals, idxs = torch.topk(scaled, k=int(top_k), dim=-1)
                probs = torch.softmax(vals, dim=-1)
                if 0.0 < top_p < 1.0:
                    cum = torch.cumsum(probs, dim=-1)
                    keep = (cum - probs) < float(top_p)
                    keep[:, 0] = True
                    probs = torch.where(keep, probs, torch.zeros_like(probs))
                    probs = probs / probs.sum(dim=-1, keepdim=True).clamp(min=1e-12)
                picked_local = torch.multinomial(probs, num_samples=1, generator=generator).squeeze(-1)
                next_tok = idxs.gather(-1, picked_local.unsqueeze(-1)).squeeze(-1).to(torch.int64)
            elif 0.0 < top_p < 1.0:
                sorted_logits, sorted_idx = torch.sort(scaled, dim=-1, descending=True)
                sorted_probs = torch.softmax(sorted_logits, dim=-1)
                cum_probs = torch.cumsum(sorted_probs, dim=-1)
                # Standard nucleus filter: retain smallest prefix whose cumulative prob >= top_p (always keep rank 0)
                remove = (cum_probs - sorted_probs) >= float(top_p)
                remove[:, 0] = False
                filtered_probs = torch.where(remove, torch.zeros_like(sorted_probs), sorted_probs)
                filtered_probs = filtered_probs / filtered_probs.sum(dim=-1, keepdim=True).clamp(min=1e-12)
                picked_sorted = torch.multinomial(filtered_probs, num_samples=1, generator=generator).squeeze(-1)
                next_tok = sorted_idx.gather(-1, picked_sorted.unsqueeze(-1)).squeeze(-1).to(torch.int64)
            else:
                probs = torch.softmax(scaled, dim=-1)
                next_tok = torch.multinomial(probs, num_samples=1, generator=generator).squeeze(-1).to(torch.int64)
    else:
        next_tok = torch.empty((B,), dtype=torch.int64, device=dev)

    if tp_group is not None and tp_size > 1:
        dist.broadcast(next_tok, src=0, group=tp_group)
    return next_tok
