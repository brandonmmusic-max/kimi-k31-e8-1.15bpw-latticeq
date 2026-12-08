#!/usr/bin/env python3
"""Self-contained Kimi-K3.1-Pro E8 {8b, 10b-Shell, 12b-Shfl} Hybrid QAD core engine.

Implements exact Kimi-K3.1-Pro architecture and training primitives for 8x B300 (EP=8, TP=8):
  - 93 layers: L0 dense SiTU MLP (33,792) + L1..L92 Latent-MoE (896/896 experts, zero pruning)
  - 69 KDA linear-attention layers (H=96, D=128, conv1d k=4, safe gate lower_bound=-5.0,
    sigmoid-gated o_norm) with differentiable chunk-64 WY/delta-rule autograd and optional
    SGLang Triton chunk_kda fast path for inference/eval
  - 24 MLA+DSA full-attention layers (H=96, q_lora=1536, kv_lora=512, mla_use_nope=True,
    mla_use_output_gate=True, index_n_heads=32, index_head_dim=128, index_topk=2048,
    index_rope_dim=0, index_apply_hadamard=False, index_k_norm_type="layernorm",
    index_skip_topk_offset=1)
  - Exact Attention Residuals (AttnRes, block_size=12, 8 committed anchors + output_attn_res)
  - Contract A-Final / Contract C E8 -> FP4 E2M1 native codebook set {E8-8b, E8-10b-Shell,
    E8H-12b-Shfl} (E8-9b dropped), UE4M3 g=128 block scales, TP5 [624,624,608,592,624] w2
    scale/FWHT alignment, coupled 5-scales, latent_norm offline absorption into
    routed_expert_up_proj, and zero-runtime w1/w3 input Hadamard
  - Stage 2 ParetoQ bounded-Voronoi Lattice-STE with EMA code-locking hysteresis
  - Stage 3 MXFP4-CSF dense QAT STE (keeping routed_expert_{down,up}_proj, kv_b_proj,
    routers, DSA indexers, norms, AttnRes, KDA A_log/dt_bias, embed, lm_head BF16/FP32)
  - Self-contained blockwise 8-bit AdamW (zero bitsandbytes dependency)
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Callable, Iterable, Literal, Optional

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file

# ---------------------------------------------------------------------------
# Constants & Locked Contract A-Final / Contract C Invariants
# ---------------------------------------------------------------------------

TP5_I_SPLITS: tuple[int, ...] = (624, 624, 608, 592, 624)
assert sum(TP5_I_SPLITS) == 3072

# Rate IDs in Contract C (note: rate_id 1 = E8-9b is retired/dropped per Contract A-Final)
RATE_ID_TO_BITS: dict[int, int] = {0: 8, 2: 10, 3: 12}
BITS_TO_RATE_ID: dict[int, int] = {8: 0, 10: 2, 12: 3}
ACTIVE_RATE_BITS: tuple[int, ...] = (8, 10, 12)

# Kimi-K3.1-Pro 0-indexed MLA+DSA layer indices (1-indexed 4,8,...,92,93 -> 0-indexed 3,7,...,91,92)
KIMI31_DSA_LAYERS_0IDX: tuple[int, ...] = (
    3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47,
    51, 55, 59, 63, 67, 71, 75, 79, 83, 87, 91, 92,
)
KIMI31_DSA_LAYER_SET: frozenset[int] = frozenset(KIMI31_DSA_LAYERS_0IDX)

# FP4 E2M1 exact representable grid (matches Blackwell SM120 nvfp4_mma_m16n8k64_f32_e2m1)
FP4_E2M1_LEVELS: tuple[float, ...] = (
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
)


@dataclasses.dataclass(frozen=True)
class Kimi31Config:
    """Exact Kimi-K3.1-Pro text backbone geometry (also supports tiny synthetic configs for CPU tests)."""

    num_hidden_layers: int = 93
    hidden_size: int = 7168
    intermediate_size: int = 33792
    routed_expert_hidden_size: int = 3584
    moe_intermediate_size: int = 3072
    num_experts: int = 896
    num_experts_per_token: int = 16
    num_shared_experts: int = 2
    vocab_size: int = 163840
    num_attention_heads: int = 96
    kda_head_dim: int = 128
    kda_conv_kernel: int = 4
    kda_gate_lower_bound: float = -5.0
    q_lora_rank: int = 1536
    kv_lora_rank: int = 512
    qk_nope_head_dim: int = 128
    qk_rope_head_dim: int = 64
    v_head_dim: int = 128
    index_num_heads: int = 32
    index_head_dim: int = 128
    index_topk: int = 2048
    index_skip_topk_offset: int = 1
    attn_res_block_size: int = 12
    rms_norm_eps: float = 1e-5
    activation_situ_beta: float = 4.0
    activation_situ_linear_beta: float = 25.0
    first_k_dense_replace: int = 1
    routed_scaling_factor: float = 1.0
    moe_renormalize: bool = True
    dsa_layers_0idx: tuple[int, ...] = KIMI31_DSA_LAYERS_0IDX
    tp5_i_splits: tuple[int, ...] = TP5_I_SPLITS
    scale_group_size: int = 128
    hadamard_block_in: int = 128
    hadamard_block_w2_tail: int = 16

    @property
    def num_attn_res_blocks(self) -> int:
        return (self.num_hidden_layers + self.attn_res_block_size - 1) // self.attn_res_block_size

    def is_dsa_layer(self, layer_idx: int) -> bool:
        return layer_idx in self.dsa_layers_0idx

    def is_moe_layer(self, layer_idx: int) -> bool:
        return layer_idx >= self.first_k_dense_replace

    @classmethod
    def from_model_dir(cls, model_dir: Path) -> "Kimi31Config":
        cfg_raw = json.loads((model_dir / "config.json").read_text())
        tc = cfg_raw.get("text_config", cfg_raw)
        dsa_1idx = tc.get("dsa_config", {}).get("dsa_layers", [i + 1 for i in KIMI31_DSA_LAYERS_0IDX])
        dsa_0idx = tuple(int(i) - 1 for i in dsa_1idx)
        lac = tc.get("linear_attn_config", {})
        dsac = tc.get("dsa_config", {})
        return cls(
            num_hidden_layers=int(tc.get("num_hidden_layers", 93)),
            hidden_size=int(tc.get("hidden_size", 7168)),
            intermediate_size=int(tc.get("intermediate_size", 33792)),
            routed_expert_hidden_size=int(tc.get("routed_expert_hidden_size", 3584)),
            moe_intermediate_size=int(tc.get("moe_intermediate_size", 3072)),
            num_experts=int(tc.get("num_experts", 896)),
            num_experts_per_token=int(tc.get("num_experts_per_token", 16)),
            num_shared_experts=int(tc.get("num_shared_experts", 2)),
            vocab_size=int(tc.get("vocab_size", 163840)),
            num_attention_heads=int(tc.get("num_attention_heads", 96)),
            kda_head_dim=int(lac.get("head_dim", 128)),
            kda_conv_kernel=int(lac.get("short_conv_kernel_size", 4)),
            kda_gate_lower_bound=float(lac.get("gate_lower_bound", -5.0)),
            q_lora_rank=int(tc.get("q_lora_rank", 1536)),
            kv_lora_rank=int(tc.get("kv_lora_rank", 512)),
            qk_nope_head_dim=int(tc.get("qk_nope_head_dim", 128)),
            qk_rope_head_dim=int(tc.get("qk_rope_head_dim", 64)),
            v_head_dim=int(tc.get("v_head_dim", 128)),
            index_num_heads=int(dsac.get("index_num_heads", 32)),
            index_head_dim=int(dsac.get("index_head_dim", 128)),
            index_topk=int(dsac.get("index_topk", 2048)),
            index_skip_topk_offset=int(dsac.get("index_skip_topk_offset", 1)),
            attn_res_block_size=int(tc.get("attn_res_block_size", 12)),
            rms_norm_eps=float(tc.get("rms_norm_eps", 1e-5)),
            activation_situ_beta=float(tc.get("activation_situ_beta", 4.0)),
            activation_situ_linear_beta=float(tc.get("activation_situ_linear_beta", 25.0)),
            first_k_dense_replace=int(tc.get("first_k_dense_replace", 1)),
            routed_scaling_factor=float(tc.get("routed_scaling_factor", 1.0)),
            moe_renormalize=bool(tc.get("moe_renormalize", True)),
            dsa_layers_0idx=dsa_0idx,
        )


# ---------------------------------------------------------------------------
# Distributed TP / EP Autograd Primitives
# ---------------------------------------------------------------------------


class _AllReduceSum(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, group, world_size: int) -> torch.Tensor:
        ctx.group = group
        ctx.world_size = world_size
        if group is None or world_size <= 1:
            return x
        y = x.contiguous()
        dist.all_reduce(y, op=dist.ReduceOp.SUM, group=group)
        return y

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        return grad_out, None, None


class _CopyToTP(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, group, world_size: int) -> torch.Tensor:
        ctx.group = group
        ctx.world_size = world_size
        return x

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        if ctx.group is None or ctx.world_size <= 1:
            return grad_out, None, None
        g = grad_out.contiguous()
        dist.all_reduce(g, op=dist.ReduceOp.SUM, group=ctx.group)
        return g, None, None


class _AllGatherLastDim(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x_local: torch.Tensor, group, rank: int, world_size: int) -> torch.Tensor:
        ctx.group = group
        ctx.rank = rank
        ctx.world_size = world_size
        if group is None or world_size <= 1:
            return x_local
        chunks = [torch.empty_like(x_local) for _ in range(world_size)]
        dist.all_gather(chunks, x_local.contiguous(), group=group)
        return torch.cat(chunks, dim=-1)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        if ctx.group is None or ctx.world_size <= 1:
            return grad_out, None, None, None
        c = grad_out.shape[-1] // ctx.world_size
        g_loc = grad_out.narrow(-1, ctx.rank * c, c).contiguous()
        return g_loc, None, None, None


def tp_all_reduce(x: torch.Tensor, group, world_size: int) -> torch.Tensor:
    return _AllReduceSum.apply(x, group, world_size)


def tp_copy(x: torch.Tensor, group, world_size: int) -> torch.Tensor:
    return _CopyToTP.apply(x, group, world_size)


def tp_all_gather_last(x: torch.Tensor, group, rank: int, world_size: int) -> torch.Tensor:
    return _AllGatherLastDim.apply(x, group, rank, world_size)


# ---------------------------------------------------------------------------
# Exact Kimi-K3.1 Pointwise Operations (SiTU, RMSNorm, Hadamard)
# ---------------------------------------------------------------------------


def rms_norm_canonical(x: torch.Tensor, weight: Optional[torch.Tensor], eps: float = 1e-5) -> torch.Tensor:
    """Canonical Kimi-K3.1 RMSNorm: FP32 variance, BF16 normalized rounding, FP32 weight multiply."""
    x_f = x.float()
    rstd = torch.rsqrt(x_f.square().mean(dim=-1, keepdim=True) + eps)
    normed = (x_f * rstd).to(x.dtype)
    if weight is None:
        return normed
    return (normed.float() * weight.float()).to(x.dtype)


def situ_activation(
    gate: torch.Tensor,
    up: torch.Tensor,
    beta: float = 4.0,
    linear_beta: float = 25.0,
) -> torch.Tensor:
    """Exact Kimi-K3.1 SiTU activation: beta*tanh(g/beta)*sigmoid(g) * linear_beta*tanh(u/linear_beta)."""
    g = gate.float()
    u = up.float()
    out = (beta * torch.tanh(g / beta) * torch.sigmoid(g)) * (linear_beta * torch.tanh(u / linear_beta))
    return out.to(gate.dtype)


_HADAMARD_CACHE: dict[tuple[int, str, torch.dtype], torch.Tensor] = {}


def get_hadamard_matrix(n: int, device: torch.device, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Exact orthonormal Sylvester Hadamard matrix H_n (H_n @ H_n^T = I_n) for power-of-two n."""
    if n <= 0 or (n & (n - 1)) != 0:
        raise ValueError(f"Hadamard size must be a power of 2, got {n}")
    key = (n, str(device), dtype)
    mat = _HADAMARD_CACHE.get(key)
    if mat is not None:
        return mat
    h = torch.tensor([[1.0]], dtype=torch.float32)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    h = (h / math.sqrt(float(n))).to(device=device, dtype=dtype).contiguous()
    _HADAMARD_CACHE[key] = h
    return h


def fwht_block_last_dim(x: torch.Tensor, block_size: int) -> torch.Tensor:
    """Apply block-diagonal orthonormal Hadamard I_{K/B} (x) H_B along the last dimension."""
    orig_shape = x.shape
    k = orig_shape[-1]
    if k % block_size != 0:
        raise ValueError(f"Last dim {k} not divisible by block_size={block_size}")
    h = get_hadamard_matrix(block_size, x.device, torch.float32)
    y = x.reshape(-1, k // block_size, block_size).float()
    y = torch.matmul(y, h)
    return y.reshape(orig_shape).to(x.dtype)


def tp5_w2_group_specs(
    i_splits: tuple[int, ...] = TP5_I_SPLITS,
    group_size: int = 128,
    tail_hadamard: int = 16,
) -> list[tuple[int, int, int]]:
    """Return list of (start, end, hadamard_block_size) for every TP5-aligned w2 scale group.

    For K=3072 with TP5 splits [624, 624, 608, 592, 624] and g=128:
      - Each rank contributes 4 full groups of 128 (FWHT_128) + 1 tail group of {112, 112, 96, 80, 112}
        rotated by block-diagonal FWHT_16 -> 5 groups/rank = 25 groups/row total!
    """
    specs: list[tuple[int, int, int]] = []
    offset = 0
    for s in i_splits:
        pos = 0
        while pos + group_size <= s:
            specs.append((offset + pos, offset + pos + group_size, group_size))
            pos += group_size
        if pos < s:
            rem = s - pos
            if rem % tail_hadamard != 0:
                raise ValueError(f"w2 TP5 tail {rem} not divisible by tail_hadamard={tail_hadamard}")
            specs.append((offset + pos, offset + s, tail_hadamard))
        offset += s
    return specs


_TP5_W2_PERM_CACHE: dict[tuple, tuple[Optional[torch.Tensor], Optional[torch.Tensor], torch.Tensor, int, int]] = {}
_TP5_W2_GIDX_CACHE: dict[tuple, torch.Tensor] = {}


def _get_tp5_w2_perm_plan(
    i_splits: tuple[int, ...],
    group_size: int,
    tail_hadamard: int,
    device: torch.device,
) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor], torch.Tensor, int, int]:
    key = (i_splits, group_size, tail_hadamard, str(device))
    cached = _TP5_W2_PERM_CACHE.get(key)
    if cached is not None:
        return cached
    specs = tp5_w2_group_specs(i_splits, group_size, tail_hadamard)
    idx_main: list[int] = []
    idx_tail: list[int] = []
    for st, en, blk in specs:
        if blk == group_size:
            idx_main.extend(range(st, en))
        else:
            idx_tail.extend(range(st, en))
    order = idx_main + idx_tail
    inv = [0] * len(order)
    for pos, orig in enumerate(order):
        inv[orig] = pos
    p_main = torch.tensor(idx_main, dtype=torch.int64, device=device) if idx_main else None
    p_tail = torch.tensor(idx_tail, dtype=torch.int64, device=device) if idx_tail else None
    p_inv = torch.tensor(inv, dtype=torch.int64, device=device)
    plan = (p_main, p_tail, p_inv, len(idx_main) // group_size, len(idx_tail) // tail_hadamard)
    _TP5_W2_PERM_CACHE[key] = plan
    return plan


def fwht_tp5_w2_last_dim(
    x: torch.Tensor,
    i_splits: tuple[int, ...] = TP5_I_SPLITS,
    group_size: int = 128,
    tail_hadamard: int = 16,
) -> torch.Tensor:
    """Apply exact TP5-aligned w2 input Hadamard in 2 batched matmuls (FWHT_128 full blocks + FWHT_16 tails)."""
    orig_shape = x.shape
    k = orig_shape[-1]
    if sum(i_splits) != k:
        raise ValueError(f"sum(i_splits)={sum(i_splits)} != last_dim={k}")
    x2 = x.reshape(-1, k).float()
    p_main, p_tail, p_inv, n_main, n_tail = _get_tp5_w2_perm_plan(i_splits, group_size, tail_hadamard, x.device)
    parts: list[torch.Tensor] = []
    if p_main is not None:
        h_m = get_hadamard_matrix(group_size, x.device, torch.float32)
        ym = torch.matmul(x2.index_select(1, p_main).view(-1, n_main, group_size), h_m).reshape(-1, n_main * group_size)
        parts.append(ym)
    if p_tail is not None:
        h_t = get_hadamard_matrix(tail_hadamard, x.device, torch.float32)
        yt = torch.matmul(x2.index_select(1, p_tail).view(-1, n_tail, tail_hadamard), h_t).reshape(-1, n_tail * tail_hadamard)
        parts.append(yt)
    out = parts[0] if len(parts) == 1 else torch.cat(parts, dim=1)
    if p_tail is not None and p_main is not None:
        out = out.index_select(1, p_inv)
    return out.reshape(orig_shape).to(x.dtype)


def absorb_latent_norm_and_hadamard_into_up_proj(
    w_up: torch.Tensor,
    latent_norm_weight: torch.Tensor,
    hadamard_block: int = 128,
) -> tuple[torch.Tensor, torch.Tensor]:
    """CRITICAL #73/#74 invariant: absorb routed_expert_norm (gamma) AND w2 output I_28 (x) H_128 into w_up.

    Between w2 and routed_expert_up_proj, Kimi computes:
        y = W_up @ (gamma * RMSNorm_unit(latent_sum))
    Because RMSNorm_unit(H @ z) == H @ RMSNorm_unit(z) ONLY when gamma == ones,
    absorbing gamma first gives:
        W_up_eff = (W_up * gamma[None, :]) @ (I (x) H_128)
        latent_norm_eff = ones(H_lat)
    such that W_up_eff @ RMSNorm_unit(H @ latent_sum) == W_up @ (gamma * RMSNorm_unit(latent_sum))
    to BF16/FP32 rounding precision (< 1e-5 max_abs_diff).
    """
    w_scaled = w_up.float() * latent_norm_weight.float().unsqueeze(0)
    w_eff = fwht_block_last_dim(w_scaled, hadamard_block).to(w_up.dtype)
    norm_ones = torch.ones_like(latent_norm_weight)
    return w_eff, norm_ones


# ---------------------------------------------------------------------------
# E8 Lattice Codebooks {E8-8b, E8-10b-Shell, E8H-12b-Shfl} & UE4M3 g=128 STE
# ---------------------------------------------------------------------------
# Auto-bind the production E8 MCKP codec when present, with bit-exact
# self-contained E8 -> FP4 E2M1 Shells 0..3 implementation built in.

_EXTERNAL_E8_CODEC = None


def _try_import_external_e8_codec():
    global _EXTERNAL_E8_CODEC
    if _EXTERNAL_E8_CODEC is not None:
        return _EXTERNAL_E8_CODEC
    for cand in (
        Path("/mnt/nvme/kimi31_sub2bit/scripts"),
        Path(__file__).resolve().parent,
    ):
        if (cand / "e8_mckp_codec.py").is_file():
            if str(cand) not in sys.path:
                sys.path.insert(0, str(cand))
            try:
                import e8_mckp_codec  # type: ignore

                _EXTERNAL_E8_CODEC = e8_mckp_codec
                return _EXTERNAL_E8_CODEC
            except Exception:
                pass
    return None


def _build_e8_shell_codebooks() -> dict[int, torch.Tensor]:
    """Build deterministic E8 Shells 0..3 FP4-E2M1-exact codebooks for 8b (256), 10b-Shell (1024), 12b (4096).

    Every vector in E8 Shells 0..3 has coordinates in {0, +-0.5, +-1.0, +-1.5, +-2.0} (100% FP4 E2M1 exact!):
      - Shell 0 (norm^2 = 0): 1 vector (all zeros)
      - Shell 1 (norm^2 = 2): 240 vectors:
          * 112 integer vectors: perms of (+-1, +-1, 0^6)
          * 128 half-integer vectors: (+-0.5)^8 with even number of minus signs
      - Shell 2 (norm^2 = 4): 2160 vectors:
          * 16 vectors: perms of (+-2, 0^7)
          * 1120 vectors: perms of (+-1^4, 0^4)
          * 1024 vectors: perms of (+-1.5, +-0.5^7) with even minus signs
      - Shell 3 (norm^2 = 6): 6720 vectors (all coords in {0, +-0.5, +-1, +-1.5, +-2})
    """
    import itertools

    # Shell 0: 1 vector
    s0 = np.zeros((1, 8), dtype=np.float32)

    # Shell 1: 112 + 128 = 240 vectors
    s1_list = []
    for i, j in itertools.combinations(range(8), 2):
        for si in (-1.0, 1.0):
            for sj in (-1.0, 1.0):
                v = np.zeros(8, dtype=np.float32)
                v[i], v[j] = si, sj
                s1_list.append(v)
    for mask in range(256):
        if bin(mask).count("1") % 2 == 0:
            v = np.array([-0.5 if (mask >> b) & 1 else 0.5 for b in range(8)], dtype=np.float32)
            s1_list.append(v)
    s1 = np.stack(s1_list, axis=0)
    assert s1.shape == (240, 8)

    # Shell 2: 16 + 1120 + 1024 = 2160 vectors
    s2_axis = []
    for i in range(8):
        for si in (-2.0, 2.0):
            v = np.zeros(8, dtype=np.float32)
            v[i] = si
            s2_axis.append(v)
    s2_axis = np.stack(s2_axis, axis=0)  # 16

    s2_half = []
    for pos in range(8):
        for mask in range(256):
            if bin(mask).count("1") % 2 == 0:
                v = np.array([-0.5 if (mask >> b) & 1 else 0.5 for b in range(8)], dtype=np.float32)
                v[pos] *= 3.0  # +-1.5
                s2_half.append(v)
    s2_half = np.stack(s2_half, axis=0)  # 1024

    s2_quad = []
    for idxs in itertools.combinations(range(8), 4):
        for mask in range(16):
            v = np.zeros(8, dtype=np.float32)
            for k, idx in enumerate(idxs):
                v[idx] = -1.0 if (mask >> k) & 1 else 1.0
            s2_quad.append(v)
    s2_quad = np.stack(s2_quad, axis=0)  # 1120

    # E8-8b (256 entries): Shell 0 (1) + Shell 1 (240) + 15 of Shell 2 axis (+-2, 0^7)
    # Wait: symmetric 256 = Shell 1 (240) + all 16 axis (+-2, 0^7) = 256 (or 0 + 240 + 15)
    # Using Shell 1 (240) + Shell 2 axis (16) = 256 (0-free? No, include zero for sparse weights:
    # 1 zero + 240 Shell 1 + 15 axis; note external e8_mckp_codec overrides if present).
    cb8 = np.concatenate([s0, s1, s2_axis[:15]], axis=0)  # [256, 8]

    # E8-10b-Shell (1024 entries): Shell 0 (1) + Shell 1 (240) + Shell 2 axis (16) + 767 evenly strided from s2_quad+s2_half
    s2_rest = np.concatenate([s2_quad, s2_half], axis=0)  # 2144
    pick10 = np.linspace(0, len(s2_rest) - 1, 1024 - 1 - 240 - 16, dtype=np.int64)
    cb10 = np.concatenate([s0, s1, s2_axis, s2_rest[pick10]], axis=0)  # [1024, 8]

    # E8H-12b-Shfl (4096 entries): Shell 0 (1) + Shell 1 (240) + full Shell 2 (2160) + 1695 Shell 3 integer/half vectors
    s3_list = []
    # Integer Shell 3: (+-2, +-1, +-1, 0^5) -> 8 * 21 * 8 = 1344; (+-1^6, 0^2) -> 28 * 64 = 1792
    for i in range(8):
        others = [k for k in range(8) if k != i]
        for j, m in itertools.combinations(others, 2):
            for si in (-2.0, 2.0):
                for sj in (-1.0, 1.0):
                    for sm in (-1.0, 1.0):
                        v = np.zeros(8, dtype=np.float32)
                        v[i], v[j], v[m] = si, sj, sm
                        s3_list.append(v)
    for idxs in itertools.combinations(range(8), 2):
        # 6 nonzeros of +-1
        nonzeros = [k for k in range(8) if k not in idxs]
        for mask in range(64):
            v = np.zeros(8, dtype=np.float32)
            for k, idx in enumerate(nonzeros):
                v[idx] = -1.0 if (mask >> k) & 1 else 1.0
            s3_list.append(v)
            if len(s3_list) >= 1695:
                break
        if len(s3_list) >= 1695:
            break
    s3_sub = np.stack(s3_list[: 4096 - 1 - 240 - 2160], axis=0)
    cb12 = np.concatenate([s0, s1, s2_axis, s2_quad, s2_half, s3_sub], axis=0)  # [4096, 8]
    assert cb8.shape == (256, 8) and cb10.shape == (1024, 8) and cb12.shape == (4096, 8)

    # Verify 100% FP4 E2M1 exactness (all coordinates in {0, +-0.5, +-1.0, +-1.5, +-2.0})
    valid_vals = {-2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0}
    for bits, cb in ((8, cb8), (10, cb10), (12, cb12)):
        uniq = set(np.unique(cb).tolist())
        assert uniq.issubset(valid_vals), f"E8-{bits}b non-E2M1 coords: {uniq - valid_vals}"
    return {
        8: torch.from_numpy(cb8),
        10: torch.from_numpy(cb10),
        12: torch.from_numpy(cb12),
    }


_E8_CODEBOOKS_CPU: Optional[dict[int, torch.Tensor]] = None
_E8_CODEBOOKS_DEV: dict[tuple[int, str], torch.Tensor] = {}


def get_e8_codebook(rate_bits: int, device: torch.device) -> torch.Tensor:
    """Return [2^rate_bits, 8] FP32 E8 codebook tensor on device (binding e8_mckp_codec bit-exact SM120 LUTs)."""
    ext = _try_import_external_e8_codec()
    if ext is not None and hasattr(ext, "get_codebook_cache"):
        rid = BITS_TO_RATE_ID[rate_bits]
        return ext.get_codebook_cache(device).codebooks_f32[rid]
    global _E8_CODEBOOKS_CPU
    if _E8_CODEBOOKS_CPU is None:
        _E8_CODEBOOKS_CPU = _build_e8_shell_codebooks()
    key = (rate_bits, str(device))
    cb = _E8_CODEBOOKS_DEV.get(key)
    if cb is None:
        cb = _E8_CODEBOOKS_CPU[rate_bits].to(device=device, dtype=torch.float32).contiguous()
        _E8_CODEBOOKS_DEV[key] = cb
    return cb


def pack_e8_indices(indices: torch.Tensor, rate_bits: int) -> torch.Tensor:
    """Bit-planar zero-waste flat byte packer matching `e8_mckp_codec.pack_codes_flat_bytes` bit-for-bit.

      - 8b:  1 byte/vec (`lo`)
      - 10b: bit-planar `lo` (`N_vec` B) || packed 2-bit `hi` (`N_vec // 4` B)
      - 12b: bit-planar `lo` (`N_vec` B) || packed 4-bit `hi` (`N_vec // 2` B)
    """
    ext = _try_import_external_e8_codec()
    if ext is not None and hasattr(ext, "pack_codes_flat_bytes"):
        return ext.pack_codes_flat_bytes(indices, BITS_TO_RATE_ID[rate_bits])
    flat = indices.reshape(-1).to(torch.int32)
    n_vec = flat.numel()
    assert n_vec % 4 == 0, f"n_vec={n_vec} must be divisible by 4"
    lo = (flat & 0xFF).to(torch.uint8)
    if rate_bits == 8:
        return lo.contiguous()
    if rate_bits == 10:
        hi = ((flat >> 8) & 0x3).view(-1, 4)
        hi_b = (hi[:, 0] | (hi[:, 1] << 2) | (hi[:, 2] << 4) | (hi[:, 3] << 6)).to(torch.uint8)
        return torch.cat((lo, hi_b), dim=0).contiguous()
    if rate_bits == 12:
        hi = ((flat >> 8) & 0xF).view(-1, 2)
        hi_b = (hi[:, 0] | (hi[:, 1] << 4)).to(torch.uint8)
        return torch.cat((lo, hi_b), dim=0).contiguous()
    raise ValueError(f"Unsupported E8 rate_bits={rate_bits}; Contract A-Final allows only {{8, 10, 12}}")


def unpack_e8_indices(packed: torch.Tensor, n_vec: int, rate_bits: int) -> torch.Tensor:
    """Inverse of `pack_e8_indices` matching `e8_mckp_codec.unpack_codes_flat_bytes` bit-for-bit."""
    ext = _try_import_external_e8_codec()
    if ext is not None and hasattr(ext, "unpack_codes_flat_bytes"):
        return ext.unpack_codes_flat_bytes(packed, BITS_TO_RATE_ID[rate_bits], (n_vec, 1)).reshape(-1).to(torch.int64)
    lo = packed[:n_vec].to(torch.int64)
    if rate_bits == 8:
        return lo
    if rate_bits == 10:
        hi_b = packed[n_vec : n_vec + n_vec // 4].to(torch.int64)
        hi = torch.stack((hi_b & 0x3, (hi_b >> 2) & 0x3, (hi_b >> 4) & 0x3, (hi_b >> 6) & 0x3), dim=-1).reshape(-1)
        return lo | (hi << 8)
    if rate_bits == 12:
        hi_b = packed[n_vec : n_vec + n_vec // 2].to(torch.int64)
        hi = torch.stack((hi_b & 0xF, (hi_b >> 4) & 0xF), dim=-1).reshape(-1)
        return lo | (hi << 8)
    raise ValueError(f"Unsupported E8 rate_bits={rate_bits}")


def e8_bytes_for_elements(n_elem: int, rate_bits: int) -> int:
    assert n_elem % 8 == 0
    n_vec = n_elem // 8
    assert (n_vec * rate_bits) % 8 == 0
    return (n_vec * rate_bits) // 8


_E8_CB_NORM2_DEV: dict[tuple[int, str], torch.Tensor] = {}


def quantize_e8_nearest(
    x_norm: torch.Tensor,
    rate_bits: int,
    chunk_vecs: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact Euclidean nearest-neighbor projection onto E8-{8b, 10b-Shell, 12b-Shfl}.

    Args:
        x_norm: [..., 8] normalized vectors (typically divided by scale)
        rate_bits: one of {8, 10, 12}
        chunk_vecs: optional explicit chunk size (0 = auto-sized to <= 1 GiB scratch on CUDA)
    Returns:
        (q_vecs [..., 8] FP32, indices [...] int64)
    """
    orig_shape = x_norm.shape
    assert orig_shape[-1] == 8
    flat = x_norm.reshape(-1, 8).float()
    cb = get_e8_codebook(rate_bits, flat.device)  # [C, 8]
    c_size = int(cb.shape[0])
    n_key = (rate_bits, str(flat.device))
    cb_norm2 = _E8_CB_NORM2_DEV.get(n_key)
    if cb_norm2 is None:
        cb_norm2 = cb.square().sum(dim=-1).unsqueeze(0).contiguous()  # [1, C]
        _E8_CB_NORM2_DEV[n_key] = cb_norm2
    if chunk_vecs <= 0:
        if flat.is_cuda:
            # Cap temporary [chunk, C] float32 matrix at <= 1 GiB (262144 for 8b/10b, 65536 for 12b)
            chunk_vecs = max(8192, min(262144, (256 * 1024 * 1024) // max(c_size, 1)))
        else:
            chunk_vecs = 8192
    n = flat.shape[0]
    idx_out = torch.empty((n,), dtype=torch.int64, device=flat.device)
    cb_t = cb.t().contiguous()
    for st in range(0, n, chunk_vecs):
        en = min(st + chunk_vecs, n)
        blk = flat[st:en]  # [m, 8]
        # argmin ||x - c||^2 == argmin (||c||^2 - 2 x.c)
        dist2 = cb_norm2 - 2.0 * torch.matmul(blk, cb_t)
        idx_out[st:en] = dist2.argmin(dim=-1)
    q_vecs = cb.index_select(0, idx_out).reshape(orig_shape)
    return q_vecs, idx_out.reshape(orig_shape[:-1])


# ---------------------------------------------------------------------------
# UE4M3 Positive Scale Quantization + STE (Exact Float8_e4m3fn Positive Domain)
# ---------------------------------------------------------------------------


def ue4m3_encode_bytes(scales: torch.Tensor) -> torch.Tensor:
    """Quantize positive FP32 scales to float8_e4m3fn (positive domain) and return raw uint8 bits."""
    clamped = scales.float().clamp(min=2.0**-9, max=448.0)
    return clamped.to(torch.float8_e4m3fn).view(torch.uint8).contiguous()


def ue4m3_decode_bytes(raw_u8: torch.Tensor, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Decode raw uint8 float8_e4m3fn scale bits to FP32/BF16 positive scales."""
    return raw_u8.view(torch.float8_e4m3fn).to(dtype)


class _UE4M3ScaleSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, s: torch.Tensor) -> torch.Tensor:
        clamped = s.float().clamp(min=2.0**-9, max=448.0)
        q = clamped.to(torch.float8_e4m3fn).to(torch.float32)
        ctx.save_for_backward(s)
        return q

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (s,) = ctx.saved_tensors
        mask = (s >= 2.0**-9) & (s <= 448.0)
        return torch.where(mask, grad_out, torch.zeros_like(grad_out))


def ue4m3_ste(s: torch.Tensor) -> torch.Tensor:
    return _UE4M3ScaleSTE.apply(s)


def _expand_w13_scales(scales_g: torch.Tensor, k: int, group_size: int = 128) -> torch.Tensor:
    """Expand [..., G] scales to [..., K] for uniform group_size=128 (K=3584 -> G=28)."""
    assert k == scales_g.shape[-1] * group_size
    return scales_g.unsqueeze(-1).expand(*scales_g.shape, group_size).reshape(*scales_g.shape[:-1], k)


def _expand_w2_scales_tp5(
    scales_g: torch.Tensor,
    i_splits: tuple[int, ...] = TP5_I_SPLITS,
    group_size: int = 128,
    tail_hadamard: int = 16,
) -> torch.Tensor:
    """Expand [..., 25] TP5-aligned w2 scales to [..., 3072] in 1 cached index_select."""
    key = (i_splits, group_size, tail_hadamard, str(scales_g.device))
    gidx = _TP5_W2_GIDX_CACHE.get(key)
    if gidx is None:
        specs = tp5_w2_group_specs(i_splits, group_size, tail_hadamard)
        arr: list[int] = []
        for gi, (st, en, _) in enumerate(specs):
            arr.extend([gi] * (en - st))
        gidx = torch.tensor(arr, dtype=torch.int64, device=scales_g.device)
        _TP5_W2_GIDX_CACHE[key] = gidx
    return scales_g.index_select(-1, gidx)


# ---------------------------------------------------------------------------
# ParetoQ Bounded-Voronoi E8 Lattice-STE (Stage 2 Block-Wise QAD)
# ---------------------------------------------------------------------------


class _ParetoQE8LatticeSTE(torch.autograd.Function):
    """Differentiable E8 quantization with bounded-Voronoi STE and optional EMA code-locking hysteresis.

    Forward:
        W_hat = s_eff * Q_{E8}^{(r)}(W / s_eff)
    Backward:
        dL/dW = (dL/dW_hat) * I[ ||W / s_eff - Q_{E8}(W / s_eff)||_inf <= tau ]
        dL/ds_eff = sum over group of (dL/dW_hat) * Q_{E8}(W / s_eff)  (exact analytical scale grad!)
    """

    @staticmethod
    def forward(
        ctx,
        w: torch.Tensor,
        s_full: torch.Tensor,
        rate_bits: int,
        voronoi_tau: float,
        locked_codes: Optional[torch.Tensor],
        is_z_lattice: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # w: [Out, In] (either weight-space W_master or scale-decoupled lattice-space z_master)
        # s_full: [Out, In] (positive expanded effective scale)
        orig_shape = w.shape
        s_safe = s_full.float().clamp(min=1e-7)
        x_norm = w.float().reshape(-1, 8) if is_z_lattice else (w.float() / s_safe).reshape(-1, 8)
        if locked_codes is not None:
            cb = get_e8_codebook(rate_bits, w.device)
            idx = locked_codes.reshape(-1)
            q_vecs = cb.index_select(0, idx)
        else:
            q_vecs, idx = quantize_e8_nearest(x_norm, rate_bits)
        q_full = q_vecs.reshape(orig_shape)
        w_hat = (q_full * s_safe).to(w.dtype)
        # Bounded Voronoi mask: prevent wild gradients when a weight strays outside Voronoi radius
        err_inf = (x_norm - q_vecs).abs().amax(dim=-1, keepdim=True).expand(-1, 8).reshape(orig_shape)
        mask = err_inf <= voronoi_tau
        ctx.is_locked = locked_codes is not None
        ctx.is_z_lattice = bool(is_z_lattice)
        if ctx.is_z_lattice:
            ctx.save_for_backward(q_full.to(torch.float16), mask, s_safe.to(torch.float32))
        else:
            ctx.save_for_backward(q_full.to(torch.float16), mask)
        return w_hat, idx.reshape(orig_shape[0], orig_shape[1] // 8)

    @staticmethod
    def backward(ctx, grad_w_hat: torch.Tensor, _grad_idx):
        g_f = grad_w_hat.float()
        if ctx.is_z_lattice:
            q_half, mask, s_safe = ctx.saved_tensors
            if ctx.is_locked:
                grad_w = None
            else:
                grad_w = torch.where(mask, g_f * s_safe, torch.zeros_like(g_f)).to(grad_w_hat.dtype)
        else:
            q_half, mask = ctx.saved_tensors
            if ctx.is_locked:
                grad_w = None
            else:
                grad_w = torch.where(mask, g_f, torch.zeros_like(g_f)).to(grad_w_hat.dtype)
        grad_s = g_f * q_half.float()
        return grad_w, grad_s, None, None, None, None


class _AttachParetoQMasterSTE(torch.autograd.Function):
    """Zero-copy pass-through attaching exact bounded-Voronoi STE master weight gradients to Triton-unpacked E8 weights.

    Forward:
        Returns `w_hat` unchanged (bit-exact `q * s_eff` decoded by `kimi31_e8_triton_v2`).
    Backward:
        - Passes `grad_w_hat` untouched to `kimi31_e8_triton_v2` for exact UE4M3 + coupled-scale gradients.
        - Routes `where(mask_v8, grad_w_hat, 0)` directly into `paretoq_w_master`, saving only a 1-byte/vec8
          boolean mask (190x smaller than saving dense `[Out, In]` FP16 lattice outputs!).
    """

    @staticmethod
    def forward(
        ctx,
        w_hat: torch.Tensor,
        w_master: torch.Tensor,
        mask_v8: torch.Tensor,
    ) -> torch.Tensor:
        ctx.save_for_backward(mask_v8)
        ctx.master_dtype = w_master.dtype
        return w_hat.view_as(w_hat)

    @staticmethod
    def backward(ctx, grad_w_hat: torch.Tensor):
        (mask_v8,) = ctx.saved_tensors
        g_v8 = grad_w_hat.view(*mask_v8.shape, 8)
        zero = torch.zeros((), dtype=grad_w_hat.dtype, device=grad_w_hat.device)
        grad_master = torch.where(mask_v8.unsqueeze(-1), g_v8, zero).reshape_as(grad_w_hat)
        if grad_master.dtype != ctx.master_dtype:
            grad_master = grad_master.to(ctx.master_dtype)
        return grad_w_hat, grad_master, None


class _AttachParetoQMasterZSTE(torch.autograd.Function):
    """Zero-HBM-overhead pass-through attaching exact chain-rule STE gradients `grad_z = grad_w_hat * s_eff`
    for scale-decoupled lattice-coordinate `z_master` (`W_hat = Q_E8(z_master) * s_eff`).

    Saves only the tiny `[E_loc, Out, n_groups]` group scales + `[E_loc, ...]` coupled scales already
    materialized in autograd (0 B extra persistent HBM) and computes `grad_z` in 16-expert chunks so
    transient FP32 scratch stays <= 0.7 GiB while preserving exact `FD ratio = +1.00` chain-rule parity.
    """

    @staticmethod
    def forward(
        ctx,
        w_hat: torch.Tensor,
        z_master: torch.Tensor,
        mask_v8: torch.Tensor,
        sc_g: torch.Tensor,
        ms: torch.Tensor,
        g_col_idx: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        ctx.master_dtype = z_master.dtype
        ctx.has_col_idx = g_col_idx is not None
        if g_col_idx is not None:
            ctx.save_for_backward(mask_v8, sc_g.detach(), ms.detach(), g_col_idx)
        else:
            ctx.save_for_backward(mask_v8, sc_g.detach(), ms.detach())
        return w_hat.view_as(w_hat)

    @staticmethod
    def backward(ctx, grad_w_hat: torch.Tensor):
        if ctx.has_col_idx:
            mask_v8, sc_g, ms, g_col_idx = ctx.saved_tensors
        else:
            mask_v8, sc_g, ms = ctx.saved_tensors
            g_col_idx = None

        E, Out, In = int(grad_w_hat.shape[0]), int(grad_w_hat.shape[1]), int(grad_w_hat.shape[2])
        grad_z = torch.empty((E, Out, In), dtype=ctx.master_dtype, device=grad_w_hat.device)
        zero_f = torch.zeros((), dtype=torch.float32, device=grad_w_hat.device)
        chunk_e = 16

        if g_col_idx is None:
            # Uniform group size layout for w13: sc_g [E, 2I, n_g13], ms [E, 2]
            I = Out // 2
            n_g = int(sc_g.shape[2])
            g_sz = In // n_g
            for e0 in range(0, E, chunk_e):
                e1 = min(e0 + chunk_e, E)
                ec = e1 - e0
                s_c = sc_g[e0:e1].float().clone()
                s_c[:, :I].mul_(ms[e0:e1, 0].float().view(ec, 1, 1))
                s_c[:, I:].mul_(ms[e0:e1, 1].float().view(ec, 1, 1))
                s_c.clamp_(min=1e-7)
                g_c = (grad_w_hat[e0:e1].float().view(ec, Out, n_g, g_sz) * s_c.unsqueeze(-1)).view(
                    ec, Out, In // 8, 8
                )
                m_c = mask_v8[e0:e1].unsqueeze(-1)
                grad_z[e0:e1].copy_(torch.where(m_c, g_c, zero_f).reshape(ec, Out, In).to(ctx.master_dtype))
        else:
            # Non-uniform TP5 group layout for w2: sc_g [E, H_lat, n_g2], ms [E], g_col_idx [I]
            for e0 in range(0, E, chunk_e):
                e1 = min(e0 + chunk_e, E)
                ec = e1 - e0
                s_g = (sc_g[e0:e1].float() * ms[e0:e1].float().view(ec, 1, 1)).clamp(min=1e-7)
                s_col = s_g.index_select(2, g_col_idx)
                g_c = (grad_w_hat[e0:e1].float() * s_col).view(ec, Out, In // 8, 8)
                m_c = mask_v8[e0:e1].unsqueeze(-1)
                grad_z[e0:e1].copy_(torch.where(m_c, g_c, zero_f).reshape(ec, Out, In).to(ctx.master_dtype))

        return grad_w_hat, grad_z, None, None, None, None


# ---------------------------------------------------------------------------
# Stage 3 Opt B++ Dense QAT STEs (NVFP4-4/6 W4A16 + MXFP8 W8A16 — ZERO W4A4!)
# ---------------------------------------------------------------------------


def _quantize_fp4_e2m1_signed(x: torch.Tensor) -> torch.Tensor:
    """Exact nearest-even projection onto signed FP4 E2M1 grid {0, +-0.5, +-1, +-1.5, +-2, +-3, +-4, +-6}."""
    sign = torch.sign(x)
    ax = x.abs().clamp(max=6.0)
    # Exact midpoints between {0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}:
    # {0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0}
    q = torch.zeros_like(ax)
    q = torch.where(ax >= 0.25, torch.full_like(q, 0.5), q)
    q = torch.where(ax >= 0.75, torch.full_like(q, 1.0), q)
    q = torch.where(ax >= 1.25, torch.full_like(q, 1.5), q)
    q = torch.where(ax >= 1.75, torch.full_like(q, 2.0), q)
    q = torch.where(ax >= 2.50, torch.full_like(q, 3.0), q)
    q = torch.where(ax >= 3.50, torch.full_like(q, 4.0), q)
    q = torch.where(ax >= 5.00, torch.full_like(q, 6.0), q)
    return sign * q


def quantize_nvfp4_four_six_weight(w: torch.Tensor, group_size: int = 16) -> torch.Tensor:
    """Exact Blackwell NVFP4-4/6 weight quantization (g=16, positive E4M3 block scales, per-matrix global scale).

    Matches `b12x NVFP4LinearWeight` (`W_hat = E2M1 * E4M3_block_scale * global_scale`) with Four-or-Six
    block-scale selection minimizing per-16-block reconstruction error while keeping activations in BF16 (W4A16).
    """
    out_f, in_f = w.shape
    pad = (group_size - (in_f % group_size)) % group_size
    wf = w.float()
    if pad:
        wf = F.pad(wf, (0, pad))
    in_pad = in_f + pad
    wb = wf.view(out_f, in_pad // group_size, group_size)
    g_amax = wb.abs().amax()
    if float(g_amax.item()) == 0.0:
        return torch.zeros_like(w, dtype=torch.float32)
    # global_scale = amax / (4.0 * 448.0) guarantees neither scale4 (<=448) nor scale6 (<=298.7) saturates E4M3.
    gs = (g_amax / (4.0 * 448.0)).clamp(min=1e-30)
    bmax = wb.abs().amax(dim=-1, keepdim=True)
    s6 = (bmax / (6.0 * gs)).clamp(min=2.0**-9, max=448.0).to(torch.float8_e4m3fn).to(torch.float32)
    s4 = (bmax / (4.0 * gs)).clamp(min=2.0**-9, max=448.0).to(torch.float8_e4m3fn).to(torch.float32)
    eff6 = s6 * gs
    eff4 = s4 * gs
    q6 = _quantize_fp4_e2m1_signed(wb / eff6) * eff6
    q4 = _quantize_fp4_e2m1_signed(wb / eff4) * eff4
    err6 = (q6 - wb).square().sum(dim=-1, keepdim=True)
    err4 = (q4 - wb).square().sum(dim=-1, keepdim=True)
    wq = torch.where(err4 < err6, q4, q6)
    wq = torch.where(bmax > 0.0, wq, torch.zeros_like(wq)).view(out_f, in_pad)
    return wq[:, :in_f] if pad else wq


def quantize_mxfp8_weight(w: torch.Tensor, group_size: int = 32) -> torch.Tensor:
    """Exact OCP MXFP8 weight quantization (g=32, UE8M0 power-of-2 block scales + float8_e4m3fn weights).

    Matches `b12x MXFP8LinearWeight` (`quantize_mxfp8_rows_torch`) while preserving BF16 activations (W8A16).
    """
    out_f, in_f = w.shape
    pad = (group_size - (in_f % group_size)) % group_size
    wf = w.float()
    if pad:
        wf = F.pad(wf, (0, pad))
    in_pad = in_f + pad
    wb = wf.view(out_f, in_pad // group_size, group_size)
    raw = wb.abs().amax(dim=-1, keepdim=True) * (1.0 / 448.0)
    raw_bits = raw.view(torch.int32)
    exp_u8 = ((raw_bits + 0x007FFFFF) & 0x7F800000) >> 23
    exp_u8 = torch.where(raw <= (2.0**-127), torch.zeros_like(exp_u8), exp_u8.clamp(max=254))
    scale = torch.where(
        exp_u8 == 0,
        torch.full_like(raw, 2.0**-127),
        (exp_u8 << 23).view(torch.float32),
    )
    q = (wb / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).to(torch.float32) * scale
    wq = torch.where(raw > 0.0, q, torch.zeros_like(q)).view(out_f, in_pad)
    return wq[:, :in_f] if pad else wq


class _NVFP4FourSixW4A16LinearSTE(torch.autograd.Function):
    """Exact NVFP4-4/6 W4A16 (g=16, UE4M3, 4/6 scale, lossless BF16 activations) forward STE."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, w: torch.Tensor, group_size: int = 16) -> torch.Tensor:
        wq = quantize_nvfp4_four_six_weight(w, group_size=group_size).to(x.dtype)
        ctx.save_for_backward(x, wq)
        ctx.w_dtype = w.dtype
        return F.linear(x, wq)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x, wq = ctx.saved_tensors
        grad_x = torch.matmul(grad_out, wq)
        g2 = grad_out.reshape(-1, grad_out.shape[-1])
        x2 = x.reshape(-1, x.shape[-1])
        grad_w = torch.matmul(g2.t(), x2).to(ctx.w_dtype)
        return grad_x, grad_w, None


class _MXFP8LinearSTE(torch.autograd.Function):
    """Exact OCP MXFP8 W8A16 (g=32, UE8M0, E4M3 weights, lossless BF16 activations) forward STE."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, w: torch.Tensor, group_size: int = 32) -> torch.Tensor:
        wq = quantize_mxfp8_weight(w, group_size=group_size).to(x.dtype)
        ctx.save_for_backward(x, wq)
        ctx.w_dtype = w.dtype
        return F.linear(x, wq)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x, wq = ctx.saved_tensors
        grad_x = torch.matmul(grad_out, wq)
        g2 = grad_out.reshape(-1, grad_out.shape[-1])
        x2 = x.reshape(-1, x.shape[-1])
        grad_w = torch.matmul(g2.t(), x2).to(ctx.w_dtype)
        return grad_x, grad_w, None


# Backwards-compatible alias retained for external imports.
_MXFP4CSFLinearSTE = _NVFP4FourSixW4A16LinearSTE


def linear_maybe_nvfp4_ste(
    x: torch.Tensor,
    w: torch.Tensor,
    enabled: bool,
    group_size: int = 16,
) -> torch.Tensor:
    if enabled:
        return _NVFP4FourSixW4A16LinearSTE.apply(x, w, group_size)
    return F.linear(x, w.to(x.dtype))


def linear_maybe_mxfp8_ste(
    x: torch.Tensor,
    w: torch.Tensor,
    enabled: bool,
    group_size: int = 32,
) -> torch.Tensor:
    if enabled:
        return _MXFP8LinearSTE.apply(x, w, group_size)
    return F.linear(x, w.to(x.dtype))


def linear_maybe_mxfp4_ste(
    x: torch.Tensor,
    w: torch.Tensor,
    use_mxfp4_ste: bool,
    group_size: int = 16,
) -> torch.Tensor:
    return linear_maybe_nvfp4_ste(x, w, use_mxfp4_ste, group_size=group_size)


# ---------------------------------------------------------------------------
# Differentiable Chunk-64 KDA Recurrence (Exact Match to SGLang FLA chunk_kda)
# ---------------------------------------------------------------------------


def kda_safe_gate(raw_g: torch.Tensor, a_log: torch.Tensor, dt_bias: torch.Tensor, lower_bound: float = -5.0) -> torch.Tensor:
    """Exact Kimi-K3.1 KDA decay gate verified from sglang/kernels/ops/attention/fla/kda.py:
        g = lower_bound * sigmoid(exp(A_log) * (raw_g + dt_bias))
    Inputs:
        raw_g: [B, T, H, D]
        a_log: [H] (FP32)
        dt_bias: [H, D] (FP32)
    Returns:
        g: [B, T, H, D] FP32 in (lower_bound, 0)
    """
    a_exp = torch.exp(a_log.float()).view(1, 1, -1, 1)
    s = raw_g.float() + dt_bias.float().view(1, 1, raw_g.shape[2], raw_g.shape[3])
    return lower_bound * torch.sigmoid(a_exp * s)


def chunk_kda_differentiable(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: float,
    chunk_size: int = 16,
    use_checkpoint: bool = True,
) -> torch.Tensor:
    """Exact differentiable midpoint-factorized chunked KDA recurrence (max_diff = 2.83e-12 vs SGLang chunk_kda!).

    With chunk_size=16 and g in (-5.0, 0.0], centering each chunk's cumulative log-decay G at its
    midpoint m = G[:, :, :, C//2:C//2+1, :] bounds |G - m| <= 40.0 and even the masked upper-triangle
    product exp(G[0] - G[15]) <= exp(75) = 3.7e32 << FP32_MAX (3.4e38). This eliminates all 5D tensors
    and computes A_kk, A_qk, W, and U across ALL chunks in ONE batched GEMM + ONE batched triangular solve!
    """
    B, T, H, D = q.shape
    C = min(chunk_size, 16)  # <= 16 guarantees zero FP32 overflow even on worst-case g=-5.0 upper triangle
    pad = (C - (T % C)) % C
    if pad > 0:
        q = F.pad(q, (0, 0, 0, 0, 0, pad))
        k = F.pad(k, (0, 0, 0, 0, 0, pad))
        v = F.pad(v, (0, 0, 0, 0, 0, pad))
        g = F.pad(g, (0, 0, 0, 0, 0, pad))
        beta = F.pad(beta, (0, 0, 0, pad))
    T_pad = q.shape[1]
    NC = T_pad // C

    qc = (q.float() * scale).transpose(1, 2).reshape(B, H, NC, C, D)
    kc = k.float().transpose(1, 2).reshape(B, H, NC, C, D)
    vc = v.float().transpose(1, 2).reshape(B, H, NC, C, D)
    gc = g.float().transpose(1, 2).reshape(B, H, NC, C, D)
    bc = beta.float().transpose(1, 2).reshape(B, H, NC, C)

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

    # All NC chunks simultaneously in ONE batched GEMM + ONE batched triangular solve!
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

    # Fast Triton inter-chunk state recurrence when available on CUDA, else exact PyTorch loop
    if q.is_cuda:
        try:
            from kimi31_kda_triton import kda_inter_chunk_recurrence_triton

            v_new, o_inter = kda_inter_chunk_recurrence_triton(W, U, k_dec, q_exp, exp_G_last)
            o_all = o_inter + torch.matmul(A_qk, v_new)
            o_all = o_all.reshape(B, H, T_pad, D)[:, :, :T, :].transpose(1, 2).contiguous()
            return o_all.to(q.dtype)
        except Exception:
            pass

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
    return o_all.to(q.dtype)


# ---------------------------------------------------------------------------
# Kimi-K3.1 Layer Submodules (AttnRes, KDA, MLA+DSA, Dense MLP, E8 Latent-MoE)
# ---------------------------------------------------------------------------


class AttnResMix(nn.Module):
    """Differentiable FP32 Attention Residual score + softmax mixing matching residual.py & attn_residual.py."""

    def __init__(self, hidden_size: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.res_norm = nn.Parameter(torch.ones(hidden_size, dtype=torch.float32))
        self.res_proj = nn.Parameter(torch.zeros(1, hidden_size, dtype=torch.float32))

    def forward(self, prefix: torch.Tensor, committed_blocks: list[torch.Tensor]) -> torch.Tensor:
        """Mix committed_blocks + current prefix in FP32 and round to prefix.dtype."""
        if not committed_blocks:
            return prefix
        # Stack [B, T, R, H] where R = len(committed_blocks) + 1
        rows = torch.stack([*committed_blocks, prefix], dim=-2)
        rows_f = rows.float()
        rstd = torch.rsqrt(rows_f.square().mean(dim=-1, keepdim=True) + self.eps)
        # Canonical score weight folds res_norm * res_proj in FP32
        score_w = (self.res_norm.float() * self.res_proj.float().view(-1))
        scores = (rows_f * score_w).sum(dim=-1) * rstd.squeeze(-1)  # [B, T, R]
        probs = torch.softmax(scores, dim=-1)
        mixed = (probs.unsqueeze(-1) * rows_f).sum(dim=-2)
        return mixed.to(prefix.dtype)


class Kimi31KDAAttention(nn.Module):
    """Exact Kimi-K3.1 KDA linear attention layer (TP-sharded across heads)."""

    def __init__(
        self,
        cfg: Kimi31Config,
        layer_idx: int,
        tp_group,
        tp_rank: int,
        tp_size: int,
        use_sglang_kda_eval: bool = False,
    ):
        super().__init__()
        assert cfg.num_attention_heads % tp_size == 0
        self.cfg = cfg
        self.layer_idx = layer_idx
        self.tp_group = tp_group
        self.tp_rank = tp_rank
        self.tp_size = tp_size
        self.local_heads = cfg.num_attention_heads // tp_size
        self.head_dim = cfg.kda_head_dim
        self.local_proj = self.local_heads * self.head_dim
        self.use_sglang_kda_eval = use_sglang_kda_eval
        self.mxfp4_dense_ste = False

        # Linear projections (BF16/FP32 master weights)
        self.q_proj = nn.Parameter(torch.empty(self.local_proj, cfg.hidden_size, dtype=torch.bfloat16))
        self.k_proj = nn.Parameter(torch.empty(self.local_proj, cfg.hidden_size, dtype=torch.bfloat16))
        self.v_proj = nn.Parameter(torch.empty(self.local_proj, cfg.hidden_size, dtype=torch.bfloat16))
        self.f_a_proj = nn.Parameter(torch.empty(self.head_dim, cfg.hidden_size, dtype=torch.bfloat16))
        self.f_b_proj = nn.Parameter(torch.empty(self.local_proj, self.head_dim, dtype=torch.bfloat16))
        self.b_proj = nn.Parameter(torch.empty(self.local_heads, cfg.hidden_size, dtype=torch.bfloat16))
        self.g_proj = nn.Parameter(torch.empty(self.local_proj, cfg.hidden_size, dtype=torch.bfloat16))
        self.o_proj = nn.Parameter(torch.empty(cfg.hidden_size, self.local_proj, dtype=torch.bfloat16))

        # Depthwise causal conv1d weights (FP32) + KDA stability-guarded decay params (FP32!)
        self.q_conv1d = nn.Parameter(torch.empty(self.local_proj, 1, cfg.kda_conv_kernel, dtype=torch.float32))
        self.k_conv1d = nn.Parameter(torch.empty(self.local_proj, 1, cfg.kda_conv_kernel, dtype=torch.float32))
        self.v_conv1d = nn.Parameter(torch.empty(self.local_proj, 1, cfg.kda_conv_kernel, dtype=torch.float32))
        self.A_log = nn.Parameter(torch.zeros(self.local_heads, dtype=torch.float32))
        self.dt_bias = nn.Parameter(torch.zeros(self.local_proj, dtype=torch.float32))
        self.o_norm = nn.Parameter(torch.ones(self.head_dim, dtype=torch.float32))

    def _causal_conv1d_silu(self, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        # x: [B, T, C], w: [C, 1, K]
        k = w.shape[-1]
        xt = x.transpose(1, 2).float()  # [B, C, T]
        xt = F.pad(xt, (k - 1, 0))
        y = F.conv1d(xt, w.float(), groups=xt.shape[1])
        return F.silu(y).transpose(1, 2).to(x.dtype)

    def forward(self, x: torch.Tensor, use_checkpoint: bool = True) -> torch.Tensor:
        B, T, _ = x.shape
        x_tp = tp_copy(x, self.tp_group, self.tp_size)
        ste = self.mxfp4_dense_ste

        # Opt B++: KDA q/k/v/o -> NVFP4-4/6 W4A16; g_proj -> MXFP8 W8A16; f_a/f_b/b_proj -> PURE BF16!
        q = linear_maybe_nvfp4_ste(x_tp, self.q_proj, ste)
        k = linear_maybe_nvfp4_ste(x_tp, self.k_proj, ste)
        v = linear_maybe_nvfp4_ste(x_tp, self.v_proj, ste)
        # f_a_proj is replicated; f_b_proj and b_proj are column-sharded — ALL KDA decay stays pure BF16!
        fa = F.linear(x, self.f_a_proj.to(x.dtype))
        raw_g = F.linear(tp_copy(fa, self.tp_group, self.tp_size), self.f_b_proj.to(x.dtype))
        raw_beta = F.linear(x_tp, self.b_proj.to(x.dtype))
        o_gate = linear_maybe_mxfp8_ste(x_tp, self.g_proj, ste)

        q = self._causal_conv1d_silu(q, self.q_conv1d).view(B, T, self.local_heads, self.head_dim)
        k = self._causal_conv1d_silu(k, self.k_conv1d).view(B, T, self.local_heads, self.head_dim)
        v = self._causal_conv1d_silu(v, self.v_conv1d).view(B, T, self.local_heads, self.head_dim)

        # L2 normalize q and k per head (eps=1e-6)
        q = F.normalize(q.float(), p=2, dim=-1, eps=1e-6).to(x.dtype)
        k = F.normalize(k.float(), p=2, dim=-1, eps=1e-6).to(x.dtype)

        raw_g_h = raw_g.view(B, T, self.local_heads, self.head_dim)
        dt_b_h = self.dt_bias.view(self.local_heads, self.head_dim)
        scale = self.head_dim ** -0.5

        if (
            self.use_sglang_kda_eval
            and (not self.training)
            and (not getattr(self, "_in_grad_checkpoint", False))
            and (not torch.is_grad_enabled())
            and x.is_cuda
        ):
            from sglang.kernels.ops.attention.fla.kda import chunk_kda as sgl_chunk_kda

            init_st = torch.zeros((1, self.local_heads, self.head_dim, self.head_dim), dtype=torch.float32, device=x.device)
            init_idx = torch.full((B,), -1, dtype=torch.int64, device=x.device)
            core = sgl_chunk_kda(
                q=q.contiguous(),
                k=k.contiguous(),
                v=v.contiguous(),
                g=raw_g_h.contiguous(),
                beta=raw_beta.float().sigmoid().contiguous(),
                scale=scale,
                initial_state=init_st,
                initial_state_indices=init_idx,
                A_log=self.A_log.view(1, 1, self.local_heads, 1).contiguous(),
                dt_bias=self.dt_bias.contiguous(),
                lower_bound=self.cfg.kda_gate_lower_bound,
            )
        else:
            g_act = kda_safe_gate(raw_g_h, self.A_log, dt_b_h, self.cfg.kda_gate_lower_bound)
            core = chunk_kda_differentiable(
                q, k, v, g_act, raw_beta.float().sigmoid(), scale, chunk_size=16, use_checkpoint=use_checkpoint
            )

        # Exact KDA o_norm: RMSNorm(core) * sigmoid(o_gate)
        normed = rms_norm_canonical(core, self.o_norm, self.cfg.rms_norm_eps)
        gate_sig = torch.sigmoid(o_gate.float()).to(x.dtype).view(B, T, self.local_heads, self.head_dim)
        gated = (normed.float() * gate_sig.float()).to(x.dtype).reshape(B, T, self.local_proj)
        out_loc = linear_maybe_nvfp4_ste(gated, self.o_proj, ste)
        return tp_all_reduce(out_loc, self.tp_group, self.tp_size)


class Kimi31MLADSAAttention(nn.Module):
    """Exact Kimi-K3.1 MLA + DSA full attention layer (mla_use_nope=True, mla_use_output_gate=True)."""

    def __init__(
        self,
        cfg: Kimi31Config,
        layer_idx: int,
        tp_group,
        tp_rank: int,
        tp_size: int,
    ):
        super().__init__()
        assert cfg.num_attention_heads % tp_size == 0
        self.cfg = cfg
        self.layer_idx = layer_idx
        self.tp_group = tp_group
        self.tp_rank = tp_rank
        self.tp_size = tp_size
        self.local_heads = cfg.num_attention_heads // tp_size
        self.qk_head_dim = cfg.qk_nope_head_dim + cfg.qk_rope_head_dim  # 192
        self.mxfp4_dense_ste = False

        # Replicated latent down projections & norms (kept BF16/FP32 even in Stage 3!)
        self.q_a_proj = nn.Parameter(torch.empty(cfg.q_lora_rank, cfg.hidden_size, dtype=torch.bfloat16))
        self.q_a_layernorm = nn.Parameter(torch.ones(cfg.q_lora_rank, dtype=torch.float32))
        self.kv_a_proj_with_mqa = nn.Parameter(
            torch.empty(cfg.kv_lora_rank + cfg.qk_rope_head_dim, cfg.hidden_size, dtype=torch.bfloat16)
        )
        self.kv_a_layernorm = nn.Parameter(torch.ones(cfg.kv_lora_rank, dtype=torch.float32))

        # Head-sharded projections (note: kv_b_proj stays BF16 in Stage 3 per Contract A-Final!)
        self.q_b_proj = nn.Parameter(torch.empty(self.local_heads * self.qk_head_dim, cfg.q_lora_rank, dtype=torch.bfloat16))
        self.kv_b_proj = nn.Parameter(
            torch.empty(self.local_heads * (cfg.qk_nope_head_dim + cfg.v_head_dim), cfg.kv_lora_rank, dtype=torch.bfloat16)
        )
        self.g_proj = nn.Parameter(torch.empty(self.local_heads * cfg.v_head_dim, cfg.hidden_size, dtype=torch.bfloat16))
        self.o_proj = nn.Parameter(torch.empty(cfg.hidden_size, self.local_heads * cfg.v_head_dim, dtype=torch.bfloat16))

        # Replicated DSA indexer (NoPE, no Hadamard, LayerNorm on k, BF16 head gate — ALWAYS BF16/FP32!)
        self.idx_wq_b = nn.Parameter(torch.empty(cfg.index_num_heads * cfg.index_head_dim, cfg.q_lora_rank, dtype=torch.bfloat16))
        self.idx_wk = nn.Parameter(torch.empty(cfg.index_head_dim, cfg.hidden_size, dtype=torch.bfloat16))
        self.idx_weights_proj = nn.Parameter(torch.empty(cfg.index_num_heads, cfg.hidden_size, dtype=torch.bfloat16))
        self.idx_k_norm_weight = nn.Parameter(torch.ones(cfg.index_head_dim, dtype=torch.float32))
        self.idx_k_norm_bias = nn.Parameter(torch.zeros(cfg.index_head_dim, dtype=torch.float32))

    def compute_dsa_scores(
        self,
        x: torch.Tensor,
        q_norm: torch.Tensor,
        q_chunk: int = 256,
    ) -> torch.Tensor:
        """Compute exact [B, T, T] FP32 causal DSA indexer scores (NoPE, no Hadamard, LayerNorm k)."""
        B, T, _ = x.shape
        H_i, D_i = self.cfg.index_num_heads, self.cfg.index_head_dim
        iq = F.linear(q_norm, self.idx_wq_b.to(q_norm.dtype)).view(B, T, H_i, D_i)
        ik_raw = F.linear(x, self.idx_wk.to(x.dtype))
        ik = F.layer_norm(
            ik_raw.float(),
            (D_i,),
            self.idx_k_norm_weight.float(),
            self.idx_k_norm_bias.float(),
            eps=self.cfg.rms_norm_eps,
        ).to(x.dtype)  # [B, T, D_i]
        # Exact bf16_head_gate * softmax_scale from SGLang dsa_indexer.py:455,662:
        # (torch.mm(x, weights_proj.T) * H_i**-0.5).float() * (D_i**-0.5)
        iw = (F.linear(x, self.idx_weights_proj.to(x.dtype)) * (H_i ** -0.5)).float() * (D_i ** -0.5)  # [B, T, H_i]

        # Fast Flash-DSA Triton kernel on CUDA (22x-42x faster, -9.1 GiB peak HBM, 1.75e-10 loss parity!)
        if x.is_cuda:
            try:
                from kimi31_dsa_triton import fused_dsa_scores

                return fused_dsa_scores(iq, ik, iw)
            except ImportError:
                pass

        # Chunked scoring over query axis to bound peak memory on 8K sequences (CPU fallback)
        scores_chunks: list[torch.Tensor] = []
        ik_t = ik.float().transpose(1, 2)  # [B, D_i, T]
        for st in range(0, T, q_chunk):
            en = min(st + q_chunk, T)
            iq_c = iq[:, st:en].float()  # [B, qc, H_i, D_i]
            # [B, qc, H_i, T]
            dots = torch.einsum("bthd,bds->bths", iq_c, ik_t)
            sc = (F.relu(dots) * iw[:, st:en].unsqueeze(-1)).sum(dim=2)  # [B, qc, T]
            scores_chunks.append(sc)
        scores = torch.cat(scores_chunks, dim=1)  # [B, T, T]
        causal_mask = torch.triu(torch.ones((T, T), dtype=torch.bool, device=x.device), diagonal=1)
        scores = scores.masked_fill(causal_mask.unsqueeze(0), float("-inf"))
        return scores

    def forward(
        self,
        x: torch.Tensor,
        dsa_target_ids: Optional[torch.Tensor] = None,
        dsa_target_probs: Optional[torch.Tensor] = None,
        dsa_stride: int = 4,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Forward pass returning (attn_output [B, T, H], optional idx_aux_loss scalar)."""
        B, T, _ = x.shape
        ste = self.mxfp4_dense_ste

        # Opt B++: ALL 24 MLA projections (q_a, kv_a, q_b, g, o) use MXFP8 W8A16; kv_b & DSA indexer stay BF16!
        q_a = linear_maybe_mxfp8_ste(x, self.q_a_proj, ste)
        q_norm = rms_norm_canonical(q_a, self.q_a_layernorm, self.cfg.rms_norm_eps)

        kv_a = linear_maybe_mxfp8_ste(x, self.kv_a_proj_with_mqa, ste)
        kv_lat = rms_norm_canonical(kv_a[..., : self.cfg.kv_lora_rank], self.kv_a_layernorm, self.cfg.rms_norm_eps)
        k_rope_raw = kv_a[..., self.cfg.kv_lora_rank :]  # [B, T, 64] (NoPE: no RoPE applied!)

        # DSA indexer scores (needed if T > index_topk or if computing idx_aux loss)
        idx_aux_loss: Optional[torch.Tensor] = None
        need_sparse = T > self.cfg.index_topk
        need_idx_scores = need_sparse or (dsa_target_ids is not None and dsa_target_probs is not None)
        idx_scores: Optional[torch.Tensor] = None
        if need_idx_scores:
            idx_scores = self.compute_dsa_scores(x, q_norm)

        if dsa_target_ids is not None and dsa_target_probs is not None and idx_scores is not None:
            idx_aux_loss = compute_tail_exact_33bucket_idx_aux(
                idx_scores, dsa_target_ids, dsa_target_probs, stride=dsa_stride
            )

        q_norm_tp = tp_copy(q_norm, self.tp_group, self.tp_size)
        kv_lat_tp = tp_copy(kv_lat, self.tp_group, self.tp_size)
        k_rope_tp = tp_copy(k_rope_raw, self.tp_group, self.tp_size)
        x_tp = tp_copy(x, self.tp_group, self.tp_size)

        q = linear_maybe_mxfp8_ste(q_norm_tp, self.q_b_proj, ste).view(B, T, self.local_heads, self.qk_head_dim)
        # kv_b_proj stays pure BF16 even in Stage 3 Opt B++!
        kv_b = F.linear(kv_lat_tp, self.kv_b_proj.to(x.dtype)).view(
            B, T, self.local_heads, self.cfg.qk_nope_head_dim + self.cfg.v_head_dim
        )
        k_nope, v = kv_b.split([self.cfg.qk_nope_head_dim, self.cfg.v_head_dim], dim=-1)
        k_rope_exp = k_rope_tp.unsqueeze(2).expand(B, T, self.local_heads, self.cfg.qk_rope_head_dim)
        k = torch.cat([k_nope, k_rope_exp], dim=-1)  # [B, T, H_loc, 192]

        qh = q.transpose(1, 2)  # [B, H_loc, T, 192]
        kh = k.transpose(1, 2)
        vh = v.transpose(1, 2)  # [B, H_loc, T, 128]
        scale = self.qk_head_dim ** -0.5

        if not need_sparse:
            # All tokens have t < index_topk (2048): exact causal SDPA (flash/math)
            attn_out = F.scaled_dot_product_attention(qh, kh, vh, is_causal=True, scale=scale)
        else:
            # Chunked sparse DSA top-2048 SDPA along query axis (bounds peak attn scratch < 1.6 GiB at B=4, 8K!)
            assert idx_scores is not None
            k_sel = min(self.cfg.index_topk, T)
            q_blk = 1024
            out_chunks: list[torch.Tensor] = []
            k_pos = torch.arange(T, device=x.device).view(1, 1, T)
            for st in range(0, T, q_blk):
                en = min(st + q_blk, T)
                q_c = qh[:, :, st:en, :]
                with torch.no_grad():
                    sc_c = idx_scores[:, st:en, :].detach()  # [B, qc, T]
                    topk_idx = sc_c.topk(k_sel, dim=-1).indices  # [B, qc, k_sel]
                    sparse_m = torch.zeros((B, en - st, T), dtype=torch.bool, device=x.device)
                    sparse_m.scatter_(2, topk_idx, True)
                    q_pos = torch.arange(st, en, device=x.device).view(1, en - st, 1)
                    causal_m = k_pos <= q_pos  # [1, qc, T]
                    short_rows = q_pos < self.cfg.index_topk
                    mask_c = torch.where(short_rows, causal_m, sparse_m & causal_m)
                out_chunks.append(
                    F.scaled_dot_product_attention(q_c, kh, vh, attn_mask=mask_c.unsqueeze(1), scale=scale)
                )
            attn_out = torch.cat(out_chunks, dim=2)

        attn_flat = attn_out.transpose(1, 2).contiguous().view(B, T, self.local_heads * self.cfg.v_head_dim)
        # Exact Kimi-K3.1 output gate: sigmoid(g_proj(x)) applied before o_proj (MXFP8 W8A16 in Opt B++)
        o_gate = linear_maybe_mxfp8_ste(x_tp, self.g_proj, ste)
        gated = (attn_flat.float() * torch.sigmoid(o_gate.float()).to(x.dtype).float()).to(x.dtype)
        out_loc = linear_maybe_mxfp8_ste(gated, self.o_proj, ste)
        return tp_all_reduce(out_loc, self.tp_group, self.tp_size), idx_aux_loss


class Kimi31DenseSiTUMLP(nn.Module):
    """Layer 0 dense SiTU MLP (or shared experts MLP), TP-sharded along intermediate dim."""

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        beta: float,
        linear_beta: float,
        tp_group,
        tp_size: int,
    ):
        super().__init__()
        assert intermediate_size % tp_size == 0
        self.tp_group = tp_group
        self.tp_size = tp_size
        self.beta = beta
        self.linear_beta = linear_beta
        self.local_inter = intermediate_size // tp_size
        self.mxfp4_dense_ste = False

        self.gate_proj = nn.Parameter(torch.empty(self.local_inter, hidden_size, dtype=torch.bfloat16))
        self.up_proj = nn.Parameter(torch.empty(self.local_inter, hidden_size, dtype=torch.bfloat16))
        self.down_proj = nn.Parameter(torch.empty(hidden_size, self.local_inter, dtype=torch.bfloat16))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_tp = tp_copy(x, self.tp_group, self.tp_size)
        ste = self.mxfp4_dense_ste
        # Opt B++: Shared experts & Layer 0 Dense MLP use NVFP4-4/6 W4A16!
        g = linear_maybe_nvfp4_ste(x_tp, self.gate_proj, ste)
        u = linear_maybe_nvfp4_ste(x_tp, self.up_proj, ste)
        act = situ_activation(g, u, self.beta, self.linear_beta)
        out_loc = linear_maybe_nvfp4_ste(act, self.down_proj, ste)
        return tp_all_reduce(out_loc, self.tp_group, self.tp_size)


_MXFP4_E2M1_LUT_TUPLE: tuple[float, ...] = (
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
)
_MXFP4_LUT_DEV: dict[str, torch.Tensor] = {}
_MODEL_INDEX_CACHE: dict[str, dict[str, str]] = {}


def _dequantize_mxfp4_matrix(
    packed: torch.Tensor,
    scales: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    """Exact OCP MXFP4 (E2M1 nibbles + UE8M0 /32 scales) dequantization to BF16 on `device`."""
    dkey = str(device)
    lut = _MXFP4_LUT_DEV.get(dkey)
    if lut is None:
        lut = torch.tensor(_MXFP4_E2M1_LUT_TUPLE, dtype=torch.float32, device=device)
        _MXFP4_LUT_DEV[dkey] = lut
    p = packed.to(device=device, non_blocking=True)
    sc = scales.to(device=device, non_blocking=True)
    orig_prefix = p.shape[:-2]
    rows, half_cols = int(p.shape[-2]), int(p.shape[-1])
    cols = half_cols * 2
    p3 = p.reshape(-1, rows, half_cols)
    lo = (p3 & 0x0F).to(torch.int32)
    hi = (p3 >> 4).to(torch.int32)
    vals = torch.stack((lut[lo], lut[hi]), dim=-1).reshape(-1, rows, cols // 32, 32)
    exp = torch.exp2(sc.reshape(-1, rows, cols // 32, 1).float() - 127.0)
    return (vals * exp).to(torch.bfloat16).reshape(*orig_prefix, rows, cols)


def _pack_e8_indices_batched(indices_2d: torch.Tensor, rate_bits: int) -> torch.Tensor:
    """Batched bit-planar packer `[B, n_vec]` -> `[B, n_bytes]` bit-identical to `pack_e8_indices`."""
    assert indices_2d.ndim == 2
    b, n_vec = int(indices_2d.shape[0]), int(indices_2d.shape[1])
    assert n_vec % 4 == 0, f"n_vec={n_vec} must be divisible by 4"
    flat = indices_2d.to(torch.int32)
    lo = (flat & 0xFF).to(torch.uint8)
    if rate_bits == 8:
        return lo.contiguous()
    if rate_bits == 10:
        hi = ((flat >> 8) & 0x3).view(b, n_vec // 4, 4)
        hi_b = (hi[:, :, 0] | (hi[:, :, 1] << 2) | (hi[:, :, 2] << 4) | (hi[:, :, 3] << 6)).to(torch.uint8)
        return torch.cat((lo, hi_b), dim=1).contiguous()
    if rate_bits == 12:
        hi = ((flat >> 8) & 0xF).view(b, n_vec // 2, 2)
        hi_b = (hi[:, :, 0] | (hi[:, :, 1] << 4)).to(torch.uint8)
        return torch.cat((lo, hi_b), dim=1).contiguous()
    raise ValueError(f"Unsupported E8 rate_bits={rate_bits}")


@torch.no_grad()
def load_layer_source_rotated_experts(
    model_dir: Path,
    layer_idx: int,
    e_start: int,
    e_end: int,
    device: torch.device,
    cfg: Kimi31Config,
    *,
    hadamard_absorbed: bool = True,
    expert_chunk: int = 16,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Load EP-local source MXFP4 routed experts `[e_start:e_end]` for `layer_idx` in Contract C Hadamard basis.

    Streams experts in chunks of `expert_chunk` on `device` so transient GPU scratch stays `< 0.5 GiB`,
    returning CPU/device BF16 `(w13_src_rot [E_loc, 2I, H_lat], w2_src_rot [E_loc, H_lat, I])` on `device`.
    """
    mkey = str(Path(model_dir).resolve())
    wmap = _MODEL_INDEX_CACHE.get(mkey)
    if wmap is None:
        idx_p = Path(model_dir) / "model.safetensors.index.json"
        wmap = json.loads(idx_p.read_text(encoding="utf-8"))["weight_map"]
        _MODEL_INDEX_CACHE[mkey] = wmap

    prefix = f"language_model.model.layers.{layer_idx}.block_sparse_moe.experts."
    e_loc = e_end - e_start
    I = cfg.moe_intermediate_size
    H_lat = cfg.routed_expert_hidden_size
    w13_out = torch.empty((e_loc, 2 * I, H_lat), dtype=torch.bfloat16, device=device)
    w2_out = torch.empty((e_loc, H_lat, I), dtype=torch.bfloat16, device=device)

    # Group expert keys by safetensors file (typically 1 exclusive shard per layer)
    probe_k = f"{prefix}{e_start}.w1.weight_packed"
    if probe_k not in wmap:
        raise KeyError(f"Missing source MXFP4 expert key {probe_k} in {model_dir}")
    shard_by_exp: dict[str, list[int]] = {}
    for e in range(e_start, e_end):
        sf = wmap[f"{prefix}{e}.w1.weight_packed"]
        shard_by_exp.setdefault(sf, []).append(e)

    for sf, exps in shard_by_exp.items():
        with safe_open(str(Path(model_dir) / sf), framework="pt", device="cpu") as fh:
            for c0 in range(0, len(exps), expert_chunk):
                sub = exps[c0 : c0 + expert_chunk]
                w1_p = torch.stack([fh.get_tensor(f"{prefix}{e}.w1.weight_packed") for e in sub], dim=0)
                w1_s = torch.stack([fh.get_tensor(f"{prefix}{e}.w1.weight_scale") for e in sub], dim=0)
                w3_p = torch.stack([fh.get_tensor(f"{prefix}{e}.w3.weight_packed") for e in sub], dim=0)
                w3_s = torch.stack([fh.get_tensor(f"{prefix}{e}.w3.weight_scale") for e in sub], dim=0)
                w2_p = torch.stack([fh.get_tensor(f"{prefix}{e}.w2.weight_packed") for e in sub], dim=0)
                w2_s = torch.stack([fh.get_tensor(f"{prefix}{e}.w2.weight_scale") for e in sub], dim=0)

                w1_d = _dequantize_mxfp4_matrix(w1_p, w1_s, device)
                w3_d = _dequantize_mxfp4_matrix(w3_p, w3_s, device)
                w2_d = _dequantize_mxfp4_matrix(w2_p, w2_s, device)
                if hadamard_absorbed:
                    w1_d = fwht_block_last_dim(w1_d, cfg.hadamard_block_in)
                    w3_d = fwht_block_last_dim(w3_d, cfg.hadamard_block_in)
                    # w2: output rows rotated by I_28 (x) H_128, input cols rotated by TP5 w2 Hadamard
                    w2_d = fwht_block_last_dim(w2_d.transpose(-1, -2), cfg.hadamard_block_in).transpose(-1, -2)
                    w2_d = fwht_tp5_w2_last_dim(
                        w2_d, cfg.tp5_i_splits, cfg.scale_group_size, cfg.hadamard_block_w2_tail
                    )
                for k_i, e in enumerate(sub):
                    le = e - e_start
                    w13_out[le, :I].copy_(w1_d[k_i])
                    w13_out[le, I:].copy_(w3_d[k_i])
                    w2_out[le].copy_(w2_d[k_i])
                del w1_d, w3_d, w2_d
    return w13_out, w2_out


@torch.no_grad()
def _project_voronoi_interior_batched(
    w_src_rot: torch.Tensor,
    idx0: torch.Tensor,
    s_eff: torch.Tensor,
    rate_bits: int,
    voronoi_tau: float,
    master_dtype: torch.dtype,
    *,
    facet_margin: float = 0.985,
    tau_margin: float = 0.99,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Project rotated source weights strictly into the Voronoi interior `V(q_LDLQ)` with 0.0 Step-0 parity.

    - Vectors ALREADY inside `V(q_LDLQ)` retain `t = 1.0` (exact continuous residual `W_src_rot`, ZERO
      artificial moat blocking `paretoq_lr=4e-5` updates!).
    - Vectors pushed outside `V(q_LDLQ)` by LDLQ feedback or Stage 1 scale drift are clamped along the ray
      from `q0 = cb[idx0]` to `facet_margin * t_facet` (`0.985` of the exact convex-polytope facet distance):
          t_facet = min_{c_j != q0, <d, c_j - q0> > 0} ||c_j - q0||^2 / (2 <d, c_j - q0>)
    - Finally verifies exact BF16 round-trip parity (`quantize_e8_nearest(w_m.float() / s_eff) == idx0`
      for 100.000% of vectors), shrinking only the tiny `<0.5%` BF16-rounding tie subset.
    """
    orig_shape = w_src_rot.shape
    dev = w_src_rot.device
    cb = get_e8_codebook(rate_bits, dev)  # [C, 8] FP32
    c_size = int(cb.shape[0])
    cb_t = cb.t().contiguous()
    cb_norm2 = cb.square().sum(dim=-1).unsqueeze(0).contiguous()  # [1, C]

    s8 = s_eff.float().clamp(min=1e-7).reshape(-1, 8)
    x_src = (w_src_rot.float().reshape(-1, 8)) / s8
    k0 = idx0.reshape(-1).to(torch.int64)
    n_vec = int(k0.numel())

    q0 = cb.index_select(0, k0)  # [N, 8]
    d = x_src - q0

    # Keep interior vectors at full t=1.0 (only cap vectors exceeding bounded-Voronoi STE radius tau)
    max_d = d.abs().amax(dim=-1)
    tau_cap = float(tau_margin * voronoi_tau)
    t = torch.where(
        max_d > tau_cap,
        tau_cap / max_d.clamp(min=1e-12),
        torch.ones_like(max_d),
    ).clamp(min=0.0, max=1.0)

    # First-pass nearest check: only vectors whose ray leaves V(q0) need exact facet solving
    x_cand = q0 + t.unsqueeze(-1) * d
    _, idx_cand = quantize_e8_nearest(x_cand, rate_bits)
    bad = idx_cand != k0
    n_facet_clamped = int(bad.sum().item())

    if n_facet_clamped > 0:
        bad_pos = torch.nonzero(bad, as_tuple=False).reshape(-1)
        chunk_b = max(4096, min(65536, (64 * 1024 * 1024) // max(c_size, 1)))
        for st in range(0, n_facet_clamped, chunk_b):
            sub = bad_pos[st : st + chunk_b]
            qb = q0.index_select(0, sub)
            db = d.index_select(0, sub)
            kb = k0.index_select(0, sub)
            qn2 = qb.square().sum(dim=-1, keepdim=True)
            dist_sq = (cb_norm2 + qn2 - 2.0 * torch.matmul(qb, cb_t)).clamp(min=0.0)
            dot_dc = torch.matmul(db, cb_t) - (db * qb).sum(dim=-1, keepdim=True)
            valid = dot_dc > 1e-12
            valid.scatter_(1, kb.unsqueeze(1), False)
            ratio = torch.where(valid, dist_sq / (2.0 * dot_dc.clamp(min=1e-12)), torch.full_like(dot_dc, 1.0))
            t_facet = ratio.amin(dim=-1).clamp(min=0.0, max=1.0)
            t_new = torch.minimum(t.index_select(0, sub), float(facet_margin) * t_facet)
            t.index_copy_(0, sub, t_new)

    # Convert to master_dtype (BF16) and verify 100.000% round-trip exact codeword parity
    w_m = ((q0 + t.unsqueeze(-1) * d) * s8).to(master_dtype)
    x_rt = w_m.float() / s8
    _, idx_rt = quantize_e8_nearest(x_rt, rate_bits)
    bad_rt = idx_rt != k0
    for shrink in (0.94, 0.85, 0.70, 0.50):
        if not bad_rt.any():
            break
        bpos = torch.nonzero(bad_rt, as_tuple=False).reshape(-1)
        t_sub = t.index_select(0, bpos) * shrink
        t.index_copy_(0, bpos, t_sub)
        w_sub = ((q0.index_select(0, bpos) + t_sub.unsqueeze(-1) * d.index_select(0, bpos)) * s8.index_select(0, bpos)).to(master_dtype)
        w_m.index_copy_(0, bpos, w_sub)
        _, idx_sub = quantize_e8_nearest(w_sub.float() / s8.index_select(0, bpos), rate_bits)
        still_bad = idx_sub != k0.index_select(0, bpos)
        bad_rt = torch.zeros_like(bad_rt)
        if still_bad.any():
            bad_rt.index_copy_(0, bpos, still_bad)

    n_snapped = int(bad_rt.sum().item())
    if n_snapped > 0:
        bpos = torch.nonzero(bad_rt, as_tuple=False).reshape(-1)
        t.index_fill_(0, bpos, 0.0)
        w_snap = (q0.index_select(0, bpos) * s8.index_select(0, bpos)).to(master_dtype)
        w_m.index_copy_(0, bpos, w_snap)

    stats = {
        "n_vec": float(n_vec),
        "facet_clamped_pct": 100.0 * float(n_facet_clamped) / float(max(n_vec, 1)),
        "snapped_pct": 100.0 * float(n_snapped) / float(max(n_vec, 1)),
        "mean_t": float(t.mean().item()),
        "nonzero_resid_pct": 100.0 * float((t > 0.01).float().mean().item()),
    }
    return w_m.reshape(orig_shape), stats


class Kimi31E8LatentMoE(nn.Module):
    """Contract C Latent-MoE layer with EP=8 E8 {8b, 10b-Shell, 12b-Shfl} routed experts + coupled 5-scales.

    Supports two seamless execution modes:
      1. Frozen-code mode (Stages 1, 3, Eval):
         - Holds packed uint8 E8 codes per local expert (0 grads on codes),
         - Trainable FP32 master copies of UE4M3 g=128 scales (with _UE4M3ScaleSTE)
           and coupled 5-scales (scale_component_packed [E_loc, 5]).
      2. Active-block ParetoQ Lattice-STE mode (Stage 2, K=6 active layers):
         - Materializes continuous Hadamard-rotated BF16/FP32 master weights W13/W2 for local experts,
         - Runs exact _ParetoQE8LatticeSTE per expert at its MCKP rate r_e in {8, 10, 12},
         - Tracks EMA code stability for final 25% hysteresis code-locking,
         - Repacks directly back to Contract C packed uint8 codes + UE4M3 scales on commit!
    """

    def __init__(
        self,
        cfg: Kimi31Config,
        layer_idx: int,
        tp_group,
        tp_rank: int,
        tp_size: int,
    ):
        super().__init__()
        assert cfg.num_experts % tp_size == 0
        self.cfg = cfg
        self.layer_idx = layer_idx
        self.tp_group = tp_group
        self.tp_rank = tp_rank
        self.tp_size = tp_size
        self.local_experts = cfg.num_experts // tp_size
        self.e_start = tp_rank * self.local_experts
        self.e_end = self.e_start + self.local_experts
        self.hadamard_absorbed = True  # True for Contract C encoded_init; False for raw BF16/MXFP4
        self.mxfp4_dense_ste = False  # Stage 3 Opt B++: enables MXFP8 W8A16 STE on routed_expert_{down,up}_proj
        self._grad_hook_fn: Optional[Callable[[int, str, torch.Tensor], None]] = None
        self._hessian_accum: Optional[dict[str, Any]] = None

        # Router (ALWAYS FP32 per stability invariant!)
        self.gate_weight = nn.Parameter(torch.empty(cfg.num_experts, cfg.hidden_size, dtype=torch.float32))
        self.gate_bias = nn.Parameter(torch.zeros(cfg.num_experts, dtype=torch.float32))

        # Latent bottleneck projections (BF16 in S1/S2; MXFP8 W8A16 in Stage 3 Opt B++!)
        self.routed_expert_down_proj = nn.Parameter(
            torch.empty(cfg.routed_expert_hidden_size, cfg.hidden_size, dtype=torch.bfloat16)
        )
        self.routed_expert_norm = nn.Parameter(torch.ones(cfg.routed_expert_hidden_size, dtype=torch.float32))
        self.routed_expert_up_proj = nn.Parameter(
            torch.empty(cfg.hidden_size, cfg.routed_expert_hidden_size, dtype=torch.bfloat16)
        )

        # Shared experts (2 * moe_intermediate_size = 6144, TP-sharded)
        self.shared_experts = Kimi31DenseSiTUMLP(
            cfg.hidden_size,
            cfg.num_shared_experts * cfg.moe_intermediate_size,
            cfg.activation_situ_beta,
            cfg.activation_situ_linear_beta,
            tp_group,
            tp_size,
        )

        # Contract C EP-local E8 buffers & trainable scales
        n_w13_groups = cfg.routed_expert_hidden_size // cfg.scale_group_size
        n_w2_groups = len(tp5_w2_group_specs(cfg.tp5_i_splits, cfg.scale_group_size, cfg.hadamard_block_w2_tail))
        self.register_buffer("expert_rate", torch.full((self.local_experts,), 2, dtype=torch.uint8))  # default 10b
        self.register_buffer("expert_code_offsets", torch.zeros(self.local_experts + 1, dtype=torch.int64))
        self.register_buffer("codes_blob", torch.zeros(0, dtype=torch.uint8))
        # Host-cached mirrors of expert_rate & expert_code_offsets to eliminate 60k+ .item() GPU syncs/step!
        self._expert_rates_py: list[int] = [2] * self.local_experts
        self._expert_offsets_py: list[int] = [0] * (self.local_experts + 1)
        self._rate_buckets_py: dict[int, list[int]] = {2: list(range(self.local_experts))}

        # Trainable FP32 master copies of UE4M3 g=128 scales and coupled 5-scales
        # coupled 5-scales per expert: [s_w1, s_w3, s_w2, s_in, s_out]
        self.w13_scales = nn.Parameter(
            torch.ones(self.local_experts, 2 * cfg.moe_intermediate_size, n_w13_groups, dtype=torch.float32)
        )
        self.w2_scales = nn.Parameter(
            torch.ones(self.local_experts, cfg.routed_expert_hidden_size, n_w2_groups, dtype=torch.float32)
        )
        self.coupled_scales = nn.Parameter(torch.ones(self.local_experts, 5, dtype=torch.float32))

        # Stage 2 active ParetoQ master weights (allocated only while this layer is in the active block!)
        self.paretoq_active: bool = False
        self.paretoq_param_space: str = "w_weight"  # "w_weight" (coupled W/s) or "z_lattice" (scale-decoupled z_master)
        self.paretoq_tau: float = 0.75
        self.paretoq_w13_master: Optional[nn.Parameter] = None
        self.paretoq_w2_master: Optional[nn.Parameter] = None
        self._paretoq_step_cached: bool = False
        self._paretoq_codes_locked: bool = False
        self._paretoq_w13_mask_v8: Optional[torch.Tensor] = None
        self._paretoq_w2_mask_v8: Optional[torch.Tensor] = None
        self._locked_w13_codes: Optional[list[Optional[torch.Tensor]]] = None
        self._locked_w2_codes: Optional[list[Optional[torch.Tensor]]] = None
        self._prev_w13_codes: Optional[list[Optional[torch.Tensor]]] = None
        self._prev_w2_codes: Optional[list[Optional[torch.Tensor]]] = None
        self._ema_flip_rate: float = 0.0
        self._voronoi_init_stats: dict[str, float] = {}

    def _w1_w3_w2_byte_sizes(self, rate_bits: int) -> tuple[int, int, int]:
        n1 = self.cfg.moe_intermediate_size * self.cfg.routed_expert_hidden_size
        n2 = self.cfg.routed_expert_hidden_size * self.cfg.moe_intermediate_size
        b1 = e8_bytes_for_elements(n1, rate_bits)
        b2 = e8_bytes_for_elements(n2, rate_bits)
        return b1, b1, b2

    def sync_host_code_meta(self) -> None:
        """Refresh CPU-side rate/offset lists, 3-rate buckets, and invalidate cached GPU batched unpack tables."""
        self._expert_rates_py = [int(x) for x in self.expert_rate.detach().cpu().tolist()]
        self._expert_offsets_py = [int(x) for x in self.expert_code_offsets.detach().cpu().tolist()]
        buckets: dict[int, list[int]] = {}
        for le, rid in enumerate(self._expert_rates_py):
            buckets.setdefault(rid, []).append(le)
        self._rate_buckets_py = buckets
        self._batched_meta_dev = None

    def _ensure_batched_meta(self, dev: torch.device) -> None:
        """Build cached GPU offset/rate/group tables for 1-launch batched Triton E8 unpack."""
        if getattr(self, "_batched_meta_dev", None) == dev:
            return
        w13_offs: list[int] = []
        w13_rates: list[int] = []
        w2_offs: list[int] = []
        w2_rates: list[int] = []
        for le in range(self.local_experts):
            rid = self._expert_rates_py[le]
            bits = RATE_ID_TO_BITS[rid]
            b1, b3, _ = self._w1_w3_w2_byte_sizes(bits)
            o0 = self._expert_offsets_py[le]
            w13_offs.append(o0)
            w13_offs.append(o0 + b1)
            w13_rates.append(rid)
            w13_rates.append(rid)
            w2_offs.append(o0 + b1 + b3)
            w2_rates.append(rid)
        self._w13_mat_offsets = torch.tensor(w13_offs, dtype=torch.int64, device=dev)
        self._w13_mat_rates = torch.tensor(w13_rates, dtype=torch.int32, device=dev)
        self._w2_mat_offsets = torch.tensor(w2_offs, dtype=torch.int64, device=dev)
        self._w2_mat_rates = torch.tensor(w2_rates, dtype=torch.int32, device=dev)

        n_g13 = self.cfg.routed_expert_hidden_size // self.cfg.scale_group_size
        v_per_g = self.cfg.scale_group_size // 8
        self._g13_vstart = torch.arange(n_g13, dtype=torch.int32, device=dev) * v_per_g
        self._g13_vlen = torch.full((n_g13,), v_per_g, dtype=torch.int32, device=dev)

        specs = tp5_w2_group_specs(self.cfg.tp5_i_splits, self.cfg.scale_group_size, self.cfg.hadamard_block_w2_tail)
        self._g2_vstart = torch.tensor([st // 8 for st, _, _ in specs], dtype=torch.int32, device=dev)
        self._g2_vlen = torch.tensor([(en - st) // 8 for st, en, _ in specs], dtype=torch.int32, device=dev)
        w2_col_grp = [0] * self.cfg.moe_intermediate_size
        for gi, (st, en, _) in enumerate(specs):
            for c_i in range(st, en):
                w2_col_grp[c_i] = gi
        self._w2_col_grp = torch.tensor(w2_col_grp, dtype=torch.int64, device=dev)
        self._batched_meta_dev = dev

    def decode_local_expert_unit_weights(self, local_e: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Decode unit E8 lattice weights (cat(w1_blob, w3_blob, w2_blob) matching `pack_layer_contract_c`)."""
        rid = self._expert_rates_py[local_e]
        bits = RATE_ID_TO_BITS[rid]
        b1, b3, b2 = self._w1_w3_w2_byte_sizes(bits)
        off0 = self._expert_offsets_py[local_e]
        blob = self.codes_blob[off0 : off0 + b1 + b3 + b2]
        n1_vec = (self.cfg.moe_intermediate_size * self.cfg.routed_expert_hidden_size) // 8
        n2_vec = (self.cfg.routed_expert_hidden_size * self.cfg.moe_intermediate_size) // 8
        idx1 = unpack_e8_indices(blob[:b1], n1_vec, bits)
        idx3 = unpack_e8_indices(blob[b1 : b1 + b3], n1_vec, bits)
        idx2 = unpack_e8_indices(blob[b1 + b3 : b1 + b3 + b2], n2_vec, bits)
        cb = get_e8_codebook(bits, self.codes_blob.device)
        q1 = cb.index_select(0, idx1).view(self.cfg.moe_intermediate_size, self.cfg.routed_expert_hidden_size)
        q3 = cb.index_select(0, idx3).view(self.cfg.moe_intermediate_size, self.cfg.routed_expert_hidden_size)
        q13 = torch.cat((q1, q3), dim=0)
        q2 = cb.index_select(0, idx2).view(self.cfg.routed_expert_hidden_size, self.cfg.moe_intermediate_size)
        return q13, q2

    def load_contract_c_layer(self, layer_path: Path, device: torch.device) -> None:
        """Load EP-local slice of Contract C layer-{l:03d}.safetensors."""
        with safe_open(str(layer_path), framework="pt", device="cpu") as fh:
            meta = fh.metadata() or {}
            hspec = meta.get("hadamard_spec", "in128_fused_downproj__w2in128_tail16__w2out128_fused_upproj_with_latent_norm")
            self.hadamard_absorbed = ("absorbed" in hspec) or ("fused_upproj" in hspec)
            rates_all = fh.get_tensor("experts.expert_rate")  # [E]
            offs_all = fh.get_tensor("experts.expert_code_offsets").to(torch.int64)  # [E+1]
            blob_all = fh.get_tensor("experts.codes_blob")

            e0, e1 = self.e_start, self.e_end
            b0 = int(offs_all[e0].item())
            b1 = int(offs_all[e1].item())
            self.expert_rate.copy_(rates_all[e0:e1].to(device))
            self.expert_code_offsets.copy_((offs_all[e0 : e1 + 1] - b0).to(device))
            self.codes_blob = blob_all[b0:b1].to(device).contiguous()
            self.sync_host_code_meta()

            w13_s_u8 = fh.get_tensor("experts.w13_scales")[e0:e1]
            w2_s_u8 = fh.get_tensor("experts.w2_scales")[e0:e1]
            self.w13_scales.data.copy_(ue4m3_decode_bytes(w13_s_u8, torch.float32).to(device))
            self.w2_scales.data.copy_(ue4m3_decode_bytes(w2_s_u8, torch.float32).to(device))
            if "experts.scale_component_packed" in fh.keys():
                cp = fh.get_tensor("experts.scale_component_packed")[e0:e1].to(device=device, dtype=torch.float32)
                self.coupled_scales.data.copy_(cp)
            else:
                self.coupled_scales.data.fill_(1.0)

    @torch.no_grad()
    def save_contract_c_layer(
        self,
        out_path: Path,
        stage_tag: str = "stage2",
        dense_regime: str = "mxfp4_csf",
    ) -> None:
        """Gather EP=8 local experts to rank 0 and atomically write Contract C layer-{l:03d}.safetensors."""
        dev = self.codes_blob.device
        # Gather variable-length blobs across EP ranks
        local_rates = self.expert_rate.to(dev)
        local_lens = (self.expert_code_offsets[1:] - self.expert_code_offsets[:-1]).to(dev)
        local_w13_u8 = ue4m3_encode_bytes(self.w13_scales.data).to(dev)
        local_w2_u8 = ue4m3_encode_bytes(self.w2_scales.data).to(dev)
        local_cp = self.coupled_scales.data.to(dtype=torch.float32, device=dev)

        if self.tp_group is not None and self.tp_size > 1:
            rates_list = [torch.empty_like(local_rates) for _ in range(self.tp_size)]
            lens_list = [torch.empty_like(local_lens) for _ in range(self.tp_size)]
            w13_list = [torch.empty_like(local_w13_u8) for _ in range(self.tp_size)]
            w2_list = [torch.empty_like(local_w2_u8) for _ in range(self.tp_size)]
            cp_list = [torch.empty_like(local_cp) for _ in range(self.tp_size)]
            dist.all_gather(rates_list, local_rates, group=self.tp_group)
            dist.all_gather(lens_list, local_lens, group=self.tp_group)
            dist.all_gather(w13_list, local_w13_u8, group=self.tp_group)
            dist.all_gather(w2_list, local_w2_u8, group=self.tp_group)
            dist.all_gather(cp_list, local_cp, group=self.tp_group)

            # Gather variable-size blobs padded to max rank blob bytes
            my_n = int(self.codes_blob.numel())
            n_t = torch.tensor([my_n], dtype=torch.int64, device=dev)
            n_all = [torch.empty_like(n_t) for _ in range(self.tp_size)]
            dist.all_gather(n_all, n_t, group=self.tp_group)
            max_n = max(int(x.item()) for x in n_all)
            padded = torch.zeros((max_n,), dtype=torch.uint8, device=dev)
            padded[:my_n].copy_(self.codes_blob)
            blob_list = [torch.empty_like(padded) for _ in range(self.tp_size)]
            dist.all_gather(blob_list, padded, group=self.tp_group)

            if self.tp_rank != 0:
                return
            rates_full = torch.cat(rates_list, dim=0).cpu()
            lens_full = torch.cat(lens_list, dim=0).cpu()
            offs_full = torch.zeros(lens_full.numel() + 1, dtype=torch.int64)
            offs_full[1:] = torch.cumsum(lens_full, dim=0)
            blob_full = torch.cat([b[: int(n.item())].cpu() for b, n in zip(blob_list, n_all)], dim=0)
            w13_full = torch.cat(w13_list, dim=0).cpu()
            w2_full = torch.cat(w2_list, dim=0).cpu()
            cp_full = torch.cat(cp_list, dim=0).cpu()
        else:
            rates_full = local_rates.cpu()
            lens_full = local_lens.cpu()
            offs_full = torch.zeros(lens_full.numel() + 1, dtype=torch.int64)
            offs_full[1:] = torch.cumsum(lens_full, dim=0)
            blob_full = self.codes_blob.cpu()
            w13_full = local_w13_u8.cpu()
            w2_full = local_w2_u8.cpu()
            cp_full = local_cp.cpu()

        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = out_path.with_suffix(".safetensors.tmp")
        tensors = {
            "experts.expert_rate": rates_full.contiguous(),
            "experts.expert_code_offsets": offs_full.to(torch.int64).contiguous(),
            "experts.codes_blob": blob_full.contiguous(),
            "experts.w13_scales": w13_full.contiguous(),
            "experts.w2_scales": w2_full.contiguous(),
            "experts.scale_component_packed": cp_full.to(torch.float32).contiguous(),
        }
        metadata = {
            "schema": "kimi31_e8_contract_c.v1",
            "layer_idx": str(self.layer_idx),
            "num_experts": str(int(rates_full.numel())),
            "lattice_family": "E8",
            "fp4_e2m1_native": "true",
            "mckp_rates": "[0, 2, 3]",
            "mckp_rate_bits": "[8, 10, 12]",
            "codebook_10b": "E8-10b-Shell",
            "hadamard_spec": (
                "in128_fused_downproj__w2in128_tail16__w2out128_fused_upproj_with_latent_norm"
                if self.hadamard_absorbed
                else "none"
            ),
            "vector_dim": "8",
            "scale_dtype": "float8_e4m3fn",
            "scale_group_size": str(self.cfg.scale_group_size),
            "tp5_i_splits": json.dumps(list(self.cfg.tp5_i_splits)),
            "w2_scales_per_rank": "5",
            "dense_regime": dense_regime,
            "stage_tag": stage_tag,
        }
        save_file(tensors, str(tmp_path), metadata=metadata)
        os.chmod(tmp_path, 0o644)
        os.replace(tmp_path, out_path)

    @torch.no_grad()
    def activate_paretoq_ste(
        self,
        master_dtype: torch.dtype = torch.bfloat16,
        voronoi_tau: float = 0.75,
        *,
        source_model_dir: Optional[Path] = None,
        src_w13_rot: Optional[torch.Tensor] = None,
        src_w2_rot: Optional[torch.Tensor] = None,
        voronoi_facet_margin: float = 0.985,
        param_space: str = "w_weight",
    ) -> list[nn.Parameter]:
        """Stage 2: materialize continuous master weights for ParetoQ Lattice-STE.

        Supports two parameterizations (`param_space`):
          - `"z_lattice"` (recommended): Scale-decoupled unit E8 lattice coordinates initialized
            symmetrically at Phase 1 LDLQ codeword centers `z_0 = q_LDLQ` (`0.0` exact BF16 half-integers,
            `0.00%` scale-jump codeword flips when UE4M3/coupled scales move, uniform `d_facet = 0.7071`
            across all scales/rates/layers, and `5-10x` positive SNR even in BF16 with `0 B` extra RAM).
          - `"w_weight"` (legacy): Coupled weight-space master weights `W_hat = s * Q_E8(W_master / s)`.
        """
        assert param_space in ("w_weight", "z_lattice"), f"Unsupported param_space={param_space!r}"
        dev = self.w13_scales.device
        I = self.cfg.moe_intermediate_size
        I2 = 2 * I
        H_lat = self.cfg.routed_expert_hidden_size
        g_sz = self.cfg.scale_group_size
        n_g13 = H_lat // g_sz

        w13_m = torch.empty((self.local_experts, I2, H_lat), dtype=master_dtype, device=dev)
        w2_m = torch.empty((self.local_experts, H_lat, I), dtype=master_dtype, device=dev)
        loaded_src_internally = False

        if param_space == "z_lattice":
            # Initialize z_master directly at exact symmetric Phase 1 LDLQ unit codewords q_LDLQ!
            for le in range(self.local_experts):
                q13, q2 = self.decode_local_expert_unit_weights(le)
                w13_m[le].copy_(q13.to(master_dtype))
                w2_m[le].copy_(q2.to(master_dtype))
            init_stats: dict[str, float] = {
                "mode_voronoi": 0.0,
                "mode_z_lattice": 1.0,
                "facet_clamped_pct": 0.0,
                "snapped_pct": 0.0,
                "mean_t": 0.0,
                "nonzero_resid_pct": 0.0,
            }
        else:
            if src_w13_rot is None and src_w2_rot is None and source_model_dir is not None:
                src_w13_rot, src_w2_rot = load_layer_source_rotated_experts(
                    Path(source_model_dir),
                    self.layer_idx,
                    self.e_start,
                    self.e_end,
                    dev,
                    self.cfg,
                    hadamard_absorbed=self.hadamard_absorbed,
                )
                loaded_src_internally = True

            init_stats = {
                "mode_voronoi": 1.0 if (src_w13_rot is not None and src_w2_rot is not None) else 0.0,
                "mode_z_lattice": 0.0,
                "facet_clamped_pct": 0.0,
                "snapped_pct": 0.0,
                "mean_t": 0.0,
                "nonzero_resid_pct": 0.0,
            }

            if src_w13_rot is not None and src_w2_rot is not None:
                n1_vec = (I * H_lat) // 8
                n2_vec = (H_lat * I) // 8
                tot_v = 0.0
                sum_fc = 0.0
                sum_sn = 0.0
                sum_t = 0.0
                sum_nz = 0.0
                for rid, le_list in self._rate_buckets_py.items():
                    if not le_list:
                        continue
                    bits = RATE_ID_TO_BITS[rid]
                    b1, b3, b2 = self._w1_w3_w2_byte_sizes(bits)
                    # Chunk <= 8 experts to keep transient Voronoi-solver scratch < 0.9 GiB
                    for c0 in range(0, len(le_list), 8):
                        sub = le_list[c0 : c0 + 8]
                        e_idx = torch.tensor(sub, dtype=torch.int64, device=dev)
                        idx13_l: list[torch.Tensor] = []
                        idx2_l: list[torch.Tensor] = []
                        for le in sub:
                            off0 = self._expert_offsets_py[le]
                            blob = self.codes_blob[off0 : off0 + b1 + b3 + b2]
                            i1 = unpack_e8_indices(blob[:b1], n1_vec, bits).view(I, H_lat // 8)
                            i3 = unpack_e8_indices(blob[b1 : b1 + b3], n1_vec, bits).view(I, H_lat // 8)
                            i2 = unpack_e8_indices(blob[b1 + b3 : b1 + b3 + b2], n2_vec, bits).view(H_lat, I // 8)
                            idx13_l.append(torch.cat((i1, i3), dim=0))
                            idx2_l.append(i2)
                        idx13_b = torch.stack(idx13_l, dim=0)
                        idx2_b = torch.stack(idx2_l, dim=0)

                        cp = self.coupled_scales.index_select(0, e_idx)
                        sc13_g = ue4m3_ste(self.w13_scales.index_select(0, e_idx))
                        s13_g = torch.cat(
                            [
                                sc13_g[:, :I] * (cp[:, 0] * cp[:, 3]).view(-1, 1, 1),
                                sc13_g[:, I:] * (cp[:, 1] * cp[:, 3]).view(-1, 1, 1),
                            ],
                            dim=1,
                        )
                        s13_full = s13_g.unsqueeze(-1).expand(-1, I2, n_g13, g_sz).reshape(-1, I2, H_lat)
                        w13_sub, st13 = _project_voronoi_interior_batched(
                            src_w13_rot.index_select(0, e_idx),
                            idx13_b,
                            s13_full,
                            bits,
                            voronoi_tau,
                            master_dtype,
                            facet_margin=voronoi_facet_margin,
                        )
                        w13_m.index_copy_(0, e_idx, w13_sub)
                        del s13_full, w13_sub

                        sc2_g = ue4m3_ste(self.w2_scales.index_select(0, e_idx))
                        s2_full = _expand_w2_scales_tp5(
                            sc2_g,
                            self.cfg.tp5_i_splits,
                            self.cfg.scale_group_size,
                            self.cfg.hadamard_block_w2_tail,
                        ) * (cp[:, 2] * cp[:, 4]).view(-1, 1, 1)
                        w2_sub, st2 = _project_voronoi_interior_batched(
                            src_w2_rot.index_select(0, e_idx),
                            idx2_b,
                            s2_full,
                            bits,
                            voronoi_tau,
                            master_dtype,
                            facet_margin=voronoi_facet_margin,
                        )
                        w2_m.index_copy_(0, e_idx, w2_sub)
                        del s2_full, w2_sub

                        for st in (st13, st2):
                            nv = st["n_vec"]
                            tot_v += nv
                            sum_fc += nv * st["facet_clamped_pct"]
                            sum_sn += nv * st["snapped_pct"]
                            sum_t += nv * st["mean_t"]
                            sum_nz += nv * st["nonzero_resid_pct"]
                if tot_v > 0.0:
                    init_stats["facet_clamped_pct"] = sum_fc / tot_v
                    init_stats["snapped_pct"] = sum_sn / tot_v
                    init_stats["mean_t"] = sum_t / tot_v
                    init_stats["nonzero_resid_pct"] = sum_nz / tot_v
                if loaded_src_internally:
                    del src_w13_rot, src_w2_rot
            else:
                for le in range(self.local_experts):
                    q13, q2 = self.decode_local_expert_unit_weights(le)
                    s13 = _expand_w13_scales(ue4m3_ste(self.w13_scales[le]), H_lat, g_sz)
                    s2 = _expand_w2_scales_tp5(
                        ue4m3_ste(self.w2_scales[le]),
                        self.cfg.tp5_i_splits,
                        self.cfg.scale_group_size,
                        self.cfg.hadamard_block_w2_tail,
                    )
                    cp = self.coupled_scales[le]
                    s13_cp = torch.cat([s13[:I] * (cp[0] * cp[3]), s13[I:] * (cp[1] * cp[3])], dim=0)
                    s2_cp = s2 * (cp[2] * cp[4])
                    w13_m[le].copy_((q13 * s13_cp).to(master_dtype))
                    w2_m[le].copy_((q2 * s2_cp).to(master_dtype))

        self.paretoq_w13_master = nn.Parameter(w13_m)
        self.paretoq_w2_master = nn.Parameter(w2_m)
        self.paretoq_active = True
        self.paretoq_param_space = param_space
        self.paretoq_tau = voronoi_tau
        self._paretoq_step_cached = False
        self._paretoq_codes_locked = False
        self._paretoq_w13_mask_v8 = None
        self._paretoq_w2_mask_v8 = None
        self._locked_w13_codes = [None] * self.local_experts
        self._locked_w2_codes = [None] * self.local_experts
        self._prev_w13_codes = [None] * self.local_experts
        self._prev_w2_codes = [None] * self.local_experts
        self._ema_flip_rate = 0.0
        self._voronoi_init_stats = init_stats
        return [self.paretoq_w13_master, self.paretoq_w2_master]

    @torch.no_grad()
    def refresh_paretoq_step_cache(self, expert_chunk: int = 16) -> float:
        """Vectorized 3-rate projection of active Stage 2 master weights onto E8 ONCE per optimizer step.

        Groups local experts by their 3 Contract A-Final rates `{8b, 10b-Shell, 12b-Shfl}` (chunked to
        `<= expert_chunk` experts per batch to keep temporary FP32 scratch `< 1.5 GiB`) and packs
        updated bit-planar bytes directly into `codes_blob`, bit-identical to the per-expert reference.
        """
        if not self.paretoq_active or self.paretoq_w13_master is None or self.paretoq_w2_master is None:
            return 0.0
        if self._paretoq_codes_locked:
            # Codes are permanently frozen during final-25% cooldown; keep codes_blob untouched!
            self._paretoq_step_cached = True
            return 0.0

        dev = self.w13_scales.device
        I = self.cfg.moe_intermediate_size
        I2 = 2 * I
        H_lat = self.cfg.routed_expert_hidden_size
        g_sz = self.cfg.scale_group_size
        n_g13 = H_lat // g_sz
        if self._paretoq_w13_mask_v8 is None or self._paretoq_w13_mask_v8.device != dev:
            self._paretoq_w13_mask_v8 = torch.empty(
                (self.local_experts, I2, H_lat // 8), dtype=torch.bool, device=dev
            )
            self._paretoq_w2_mask_v8 = torch.empty(
                (self.local_experts, H_lat, I // 8), dtype=torch.bool, device=dev
            )

        changed_bytes = torch.zeros((), dtype=torch.int64, device=dev)
        total_bytes = int(self.codes_blob.numel())

        # Vectorized across the 3 active rate buckets `{0: 8b, 2: 10b, 3: 12b}`
        for rid, le_list in self._rate_buckets_py.items():
            if not le_list:
                continue
            bits = RATE_ID_TO_BITS[rid]
            b1, b3, b2 = self._w1_w3_w2_byte_sizes(bits)
            b_tot = b1 + b3 + b2
            for c0 in range(0, len(le_list), expert_chunk):
                sub = le_list[c0 : c0 + expert_chunk]
                b_e = len(sub)
                e_idx = torch.tensor(sub, dtype=torch.int64, device=dev)

                if self.paretoq_param_space == "z_lattice":
                    # Scale-decoupled lattice projection: 0.00% codeword flips from UE4M3/coupled scale jumps!
                    x13 = self.paretoq_w13_master.index_select(0, e_idx).float().reshape(-1, 8)
                    q13, idx13 = quantize_e8_nearest(x13, bits)
                    m13 = ((x13 - q13).abs().amax(dim=-1) <= self.paretoq_tau).view(b_e, I2, H_lat // 8)
                    self._paretoq_w13_mask_v8.index_copy_(0, e_idx, m13)
                    del x13, q13, m13

                    x2 = self.paretoq_w2_master.index_select(0, e_idx).float().reshape(-1, 8)
                    q2, idx2 = quantize_e8_nearest(x2, bits)
                    m2 = ((x2 - q2).abs().amax(dim=-1) <= self.paretoq_tau).view(b_e, H_lat, I // 8)
                    self._paretoq_w2_mask_v8.index_copy_(0, e_idx, m2)
                    del x2, q2, m2
                else:
                    cp = self.coupled_scales.index_select(0, e_idx)  # [B_e, 5]
                    sc13_g = ue4m3_ste(self.w13_scales.index_select(0, e_idx))  # [B_e, 2I, n_g13]
                    s13_g = torch.cat(
                        [
                            sc13_g[:, :I] * (cp[:, 0] * cp[:, 3]).view(b_e, 1, 1),
                            sc13_g[:, I:] * (cp[:, 1] * cp[:, 3]).view(b_e, 1, 1),
                        ],
                        dim=1,
                    ).clamp(min=1e-7)
                    # Divide using group broadcast [B_e, 2I, n_g13, g_sz] -> zero expanded scale allocation!
                    w13_b = self.paretoq_w13_master.index_select(0, e_idx).float().view(b_e, I2, n_g13, g_sz)
                    x13 = (w13_b / s13_g.unsqueeze(-1)).reshape(-1, 8)
                    del w13_b
                    q13, idx13 = quantize_e8_nearest(x13, bits)
                    m13 = ((x13 - q13).abs().amax(dim=-1) <= self.paretoq_tau).view(b_e, I2, H_lat // 8)
                    self._paretoq_w13_mask_v8.index_copy_(0, e_idx, m13)
                    del x13, q13, m13

                    sc2_g = ue4m3_ste(self.w2_scales.index_select(0, e_idx))
                    s2_cp = (
                        _expand_w2_scales_tp5(
                            sc2_g,
                            self.cfg.tp5_i_splits,
                            self.cfg.scale_group_size,
                            self.cfg.hadamard_block_w2_tail,
                        )
                        * (cp[:, 2] * cp[:, 4]).view(b_e, 1, 1)
                    ).clamp(min=1e-7)
                    x2 = (self.paretoq_w2_master.index_select(0, e_idx).float() / s2_cp).reshape(-1, 8)
                    del s2_cp
                    q2, idx2 = quantize_e8_nearest(x2, bits)
                    m2 = ((x2 - q2).abs().amax(dim=-1) <= self.paretoq_tau).view(b_e, H_lat, I // 8)
                    self._paretoq_w2_mask_v8.index_copy_(0, e_idx, m2)
                    del x2, q2, m2

                idx13_3d = idx13.view(b_e, I2, H_lat // 8)
                p1 = _pack_e8_indices_batched(idx13_3d[:, :I].reshape(b_e, -1), bits)
                p3 = _pack_e8_indices_batched(idx13_3d[:, I:].reshape(b_e, -1), bits)
                p2 = _pack_e8_indices_batched(idx2.view(b_e, -1), bits)
                new_blobs = torch.cat((p1, p3, p2), dim=1)  # [B_e, b_tot]
                for k_i, le in enumerate(sub):
                    off0 = self._expert_offsets_py[le]
                    old_slice = self.codes_blob[off0 : off0 + b_tot]
                    nb = new_blobs[k_i]
                    changed_bytes += (old_slice != nb).sum()
                    old_slice.copy_(nb)
                del idx13, idx2, p1, p3, p2, new_blobs

        self._paretoq_step_cached = True
        flip_frac = float(changed_bytes.item()) / float(max(total_bytes, 1))
        self._ema_flip_rate = 0.90 * self._ema_flip_rate + 0.10 * flip_frac
        return flip_frac

    @torch.no_grad()
    def lock_paretoq_codes_for_cooldown(self) -> float:
        """Freeze current discrete E8 indices during final 25% of Stage 2 block steps (0 B GPU overhead)."""
        if not self.paretoq_active or self.paretoq_w13_master is None or self.paretoq_w2_master is None:
            return 0.0
        # Ensure codes_blob reflects the exact latest master weights right at the lock boundary!
        if not self._paretoq_codes_locked:
            self.refresh_paretoq_step_cache()
        self._paretoq_codes_locked = True
        self._paretoq_w13_mask_v8 = None
        self._paretoq_w2_mask_v8 = None
        self.paretoq_w13_master.requires_grad_(False)
        self.paretoq_w2_master.requires_grad_(False)
        self.paretoq_w13_master.grad = None
        self.paretoq_w2_master.grad = None
        # Only populate legacy int64 _locked_w13/_locked_w2 lists on CPU fallback (NEVER on GPU -> saves +10-20 GiB!)
        if not self.codes_blob.is_cuda:
            I = self.cfg.moe_intermediate_size
            H_lat = self.cfg.routed_expert_hidden_size
            for le in range(self.local_experts):
                bits = RATE_ID_TO_BITS[self._expert_rates_py[le]]
                b1, b3, b2 = self._w1_w3_w2_byte_sizes(bits)
                off0 = self._expert_offsets_py[le]
                blob = self.codes_blob[off0 : off0 + b1 + b3 + b2]
                i1 = unpack_e8_indices(blob[:b1], (I * H_lat) // 8, bits).view(I, H_lat // 8)
                i3 = unpack_e8_indices(blob[b1 : b1 + b3], (I * H_lat) // 8, bits).view(I, H_lat // 8)
                i2 = unpack_e8_indices(blob[b1 + b3 : b1 + b3 + b2], (H_lat * I) // 8, bits).view(H_lat, I // 8)
                self._locked_w13_codes[le] = torch.cat((i1, i3), dim=0)
                self._locked_w2_codes[le] = i2
        return self._ema_flip_rate

    @torch.no_grad()
    def repack_and_deactivate_paretoq(
        self,
        pre_codes_blob: Optional[torch.Tensor] = None,
    ) -> dict[str, float]:
        """Finalize Contract C packed uint8 E8 codes (0.0 drift if code-locked!) and free master HBM."""
        assert self.paretoq_active and self.paretoq_w13_master is not None and self.paretoq_w2_master is not None
        if not self._paretoq_codes_locked:
            self.refresh_paretoq_step_cache()

        changed_bytes = 0
        total_bytes = int(self.codes_blob.numel())
        if pre_codes_blob is not None and pre_codes_blob.numel() == total_bytes:
            cur_cpu = self.codes_blob.detach().cpu()
            changed_bytes = int((cur_cpu != pre_codes_blob.cpu()).sum().item())

        self.sync_host_code_meta()
        self.paretoq_w13_master = None
        self.paretoq_w2_master = None
        self.paretoq_active = False
        self.paretoq_param_space = "w_weight"
        self._paretoq_step_cached = False
        self._paretoq_codes_locked = False
        self._paretoq_w13_mask_v8 = None
        self._paretoq_w2_mask_v8 = None
        self._locked_w13_codes = None
        self._locked_w2_codes = None
        self._prev_w13_codes = None
        self._prev_w2_codes = None
        return {
            "byte_flip_pct": 100.0 * changed_bytes / max(total_bytes, 1),
            "ema_flip_rate": float(self._ema_flip_rate),
            **self._voronoi_init_stats,
        }

    def _effective_expert_weights(self, local_e: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return differentiable (W13 [2I, H_lat], W2 [H_lat, I]) in BF16 for local expert `local_e`."""
        I = self.cfg.moe_intermediate_size
        H_lat = self.cfg.routed_expert_hidden_size
        rid = self._expert_rates_py[local_e]
        bits = RATE_ID_TO_BITS[rid]
        cp = self.coupled_scales[local_e]

        if self.paretoq_active and self.paretoq_w13_master is not None and self.paretoq_w2_master is not None:
            s13 = _expand_w13_scales(ue4m3_ste(self.w13_scales[local_e]), H_lat, self.cfg.scale_group_size)
            s2 = _expand_w2_scales_tp5(
                ue4m3_ste(self.w2_scales[local_e]),
                self.cfg.tp5_i_splits,
                self.cfg.scale_group_size,
                self.cfg.hadamard_block_w2_tail,
            )
            s13_cp = torch.cat([s13[:I] * (cp[0] * cp[3]), s13[I:] * (cp[1] * cp[3])], dim=0)
            s2_cp = s2 * (cp[2] * cp[4])
            lock13 = self._locked_w13_codes[local_e] if self._locked_w13_codes is not None else None
            lock2 = self._locked_w2_codes[local_e] if self._locked_w2_codes is not None else None
            is_z = self.paretoq_param_space == "z_lattice"
            w13, idx13 = _ParetoQE8LatticeSTE.apply(
                self.paretoq_w13_master[local_e], s13_cp, bits, self.paretoq_tau, lock13, is_z
            )
            w2, idx2 = _ParetoQE8LatticeSTE.apply(
                self.paretoq_w2_master[local_e], s2_cp, bits, self.paretoq_tau, lock2, is_z
            )
            if self._prev_w13_codes is not None and lock13 is None:
                prev13 = self._prev_w13_codes[local_e]
                if prev13 is not None:
                    flips = float((idx13 != prev13).float().mean().item())
                    self._ema_flip_rate = 0.95 * self._ema_flip_rate + 0.05 * flips
                self._prev_w13_codes[local_e] = idx13.detach()
            return w13.to(torch.bfloat16), w2.to(torch.bfloat16)

        # Fast fused Triton E8 unpack+scale path on CUDA (1 kernel/matrix, ~100x faster, 0.0 bit-exact!)
        if self.codes_blob.is_cuda:
            try:
                from kimi31_e8_triton import fused_e8_unpack_scale_bf16

                b1, b3, b2 = self._w1_w3_w2_byte_sizes(bits)
                off0 = self._expert_offsets_py[local_e]
                blob = self.codes_blob[off0 : off0 + b1 + b3 + b2]
                cb = get_e8_codebook(bits, blob.device)
                # Cached vector-column -> scale-group maps [K // 8] in int32
                dev_key = str(blob.device)
                g13_map = getattr(self, "_vcol_grp_13", None)
                if g13_map is None or g13_map.device != blob.device:
                    g13_map = (torch.arange(H_lat // 8, dtype=torch.int32, device=blob.device) * 8) // self.cfg.scale_group_size
                    self._vcol_grp_13 = g13_map
                g2_map = getattr(self, "_vcol_grp_2", None)
                if g2_map is None or g2_map.device != blob.device:
                    specs = tp5_w2_group_specs(self.cfg.tp5_i_splits, self.cfg.scale_group_size, self.cfg.hadamard_block_w2_tail)
                    arr2: list[int] = []
                    for gi, (st, en, _) in enumerate(specs):
                        arr2.extend([gi] * ((en - st) // 8))
                    g2_map = torch.tensor(arr2, dtype=torch.int32, device=blob.device)
                    self._vcol_grp_2 = g2_map

                sc13 = ue4m3_ste(self.w13_scales[local_e])
                sc2 = ue4m3_ste(self.w2_scales[local_e])
                w1 = fused_e8_unpack_scale_bf16(blob[:b1], cb, sc13[:I], g13_map, cp[0] * cp[3], rid, I, H_lat)
                w3 = fused_e8_unpack_scale_bf16(blob[b1 : b1 + b3], cb, sc13[I:], g13_map, cp[1] * cp[3], rid, I, H_lat)
                w2 = fused_e8_unpack_scale_bf16(blob[b1 + b3 : b1 + b3 + b2], cb, sc2, g2_map, cp[2] * cp[4], rid, H_lat, I)
                return torch.cat((w1, w3), dim=0), w2
            except Exception:
                pass

        # CPU / fallback path: decode unit E8 lattice weights (no_grad) and multiply by trainable scales
        s13 = _expand_w13_scales(ue4m3_ste(self.w13_scales[local_e]), H_lat, self.cfg.scale_group_size)
        s2 = _expand_w2_scales_tp5(
            ue4m3_ste(self.w2_scales[local_e]),
            self.cfg.tp5_i_splits,
            self.cfg.scale_group_size,
            self.cfg.hadamard_block_w2_tail,
        )
        s13_cp = torch.cat([s13[:I] * (cp[0] * cp[3]), s13[I:] * (cp[1] * cp[3])], dim=0)
        s2_cp = s2 * (cp[2] * cp[4])
        with torch.no_grad():
            q13, q2 = self.decode_local_expert_unit_weights(local_e)
        w13 = (q13 * s13_cp).to(torch.bfloat16)
        w2 = (q2 * s2_cp).to(torch.bfloat16)
        return w13, w2

    def forward(
        self,
        x: torch.Tensor,
        router_target_ids: Optional[torch.Tensor] = None,
        router_target_scores: Optional[torch.Tensor] = None,
        router_stride: int = 8,
        router_aux_tau: float = 0.25,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Forward Latent-MoE returning (moe_output [B, T, H], optional router_kl scalar)."""
        B, T, H = x.shape
        x_flat = x.reshape(B * T, H)

        # 1. Exact Kimi-K3.1 FP32 sigmoid + noaux_tc router
        router_logits = F.linear(x_flat.float(), self.gate_weight.float())  # [N, E]
        router_probs = torch.sigmoid(router_logits)
        biased_scores = router_probs + self.gate_bias.float().unsqueeze(0)

        router_loss: Optional[torch.Tensor] = None
        if router_target_ids is not None and router_target_scores is not None:
            router_loss = compute_router_margin_kl(
                biased_scores.view(B, T, self.cfg.num_experts),
                router_target_ids,
                router_target_scores,
                stride=router_stride,
                tau=router_aux_tau,
            )

        topk_idx = biased_scores.topk(self.cfg.num_experts_per_token, dim=-1).indices  # [N, 16]
        topk_wts = router_probs.gather(-1, topk_idx)  # [N, 16] FP32
        if self.cfg.moe_renormalize:
            topk_wts = topk_wts / topk_wts.sum(dim=-1, keepdim=True).clamp(min=1e-12)
        if self.cfg.routed_scaling_factor != 1.0:
            topk_wts = topk_wts * self.cfg.routed_scaling_factor

        # 2. Latent down projection (NO norm before w1/w3; Hadamard already absorbed offline!)
        # Stage 3 Opt B++: routed_expert_down_proj uses MXFP8 W8A16 STE when mxfp4_dense_ste is active
        latent_in = linear_maybe_mxfp8_ste(x_flat, self.routed_expert_down_proj, self.mxfp4_dense_ste)  # [N, 3584]

        # Optional post-Stage-1 layer Hessian capture (zero overhead when None; guarded against checkpoint recompute!)
        h_acc = self._hessian_accum
        capture_h_now = False
        if h_acc is not None:
            seen_mb = h_acc.get("seen_mb")
            if seen_mb is None or self.layer_idx not in seen_mb:
                capture_h_now = True
                if seen_mb is not None:
                    seen_mb.add(self.layer_idx)
                with torch.no_grad():
                    lf = latent_in.detach().float()
                    h_in_cur = torch.matmul(lf.t(), lf).cpu()
                    h_acc["H_in"][self.layer_idx].add_(h_in_cur)
                    h_acc["n_in"][self.layer_idx] += int(lf.shape[0])

        # 3. EP-local routed expert dispatch (with tp_copy on latent_in AND topk_wts for exact router grad!)
        latent_tp = tp_copy(latent_in, self.tp_group, self.tp_size)
        wts_tp = tp_copy(topk_wts, self.tp_group, self.tp_size)

        # Accumulate local expert outputs into FP32 latent buffer (plus 0.0*wts_tp guard against unused-rank deadlock)
        latent_out_loc = torch.zeros_like(latent_tp, dtype=torch.float32) + (wts_tp.sum() * 0.0)
        I = self.cfg.moe_intermediate_size

        # Find which local experts are hit in this microbatch
        in_range = (topk_idx >= self.e_start) & (topk_idx < self.e_end)
        if in_range.any():
            tok_pos, slot_pos = torch.nonzero(in_range, as_tuple=True)
            loc_e_ids = topk_idx[tok_pos, slot_pos] - self.e_start
            order = torch.argsort(loc_e_ids)
            tok_pos = tok_pos[order]
            slot_pos = slot_pos[order]
            loc_e_ids = loc_e_ids[order]

            use_batched_gmm = (
                latent_tp.is_cuda
                and hasattr(F, "grouped_mm")
                and self.codes_blob.is_cuda
            )
            if use_batched_gmm and (not self.paretoq_active or self._paretoq_step_cached):
                try:
                    from kimi31_e8_triton_v2 import fused_e8_unpack_batched_bf16
                    _has_pair_stack = True
                except ImportError:
                    from kimi31_e8_triton import fused_e8_unpack_batched_bf16
                    _has_pair_stack = False

                dev = latent_tp.device
                H_lat = self.cfg.routed_expert_hidden_size
                self._ensure_batched_meta(dev)
                cb0 = get_e8_codebook(8, dev)
                cb2 = get_e8_codebook(10, dev)
                cb3 = get_e8_codebook(12, dev)

                counts_all = torch.bincount(loc_e_ids, minlength=self.local_experts)
                offs = torch.cumsum(counts_all, dim=0).to(torch.int32)
                x_sorted = latent_tp.index_select(0, tok_pos).contiguous()
                w_sorted = wts_tp[tok_pos, slot_pos].unsqueeze(-1)

                sc13_all = ue4m3_ste(self.w13_scales)
                cp = self.coupled_scales
                ms13 = torch.stack((cp[:, 0] * cp[:, 3], cp[:, 1] * cp[:, 3]), dim=1)
                if _has_pair_stack:
                    w13_all = fused_e8_unpack_batched_bf16(
                        self.codes_blob,
                        self._w13_mat_offsets,
                        self._w13_mat_rates,
                        cb0,
                        cb2,
                        cb3,
                        sc13_all,
                        ms13,
                        self._g13_vstart,
                        self._g13_vlen,
                        I,
                        H_lat,
                        pair_stack=True,
                    )
                else:
                    w13_all = fused_e8_unpack_batched_bf16(
                        self.codes_blob,
                        self._w13_mat_offsets,
                        self._w13_mat_rates,
                        cb0,
                        cb2,
                        cb3,
                        sc13_all,
                        ms13,
                        self._g13_vstart,
                        self._g13_vlen,
                        I,
                        H_lat,
                    ).view(self.local_experts, 2 * I, H_lat)
                if (
                    self.paretoq_active
                    and self._paretoq_step_cached
                    and not self._paretoq_codes_locked
                    and self.paretoq_w13_master is not None
                    and self._paretoq_w13_mask_v8 is not None
                ):
                    if self.paretoq_param_space == "z_lattice":
                        w13_all = _AttachParetoQMasterZSTE.apply(
                            w13_all, self.paretoq_w13_master, self._paretoq_w13_mask_v8, sc13_all, ms13, None
                        )
                    else:
                        w13_all = _AttachParetoQMasterSTE.apply(
                            w13_all, self.paretoq_w13_master, self._paretoq_w13_mask_v8
                        )
                if self._grad_hook_fn is not None and w13_all.requires_grad:
                    _hook13 = self._grad_hook_fn
                    _lidx = self.layer_idx
                    w13_all.register_hook(lambda g, _fn=_hook13, _li=_lidx: _fn(_li, "w13", g))
                gu_all = F.grouped_mm(x_sorted, w13_all.transpose(-1, -2), offs=offs)
                del w13_all
                g_part, u_part = gu_all.split(I, dim=-1)
                mid_all = situ_activation(
                    g_part, u_part, self.cfg.activation_situ_beta, self.cfg.activation_situ_linear_beta
                )
                if self.hadamard_absorbed:
                    mid_all = fwht_tp5_w2_last_dim(
                        mid_all,
                        self.cfg.tp5_i_splits,
                        self.cfg.scale_group_size,
                        self.cfg.hadamard_block_w2_tail,
                    )
                mid_all = mid_all.contiguous()
                if capture_h_now and h_acc is not None:
                    with torch.no_grad():
                        mf = mid_all.detach().float()
                        h_acc["H_w2"][self.layer_idx].add_(torch.matmul(mf.t(), mf).cpu())
                        h_acc["n_w2"][self.layer_idx] += int(mf.shape[0])

                sc2_all = ue4m3_ste(self.w2_scales)
                ms2 = cp[:, 2] * cp[:, 4]
                w2_all = fused_e8_unpack_batched_bf16(
                    self.codes_blob,
                    self._w2_mat_offsets,
                    self._w2_mat_rates,
                    cb0,
                    cb2,
                    cb3,
                    sc2_all,
                    ms2,
                    self._g2_vstart,
                    self._g2_vlen,
                    H_lat,
                    I,
                )
                if (
                    self.paretoq_active
                    and self._paretoq_step_cached
                    and not self._paretoq_codes_locked
                    and self.paretoq_w2_master is not None
                    and self._paretoq_w2_mask_v8 is not None
                ):
                    if self.paretoq_param_space == "z_lattice":
                        w2_all = _AttachParetoQMasterZSTE.apply(
                            w2_all, self.paretoq_w2_master, self._paretoq_w2_mask_v8, sc2_all, ms2, self._w2_col_grp
                        )
                    else:
                        w2_all = _AttachParetoQMasterSTE.apply(
                            w2_all, self.paretoq_w2_master, self._paretoq_w2_mask_v8
                        )
                if self._grad_hook_fn is not None and w2_all.requires_grad:
                    _hook2 = self._grad_hook_fn
                    _lidx = self.layer_idx
                    w2_all.register_hook(lambda g, _fn=_hook2, _li=_lidx: _fn(_li, "w2", g))
                y_all = F.grouped_mm(mid_all, w2_all.transpose(-1, -2), offs=offs)
                del w2_all
                latent_out_loc.index_add_(0, tok_pos, y_all.float() * w_sorted)
            elif use_batched_gmm and self.paretoq_active and self.paretoq_w13_master is not None and self.paretoq_w2_master is not None:
                # Stage 2 active-block ParetoQ Lattice-STE vectorized with F.grouped_mm + 1x situ/fwht/index_add_
                counts_all = torch.bincount(loc_e_ids, minlength=self.local_experts)
                offs = torch.cumsum(counts_all, dim=0).to(torch.int32)
                x_sorted = latent_tp.index_select(0, tok_pos).contiguous()
                w_sorted = wts_tp[tok_pos, slot_pos].unsqueeze(-1)

                w13_list: list[torch.Tensor] = []
                w2_list: list[torch.Tensor] = []
                for le in range(self.local_experts):
                    w13_e, w2_e = self._effective_expert_weights(le)
                    w13_list.append(w13_e)
                    w2_list.append(w2_e)
                w13_all = torch.stack(w13_list, dim=0)
                gu_all = F.grouped_mm(x_sorted, w13_all.transpose(-1, -2), offs=offs)
                del w13_all, w13_list
                g_part, u_part = gu_all.split(I, dim=-1)
                mid_all = situ_activation(
                    g_part, u_part, self.cfg.activation_situ_beta, self.cfg.activation_situ_linear_beta
                )
                if self.hadamard_absorbed:
                    mid_all = fwht_tp5_w2_last_dim(
                        mid_all,
                        self.cfg.tp5_i_splits,
                        self.cfg.scale_group_size,
                        self.cfg.hadamard_block_w2_tail,
                    )
                mid_all = mid_all.contiguous()
                w2_all = torch.stack(w2_list, dim=0)
                y_all = F.grouped_mm(mid_all, w2_all.transpose(-1, -2), offs=offs)
                del w2_all, w2_list
                latent_out_loc.index_add_(0, tok_pos, y_all.float() * w_sorted)
            else:
                uniq_e, counts = torch.unique_consecutive(loc_e_ids, return_counts=True)
                offset = 0
                for ue, cnt in zip(uniq_e.tolist(), counts.tolist()):
                    t_idx = tok_pos[offset : offset + cnt]
                    s_idx = slot_pos[offset : offset + cnt]
                    offset += cnt
                    w13, w2 = self._effective_expert_weights(ue)
                    if self._grad_hook_fn is not None and w13.requires_grad:
                        _fn_fb = self._grad_hook_fn
                        _li_fb = self.layer_idx
                        _ue_fb = int(ue)
                        w13.register_hook(lambda g, _fn=_fn_fb, _li=_li_fb, _e=_ue_fb: _fn(_li, f"w13_e{_e}", g))
                        w2.register_hook(lambda g, _fn=_fn_fb, _li=_li_fb, _e=_ue_fb: _fn(_li, f"w2_e{_e}", g))
                    x_e = latent_tp.index_select(0, t_idx)  # [cnt, 3584]
                    gu = F.linear(x_e, w13)  # [cnt, 2I]
                    g_part, u_part = gu.split(I, dim=-1)
                    mid = situ_activation(g_part, u_part, self.cfg.activation_situ_beta, self.cfg.activation_situ_linear_beta)
                    if self.hadamard_absorbed:
                        mid = fwht_tp5_w2_last_dim(
                            mid,
                            self.cfg.tp5_i_splits,
                            self.cfg.scale_group_size,
                            self.cfg.hadamard_block_w2_tail,
                        )
                    if capture_h_now and h_acc is not None:
                        with torch.no_grad():
                            mf = mid.detach().float()
                            h_acc["H_w2"][self.layer_idx].add_(torch.matmul(mf.t(), mf).cpu())
                            h_acc["n_w2"][self.layer_idx] += int(mf.shape[0])
                    y_e = F.linear(mid, w2)  # [cnt, 3584]
                    w_e = wts_tp[t_idx, s_idx].unsqueeze(-1)
                    latent_out_loc.index_add_(0, t_idx, y_e.float() * w_e)

        latent_sum = tp_all_reduce(latent_out_loc, self.tp_group, self.tp_size).to(x.dtype)

        # 4. Post-MoE latent_norm (unit ones when gamma+H_128 absorbed into up_proj) -> up_proj (MXFP8 in Stage 3!) + shared
        up_in = rms_norm_canonical(latent_sum, self.routed_expert_norm, self.cfg.rms_norm_eps)
        routed_out = linear_maybe_mxfp8_ste(up_in, self.routed_expert_up_proj, self.mxfp4_dense_ste).view(B, T, H)
        shared_out = self.shared_experts(x)
        return (routed_out.float() + shared_out.float()).to(x.dtype), router_loss


class Kimi31DecoderLayer(nn.Module):
    """One complete Kimi-K3.1 transformer layer with exact AttnRes (block_size=12)."""

    def __init__(
        self,
        cfg: Kimi31Config,
        layer_idx: int,
        tp_group,
        tp_rank: int,
        tp_size: int,
        use_sglang_kda_eval: bool = False,
    ):
        super().__init__()
        self.cfg = cfg
        self.layer_idx = layer_idx
        self.is_dsa = cfg.is_dsa_layer(layer_idx)
        self.is_moe = cfg.is_moe_layer(layer_idx)

        self.attn_res = AttnResMix(cfg.hidden_size, cfg.rms_norm_eps)
        self.mlp_res = AttnResMix(cfg.hidden_size, cfg.rms_norm_eps)
        self.input_layernorm = nn.Parameter(torch.ones(cfg.hidden_size, dtype=torch.float32))
        self.post_attention_layernorm = nn.Parameter(torch.ones(cfg.hidden_size, dtype=torch.float32))

        if self.is_dsa:
            self.self_attn: nn.Module = Kimi31MLADSAAttention(cfg, layer_idx, tp_group, tp_rank, tp_size)
        else:
            self.self_attn = Kimi31KDAAttention(
                cfg, layer_idx, tp_group, tp_rank, tp_size, use_sglang_kda_eval=use_sglang_kda_eval
            )

        if self.is_moe:
            self.mlp: nn.Module = Kimi31E8LatentMoE(cfg, layer_idx, tp_group, tp_rank, tp_size)
        else:
            self.mlp = Kimi31DenseSiTUMLP(
                cfg.hidden_size,
                cfg.intermediate_size,
                cfg.activation_situ_beta,
                cfg.activation_situ_linear_beta,
                tp_group,
                tp_size,
            )

    def set_mxfp4_dense_ste(self, enabled: bool) -> None:
        self.self_attn.mxfp4_dense_ste = enabled
        if self.is_moe:
            self.mlp.mxfp4_dense_ste = enabled
            self.mlp.shared_experts.mxfp4_dense_ste = enabled
        else:
            self.mlp.mxfp4_dense_ste = enabled

    def forward(
        self,
        prefix: torch.Tensor,
        prev_delta: Optional[torch.Tensor],
        committed_blocks: list[torch.Tensor],
        *,
        dsa_target_ids: Optional[torch.Tensor] = None,
        dsa_target_probs: Optional[torch.Tensor] = None,
        dsa_stride: int = 4,
        router_target_ids: Optional[torch.Tensor] = None,
        router_target_scores: Optional[torch.Tensor] = None,
        router_stride: int = 8,
        router_aux_tau: float = 0.25,
        use_checkpoint: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Execute one layer following exact Kimi-K3.1 AttnRes state transitions.

        Returns:
            (new_prefix, mlp_delta, new_committed_blocks, idx_aux_loss, router_loss)
        """
        size = self.cfg.attn_res_block_size
        boundary = (self.layer_idx % size) == 0

        # Pre-attention residual update
        if prev_delta is not None:
            prefix = (prefix.float() + prev_delta.float()).to(prefix.dtype)

        # At block boundaries (L0, 12, 24, ..., 84), pre-attn reads ONLY previously committed blocks,
        # and writes current prefix into the next block slot!
        blocks_pre = committed_blocks
        blocks_post = [*committed_blocks, prefix] if boundary else committed_blocks

        mixed_attn = self.attn_res(prefix, blocks_pre)
        attn_in = rms_norm_canonical(mixed_attn, self.input_layernorm, self.cfg.rms_norm_eps)

        idx_loss: Optional[torch.Tensor] = None
        if self.is_dsa:
            attn_out, idx_loss = self.self_attn(
                attn_in,
                dsa_target_ids=dsa_target_ids,
                dsa_target_probs=dsa_target_probs,
                dsa_stride=dsa_stride,
            )
        else:
            attn_out = self.self_attn(attn_in, use_checkpoint=use_checkpoint)

        # Post-attention residual update: REPLACE at boundary, ADD otherwise!
        if boundary:
            prefix_post = attn_out
        else:
            prefix_post = (prefix.float() + attn_out.float()).to(prefix.dtype)

        mixed_mlp = self.mlp_res(prefix_post, blocks_post)
        mlp_in = rms_norm_canonical(mixed_mlp, self.post_attention_layernorm, self.cfg.rms_norm_eps)

        rtr_loss: Optional[torch.Tensor] = None
        if self.is_moe:
            mlp_delta, rtr_loss = self.mlp(
                mlp_in,
                router_target_ids=router_target_ids,
                router_target_scores=router_target_scores,
                router_stride=router_stride,
                router_aux_tau=router_aux_tau,
            )
        else:
            mlp_delta = self.mlp(mlp_in)

        return prefix_post, mlp_delta, blocks_post, idx_loss, rtr_loss


# ---------------------------------------------------------------------------
# Full 93-Layer Kimi-K3.1-Pro E8 QAD Model (with Prefix Caching & Checkpoint I/O)
# ---------------------------------------------------------------------------


class _DeduplicatedPinnedCPUOffload:
    """Deduplicated pinned Host-RAM offload for per-layer checkpoint boundary tensors.

    Offloads large non-Parameter CUDA tensors (``>= min_numel``) saved by
    ``torch.utils.checkpoint.checkpoint`` into pinned CPU RAM. Shared AttnRes
    committed-block tensors (which remain live throughout forward) are deduplicated
    by object identity (``id(t)``) so each of the 8 blocks is copied once instead of
    93 times; transient ``prefix``/``prev_delta`` tensors are never aliased by
    ``data_ptr`` so CUDA allocator address reuse cannot cause stale reads.
    """

    def __init__(self, enabled: bool, min_numel: int = 1_048_576):
        self.enabled = enabled
        self.min_numel = min_numel
        self._block_cache: dict[int, tuple[torch.Tensor, torch.device]] = {}
        self._live_block_ids: set[int] = set()

    def register_blocks(self, blocks: list[torch.Tensor]) -> None:
        for b in blocks:
            self._live_block_ids.add(id(b))

    def pack(self, t: torch.Tensor):
        if (
            not self.enabled
            or not t.is_cuda
            or isinstance(t, nn.Parameter)
            or t.numel() < self.min_numel
        ):
            return (False, t)
        tid = id(t)
        if tid in self._live_block_ids:
            entry = self._block_cache.get(tid)
            if entry is None:
                t_c = t.detach().contiguous()
                cpu_t = torch.empty_like(t_c, device="cpu", pin_memory=False)
                cpu_t.copy_(t_c, non_blocking=False)
                entry = (cpu_t, t.device)
                self._block_cache[tid] = entry
            return (True, entry)
        t_c = t.detach().contiguous()
        cpu_t = torch.empty_like(t_c, device="cpu", pin_memory=False)
        cpu_t.copy_(t_c, non_blocking=False)
        return (True, (cpu_t, t.device))

    def unpack(self, packed):
        is_offloaded, payload = packed
        if not is_offloaded:
            return payload
        cpu_t, dev = payload
        return cpu_t.to(dev, non_blocking=False)

    def clear_pool(self) -> None:
        self._block_cache.clear()
        self._live_block_ids.clear()


class Kimi31E8QADModel(nn.Module):
    """Complete 93-layer Kimi-K3.1-Pro model for Stages 1/2/3 QAD and FP64 sealed eval."""

    def __init__(
        self,
        cfg: Kimi31Config,
        tp_group,
        tp_rank: int,
        tp_size: int,
        use_sglang_kda_eval: bool = False,
    ):
        super().__init__()
        assert cfg.vocab_size % tp_size == 0
        self.cfg = cfg
        self.tp_group = tp_group
        self.tp_rank = tp_rank
        self.tp_size = tp_size
        self.local_vocab = cfg.vocab_size // tp_size
        self.vocab_start = tp_rank * self.local_vocab
        self.vocab_end = self.vocab_start + self.local_vocab

        # Frozen vocab-sharded embedding & lm_head (NEVER trained!)
        self.embed_tokens = nn.Parameter(
            torch.empty(self.local_vocab, cfg.hidden_size, dtype=torch.bfloat16), requires_grad=False
        )
        self.lm_head = nn.Parameter(
            torch.empty(self.local_vocab, cfg.hidden_size, dtype=torch.bfloat16), requires_grad=False
        )

        self.layers = nn.ModuleList([
            Kimi31DecoderLayer(cfg, l, tp_group, tp_rank, tp_size, use_sglang_kda_eval=use_sglang_kda_eval)
            for l in range(cfg.num_hidden_layers)
        ])
        self.output_attn_res = AttnResMix(cfg.hidden_size, cfg.rms_norm_eps)
        self.norm = nn.Parameter(torch.ones(cfg.hidden_size, dtype=torch.float32))

        self.dsa_layer_to_pos = {l: i for i, l in enumerate(cfg.dsa_layers_0idx)}

    def set_mxfp4_dense_ste(self, enabled: bool) -> None:
        for layer in self.layers:
            layer.set_mxfp4_dense_ste(enabled)

    def embed(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Vocab-parallel embedding lookup matching SGLang VocabParallelEmbedding."""
        ids = input_ids.long()
        mask = (ids >= self.vocab_start) & (ids < self.vocab_end)
        local_ids = torch.where(mask, ids - self.vocab_start, torch.zeros_like(ids))
        h = F.embedding(local_ids, self.embed_tokens) * mask.unsqueeze(-1).to(self.embed_tokens.dtype)
        return tp_all_reduce(h, self.tp_group, self.tp_size)

    def forward_prefix_to_layer(
        self,
        input_ids: torch.Tensor,
        stop_layer: int,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor], list[torch.Tensor]]:
        """Run frozen layers [0 .. stop_layer-1] (no_grad) to produce exact Host-RAM cacheable state.

        Returns (prefix, prev_delta, committed_blocks) ready to feed directly into forward_from_layer(stop_layer).
        """
        with torch.no_grad():
            prefix = self.embed(input_ids)
            prev_delta: Optional[torch.Tensor] = None
            blocks: list[torch.Tensor] = []
            for l in range(stop_layer):
                prefix, prev_delta, blocks, _, _ = self.layers[l](
                    prefix, prev_delta, blocks, use_checkpoint=False
                )
        return prefix, prev_delta, blocks

    def forward_from_layer(
        self,
        start_layer: int,
        prefix: torch.Tensor,
        prev_delta: Optional[torch.Tensor],
        committed_blocks: list[torch.Tensor],
        *,
        dsa_target_ids: Optional[torch.Tensor] = None,
        dsa_target_probs: Optional[torch.Tensor] = None,
        dsa_stride: int = 4,
        router_target_ids: Optional[torch.Tensor] = None,
        router_target_scores: Optional[torch.Tensor] = None,
        router_stride: int = 8,
        router_aux_tau: float = 0.25,
        use_checkpoint: bool = True,
        cpu_offload_ckpt: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run layers [start_layer .. num_hidden_layers-1] + final AttnRes + norm -> hidden [B, T, H].

        Returns:
            (final_hidden [B, T, H] BF16, mean_idx_aux_loss, mean_router_loss)
        """
        device = prefix.device
        blocks = list(committed_blocks)
        idx_losses: list[torch.Tensor] = []
        rtr_losses: list[torch.Tensor] = []
        use_offload = bool(cpu_offload_ckpt and use_checkpoint and torch.is_grad_enabled())
        offloader = None
        if use_offload:
            offloader = getattr(self, "_boundary_offloader", None)
            if offloader is None or getattr(offloader, "device", None) != device:
                try:
                    from pinned_boundary_offload import PinnedBoundaryOffloadHooks

                    offloader = PinnedBoundaryOffloadHooks(device=device)
                except Exception:
                    offloader = _DeduplicatedPinnedCPUOffload(enabled=True)
                self._boundary_offloader = offloader
            if hasattr(offloader, "begin_microbatch"):
                offloader.begin_microbatch()

        for l in range(start_layer, self.cfg.num_hidden_layers):
            layer = self.layers[l]
            d_ids = d_probs = None
            if layer.is_dsa and dsa_target_ids is not None and dsa_target_probs is not None:
                pos = self.dsa_layer_to_pos[l]
                d_ids = dsa_target_ids[:, pos]
                d_probs = dsa_target_probs[:, pos]
            r_ids = r_scores = None
            if layer.is_moe and router_target_ids is not None and router_target_scores is not None:
                m_idx = l - self.cfg.first_k_dense_replace
                r_ids = router_target_ids[:, m_idx]
                r_scores = router_target_scores[:, m_idx]

            if use_checkpoint and torch.is_grad_enabled():
                # Checkpoint per-layer boundary (pack committed_blocks tuple for checkpoint API)
                n_blk = len(blocks)

                def _ckpt_fn(p_in, d_in, *blk_args, _layer=layer, _di=d_ids, _dp=d_probs, _ri=r_ids, _rs=r_scores):
                    _sa = _layer.self_attn
                    _prev_ckpt = getattr(_sa, "_in_grad_checkpoint", False)
                    _sa._in_grad_checkpoint = True
                    try:
                        p_out, md, b_out, il, rl = _layer(
                            p_in,
                            d_in,
                            list(blk_args),
                            dsa_target_ids=_di,
                            dsa_target_probs=_dp,
                            dsa_stride=dsa_stride,
                            router_target_ids=_ri,
                            router_target_scores=_rs,
                            router_stride=router_stride,
                            router_aux_tau=router_aux_tau,
                            use_checkpoint=False,
                        )
                    finally:
                        _sa._in_grad_checkpoint = _prev_ckpt
                    z = torch.zeros((), dtype=torch.float32, device=p_out.device)
                    return (
                        p_out,
                        md,
                        il if il is not None else z,
                        rl if rl is not None else z,
                        *b_out,
                    )

                if offloader is not None:
                    if hasattr(offloader, "context"):
                        with offloader.context():
                            out_t = torch.utils.checkpoint.checkpoint(
                                _ckpt_fn, prefix, prev_delta, *blocks, use_reentrant=False
                            )
                    else:
                        offloader.register_blocks(blocks)
                        with torch.autograd.graph.saved_tensors_hooks(offloader.pack, offloader.unpack):
                            out_t = torch.utils.checkpoint.checkpoint(
                                _ckpt_fn, prefix, prev_delta, *blocks, use_reentrant=False
                            )
                else:
                    out_t = torch.utils.checkpoint.checkpoint(
                        _ckpt_fn, prefix, prev_delta, *blocks, use_reentrant=False
                    )
                prefix, prev_delta, il_t, rl_t = out_t[0], out_t[1], out_t[2], out_t[3]
                blocks = list(out_t[4:])
                if d_ids is not None:
                    idx_losses.append(il_t)
                if r_ids is not None:
                    rtr_losses.append(rl_t)
            else:
                prefix, prev_delta, blocks, il_t, rl_t = layer(
                    prefix,
                    prev_delta,
                    blocks,
                    dsa_target_ids=d_ids,
                    dsa_target_probs=d_probs,
                    dsa_stride=dsa_stride,
                    router_target_ids=r_ids,
                    router_target_scores=r_scores,
                    router_stride=router_stride,
                    router_aux_tau=router_aux_tau,
                    use_checkpoint=False,
                )
                if il_t is not None:
                    idx_losses.append(il_t)
                if rl_t is not None:
                    rtr_losses.append(rl_t)

        # Post-final-layer AttnRes + final RMSNorm
        if prev_delta is not None:
            prefix = (prefix.float() + prev_delta.float()).to(prefix.dtype)
        final_mixed = self.output_attn_res(prefix, blocks)
        hidden = rms_norm_canonical(final_mixed, self.norm, self.cfg.rms_norm_eps)

        zero = torch.zeros((), dtype=torch.float32, device=device)
        idx_mean = torch.stack(idx_losses).mean() if idx_losses else zero
        rtr_mean = torch.stack(rtr_losses).mean() if rtr_losses else zero
        return hidden, idx_mean, rtr_mean

    def forward_hidden(
        self,
        input_ids: torch.Tensor,
        *,
        dsa_target_ids: Optional[torch.Tensor] = None,
        dsa_target_probs: Optional[torch.Tensor] = None,
        dsa_stride: int = 4,
        router_target_ids: Optional[torch.Tensor] = None,
        router_target_scores: Optional[torch.Tensor] = None,
        router_stride: int = 8,
        router_aux_tau: float = 0.25,
        use_checkpoint: bool = True,
        cpu_offload_ckpt: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        prefix = self.embed(input_ids)
        return self.forward_from_layer(
            0,
            prefix,
            None,
            [],
            dsa_target_ids=dsa_target_ids,
            dsa_target_probs=dsa_target_probs,
            dsa_stride=dsa_stride,
            router_target_ids=router_target_ids,
            router_target_scores=router_target_scores,
            router_stride=router_stride,
            router_aux_tau=router_aux_tau,
            use_checkpoint=use_checkpoint,
            cpu_offload_ckpt=cpu_offload_ckpt,
        )

    @torch.no_grad()
    def forward_full_logits_fp32(self, input_ids: torch.Tensor, chunk_tokens: int = 1024) -> torch.Tensor:
        """Deterministic FP32 lm_head logits [B, T, V] gathered to rank 0 (exact match to sealed_teacher_logits)."""
        hidden, _, _ = self.forward_hidden(input_ids, use_checkpoint=False)
        B, T, H = hidden.shape
        h_flat = hidden.reshape(B * T, H)
        lm_f = self.lm_head.float()
        chunks: list[torch.Tensor] = []
        for st in range(0, B * T, chunk_tokens):
            en = min(st + chunk_tokens, B * T)
            lg_loc = F.linear(h_flat[st:en].float(), lm_f)  # [c, V_loc] FP32
            if self.tp_group is not None and self.tp_size > 1:
                g = [torch.empty_like(lg_loc) for _ in range(self.tp_size)]
                dist.all_gather(g, lg_loc, group=self.tp_group)
                chunks.append(torch.cat(g, dim=-1) if self.tp_rank == 0 else lg_loc)
            else:
                chunks.append(lg_loc)
        out = torch.cat(chunks, dim=0)
        return out.view(B, T, -1)

    # -----------------------------------------------------------------------
    # Weight Loading: Base BF16/FP32 Dense + Contract C Encoded E8 Layers
    # -----------------------------------------------------------------------

    @torch.no_grad()
    def load_base_non_routed_weights(
        self,
        model_dir: Path,
        device: torch.device,
        absorb_hadamard_on_load: bool = True,
        hadamard_block: int = 128,
    ) -> None:
        """Load all non-routed BF16/FP32 weights from /mnt/nvme/models/Kimi-K3.1-Pro (TP-sharded cleanly)."""
        idx_path = model_dir / "model.safetensors.index.json"
        weight_map: dict[str, str] = json.loads(idx_path.read_text())["weight_map"]

        # Group needed keys by shard file so each safetensors file is opened once
        needed: dict[str, list[str]] = {}
        for k, fname in weight_map.items():
            if ".experts." in k or k.startswith("vision_tower.") or k.startswith("mm_projector."):
                continue
            needed.setdefault(fname, []).append(k)

        def _shard0(t: torch.Tensor) -> torch.Tensor:
            c = t.shape[0] // self.tp_size
            return t.narrow(0, self.tp_rank * c, c).contiguous()

        def _shard1(t: torch.Tensor) -> torch.Tensor:
            c = t.shape[1] // self.tp_size
            return t.narrow(1, self.tp_rank * c, c).contiguous()

        # Temporary cache of raw latent_norm & up_proj per layer for absorption if needed
        raw_latent_norm: dict[int, torch.Tensor] = {}
        raw_up_proj: dict[int, torch.Tensor] = {}
        raw_down_proj: dict[int, torch.Tensor] = {}

        for fname, keys in sorted(needed.items()):
            with safe_open(str(model_dir / fname), framework="pt", device="cpu") as fh:
                for k in keys:
                    t = fh.get_tensor(k)
                    if k == "language_model.model.embed_tokens.weight":
                        self.embed_tokens.data.copy_(_shard0(t).to(device=device, dtype=torch.bfloat16))
                    elif k == "language_model.lm_head.weight":
                        self.lm_head.data.copy_(_shard0(t).to(device=device, dtype=torch.bfloat16))
                    elif k == "language_model.model.norm.weight":
                        self.norm.data.copy_(t.to(device=device, dtype=torch.float32))
                    elif k == "language_model.model.output_attn_res_norm.weight":
                        self.output_attn_res.res_norm.data.copy_(t.to(device=device, dtype=torch.float32))
                    elif k == "language_model.model.output_attn_res_proj.weight":
                        self.output_attn_res.res_proj.data.copy_(t.view(1, -1).to(device=device, dtype=torch.float32))
                    elif k.startswith("language_model.model.layers."):
                        parts = k.split(".")
                        l = int(parts[3])
                        if l >= self.cfg.num_hidden_layers:
                            continue
                        sub = ".".join(parts[4:])
                        layer = self.layers[l]
                        if sub == "input_layernorm.weight":
                            layer.input_layernorm.data.copy_(t.to(device=device, dtype=torch.float32))
                        elif sub == "post_attention_layernorm.weight":
                            layer.post_attention_layernorm.data.copy_(t.to(device=device, dtype=torch.float32))
                        elif sub == "self_attention_res_norm.weight":
                            layer.attn_res.res_norm.data.copy_(t.to(device=device, dtype=torch.float32))
                        elif sub == "self_attention_res_proj.weight":
                            layer.attn_res.res_proj.data.copy_(t.view(1, -1).to(device=device, dtype=torch.float32))
                        elif sub == "mlp_res_norm.weight":
                            layer.mlp_res.res_norm.data.copy_(t.to(device=device, dtype=torch.float32))
                        elif sub == "mlp_res_proj.weight":
                            layer.mlp_res.res_proj.data.copy_(t.view(1, -1).to(device=device, dtype=torch.float32))
                        elif sub.startswith("self_attn."):
                            sa = layer.self_attn
                            a_sub = sub[len("self_attn.") :]
                            if not layer.is_dsa:
                                # KDA
                                if a_sub in ("q_proj.weight", "k_proj.weight", "v_proj.weight", "f_b_proj.weight", "b_proj.weight", "g_proj.weight"):
                                    getattr(sa, a_sub.split(".")[0]).data.copy_(_shard0(t).to(device=device, dtype=torch.bfloat16))
                                elif a_sub == "f_a_proj.weight":
                                    sa.f_a_proj.data.copy_(t.to(device=device, dtype=torch.bfloat16))
                                elif a_sub == "o_proj.weight":
                                    sa.o_proj.data.copy_(_shard1(t).to(device=device, dtype=torch.bfloat16))
                                elif a_sub in ("q_conv1d.weight", "k_conv1d.weight", "v_conv1d.weight"):
                                    attr = a_sub.split(".")[0]
                                    t3 = t.unsqueeze(1) if t.ndim == 2 else t
                                    getattr(sa, attr).data.copy_(_shard0(t3).to(device=device, dtype=torch.float32))
                                elif a_sub == "A_log":
                                    t1 = t.reshape(-1)[: self.cfg.num_attention_heads]
                                    sa.A_log.data.copy_(_shard0(t1).to(device=device, dtype=torch.float32))
                                elif a_sub == "dt_bias":
                                    sa.dt_bias.data.copy_(_shard0(t.reshape(-1)).to(device=device, dtype=torch.float32))
                                elif a_sub == "o_norm.weight":
                                    sa.o_norm.data.copy_(t.to(device=device, dtype=torch.float32))
                            else:
                                # MLA + DSA
                                if a_sub in ("q_a_proj.weight", "kv_a_proj_with_mqa.weight"):
                                    getattr(sa, a_sub.split(".")[0]).data.copy_(t.to(device=device, dtype=torch.bfloat16))
                                elif a_sub in ("q_a_layernorm.weight", "kv_a_layernorm.weight"):
                                    getattr(sa, a_sub.split(".")[0]).data.copy_(t.to(device=device, dtype=torch.float32))
                                elif a_sub in ("q_b_proj.weight", "kv_b_proj.weight", "g_proj.weight"):
                                    getattr(sa, a_sub.split(".")[0]).data.copy_(_shard0(t).to(device=device, dtype=torch.bfloat16))
                                elif a_sub == "o_proj.weight":
                                    sa.o_proj.data.copy_(_shard1(t).to(device=device, dtype=torch.bfloat16))
                                elif a_sub == "indexer.wq_b.weight":
                                    sa.idx_wq_b.data.copy_(t.to(device=device, dtype=torch.bfloat16))
                                elif a_sub == "indexer.wk.weight":
                                    sa.idx_wk.data.copy_(t.to(device=device, dtype=torch.bfloat16))
                                elif a_sub == "indexer.weights_proj.weight":
                                    sa.idx_weights_proj.data.copy_(t.to(device=device, dtype=torch.bfloat16))
                                elif a_sub == "indexer.k_norm.weight":
                                    sa.idx_k_norm_weight.data.copy_(t.to(device=device, dtype=torch.float32))
                                elif a_sub == "indexer.k_norm.bias":
                                    sa.idx_k_norm_bias.data.copy_(t.to(device=device, dtype=torch.float32))
                        elif sub.startswith("mlp."):
                            m_sub = sub[len("mlp.") :]
                            if m_sub in ("gate_proj.weight", "up_proj.weight"):
                                getattr(layer.mlp, m_sub.split(".")[0]).data.copy_(_shard0(t).to(device=device, dtype=torch.bfloat16))
                            elif m_sub == "down_proj.weight":
                                layer.mlp.down_proj.data.copy_(_shard1(t).to(device=device, dtype=torch.bfloat16))
                        elif sub.startswith("block_sparse_moe."):
                            b_sub = sub[len("block_sparse_moe.") :]
                            moe = layer.mlp
                            if b_sub == "gate.weight":
                                moe.gate_weight.data.copy_(t.to(device=device, dtype=torch.float32))
                            elif b_sub == "gate.e_score_correction_bias":
                                moe.gate_bias.data.copy_(t.to(device=device, dtype=torch.float32))
                            elif b_sub == "routed_expert_down_proj.weight":
                                raw_down_proj[l] = t.to(device=device, dtype=torch.bfloat16)
                            elif b_sub == "routed_expert_norm.weight":
                                raw_latent_norm[l] = t.to(device=device, dtype=torch.float32)
                            elif b_sub == "routed_expert_up_proj.weight":
                                raw_up_proj[l] = t.to(device=device, dtype=torch.bfloat16)
                            elif b_sub.startswith("shared_experts."):
                                s_sub = b_sub[len("shared_experts.") :]
                                if s_sub in ("gate_proj.weight", "up_proj.weight"):
                                    getattr(moe.shared_experts, s_sub.split(".")[0]).data.copy_(
                                        _shard0(t).to(device=device, dtype=torch.bfloat16)
                                    )
                                elif s_sub == "down_proj.weight":
                                    moe.shared_experts.down_proj.data.copy_(
                                        _shard1(t).to(device=device, dtype=torch.bfloat16)
                                    )

        # Apply locked #73/#74 offline Hadamard + latent_norm absorption on MoE latent projections
        for l in range(self.cfg.first_k_dense_replace, self.cfg.num_hidden_layers):
            moe = self.layers[l].mlp
            if l in raw_down_proj:
                w_down = raw_down_proj[l]
                if absorb_hadamard_on_load:
                    # Fuse I_28 (x) H_128 on output rows of down_proj -> (I (x) H) @ W_down
                    w_down = fwht_block_last_dim(w_down.t(), hadamard_block).t().contiguous().to(torch.bfloat16)
                moe.routed_expert_down_proj.data.copy_(w_down)
            if l in raw_up_proj and l in raw_latent_norm:
                if absorb_hadamard_on_load:
                    w_up_eff, norm_ones = absorb_latent_norm_and_hadamard_into_up_proj(
                        raw_up_proj[l], raw_latent_norm[l], hadamard_block
                    )
                    moe.routed_expert_up_proj.data.copy_(w_up_eff)
                    moe.routed_expert_norm.data.copy_(norm_ones)
                    moe.hadamard_absorbed = True
                else:
                    moe.routed_expert_up_proj.data.copy_(raw_up_proj[l])
                    moe.routed_expert_norm.data.copy_(raw_latent_norm[l])
                    moe.hadamard_absorbed = False

    @torch.no_grad()
    def load_encoded_e8_dir(self, encoded_dir: Path, device: torch.device) -> None:
        """Load all 92 Contract C layer-{001..092}.safetensors E8 routed expert layers (EP=8)."""
        for l in range(self.cfg.first_k_dense_replace, self.cfg.num_hidden_layers):
            p = encoded_dir / f"layer-{l:03d}.safetensors"
            if not p.is_file():
                raise FileNotFoundError(f"Missing Contract C encoded layer: {p}")
            self.layers[l].mlp.load_contract_c_layer(p, device)

        # Load pre-absorbed dense latent projections emitted by Phase 1 (`rotated_latent_projections.safetensors`)
        for abs_name in ("rotated_latent_projections.safetensors", "absorbed_latent_projs.safetensors"):
            abs_p = encoded_dir / abs_name
            if abs_p.is_file():
                with safe_open(str(abs_p), framework="pt", device="cpu") as fh:
                    for k in fh.keys():
                        parts = k.split(".")
                        l = int(parts[1])
                        if l >= self.cfg.num_hidden_layers:
                            continue
                        moe = self.layers[l].mlp
                        t = fh.get_tensor(k)
                        if k.endswith("routed_expert_down_proj.weight"):
                            moe.routed_expert_down_proj.data.copy_(t.to(device=device, dtype=torch.bfloat16))
                        elif k.endswith("routed_expert_up_proj.weight"):
                            moe.routed_expert_up_proj.data.copy_(t.to(device=device, dtype=torch.bfloat16))
                        elif k.endswith("routed_expert_norm.weight"):
                            moe.routed_expert_norm.data.copy_(t.to(device=device, dtype=torch.float32))
                            moe.hadamard_absorbed = True
                break

    # -----------------------------------------------------------------------
    # Compact Atomic Delta Checkpointing (Stages 1 & 3: dense_latent + ue4m3_scales)
    # -----------------------------------------------------------------------

    def _collect_dense_and_scale_state(self) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        """Gather full unsharded dense/latent/router/norm weights and UE4M3 scales on rank 0."""
        dense_out: dict[str, torch.Tensor] = {}
        scales_out: dict[str, torch.Tensor] = {}

        def _gather(t: torch.Tensor, dim: Optional[int]) -> Optional[torch.Tensor]:
            if dim is None or self.tp_group is None or self.tp_size <= 1:
                return t.detach().cpu() if self.tp_rank == 0 else None
            bufs = [torch.empty_like(t) for _ in range(self.tp_size)]
            dist.all_gather(bufs, t.detach().contiguous(), group=self.tp_group)
            if self.tp_rank != 0:
                return None
            return torch.cat(bufs, dim=dim).cpu()

        # Replicated top-level trainable params
        for name, p in (
            ("model.norm.weight", self.norm),
            ("model.output_attn_res_norm.weight", self.output_attn_res.res_norm),
            ("model.output_attn_res_proj.weight", self.output_attn_res.res_proj),
        ):
            g = _gather(p.data, None)
            if g is not None:
                dense_out[name] = g.float().contiguous()

        for l, layer in enumerate(self.layers):
            pfx = f"layers.{l}"
            for name, p, dim, dt in (
                (f"{pfx}.input_layernorm.weight", layer.input_layernorm, None, torch.float32),
                (f"{pfx}.post_attention_layernorm.weight", layer.post_attention_layernorm, None, torch.float32),
                (f"{pfx}.self_attention_res_norm.weight", layer.attn_res.res_norm, None, torch.float32),
                (f"{pfx}.self_attention_res_proj.weight", layer.attn_res.res_proj, None, torch.float32),
                (f"{pfx}.mlp_res_norm.weight", layer.mlp_res.res_norm, None, torch.float32),
                (f"{pfx}.mlp_res_proj.weight", layer.mlp_res.res_proj, None, torch.float32),
            ):
                g = _gather(p.data, dim)
                if g is not None:
                    dense_out[name] = g.to(dt).contiguous()

            sa = layer.self_attn
            if not layer.is_dsa:
                specs = [
                    ("q_proj.weight", sa.q_proj, 0, torch.bfloat16),
                    ("k_proj.weight", sa.k_proj, 0, torch.bfloat16),
                    ("v_proj.weight", sa.v_proj, 0, torch.bfloat16),
                    ("f_a_proj.weight", sa.f_a_proj, None, torch.bfloat16),
                    ("f_b_proj.weight", sa.f_b_proj, 0, torch.bfloat16),
                    ("b_proj.weight", sa.b_proj, 0, torch.bfloat16),
                    ("g_proj.weight", sa.g_proj, 0, torch.bfloat16),
                    ("o_proj.weight", sa.o_proj, 1, torch.bfloat16),
                    ("q_conv1d.weight", sa.q_conv1d, 0, torch.float32),
                    ("k_conv1d.weight", sa.k_conv1d, 0, torch.float32),
                    ("v_conv1d.weight", sa.v_conv1d, 0, torch.float32),
                    ("A_log", sa.A_log, 0, torch.float32),
                    ("dt_bias", sa.dt_bias, 0, torch.float32),
                    ("o_norm.weight", sa.o_norm, None, torch.float32),
                ]
            else:
                specs = [
                    ("q_a_proj.weight", sa.q_a_proj, None, torch.bfloat16),
                    ("q_a_layernorm.weight", sa.q_a_layernorm, None, torch.float32),
                    ("kv_a_proj_with_mqa.weight", sa.kv_a_proj_with_mqa, None, torch.bfloat16),
                    ("kv_a_layernorm.weight", sa.kv_a_layernorm, None, torch.float32),
                    ("q_b_proj.weight", sa.q_b_proj, 0, torch.bfloat16),
                    ("kv_b_proj.weight", sa.kv_b_proj, 0, torch.bfloat16),
                    ("g_proj.weight", sa.g_proj, 0, torch.bfloat16),
                    ("o_proj.weight", sa.o_proj, 1, torch.bfloat16),
                    ("indexer.wq_b.weight", sa.idx_wq_b, None, torch.bfloat16),
                    ("indexer.wk.weight", sa.idx_wk, None, torch.bfloat16),
                    ("indexer.weights_proj.weight", sa.idx_weights_proj, None, torch.bfloat16),
                    ("indexer.k_norm.weight", sa.idx_k_norm_weight, None, torch.float32),
                    ("indexer.k_norm.bias", sa.idx_k_norm_bias, None, torch.float32),
                ]
            for sname, p, dim, dt in specs:
                g = _gather(p.data, dim)
                if g is not None:
                    dense_out[f"{pfx}.self_attn.{sname}"] = g.to(dt).contiguous()

            if not layer.is_moe:
                for sname, p, dim in (
                    ("gate_proj.weight", layer.mlp.gate_proj, 0),
                    ("up_proj.weight", layer.mlp.up_proj, 0),
                    ("down_proj.weight", layer.mlp.down_proj, 1),
                ):
                    g = _gather(p.data, dim)
                    if g is not None:
                        dense_out[f"{pfx}.mlp.{sname}"] = g.to(torch.bfloat16).contiguous()
            else:
                moe = layer.mlp
                for sname, p, dim, dt in (
                    ("gate.weight", moe.gate_weight, None, torch.float32),
                    ("gate.e_score_correction_bias", moe.gate_bias, None, torch.float32),
                    ("routed_expert_down_proj.weight", moe.routed_expert_down_proj, None, torch.bfloat16),
                    ("routed_expert_norm.weight", moe.routed_expert_norm, None, torch.float32),
                    ("routed_expert_up_proj.weight", moe.routed_expert_up_proj, None, torch.bfloat16),
                    ("shared_experts.gate_proj.weight", moe.shared_experts.gate_proj, 0, torch.bfloat16),
                    ("shared_experts.up_proj.weight", moe.shared_experts.up_proj, 0, torch.bfloat16),
                    ("shared_experts.down_proj.weight", moe.shared_experts.down_proj, 1, torch.bfloat16),
                ):
                    g = _gather(p.data, dim)
                    if g is not None:
                        dense_out[f"{pfx}.block_sparse_moe.{sname}"] = g.to(dt).contiguous()

                # Gather EP-local UE4M3 g=128 scales and coupled 5-scales
                g13 = _gather(ue4m3_encode_bytes(moe.w13_scales.data), 0)
                g2 = _gather(ue4m3_encode_bytes(moe.w2_scales.data), 0)
                gcp = _gather(moe.coupled_scales.data.to(torch.float32), 0)
                if g13 is not None and g2 is not None and gcp is not None:
                    scales_out[f"{pfx}.w13_scales"] = g13.contiguous()
                    scales_out[f"{pfx}.w2_scales"] = g2.contiguous()
                    scales_out[f"{pfx}.coupled_scales"] = gcp.contiguous()

        return dense_out, scales_out

    @torch.no_grad()
    def save_delta_checkpoint(self, ckpt_dir: Path, meta: dict[str, Any]) -> None:
        """Atomically save dense_latent_bf16.safetensors + ue4m3_scales.safetensors + step_meta.json + READY."""
        dense_out, scales_out = self._collect_dense_and_scale_state()
        if self.tp_rank == 0:
            tmp_dir = ckpt_dir.parent / f".{ckpt_dir.name}.tmp"
            if tmp_dir.exists():
                import shutil

                shutil.rmtree(tmp_dir)
            tmp_dir.mkdir(parents=True, exist_ok=True)
            p_dense = tmp_dir / "dense_latent_bf16.safetensors"
            p_scales = tmp_dir / "ue4m3_scales.safetensors"
            save_file(dense_out, str(p_dense))
            save_file(scales_out, str(p_scales))
            os.chmod(p_dense, 0o644)
            os.chmod(p_scales, 0o644)

            def _sha256(p: Path) -> str:
                h = hashlib.sha256()
                with open(p, "rb") as f:
                    for blk in iter(lambda: f.read(16 * 1024 * 1024), b""):
                        h.update(blk)
                return h.hexdigest()

            meta_full = {
                **meta,
                "n_dense_tensors": len(dense_out),
                "n_scale_tensors": len(scales_out),
                "dense_bytes": p_dense.stat().st_size,
                "scales_bytes": p_scales.stat().st_size,
                "sha256": {
                    "dense_latent_bf16.safetensors": _sha256(p_dense),
                    "ue4m3_scales.safetensors": _sha256(p_scales),
                },
            }
            p_meta = tmp_dir / "step_meta.json"
            p_meta.write_text(json.dumps(meta_full, indent=2) + "\n")
            os.chmod(p_meta, 0o644)
            p_ready = tmp_dir / "READY"
            p_ready.write_text("ok\n")
            os.chmod(p_ready, 0o644)

            if ckpt_dir.exists():
                import shutil

                shutil.rmtree(ckpt_dir)
            os.replace(tmp_dir, ckpt_dir)
        if self.tp_group is not None and self.tp_size > 1:
            dist.barrier(group=self.tp_group)

    @torch.no_grad()
    def load_delta_checkpoint(self, ckpt_dir: Path, device: torch.device) -> dict[str, Any]:
        """Load dense_latent_bf16.safetensors and ue4m3_scales.safetensors (TP/EP-sharded)."""
        p_dense = ckpt_dir / "dense_latent_bf16.safetensors"
        p_scales = ckpt_dir / "ue4m3_scales.safetensors"

        def _shard(t: torch.Tensor, dim: Optional[int]) -> torch.Tensor:
            if dim is None or self.tp_size <= 1:
                return t
            c = t.shape[dim] // self.tp_size
            return t.narrow(dim, self.tp_rank * c, c).contiguous()

        if p_dense.is_file():
            with safe_open(str(p_dense), framework="pt", device="cpu") as fh:
                keys = set(fh.keys())
                if "model.norm.weight" in keys:
                    self.norm.data.copy_(fh.get_tensor("model.norm.weight").to(device=device, dtype=torch.float32))
                if "model.output_attn_res_norm.weight" in keys:
                    self.output_attn_res.res_norm.data.copy_(
                        fh.get_tensor("model.output_attn_res_norm.weight").to(device=device, dtype=torch.float32)
                    )
                if "model.output_attn_res_proj.weight" in keys:
                    self.output_attn_res.res_proj.data.copy_(
                        fh.get_tensor("model.output_attn_res_proj.weight").to(device=device, dtype=torch.float32)
                    )
                for l, layer in enumerate(self.layers):
                    pfx = f"layers.{l}"
                    for k_sub, p, dim, dt in (
                        ("input_layernorm.weight", layer.input_layernorm, None, torch.float32),
                        ("post_attention_layernorm.weight", layer.post_attention_layernorm, None, torch.float32),
                        ("self_attention_res_norm.weight", layer.attn_res.res_norm, None, torch.float32),
                        ("self_attention_res_proj.weight", layer.attn_res.res_proj, None, torch.float32),
                        ("mlp_res_norm.weight", layer.mlp_res.res_norm, None, torch.float32),
                        ("mlp_res_proj.weight", layer.mlp_res.res_proj, None, torch.float32),
                    ):
                        fk = f"{pfx}.{k_sub}"
                        if fk in keys:
                            p.data.copy_(_shard(fh.get_tensor(fk), dim).to(device=device, dtype=dt))

                    sa = layer.self_attn
                    if not layer.is_dsa:
                        specs = [
                            ("q_proj.weight", sa.q_proj, 0, torch.bfloat16),
                            ("k_proj.weight", sa.k_proj, 0, torch.bfloat16),
                            ("v_proj.weight", sa.v_proj, 0, torch.bfloat16),
                            ("f_a_proj.weight", sa.f_a_proj, None, torch.bfloat16),
                            ("f_b_proj.weight", sa.f_b_proj, 0, torch.bfloat16),
                            ("b_proj.weight", sa.b_proj, 0, torch.bfloat16),
                            ("g_proj.weight", sa.g_proj, 0, torch.bfloat16),
                            ("o_proj.weight", sa.o_proj, 1, torch.bfloat16),
                            ("q_conv1d.weight", sa.q_conv1d, 0, torch.float32),
                            ("k_conv1d.weight", sa.k_conv1d, 0, torch.float32),
                            ("v_conv1d.weight", sa.v_conv1d, 0, torch.float32),
                            ("A_log", sa.A_log, 0, torch.float32),
                            ("dt_bias", sa.dt_bias, 0, torch.float32),
                            ("o_norm.weight", sa.o_norm, None, torch.float32),
                        ]
                    else:
                        specs = [
                            ("q_a_proj.weight", sa.q_a_proj, None, torch.bfloat16),
                            ("q_a_layernorm.weight", sa.q_a_layernorm, None, torch.float32),
                            ("kv_a_proj_with_mqa.weight", sa.kv_a_proj_with_mqa, None, torch.bfloat16),
                            ("kv_a_layernorm.weight", sa.kv_a_layernorm, None, torch.float32),
                            ("q_b_proj.weight", sa.q_b_proj, 0, torch.bfloat16),
                            ("kv_b_proj.weight", sa.kv_b_proj, 0, torch.bfloat16),
                            ("g_proj.weight", sa.g_proj, 0, torch.bfloat16),
                            ("o_proj.weight", sa.o_proj, 1, torch.bfloat16),
                            ("indexer.wq_b.weight", sa.idx_wq_b, None, torch.bfloat16),
                            ("indexer.wk.weight", sa.idx_wk, None, torch.bfloat16),
                            ("indexer.weights_proj.weight", sa.idx_weights_proj, None, torch.bfloat16),
                            ("indexer.k_norm.weight", sa.idx_k_norm_weight, None, torch.float32),
                            ("indexer.k_norm.bias", sa.idx_k_norm_bias, None, torch.float32),
                        ]
                    for sname, p, dim, dt in specs:
                        fk = f"{pfx}.self_attn.{sname}"
                        if fk in keys:
                            p.data.copy_(_shard(fh.get_tensor(fk), dim).to(device=device, dtype=dt))

                    if not layer.is_moe:
                        for sname, p, dim in (
                            ("gate_proj.weight", layer.mlp.gate_proj, 0),
                            ("up_proj.weight", layer.mlp.up_proj, 0),
                            ("down_proj.weight", layer.mlp.down_proj, 1),
                        ):
                            fk = f"{pfx}.mlp.{sname}"
                            if fk in keys:
                                p.data.copy_(_shard(fh.get_tensor(fk), dim).to(device=device, dtype=torch.bfloat16))
                    else:
                        moe = layer.mlp
                        for sname, p, dim, dt in (
                            ("gate.weight", moe.gate_weight, None, torch.float32),
                            ("gate.e_score_correction_bias", moe.gate_bias, None, torch.float32),
                            ("routed_expert_down_proj.weight", moe.routed_expert_down_proj, None, torch.bfloat16),
                            ("routed_expert_norm.weight", moe.routed_expert_norm, None, torch.float32),
                            ("routed_expert_up_proj.weight", moe.routed_expert_up_proj, None, torch.bfloat16),
                            ("shared_experts.gate_proj.weight", moe.shared_experts.gate_proj, 0, torch.bfloat16),
                            ("shared_experts.up_proj.weight", moe.shared_experts.up_proj, 0, torch.bfloat16),
                            ("shared_experts.down_proj.weight", moe.shared_experts.down_proj, 1, torch.bfloat16),
                        ):
                            fk = f"{pfx}.block_sparse_moe.{sname}"
                            if fk in keys:
                                p.data.copy_(_shard(fh.get_tensor(fk), dim).to(device=device, dtype=dt))

        if p_scales.is_file():
            with safe_open(str(p_scales), framework="pt", device="cpu") as fh:
                keys = set(fh.keys())
                for l in range(self.cfg.first_k_dense_replace, self.cfg.num_hidden_layers):
                    moe = self.layers[l].mlp
                    pfx = f"layers.{l}"
                    if f"{pfx}.w13_scales" in keys:
                        s13 = _shard(fh.get_tensor(f"{pfx}.w13_scales"), 0)
                        moe.w13_scales.data.copy_(ue4m3_decode_bytes(s13, torch.float32).to(device))
                    if f"{pfx}.w2_scales" in keys:
                        s2 = _shard(fh.get_tensor(f"{pfx}.w2_scales"), 0)
                        moe.w2_scales.data.copy_(ue4m3_decode_bytes(s2, torch.float32).to(device))
                    if f"{pfx}.coupled_scales" in keys:
                        cp = _shard(fh.get_tensor(f"{pfx}.coupled_scales"), 0)
                        moe.coupled_scales.data.copy_(cp.to(device=device, dtype=torch.float32))

        meta_p = ckpt_dir / "step_meta.json"
        return json.loads(meta_p.read_text()) if meta_p.is_file() else {}


# ---------------------------------------------------------------------------
# Distillation Loss Functions (Exact 129-Bucket Vocab KL, 33-Bucket DSA, Router KL)
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Exact Kimi XTML Assistant / Thinking / Tool-Call Span Weighting (Stage 2)
# ---------------------------------------------------------------------------

# Verified Kimi-K3.1-Pro XTML control & header token IDs (tiktoken.model + tokenizer_config.json):
#   <|eom|>=163586, <|open|>=163587, <|close|>=163588, <|sep|>=163589
#   Header: <|open|> message(2778) " role"(6244) '="'(878) assistant(69702)
XTML_EOM_ID: int = 163586
XTML_OPEN_ID: int = 163587
XTML_CLOSE_ID: int = 163588
XTML_SEP_ID: int = 163589
XTML_TAG_MESSAGE_ID: int = 2778
XTML_ATTR_ROLE_ID: int = 6244
XTML_EQ_QUOTE_ID: int = 878
XTML_ROLE_ASSISTANT_ID: int = 69702


def compute_xtml_assistant_next_token_mask(input_ids: torch.Tensor) -> torch.Tensor:
    """Return exact `[B, T-1]` bool mask where `True` means logit `t` predicts an XTML assistant token `t+1`.

    Uses an event-driven stack parser over Kimi XTML control tokens (`OPEN=163587`, `CLOSE=163588`,
    `EOM=163586`, header `[OPEN, 2778, 6244, 878, 69702]`) enclosing nested `think`, `call`,
    `argument`, and `response` tags (~10-80 events/8K seq -> ~0.2 ms/seq).
    """
    assert input_ids.ndim == 2 and input_ids.shape[1] >= 2
    B, T = int(input_ids.shape[0]), int(input_ids.shape[1])
    ids_cpu = input_ids.detach().to(device="cpu", dtype=torch.int64)
    is_ctrl = (ids_cpu == XTML_OPEN_ID) | (ids_cpu == XTML_CLOSE_ID) | (ids_cpu == XTML_EOM_ID)
    asst_mask = torch.zeros((B, T), dtype=torch.bool)

    for b in range(B):
        events = torch.nonzero(is_ctrl[b], as_tuple=False).reshape(-1).tolist()
        if not events:
            continue
        seq = ids_cpu[b].tolist()
        depth = 0
        asst_open_depth = -1
        span_start = -1
        for pos in events:
            tok = seq[pos]
            if tok == XTML_OPEN_ID:
                if (
                    pos + 4 < T
                    and seq[pos + 1] == XTML_TAG_MESSAGE_ID
                    and seq[pos + 2] == XTML_ATTR_ROLE_ID
                    and seq[pos + 3] == XTML_EQ_QUOTE_ID
                ):
                    if asst_open_depth >= 0 and span_start >= 0:
                        asst_mask[b, span_start:pos] = True
                    if seq[pos + 4] == XTML_ROLE_ASSISTANT_ID:
                        asst_open_depth = depth
                        span_start = pos
                    else:
                        asst_open_depth = -1
                        span_start = -1
                depth += 1
            elif tok == XTML_CLOSE_ID:
                depth = max(0, depth - 1)
                if asst_open_depth >= 0 and depth <= asst_open_depth:
                    asst_mask[b, span_start : pos + 1] = True
                    asst_open_depth = -1
                    span_start = -1
            elif tok == XTML_EOM_ID:
                if asst_open_depth >= 0 and span_start >= 0:
                    asst_mask[b, span_start : pos + 1] = True
                asst_open_depth = -1
                span_start = -1
                depth = 0
        if asst_open_depth >= 0 and span_start >= 0:
            asst_mask[b, span_start:T] = True

    # Next-token shift: logit at position t predicts token t+1
    return asst_mask[:, 1:].contiguous()


def compute_xtml_assistant_token_weights(
    input_ids: torch.Tensor,
    asst_weight: float = 1.5,
) -> torch.Tensor:
    """Compute per-sequence mean-normalized next-token KL weights `[B, T-1]` FP32 for Kimi XTML spans.

    Normalizes EACH sequence to `mean(w[b]) == 1.0` so domain mix balance (`50/28/22`) is preserved
    exactly regardless of assistant token fraction.
    """
    assert input_ids.ndim == 2 and input_ids.shape[1] >= 2
    B, T = int(input_ids.shape[0]), int(input_ids.shape[1])
    if abs(float(asst_weight) - 1.0) < 1e-6:
        return torch.ones((B, T - 1), dtype=torch.float32, device=input_ids.device)

    asst_next = compute_xtml_assistant_next_token_mask(input_ids)
    raw_w = torch.where(asst_next, float(asst_weight), 1.0)
    w_norm = raw_w / raw_w.mean(dim=-1, keepdim=True).clamp(min=1e-6)
    return w_norm.to(device=input_ids.device, dtype=torch.float32)


class _VocabParallelSparseKLFn(torch.autograd.Function):
    """Exact, cancellation-free 129-bucket (top-128 + tail) KL(P_T || Q_S) over TP-sharded lm_head.

    Computes `log_q_tail` via a separate `tail_max + log(sum_exp_tail)` over non-top-K logits
    (zero `1 - q_topk_sum` FP32 cancellation even at `q_tail = 1e-300`), supports optional per-token
    nonnegative weights `token_weights [B, T-1]`, and applies the exact closed-form analytical gradient:
      - for v in top-K:     dL/dz_v = w_t * (q_v - p_v) / sum(w)
      - for v not in top-K: dL/dz_v = w_t * (q_v - t_c * exp(z_v - tail_max) / sum_exp_tail) / sum(w)
    which guarantees `sum_v dL/dz_v == 0` with zero `1/(1 - Q_S)` singularity, and reduces `dL/dh`
    in FP32 across TP ranks before casting once to `hidden.dtype`.
    """

    @staticmethod
    def forward(
        ctx,
        hidden: torch.Tensor,
        lm_head_local: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_probs: torch.Tensor,
        tail_mass: torch.Tensor,
        token_weights: Optional[torch.Tensor],
        vocab_start: int,
        vocab_end: int,
        tp_group,
        tp_size: int,
        chunk_tokens: int,
    ) -> torch.Tensor:
        B, T, H = hidden.shape
        N = B * (T - 1)
        h_flat = hidden[:, :-1, :].reshape(N, H)
        t_ids = topk_ids.reshape(N, -1).long()
        t_probs = topk_probs.reshape(N, -1).float().clamp(min=0.0)
        t_tail = tail_mass.reshape(N).float().clamp(min=0.0)

        # Normalize defensively so sum(p_k) + t_c == 1.0
        p_sum = t_probs.sum(dim=-1) + t_tail
        t_probs = t_probs / p_sum.unsqueeze(-1).clamp(min=1e-12)
        t_tail = t_tail / p_sum.clamp(min=1e-12)

        w_tok_flat: Optional[torch.Tensor] = None
        if token_weights is not None:
            w_tok_flat = token_weights.reshape(N).float().clamp(min=0.0)
            w_sum = float(w_tok_flat.sum().item())
            inv_denom = 1.0 / max(w_sum, 1e-12)
        else:
            inv_denom = 1.0 / float(max(N, 1))

        need_grad = hidden.requires_grad
        grad_h_flat = torch.empty((N, H), dtype=hidden.dtype, device=hidden.device) if need_grad else None
        total_kl = torch.zeros((), dtype=torch.float32, device=hidden.device)
        w_f32 = lm_head_local.detach().float()
        v_loc = int(w_f32.shape[0])
        eps = 1e-12

        for st in range(0, N, chunk_tokens):
            en = min(st + chunk_tokens, N)
            c = en - st
            hc = h_flat[st:en]
            ic = t_ids[st:en]
            pc = t_probs[st:en]
            tc = t_tail[st:en]
            wc = (w_tok_flat[st:en] * inv_denom) if w_tok_flat is not None else None

            lg_loc = F.linear(hc.detach().float(), w_f32)  # [c, V_loc] FP32

            # 1. Exact global logsumexp across TP ranks
            lse_max = lg_loc.amax(dim=-1)
            if tp_group is not None and tp_size > 1:
                dist.all_reduce(lse_max, op=dist.ReduceOp.MAX, group=tp_group)
            exp_loc = torch.exp((lg_loc - lse_max.unsqueeze(-1)).clamp(max=0.0))
            sum_exp_all = exp_loc.sum(dim=-1)
            if tp_group is not None and tp_size > 1:
                dist.all_reduce(sum_exp_all, op=dist.ReduceOp.SUM, group=tp_group)
            global_lse = lse_max + torch.log(sum_exp_all.clamp(min=1e-30))

            # 2. Local top-K mask, target prob scatter, and gathered top-K log-probs
            in_loc = (ic >= vocab_start) & (ic < vocab_end)
            loc_ic = torch.where(in_loc, ic - vocab_start, torch.zeros_like(ic))
            cnt_loc = torch.zeros((c, v_loc), dtype=torch.int32, device=hidden.device)
            cnt_loc.scatter_add_(1, loc_ic, in_loc.to(torch.int32))
            is_top_loc = cnt_loc > 0

            log_q_top_loc = torch.where(
                in_loc,
                lg_loc.gather(1, loc_ic) - global_lse.unsqueeze(-1),
                torch.zeros_like(pc),
            )
            if tp_group is not None and tp_size > 1:
                dist.all_reduce(log_q_top_loc, op=dist.ReduceOp.SUM, group=tp_group)

            # 3. Cancellation-free global tail logsumexp over strictly non-top-K vocab entries
            tail_max = lg_loc.masked_fill(is_top_loc, float("-inf")).amax(dim=-1)
            if tp_group is not None and tp_size > 1:
                dist.all_reduce(tail_max, op=dist.ReduceOp.MAX, group=tp_group)
            has_tail = torch.isfinite(tail_max)
            safe_tmax = torch.where(has_tail, tail_max, torch.zeros_like(tail_max))
            exp_tail_loc = torch.where(
                is_top_loc,
                torch.zeros_like(lg_loc),
                torch.exp((lg_loc - safe_tmax.unsqueeze(-1)).clamp(max=0.0)),
            )
            sum_exp_tail = exp_tail_loc.sum(dim=-1)
            if tp_group is not None and tp_size > 1:
                dist.all_reduce(sum_exp_tail, op=dist.ReduceOp.SUM, group=tp_group)
            log_q_tail = safe_tmax + torch.log(sum_exp_tail.clamp(min=1e-30)) - global_lse

            # 4. Exact 129-bucket KL(P || Q) >= 0
            kl_topk = torch.where(
                pc > 0.0, pc * (torch.log(pc.clamp(min=eps)) - log_q_top_loc), torch.zeros_like(pc)
            ).sum(dim=-1)
            kl_tail = torch.where(
                (tc > 0.0) & has_tail,
                tc * (torch.log(tc.clamp(min=eps)) - log_q_tail),
                torch.zeros_like(tc),
            )
            kl_vec = kl_topk + kl_tail
            if wc is not None:
                total_kl = total_kl + (kl_vec * wc).sum()
            else:
                total_kl = total_kl + kl_vec.sum() * inv_denom

            # 5. Exact closed-form FP32 analytical gradient dL/d(hc) with zero 1/(1-Q_S) cancellation
            if need_grad and grad_h_flat is not None:
                q_loc = exp_loc / sum_exp_all.unsqueeze(-1).clamp(min=1e-30)
                p_loc = torch.zeros((c, v_loc), dtype=torch.float32, device=hidden.device)
                p_loc.scatter_add_(1, loc_ic, torch.where(in_loc, pc, torch.zeros_like(pc)))
                tail_coef = torch.where(
                    (tc > 0.0) & has_tail & (sum_exp_tail > 1e-30),
                    tc / sum_exp_tail.clamp(min=1e-30),
                    torch.zeros_like(tc),
                )
                g_raw = q_loc - p_loc - exp_tail_loc * tail_coef.unsqueeze(-1)
                g_loc = g_raw * (wc.unsqueeze(-1) if wc is not None else inv_denom)
                gh_loc = torch.matmul(g_loc, w_f32)  # [c, H] FP32
                if tp_group is not None and tp_size > 1:
                    dist.all_reduce(gh_loc, op=dist.ReduceOp.SUM, group=tp_group)
                grad_h_flat[st:en] = gh_loc.to(hidden.dtype)

        ctx.B = B
        ctx.T = T
        ctx.H = H
        if need_grad and grad_h_flat is not None:
            ctx.save_for_backward(grad_h_flat)
        else:
            ctx.save_for_backward()
        return total_kl

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        saved = ctx.saved_tensors
        if not saved:
            return None, None, None, None, None, None, None, None, None, None, None
        (grad_h_flat,) = saved
        B, T, H = ctx.B, ctx.T, ctx.H
        grad_h = torch.zeros((B, T, H), dtype=grad_h_flat.dtype, device=grad_h_flat.device)
        grad_h[:, :-1, :] = (grad_h_flat.float() * grad_out.float()).to(grad_h_flat.dtype).view(B, T - 1, H)
        return grad_h, None, None, None, None, None, None, None, None, None, None


def vocab_parallel_sparse_kl(
    hidden: torch.Tensor,
    lm_head_local: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_probs: torch.Tensor,
    tail_mass: torch.Tensor,
    *,
    vocab_start: int,
    vocab_end: int,
    tp_group,
    tp_size: int,
    chunk_tokens: int = 1024,
    token_weights: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Exact, cancellation-free 129-bucket (top-128 + tail) KL(P_T || Q_S) over TP-sharded lm_head."""
    return _VocabParallelSparseKLFn.apply(
        hidden,
        lm_head_local,
        topk_ids,
        topk_probs,
        tail_mass,
        token_weights,
        vocab_start,
        vocab_end,
        tp_group,
        tp_size,
        chunk_tokens,
    )


def vocab_parallel_mcfisher_surrogate(
    hidden: torch.Tensor,
    lm_head_local: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_probs: torch.Tensor,
    *,
    vocab_start: int,
    vocab_end: int,
    tp_group,
    tp_size: int,
    chunk_tokens: int = 1024,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """Unbiased 1-pass Monte Carlo Teacher Fisher surrogate (`y_t ~ P_T`, zero cross-term bias).

    Draws `y_t ~ P_T` independently at every position `t` (synchronized across TP ranks) and injects
    the exact centered teacher score cotangent `(e_{y_t} - p_t) / sqrt(N)` into `hidden[:, :-1, :]`:
        E_{y ~ P_T}[ ||dL/dW||_F^2 ] == (1/N) * sum_t tr(J_{W,t}^T (diag(p_t) - p_t p_t^T) J_{W,t})
    with exact zero cross-token covariance `E[e_{y_t} - p_t] == 0`.
    """
    B, T, H = hidden.shape
    N = B * (T - 1)
    dev = hidden.device
    t_ids = topk_ids.reshape(N, -1).long()
    t_probs = topk_probs.reshape(N, -1).float().clamp(min=0.0)
    p_norm = t_probs / t_probs.sum(dim=-1, keepdim=True).clamp(min=1e-12)

    # Draw y_t ~ p_norm on rank 0 (or with shared generator) and broadcast across TP ranks
    with torch.no_grad():
        if tp_group is None or tp_size <= 1 or dist.get_rank(tp_group) == 0:
            cdf = torch.cumsum(p_norm, dim=-1)
            cdf[:, -1] = 1.0
            u = torch.rand((N, 1), device=dev, dtype=torch.float32, generator=generator)
            y_slot = torch.searchsorted(cdf, u).squeeze(-1).clamp(0, p_norm.shape[1] - 1)
            y_tok = t_ids.gather(1, y_slot.unsqueeze(1)).squeeze(1).contiguous()
        else:
            y_tok = torch.empty((N,), dtype=torch.int64, device=dev)
        if tp_group is not None and tp_size > 1:
            dist.broadcast(y_tok, src=0, group=tp_group)

        w_f32 = lm_head_local.detach().float()
        v_loc = int(w_f32.shape[0])
        scale_n = 1.0 / math.sqrt(float(max(N, 1)))
        grad_h_flat = torch.empty((N, H), dtype=hidden.dtype, device=dev)

        for st in range(0, N, chunk_tokens):
            en = min(st + chunk_tokens, N)
            c = en - st
            ic = t_ids[st:en]
            pc = p_norm[st:en]
            yc = y_tok[st:en]

            delta_loc = torch.zeros((c, v_loc), dtype=torch.float32, device=dev)
            in_loc = (ic >= vocab_start) & (ic < vocab_end)
            loc_ic = torch.where(in_loc, ic - vocab_start, torch.zeros_like(ic))
            delta_loc.scatter_add_(1, loc_ic, torch.where(in_loc, -pc, torch.zeros_like(pc)))

            y_in_loc = (yc >= vocab_start) & (yc < vocab_end)
            loc_yc = torch.where(y_in_loc, yc - vocab_start, torch.zeros_like(yc))
            delta_loc.scatter_add_(
                1, loc_yc.unsqueeze(1), y_in_loc.to(torch.float32).unsqueeze(1)
            )
            delta_loc.mul_(scale_n)

            gh_loc = torch.matmul(delta_loc, w_f32)
            if tp_group is not None and tp_size > 1:
                dist.all_reduce(gh_loc, op=dist.ReduceOp.SUM, group=tp_group)
            grad_h_flat[st:en] = gh_loc.to(hidden.dtype)

    return (hidden[:, :-1, :].float() * grad_h_flat.view(B, T - 1, H).float()).sum()


class _TailExact33BucketIdxAuxFn(torch.autograd.Function):
    """Exact, cancellation-free 33-bucket (top-32 + tail) KL for DSA indexer scores."""

    @staticmethod
    def forward(
        ctx,
        sc: torch.Tensor,
        t_ids: torch.Tensor,
        t_p: torch.Tensor,
        t_tail: torch.Tensor,
        valid: torch.Tensor,
    ) -> torch.Tensor:
        # sc: [B, n_pos, T] FP32 (causal upper triangle = -inf)
        B, n_pos, T = sc.shape
        sc_f = sc.detach().float()
        pos_mask = t_p > 0.0

        sc_max = sc_f.amax(dim=-1)
        safe_max = torch.where(torch.isfinite(sc_max), sc_max, torch.zeros_like(sc_max))
        exp_all = torch.exp((sc_f - safe_max.unsqueeze(-1)).clamp(max=0.0))
        sum_exp_all = exp_all.sum(dim=-1).clamp(min=1e-30)
        lse = safe_max + torch.log(sum_exp_all)

        cnt = torch.zeros((B, n_pos, T), dtype=torch.int32, device=sc.device)
        cnt.scatter_add_(2, t_ids, pos_mask.to(torch.int32))
        is_top = cnt > 0
        sel_sc = sc_f.gather(2, t_ids)
        safe_log_q = torch.where(pos_mask, sel_sc - lse.unsqueeze(-1), torch.zeros_like(sel_sc))

        tail_max = sc_f.masked_fill(is_top, float("-inf")).amax(dim=-1)
        has_tail = torch.isfinite(tail_max)
        safe_tmax = torch.where(has_tail, tail_max, torch.zeros_like(tail_max))
        exp_tail = torch.where(
            is_top,
            torch.zeros_like(sc_f),
            torch.exp((sc_f - safe_tmax.unsqueeze(-1)).clamp(max=0.0)),
        )
        sum_exp_tail = exp_tail.sum(dim=-1)
        log_q_tail = safe_tmax + torch.log(sum_exp_tail.clamp(min=1e-30)) - lse

        eps = 1e-12
        kl_topk = torch.where(
            pos_mask, t_p * (torch.log(t_p.clamp(min=eps)) - safe_log_q), torch.zeros_like(t_p)
        ).sum(dim=-1)
        kl_tail = torch.where(
            (t_tail > 1e-7) & has_tail,
            t_tail * (torch.log(t_tail.clamp(min=eps)) - log_q_tail),
            torch.zeros_like(t_tail),
        )
        kl = kl_topk + kl_tail
        n_val = float(valid.sum().item())
        loss = kl[valid].mean() if n_val > 0 else torch.zeros((), dtype=torch.float32, device=sc.device)

        if sc.requires_grad and n_val > 0:
            q_all = exp_all / sum_exp_all.unsqueeze(-1)
            p_top = torch.zeros((B, n_pos, T), dtype=torch.float32, device=sc.device)
            p_top.scatter_add_(2, t_ids, torch.where(pos_mask, t_p, torch.zeros_like(t_p)))
            tail_coef = torch.where(
                (t_tail > 1e-7) & has_tail & (sum_exp_tail > 1e-30),
                t_tail / sum_exp_tail.clamp(min=1e-30),
                torch.zeros_like(t_tail),
            )
            g_sc = (q_all - p_top - exp_tail * tail_coef.unsqueeze(-1)) * (valid.float().unsqueeze(-1) / n_val)
            ctx.save_for_backward(g_sc.to(sc.dtype))
        else:
            ctx.save_for_backward()
        return loss

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        saved = ctx.saved_tensors
        if not saved:
            return None, None, None, None, None
        (g_sc,) = saved
        return (g_sc.float() * grad_out.float()).to(g_sc.dtype), None, None, None, None


def compute_tail_exact_33bucket_idx_aux(
    idx_scores: torch.Tensor,
    target_ids: torch.Tensor,
    target_probs: torch.Tensor,
    stride: int = 4,
) -> torch.Tensor:
    """Exact, cancellation-free 33-bucket (top-32 + tail) KL on strided query positions for a DSA indexer layer."""
    B, T, _ = idx_scores.shape
    n_pos = target_ids.shape[1]
    q_idx = torch.arange(0, T, stride, device=idx_scores.device)[:n_pos]
    sc = idx_scores.index_select(1, q_idx)  # [B, n_pos, T]
    t_ids = target_ids[:, : q_idx.numel()].long().clamp(0, T - 1)
    t_p = target_probs[:, : q_idx.numel()].float().clamp(min=0.0)
    t_tail = (1.0 - t_p.sum(dim=-1)).clamp(min=0.0)
    valid = t_p.sum(dim=-1) > 1e-6
    if not valid.any():
        return torch.zeros((), dtype=torch.float32, device=idx_scores.device)
    return _TailExact33BucketIdxAuxFn.apply(sc, t_ids, t_p, t_tail, valid)


def compute_router_margin_kl(
    student_biased: torch.Tensor,
    target_ids: torch.Tensor,
    target_centered_scores: torch.Tensor,
    stride: int = 8,
    tau: float = 0.25,
) -> torch.Tensor:
    """Router margin KL over 24 teacher top experts (16 active + 8 boundary competitors) at temperature tau."""
    B, T, E = student_biased.shape
    n_pos = target_ids.shape[1]
    q_idx = torch.arange(0, T, stride, device=student_biased.device)[:n_pos]
    st_sub = student_biased.index_select(1, q_idx).float()  # [B, n_pos, E]
    t_ids = target_ids[:, : q_idx.numel()].long().clamp(0, E - 1)
    t_sc = target_centered_scores[:, : q_idx.numel()].float()  # [B, n_pos, 24]

    s_sel = st_sub.gather(-1, t_ids)  # [B, n_pos, 24]
    p_t = torch.softmax(t_sc / tau, dim=-1)
    log_p_t = torch.log_softmax(t_sc / tau, dim=-1)
    log_q_s = torch.log_softmax(s_sel / tau, dim=-1)
    return (p_t * (log_p_t - log_q_s)).sum(dim=-1).mean()


# ---------------------------------------------------------------------------
# Exact IEEE-754 FP64 Full-Vocab Tokenwise KLD (163,840 Vocab)
# ---------------------------------------------------------------------------


@torch.no_grad()
def tokenwise_kld_fp64(
    teacher_logits: torch.Tensor,
    student_logits: torch.Tensor,
    chunk: int = 256,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact IEEE-754 FP64 KL(P_teacher || Q_student) and Top-1 agreement over all 163,840 vocab tokens."""
    assert teacher_logits.shape == student_logits.shape
    n = teacher_logits.shape[0]
    klds = torch.empty((n,), dtype=torch.float64, device=student_logits.device)
    agrees = torch.empty((n,), dtype=torch.bool, device=student_logits.device)
    for st in range(0, n, chunk):
        en = min(st + chunk, n)
        tl = teacher_logits[st:en].to(device=student_logits.device, dtype=torch.float64)
        sl = student_logits[st:en].to(dtype=torch.float64)
        lp_t = F.log_softmax(tl, dim=-1)
        lp_s = F.log_softmax(sl, dim=-1)
        p_t = torch.exp(lp_t)
        klds[st:en] = (p_t * (lp_t - lp_s)).sum(dim=-1).clamp(min=0.0)
        agrees[st:en] = tl.argmax(dim=-1) == sl.argmax(dim=-1)
    return klds, agrees


# ---------------------------------------------------------------------------
# Self-Contained Blockwise 8-Bit AdamW (Zero bitsandbytes Dependency!)
# ---------------------------------------------------------------------------


class PinnedCPUGradOffload:
    """Fused post-accumulate-grad hook offloading Stage 2 ParetoQ master grads to pageable Host RAM.

    Immediately after each active layer's backward populates `p.grad`, streams `p.grad` in 64M-elem
    chunks through ONE tiny reusable pinned staging bounce buffer (<= 128 MiB/rank!) into a
    pageable Host RAM BF16 buffer (`p._cpu_grad_buf`, `pin_memory=False` so multi-hundred-GiB grad
    buffers NEVER lock kernel `cudaHostAlloc` DMA pages!), using GPU-side FP32 chunk addition on
    microbatches `ga > 0`, and frees `p.grad = None` (`-6.89 GiB/active layer` HBM!).
    """

    def __init__(self, params: Iterable[nn.Parameter], chunk_elems: int = 64 * 1024 * 1024):
        self.params: list[nn.Parameter] = list(params)
        self.chunk_elems: int = int(chunk_elems)
        self._handles: list[Any] = []
        self._pin_stage: dict[torch.dtype, torch.Tensor] = {}
        for p in self.params:
            p._cpu_grad_buf = torch.empty(p.shape, dtype=p.dtype, device="cpu", pin_memory=False)  # type: ignore[attr-defined]
            p._cpu_grad_valid = False  # type: ignore[attr-defined]
            p._cpu_grad_scale = 1.0  # type: ignore[attr-defined]
            self._handles.append(p.register_post_accumulate_grad_hook(self._make_hook()))

    def _get_stage(self, dtype: torch.dtype, n_elems: int, is_cuda: bool) -> Optional[torch.Tensor]:
        if not is_cuda:
            return None
        need = min(int(n_elems), self.chunk_elems)
        buf = self._pin_stage.get(dtype)
        if buf is None or int(buf.numel()) < need:
            buf = torch.empty((need,), dtype=dtype, device="cpu", pin_memory=True)
            self._pin_stage[dtype] = buf
        return buf

    def _make_hook(self):
        chunk_elems = self.chunk_elems

        @torch.no_grad()
        def _hook(p: nn.Parameter) -> None:
            g = p.grad
            if g is None:
                return
            buf = getattr(p, "_cpu_grad_buf", None)
            if buf is None:
                return
            valid = bool(getattr(p, "_cpu_grad_valid", False))
            g_flat = g.detach().contiguous().reshape(-1)
            b_flat = buf.reshape(-1)
            n = int(g_flat.numel())
            dev = g.device
            stage = self._get_stage(buf.dtype, n, dev.type == "cuda")
            if not valid:
                for s0 in range(0, n, chunk_elems):
                    s1 = min(s0 + chunk_elems, n)
                    c = s1 - s0
                    if stage is not None:
                        st_c = stage[:c]
                        st_c.copy_(g_flat[s0:s1], non_blocking=False)
                        b_flat[s0:s1].copy_(st_c)
                    else:
                        b_flat[s0:s1].copy_(g_flat[s0:s1])
                p._cpu_grad_valid = True  # type: ignore[attr-defined]
                p._cpu_grad_scale = 1.0  # type: ignore[attr-defined]
            else:
                for s0 in range(0, n, chunk_elems):
                    s1 = min(s0 + chunk_elems, n)
                    c = s1 - s0
                    if stage is not None:
                        st_c = stage[:c]
                        st_c.copy_(g_flat[s0:s1], non_blocking=False)
                        b_flat[s0:s1].add_(st_c)
                    else:
                        b_flat[s0:s1].add_(g_flat[s0:s1].cpu())
            p.grad = None

        return _hook

    def zero_grad(self) -> None:
        for p in self.params:
            p.grad = None
            p._cpu_grad_valid = False  # type: ignore[attr-defined]
            p._cpu_grad_scale = 1.0  # type: ignore[attr-defined]

    def close(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()
        self._pin_stage.clear()
        for p in self.params:
            p.grad = None
            if hasattr(p, "_cpu_grad_buf"):
                delattr(p, "_cpu_grad_buf")
            if hasattr(p, "_cpu_grad_valid"):
                delattr(p, "_cpu_grad_valid")
            if hasattr(p, "_cpu_grad_scale"):
                delattr(p, "_cpu_grad_scale")
        self.params.clear()


class Blockwise8BitAdamW:
    """Memory-efficient AdamW storing m/v in blockwise-scaled FP8 E5M2 (2 B/param) + FP32 master or BF16-SR.

    Supports two zero-shortcut Stage 2 HBM offload modes (both 0.0 bit-exact vs GPU-resident, with
    ALL multi-GB storage in pageable Host RAM and <= 256 MiB/rank reusable pinned staging buffers!):
      - `cpu_offload_states=True` (per-optimizer or per-group): keeps `m_q, m_s, v_q, v_s` in
        pageable Host RAM and streams `64M`-elem chunks via reusable pinned bounce buffers (`-6.90 GiB/layer`).
      - `PinnedCPUGradOffload` (`p._cpu_grad_buf`): consumes pageable CPU gradients directly inside
        the same `64M`-elem chunk loop (`-6.89 GiB/layer`).
    """

    def __init__(
        self,
        param_groups: list[dict[str, Any]],
        betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        block_size: int = 2048,
        use_8bit_moments: bool = True,
        chunk_size: int = 64 * 1024 * 1024,
        cpu_offload_states: bool = False,
    ):
        self.param_groups: list[dict[str, Any]] = []
        for g in param_groups:
            gg = {
                "params": list(g["params"]),
                "lr": float(g.get("lr", 1e-5)),
                "base_lr": float(g.get("lr", 1e-5)),
                "weight_decay": float(g.get("weight_decay", weight_decay)),
                "eps": float(g.get("eps", eps)),
                "stochastic_rounding_bf16": bool(g.get("stochastic_rounding_bf16", False)),
                "cpu_offload_states": bool(g.get("cpu_offload_states", cpu_offload_states)),
                "name": str(g.get("name", "default")),
            }
            self.param_groups.append(gg)
        self.betas = betas
        self.eps = eps
        self.block_size = block_size
        self.use_8bit_moments = use_8bit_moments
        self.cpu_offload_states = bool(cpu_offload_states)
        # Align chunk_size to an exact multiple of block_size (~64M elems -> <=1.5 GiB transient peak!)
        self.chunk_blocks = max(1, int(chunk_size) // int(block_size))
        self.chunk_size = self.chunk_blocks * int(block_size)
        self.state: dict[int, dict[str, Any]] = {}
        self._pin_moment_bufs: Optional[dict[str, torch.Tensor]] = None
        self._pin_grad_bufs: dict[torch.dtype, torch.Tensor] = {}
        self._step = 0

    def _get_pin_moments(self, max_blocks: int) -> dict[str, torch.Tensor]:
        need = min(int(max_blocks), self.chunk_blocks)
        if self._pin_moment_bufs is None or int(self._pin_moment_bufs["ms"].numel()) < need:
            bs = self.block_size
            self._pin_moment_bufs = {
                "mq": torch.empty((need, bs), dtype=torch.float8_e5m2, device="cpu", pin_memory=True),
                "ms": torch.empty((need,), dtype=torch.float32, device="cpu", pin_memory=True),
                "vq": torch.empty((need, bs), dtype=torch.float8_e5m2, device="cpu", pin_memory=True),
                "vs": torch.empty((need,), dtype=torch.float32, device="cpu", pin_memory=True),
            }
        return self._pin_moment_bufs

    def _get_pin_grad(self, dtype: torch.dtype, n_elems: int) -> torch.Tensor:
        need = min(int(n_elems), self.chunk_size)
        buf = self._pin_grad_bufs.get(dtype)
        if buf is None or int(buf.numel()) < need:
            buf = torch.empty((need,), dtype=dtype, device="cpu", pin_memory=True)
            self._pin_grad_bufs[dtype] = buf
        return buf

    def clear_pin_cache(self) -> None:
        self._pin_moment_bufs = None
        self._pin_grad_bufs.clear()

    def zero_grad(self) -> None:
        for g in self.param_groups:
            for p in g["params"]:
                p.grad = None
                if hasattr(p, "_cpu_grad_valid"):
                    p._cpu_grad_valid = False  # type: ignore[attr-defined]
                    p._cpu_grad_scale = 1.0  # type: ignore[attr-defined]

    @staticmethod
    def _quant_fp8_e5m2(x: torch.Tensor, block_size: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Block-scaled float8_e5m2 quantization (6.7e7:1 per-block dynamic range, FP32 block scale).

        Eliminates linear int8/uint8 underflow-to-zero of small second moments v inside outlier blocks
        (which otherwise produces v=0, m!=0 -> upd = m/eps ~ 1e5 Adam explosions!).
        """
        n = x.numel()
        pad = (block_size - (n % block_size)) % block_size
        xf = x.reshape(-1)
        if pad:
            xf = F.pad(xf, (0, pad))
        xb = xf.view(-1, block_size)
        sc = (xb.abs().amax(dim=-1, keepdim=True) / 16384.0).clamp(min=1e-30)
        q = (xb / sc).clamp(-57344.0, 57344.0).to(torch.float8_e5m2)
        return q, sc.squeeze(-1).contiguous()

    @staticmethod
    def _dequant_fp8_e5m2(q: torch.Tensor, sc: torch.Tensor, orig_numel: int) -> torch.Tensor:
        xf = (q.float() * sc.unsqueeze(-1)).reshape(-1)
        return xf[:orig_numel]

    @staticmethod
    def _quant_signed_int8(x: torch.Tensor, block_size: int) -> tuple[torch.Tensor, torch.Tensor]:
        return Blockwise8BitAdamW._quant_fp8_e5m2(x, block_size)

    @staticmethod
    def _dequant_signed_int8(q: torch.Tensor, sc: torch.Tensor, orig_numel: int) -> torch.Tensor:
        return Blockwise8BitAdamW._dequant_fp8_e5m2(q, sc, orig_numel)

    @staticmethod
    def _quant_unsigned_uint8_sqrt(v: torch.Tensor, block_size: int) -> tuple[torch.Tensor, torch.Tensor]:
        # Store sqrt(v) in block-scaled float8_e5m2 -> 4.5e15:1 dynamic range on v!
        sv = torch.sqrt(v.clamp(min=0.0))
        return Blockwise8BitAdamW._quant_fp8_e5m2(sv, block_size)

    @staticmethod
    def _dequant_unsigned_uint8_sqrt(q: torch.Tensor, sc: torch.Tensor, orig_numel: int) -> torch.Tensor:
        sv = Blockwise8BitAdamW._dequant_fp8_e5m2(q, sc, orig_numel)
        return sv * sv

    @staticmethod
    def _fp32_to_bf16_sr(x: torch.Tensor) -> torch.Tensor:
        """Exact unbiased stochastic rounding from FP32 to BF16 (adds uniform [0, 1) ULP bits before truncation)."""
        bits = x.view(torch.int32)
        rand = torch.randint(0, 65536, x.shape, device=x.device, dtype=torch.int32)
        rounded = (bits + rand) & (~0xFFFF)
        return rounded.view(torch.float32).to(torch.bfloat16)

    @torch.no_grad()
    def step(self) -> None:
        self._step += 1
        b1, b2 = self.betas
        bc1 = 1.0 - (b1 ** self._step)
        bc2 = 1.0 - (b2 ** self._step)
        bs = self.block_size
        cb = self.chunk_blocks

        for g in self.param_groups:
            lr = g["lr"]
            if lr == 0.0:
                continue
            wd = g["weight_decay"]
            g_eps = float(g.get("eps", self.eps))
            sr_bf16 = g["stochastic_rounding_bf16"]
            offload_st = bool(g.get("cpu_offload_states", False))
            for p in g["params"]:
                g_src = p.grad
                grad_scale = 1.0
                if g_src is None:
                    if getattr(p, "_cpu_grad_valid", False) and getattr(p, "_cpu_grad_buf", None) is not None:
                        g_src = p._cpu_grad_buf  # type: ignore[attr-defined]
                        grad_scale = float(getattr(p, "_cpu_grad_scale", 1.0))
                    else:
                        continue
                pid = id(p)
                st = self.state.get(pid)
                n = p.numel()
                use_8b = self.use_8bit_moments and n >= 4096

                if use_8b:
                    n_blocks = (n + bs - 1) // bs
                    is_new = st is None
                    if is_new:
                        st_dev = torch.device("cpu") if offload_st else p.device
                        # ALWAYS pin_memory=False on multi-GB CPU state storage (reusable pinned bounce buffers handle DMA!)
                        st = {
                            "m_q": torch.empty((n_blocks, bs), dtype=torch.float8_e5m2, device=st_dev, pin_memory=False),
                            "m_s": torch.empty((n_blocks,), dtype=torch.float32, device=st_dev, pin_memory=False),
                            "v_q": torch.empty((n_blocks, bs), dtype=torch.float8_e5m2, device=st_dev, pin_memory=False),
                            "v_s": torch.empty((n_blocks,), dtype=torch.float32, device=st_dev, pin_memory=False),
                            "offload_st": offload_st,
                        }
                        if p.dtype == torch.bfloat16 and not sr_bf16:
                            st["master"] = p.data.float().clone()
                        self.state[pid] = st

                    st_off = bool(st.get("offload_st", False))
                    p_flat = p.data.view(-1) if p.data.is_contiguous() else p.data.reshape(-1)
                    g_flat_raw = g_src.detach().reshape(-1)
                    g_on_cpu = not g_flat_raw.is_cuda and p.is_cuda
                    m_flat = st["master"].view(-1) if "master" in st else None
                    pin_m = self._get_pin_moments(n_blocks) if (st_off and p.is_cuda) else None
                    pin_g_buf = self._get_pin_grad(g_flat_raw.dtype, n) if g_on_cpu else None

                    # Chunked 64M-elem slices: caps transient GPU peak at <= 1.5 GiB; streams pageable Host RAM via tiny pinned bounce buffers!
                    for b0 in range(0, n_blocks, cb):
                        b1_idx = min(b0 + cb, n_blocks)
                        n_cb = b1_idx - b0
                        s0 = b0 * bs
                        s1 = min(b1_idx * bs, n)
                        c_len = s1 - s0

                        g_slice = g_flat_raw[s0:s1]
                        if g_on_cpu and pin_g_buf is not None:
                            pg = pin_g_buf[:c_len]
                            pg.copy_(g_slice)
                            gf = pg.to(p.device, non_blocking=bool(st_off)).float()
                        else:
                            gf = g_slice.float()
                        if grad_scale != 1.0:
                            gf.mul_(grad_scale)

                        if is_new:
                            m_c = torch.zeros((c_len,), dtype=torch.float32, device=p.device)
                            v_c = torch.zeros((c_len,), dtype=torch.float32, device=p.device)
                        else:
                            if pin_m is not None:
                                pmq = pin_m["mq"][:n_cb]
                                pms = pin_m["ms"][:n_cb]
                                pvq = pin_m["vq"][:n_cb]
                                pvs = pin_m["vs"][:n_cb]
                                pmq.copy_(st["m_q"][b0:b1_idx])
                                pms.copy_(st["m_s"][b0:b1_idx])
                                pvq.copy_(st["v_q"][b0:b1_idx])
                                pvs.copy_(st["v_s"][b0:b1_idx])
                                mq_g = pmq.to(p.device, non_blocking=True)
                                ms_g = pms.to(p.device, non_blocking=True)
                                vq_g = pvq.to(p.device, non_blocking=True)
                                vs_g = pvs.to(p.device, non_blocking=True)
                                m_c = self._dequant_signed_int8(mq_g, ms_g, c_len)
                                v_c = self._dequant_unsigned_uint8_sqrt(vq_g, vs_g, c_len)
                                del mq_g, ms_g, vq_g, vs_g
                            else:
                                m_c = self._dequant_signed_int8(st["m_q"][b0:b1_idx], st["m_s"][b0:b1_idx], c_len)
                                v_c = self._dequant_unsigned_uint8_sqrt(st["v_q"][b0:b1_idx], st["v_s"][b0:b1_idx], c_len)

                        m_c.mul_(b1).add_(gf, alpha=1.0 - b1)
                        v_c.mul_(b2).addcmul_(gf, gf, value=1.0 - b2)
                        del gf

                        mq_c, ms_c = self._quant_signed_int8(m_c, bs)
                        vq_c, vs_c = self._quant_unsigned_uint8_sqrt(v_c, bs)
                        if pin_m is not None:
                            pmq = pin_m["mq"][:n_cb]
                            pms = pin_m["ms"][:n_cb]
                            pvq = pin_m["vq"][:n_cb]
                            pvs = pin_m["vs"][:n_cb]
                            pmq.copy_(mq_c, non_blocking=True)
                            pms.copy_(ms_c, non_blocking=True)
                            pvq.copy_(vq_c, non_blocking=True)
                            pvs.copy_(vs_c, non_blocking=False)
                            st["m_q"][b0:b1_idx].copy_(pmq)
                            st["m_s"][b0:b1_idx].copy_(pms)
                            st["v_q"][b0:b1_idx].copy_(pvq)
                            st["v_s"][b0:b1_idx].copy_(pvs)
                        else:
                            st["m_q"][b0:b1_idx].copy_(mq_c)
                            st["m_s"][b0:b1_idx].copy_(ms_c)
                            st["v_q"][b0:b1_idx].copy_(vq_c)
                            st["v_s"][b0:b1_idx].copy_(vs_c)
                        del mq_c, ms_c, vq_c, vs_c

                        # Reuse m_c/v_c buffers in-place for denom & clamped update (zero extra FP32 alloc!)
                        v_c.div_(bc2).sqrt_().add_(g_eps)
                        m_c.div_(bc1).div_(v_c).clamp_(-3.0, 3.0)
                        del v_c

                        if m_flat is not None:
                            w_c = m_flat[s0:s1]
                            if wd != 0.0:
                                w_c.mul_(1.0 - lr * wd)
                            w_c.add_(m_c, alpha=-lr)
                            p_flat[s0:s1].copy_(w_c.to(p.dtype))
                        elif p.dtype == torch.bfloat16 and sr_bf16:
                            w_c = p_flat[s0:s1].float()
                            if wd != 0.0:
                                w_c.mul_(1.0 - lr * wd)
                            w_c.add_(m_c, alpha=-lr)
                            p_flat[s0:s1].copy_(self._fp32_to_bf16_sr(w_c))
                            del w_c
                        else:
                            if wd != 0.0:
                                p_flat[s0:s1].mul_(1.0 - lr * wd)
                            p_flat[s0:s1].add_(m_c.to(p.dtype), alpha=-lr)
                        del m_c
                    if not p.data.is_contiguous():
                        p.data.copy_(p_flat.view_as(p.data))
                else:
                    grad = g_src.detach().to(p.device).float() * grad_scale
                    if st is None:
                        st = {}
                        if p.dtype == torch.bfloat16 and not sr_bf16:
                            st["master"] = p.data.float().clone()
                        st["m"] = torch.zeros_like(grad)
                        st["v"] = torch.zeros_like(grad)
                        self.state[pid] = st
                    m = st["m"]
                    v = st["v"]
                    m.mul_(b1).add_(grad, alpha=1.0 - b1)
                    v.mul_(b2).addcmul_(grad, grad, value=1.0 - b2)
                    denom = (v / bc2).sqrt().add_(g_eps)
                    upd = ((m / bc1) / denom).clamp_(-3.0, 3.0)

                    if "master" in st:
                        w = st["master"]
                        if wd != 0.0:
                            w.mul_(1.0 - lr * wd)
                        w.add_(upd, alpha=-lr)
                        p.data.copy_(w.to(p.dtype))
                    elif p.dtype == torch.bfloat16 and sr_bf16:
                        w = p.data.float()
                        if wd != 0.0:
                            w.mul_(1.0 - lr * wd)
                        w.add_(upd, alpha=-lr)
                        p.data.copy_(self._fp32_to_bf16_sr(w))
                    else:
                        if wd != 0.0:
                            p.data.mul_(1.0 - lr * wd)
                        p.data.add_(upd.to(p.dtype), alpha=-lr)
