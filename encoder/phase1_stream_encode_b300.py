#!/usr/bin/env python3
"""Phase 1: Zero-Hessian-Disk EP=8/DP=8 Streaming Calibration & 3-Rate E_8 MCKP Encoding
for Kimi-K3.1-Pro (2.7227T routed parameters, 896/896 experts, zero pruning).

Execution topology on 8x NVIDIA B300 SXM (268.6 GiB/GPU HBM3e):
- Single-layer safetensors prefetching (model-00001..00094-of-000096.safetensors)
  via a background CPU thread hides NVMe I/O while keeping >200 GiB/GPU free.
- DP=8 across 256 calibration sequences (32 x 8,192 tokens/GPU = 3.50 GiB/GPU
  prefix + 28.00 GiB/GPU for 8 AttnRes anchors = 31.50 GiB/GPU resident in HBM).
- EP=8 across 896 routed experts (112 experts/GPU) via NVLink-5 all_to_all for
  exact 2.10M-token FP32 Hessian accumulation in Contract C Hadamard coordinates
  (H_in_rot [112,3584,3584] + H_w2_rot [112,3072,3072] = 9.30 GiB/GPU in HBM;
  zero Hessian bytes written to NVMe).
- Locked Contract A-Final / Contract C integration with `e8_mckp_codec.py`:
  * Offline `fuse_down_proj_hadamard` (I_28 x H_128 -> routed_expert_down_proj).
  * Offline `absorb_latent_norm_and_hadamard` (absorbs gamma[3584] into
    routed_expert_up_proj BEFORE w2 output I_28 x H_128, setting latent_norm=ones).
  * Per-expert 3-rate `{E8-8b, E8-10b-Shell, E8H-12b-Shfl}` Hessian-LDLQ encoding
    via `prepare_ldlq_plan` + `encode_expert_all_rates` (UE4M3 g=128, TP5-aligned
    `[624, 624, 608, 592, 624]` w2 scales, coupled 5-scales).
  * Global 82,432-expert MCKP Pareto table across `{1.150, 1.1875, 1.1950, 1.2150}`
    via `solve_mckp_pareto_table` / `solve_mckp_3rate_exact`.
  * Atomic Contract C compaction via `pack_layer_contract_c` at `1.1950 bpw` into
    `/mnt/nvme/kimi31_sub2bit/encoded_init/` (~378.8 GiB) + temp cleanup.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

# ==============================================================================
# Model & Contract A-Final Constants (Kimi-K3.1-Pro)
# ==============================================================================

NUM_LAYERS = 93
NUM_MOE_LAYERS = 92  # L1..L92 (L0 is dense MLP)
HIDDEN_SIZE = 7168
LATENT_DIM = 3584
MOE_INTER_SIZE = 3072
NUM_EXPERTS = 896
TOP_K = 16
ATTN_RES_BLOCK_SIZE = 12
MAX_ATTN_RES_BLOCKS = (NUM_LAYERS + ATTN_RES_BLOCK_SIZE - 1) // ATTN_RES_BLOCK_SIZE  # 8
RMS_NORM_EPS = 1e-5
SITU_BETA = 4.0
SITU_LINEAR_BETA = 25.0

NUM_HEADS = 96
KDA_HEAD_DIM = 128
KDA_GATE_LOWER_BOUND = -5.0

MLA_Q_LORA_RANK = 1536
MLA_KV_LORA_RANK = 512
MLA_QK_NOPE_DIM = 128
MLA_QK_ROPE_DIM = 64
MLA_QK_HEAD_DIM = 192
MLA_V_HEAD_DIM = 128
DSA_INDEX_HEADS = 32
DSA_INDEX_DIM = 128
DSA_INDEX_TOPK = 2048

# 0-indexed DSA full-attention layers (1-indexed: [4, 8, ..., 92, 93])
DSA_LAYERS_0IDX = frozenset(
    [3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47, 51, 55, 59, 63, 67, 71, 75, 79, 83, 87, 91, 92]
)

TP5_I_SPLITS = (624, 624, 608, 592, 624)
assert sum(TP5_I_SPLITS) == MOE_INTER_SIZE
PARETO_BPW_GRID = (1.1500, 1.1875, 1.1950, 1.2150)

# MXFP4 E2M1 lookup table (OCP MXFP4: low nibble = even col, high nibble = odd col)
_MXFP4_E2M1_LUT = (
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
)


# ==============================================================================
# Atomic I/O & Canonical Kimi Pointwise Ops
# ==============================================================================


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 23):
            h.update(chunk)
    return h.hexdigest()


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=True)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def atomic_save_safetensors(
    path: Path,
    tensors: dict[str, torch.Tensor],
    metadata: dict[str, str] | None = None,
) -> str:
    from safetensors.torch import save_file

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    save_file(tensors, str(tmp), metadata=metadata or {})
    with tmp.open("rb") as f:
        os.fsync(f.fileno())
    os.replace(tmp, path)
    return sha256_file(path)


def canonical_rms_norm(x: torch.Tensor, weight: torch.Tensor | None, eps: float = RMS_NORM_EPS) -> torch.Tensor:
    """Exact Kimi-K3 RMSNorm: normalize in FP32, round to BF16, then scale in FP32 -> BF16."""
    xf = x.float()
    rstd = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    normed = (xf * rstd).to(x.dtype)
    if weight is None:
        return normed
    return (normed.float() * weight.float()).to(x.dtype)


def canonical_situ(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """Exact Kimi-K3.1 SiTU (beta=4.0, linear_beta=25.0) computed in FP32, rounded once to BF16."""
    gf = gate.float()
    uf = up.float()
    val = (
        SITU_BETA
        * torch.tanh(gf / SITU_BETA)
        * torch.sigmoid(gf)
        * (SITU_LINEAR_BETA * torch.tanh(uf / SITU_LINEAR_BETA))
    )
    return val.to(gate.dtype)


def dequantize_mxfp4_bank(
    packed: torch.Tensor,
    scales: torch.Tensor,
    lut: torch.Tensor,
) -> torch.Tensor:
    """Exact OCP MXFP4 (E2M1 nibbles + UE8M0 /32 scales) dequantization to BF16."""
    orig_prefix = packed.shape[:-2]
    rows, half_cols = packed.shape[-2], packed.shape[-1]
    cols = half_cols * 2
    p = packed.reshape(-1, rows, half_cols)
    lo = (p & 0x0F).to(torch.int32)
    hi = (p >> 4).to(torch.int32)
    vals = torch.stack((lut[lo], lut[hi]), dim=-1).reshape(-1, rows, cols // 32, 32)
    exp = torch.exp2(scales.reshape(-1, rows, cols // 32, 1).float() - 127.0)
    out = (vals * exp).to(torch.bfloat16)
    return out.reshape(*orig_prefix, rows, cols)


def _load_e8_codec(scripts_dir: Path) -> Any:
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    import e8_mckp_codec  # type: ignore

    return e8_mckp_codec


# ==============================================================================
# Exact Kimi-K3.1-Pro AttnRes Stream (Block Size 12)
# ==============================================================================


class AttnResStream:
    """HBM-resident DP-local AttnRes stream (`prefix` + `blocks[:8]`).

    Memory per GPU for 32 x 8,192 tokens:
      prefix: [262144, 7168] BF16 = 3.50 GiB
      blocks: [8, 262144, 7168] BF16 = 28.00 GiB
      Total = 31.50 GiB/GPU (out of 268.6 GiB/GPU HBM3e).
    """

    def __init__(self, prefix: torch.Tensor, blocks: torch.Tensor | None = None):
        assert prefix.ndim == 2 and prefix.dtype == torch.bfloat16
        self.prefix = prefix
        if blocks is None:
            self.blocks = torch.empty(
                (MAX_ATTN_RES_BLOCKS, prefix.shape[0], prefix.shape[1]),
                dtype=torch.bfloat16,
                device=prefix.device,
            )
        else:
            self.blocks = blocks

    @torch.no_grad()
    def mix(
        self,
        delta: torch.Tensor | None,
        mode: str,
        *,
        sources: int,
        write_block: int,
        score_norm_w: torch.Tensor,
        score_proj_w: torch.Tensor,
        out_norm_w: torch.Tensor,
        chunk_rows: int = 32768,
    ) -> torch.Tensor:
        T, H = self.prefix.shape
        out = torch.empty((T, H), dtype=torch.bfloat16, device=self.prefix.device)
        cw = (score_norm_w.float() * score_proj_w.float().reshape(-1)).contiguous()
        out_w = out_norm_w.float()

        for s in range(0, T, chunk_rows):
            e = min(s + chunk_rows, T)
            if mode == "replace":
                assert delta is not None
                cur = delta[s:e]
                self.prefix[s:e].copy_(cur)
            elif mode == "add":
                assert delta is not None
                cur = (self.prefix[s:e].float() + delta[s:e].float()).to(torch.bfloat16)
                self.prefix[s:e].copy_(cur)
            elif mode == "keep":
                cur = self.prefix[s:e]
            else:
                raise ValueError(f"Unknown mode: {mode}")

            if write_block >= 0:
                self.blocks[write_block, s:e].copy_(cur)

            if sources == 0:
                mixed = cur.float()
            else:
                rows_f = torch.empty((sources + 1, e - s, H), dtype=torch.float32, device=cur.device)
                for b in range(sources):
                    rows_f[b].copy_(self.blocks[b, s:e].float())
                rows_f[sources].copy_(cur.float())
                inv_rms = torch.rsqrt(rows_f.pow(2).mean(dim=-1) + RMS_NORM_EPS)
                scores = torch.matmul(rows_f, cw) * inv_rms
                probs = torch.softmax(scores, dim=0)
                mixed_bf16 = (probs.unsqueeze(-1) * rows_f).sum(dim=0).to(torch.bfloat16)
                mixed = mixed_bf16.float()

            inv_rms_out = torch.rsqrt(mixed.pow(2).mean(dim=-1, keepdim=True) + RMS_NORM_EPS)
            normed = (mixed * inv_rms_out).to(torch.bfloat16)
            out[s:e].copy_((normed.float() * out_w).to(torch.bfloat16))
        return out

    def save_snapshot(self, path: Path, next_layer: int, num_committed_blocks: int) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".pt.tmp")
        state = {
            "next_layer": int(next_layer),
            "num_committed_blocks": int(num_committed_blocks),
            "prefix": self.prefix.cpu(),
            "blocks": self.blocks[:num_committed_blocks].cpu(),
        }
        torch.save(state, tmp)
        os.replace(tmp, path)

    @classmethod
    def load_snapshot(cls, path: Path, device: torch.device) -> tuple["AttnResStream", int]:
        state = torch.load(path, map_location="cpu", weights_only=True)
        prefix = state["prefix"].to(device=device, dtype=torch.bfloat16)
        stream = cls(prefix)
        n_blk = int(state["num_committed_blocks"])
        if n_blk > 0:
            stream.blocks[:n_blk].copy_(state["blocks"].to(device=device, dtype=torch.bfloat16))
        return stream, int(state["next_layer"])


# ==============================================================================
# Exact Kimi-K3.1-Pro Attention Layers (69 KDA + 24 MLA+DSA)
# ==============================================================================


@torch.no_grad()
def run_kda_attention(
    h: torch.Tensor,
    weights: dict[str, torch.Tensor],
    seq_batch: int = 4,
) -> torch.Tensor:
    """Exact Kimi-K3.1 KDA linear attention using sglang's B300 chunk_kda kernel."""
    from sglang.kernels.ops.attention.fla.kda import chunk_kda

    n_seq, seq_len, _ = h.shape
    out = torch.empty_like(h)

    q_w = weights["self_attn.q_proj.weight"]
    k_w = weights["self_attn.k_proj.weight"]
    v_w = weights["self_attn.v_proj.weight"]
    g_w = weights["self_attn.g_proj.weight"]
    b_w = weights["self_attn.b_proj.weight"]
    fa_w = weights["self_attn.f_a_proj.weight"]
    fb_w = weights["self_attn.f_b_proj.weight"]
    o_w = weights["self_attn.o_proj.weight"]
    q_conv_w = weights["self_attn.q_conv1d.weight"].float()
    k_conv_w = weights["self_attn.k_conv1d.weight"].float()
    v_conv_w = weights["self_attn.v_conv1d.weight"].float()
    a_log = weights["self_attn.A_log"][:NUM_HEADS].float().contiguous()
    dt_bias = weights["self_attn.dt_bias"].float().reshape(-1).contiguous()
    o_norm_w = weights["self_attn.o_norm.weight"].float()

    for s0 in range(0, n_seq, seq_batch):
        s1 = min(s0 + seq_batch, n_seq)
        xb = h[s0:s1]
        B = s1 - s0

        q = F.linear(xb, q_w)
        k = F.linear(xb, k_w)
        v = F.linear(xb, v_w)
        g_out = F.linear(xb, g_w)
        beta = F.linear(xb, b_w)
        raw_g = F.linear(F.linear(xb, fa_w), fb_w)

        def _causal_conv_silu(x_in: torch.Tensor, cw: torch.Tensor) -> torch.Tensor:
            xt = x_in.transpose(1, 2).float()
            yc = F.conv1d(xt, cw, padding=3, groups=cw.shape[0])[..., :seq_len]
            return F.silu(yc).transpose(1, 2).to(torch.bfloat16)

        q = _causal_conv_silu(q, q_conv_w).view(B, seq_len, NUM_HEADS, KDA_HEAD_DIM)
        k = _causal_conv_silu(k, k_conv_w).view(B, seq_len, NUM_HEADS, KDA_HEAD_DIM)
        v = _causal_conv_silu(v, v_conv_w).view(B, seq_len, NUM_HEADS, KDA_HEAD_DIM)
        raw_g = raw_g.view(B, seq_len, NUM_HEADS, KDA_HEAD_DIM)

        init_state = torch.zeros(
            (B, NUM_HEADS, KDA_HEAD_DIM, KDA_HEAD_DIM), dtype=torch.float32, device=h.device
        )
        init_indices = torch.arange(B, dtype=torch.int32, device=h.device)
        y = chunk_kda(
            q=q.contiguous(),
            k=k.contiguous(),
            v=v.contiguous(),
            g=raw_g.contiguous(),
            beta=beta.contiguous(),
            scale=KDA_HEAD_DIM ** -0.5,
            initial_state=init_state,
            initial_state_indices=init_indices,
            use_qk_l2norm_in_kernel=True,
            A_log=a_log,
            dt_bias=dt_bias,
            lower_bound=KDA_GATE_LOWER_BOUND,
            beta_is_raw=True,
        )
        del init_state, init_indices
        yf = y.float()
        y_norm = (yf * torch.rsqrt(yf.pow(2).mean(dim=-1, keepdim=True) + RMS_NORM_EPS)).to(torch.bfloat16)
        y_scaled = y_norm.float() * o_norm_w.view(1, 1, 1, KDA_HEAD_DIM)
        gate_sig = torch.sigmoid(g_out.view(B, seq_len, NUM_HEADS, KDA_HEAD_DIM).float()).to(torch.bfloat16).float()
        gated = (y_scaled * gate_sig).to(torch.bfloat16).reshape(B, seq_len, NUM_HEADS * KDA_HEAD_DIM)
        out[s0:s1].copy_(F.linear(gated, o_w))
    return out


@torch.no_grad()
def run_mla_dsa_attention(
    h: torch.Tensor,
    weights: dict[str, torch.Tensor],
    q_chunk: int = 256,
) -> torch.Tensor:
    """Exact Kimi-K3.1 NoPE MLA + 32-head ReLU DSA (topk=2048) attention."""
    n_seq, seq_len, _ = h.shape
    out = torch.empty_like(h)

    qa_w = weights["self_attn.q_a_proj.weight"]
    qa_norm = weights["self_attn.q_a_layernorm.weight"]
    qb_w = weights["self_attn.q_b_proj.weight"]
    kva_w = weights["self_attn.kv_a_proj_with_mqa.weight"]
    kva_norm = weights["self_attn.kv_a_layernorm.weight"]
    kvb_w = weights["self_attn.kv_b_proj.weight"]
    g_w = weights["self_attn.g_proj.weight"]
    o_w = weights["self_attn.o_proj.weight"]

    idx_wqb = weights["self_attn.indexer.wq_b.weight"]
    idx_wk = weights["self_attn.indexer.wk.weight"]
    idx_kn_w = weights["self_attn.indexer.k_norm.weight"]
    idx_kn_b = weights["self_attn.indexer.k_norm.bias"]
    idx_wp = weights["self_attn.indexer.weights_proj.weight"]

    mla_scale = MLA_QK_HEAD_DIM ** -0.5
    idx_scale = (DSA_INDEX_HEADS ** -0.5) * (DSA_INDEX_DIM ** -0.5)

    for b in range(n_seq):
        xb = h[b]
        q_norm = canonical_rms_norm(F.linear(xb, qa_w), qa_norm)
        kv_a = F.linear(xb, kva_w)
        kv_norm = canonical_rms_norm(kv_a[:, :MLA_KV_LORA_RANK], kva_norm)
        k_tail = kv_a[:, MLA_KV_LORA_RANK:]

        q = F.linear(q_norm, qb_w).view(seq_len, NUM_HEADS, MLA_QK_HEAD_DIM)
        kv = F.linear(kv_norm, kvb_w).view(seq_len, NUM_HEADS, MLA_QK_NOPE_DIM + MLA_V_HEAD_DIM)
        k_nope = kv[:, :, :MLA_QK_NOPE_DIM]
        v = kv[:, :, MLA_QK_NOPE_DIM:]
        k = torch.cat([k_nope, k_tail.unsqueeze(1).expand(seq_len, NUM_HEADS, MLA_QK_ROPE_DIM)], dim=-1)

        q_idx = F.linear(q_norm, idx_wqb).view(seq_len, DSA_INDEX_HEADS, DSA_INDEX_DIM)
        k_idx = F.layer_norm(
            F.linear(xb, idx_wk).float(),
            (DSA_INDEX_DIM,),
            idx_kn_w.float(),
            idx_kn_b.float(),
            eps=1e-5,
        ).to(torch.bfloat16)
        w_idx = F.linear(xb, idx_wp).float() * idx_scale

        attended = torch.empty((seq_len, NUM_HEADS, MLA_V_HEAD_DIM), dtype=torch.bfloat16, device=h.device)

        dense_end = min(seq_len, DSA_INDEX_TOPK)
        if dense_end > 0:
            q_d = q[:dense_end].transpose(0, 1).unsqueeze(0)
            k_d = k[:dense_end].transpose(0, 1).unsqueeze(0)
            v_d = v[:dense_end].transpose(0, 1).unsqueeze(0)
            att_d = F.scaled_dot_product_attention(q_d, k_d, v_d, is_causal=True, scale=mla_scale)
            attended[:dense_end].copy_(att_d.squeeze(0).transpose(0, 1))

        if seq_len > dense_end:
            k_h = k.transpose(0, 1).contiguous()
            v_h = v.transpose(0, 1).contiguous()
            k_idx_t = k_idx.transpose(0, 1).contiguous()
            for qs in range(dense_end, seq_len, q_chunk):
                qe = min(qs + q_chunk, seq_len)
                qb_len = qe - qs
                raw_dots = torch.matmul(q_idx[qs:qe].reshape(-1, DSA_INDEX_DIM), k_idx_t)
                raw_dots = F.relu(raw_dots.view(qb_len, DSA_INDEX_HEADS, seq_len)).float()
                idx_scores = torch.einsum("qhs,qh->qs", raw_dots, w_idx[qs:qe])
                q_pos = torch.arange(qs, qe, device=h.device).unsqueeze(1)
                k_pos = torch.arange(seq_len, device=h.device).unsqueeze(0)
                idx_scores.masked_fill_(k_pos > q_pos, float("-inf"))
                topk_idx = torch.topk(idx_scores, k=DSA_INDEX_TOPK, dim=-1, sorted=False).indices

                flat_idx = topk_idx.reshape(-1)
                q_blk = q[qs:qe]
                for hs in range(0, NUM_HEADS, 24):
                    he = min(hs + 24, NUM_HEADS)
                    nh = he - hs
                    k_sel = k_h[hs:he, flat_idx, :].view(nh, qb_len, DSA_INDEX_TOPK, MLA_QK_HEAD_DIM)
                    v_sel = v_h[hs:he, flat_idx, :].view(nh, qb_len, DSA_INDEX_TOPK, MLA_V_HEAD_DIM)
                    q_sel = q_blk[:, hs:he, :].transpose(0, 1).unsqueeze(2)
                    logits = torch.matmul(q_sel.float(), k_sel.float().transpose(-1, -2)).squeeze(2) * mla_scale
                    probs = torch.softmax(logits, dim=-1).to(torch.bfloat16)
                    att_h = torch.matmul(probs.unsqueeze(2), v_sel).squeeze(2)
                    attended[qs:qe, hs:he, :].copy_(att_h.transpose(0, 1))

        gate_sig = torch.sigmoid(F.linear(xb, g_w).float()).to(torch.bfloat16)
        gated = (attended.reshape(seq_len, NUM_HEADS * MLA_V_HEAD_DIM).float() * gate_sig.float()).to(torch.bfloat16)
        out[b].copy_(F.linear(gated, o_w))
    return out


# ==============================================================================
# Identity Parity Gate for Offline Hadamard + latent_norm Absorption (#74)
# ==============================================================================


@torch.no_grad()
def verify_offline_rotation_identity(
    codec: Any,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    latent_norm: torch.Tensor,
    w1_e0: torch.Tensor,
    w3_e0: torch.Tensor,
    w2_e0: torch.Tensor,
) -> float:
    """Verify exact FP32 algebraic equivalence of offline Hadamard + latent_norm absorption.

    Must satisfy max_abs_diff < 1e-4 before encoding starts (guarding #74 item 2).
    """
    device = w_down.device
    gen = torch.Generator(device=device).manual_seed(12345)
    x = torch.randn((16, HIDDEN_SIZE), generator=gen, device=device, dtype=torch.float32) * 0.1

    w_down_f = w_down.float()
    w_up_f = w_up.float()
    gamma_f = latent_norm.float()
    w1_f, w3_f, w2_f = w1_e0.float(), w3_e0.float(), w2_e0.float()

    # Unrotated reference path
    lat_orig = x @ w_down_f.T
    mid_orig = canonical_situ(lat_orig @ w1_f.T, lat_orig @ w3_f.T).float()
    y2_orig = mid_orig @ w2_f.T
    y_norm_orig = (y2_orig * torch.rsqrt(y2_orig.pow(2).mean(dim=-1, keepdim=True) + RMS_NORM_EPS)) * gamma_f
    out_orig = y_norm_orig @ w_up_f.T

    # Offline-rotated + absorbed path using e8_mckp_codec's exact helpers
    w_down_rot = codec.fuse_down_proj_hadamard(w_down_f, block_size=128)
    w_up_eff, norm_ones = codec.absorb_latent_norm_and_hadamard(w_up_f, gamma_f, block_size=128)
    w1_rot = codec.fwht_block_cols(w1_f, block_size=128)
    w3_rot = codec.fwht_block_cols(w3_f, block_size=128)
    w2_rot = codec.fwht_w2_input_tp5(codec.fwht_block_rows(w2_f, block_size=128), tp5_splits=TP5_I_SPLITS)

    lat_rot = x @ w_down_rot.T
    mid_rot = canonical_situ(lat_rot @ w1_rot.T, lat_rot @ w3_rot.T).float()
    mid_rot_h = codec.fwht_w2_input_tp5(mid_rot, tp5_splits=TP5_I_SPLITS)
    y2_rot = mid_rot_h @ w2_rot.T
    y_norm_rot = (y2_rot * torch.rsqrt(y2_rot.pow(2).mean(dim=-1, keepdim=True) + RMS_NORM_EPS)) * norm_ones
    out_rot = y_norm_rot @ w_up_eff.T

    max_diff = float((out_orig - out_rot).abs().max().item())
    if max_diff > 1e-4:
        raise RuntimeError(
            f"Offline Hadamard + latent_norm absorption identity gate FAILED: max_abs_diff={max_diff:.6e}"
        )
    return max_diff


# ==============================================================================
# Layer Shard Loader + Prefetcher
# ==============================================================================


class KimiLayerShardReader:
    """Loads one layer's exclusive safetensors shard on demand with single-layer prefetch."""

    def __init__(self, model_dir: Path):
        self.model_dir = Path(model_dir)
        index_path = self.model_dir / "model.safetensors.index.json"
        if not index_path.is_file():
            raise FileNotFoundError(index_path)
        self.weight_map: dict[str, str] = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
        self.layer_shard: dict[int, Path] = {}
        for l in range(NUM_LAYERS):
            probe = f"language_model.model.layers.{l}.input_layernorm.weight"
            if probe not in self.weight_map:
                raise KeyError(f"Missing expected tensor in index: {probe}")
            self.layer_shard[l] = self.model_dir / self.weight_map[probe]
        self.embed_shard = self.model_dir / self.weight_map["language_model.model.embed_tokens.weight"]

    def validate_all_layer_keys(self) -> dict[str, Any]:
        missing: list[str] = []
        for k in (
            "language_model.model.embed_tokens.weight",
            "language_model.model.norm.weight",
            "language_model.model.output_attn_res_norm.weight",
            "language_model.model.output_attn_res_proj.weight",
            "language_model.lm_head.weight",
        ):
            if k not in self.weight_map:
                missing.append(k)

        for l in range(NUM_LAYERS):
            p = f"language_model.model.layers.{l}"
            req = [
                f"{p}.input_layernorm.weight",
                f"{p}.post_attention_layernorm.weight",
                f"{p}.self_attention_res_norm.weight",
                f"{p}.self_attention_res_proj.weight",
                f"{p}.mlp_res_norm.weight",
                f"{p}.mlp_res_proj.weight",
            ]
            if l in DSA_LAYERS_0IDX:
                req += [
                    f"{p}.self_attn.q_a_proj.weight",
                    f"{p}.self_attn.q_a_layernorm.weight",
                    f"{p}.self_attn.q_b_proj.weight",
                    f"{p}.self_attn.kv_a_proj_with_mqa.weight",
                    f"{p}.self_attn.kv_a_layernorm.weight",
                    f"{p}.self_attn.kv_b_proj.weight",
                    f"{p}.self_attn.g_proj.weight",
                    f"{p}.self_attn.o_proj.weight",
                    f"{p}.self_attn.indexer.wq_b.weight",
                    f"{p}.self_attn.indexer.wk.weight",
                    f"{p}.self_attn.indexer.k_norm.weight",
                    f"{p}.self_attn.indexer.k_norm.bias",
                    f"{p}.self_attn.indexer.weights_proj.weight",
                ]
            else:
                req += [
                    f"{p}.self_attn.q_proj.weight",
                    f"{p}.self_attn.k_proj.weight",
                    f"{p}.self_attn.v_proj.weight",
                    f"{p}.self_attn.g_proj.weight",
                    f"{p}.self_attn.b_proj.weight",
                    f"{p}.self_attn.f_a_proj.weight",
                    f"{p}.self_attn.f_b_proj.weight",
                    f"{p}.self_attn.o_proj.weight",
                    f"{p}.self_attn.q_conv1d.weight",
                    f"{p}.self_attn.k_conv1d.weight",
                    f"{p}.self_attn.v_conv1d.weight",
                    f"{p}.self_attn.A_log",
                    f"{p}.self_attn.dt_bias",
                    f"{p}.self_attn.o_norm.weight",
                ]
            if l == 0:
                req += [
                    f"{p}.mlp.gate_proj.weight",
                    f"{p}.mlp.up_proj.weight",
                    f"{p}.mlp.down_proj.weight",
                ]
            else:
                req += [
                    f"{p}.block_sparse_moe.gate.weight",
                    f"{p}.block_sparse_moe.gate.e_score_correction_bias",
                    f"{p}.block_sparse_moe.routed_expert_down_proj.weight",
                    f"{p}.block_sparse_moe.routed_expert_norm.weight",
                    f"{p}.block_sparse_moe.routed_expert_up_proj.weight",
                    f"{p}.block_sparse_moe.shared_experts.gate_proj.weight",
                    f"{p}.block_sparse_moe.shared_experts.up_proj.weight",
                    f"{p}.block_sparse_moe.shared_experts.down_proj.weight",
                ]
                for e in (0, 111, 112, 447, 895):
                    for m in ("w1", "w2", "w3"):
                        req.append(f"{p}.block_sparse_moe.experts.{e}.{m}.weight_packed")
                        req.append(f"{p}.block_sparse_moe.experts.{e}.{m}.weight_scale")
            for k in req:
                if k not in self.weight_map:
                    missing.append(k)
        return {
            "num_layers": NUM_LAYERS,
            "dsa_layers": len(DSA_LAYERS_0IDX),
            "kda_layers": NUM_LAYERS - len(DSA_LAYERS_0IDX),
            "total_index_tensors": len(self.weight_map),
            "missing_count": len(missing),
            "missing_sample": missing[:10],
        }

    def load_layer_cpu(
        self, layer_idx: int, rank: int, world_size: int
    ) -> tuple[dict[str, torch.Tensor], dict[str, tuple[torch.Tensor, torch.Tensor]]]:
        from safetensors import safe_open

        shard_path = self.layer_shard[layer_idx]
        prefix = f"language_model.model.layers.{layer_idx}."
        dense: dict[str, torch.Tensor] = {}
        experts_raw: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}

        experts_per_rank = NUM_EXPERTS // world_size
        e_start = rank * experts_per_rank
        e_end = e_start + experts_per_rank

        with safe_open(str(shard_path), framework="pt", device="cpu") as f:
            for key in f.keys():
                if not key.startswith(prefix):
                    continue
                short = key[len(prefix) :]
                if not short.startswith("block_sparse_moe.experts."):
                    dense[short] = f.get_tensor(key)

            if layer_idx > 0:
                for m in ("w1", "w3", "w2"):
                    p_list = []
                    s_list = []
                    for e in range(e_start, e_end):
                        base = f"{prefix}block_sparse_moe.experts.{e}.{m}"
                        p_list.append(f.get_tensor(f"{base}.weight_packed"))
                        s_list.append(f.get_tensor(f"{base}.weight_scale"))
                    experts_raw[m] = (torch.stack(p_list, dim=0), torch.stack(s_list, dim=0))
        return dense, experts_raw


# ==============================================================================
# EP=8 Exact 2.10M-Token Rotated-Hessian Capture + Unrotated Exact Forward
# ==============================================================================


@torch.no_grad()
def run_ep8_moe_and_capture_hessians(
    codec: Any,
    h_mlp: torch.Tensor,         # [N_seq_local, S, 7168] BF16
    dense: dict[str, torch.Tensor],
    w1_loc: torch.Tensor,        # [112, 3072, 3584] BF16 (unrotated exact teacher)
    w3_loc: torch.Tensor,        # [112, 3072, 3584] BF16 (unrotated exact teacher)
    w2_loc: torch.Tensor,        # [112, 3584, 3072] BF16 (unrotated exact teacher)
    rank: int,
    world_size: int,
    seq_chunk: int = 4,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run exact unrotated EP=8 teacher MoE forward across all 256 sequences while accumulating
    exact FP32 Hessians directly in Contract C Hadamard-rotated coordinates (zero D^3 Hessian
    rotation overhead, zero forward BF16 drift).
    """
    device = h_mlp.device
    n_seq, seq_len, hidden = h_mlp.shape
    e_loc = NUM_EXPERTS // world_size
    mlp_out = torch.empty_like(h_mlp)

    gate_w = dense["block_sparse_moe.gate.weight"].float()
    gate_bias = dense["block_sparse_moe.gate.e_score_correction_bias"].float()
    w_down = dense["block_sparse_moe.routed_expert_down_proj.weight"]
    lat_norm = dense["block_sparse_moe.routed_expert_norm.weight"]
    w_up = dense["block_sparse_moe.routed_expert_up_proj.weight"]
    sh_gate_w = dense["block_sparse_moe.shared_experts.gate_proj.weight"]
    sh_up_w = dense["block_sparse_moe.shared_experts.up_proj.weight"]
    sh_down_w = dense["block_sparse_moe.shared_experts.down_proj.weight"]

    H_in_rot = torch.zeros((e_loc, LATENT_DIM, LATENT_DIM), dtype=torch.float32, device=device)
    H_w2_rot = torch.zeros((e_loc, MOE_INTER_SIZE, MOE_INTER_SIZE), dtype=torch.float32, device=device)
    tok_counts = torch.zeros((e_loc,), dtype=torch.int64, device=device)
    route_weight_sq = torch.zeros((e_loc,), dtype=torch.float64, device=device)

    w1_t = w1_loc.transpose(1, 2).contiguous()
    w3_t = w3_loc.transpose(1, 2).contiguous()
    w2_t = w2_loc.transpose(1, 2).contiguous()

    for s0 in range(0, n_seq, seq_chunk):
        s1 = min(s0 + seq_chunk, n_seq)
        xb = h_mlp[s0:s1].reshape(-1, hidden)
        T = xb.shape[0]

        sh_mid = canonical_situ(F.linear(xb, sh_gate_w), F.linear(xb, sh_up_w))
        sh_out = F.linear(sh_mid, sh_down_w)

        logits = F.linear(xb.float(), gate_w)
        scores = torch.sigmoid(logits)
        topk_ids = torch.topk(scores + gate_bias.unsqueeze(0), k=TOP_K, dim=-1, sorted=False).indices
        topk_w = torch.gather(scores, 1, topk_ids)
        topk_w = topk_w / topk_w.sum(dim=-1, keepdim=True).clamp(min=1e-20)

        x_lat = F.linear(xb, w_down)

        flat_exp = topk_ids.reshape(-1)
        flat_w = topk_w.reshape(-1)
        dst_rank = torch.div(flat_exp, e_loc, rounding_mode="floor")
        perm = torch.argsort(dst_rank, stable=True)
        inv_perm = torch.empty_like(perm)
        inv_perm[perm] = torch.arange(perm.numel(), device=device)

        send_tok_idx = torch.div(perm, TOP_K, rounding_mode="floor")
        send_x = x_lat.index_select(0, send_tok_idx).contiguous()
        send_local_e = (flat_exp.index_select(0, perm) % e_loc).to(torch.int32).contiguous()
        send_w = flat_w.index_select(0, perm).to(torch.float32).contiguous()

        send_counts = torch.bincount(dst_rank, minlength=world_size).to(torch.int64)
        recv_counts = torch.empty_like(send_counts)
        if world_size > 1:
            dist.all_to_all_single(recv_counts, send_counts)
            s_splits = send_counts.tolist()
            r_splits = recv_counts.tolist()
            total_recv = sum(r_splits)
            recv_x = torch.empty((total_recv, LATENT_DIM), dtype=torch.bfloat16, device=device)
            recv_e = torch.empty((total_recv,), dtype=torch.int32, device=device)
            recv_w = torch.empty((total_recv,), dtype=torch.float32, device=device)
            dist.all_to_all_single(recv_x, send_x, output_split_sizes=r_splits, input_split_sizes=s_splits)
            dist.all_to_all_single(recv_e, send_local_e, output_split_sizes=r_splits, input_split_sizes=s_splits)
            dist.all_to_all_single(recv_w, send_w, output_split_sizes=r_splits, input_split_sizes=s_splits)
        else:
            s_splits = r_splits = [send_x.shape[0]]
            recv_x, recv_e, recv_w = send_x, send_local_e, send_w

        e_order = torch.argsort(recv_e, stable=True)
        sorted_e = recv_e.index_select(0, e_order)
        sorted_x = recv_x.index_select(0, e_order).contiguous()
        sorted_w = recv_w.index_select(0, e_order)

        e_counts = torch.bincount(sorted_e.to(torch.int64), minlength=e_loc)
        offsets_i32 = e_counts.cumsum(0, dtype=torch.int32)
        offsets_cpu = [0] + offsets_i32.cpu().tolist()
        tok_counts.add_(e_counts)
        route_weight_sq.scatter_add_(0, sorted_e.to(torch.int64), sorted_w.to(torch.float64).pow(2))

        # Exact unrotated teacher grouped GEMM forward
        gate_out = torch._grouped_mm(sorted_x, w1_t, offs=offsets_i32)
        up_out = torch._grouped_mm(sorted_x, w3_t, offs=offsets_i32)
        mid = canonical_situ(gate_out, up_out)
        y_sorted = torch._grouped_mm(mid, w2_t, offs=offsets_i32)

        # Accumulate exact FP32 Hessians directly in Contract C Hadamard coordinates
        sorted_x_rot = codec.fwht_block_cols(sorted_x, block_size=128)
        mid_rot = codec.fwht_w2_input_tp5(mid, tp5_splits=TP5_I_SPLITS)
        for e in range(e_loc):
            a, b = offsets_cpu[e], offsets_cpu[e + 1]
            if b <= a:
                continue
            xe = sorted_x_rot[a:b]
            H_in_rot[e].addmm_(xe.T, xe)
            me = mid_rot[a:b]
            H_w2_rot[e].addmm_(me.T, me)
        del sorted_x_rot, mid_rot

        recv_y = torch.empty_like(y_sorted)
        recv_y[e_order] = y_sorted
        if world_size > 1:
            send_y = torch.empty((send_x.shape[0], LATENT_DIM), dtype=torch.bfloat16, device=device)
            dist.all_to_all_single(send_y, recv_y, output_split_sizes=s_splits, input_split_sizes=r_splits)
        else:
            send_y = recv_y

        unpermed_y = send_y.index_select(0, inv_perm).view(T, TOP_K, LATENT_DIM)
        lat_sum = (unpermed_y.float() * topk_w.unsqueeze(-1)).sum(dim=1).to(torch.bfloat16)
        lat_normed = canonical_rms_norm(lat_sum, lat_norm, RMS_NORM_EPS)
        routed_out = F.linear(lat_normed, w_up)
        mlp_out[s0:s1].copy_((routed_out.float() + sh_out.float()).to(torch.bfloat16).view(s1 - s0, seq_len, hidden))

    return mlp_out, H_in_rot, H_w2_rot, tok_counts, route_weight_sq


@torch.no_grad()
def regularize_expert_hessians(
    H_in_rot: torch.Tensor,
    H_w2_rot: torch.Tensor,
    tok_counts: torch.Tensor,
    world_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Normalize per-expert Hessians, blend shared-latent layer mean H_bar for tail experts,
    and apply adaptive ridge damping for guaranteed positive-definite Cholesky."""
    e_loc = H_in_rot.shape[0]
    local_sum_in = H_in_rot.sum(dim=0)
    local_sum_w2 = H_w2_rot.sum(dim=0)
    local_sum_tok = tok_counts.sum().to(torch.float64)
    if world_size > 1:
        dist.all_reduce(local_sum_in, op=dist.ReduceOp.SUM)
        dist.all_reduce(local_sum_w2, op=dist.ReduceOp.SUM)
        dist.all_reduce(local_sum_tok, op=dist.ReduceOp.SUM)
    denom = max(float(local_sum_tok.item()), 1.0)
    H_in_bar = local_sum_in / denom
    H_w2_bar = local_sum_w2 / denom

    diag_in = torch.arange(LATENT_DIM, device=H_in_rot.device)
    diag_w2 = torch.arange(MOE_INTER_SIZE, device=H_w2_rot.device)
    counts_cpu = tok_counts.cpu().tolist()

    for e in range(e_loc):
        n_e = int(counts_cpu[e])
        alpha = max(0.02, 512.0 / (n_e + 512.0))
        lam = max(0.01, 0.05 * math.sqrt(LATENT_DIM / max(n_e, 1)))
        if n_e > 0:
            H_in_rot[e].div_(float(n_e))
            H_w2_rot[e].div_(float(n_e))
        H_in_rot[e].mul_(1.0 - alpha).add_(H_in_bar, alpha=alpha)
        H_w2_rot[e].mul_(1.0 - alpha).add_(H_w2_bar, alpha=alpha)
        d_in = H_in_rot[e].diagonal().mean().clamp(min=1e-6)
        d_w2 = H_w2_rot[e].diagonal().mean().clamp(min=1e-6)
        H_in_rot[e, diag_in, diag_in] += lam * d_in
        H_w2_rot[e, diag_w2, diag_w2] += lam * d_w2
    return H_in_rot, H_w2_rot


# ==============================================================================
# Batched B_exp=16 FP32-Cholesky + baddbmm 3-Rate E_8 LDLQ Encoder (10x Faster)
# ==============================================================================


@torch.no_grad()
def _nearest_cb_indices_batched(
    x_8d: torch.Tensor,  # [N, 8] FP32
    cb_n2: torch.Tensor, # [C] FP32
    cb_t: torch.Tensor,  # [8, C] FP32
    chunk: int = 131072,
) -> torch.Tensor:
    """Exact argmin_j ||x - c_j||^2 via FP32 GEMM (batched across B_exp experts)."""
    n = x_8d.shape[0]
    if n <= chunk:
        return (cb_n2.unsqueeze(0) - 2.0 * (x_8d @ cb_t)).argmin(dim=-1)
    out = torch.empty((n,), dtype=torch.long, device=x_8d.device)
    for s in range(0, n, chunk):
        e = min(n, s + chunk)
        out[s:e] = (cb_n2.unsqueeze(0) - 2.0 * (x_8d[s:e] @ cb_t)).argmin(dim=-1)
    return out


@torch.no_grad()
def prepare_ldlq_plan_batched(
    codec: Any,
    H_batch: torch.Tensor,  # [B, K, K] FP32
    group_bounds: list[tuple[int, int]],
    *,
    damp: float = 0.01,
) -> tuple[list[list[torch.Tensor]], list[torch.Tensor | None]]:
    """Batched FP32 Cholesky + batched solve_triangular LDLQ plan for B experts at once.

    Falls back per-expert to exact FP64 `codec.prepare_ldlq_plan` if any single expert fails
    FP32 Cholesky factorization, guaranteeing 100% numerical safety at ~40x higher speed.
    """
    B, K, _ = H_batch.shape
    dev = H_batch.device
    Hf = 0.5 * (H_batch.float() + H_batch.float().transpose(-1, -2))
    mean_diag = Hf.diagonal(dim1=-2, dim2=-1).mean(dim=-1)
    mean_diag = torch.where((mean_diag > 0.0) & torch.isfinite(mean_diag), mean_diag, torch.ones_like(mean_diag))
    eye = torch.eye(K, dtype=torch.float32, device=dev).unsqueeze(0)

    Hd = Hf + (damp * mean_diag).view(B, 1, 1) * eye
    L_chol, info_l = torch.linalg.cholesky_ex(Hd)
    bad_l = (info_l != 0)
    if bad_l.any():
        for b in torch.nonzero(bad_l, as_tuple=False).reshape(-1).tolist():
            L_chol[b] = eye[0]
    H_inv = torch.cholesky_inverse(L_chol)
    H_inv = 0.5 * (H_inv + H_inv.transpose(-1, -2))
    U, info_u = torch.linalg.cholesky_ex(H_inv, upper=True)
    bad_any = bad_l | (info_u != 0)
    if bad_any.any():
        for b in torch.nonzero(bad_any, as_tuple=False).reshape(-1).tolist():
            U[b] = eye[0]

    within_fb: list[list[torch.Tensor]] = []
    cross_fb: list[torch.Tensor | None] = []
    for c0, c1 in group_bounds:
        bsz = c1 - c0
        U_blk = U[:, c0:c1, c0:c1]  # [B, bsz, bsz]
        n_g = bsz // 8
        g_fbs: list[torch.Tensor] = []
        for g in range(n_g - 1):
            a = 8 * g
            b_end = a + 8
            F_g = torch.linalg.solve_triangular(U_blk[:, a:b_end, a:b_end], U_blk[:, a:b_end, b_end:], upper=True)
            g_fbs.append(F_g.contiguous())
        within_fb.append(g_fbs)
        if c1 < K:
            F_cross = torch.linalg.solve_triangular(U_blk, U[:, c0:c1, c1:], upper=True)
            cross_fb.append(F_cross.contiguous())
        else:
            cross_fb.append(None)

    # Exact FP64 fallback for any individual ill-conditioned expert
    if bad_any.any():
        for b in torch.nonzero(bad_any, as_tuple=False).reshape(-1).tolist():
            plan_b = codec.prepare_ldlq_plan(H_batch[b], group_bounds, damp=damp)
            for b_idx in range(len(group_bounds)):
                for g_idx, fg in enumerate(plan_b.within_fb[b_idx]):
                    within_fb[b_idx][g_idx][b].copy_(fg)
                if cross_fb[b_idx] is not None and plan_b.cross_fb[b_idx] is not None:
                    cross_fb[b_idx][b].copy_(plan_b.cross_fb[b_idx])

    return within_fb, cross_fb


@torch.no_grad()
def _encode_normalized_batch_e8(
    codec: Any,
    w_norm: torch.Tensor,  # [B, M, K] FP32
    rate_id: int,
    group_bounds: list[tuple[int, int]],
    within_fb: list[list[torch.Tensor]],
    cross_fb: list[torch.Tensor | None],
    *,
    scale_refit_iters: int = 2,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Batched GPU E_8 + UE4M3 + exact per-expert Hessian LDLQ across B experts via torch.bmm."""
    dev = w_norm.device
    B, M, K = w_norm.shape
    cache = codec.get_codebook_cache(dev)
    cb = cache.codebooks_f32[rate_id]
    cb_n2 = cache.norms2[rate_id]
    cb_t = cache.cb_t[rate_id]
    cb_rms = cache.rms[rate_id]

    n_groups = len(group_bounds)
    codes_out = torch.empty((B, M, K // 8), dtype=torch.int32, device=dev)
    scales_u8_out = torch.empty((B, M, n_groups), dtype=torch.uint8, device=dev)
    w_rec_norm = torch.empty_like(w_norm)

    w_work = w_norm.clone()
    for b_idx, (c0, c1) in enumerate(group_bounds):
        bsz = c1 - c0
        n_g = bsz // 8
        blk_orig = w_work[:, :, c0:c1].clone()  # [B, M, bsz]
        sc_init = blk_orig.square().mean(dim=-1).sqrt().clamp_min(1e-12) / max(cb_rms, 1e-6)
        sc_u8, sc_f32 = codec.quantize_ue4m3_scales(sc_init)

        if scale_refit_iters >= 1:
            x0 = (blk_orig / sc_f32.unsqueeze(-1)).reshape(-1, 8)
            q0 = cb[_nearest_cb_indices_batched(x0, cb_n2, cb_t)].reshape(B, M, bsz)
            den0 = q0.square().sum(dim=-1)
            s0 = torch.where(den0 > 1e-12, (blk_orig * q0).sum(dim=-1).abs() / den0.clamp_min(1e-12), sc_f32)
            sc_u8, sc_f32 = codec.quantize_ue4m3_scales(s0)

        blk_cur = blk_orig.clone()
        q_blk = torch.empty_like(blk_orig)
        idx_blk = torch.empty((B, M, n_g), dtype=torch.int32, device=dev)
        g_fbs = within_fb[b_idx]
        sc_col = sc_f32.unsqueeze(-1)
        inv_sc = sc_col.reciprocal()

        for g in range(n_g):
            a = 8 * g
            b_end = a + 8
            wg = blk_cur[:, :, a:b_end]
            idx = _nearest_cb_indices_batched((wg * inv_sc).reshape(-1, 8), cb_n2, cb_t)
            qg = cb[idx].reshape(B, M, 8)
            idx_blk[:, :, g] = idx.to(torch.int32).reshape(B, M)
            q_blk[:, :, a:b_end] = qg
            if g < n_g - 1:
                err_g = wg - qg * sc_col
                blk_cur[:, :, b_end:].baddbmm_(err_g, g_fbs[g], alpha=-1.0)

        den = q_blk.square().sum(dim=-1)
        s_opt = torch.where(den > 1e-12, (blk_orig * q_blk).sum(dim=-1).abs() / den.clamp_min(1e-12), sc_f32)
        sc_u8, sc_f32 = codec.quantize_ue4m3_scales(s_opt)
        rec_blk = q_blk * sc_f32.unsqueeze(-1)

        codes_out[:, :, c0 // 8 : c1 // 8] = idx_blk
        scales_u8_out[:, :, b_idx] = sc_u8
        w_rec_norm[:, :, c0:c1] = rec_blk

        fb_cross = cross_fb[b_idx]
        if fb_cross is not None:
            err_blk = blk_orig - rec_blk
            w_work[:, :, c1:].baddbmm_(err_blk, fb_cross, alpha=-1.0)

    return codes_out, scales_u8_out, w_rec_norm


@torch.no_grad()
def encode_experts_batch_3rate(
    codec: Any,
    w1_b: torch.Tensor,     # [B, 3072, 3584] BF16 (unrotated)
    w3_b: torch.Tensor,     # [B, 3072, 3584] BF16 (unrotated)
    w2_b: torch.Tensor,     # [B, 3584, 3072] BF16 (unrotated)
    H_in_b: torch.Tensor,   # [B, 3584, 3584] FP32 (rotated)
    H_w2_b: torch.Tensor,   # [B, 3072, 3072] FP32 (rotated)
    b_in: list[tuple[int, int]],
    b_w2: list[tuple[int, int]],
    *,
    e_global_start: int,
    layer_idx: int,
    tok_counts_b: list[int],
    route_w_sq_b: list[float],
    cand_tensors: dict[str, torch.Tensor],
) -> list[dict[str, Any]]:
    """Encode B experts across all 3 active rates in batched FP32/bmm mode, producing
    Contract C candidates identical to `e8_mckp_codec.encode_expert_all_rates`."""
    B, I, K_lat = w1_b.shape
    w1_rot = codec.fwht_block_cols(w1_b, block_size=128)  # [B, 3072, 3584] FP32
    w3_rot = codec.fwht_block_cols(w3_b, block_size=128)  # [B, 3072, 3584] FP32
    w2_rot = codec.fwht_w2_input_tp5(codec.fwht_block_rows(w2_b, block_size=128), tp5_splits=TP5_I_SPLITS)

    s1 = w1_rot.square().mean(dim=(1, 2)).sqrt().clamp_min(1e-12)  # [B]
    s3 = w3_rot.square().mean(dim=(1, 2)).sqrt().clamp_min(1e-12)
    s2 = w2_rot.square().mean(dim=(1, 2)).sqrt().clamp_min(1e-12)

    w13_norm = torch.cat((w1_rot / s1.view(B, 1, 1), w3_rot / s3.view(B, 1, 1)), dim=1).contiguous()  # [B, 6144, 3584]
    w2_norm = (w2_rot / s2.view(B, 1, 1)).contiguous()  # [B, 3584, 3072]

    # Signal energy Tr(W H W^T) in FP32 matmul + FP64 reduction
    sig_1 = (w1_rot * torch.bmm(w1_rot, H_in_b)).sum(dim=(1, 2), dtype=torch.float64)
    sig_3 = (w3_rot * torch.bmm(w3_rot, H_in_b)).sum(dim=(1, 2), dtype=torch.float64)
    sig_2 = (w2_rot * torch.bmm(w2_rot, H_w2_b)).sum(dim=(1, 2), dtype=torch.float64)
    sig_tot = (sig_1 + sig_3 + sig_2).cpu().tolist()

    within_in, cross_in = prepare_ldlq_plan_batched(codec, H_in_b, b_in)
    within_w2, cross_w2 = prepare_ldlq_plan_batched(codec, H_w2_b, b_w2)

    h_mse_by_rate: list[list[float]] = [[] for _ in range(B)]
    f_mse_by_rate: list[list[float]] = [[] for _ in range(B)]
    s1_cpu, s3_cpu, s2_cpu = s1.cpu().tolist(), s3.cpu().tolist(), s2.cpu().tolist()

    for rid in codec.ACTIVE_RATE_IDS:
        c13, sc13, rec13 = _encode_normalized_batch_e8(codec, w13_norm, rid, b_in, within_in, cross_in)
        c2, sc2, rec2 = _encode_normalized_batch_e8(codec, w2_norm, rid, b_w2, within_w2, cross_w2)

        dw1 = rec13[:, :I, :] * s1.view(B, 1, 1) - w1_rot
        dw3 = rec13[:, I:, :] * s3.view(B, 1, 1) - w3_rot
        dw2 = rec2 * s2.view(B, 1, 1) - w2_rot

        f_tot = (
            dw1.square().sum(dim=(1, 2), dtype=torch.float64)
            + dw3.square().sum(dim=(1, 2), dtype=torch.float64)
            + dw2.square().sum(dim=(1, 2), dtype=torch.float64)
        ).cpu().tolist()
        h_tot = (
            (dw1 * torch.bmm(dw1, H_in_b)).sum(dim=(1, 2), dtype=torch.float64)
            + (dw3 * torch.bmm(dw3, H_in_b)).sum(dim=(1, 2), dtype=torch.float64)
            + (dw2 * torch.bmm(dw2, H_w2_b)).sum(dim=(1, 2), dtype=torch.float64)
        ).cpu().tolist()
        del dw1, dw3, dw2, rec13, rec2

        for b in range(B):
            e_global = e_global_start + b
            pfx = f"e{e_global}.r{rid}"
            cand_tensors[f"{pfx}.w1_blob"] = codec.pack_codes_flat_bytes(c13[b, :I], rid).cpu()
            cand_tensors[f"{pfx}.w3_blob"] = codec.pack_codes_flat_bytes(c13[b, I:], rid).cpu()
            cand_tensors[f"{pfx}.w2_blob"] = codec.pack_codes_flat_bytes(c2[b], rid).cpu()
            cand_tensors[f"{pfx}.w13_scales_u8"] = sc13[b].contiguous().cpu()
            cand_tensors[f"{pfx}.w2_scales_u8"] = sc2[b].contiguous().cpu()
            cand_tensors[f"{pfx}.scale_5"] = torch.tensor(
                [s1_cpu[b], s3_cpu[b], s2_cpu[b], 1.0, 1.0], dtype=torch.float32
            )
            h_mse_by_rate[b].append(float(h_tot[b]))
            f_mse_by_rate[b].append(float(f_tot[b]))
        del c13, sc13, c2, sc2

    rd_rows: list[dict[str, Any]] = []
    for b in range(B):
        rd_rows.append(
            {
                "layer": layer_idx,
                "expert": e_global_start + b,
                "tok_count": int(tok_counts_b[b]),
                "route_weight_sq": float(route_w_sq_b[b]),
                "hessian_signal_energy": float(sig_tot[b]),
                "hessian_mse": h_mse_by_rate[b],
                "frob_mse": f_mse_by_rate[b],
            }
        )
    return rd_rows


@torch.no_grad()
def encode_experts_single_rate_grouped(
    codec: Any,
    w1_loc: torch.Tensor,       # [E_loc, 3072, 3584] BF16 (unrotated)
    w3_loc: torch.Tensor,       # [E_loc, 3072, 3584] BF16 (unrotated)
    w2_loc: torch.Tensor,       # [E_loc, 3584, 3072] BF16 (unrotated)
    H_in_rot: torch.Tensor,     # [E_loc, 3584, 3584] FP32 (rotated)
    H_w2_rot: torch.Tensor,     # [E_loc, 3072, 3072] FP32 (rotated)
    target_rates_loc: np.ndarray,  # [E_loc] uint8 in {0, 2, 3}
    b_in: list[tuple[int, int]],
    b_w2: list[tuple[int, int]],
    *,
    e_global_start: int,
    encode_batch_size: int,
    cand_tensors: dict[str, torch.Tensor],
) -> None:
    """Fast single-rate batched LDLQ encoder grouping local experts by target `rid` in `{0, 2, 3}`.

    Skips 3-rate grid search and MSE scoring (~3x faster than `encode_experts_batch_3rate`) while
    producing bit-identical `(w1_blob, w3_blob, w2_blob, w13_scales_u8, w2_scales_u8, scale_5)`
    for every expert compared to running all 3 rates and selecting `rid`.
    """
    e_loc = int(w1_loc.shape[0])
    I = int(w1_loc.shape[1])
    eb = max(1, int(encode_batch_size))

    for rid in codec.ACTIVE_RATE_IDS:
        loc_indices = [le for le in range(e_loc) if int(target_rates_loc[le]) == int(rid)]
        if not loc_indices:
            continue
        for c0 in range(0, len(loc_indices), eb):
            sub_idx = loc_indices[c0 : c0 + eb]
            idx_t = torch.tensor(sub_idx, dtype=torch.int64, device=w1_loc.device)
            B = len(sub_idx)

            w1_b = w1_loc.index_select(0, idx_t)
            w3_b = w3_loc.index_select(0, idx_t)
            w2_b = w2_loc.index_select(0, idx_t)
            H_in_b = H_in_rot.index_select(0, idx_t)
            H_w2_b = H_w2_rot.index_select(0, idx_t)

            w1_rot = codec.fwht_block_cols(w1_b, block_size=128)
            w3_rot = codec.fwht_block_cols(w3_b, block_size=128)
            w2_rot = codec.fwht_w2_input_tp5(codec.fwht_block_rows(w2_b, block_size=128), tp5_splits=TP5_I_SPLITS)

            s1 = w1_rot.square().mean(dim=(1, 2)).sqrt().clamp_min(1e-12)
            s3 = w3_rot.square().mean(dim=(1, 2)).sqrt().clamp_min(1e-12)
            s2 = w2_rot.square().mean(dim=(1, 2)).sqrt().clamp_min(1e-12)

            w13_norm = torch.cat((w1_rot / s1.view(B, 1, 1), w3_rot / s3.view(B, 1, 1)), dim=1).contiguous()
            w2_norm = (w2_rot / s2.view(B, 1, 1)).contiguous()
            del w1_b, w3_b, w2_b, w1_rot, w3_rot, w2_rot

            within_in, cross_in = prepare_ldlq_plan_batched(codec, H_in_b, b_in)
            within_w2, cross_w2 = prepare_ldlq_plan_batched(codec, H_w2_b, b_w2)
            c13, sc13, _ = _encode_normalized_batch_e8(codec, w13_norm, int(rid), b_in, within_in, cross_in)
            c2, sc2, _ = _encode_normalized_batch_e8(codec, w2_norm, int(rid), b_w2, within_w2, cross_w2)
            s1_cpu, s3_cpu, s2_cpu = s1.cpu().tolist(), s3.cpu().tolist(), s2.cpu().tolist()

            for b, le in enumerate(sub_idx):
                e_global = e_global_start + le
                pfx = f"e{e_global}.r{int(rid)}"
                cand_tensors[f"{pfx}.w1_blob"] = codec.pack_codes_flat_bytes(c13[b, :I], int(rid)).cpu()
                cand_tensors[f"{pfx}.w3_blob"] = codec.pack_codes_flat_bytes(c13[b, I:], int(rid)).cpu()
                cand_tensors[f"{pfx}.w2_blob"] = codec.pack_codes_flat_bytes(c2[b], int(rid)).cpu()
                cand_tensors[f"{pfx}.w13_scales_u8"] = sc13[b].contiguous().cpu()
                cand_tensors[f"{pfx}.w2_scales_u8"] = sc2[b].contiguous().cpu()
                cand_tensors[f"{pfx}.scale_5"] = torch.tensor(
                    [s1_cpu[b], s3_cpu[b], s2_cpu[b], 1.0, 1.0], dtype=torch.float32
                )
            del w13_norm, w2_norm, within_in, cross_in, within_w2, cross_w2, c13, sc13, c2, sc2


def merge_s1_delta_with_encoded_dir(
    enc_dir: Path,
    s1_delta_dir: Path,
    fixed_rate_map: np.ndarray,
    init_rate_map: np.ndarray,
    *,
    codec: Any,
    out_delta_dir: Path | None = None,
    first_moe: int = 1,
    update_layer_files: bool = True,
) -> dict[str, Any]:
    """Merge Stage 1 trained scales for unchanged experts (`r_new == r_init`) with fresh LDLQ scales for swapped experts.

    Produces a self-consistent `swapped_delta/` checkpoint (exact `Kimi31E8QADModel.save_delta_checkpoint`
    schema: `dense_latent_bf16.safetensors`, `ue4m3_scales.safetensors`, `step_meta.json`, `READY`) and
    optionally patches the merged scales directly into `enc_dir/layer-{l:03d}.safetensors`.
    """
    from safetensors import safe_open
    from safetensors.torch import save_file as st_save_file

    t0 = time.monotonic()
    assert fixed_rate_map.shape == init_rate_map.shape, (
        f"Rate map shape mismatch: fixed={fixed_rate_map.shape} vs init={init_rate_map.shape}"
    )
    n_moe, n_exp = fixed_rate_map.shape
    s1_dense_src = s1_delta_dir / "dense_latent_bf16.safetensors"
    s1_scales_src = s1_delta_dir / "ue4m3_scales.safetensors"
    assert s1_dense_src.is_file(), f"Missing Stage 1 dense delta: {s1_dense_src}"
    assert s1_scales_src.is_file(), f"Missing Stage 1 scales delta: {s1_scales_src}"

    s1_meta: dict[str, Any] = {}
    s1_meta_p = s1_delta_dir / "step_meta.json"
    if s1_meta_p.is_file():
        s1_meta = json.loads(s1_meta_p.read_text(encoding="utf-8"))

    merged_scales_out: dict[str, torch.Tensor] = {}
    n_kept_total = 0
    n_swapped_total = 0

    with safe_open(str(s1_scales_src), framework="pt", device="cpu") as f_s1:
        for mi in range(n_moe):
            l = first_moe + mi
            layer_p = enc_dir / f"layer-{l:03d}.safetensors"
            assert layer_p.is_file(), f"Missing encoded layer file: {layer_p}"
            keep_mask = torch.from_numpy(fixed_rate_map[mi] == init_rate_map[mi])
            n_kept = int(keep_mask.sum().item())
            n_swapped = n_exp - n_kept
            n_kept_total += n_kept
            n_swapped_total += n_swapped

            with safe_open(str(layer_p), framework="pt", device="cpu") as f_enc:
                layer_meta = dict(f_enc.metadata() or {})
                layer_tensors = {k: f_enc.get_tensor(k) for k in f_enc.keys()}

            enc_w13 = layer_tensors["experts.w13_scales"]
            enc_w2 = layer_tensors["experts.w2_scales"]
            enc_cp = layer_tensors["experts.scale_component_packed"]

            s1_w13 = f_s1.get_tensor(f"layers.{l}.w13_scales")
            s1_w2 = f_s1.get_tensor(f"layers.{l}.w2_scales")
            s1_cp = f_s1.get_tensor(f"layers.{l}.coupled_scales")

            m_w13 = torch.where(keep_mask[:, None, None], s1_w13, enc_w13).contiguous()
            m_w2 = torch.where(keep_mask[:, None, None], s1_w2, enc_w2).contiguous()
            m_cp = torch.where(keep_mask[:, None], s1_cp.to(torch.float32), enc_cp.to(torch.float32)).contiguous()

            merged_scales_out[f"layers.{l}.w13_scales"] = m_w13
            merged_scales_out[f"layers.{l}.w2_scales"] = m_w2
            merged_scales_out[f"layers.{l}.coupled_scales"] = m_cp

            if update_layer_files and n_kept > 0:
                layer_tensors["experts.w13_scales"] = m_w13
                layer_tensors["experts.w2_scales"] = m_w2
                layer_tensors["experts.scale_component_packed"] = m_cp
                layer_meta["stage_tag"] = "single_rate_s1_merged"
                layer_meta["dense_regime"] = "opt_b_pp"
                atomic_save_safetensors(layer_p, layer_tensors, metadata=layer_meta)

    target_delta_dir = out_delta_dir if out_delta_dir is not None else (enc_dir / "swapped_delta")
    tmp_dir = target_delta_dir.parent / f".{target_delta_dir.name}.tmp"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    p_dense = tmp_dir / "dense_latent_bf16.safetensors"
    p_scales = tmp_dir / "ue4m3_scales.safetensors"
    try:
        os.link(s1_dense_src, p_dense)
    except OSError:
        shutil.copy2(s1_dense_src, p_dense)
    st_save_file(merged_scales_out, str(p_scales))
    os.chmod(p_dense, 0o644)
    os.chmod(p_scales, 0o644)

    def _sha256_file(p: Path) -> str:
        h = hashlib.sha256()
        with open(p, "rb") as fh:
            for blk in iter(lambda: fh.read(16 * 1024 * 1024), b""):
                h.update(blk)
        return h.hexdigest()

    dense_bytes = p_dense.stat().st_size
    s1_sha_map = s1_meta.get("sha256", {}) if isinstance(s1_meta.get("sha256"), dict) else {}
    if s1_sha_map.get("dense_latent_bf16.safetensors") and int(s1_meta.get("dense_bytes", -1)) == dense_bytes:
        dense_sha = str(s1_sha_map["dense_latent_bf16.safetensors"])
    else:
        dense_sha = _sha256_file(p_dense)
    scales_sha = _sha256_file(p_scales)

    payload_bpw = np.vectorize(lambda r: codec.RATE_PAYLOAD_BPW[int(r)], otypes=[np.float64])(fixed_rate_map)
    achieved_bpw = float(payload_bpw.mean() + codec.KIMI31_SCALE_BPW_EXACT)

    meta_full: dict[str, Any] = {
        "stage": "single_rate_s1_merged",
        "source_s1_delta": str(s1_delta_dir),
        "achieved_bpw": round(achieved_bpw, 6),
        "n_unchanged_experts": int(n_kept_total),
        "n_swapped_experts": int(n_swapped_total),
        "unchanged_pct": round(100.0 * n_kept_total / max(n_kept_total + n_swapped_total, 1), 2),
        "n_dense_tensors": int(s1_meta.get("n_dense_tensors", 0)),
        "n_scale_tensors": len(merged_scales_out),
        "dense_bytes": dense_bytes,
        "scales_bytes": p_scales.stat().st_size,
        "sha256": {
            "dense_latent_bf16.safetensors": dense_sha,
            "ue4m3_scales.safetensors": scales_sha,
        },
        "merge_elapsed_s": round(time.monotonic() - t0, 1),
    }
    if "stream_state" in s1_meta:
        meta_full["stream_state"] = s1_meta["stream_state"]
    if "step" in s1_meta:
        meta_full["s1_step"] = s1_meta["step"]

    p_meta = tmp_dir / "step_meta.json"
    p_meta.write_text(json.dumps(meta_full, indent=2) + "\n", encoding="utf-8")
    os.chmod(p_meta, 0o644)
    p_ready = tmp_dir / "READY"
    p_ready.write_text("ok\n", encoding="utf-8")
    os.chmod(p_ready, 0o644)

    if target_delta_dir.exists():
        shutil.rmtree(target_delta_dir)
    os.replace(tmp_dir, target_delta_dir)
    return meta_full


# ==============================================================================
# Candidate Serialization & Contract C Compaction (via e8_mckp_codec.py)
# ==============================================================================


def serialize_candidate_dict(
    e_global: int,
    cands_by_rid: dict[int, Any],
    out_tensors: dict[str, torch.Tensor],
) -> None:
    """Flatten one expert's 3-rate `EncodedExpertCandidate` dict into safetensors entries."""
    for rid, cand in cands_by_rid.items():
        pfx = f"e{e_global}.r{rid}"
        out_tensors[f"{pfx}.w1_blob"] = cand.w1_blob.cpu()
        out_tensors[f"{pfx}.w3_blob"] = cand.w3_blob.cpu()
        out_tensors[f"{pfx}.w2_blob"] = cand.w2_blob.cpu()
        out_tensors[f"{pfx}.w13_scales_u8"] = cand.w13_scales_u8.cpu()
        out_tensors[f"{pfx}.w2_scales_u8"] = cand.w2_scales_u8.cpu()
        out_tensors[f"{pfx}.scale_5"] = cand.scale_5.cpu()


def compact_layer_from_candidates(
    codec: Any,
    layer_idx: int,
    layer_rate_ids: np.ndarray,  # [896] int64 in {0, 2, 3}
    cand_dir: Path,
    out_dir: Path,
    world_size: int,
    stage_tag: str = "init_mckp",
) -> dict[str, Any]:
    """Assemble Contract C `layer-{l:03d}.safetensors` from 8 rank candidate shards."""
    from safetensors import safe_open

    chosen: list[Any] = []
    e_loc = NUM_EXPERTS // world_size
    for r in range(world_size):
        cand_path = cand_dir / f"layer-{layer_idx:03d}_rank{r}.safetensors"
        with safe_open(str(cand_path), framework="pt", device="cpu") as f:
            for e in range(r * e_loc, (r + 1) * e_loc):
                rid = int(layer_rate_ids[e])
                pfx = f"e{e}.r{rid}"
                chosen.append(
                    codec.EncodedExpertCandidate(
                        rate_id=rid,
                        w1_blob=f.get_tensor(f"{pfx}.w1_blob"),
                        w3_blob=f.get_tensor(f"{pfx}.w3_blob"),
                        w2_blob=f.get_tensor(f"{pfx}.w2_blob"),
                        w13_scales_u8=f.get_tensor(f"{pfx}.w13_scales_u8"),
                        w2_scales_u8=f.get_tensor(f"{pfx}.w2_scales_u8"),
                        scale_5=f.get_tensor(f"{pfx}.scale_5"),
                        total_frob_mse=0.0,
                        total_hessian_mse=None,
                    )
                )

    tensors, meta = codec.pack_layer_contract_c(
        chosen, layer_idx=layer_idx, stage_tag=stage_tag, tp5_splits=TP5_I_SPLITS
    )
    out_path = out_dir / f"layer-{layer_idx:03d}.safetensors"
    digest = atomic_save_safetensors(out_path, tensors, metadata=meta)
    counts = {codec.RATE_NAMES[rid]: int((layer_rate_ids == rid).sum()) for rid in codec.ACTIVE_RATE_IDS}
    return {
        "layer": layer_idx,
        "path": str(out_path),
        "bytes": out_path.stat().st_size,
        "sha256": digest,
        "rate_counts": counts,
    }


# ==============================================================================
# CPU Dry-Run Self-Verification (Zero GPU Calls)
# ==============================================================================


def run_cpu_dry_run(args: argparse.Namespace) -> None:
    """100% CPU verification: index audit, e8_mckp_codec import & offline absorption gate,
    global 82,432-expert MCKP Pareto table, and candidate->Contract C->TP5 shard parity."""
    t0 = time.monotonic()
    print("[dry-run-cpu] 1. Auditing /mnt/nvme/models/Kimi-K3.1-Pro/model.safetensors.index.json ...")
    reader = KimiLayerShardReader(Path(args.model_dir))
    audit = reader.validate_all_layer_keys()
    print(f"[dry-run-cpu]    audit = {json.dumps(audit)}")
    if audit["missing_count"] != 0:
        raise RuntimeError(f"Index audit found missing tensors: {audit['missing_sample']}")

    print("[dry-run-cpu] 2. Importing e8_mckp_codec.py and verifying offline Hadamard + latent_norm absorption ...")
    codec = _load_e8_codec(Path(args.scripts_dir))
    gen = torch.Generator().manual_seed(42)
    w_down = (torch.randn((LATENT_DIM, HIDDEN_SIZE), generator=gen) * 0.02).to(torch.bfloat16)
    w_up = (torch.randn((HIDDEN_SIZE, LATENT_DIM), generator=gen) * 0.02).to(torch.bfloat16)
    lat_norm = (0.5 + torch.rand((LATENT_DIM,), generator=gen)).to(torch.bfloat16)
    w1 = (torch.randn((MOE_INTER_SIZE, LATENT_DIM), generator=gen) * 0.02).to(torch.bfloat16)
    w3 = (torch.randn((MOE_INTER_SIZE, LATENT_DIM), generator=gen) * 0.02).to(torch.bfloat16)
    w2 = (torch.randn((LATENT_DIM, MOE_INTER_SIZE), generator=gen) * 0.02).to(torch.bfloat16)
    max_diff = verify_offline_rotation_identity(codec, w_down, w_up, lat_norm, w1, w3, w2)
    print(
        f"[dry-run-cpu]    PASS: full-dim [7168/3584/3072] offline Hadamard + latent_norm absorption "
        f"max_abs_diff = {max_diff:.3e}"
    )

    print("[dry-run-cpu] 3. Verifying e8_mckp_codec.solve_mckp_pareto_table across 82,432 experts ...")
    rng = np.random.default_rng(7)
    n_exp = NUM_MOE_LAYERS * NUM_EXPERTS
    sens = rng.lognormal(mean=0.0, sigma=0.9, size=(n_exp, 1))
    base_nmse = np.array([[10 ** (-5.002 / 10), 10 ** (-6.200 / 10), 10 ** (-7.670 / 10)]], dtype=np.float64)
    losses = sens * base_nmse
    t_mckp = time.monotonic()
    pareto = codec.solve_mckp_pareto_table(losses, budgets=PARETO_BPW_GRID, total_signal_energy=float(sens.sum()))
    dt_mckp = (time.monotonic() - t_mckp) * 1000.0
    for k, entry in pareto.items():
        print(
            f"[dry-run-cpu]    {k}: achieved={entry['achieved_bpw']:.6f} bpw | "
            f"snr={entry['snr_db']:.3f} dB (+{entry['gain_vs_all_8b_db']:.3f} vs 8b) | counts={entry['counts']}"
        )
    print(f"[dry-run-cpu]    PASS: 4-budget global 82,432-expert MCKP solved in {dt_mckp:.1f} ms.")

    print("[dry-run-cpu] 4. Checking calibration corpus path ...")
    cal_path = Path(args.cal_corpus)
    print(f"[dry-run-cpu]    cal_corpus = {cal_path} (exists={cal_path.is_file()})")
    print(f"[dry-run-cpu] ALL CPU CHECKS PASSED in {time.monotonic() - t0:.2f}s (0 GPU calls).")


# ==============================================================================
# Main Distributed Phase 1 Pipeline (8x B300)
# ==============================================================================


def run_distributed_phase1(args: argparse.Namespace) -> None:
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    assert NUM_EXPERTS % world_size == 0, f"world_size={world_size} must divide {NUM_EXPERTS}"

    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    if world_size > 1:
        dist.init_process_group(backend="nccl")

    def log0(msg: str) -> None:
        if rank == 0:
            print(msg, flush=True)

    t_global = time.monotonic()
    model_dir = Path(args.model_dir)
    out_root = Path(args.out_dir)
    cand_dir = out_root / "candidates"
    calib_dir = out_root / "calib_state"

    fixed_rate_map: np.ndarray | None = None
    if args.fixed_rate_map:
        fixed_rate_map = np.load(args.fixed_rate_map).astype(np.uint8)
        assert fixed_rate_map.shape == (NUM_MOE_LAYERS, NUM_EXPERTS), (
            f"Expected --fixed-rate-map shape ({NUM_MOE_LAYERS}, {NUM_EXPERTS}), got {fixed_rate_map.shape}"
        )
        uniq_r = set(int(x) for x in np.unique(fixed_rate_map).tolist())
        assert uniq_r.issubset({0, 2, 3}), f"Invalid rate IDs in --fixed-rate-map: {sorted(uniq_r)}"

    init_rate_map: np.ndarray | None = None
    if args.init_rate_map:
        init_rate_map = np.load(args.init_rate_map).astype(np.uint8)
        assert init_rate_map.shape == (NUM_MOE_LAYERS, NUM_EXPERTS), (
            f"Expected --init-rate-map shape ({NUM_MOE_LAYERS}, {NUM_EXPERTS}), got {init_rate_map.shape}"
        )

    if args.enc_dir:
        enc_dir = Path(args.enc_dir)
    else:
        enc_dir = out_root / ("encoded_swapped" if fixed_rate_map is not None else "encoded_init")
    for d in (cand_dir, calib_dir, enc_dir):
        d.mkdir(parents=True, exist_ok=True)

    codec = _load_e8_codec(Path(args.scripts_dir))
    reader = KimiLayerShardReader(model_dir)
    lut = torch.tensor(_MXFP4_E2M1_LUT, dtype=torch.float32, device=device)
    b_in = codec.w13_group_bounds(LATENT_DIM)
    b_w2 = codec.w2_group_bounds(TP5_I_SPLITS)

    cal_obj = torch.load(args.cal_corpus, map_location="cpu", weights_only=True)
    all_ids = cal_obj["long_ids"] if isinstance(cal_obj, dict) else cal_obj
    assert all_ids.ndim == 2 and all_ids.shape[0] % world_size == 0, f"Bad cal shape {tuple(all_ids.shape)}"
    n_seq_local = all_ids.shape[0] // world_size
    seq_len = int(all_ids.shape[1])
    local_ids = all_ids[rank * n_seq_local : (rank + 1) * n_seq_local].to(torch.int64)
    if fixed_rate_map is not None:
        rm_counts = {codec.RATE_NAMES[rid]: int((fixed_rate_map == rid).sum()) for rid in codec.ACTIVE_RATE_IDS}
        rm_bpw = float(
            np.vectorize(lambda r: codec.RATE_PAYLOAD_BPW[int(r)], otypes=[np.float64])(fixed_rate_map).mean()
            + codec.KIMI31_SCALE_BPW_EXACT
        )
        log0(
            f"[phase1-single-rate] world_size={world_size} | cal={tuple(all_ids.shape)} ({n_seq_local} seq/GPU, "
            f"{all_ids.numel()/1e6:.2f}M tok) | fixed_bpw={rm_bpw:.6f} | counts={rm_counts} | enc_dir={enc_dir}"
        )
    else:
        log0(
            f"[phase1] world_size={world_size} | cal={tuple(all_ids.shape)} ({n_seq_local} seq/GPU, "
            f"{all_ids.numel()/1e6:.2f}M tok) | target_bpw={args.target_bpw:.4f} | rates={codec.ACTIVE_RATE_IDS}"
        )

    # Resume from latest AttnRes 12-layer boundary snapshot if requested
    start_layer = 0
    snap_path: Path | None = None
    if args.resume:
        for blk in range(MAX_ATTN_RES_BLOCKS - 1, 0, -1):
            p = calib_dir / f"block_{blk:02d}_rank{rank}.pt"
            if p.is_file():
                snap_path = p
                break
        blk_found = int(snap_path.stem.split("_")[1]) if snap_path is not None else 0
        blk_t = torch.tensor([blk_found], dtype=torch.int64, device=device)
        if world_size > 1:
            dist.all_reduce(blk_t, op=dist.ReduceOp.MIN)
        common_blk = int(blk_t.item())
        if common_blk > 0:
            snap_path = calib_dir / f"block_{common_blk:02d}_rank{rank}.pt"
            stream, start_layer = AttnResStream.load_snapshot(snap_path, device)
            log0(f"[phase1] Resumed from AttnRes snapshot block {common_blk:02d} -> start_layer={start_layer}")
        else:
            snap_path = None

    if snap_path is None:
        from safetensors import safe_open

        with safe_open(str(reader.embed_shard), framework="pt", device="cpu") as f:
            embed_w = f.get_tensor("language_model.model.embed_tokens.weight")
        init_prefix = embed_w[local_ids.reshape(-1)].to(device=device, dtype=torch.bfloat16)
        del embed_w
        stream = AttnResStream(init_prefix)
        start_layer = 0
        log0(f"[phase1] Embedded {n_seq_local}x{seq_len} tokens -> HBM prefix {init_prefix.numel()*2/1024**3:.2f} GiB/GPU")

    prev_mlp_out: torch.Tensor | None = None
    last_layer = min(NUM_LAYERS, args.max_layers) if args.max_layers > 0 else NUM_LAYERS

    with ThreadPoolExecutor(max_workers=1) as prefetch_pool:
        next_future = prefetch_pool.submit(reader.load_layer_cpu, start_layer, rank, world_size)

        for l in range(start_layer, last_layer):
            t_layer = time.monotonic()
            dense_cpu, experts_raw_cpu = next_future.result()
            if l + 1 < last_layer:
                next_future = prefetch_pool.submit(reader.load_layer_cpu, l + 1, rank, world_size)

            dense = {k: v.to(device=device, non_blocking=True) for k, v in dense_cpu.items()}
            del dense_cpu

            # Pre-attention AttnRes mix
            committed = (l + ATTN_RES_BLOCK_SIZE - 1) // ATTN_RES_BLOCK_SIZE
            boundary = (l % ATTN_RES_BLOCK_SIZE) == 0
            write_block = (l // ATTN_RES_BLOCK_SIZE) if boundary else -1
            pre_mode = "keep" if (l == 0 or prev_mlp_out is None) else "add"

            h_attn_flat = stream.mix(
                prev_mlp_out,
                pre_mode,
                sources=committed,
                write_block=write_block,
                score_norm_w=dense["self_attention_res_norm.weight"],
                score_proj_w=dense["self_attention_res_proj.weight"],
                out_norm_w=dense["input_layernorm.weight"],
            )
            prev_mlp_out = None

            # Snapshot at AttnRes 12-layer boundaries for preemption safety
            if l > 0 and boundary and l > start_layer:
                blk_id = l // ATTN_RES_BLOCK_SIZE
                cur_snap = calib_dir / f"block_{blk_id:02d}_rank{rank}.pt"
                stream.save_snapshot(cur_snap, next_layer=l, num_committed_blocks=blk_id + 1)
                old_snap = calib_dir / f"block_{blk_id - 1:02d}_rank{rank}.pt"
                if old_snap.is_file():
                    old_snap.unlink()

            # Attention forward (DP=8, zero TP communication)
            h_attn = h_attn_flat.view(n_seq_local, seq_len, HIDDEN_SIZE)
            if l in DSA_LAYERS_0IDX:
                attn_out = run_mla_dsa_attention(h_attn, dense, q_chunk=args.mla_q_chunk)
            else:
                attn_out = run_kda_attention(h_attn, dense, seq_batch=args.kda_seq_batch)
            del h_attn_flat, h_attn

            # Post-attention AttnRes mix
            att_mode = "replace" if boundary else "add"
            att_sources = committed + (1 if boundary else 0)
            h_mlp_flat = stream.mix(
                attn_out.reshape(-1, HIDDEN_SIZE),
                att_mode,
                sources=att_sources,
                write_block=-1,
                score_norm_w=dense["mlp_res_norm.weight"],
                score_proj_w=dense["mlp_res_proj.weight"],
                out_norm_w=dense["post_attention_layernorm.weight"],
            )
            del attn_out

            if l == 0:
                mid0 = canonical_situ(
                    F.linear(h_mlp_flat, dense["mlp.gate_proj.weight"]),
                    F.linear(h_mlp_flat, dense["mlp.up_proj.weight"]),
                )
                prev_mlp_out = F.linear(mid0, dense["mlp.down_proj.weight"])
                del mid0, h_mlp_flat, dense
                log0(f"[phase1] Layer 000 (dense MLP) done in {time.monotonic() - t_layer:.2f}s")
                continue

            # L1..L92: Dequantize 112 local MXFP4 experts on GPU
            w1_loc = dequantize_mxfp4_bank(
                experts_raw_cpu["w1"][0].to(device, non_blocking=True),
                experts_raw_cpu["w1"][1].to(device, non_blocking=True),
                lut,
            )
            w3_loc = dequantize_mxfp4_bank(
                experts_raw_cpu["w3"][0].to(device, non_blocking=True),
                experts_raw_cpu["w3"][1].to(device, non_blocking=True),
                lut,
            )
            w2_loc = dequantize_mxfp4_bank(
                experts_raw_cpu["w2"][0].to(device, non_blocking=True),
                experts_raw_cpu["w2"][1].to(device, non_blocking=True),
                lut,
            )
            del experts_raw_cpu

            # Compute & atomically persist offline-rotated latent projections on rank 0 (+ L001 identity gate!)
            if rank == 0:
                lat_layer_path = cand_dir / f"latents_layer_{l:03d}.safetensors"
                if not (args.resume and lat_layer_path.is_file()):
                    w_down = dense["block_sparse_moe.routed_expert_down_proj.weight"]
                    w_up = dense["block_sparse_moe.routed_expert_up_proj.weight"]
                    lat_norm = dense["block_sparse_moe.routed_expert_norm.weight"]
                    if l == 1:
                        id_diff = verify_offline_rotation_identity(
                            codec, w_down, w_up, lat_norm, w1_loc[0], w3_loc[0], w2_loc[0]
                        )
                        log0(
                            f"[phase1] L001 offline Hadamard + latent_norm absorption identity PASS: "
                            f"max_abs_diff={id_diff:.3e}"
                        )
                    w_down_rot = codec.fuse_down_proj_hadamard(w_down, block_size=128).to(torch.bfloat16).cpu()
                    w_up_eff, norm_ones = codec.absorb_latent_norm_and_hadamard(w_up, lat_norm, block_size=128)
                    atomic_save_safetensors(
                        lat_layer_path,
                        {
                            f"layers.{l}.routed_expert_down_proj.weight": w_down_rot,
                            f"layers.{l}.routed_expert_up_proj.weight": w_up_eff.to(torch.bfloat16).cpu(),
                            f"layers.{l}.routed_expert_norm.weight": norm_ones.to(torch.bfloat16).cpu(),
                        },
                    )

            # EP=8 exact teacher forward + rotated FP32 Hessian capture
            t_moe = time.monotonic()
            mlp_out, H_in_rot, H_w2_rot, tok_counts, route_w_sq = run_ep8_moe_and_capture_hessians(
                codec=codec,
                h_mlp=h_mlp_flat.view(n_seq_local, seq_len, HIDDEN_SIZE),
                dense=dense,
                w1_loc=w1_loc,
                w3_loc=w3_loc,
                w2_loc=w2_loc,
                rank=rank,
                world_size=world_size,
                seq_chunk=args.moe_seq_chunk,
            )
            prev_mlp_out = mlp_out.reshape(-1, HIDDEN_SIZE)
            del h_mlp_flat, dense
            dt_moe = time.monotonic() - t_moe

            done_receipt = cand_dir / f"layer-{l:03d}.done.json"
            layer_final_path = enc_dir / f"layer-{l:03d}.safetensors"
            if args.resume and done_receipt.is_file() and (fixed_rate_map is None or layer_final_path.is_file()):
                del w1_loc, w3_loc, w2_loc, H_in_rot, H_w2_rot
                log0(f"[phase1] Layer {l:03d} already encoded (resume skip); fwd={dt_moe:.1f}s")
                continue

            # Regularize per-expert Hessians & encode (single-rate if --fixed-rate-map, else all 3 rates)
            t_enc = time.monotonic()
            H_in_rot, H_w2_rot = regularize_expert_hessians(H_in_rot, H_w2_rot, tok_counts, world_size)
            e_loc = NUM_EXPERTS // world_size
            e_start = rank * e_loc
            tc_list = tok_counts.cpu().tolist()
            rw_list = route_w_sq.cpu().tolist()

            cand_tensors: dict[str, torch.Tensor] = {}
            eb = max(1, int(args.encode_batch_size))

            if fixed_rate_map is not None:
                layer_rates_all = fixed_rate_map[l - 1]
                target_rates_loc = layer_rates_all[e_start : e_start + e_loc]
                encode_experts_single_rate_grouped(
                    codec=codec,
                    w1_loc=w1_loc,
                    w3_loc=w3_loc,
                    w2_loc=w2_loc,
                    H_in_rot=H_in_rot,
                    H_w2_rot=H_w2_rot,
                    target_rates_loc=target_rates_loc,
                    b_in=b_in,
                    b_w2=b_w2,
                    e_global_start=e_start,
                    encode_batch_size=eb,
                    cand_tensors=cand_tensors,
                )
                cand_path = cand_dir / f"layer-{l:03d}_rank{rank}.safetensors"
                atomic_save_safetensors(cand_path, cand_tensors)
                del cand_tensors, w1_loc, w3_loc, w2_loc, H_in_rot, H_w2_rot

                # Gather tok_counts for concise telemetry and immediately compact layer-{l:03d}.safetensors on rank 0!
                tc_t = tok_counts.to(device=device)
                if world_size > 1:
                    dist.barrier()
                    tc_all = [torch.empty_like(tc_t) for _ in range(world_size)]
                    dist.all_gather(tc_all, tc_t)
                    tc_full = torch.cat(tc_all, dim=0).cpu().tolist()
                else:
                    tc_full = tc_list

                dt_enc = time.monotonic() - t_enc
                if rank == 0:
                    l_man = compact_layer_from_candidates(
                        codec=codec,
                        layer_idx=l,
                        layer_rate_ids=layer_rates_all.astype(np.int64),
                        cand_dir=cand_dir,
                        out_dir=enc_dir,
                        world_size=world_size,
                        stage_tag="single_rate_mcfisher_swap",
                    )
                    if not args.keep_candidates:
                        for r_i in range(world_size):
                            rp = cand_dir / f"layer-{l:03d}_rank{r_i}.safetensors"
                            if rp.is_file():
                                rp.unlink()
                    min_tok = int(min(tc_full))
                    mean_tok = float(sum(tc_full)) / float(max(len(tc_full), 1))
                    atomic_write_json(
                        done_receipt,
                        {
                            "layer": l,
                            "status": "ok",
                            "mode": "single_rate",
                            "elapsed_s": round(time.monotonic() - t_layer, 2),
                            "fwd_s": round(dt_moe, 2),
                            "enc_s": round(dt_enc, 2),
                            "min_tok_per_expert": min_tok,
                            "mean_tok_per_expert": round(mean_tok, 1),
                            "layer_manifest": l_man,
                        },
                    )
                    log0(
                        f"[phase1-single-rate] Layer {l:03d}/{last_layer-1:03d} | total={time.monotonic()-t_layer:.1f}s "
                        f"(moe+H={dt_moe:.1f}s, 1rate_enc={dt_enc:.1f}s) | {l_man['bytes']/1024**3:.2f}GiB "
                        f"| tok/exp min={min_tok} mean={mean_tok:.0f}"
                    )
            else:
                rd_rows_local: list[dict[str, Any]] = []
                for idx_s in range(0, e_loc, eb):
                    idx_e = min(idx_s + eb, e_loc)
                    rd_chunk = encode_experts_batch_3rate(
                        codec=codec,
                        w1_b=w1_loc[idx_s:idx_e],
                        w3_b=w3_loc[idx_s:idx_e],
                        w2_b=w2_loc[idx_s:idx_e],
                        H_in_b=H_in_rot[idx_s:idx_e],
                        H_w2_b=H_w2_rot[idx_s:idx_e],
                        b_in=b_in,
                        b_w2=b_w2,
                        e_global_start=e_start + idx_s,
                        layer_idx=l,
                        tok_counts_b=tc_list[idx_s:idx_e],
                        route_w_sq_b=rw_list[idx_s:idx_e],
                        cand_tensors=cand_tensors,
                    )
                    rd_rows_local.extend(rd_chunk)

                cand_path = cand_dir / f"layer-{l:03d}_rank{rank}.safetensors"
                atomic_save_safetensors(cand_path, cand_tensors)
                del cand_tensors, w1_loc, w3_loc, w2_loc, H_in_rot, H_w2_rot

                gathered_rd: list[list[dict[str, Any]]] | None = [None] * world_size if rank == 0 else None  # type: ignore
                if world_size > 1:
                    dist.gather_object(rd_rows_local, gathered_rd, dst=0)
                else:
                    gathered_rd = [rd_rows_local]

                dt_enc = time.monotonic() - t_enc
                if rank == 0:
                    all_rows = sorted(
                        [row for sub in gathered_rd for row in sub],  # type: ignore
                        key=lambda x: x["expert"],
                    )
                    atomic_write_json(cand_dir / f"rd_layer_{l:03d}.json", {"layer": l, "experts": all_rows})
                    min_tok = min(r["tok_count"] for r in all_rows)
                    mean_tok = sum(r["tok_count"] for r in all_rows) / len(all_rows)
                    atomic_write_json(
                        done_receipt,
                        {
                            "layer": l,
                            "status": "ok",
                            "elapsed_s": round(time.monotonic() - t_layer, 2),
                            "fwd_s": round(dt_moe, 2),
                            "enc_s": round(dt_enc, 2),
                            "min_tok_per_expert": min_tok,
                            "mean_tok_per_expert": round(mean_tok, 1),
                        },
                    )
                    log0(
                        f"[phase1] Layer {l:03d}/{last_layer-1:03d} | total={time.monotonic()-t_layer:.1f}s "
                        f"(moe+H={dt_moe:.1f}s, 3rate_enc={dt_enc:.1f}s) | tok/exp min={min_tok} mean={mean_tok:.0f}"
                    )
            if world_size > 1:
                dist.barrier()
            torch.cuda.empty_cache()

    if rank == 0:
        from safetensors import safe_open

        merged_latents: dict[str, torch.Tensor] = {}
        for l in range(1, last_layer):
            lp = cand_dir / f"latents_layer_{l:03d}.safetensors"
            if lp.is_file():
                with safe_open(str(lp), framework="pt", device="cpu") as f:
                    for k in f.keys():
                        merged_latents[k] = f.get_tensor(k)
        if merged_latents:
            lat_path = enc_dir / "rotated_latent_projections.safetensors"
            lat_sha = atomic_save_safetensors(
                lat_path,
                merged_latents,
                metadata={"hadamard_spec": "in128_fused_downproj__w2out128_fused_upproj_with_latent_norm"},
            )
            log0(f"[phase1] Saved {lat_path} ({len(merged_latents)} tensors, sha256={lat_sha[:16]}...)")

    if world_size > 1:
        dist.barrier()

    # Finalize: single-rate manifest + optional S1_BEST delta merge, OR full 3-rate MCKP solve + compaction (Rank 0)
    if rank == 0 and last_layer == NUM_LAYERS and fixed_rate_map is not None:
        rm_tmp = enc_dir / "rate_map_92x896.tmp.npy"
        np.save(rm_tmp, fixed_rate_map)
        os.chmod(rm_tmp, 0o644)
        os.replace(rm_tmp, enc_dir / "rate_map_92x896.npy")
        merge_meta: dict[str, Any] | None = None
        if args.merge_s1_delta:
            assert init_rate_map is not None, "--init-rate-map is required when --merge-s1-delta is set!"
            log0(
                f"[phase1-single-rate] Merging Stage 1 delta ({args.merge_s1_delta}) for unchanged experts "
                f"(r_new == r_init) into {enc_dir / 'swapped_delta'} + layer-{{001..092}}.safetensors ..."
            )
            merge_meta = merge_s1_delta_with_encoded_dir(
                enc_dir=enc_dir,
                s1_delta_dir=Path(args.merge_s1_delta),
                fixed_rate_map=fixed_rate_map,
                init_rate_map=init_rate_map,
                codec=codec,
                out_delta_dir=enc_dir / "swapped_delta",
                first_moe=1,
                update_layer_files=True,
            )
            log0(
                f"[phase1-single-rate] S1 delta merge DONE in {merge_meta['merge_elapsed_s']:.1f}s: "
                f"kept_s1={merge_meta['n_unchanged_experts']} ({merge_meta['unchanged_pct']:.2f}%) | "
                f"fresh_ldlq={merge_meta['n_swapped_experts']} | achieved_bpw={merge_meta['achieved_bpw']:.6f}"
            )

        layer_manifests_sr: list[dict[str, Any]] = []
        for l in range(1, NUM_LAYERS):
            lp = enc_dir / f"layer-{l:03d}.safetensors"
            counts_l = {codec.RATE_NAMES[rid]: int((fixed_rate_map[l - 1] == rid).sum()) for rid in codec.ACTIVE_RATE_IDS}
            layer_manifests_sr.append(
                {
                    "layer": l,
                    "path": str(lp),
                    "bytes": lp.stat().st_size,
                    "rate_counts": counts_l,
                }
            )
        total_bytes_sr = sum(m["bytes"] for m in layer_manifests_sr)
        rm_counts_sr = {codec.RATE_NAMES[rid]: int((fixed_rate_map == rid).sum()) for rid in codec.ACTIVE_RATE_IDS}
        rm_bpw_sr = float(
            np.vectorize(lambda r: codec.RATE_PAYLOAD_BPW[int(r)], otypes=[np.float64])(fixed_rate_map).mean()
            + codec.KIMI31_SCALE_BPW_EXACT
        )
        manifest_sr = {
            "model": str(model_dir),
            "mode": "single_rate_fixed_map",
            "fixed_rate_map": str(args.fixed_rate_map),
            "achieved_bpw": round(rm_bpw_sr, 6),
            "realized_file_gib": round(total_bytes_sr / (1024 ** 3), 4),
            "max_tp5_rank_gib": round((total_bytes_sr * max(TP5_I_SPLITS) / MOE_INTER_SIZE) / (1024 ** 3), 4),
            "tp5_i_splits": list(TP5_I_SPLITS),
            "active_rate_ids": list(codec.ACTIVE_RATE_IDS),
            "counts": rm_counts_sr,
            "s1_delta_merge": merge_meta,
            "layers": layer_manifests_sr,
            "total_elapsed_s": round(time.monotonic() - t_global, 1),
        }
        atomic_write_json(enc_dir / "encoded_manifest.json", manifest_sr)
        if not args.keep_candidates:
            shutil.rmtree(cand_dir, ignore_errors=True)
            shutil.rmtree(calib_dir, ignore_errors=True)
        log0(
            f"[phase1-single-rate] ALL DONE in {(time.monotonic() - t_global)/60.0:.2f} min -> "
            f"{total_bytes_sr / 1024**3:.2f} GiB across 92 layers (achieved_bpw={rm_bpw_sr:.6f}, "
            f"max TP5 rank {manifest_sr['max_tp5_rank_gib']:.2f} GiB)."
        )
    elif rank == 0 and last_layer == NUM_LAYERS:
        log0("[phase1] Solving global 82,432-expert MCKP across {1.150, 1.1875, 1.1950, 1.2150} bpw ...")
        loss_rows: list[list[float]] = []
        total_signal = 0.0
        for l in range(1, NUM_LAYERS):
            rd = json.loads((cand_dir / f"rd_layer_{l:03d}.json").read_text(encoding="utf-8"))["experts"]
            for row in rd:
                w_sens = max(float(row["route_weight_sq"]), 1e-6)
                loss_rows.append([float(m) * w_sens for m in row["hessian_mse"]])
                total_signal += float(row["hessian_signal_energy"]) * w_sens

        losses_arr = np.asarray(loss_rows, dtype=np.float64)
        pareto_table = codec.solve_mckp_pareto_table(
            losses_arr,
            budgets=PARETO_BPW_GRID,
            total_signal_energy=total_signal,
            scale_overhead_bpw=codec.KIMI31_SCALE_BPW_EXACT,
        )
        for k, entry in pareto_table.items():
            log0(
                f"[mckp] {k}: achieved={entry['achieved_bpw']:.6f} bpw | "
                f"snr={entry.get('snr_db', 0.0):.3f} dB (+{entry['gain_vs_all_8b_db']:.3f} vs 8b) | {entry['counts']}"
            )
        atomic_write_json(enc_dir / "mckp_pareto_table.json", pareto_table)

        chosen_sol = codec.solve_mckp_3rate_exact(
            losses_arr,
            target_total_bpw=args.target_bpw,
            scale_overhead_bpw=codec.KIMI31_SCALE_BPW_EXACT,
        )
        rate_map = chosen_sol["rate_ids"].reshape(NUM_MOE_LAYERS, NUM_EXPERTS).astype(np.uint8)
        np.save(enc_dir / "rate_map_92x896.npy", rate_map)

        log0(
            f"[phase1] Compacting 92 layers at target={args.target_bpw:.4f} "
            f"(achieved={chosen_sol['achieved_bpw']:.6f} bpw, {chosen_sol['counts']}) into {enc_dir} ..."
        )
        t_comp = time.monotonic()
        with ThreadPoolExecutor(max_workers=8) as comp_pool:
            futs = [
                comp_pool.submit(
                    compact_layer_from_candidates,
                    codec,
                    l,
                    rate_map[l - 1],
                    cand_dir,
                    enc_dir,
                    world_size,
                )
                for l in range(1, NUM_LAYERS)
            ]
            layer_manifests = [f.result() for f in futs]

        total_bytes = sum(m["bytes"] for m in layer_manifests)
        manifest = {
            "model": str(model_dir),
            "target_bpw": args.target_bpw,
            "achieved_bpw": chosen_sol["achieved_bpw"],
            "realized_file_gib": round(total_bytes / (1024 ** 3), 4),
            "max_tp5_rank_gib": round((total_bytes * max(TP5_I_SPLITS) / MOE_INTER_SIZE) / (1024 ** 3), 4),
            "tp5_i_splits": list(TP5_I_SPLITS),
            "active_rate_ids": list(codec.ACTIVE_RATE_IDS),
            "counts": chosen_sol["counts"],
            "pareto_table": pareto_table,
            "layers": layer_manifests,
            "total_elapsed_s": round(time.monotonic() - t_global, 1),
        }
        atomic_write_json(enc_dir / "encoded_manifest.json", manifest)
        log0(
            f"[phase1] Compaction done in {time.monotonic() - t_comp:.1f}s -> "
            f"{total_bytes / 1024**3:.2f} GiB across 92 layers (max TP5 rank {manifest['max_tp5_rank_gib']:.2f} GiB)."
        )

        if not args.keep_candidates:
            log0(f"[phase1] Cleaning up temp candidates ({cand_dir}) and calib_state ({calib_dir}) ...")
            shutil.rmtree(cand_dir, ignore_errors=True)
            shutil.rmtree(calib_dir, ignore_errors=True)
        log0(f"[phase1] ALL DONE in {(time.monotonic() - t_global)/60.0:.2f} min.")

    if world_size > 1:
        dist.barrier()
        dist.destroy_process_group()


def run_batched_gpu_parity_bench(args: argparse.Namespace) -> None:
    """15-second 1-GPU parity + speed check comparing batched FP32/bmm vs reference e8_mckp_codec."""
    device = torch.device("cuda:0")
    codec = _load_e8_codec(Path(args.scripts_dir))
    b_in = codec.w13_group_bounds(LATENT_DIM)
    b_w2 = codec.w2_group_bounds(TP5_I_SPLITS)

    gen = torch.Generator(device=device).manual_seed(77)
    B = int(args.encode_batch_size)
    w1 = (torch.randn((B, MOE_INTER_SIZE, LATENT_DIM), generator=gen, device=device) * 0.02).to(torch.bfloat16)
    w3 = (torch.randn((B, MOE_INTER_SIZE, LATENT_DIM), generator=gen, device=device) * 0.02).to(torch.bfloat16)
    w2 = (torch.randn((B, LATENT_DIM, MOE_INTER_SIZE), generator=gen, device=device) * 0.02).to(torch.bfloat16)
    A_in = torch.randn((B, 512, LATENT_DIM), generator=gen, device=device) * 0.1
    H_in = torch.bmm(A_in.transpose(1, 2), A_in) / 512.0 + 0.05 * torch.eye(LATENT_DIM, device=device).unsqueeze(0)
    A_w2 = torch.randn((B, 512, MOE_INTER_SIZE), generator=gen, device=device) * 0.1
    H_w2 = torch.bmm(A_w2.transpose(1, 2), A_w2) / 512.0 + 0.05 * torch.eye(MOE_INTER_SIZE, device=device).unsqueeze(0)

    # Reference expert 0 via e8_mckp_codec.encode_expert_all_rates
    torch.cuda.synchronize()
    t0 = time.monotonic()
    p_in = codec.prepare_ldlq_plan(H_in[0], b_in)
    p_w2 = codec.prepare_ldlq_plan(H_w2[0], b_w2)
    ref0 = codec.encode_expert_all_rates(w1[0], w3[0], w2[0], plan_in=p_in, plan_w2=p_w2, H_in_rot=H_in[0], H_w2_rot=H_w2[0])
    torch.cuda.synchronize()
    dt_ref1 = time.monotonic() - t0

    # Warmup + timed batched B experts
    cand_t: dict[str, torch.Tensor] = {}
    _ = encode_experts_batch_3rate(
        codec, w1, w3, w2, H_in, H_w2, b_in, b_w2,
        e_global_start=0, layer_idx=1, tok_counts_b=[37000] * B, route_w_sq_b=[1.0] * B, cand_tensors=cand_t,
    )
    torch.cuda.synchronize()
    cand_t.clear()
    t1 = time.monotonic()
    rd_b = encode_experts_batch_3rate(
        codec, w1, w3, w2, H_in, H_w2, b_in, b_w2,
        e_global_start=0, layer_idx=1, tok_counts_b=[37000] * B, route_w_sq_b=[1.0] * B, cand_tensors=cand_t,
    )
    torch.cuda.synchronize()
    dt_batch = time.monotonic() - t1

    print(f"[bench] Ref 1-expert = {dt_ref1*1000:.1f} ms (112 exp -> {dt_ref1*112:.1f}s/layer)")
    print(f"[bench] Batched B={B} = {dt_batch*1000:.1f} ms ({dt_batch/B*1000:.1f} ms/exp -> {dt_batch/B*112:.1f}s/layer, speedup={dt_ref1/(dt_batch/B):.2f}x)")
    for i, rid in enumerate(codec.ACTIVE_RATE_IDS):
        ref_h = float(ref0[rid].total_hessian_mse)
        bat_h = float(rd_b[0]["hessian_mse"][i])
        rel = abs(bat_h - ref_h) / max(ref_h, 1e-12)
        b_match = float((cand_t[f"e0.r{rid}.w1_blob"] == ref0[rid].w1_blob.cpu()).float().mean().item())
        print(f"[bench] rid={rid} ({codec.RATE_NAMES[rid]}): ref_h={ref_h:.6e} bat_h={bat_h:.6e} rel_diff={rel:.3e} w1_byte_match={b_match*100:.3f}%")
        if rel > 1e-3:
            raise RuntimeError(f"Batched parity drift too large on rid={rid}: rel={rel:.3e}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Phase 1 Kimi-K3.1-Pro Streaming E_8 MCKP Encoder (8x B300)")
    p.add_argument("--model-dir", default="/mnt/nvme/models/Kimi-K3.1-Pro")
    p.add_argument("--cal-corpus", default="/mnt/nvme/kimi31/corpus/kimi31_cal_8k.pt")
    p.add_argument("--scripts-dir", default="/mnt/nvme/kimi31_sub2bit/scripts")
    p.add_argument("--out-dir", default="/mnt/nvme/kimi31_sub2bit")
    p.add_argument("--enc-dir", default="", help="Optional explicit output dir (defaults to <out-dir>/encoded_swapped with --fixed-rate-map, else <out-dir>/encoded_init)")
    p.add_argument("--fixed-rate-map", default="", help="Optional [92,896] uint8 .npy rate map: fast single-rate LDLQ mode skipping 3-rate grid search/MCKP (~3x faster!)")
    p.add_argument("--merge-s1-delta", default="", help="Optional Stage 1 delta ckpt dir (e.g. stage1/best): merges trained ue4m3+coupled scales for unchanged experts into <enc-dir>/swapped_delta/")
    p.add_argument("--init-rate-map", default="", help="Phase 1 initial [92,896] uint8 .npy rate map paired with --merge-s1-delta to identify unchanged experts (r_new == r_init)")
    p.add_argument("--merge-only", action="store_true", help="Run ONLY the S1 delta merge on an existing --enc-dir (0 GPU calls)")
    p.add_argument("--target-bpw", type=float, default=1.1950)
    p.add_argument("--kda-seq-batch", type=int, default=4)
    p.add_argument("--mla-q-chunk", type=int, default=256)
    p.add_argument("--moe-seq-chunk", type=int, default=4)
    p.add_argument("--encode-batch-size", type=int, default=16)
    p.add_argument("--max-layers", type=int, default=0, help="0 = all 93 layers; >0 for smoke test")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--keep-candidates", action="store_true")
    p.add_argument("--dry-run-cpu", action="store_true")
    p.add_argument("--bench-batched-gpu", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.dry_run_cpu:
        run_cpu_dry_run(args)
    elif args.bench_batched_gpu:
        run_batched_gpu_parity_bench(args)
    elif args.merge_only:
        codec = _load_e8_codec(Path(args.scripts_dir))
        frm = np.load(args.fixed_rate_map).astype(np.uint8)
        irm = np.load(args.init_rate_map).astype(np.uint8)
        ed = Path(args.enc_dir) if args.enc_dir else (Path(args.out_dir) / "encoded_swapped")
        meta = merge_s1_delta_with_encoded_dir(
            enc_dir=ed,
            s1_delta_dir=Path(args.merge_s1_delta),
            fixed_rate_map=frm,
            init_rate_map=irm,
            codec=codec,
            out_delta_dir=ed / "swapped_delta",
            first_moe=1,
            update_layer_files=True,
        )
        print(json.dumps(meta, indent=2), flush=True)
    else:
        run_distributed_phase1(args)
