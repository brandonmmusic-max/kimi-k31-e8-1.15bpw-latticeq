#!/usr/bin/env python3
"""Fused Blackwell/Hopper Flash-DSA Triton forward + backward autograd kernels.

Drop-in replacement for the chunked FP32 ``torch.einsum("bthd,bds->bths", ...)`` loop in
``Kimi31MLADSAAttention.compute_dsa_scores`` (``kimi31_e8_modules.py``).

Architecture:
  - Eliminates materialization of the [B, q_chunk, H_i, T] FP32 tensor (8.59 GiB/layer at B=1, T=8192)
    by fusing ``sum_h ReLU(iq[b, q, h] @ ik[b, k]^T) * iw[b, q, h]`` directly inside Tensor Core tiles.
  - Forward packs ``[BLOCK_Q * H_i, D_i] @ [D_i, BLOCK_K]`` BF16->FP32 Tensor Core MMAs (bit-exact
    against FP32 einsum on BF16 inputs), writes causal lower-triangle scores and ``-inf`` upper
    triangle in a single pass with descending-q scheduling for causal load balance.
  - Backward detects non-zero causal query rows in one zero-sync Triton pass (skipping the 75%
    inactive rows under ``dsa_stride=4`` with zero CPU-GPU synchronization), computes ``d_iw`` and
    ``d_iq`` per active query row via ``[H_i, D_i]`` Tensor Core tiles, and computes ``d_ik`` via
    split-Q deterministic partial reduction (full SM utilization at B=1, zero atomics).
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


def _is_power_of_two(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


# ---------------------------------------------------------------------------
# Forward Kernel: Fused Causal ReLU-Weighted Multi-Head Indexer Scores
# ---------------------------------------------------------------------------


@triton.jit
def _dsa_scores_fwd_kernel(
    IQ,
    IK,
    IW,
    Out,
    T,
    stride_iq_b,
    stride_iq_t,
    stride_iq_h,
    stride_iq_d,
    stride_ik_b,
    stride_ik_t,
    stride_ik_d,
    stride_iw_b,
    stride_iw_t,
    stride_iw_h,
    stride_o_b,
    stride_o_q,
    stride_o_k,
    HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_Q: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    # Descending q_blk schedules the heaviest causal rows first to minimize wave tail imbalance.
    n_q_blks = tl.num_programs(0)
    q_blk = (n_q_blks - 1 - tl.program_id(0)).to(tl.int64)
    b = tl.program_id(1).to(tl.int64)

    q_st = q_blk * BLOCK_Q
    q_offs = q_st + tl.arange(0, BLOCK_Q).to(tl.int64)
    q_mask = q_offs < T
    h_offs = tl.arange(0, HEADS).to(tl.int64)
    d_offs = tl.arange(0, HEAD_DIM).to(tl.int64)

    # Load Q tile [BLOCK_Q, HEADS, HEAD_DIM] once and flatten to [BLOCK_Q * HEADS, HEAD_DIM] BF16.
    iq_ptrs = (
        IQ
        + b * stride_iq_b
        + q_offs[:, None, None] * stride_iq_t
        + h_offs[None, :, None] * stride_iq_h
        + d_offs[None, None, :] * stride_iq_d
    )
    q_3d = tl.load(iq_ptrs, mask=q_mask[:, None, None], other=0.0).to(tl.bfloat16)
    q_mat = tl.reshape(q_3d, (BLOCK_Q * HEADS, HEAD_DIM))

    # Load IW tile [BLOCK_Q, HEADS] FP32 once.
    iw_ptrs = IW + b * stride_iw_b + q_offs[:, None] * stride_iw_t + h_offs[None, :] * stride_iw_h
    iw_tile = tl.load(iw_ptrs, mask=q_mask[:, None], other=0.0).to(tl.float32)

    q_max_row = tl.minimum(q_st + BLOCK_Q - 1, T - 1)
    n_k_causal = (q_max_row // BLOCK_K) + 1
    k_loc = tl.arange(0, BLOCK_K).to(tl.int64)

    out_b = Out + b * stride_o_b + q_offs[:, None] * stride_o_q

    # Causal lower triangle + diagonal tile: Tensor Core MMA over all HEADS simultaneously.
    for kb in range(0, n_k_causal):
        k_offs = kb * BLOCK_K + k_loc
        k_mask = k_offs < T
        ik_ptrs = IK + b * stride_ik_b + k_offs[None, :] * stride_ik_t + d_offs[:, None] * stride_ik_d
        k_t = tl.load(ik_ptrs, mask=k_mask[None, :], other=0.0).to(tl.bfloat16)  # [HEAD_DIM, BLOCK_K]

        dots = tl.dot(q_mat, k_t, out_dtype=tl.float32)  # [BLOCK_Q * HEADS, BLOCK_K]
        dots_3d = tl.reshape(dots, (BLOCK_Q, HEADS, BLOCK_K))
        sc = tl.sum(tl.maximum(dots_3d, 0.0) * iw_tile[:, :, None], axis=1)  # [BLOCK_Q, BLOCK_K]

        # Only apply per-element causal mask when this K-block can overlap q_offs.
        if kb * BLOCK_K + BLOCK_K - 1 > q_st:
            sc = tl.where(k_offs[None, :] <= q_offs[:, None], sc, float("-inf"))

        tl.store(
            out_b + k_offs[None, :] * stride_o_k,
            sc,
            mask=q_mask[:, None] & k_mask[None, :],
            eviction_policy="evict_first",
        )

    # Strictly upper-triangle tiles: stream -inf without touching Q/K/Tensor Cores.
    n_k_total = tl.cdiv(T, BLOCK_K)
    neg_inf = tl.full((BLOCK_Q, BLOCK_K), float("-inf"), dtype=tl.float32)
    for kb in range(n_k_causal, n_k_total):
        k_offs = kb * BLOCK_K + k_loc
        k_mask = k_offs < T
        tl.store(
            out_b + k_offs[None, :] * stride_o_k,
            neg_inf,
            mask=q_mask[:, None] & k_mask[None, :],
            eviction_policy="evict_first",
        )


# ---------------------------------------------------------------------------
# Backward Pass: Zero-Sync Row-Activity Detector + Fused dQ/dW + Split-Q dK
# ---------------------------------------------------------------------------


@triton.jit
def _dsa_row_active_kernel(
    GradScores,
    RowActive,
    T,
    stride_g_b,
    stride_g_q,
    stride_g_k,
    BLOCK_K: tl.constexpr,
):
    """Detect non-zero causal rows in GradScores [B, T, T] with zero extra HBM allocation."""
    q = tl.program_id(0).to(tl.int64)
    b = tl.program_id(1).to(tl.int64)
    if q >= T:
        return

    g_row_ptr = GradScores + b * stride_g_b + q * stride_g_q
    k_loc = tl.arange(0, BLOCK_K).to(tl.int64)
    n_k = (q // BLOCK_K) + 1
    active = 0
    for kb in range(0, n_k):
        k_offs = kb * BLOCK_K + k_loc
        k_mask = k_offs <= q
        g_vals = tl.load(
            g_row_ptr + k_offs * stride_g_k,
            mask=k_mask,
            other=0.0,
            eviction_policy="evict_first",
        ).to(tl.float32)
        if tl.max(tl.abs(g_vals), axis=0) > 0.0:
            active = 1
    tl.store(RowActive + b * T + q, active.to(tl.int8))


@triton.jit
def _dsa_bwd_dq_dw_kernel(
    IQ,
    IK,
    IW,
    GradScores,
    RowActive,
    DIQ,
    DIW,
    T,
    stride_iq_b,
    stride_iq_t,
    stride_iq_h,
    stride_iq_d,
    stride_ik_b,
    stride_ik_t,
    stride_ik_d,
    stride_iw_b,
    stride_iw_t,
    stride_iw_h,
    stride_g_b,
    stride_g_q,
    stride_g_k,
    stride_diq_b,
    stride_diq_t,
    stride_diq_h,
    stride_diq_d,
    stride_diw_b,
    stride_diw_t,
    stride_diw_h,
    HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BWD_PREC: tl.constexpr,
):
    """Per-query backward computing exact d_iw [B, T, H] and d_iq [B, T, H, D].

    With BLOCK_Q=1 and HEADS=32, each active query forms a native [32, 128] x [128, BK]
    Tensor Core MMA while inactive query rows (75% under dsa_stride=4) exit immediately.
    """
    q = (T - 1 - tl.program_id(0)).to(tl.int64)
    b = tl.program_id(1).to(tl.int64)
    if q < 0:
        return

    h_offs = tl.arange(0, HEADS).to(tl.int64)
    d_offs = tl.arange(0, HEAD_DIM).to(tl.int64)

    diq_ptrs = (
        DIQ
        + b * stride_diq_b
        + q * stride_diq_t
        + h_offs[:, None] * stride_diq_h
        + d_offs[None, :] * stride_diq_d
    )
    diw_ptrs = DIW + b * stride_diw_b + q * stride_diw_t + h_offs * stride_diw_h

    if tl.load(RowActive + b * T + q) == 0:
        tl.store(diw_ptrs, tl.zeros((HEADS,), dtype=tl.float32))
        tl.store(diq_ptrs, tl.zeros((HEADS, HEAD_DIM), dtype=tl.float32).to(DIQ.dtype.element_ty))
        return

    iq_ptrs = (
        IQ
        + b * stride_iq_b
        + q * stride_iq_t
        + h_offs[:, None] * stride_iq_h
        + d_offs[None, :] * stride_iq_d
    )
    q_mat = tl.load(iq_ptrs).to(tl.bfloat16)  # [HEADS, HEAD_DIM]
    iw_vec = tl.load(IW + b * stride_iw_b + q * stride_iw_t + h_offs * stride_iw_h).to(tl.float32)  # [HEADS]

    diw_acc = tl.zeros((HEADS,), dtype=tl.float32)
    diq_acc = tl.zeros((HEADS, HEAD_DIM), dtype=tl.float32)

    g_row_ptr = GradScores + b * stride_g_b + q * stride_g_q
    k_loc = tl.arange(0, BLOCK_K).to(tl.int64)
    n_k = (q // BLOCK_K) + 1

    for kb in range(0, n_k):
        k_offs = kb * BLOCK_K + k_loc
        k_mask = k_offs <= q
        g_k = tl.load(
            g_row_ptr + k_offs * stride_g_k,
            mask=k_mask,
            other=0.0,
            eviction_policy="evict_first",
        ).to(tl.float32)  # [BLOCK_K]

        ik_ptrs = IK + b * stride_ik_b + k_offs[:, None] * stride_ik_t + d_offs[None, :] * stride_ik_d
        k_tile = tl.load(ik_ptrs, mask=k_mask[:, None], other=0.0).to(tl.bfloat16)  # [BLOCK_K, HEAD_DIM]

        dots = tl.dot(q_mat, tl.trans(k_tile), out_dtype=tl.float32)  # [HEADS, BLOCK_K]
        pos_mask = (dots > 0.0) & k_mask[None, :]
        relu_dots = tl.where(pos_mask, dots, 0.0)

        diw_acc += tl.sum(relu_dots * g_k[None, :], axis=1)

        g_dots = tl.where(pos_mask, g_k[None, :] * iw_vec[:, None], 0.0)  # [HEADS, BLOCK_K]
        if BWD_PREC == 0:
            diq_acc += tl.dot(g_dots.to(tl.bfloat16), k_tile, out_dtype=tl.float32)
        elif BWD_PREC == 1:
            diq_acc += tl.dot(g_dots, k_tile.to(tl.float32), input_precision="tf32", out_dtype=tl.float32)
        elif BWD_PREC == 2:
            # 2-term TF32 split: k_tile is BF16 (7-bit mantissa, 100% exact in TF32), so splitting
            # g_dots = g_hi (top 10 bits) + g_lo (next 10 bits) gives 20-bit mantissa accuracy at TC speed.
            k_f32 = k_tile.to(tl.float32)
            g_hi = (g_dots.to(tl.uint32, bitcast=True) & 0xFFFFE000).to(tl.float32, bitcast=True)
            g_lo = g_dots - g_hi
            diq_acc += tl.dot(g_hi, k_f32, input_precision="tf32", out_dtype=tl.float32)
            diq_acc += tl.dot(g_lo, k_f32, input_precision="tf32", out_dtype=tl.float32)
        else:
            diq_acc += tl.dot(g_dots, k_tile.to(tl.float32), input_precision="ieee", out_dtype=tl.float32)

    tl.store(diw_ptrs, diw_acc)
    tl.store(diq_ptrs, diq_acc.to(DIQ.dtype.element_ty))


@triton.jit
def _dsa_bwd_dk_splitq_kernel(
    IQ,
    IK,
    IW,
    GradScores,
    RowActive,
    DIKPart,
    T,
    stride_iq_b,
    stride_iq_t,
    stride_iq_h,
    stride_iq_d,
    stride_ik_b,
    stride_ik_t,
    stride_ik_d,
    stride_iw_b,
    stride_iw_t,
    stride_iw_h,
    stride_g_b,
    stride_g_q,
    stride_g_k,
    stride_p_s,
    stride_p_b,
    stride_p_t,
    stride_p_d,
    HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_K: tl.constexpr,
    SPLIT_Q: tl.constexpr,
    BWD_PREC: tl.constexpr,
):
    """Deterministic split-Q backward for d_ik [SPLIT_Q, B, T, D] (zero atomics, skips inactive q)."""
    k_blk = tl.program_id(0).to(tl.int64)
    s_id = tl.program_id(1).to(tl.int64)
    b = tl.program_id(2).to(tl.int64)

    k_st = k_blk * BLOCK_K
    k_offs = k_st + tl.arange(0, BLOCK_K).to(tl.int64)
    k_mask = k_offs < T
    h_offs = tl.arange(0, HEADS).to(tl.int64)
    d_offs = tl.arange(0, HEAD_DIM).to(tl.int64)

    # Partition q in [k_st, T) evenly across SPLIT_Q CTAs so every CTA has uniform causal work!
    n_q_rem = T - k_st
    chunk = tl.cdiv(n_q_rem, SPLIT_Q)
    q_begin = k_st + s_id * chunk
    q_end = tl.minimum(q_begin + chunk, T)

    out_ptrs = (
        DIKPart
        + s_id * stride_p_s
        + b * stride_p_b
        + k_offs[:, None] * stride_p_t
        + d_offs[None, :] * stride_p_d
    )

    if q_begin >= q_end:
        tl.store(out_ptrs, tl.zeros((BLOCK_K, HEAD_DIM), dtype=tl.float32), mask=k_mask[:, None])
        return

    ik_ptrs = IK + b * stride_ik_b + k_offs[:, None] * stride_ik_t + d_offs[None, :] * stride_ik_d
    k_tile = tl.load(ik_ptrs, mask=k_mask[:, None], other=0.0).to(tl.bfloat16)  # [BLOCK_K, HEAD_DIM]

    dik_acc = tl.zeros((BLOCK_K, HEAD_DIM), dtype=tl.float32)

    for q in range(q_begin, q_end):
        if tl.load(RowActive + b * T + q) != 0:
            causal_k = k_mask & (k_offs <= q)
            g_k = tl.load(
                GradScores + b * stride_g_b + q * stride_g_q + k_offs * stride_g_k,
                mask=causal_k,
                other=0.0,
                eviction_policy="evict_first",
            ).to(tl.float32)  # [BLOCK_K]

            iq_ptrs = (
                IQ
                + b * stride_iq_b
                + q * stride_iq_t
                + h_offs[:, None] * stride_iq_h
                + d_offs[None, :] * stride_iq_d
            )
            q_mat = tl.load(iq_ptrs).to(tl.bfloat16)  # [HEADS, HEAD_DIM]
            iw_vec = tl.load(IW + b * stride_iw_b + q * stride_iw_t + h_offs * stride_iw_h).to(tl.float32)

            # dots_t: [BLOCK_K, HEADS] = k_tile @ q_mat.T
            dots_t = tl.dot(k_tile, tl.trans(q_mat), out_dtype=tl.float32)
            pos_mask = (dots_t > 0.0) & causal_k[:, None]
            g_dots_t = tl.where(pos_mask, g_k[:, None] * iw_vec[None, :], 0.0)  # [BLOCK_K, HEADS]

            if BWD_PREC == 0:
                dik_acc += tl.dot(g_dots_t.to(tl.bfloat16), q_mat, out_dtype=tl.float32)
            elif BWD_PREC == 1:
                dik_acc += tl.dot(g_dots_t, q_mat.to(tl.float32), input_precision="tf32", out_dtype=tl.float32)
            elif BWD_PREC == 2:
                q_f32 = q_mat.to(tl.float32)
                g_hi = (g_dots_t.to(tl.uint32, bitcast=True) & 0xFFFFE000).to(tl.float32, bitcast=True)
                g_lo = g_dots_t - g_hi
                dik_acc += tl.dot(g_hi, q_f32, input_precision="tf32", out_dtype=tl.float32)
                dik_acc += tl.dot(g_lo, q_f32, input_precision="tf32", out_dtype=tl.float32)
            else:
                dik_acc += tl.dot(g_dots_t, q_mat.to(tl.float32), input_precision="ieee", out_dtype=tl.float32)

    tl.store(out_ptrs, dik_acc, mask=k_mask[:, None])


def _reference_dsa_scores(iq: torch.Tensor, ik: torch.Tensor, iw: torch.Tensor, q_chunk: int = 256) -> torch.Tensor:
    """Exact PyTorch fallback matching Kimi31MLADSAAttention.compute_dsa_scores."""
    B, T, _, _ = iq.shape
    ik_t = ik.float().transpose(1, 2)
    chunks = []
    for st in range(0, T, q_chunk):
        en = min(st + q_chunk, T)
        dots = torch.einsum("bthd,bds->bths", iq[:, st:en].float(), ik_t)
        chunks.append((torch.relu(dots) * iw[:, st:en].float().unsqueeze(-1)).sum(dim=2))
    scores = torch.cat(chunks, dim=1)
    causal_mask = torch.triu(torch.ones((T, T), dtype=torch.bool, device=iq.device), diagonal=1)
    return scores.masked_fill(causal_mask.unsqueeze(0), float("-inf"))


_PREC_NAME_TO_ID = {"bf16": 0, "tf32": 1, "tf32x2": 2, "ieee": 3}


class _FusedDSAScoresFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        iq: torch.Tensor,
        ik: torch.Tensor,
        iw: torch.Tensor,
        bwd_precision: str = "tf32x2",
    ) -> torch.Tensor:
        B, T, H, D = iq.shape
        iq_c = iq.contiguous()
        ik_c = ik.contiguous()
        iw_c = iw.float().contiguous()
        out = torch.empty((B, T, T), dtype=torch.float32, device=iq.device)

        BLOCK_Q = 4 if T >= 64 else 1
        BLOCK_K = 64
        grid = (triton.cdiv(T, BLOCK_Q), B)
        _dsa_scores_fwd_kernel[grid](
            iq_c,
            ik_c,
            iw_c,
            out,
            T,
            iq_c.stride(0),
            iq_c.stride(1),
            iq_c.stride(2),
            iq_c.stride(3),
            ik_c.stride(0),
            ik_c.stride(1),
            ik_c.stride(2),
            iw_c.stride(0),
            iw_c.stride(1),
            iw_c.stride(2),
            out.stride(0),
            out.stride(1),
            out.stride(2),
            HEADS=H,
            HEAD_DIM=D,
            BLOCK_Q=BLOCK_Q,
            BLOCK_K=BLOCK_K,
            num_warps=4,
            num_stages=2,
        )
        ctx.save_for_backward(iq_c, ik_c, iw_c)
        ctx.orig_iw_dtype = iw.dtype
        ctx.bwd_prec_id = _PREC_NAME_TO_ID[bwd_precision]
        return out

    @staticmethod
    def backward(ctx, grad_scores: torch.Tensor):
        iq_c, ik_c, iw_c = ctx.saved_tensors
        B, T, H, D = iq_c.shape
        g_c = grad_scores if grad_scores.stride(-1) == 1 else grad_scores.contiguous()

        # 1. Zero-sync causal row-activity detection (skips 75% inactive rows under dsa_stride=4).
        row_active = torch.empty((B, T), dtype=torch.int8, device=iq_c.device)
        _dsa_row_active_kernel[(T, B)](
            g_c,
            row_active,
            T,
            g_c.stride(0),
            g_c.stride(1),
            g_c.stride(2),
            BLOCK_K=256,
            num_warps=4,
        )

        # 2. Fused d_iq + d_iw (1 CTA per query; inactive rows exit immediately).
        diq = torch.empty_like(iq_c)
        diw = torch.empty((B, T, H), dtype=torch.float32, device=iq_c.device)
        _dsa_bwd_dq_dw_kernel[(T, B)](
            iq_c,
            ik_c,
            iw_c,
            g_c,
            row_active,
            diq,
            diw,
            T,
            iq_c.stride(0),
            iq_c.stride(1),
            iq_c.stride(2),
            iq_c.stride(3),
            ik_c.stride(0),
            ik_c.stride(1),
            ik_c.stride(2),
            iw_c.stride(0),
            iw_c.stride(1),
            iw_c.stride(2),
            g_c.stride(0),
            g_c.stride(1),
            g_c.stride(2),
            diq.stride(0),
            diq.stride(1),
            diq.stride(2),
            diq.stride(3),
            diw.stride(0),
            diw.stride(1),
            diw.stride(2),
            HEADS=H,
            HEAD_DIM=D,
            BLOCK_K=64,
            BWD_PREC=ctx.bwd_prec_id,
            num_warps=4,
            num_stages=2,
        )

        # 3. Deterministic split-Q d_ik (uniform causal work per CTA, zero atomics).
        BLOCK_K_DK = 64
        SPLIT_Q = 8 if (T >= 1024 and B <= 2) else (4 if T >= 512 else 1)
        dik_part = torch.empty((SPLIT_Q, B, T, D), dtype=torch.float32, device=iq_c.device)
        _dsa_bwd_dk_splitq_kernel[(triton.cdiv(T, BLOCK_K_DK), SPLIT_Q, B)](
            iq_c,
            ik_c,
            iw_c,
            g_c,
            row_active,
            dik_part,
            T,
            iq_c.stride(0),
            iq_c.stride(1),
            iq_c.stride(2),
            iq_c.stride(3),
            ik_c.stride(0),
            ik_c.stride(1),
            ik_c.stride(2),
            iw_c.stride(0),
            iw_c.stride(1),
            iw_c.stride(2),
            g_c.stride(0),
            g_c.stride(1),
            g_c.stride(2),
            dik_part.stride(0),
            dik_part.stride(1),
            dik_part.stride(2),
            dik_part.stride(3),
            HEADS=H,
            HEAD_DIM=D,
            BLOCK_K=BLOCK_K_DK,
            SPLIT_Q=SPLIT_Q,
            BWD_PREC=ctx.bwd_prec_id,
            num_warps=4,
            num_stages=2,
        )
        dik = (dik_part[0] if SPLIT_Q == 1 else dik_part.sum(dim=0)).to(ik_c.dtype)
        return diq, dik, diw.to(ctx.orig_iw_dtype), None


def fused_dsa_scores(
    iq: torch.Tensor,
    ik: torch.Tensor,
    iw: torch.Tensor,
    bwd_precision: str = "tf32x2",
) -> torch.Tensor:
    """Compute exact causal FP32 DSA indexer scores ``[B, T, T]`` via fused Flash-DSA Triton kernels.

    Args:
        iq: ``[B, T, H_i, D_i]`` query projections (typically BF16, ``H_i=32, D_i=128``).
        ik: ``[B, T, D_i]`` LayerNorm'd single-head key projections (typically BF16).
        iw: ``[B, T, H_i]`` scaled head gates (FP32).
        bwd_precision: Backward MMA precision for ``d_iq`` / ``d_ik`` (``"tf32x2"`` default for
            20-bit mantissa accuracy at Tensor Core speed, or ``"tf32"``, ``"bf16"``, ``"ieee"``).
    """
    if (
        not iq.is_cuda
        or iq.ndim != 4
        or ik.ndim != 3
        or iw.ndim != 3
        or iq.dtype != torch.bfloat16
        or ik.dtype != torch.bfloat16
        or not (_is_power_of_two(iq.shape[2]) and iq.shape[2] >= 16)
        or not (_is_power_of_two(iq.shape[3]) and iq.shape[3] >= 16)
    ):
        return _reference_dsa_scores(iq, ik, iw)
    return _FusedDSAScoresFn.apply(iq, ik, iw, bwd_precision)
