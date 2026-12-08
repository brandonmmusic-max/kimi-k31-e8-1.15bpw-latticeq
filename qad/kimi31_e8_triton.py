#!/usr/bin/env python3
"""Fused Blackwell/Hopper Triton E8 {8b, 10b-Shell, 12b-Shfl} unpack+scale autograd kernels.

Provides both:
  1. Single-matrix ``fused_e8_unpack_scale_bf16`` (unit-test & fallback helper), and
  2. Zero-atomic, all-experts-in-one-launch ``fused_e8_unpack_batched_bf16`` designed to pair
     directly with ``torch.nn.functional.grouped_mm`` across all E_loc=112 local experts per layer!
     - Forward: 1 Triton launch unpacks all M_mats matrices (224 for w13 or 112 for w2) directly
       into [M_mats, rows, cols] BF16, loading each UE4M3 group scale once per 128-element group.
     - Backward: 1 zero-atomic Triton launch accumulates exact FP32 dL/dScales [M_mats, rows, G]
       and dL/dMatScales [M_mats] in registers across all 128 elements of each group.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _e8_unpack_scale_bf16_kernel(
    Blob,
    CB,
    Scales,
    ColToGroup,
    MatScale,
    Out,
    n_vec,
    n_vcols,
    n_groups,
    RATE_ID: tl.constexpr,
    BLOCK_VEC: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    v_idx = pid * BLOCK_VEC + tl.arange(0, BLOCK_VEC).to(tl.int64)
    vmask = v_idx < n_vec

    lo = tl.load(Blob + v_idx, mask=vmask, other=0).to(tl.int32)
    if RATE_ID == 0:
        code = lo
    elif RATE_ID == 2:
        hi_byte = tl.load(Blob + n_vec + (v_idx >> 2), mask=vmask, other=0).to(tl.int32)
        shift = ((v_idx & 3) * 2).to(tl.int32)
        hi = (hi_byte >> shift) & 3
        code = lo | (hi << 8)
    else:
        hi_byte = tl.load(Blob + n_vec + (v_idx >> 1), mask=vmask, other=0).to(tl.int32)
        shift = ((v_idx & 1) * 4).to(tl.int32)
        hi = (hi_byte >> shift) & 15
        code = lo | (hi << 8)

    row = v_idx // n_vcols
    vcol = v_idx - row * n_vcols
    grp = tl.load(ColToGroup + vcol, mask=vmask, other=0).to(tl.int64)
    sc_g = tl.load(Scales + row * n_groups + grp, mask=vmask, other=0.0).to(tl.float32)
    sc_m = tl.load(MatScale).to(tl.float32)
    sc = sc_g * sc_m

    lanes = tl.arange(0, 8).to(tl.int64)
    cb_ptrs = CB + code.to(tl.int64)[:, None] * 8 + lanes[None, :]
    q_vals = tl.load(cb_ptrs, mask=vmask[:, None], other=0.0).to(tl.float32)
    w_vals = (q_vals * sc[:, None]).to(tl.bfloat16)

    out_ptrs = Out + v_idx[:, None] * 8 + lanes[None, :]
    tl.store(out_ptrs, w_vals, mask=vmask[:, None])


@triton.jit
def _e8_scale_grad_kernel(
    GradW,
    Blob,
    CB,
    Scales,
    ColToGroup,
    MatScale,
    GradScales,
    n_vec,
    n_vcols,
    n_groups,
    RATE_ID: tl.constexpr,
    BLOCK_VEC: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    v_idx = pid * BLOCK_VEC + tl.arange(0, BLOCK_VEC).to(tl.int64)
    vmask = v_idx < n_vec

    lo = tl.load(Blob + v_idx, mask=vmask, other=0).to(tl.int32)
    if RATE_ID == 0:
        code = lo
    elif RATE_ID == 2:
        hi_byte = tl.load(Blob + n_vec + (v_idx >> 2), mask=vmask, other=0).to(tl.int32)
        shift = ((v_idx & 3) * 2).to(tl.int32)
        hi = (hi_byte >> shift) & 3
        code = lo | (hi << 8)
    else:
        hi_byte = tl.load(Blob + n_vec + (v_idx >> 1), mask=vmask, other=0).to(tl.int32)
        shift = ((v_idx & 1) * 4).to(tl.int32)
        hi = (hi_byte >> shift) & 15
        code = lo | (hi << 8)

    lanes = tl.arange(0, 8).to(tl.int64)
    q_vals = tl.load(CB + code.to(tl.int64)[:, None] * 8 + lanes[None, :], mask=vmask[:, None], other=0.0).to(tl.float32)
    gw_vals = tl.load(GradW + v_idx[:, None] * 8 + lanes[None, :], mask=vmask[:, None], other=0.0).to(tl.float32)
    dot_vec = tl.sum(gw_vals * q_vals, axis=1)

    row = v_idx // n_vcols
    vcol = v_idx - row * n_vcols
    grp = tl.load(ColToGroup + vcol, mask=vmask, other=0).to(tl.int64)
    tl.atomic_add(GradScales + row * n_groups + grp, dot_vec, mask=vmask)


class _FusedE8MatrixFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        blob: torch.Tensor,
        cb: torch.Tensor,
        scales_f32: torch.Tensor,
        col_to_group: torch.Tensor,
        mat_scale: torch.Tensor,
        rate_id: int,
        rows: int,
        cols: int,
    ) -> torch.Tensor:
        assert cols % 8 == 0
        n_vcols = cols // 8
        n_vec = rows * n_vcols
        n_groups = scales_f32.shape[1]
        out = torch.empty((rows, cols), dtype=torch.bfloat16, device=blob.device)
        sc_c = scales_f32.contiguous()
        ms_c = mat_scale.float().reshape(1).contiguous()
        grid = (triton.cdiv(n_vec, 128),)
        _e8_unpack_scale_bf16_kernel[grid](
            blob.contiguous(),
            cb.contiguous(),
            sc_c,
            col_to_group.contiguous(),
            ms_c,
            out,
            n_vec,
            n_vcols,
            n_groups,
            RATE_ID=rate_id,
            BLOCK_VEC=128,
            num_warps=4,
        )
        ctx.save_for_backward(blob, cb, sc_c, col_to_group, ms_c)
        ctx.rate_id = rate_id
        ctx.rows = rows
        ctx.cols = cols
        return out

    @staticmethod
    def backward(ctx, grad_w: torch.Tensor):
        blob, cb, sc_c, col_to_group, ms_c = ctx.saved_tensors
        rows, cols = ctx.rows, ctx.cols
        n_vcols = cols // 8
        n_vec = rows * n_vcols
        n_groups = sc_c.shape[1]

        dot_per_grp = torch.zeros_like(sc_c, dtype=torch.float32)
        grid = (triton.cdiv(n_vec, 128),)
        _e8_scale_grad_kernel[grid](
            grad_w.contiguous(),
            blob.contiguous(),
            cb.contiguous(),
            sc_c,
            col_to_group.contiguous(),
            ms_c,
            dot_per_grp,
            n_vec,
            n_vcols,
            n_groups,
            RATE_ID=ctx.rate_id,
            BLOCK_VEC=128,
            num_warps=4,
        )
        grad_scales = dot_per_grp * ms_c[0]
        grad_mat_scale = (dot_per_grp * sc_c).sum()
        return None, None, grad_scales, None, grad_mat_scale, None, None, None


def fused_e8_unpack_scale_bf16(
    blob: torch.Tensor,
    cb: torch.Tensor,
    scales_f32: torch.Tensor,
    col_to_group: torch.Tensor,
    mat_scale: torch.Tensor,
    rate_id: int,
    rows: int,
    cols: int,
) -> torch.Tensor:
    return _FusedE8MatrixFn.apply(blob, cb, scales_f32, col_to_group, mat_scale, rate_id, rows, cols)


# ---------------------------------------------------------------------------
# Batched All-Experts E8 Unpack + Zero-Atomic Scale-Grad Kernels (for grouped_mm)
# ---------------------------------------------------------------------------


@triton.jit
def _e8_unpack_batched_bf16_kernel(
    CodesBlob,
    MatOffsets,
    MatRates,
    CB0,
    CB2,
    CB3,
    Scales,
    MatScales,
    GrpVStart,
    GrpVLen,
    Out,
    rows,
    n_vcols,
    n_groups,
    n_vec_per_mat,
    BLOCK_ROWS: tl.constexpr,
):
    """Unpack M_mats E8 matrices [M_mats, rows, cols] in 1 launch (grid: M_mats x cdiv(rows, BR) x n_groups)."""
    m = tl.program_id(0).to(tl.int64)
    r_blk = tl.program_id(1).to(tl.int64)
    g = tl.program_id(2).to(tl.int64)

    rid = tl.load(MatRates + m).to(tl.int32)
    base_off = tl.load(MatOffsets + m).to(tl.int64)
    sc_m = tl.load(MatScales + m).to(tl.float32)
    v_st = tl.load(GrpVStart + g).to(tl.int64)
    v_len = tl.load(GrpVLen + g).to(tl.int64)

    r_offs = r_blk * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS).to(tl.int64)
    r_mask = r_offs < rows
    v_loc = tl.arange(0, 16).to(tl.int64)
    v_mask = v_loc < v_len
    mask2d = r_mask[:, None] & v_mask[None, :]

    v_cols = v_st + v_loc[None, :]
    v_idx = r_offs[:, None] * n_vcols + v_cols  # [BR, 16]

    blob_ptr = CodesBlob + base_off
    lo = tl.load(blob_ptr + v_idx, mask=mask2d, other=0).to(tl.int32)
    if rid == 0:
        code = lo
    elif rid == 2:
        hi_b = tl.load(blob_ptr + n_vec_per_mat + (v_idx >> 2), mask=mask2d, other=0).to(tl.int32)
        hi = (hi_b >> ((v_idx & 3).to(tl.int32) * 2)) & 3
        code = lo | (hi << 8)
    else:
        hi_b = tl.load(blob_ptr + n_vec_per_mat + (v_idx >> 1), mask=mask2d, other=0).to(tl.int32)
        hi = (hi_b >> ((v_idx & 1).to(tl.int32) * 4)) & 15
        code = lo | (hi << 8)

    sc_g = tl.load(Scales + m * rows * n_groups + r_offs * n_groups + g, mask=r_mask, other=0.0).to(tl.float32)
    sc = (sc_g * sc_m)[:, None]  # [BR, 1]

    cb_ptr = tl.where(rid == 0, CB0, tl.where(rid == 2, CB2, CB3))
    out_mat_base = Out + m * n_vec_per_mat * 8 + v_idx * 8
    code64 = code.to(tl.int64) * 8

    for lane in tl.static_range(0, 8):
        q = tl.load(cb_ptr + code64 + lane, mask=mask2d, other=0.0).to(tl.float32)
        tl.store(out_mat_base + lane, (q * sc).to(tl.bfloat16), mask=mask2d)


@triton.jit
def _e8_scale_grad_batched_kernel(
    GradW,
    CodesBlob,
    MatOffsets,
    MatRates,
    CB0,
    CB2,
    CB3,
    GrpVStart,
    GrpVLen,
    DotPerGrp,
    rows,
    n_vcols,
    n_groups,
    n_vec_per_mat,
    BLOCK_ROWS: tl.constexpr,
):
    """Zero-atomic exact FP32 backward: DotPerGrp[m, row, g] = sum_{v in g, lane in 0..7} GradW * q."""
    m = tl.program_id(0).to(tl.int64)
    r_blk = tl.program_id(1).to(tl.int64)
    g = tl.program_id(2).to(tl.int64)

    rid = tl.load(MatRates + m).to(tl.int32)
    base_off = tl.load(MatOffsets + m).to(tl.int64)
    v_st = tl.load(GrpVStart + g).to(tl.int64)
    v_len = tl.load(GrpVLen + g).to(tl.int64)

    r_offs = r_blk * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS).to(tl.int64)
    r_mask = r_offs < rows
    v_loc = tl.arange(0, 16).to(tl.int64)
    v_mask = v_loc < v_len
    mask2d = r_mask[:, None] & v_mask[None, :]

    v_cols = v_st + v_loc[None, :]
    v_idx = r_offs[:, None] * n_vcols + v_cols  # [BR, 16]

    blob_ptr = CodesBlob + base_off
    lo = tl.load(blob_ptr + v_idx, mask=mask2d, other=0).to(tl.int32)
    if rid == 0:
        code = lo
    elif rid == 2:
        hi_b = tl.load(blob_ptr + n_vec_per_mat + (v_idx >> 2), mask=mask2d, other=0).to(tl.int32)
        hi = (hi_b >> ((v_idx & 3).to(tl.int32) * 2)) & 3
        code = lo | (hi << 8)
    else:
        hi_b = tl.load(blob_ptr + n_vec_per_mat + (v_idx >> 1), mask=mask2d, other=0).to(tl.int32)
        hi = (hi_b >> ((v_idx & 1).to(tl.int32) * 4)) & 15
        code = lo | (hi << 8)

    cb_ptr = tl.where(rid == 0, CB0, tl.where(rid == 2, CB2, CB3))
    gw_mat_base = GradW + m * n_vec_per_mat * 8 + v_idx * 8
    code64 = code.to(tl.int64) * 8

    acc = tl.zeros((BLOCK_ROWS, 16), dtype=tl.float32)
    for lane in tl.static_range(0, 8):
        q = tl.load(cb_ptr + code64 + lane, mask=mask2d, other=0.0).to(tl.float32)
        gw = tl.load(gw_mat_base + lane, mask=mask2d, other=0.0).to(tl.float32)
        acc += gw * q

    dot_row = tl.sum(tl.where(mask2d, acc, 0.0), axis=1)  # [BR]
    tl.store(DotPerGrp + m * rows * n_groups + r_offs * n_groups + g, dot_row, mask=r_mask)


class _FusedE8BatchedFn(torch.autograd.Function):
    """Differentiable all-experts-in-one-launch E8 unpack+scale for grouped_mm."""

    @staticmethod
    def forward(
        ctx,
        codes_blob: torch.Tensor,
        mat_offsets: torch.Tensor,
        mat_rates: torch.Tensor,
        cb0: torch.Tensor,
        cb2: torch.Tensor,
        cb3: torch.Tensor,
        scales_f32: torch.Tensor,
        mat_scales_f32: torch.Tensor,
        grp_vstart: torch.Tensor,
        grp_vlen: torch.Tensor,
        rows: int,
        cols: int,
    ) -> torch.Tensor:
        assert cols % 8 == 0
        M_mats = int(mat_offsets.shape[0])
        n_vcols = cols // 8
        n_vec_per_mat = rows * n_vcols
        n_groups = int(grp_vstart.shape[0])

        sc_c = scales_f32.contiguous().view(M_mats, rows, n_groups)
        ms_c = mat_scales_f32.float().contiguous().view(M_mats)
        out = torch.empty((M_mats, rows, cols), dtype=torch.bfloat16, device=codes_blob.device)

        BLOCK_ROWS = 16
        grid = (M_mats, triton.cdiv(rows, BLOCK_ROWS), n_groups)
        _e8_unpack_batched_bf16_kernel[grid](
            codes_blob,
            mat_offsets,
            mat_rates,
            cb0,
            cb2,
            cb3,
            sc_c,
            ms_c,
            grp_vstart,
            grp_vlen,
            out,
            rows,
            n_vcols,
            n_groups,
            n_vec_per_mat,
            BLOCK_ROWS=BLOCK_ROWS,
            num_warps=4,
        )
        ctx.save_for_backward(codes_blob, mat_offsets, mat_rates, cb0, cb2, cb3, sc_c, ms_c, grp_vstart, grp_vlen)
        ctx.rows = rows
        ctx.cols = cols
        ctx.orig_scales_shape = scales_f32.shape
        ctx.orig_ms_shape = mat_scales_f32.shape
        return out

    @staticmethod
    def backward(ctx, grad_w: torch.Tensor):
        codes_blob, mat_offsets, mat_rates, cb0, cb2, cb3, sc_c, ms_c, grp_vstart, grp_vlen = ctx.saved_tensors
        M_mats = int(mat_offsets.shape[0])
        rows, cols = ctx.rows, ctx.cols
        n_vcols = cols // 8
        n_vec_per_mat = rows * n_vcols
        n_groups = int(grp_vstart.shape[0])

        dot_per_grp = torch.empty((M_mats, rows, n_groups), dtype=torch.float32, device=codes_blob.device)
        BLOCK_ROWS = 16
        grid = (M_mats, triton.cdiv(rows, BLOCK_ROWS), n_groups)
        _e8_scale_grad_batched_kernel[grid](
            grad_w.contiguous(),
            codes_blob,
            mat_offsets,
            mat_rates,
            cb0,
            cb2,
            cb3,
            grp_vstart,
            grp_vlen,
            dot_per_grp,
            rows,
            n_vcols,
            n_groups,
            n_vec_per_mat,
            BLOCK_ROWS=BLOCK_ROWS,
            num_warps=4,
        )
        grad_scales = (dot_per_grp * ms_c.view(M_mats, 1, 1)).view(ctx.orig_scales_shape)
        grad_mat_scales = (dot_per_grp * sc_c).sum(dim=(1, 2)).view(ctx.orig_ms_shape)
        return None, None, None, None, None, None, grad_scales, grad_mat_scales, None, None, None, None


def fused_e8_unpack_batched_bf16(
    codes_blob: torch.Tensor,
    mat_offsets: torch.Tensor,
    mat_rates: torch.Tensor,
    cb0: torch.Tensor,
    cb2: torch.Tensor,
    cb3: torch.Tensor,
    scales_f32: torch.Tensor,
    mat_scales_f32: torch.Tensor,
    grp_vstart: torch.Tensor,
    grp_vlen: torch.Tensor,
    rows: int,
    cols: int,
) -> torch.Tensor:
    """Unpack all M_mats E8 matrices in one Triton launch -> [M_mats, rows, cols] BF16."""
    return _FusedE8BatchedFn.apply(
        codes_blob,
        mat_offsets,
        mat_rates,
        cb0,
        cb2,
        cb3,
        scales_f32,
        mat_scales_f32,
        grp_vstart,
        grp_vlen,
        rows,
        cols,
    )
