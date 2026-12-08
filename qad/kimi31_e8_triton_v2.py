#!/usr/bin/env python3
"""Vectorized Blackwell/Hopper Triton E8 {8b, 10b-Shell, 12b-Shfl} unpack+scale autograd kernels (v2).

Drop-in API-compatible replacement for ``kimi31_e8_triton.py`` eliminating the 3 bottlenecks of v1:
  1. Packed signed-4-bit nibble int32 LUTs (1 KiB / 4 KiB / 16 KiB = 21 KiB total, 100% L1-resident)
     replacing 8 scalar FP32 random global gathers per E8 vector (168 KiB L1 thrash -> 1 u32 load + 2 shifts).
  2. 100%-coalesced 128-bit vectorized [BLOCK_ROWS, 128] BF16 stores (fwd) and loads (bwd)
     replacing v1's stride-16B scalar ``for lane in tl.static_range(0, 8)`` scatter/gather loop.
  3. Zero-copy strided backward accepting transposed ``grad_w`` directly from ``F.grouped_mm``
     (eliminating the 2.47-4.93 GiB/layer ``grad_w.contiguous()`` transpose copy and peak HBM spike).
"""

from __future__ import annotations

import weakref

import torch
import triton
import triton.language as tl

# Per-(device, data_ptr, shape) cache of packed signed-4-bit int32 codebooks (1 + 4 + 16 = 21 KiB).
# Stores a weakref to the source tensor so freed/reallocated test buffers never alias stale entries.
_PACKED_CB_CACHE: dict[tuple[str, int, int], tuple[weakref.ref, torch.Tensor]] = {}


def _get_packed_cb_i32(cb_f32: torch.Tensor) -> torch.Tensor:
    """Pack [N, 8] FP32 E8 codebook (values in 0.5 * [-8..+7]) into [N] int32 signed nibbles."""
    key = (str(cb_f32.device), int(cb_f32.data_ptr()), int(cb_f32.shape[0]))
    cached = _PACKED_CB_CACHE.get(key)
    if cached is not None and cached[0]() is cb_f32:
        return cached[1]
    cb_f = cb_f32.float()
    q2 = torch.round(cb_f * 2.0).to(torch.int32)
    if not (torch.equal(q2.float() * 0.5, cb_f) and int(q2.min().item()) >= -8 and int(q2.max().item()) <= 7):
        raise ValueError("E8 codebook coordinates must be exact half-integers in [-4.0, +3.5] for signed-nibble packing")
    nib = q2 & 0xF
    shifts = torch.arange(0, 32, 4, dtype=torch.int32, device=cb_f32.device)
    packed = (nib << shifts.unsqueeze(0)).sum(dim=-1, dtype=torch.int32).contiguous()
    _PACKED_CB_CACHE[key] = (weakref.ref(cb_f32), packed)
    return packed


# ---------------------------------------------------------------------------
# Single-Matrix Vectorized E8 Unpack + Zero-Copy Strided Scale-Grad Kernels
# ---------------------------------------------------------------------------


@triton.jit
def _e8_unpack_single_v2_kernel(
    Blob,
    PackedCB,
    Scales,
    ColToGroup,
    MatScale,
    Out,
    rows,
    n_vcols,
    cols,
    n_groups,
    n_vec,
    RATE_ID: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
):
    v_blk = tl.program_id(0).to(tl.int64)
    r_blk = tl.program_id(1).to(tl.int64)

    r_offs = r_blk * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS).to(tl.int64)
    r_mask = r_offs < rows
    v_cols = v_blk * 16 + tl.arange(0, 16).to(tl.int64)
    v_mask = v_cols < n_vcols
    mask2d = r_mask[:, None] & v_mask[None, :]
    v_idx = r_offs[:, None] * n_vcols + v_cols[None, :]

    lo = tl.load(Blob + v_idx, mask=mask2d, other=0).to(tl.int32)
    if RATE_ID == 0:
        code = lo
    elif RATE_ID == 2:
        hi_b = tl.load(Blob + n_vec + (v_idx >> 2), mask=mask2d, other=0).to(tl.int32)
        code = lo | (((hi_b >> ((v_idx & 3).to(tl.int32) * 2)) & 3) << 8)
    else:
        hi_b = tl.load(Blob + n_vec + (v_idx >> 1), mask=mask2d, other=0).to(tl.int32)
        code = lo | (((hi_b >> ((v_idx & 1).to(tl.int32) * 4)) & 15) << 8)

    word = tl.load(PackedCB + code, mask=mask2d, other=0, eviction_policy="evict_last").to(tl.int32)  # [BR, 16]
    grp = tl.load(ColToGroup + v_cols, mask=v_mask, other=0).to(tl.int64)  # [16]
    sc_g = tl.load(Scales + r_offs[:, None] * n_groups + grp[None, :], mask=mask2d, other=0.0).to(tl.float32)
    sc_half = sc_g * (tl.load(MatScale).to(tl.float32) * 0.5)  # [BR, 16]

    lshift = (28 - tl.arange(0, 8) * 4).to(tl.int32)
    nib = (word[:, :, None] << lshift[None, None, :]) >> 28  # [BR, 16, 8]
    w_bf16 = tl.reshape((nib.to(tl.float32) * sc_half[:, :, None]).to(tl.bfloat16), (BLOCK_ROWS, 128))

    c_offs = v_blk * 128 + tl.arange(0, 128).to(tl.int64)
    c_mask = c_offs < cols
    tl.store(
        Out + r_offs[:, None] * cols + c_offs[None, :],
        w_bf16,
        mask=r_mask[:, None] & c_mask[None, :],
        eviction_policy="evict_first",
    )


@triton.jit
def _e8_scale_grad_single_v2_kernel(
    GradW,
    Blob,
    PackedCB,
    ColToGroup,
    GradScales,
    rows,
    n_vcols,
    cols,
    n_groups,
    n_vec,
    stride_gr,
    stride_gc,
    RATE_ID: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
):
    v_blk = tl.program_id(0).to(tl.int64)
    r_blk = tl.program_id(1).to(tl.int64)

    r_offs = r_blk * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS).to(tl.int64)
    r_mask = r_offs < rows
    v_cols = v_blk * 16 + tl.arange(0, 16).to(tl.int64)
    v_mask = v_cols < n_vcols
    mask2d = r_mask[:, None] & v_mask[None, :]
    v_idx = r_offs[:, None] * n_vcols + v_cols[None, :]

    lo = tl.load(Blob + v_idx, mask=mask2d, other=0).to(tl.int32)
    if RATE_ID == 0:
        code = lo
    elif RATE_ID == 2:
        hi_b = tl.load(Blob + n_vec + (v_idx >> 2), mask=mask2d, other=0).to(tl.int32)
        code = lo | (((hi_b >> ((v_idx & 3).to(tl.int32) * 2)) & 3) << 8)
    else:
        hi_b = tl.load(Blob + n_vec + (v_idx >> 1), mask=mask2d, other=0).to(tl.int32)
        code = lo | (((hi_b >> ((v_idx & 1).to(tl.int32) * 4)) & 15) << 8)

    word = tl.load(PackedCB + code, mask=mask2d, other=0, eviction_policy="evict_last").to(tl.int32)
    lshift = (28 - tl.arange(0, 8) * 4).to(tl.int32)
    nib_f32 = ((word[:, :, None] << lshift[None, None, :]) >> 28).to(tl.float32)

    c_offs = v_blk * 128 + tl.arange(0, 128).to(tl.int64)
    c_mask = c_offs < cols
    gw_bf16 = tl.load(
        GradW + r_offs[:, None] * stride_gr + c_offs[None, :] * stride_gc,
        mask=r_mask[:, None] & c_mask[None, :],
        other=0.0,
        eviction_policy="evict_first",
    )
    gw_3d = tl.reshape(gw_bf16, (BLOCK_ROWS, 16, 8)).to(tl.float32)
    dot_vec = tl.sum(gw_3d * nib_f32, axis=2) * 0.5  # [BR, 16]

    grp = tl.load(ColToGroup + v_cols, mask=v_mask, other=0).to(tl.int64)
    tl.atomic_add(GradScales + r_offs[:, None] * n_groups + grp[None, :], dot_vec, mask=mask2d)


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
        packed_cb = _get_packed_cb_i32(cb)
        BLOCK_ROWS = 16
        grid = (triton.cdiv(n_vcols, 16), triton.cdiv(rows, BLOCK_ROWS))
        _e8_unpack_single_v2_kernel[grid](
            blob.contiguous(),
            packed_cb,
            sc_c,
            col_to_group.contiguous(),
            ms_c,
            out,
            rows,
            n_vcols,
            cols,
            n_groups,
            n_vec,
            RATE_ID=rate_id,
            BLOCK_ROWS=BLOCK_ROWS,
            num_warps=8,
        )
        ctx.save_for_backward(blob, packed_cb, sc_c, col_to_group, ms_c)
        ctx.rate_id = rate_id
        ctx.rows = rows
        ctx.cols = cols
        return out

    @staticmethod
    def backward(ctx, grad_w: torch.Tensor):
        blob, packed_cb, sc_c, col_to_group, ms_c = ctx.saved_tensors
        rows, cols = ctx.rows, ctx.cols
        n_vcols = cols // 8
        n_vec = rows * n_vcols
        n_groups = sc_c.shape[1]

        dot_per_grp = torch.zeros_like(sc_c, dtype=torch.float32)
        BLOCK_ROWS = 16
        grid = (triton.cdiv(n_vcols, 16), triton.cdiv(rows, BLOCK_ROWS))
        _e8_scale_grad_single_v2_kernel[grid](
            grad_w,
            blob.contiguous(),
            packed_cb,
            col_to_group.contiguous(),
            dot_per_grp,
            rows,
            n_vcols,
            cols,
            n_groups,
            n_vec,
            grad_w.stride(0),
            grad_w.stride(1),
            RATE_ID=ctx.rate_id,
            BLOCK_ROWS=BLOCK_ROWS,
            num_warps=8,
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
# Batched All-Experts Vectorized E8 Unpack + Zero-Copy Strided Scale-Grad
# ---------------------------------------------------------------------------


@triton.jit
def _e8_unpack_batched_bf16_v2_kernel(
    CodesBlob,
    MatOffsets,
    MatRates,
    CB0_i32,
    CB2_i32,
    CB3_i32,
    Scales,
    MatScales,
    GrpVStart,
    GrpVLen,
    Out,
    rows,
    n_vcols,
    n_groups,
    n_vec_per_mat,
    stride_om,
    stride_or,
    BLOCK_ROWS: tl.constexpr,
    PAIR_STACK: tl.constexpr,
):
    """Vectorized all-experts E8 unpack+scale -> 100%-coalesced [BLOCK_ROWS, 128] BF16 stores."""
    # Grid order (g, r_blk, m) keeps concurrent CTAs on the same matrix (uniform rid, contiguous DRAM/TLB).
    g = tl.program_id(0).to(tl.int64)
    r_blk = tl.program_id(1).to(tl.int64)
    m = tl.program_id(2).to(tl.int64)

    rid = tl.load(MatRates + m).to(tl.int32)
    base_off = tl.load(MatOffsets + m).to(tl.int64)
    sc_m_half = tl.load(MatScales + m).to(tl.float32) * 0.5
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
        word = tl.load(CB0_i32 + lo, mask=mask2d, other=0, eviction_policy="evict_last").to(tl.int32)
    elif rid == 2:
        hi_b = tl.load(blob_ptr + n_vec_per_mat + (v_idx >> 2), mask=mask2d, other=0).to(tl.int32)
        code = lo | (((hi_b >> ((v_idx & 3).to(tl.int32) * 2)) & 3) << 8)
        word = tl.load(CB2_i32 + code, mask=mask2d, other=0, eviction_policy="evict_last").to(tl.int32)
    else:
        hi_b = tl.load(blob_ptr + n_vec_per_mat + (v_idx >> 1), mask=mask2d, other=0).to(tl.int32)
        code = lo | (((hi_b >> ((v_idx & 1).to(tl.int32) * 4)) & 15) << 8)
        word = tl.load(CB3_i32 + code, mask=mask2d, other=0, eviction_policy="evict_last").to(tl.int32)

    sc_g = tl.load(Scales + m * rows * n_groups + r_offs * n_groups + g, mask=r_mask, other=0.0).to(tl.float32)
    sc_half = sc_g * sc_m_half  # [BR]

    # Unpack 8 signed 4-bit nibbles in registers -> [BR, 16, 8] -> [BR, 128] contiguous BF16!
    lshift = (28 - tl.arange(0, 8) * 4).to(tl.int32)
    nib_f32 = ((word[:, :, None] << lshift[None, None, :]) >> 28).to(tl.float32)
    w_bf16 = tl.reshape((nib_f32 * sc_half[:, None, None]).to(tl.bfloat16), (BLOCK_ROWS, 128))

    c_loc = tl.arange(0, 128).to(tl.int64)
    c_mask = c_loc < (v_len * 8)
    c_offs = v_st * 8 + c_loc
    if PAIR_STACK:
        e_idx = m >> 1
        gu_idx = m & 1
        out_base = Out + e_idx * stride_om + (gu_idx * rows + r_offs[:, None]) * stride_or + c_offs[None, :]
    else:
        out_base = Out + m * stride_om + r_offs[:, None] * stride_or + c_offs[None, :]
    tl.store(out_base, w_bf16, mask=r_mask[:, None] & c_mask[None, :], eviction_policy="evict_first")


@triton.jit
def _e8_scale_grad_batched_v2_kernel(
    GradW,
    CodesBlob,
    MatOffsets,
    MatRates,
    CB0_i32,
    CB2_i32,
    CB3_i32,
    GrpVStart,
    GrpVLen,
    DotPerGrp,
    rows,
    n_vcols,
    n_groups,
    n_vec_per_mat,
    stride_gm,
    stride_gr,
    stride_gc,
    BLOCK_ROWS: tl.constexpr,
    PAIR_STACK: tl.constexpr,
    IS_TRANSPOSED: tl.constexpr,
):
    """Zero-atomic, zero-copy strided exact FP32 backward for both row-major and transposed GradW."""
    # Grid order (g, r_blk, m) keeps concurrent CTAs on the same matrix (uniform rid, contiguous DRAM/TLB).
    g = tl.program_id(0).to(tl.int64)
    r_blk = tl.program_id(1).to(tl.int64)
    m = tl.program_id(2).to(tl.int64)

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
        word = tl.load(CB0_i32 + lo, mask=mask2d, other=0, eviction_policy="evict_last").to(tl.int32)
    elif rid == 2:
        hi_b = tl.load(blob_ptr + n_vec_per_mat + (v_idx >> 2), mask=mask2d, other=0).to(tl.int32)
        code = lo | (((hi_b >> ((v_idx & 3).to(tl.int32) * 2)) & 3) << 8)
        word = tl.load(CB2_i32 + code, mask=mask2d, other=0, eviction_policy="evict_last").to(tl.int32)
    else:
        hi_b = tl.load(blob_ptr + n_vec_per_mat + (v_idx >> 1), mask=mask2d, other=0).to(tl.int32)
        code = lo | (((hi_b >> ((v_idx & 1).to(tl.int32) * 4)) & 15) << 8)
        word = tl.load(CB3_i32 + code, mask=mask2d, other=0, eviction_policy="evict_last").to(tl.int32)

    lshift = (28 - tl.arange(0, 8) * 4).to(tl.int32)
    nib_f32 = ((word[:, :, None] << lshift[None, None, :]) >> 28).to(tl.float32)  # [BR, 16, 8]

    c_loc = tl.arange(0, 128).to(tl.int64)
    c_mask = c_loc < (v_len * 8)
    c_offs = v_st * 8 + c_loc
    mask_rc = r_mask[:, None] & c_mask[None, :]

    if PAIR_STACK:
        e_idx = m >> 1
        gu_idx = m & 1
        r_phys = gu_idx * rows + r_offs
        gw_base = GradW + e_idx * stride_gm
    else:
        r_phys = r_offs
        gw_base = GradW + m * stride_gm

    if IS_TRANSPOSED:
        # stride_gr == 1: load [128, BR] with contiguous r_phys inner axis -> 100% coalesced, zero copy!
        gw_t = tl.load(
            gw_base + c_offs[:, None] * stride_gc + r_phys[None, :],
            mask=c_mask[:, None] & r_mask[None, :],
            other=0.0,
            eviction_policy="evict_first",
        )
        gw_bf16 = tl.trans(gw_t)
    else:
        # stride_gc == 1: load [BR, 128] with contiguous c_offs inner axis -> 100% coalesced!
        gw_bf16 = tl.load(
            gw_base + r_phys[:, None] * stride_gr + c_offs[None, :] * stride_gc,
            mask=mask_rc,
            other=0.0,
            eviction_policy="evict_first",
        )

    gw_f32 = tl.reshape(gw_bf16, (BLOCK_ROWS, 16, 8)).to(tl.float32)
    prod = tl.where(mask2d[:, :, None], gw_f32 * nib_f32, 0.0)
    dot_row = tl.sum(tl.sum(prod, axis=2), axis=1) * 0.5  # [BR]
    tl.store(DotPerGrp + m * rows * n_groups + r_offs * n_groups + g, dot_row, mask=r_mask)


class _FusedE8BatchedFn(torch.autograd.Function):
    """Differentiable vectorized all-experts-in-one-launch E8 unpack+scale for grouped_mm."""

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
        pair_stack: bool = False,
    ) -> torch.Tensor:
        assert cols % 8 == 0
        M_mats = int(mat_offsets.shape[0])
        n_vcols = cols // 8
        n_vec_per_mat = rows * n_vcols
        n_groups = int(grp_vstart.shape[0])

        sc_c = scales_f32.contiguous().view(M_mats, rows, n_groups)
        ms_c = mat_scales_f32.float().contiguous().view(M_mats)
        cb0_i32 = _get_packed_cb_i32(cb0)
        cb2_i32 = _get_packed_cb_i32(cb2)
        cb3_i32 = _get_packed_cb_i32(cb3)

        if pair_stack:
            assert M_mats % 2 == 0
            out = torch.empty((M_mats // 2, 2 * rows, cols), dtype=torch.bfloat16, device=codes_blob.device)
        else:
            out = torch.empty((M_mats, rows, cols), dtype=torch.bfloat16, device=codes_blob.device)

        BLOCK_ROWS = 16
        grid = (n_groups, triton.cdiv(rows, BLOCK_ROWS), M_mats)
        _e8_unpack_batched_bf16_v2_kernel[grid](
            codes_blob,
            mat_offsets,
            mat_rates,
            cb0_i32,
            cb2_i32,
            cb3_i32,
            sc_c,
            ms_c,
            grp_vstart,
            grp_vlen,
            out,
            rows,
            n_vcols,
            n_groups,
            n_vec_per_mat,
            out.stride(0),
            out.stride(1),
            BLOCK_ROWS=BLOCK_ROWS,
            PAIR_STACK=pair_stack,
            num_warps=8,
        )
        ctx.save_for_backward(codes_blob, mat_offsets, mat_rates, cb0_i32, cb2_i32, cb3_i32, sc_c, ms_c, grp_vstart, grp_vlen)
        ctx.rows = rows
        ctx.cols = cols
        ctx.pair_stack = pair_stack
        ctx.orig_scales_shape = scales_f32.shape
        ctx.orig_ms_shape = mat_scales_f32.shape
        return out

    @staticmethod
    def backward(ctx, grad_w: torch.Tensor):
        codes_blob, mat_offsets, mat_rates, cb0_i32, cb2_i32, cb3_i32, sc_c, ms_c, grp_vstart, grp_vlen = ctx.saved_tensors
        M_mats = int(mat_offsets.shape[0])
        rows, cols = ctx.rows, ctx.cols
        pair_stack = ctx.pair_stack
        n_vcols = cols // 8
        n_vec_per_mat = rows * n_vcols
        n_groups = int(grp_vstart.shape[0])

        is_transposed = (grad_w.stride(1) == 1) and (grad_w.stride(2) != 1)
        # Keep 100% coalesced cache lines on both row-major (BR=16, 256B/row) and transposed (BR=32, 64B/col)
        BLOCK_ROWS = 32 if is_transposed else 16
        num_warps = 4 if is_transposed else 8

        dot_per_grp = torch.empty((M_mats, rows, n_groups), dtype=torch.float32, device=codes_blob.device)
        grid = (n_groups, triton.cdiv(rows, BLOCK_ROWS), M_mats)
        _e8_scale_grad_batched_v2_kernel[grid](
            grad_w,
            codes_blob,
            mat_offsets,
            mat_rates,
            cb0_i32,
            cb2_i32,
            cb3_i32,
            grp_vstart,
            grp_vlen,
            dot_per_grp,
            rows,
            n_vcols,
            n_groups,
            n_vec_per_mat,
            grad_w.stride(0),
            grad_w.stride(1),
            grad_w.stride(2),
            BLOCK_ROWS=BLOCK_ROWS,
            PAIR_STACK=pair_stack,
            IS_TRANSPOSED=is_transposed,
            num_warps=num_warps,
        )
        grad_scales = (dot_per_grp * ms_c.view(M_mats, 1, 1)).view(ctx.orig_scales_shape)
        grad_mat_scales = (dot_per_grp * sc_c).sum(dim=(1, 2)).view(ctx.orig_ms_shape)
        return None, None, None, None, None, None, grad_scales, grad_mat_scales, None, None, None, None, None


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
    pair_stack: bool = False,
) -> torch.Tensor:
    """Unpack all M_mats E8 matrices in one vectorized Triton launch.

    Returns ``[M_mats, rows, cols]`` BF16 by default (100% drop-in compatible with v1), or
    ``[M_mats // 2, 2 * rows, cols]`` BF16 when ``pair_stack=True`` so ``F.grouped_mm``
    backward passes transposed ``grad_w`` directly without a ``ViewBackward0`` copy.
    """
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
        pair_stack,
    )
