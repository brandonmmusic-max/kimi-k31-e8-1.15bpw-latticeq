#!/usr/bin/env python3
"""Vectorized uint32-E2M1x8 + 100%-coalesced 128-col Triton E8 unpack & scale-grad kernels.

Drop-in replacement for `kimi31_e8_triton.py` (identical public API:
`fused_e8_unpack_scale_bf16` and `fused_e8_unpack_batched_bf16`):
  - Packs FP4-E2M1 E_8 codebooks (`{0, ±0.5, ±1.0, ±1.5, ±2.0}`) once per device into
    compact uint32 `E2M1x8` LUTs (`1 KiB` + `4 KiB` + `16 KiB` = `21 KiB` total, 100% L1-hot)
    and decodes all 8 lanes in registers via linear nibble ALU (`0.5 * (nib & 7)` + sign bit).
  - Replaces stride-16B scalar lane loads/stores with 100%-coalesced `[BLOCK_ROWS, 128]`
    contiguous BF16 `STG.128` / `LDG.128` memory transactions across both uniform `g=128`
    (`w13`) and variable TP5-tail (`w2`, `{128, 112, 96, 80}`) scale groups.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


_U32_CB_CACHE: dict[tuple[str, int, int], torch.Tensor] = {}


def _get_packed_e2m1x8_cb(cb_f32: torch.Tensor) -> torch.Tensor:
    """Pack [N, 8] FP32 E_8 codebook (values in {0, +-0.5, +-1, +-1.5, +-2}) into [N] uint32 E2M1x8."""
    key = (str(cb_f32.device), int(cb_f32.data_ptr()), int(cb_f32.shape[0]))
    cached = _U32_CB_CACHE.get(key)
    if cached is not None:
        return cached
    with torch.no_grad():
        mag = torch.round(cb_f32.abs() * 2.0).to(torch.int64)
        sgn = (cb_f32 < 0).to(torch.int64) << 3
        nib = mag | sgn
        # Verify exact E_8 linear-nibble representation (|x| <= 2.0, 2|x| integer)
        rec = torch.where((nib & 8) != 0, -(nib & 7).float() * 0.5, (nib & 7).float() * 0.5)
        assert float((rec - cb_f32).abs().max().item()) == 0.0, "Codebook outside linear E2M1 E_8 range"
        shifts = torch.arange(0, 32, 4, device=cb_f32.device, dtype=torch.int64)
        u32 = torch.sum(nib << shifts[None, :], dim=-1).to(torch.uint32).contiguous()
    _U32_CB_CACHE[key] = u32
    return u32


# ---------------------------------------------------------------------------
# Single-Matrix API (kept bit-exact for fallback / unit tests)
# ---------------------------------------------------------------------------

@triton.jit
def _e8_unpack_single_vec_kernel(
    Blob,
    CB_U32,
    Scales,
    ColToGroup,
    MatScale,
    Out,
    rows,
    n_vcols,
    n_groups,
    n_vec,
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
        hi_b = tl.load(Blob + n_vec + (v_idx >> 2), mask=vmask, other=0).to(tl.int32)
        code = lo | (((hi_b >> ((v_idx & 3).to(tl.int32) * 2)) & 3) << 8)
    else:
        hi_b = tl.load(Blob + n_vec + (v_idx >> 1), mask=vmask, other=0).to(tl.int32)
        code = lo | (((hi_b >> ((v_idx & 1).to(tl.int32) * 4)) & 15) << 8)

    row = v_idx // n_vcols
    vcol = v_idx - row * n_vcols
    grp = tl.load(ColToGroup + vcol, mask=vmask, other=0).to(tl.int64)
    sc_g = tl.load(Scales + row * n_groups + grp, mask=vmask, other=0.0).to(tl.float32)
    sc_m = tl.load(MatScale).to(tl.float32)
    sc = sc_g * sc_m

    u = tl.load(CB_U32 + code.to(tl.int64), mask=vmask, other=0).to(tl.uint32)
    lanes = tl.arange(0, 8).to(tl.uint32)
    nib = (u[:, None] >> (lanes[None, :] * 4)) & 0xF
    mag = (nib & 7).to(tl.float32) * 0.5
    q = tl.where((nib & 8) != 0, -mag, mag)
    w_bf16 = tl.reshape((q * sc[:, None]).to(tl.bfloat16), (BLOCK_VEC * 8,))

    elem_offs = pid * (BLOCK_VEC * 8) + tl.arange(0, BLOCK_VEC * 8).to(tl.int64)
    tl.store(Out + elem_offs, w_bf16, mask=elem_offs < (n_vec * 8))


@triton.jit
def _e8_scale_grad_single_vec_kernel(
    GradW,
    Blob,
    CB_U32,
    ColToGroup,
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
        hi_b = tl.load(Blob + n_vec + (v_idx >> 2), mask=vmask, other=0).to(tl.int32)
        code = lo | (((hi_b >> ((v_idx & 3).to(tl.int32) * 2)) & 3) << 8)
    else:
        hi_b = tl.load(Blob + n_vec + (v_idx >> 1), mask=vmask, other=0).to(tl.int32)
        code = lo | (((hi_b >> ((v_idx & 1).to(tl.int32) * 4)) & 15) << 8)

    u = tl.load(CB_U32 + code.to(tl.int64), mask=vmask, other=0).to(tl.uint32)
    lanes = tl.arange(0, 8).to(tl.uint32)
    nib = (u[:, None] >> (lanes[None, :] * 4)) & 0xF
    mag = (nib & 7).to(tl.float32) * 0.5
    q = tl.where((nib & 8) != 0, -mag, mag)

    elem_offs = pid * (BLOCK_VEC * 8) + tl.arange(0, BLOCK_VEC * 8).to(tl.int64)
    gw_1d = tl.load(GradW + elem_offs, mask=elem_offs < (n_vec * 8), other=0.0).to(tl.float32)
    gw = tl.reshape(gw_1d, (BLOCK_VEC, 8))
    dot_vec = tl.sum(gw * q, axis=1)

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
        cb_u32 = _get_packed_e2m1x8_cb(cb)
        out = torch.empty((rows, cols), dtype=torch.bfloat16, device=blob.device)
        sc_c = scales_f32.contiguous()
        ms_c = mat_scale.float().reshape(1).contiguous()
        grid = (triton.cdiv(n_vec, 128),)
        _e8_unpack_single_vec_kernel[grid](
            blob.contiguous(),
            cb_u32,
            sc_c,
            col_to_group.contiguous(),
            ms_c,
            out,
            rows,
            n_vcols,
            n_groups,
            n_vec,
            RATE_ID=rate_id,
            BLOCK_VEC=128,
            num_warps=4,
        )
        ctx.save_for_backward(blob, cb_u32, sc_c, col_to_group, ms_c)
        ctx.rate_id = rate_id
        ctx.rows = rows
        ctx.cols = cols
        return out

    @staticmethod
    def backward(ctx, grad_w: torch.Tensor):
        blob, cb_u32, sc_c, col_to_group, ms_c = ctx.saved_tensors
        rows, cols = ctx.rows, ctx.cols
        n_vcols = cols // 8
        n_vec = rows * n_vcols
        n_groups = sc_c.shape[1]
        dot_per_grp = torch.zeros_like(sc_c, dtype=torch.float32)
        grid = (triton.cdiv(n_vec, 128),)
        _e8_scale_grad_single_vec_kernel[grid](
            grad_w.contiguous(),
            blob.contiguous(),
            cb_u32,
            col_to_group.contiguous(),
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
# Batched All-Experts Coalesced E8 Unpack & Zero-Atomic Scale-Grad Kernels
# ---------------------------------------------------------------------------

@triton.jit
def _e8_unpack_batched_bf16_vec_kernel(
    CodesBlob,
    MatOffsets,
    MatRates,
    CB0_U32,
    CB2_U32,
    CB3_U32,
    Scales,
    MatScales,
    GrpVStart,
    GrpVLen,
    Out,
    rows,
    cols,
    n_vcols,
    n_groups,
    n_vec_per_mat,
    BLOCK_ROWS: tl.constexpr,
):
    """Coalesced all-experts E8 unpack: 1 u32 LUT load/8w + 1 contiguous [BR, 128] BF16 STG.128.

    Grid order `(n_groups, cdiv(rows, BLOCK_ROWS), M_mats)` ensures adjacent CTAs stream
    contiguously across columns and rows of the same matrix (100% DRAM row-buffer & TLB hits,
    uniform `rid` per GPU wave keeping the 1–16 KiB uint32 E2M1x8 LUT 100% L1-hot).
    """
    g = tl.program_id(0).to(tl.int64)
    r_blk = tl.program_id(1).to(tl.int64)
    m = tl.program_id(2).to(tl.int64)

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

    v_idx = r_offs[:, None] * n_vcols + (v_st + v_loc[None, :])  # [BR, 16]
    blob_ptr = CodesBlob + base_off
    lo = tl.load(blob_ptr + v_idx, mask=mask2d, other=0).to(tl.int32)
    if rid == 0:
        code = lo
        cb_ptr = CB0_U32
    elif rid == 2:
        hi_b = tl.load(blob_ptr + n_vec_per_mat + (v_idx >> 2), mask=mask2d, other=0).to(tl.int32)
        code = lo | (((hi_b >> ((v_idx & 3).to(tl.int32) * 2)) & 3) << 8)
        cb_ptr = CB2_U32
    else:
        hi_b = tl.load(blob_ptr + n_vec_per_mat + (v_idx >> 1), mask=mask2d, other=0).to(tl.int32)
        code = lo | (((hi_b >> ((v_idx & 1).to(tl.int32) * 4)) & 15) << 8)
        cb_ptr = CB3_U32

    u = tl.load(cb_ptr + code.to(tl.int64), mask=mask2d, other=0).to(tl.uint32)  # [BR, 16] u32
    sc_g = tl.load(Scales + m * rows * n_groups + r_offs * n_groups + g, mask=r_mask, other=0.0).to(tl.float32)
    sc = (sc_g * sc_m)[:, None, None]  # [BR, 1, 1]

    lanes = tl.arange(0, 8).to(tl.uint32)
    nib = (u[:, :, None] >> (lanes[None, None, :] * 4)) & 0xF  # [BR, 16, 8]
    mag = (nib & 7).to(tl.float32) * 0.5
    q = tl.where((nib & 8) != 0, -mag, mag)
    w_bf16 = tl.reshape((q * sc).to(tl.bfloat16), (BLOCK_ROWS, 128))

    c_loc = tl.arange(0, 128).to(tl.int64)
    c_mask = c_loc < (v_len * 8)
    out_ptrs = Out + m * rows * cols + r_offs[:, None] * cols + (v_st * 8 + c_loc[None, :])
    tl.store(out_ptrs, w_bf16, mask=r_mask[:, None] & c_mask[None, :], cache_modifier=".cs")


@triton.jit
def _e8_scale_grad_batched_vec_kernel(
    GradW,
    CodesBlob,
    MatOffsets,
    MatRates,
    CB0_U32,
    CB2_U32,
    CB3_U32,
    GrpVStart,
    GrpVLen,
    DotPerGrp,
    rows,
    cols,
    n_vcols,
    n_groups,
    n_vec_per_mat,
    BLOCK_ROWS: tl.constexpr,
):
    """Zero-atomic, 100%-coalesced [BR, 128] BF16 load + register E2M1x8 decode backward."""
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

    v_idx = r_offs[:, None] * n_vcols + (v_st + v_loc[None, :])  # [BR, 16]
    blob_ptr = CodesBlob + base_off
    lo = tl.load(blob_ptr + v_idx, mask=mask2d, other=0).to(tl.int32)
    if rid == 0:
        code = lo
        cb_ptr = CB0_U32
    elif rid == 2:
        hi_b = tl.load(blob_ptr + n_vec_per_mat + (v_idx >> 2), mask=mask2d, other=0).to(tl.int32)
        code = lo | (((hi_b >> ((v_idx & 3).to(tl.int32) * 2)) & 3) << 8)
        cb_ptr = CB2_U32
    else:
        hi_b = tl.load(blob_ptr + n_vec_per_mat + (v_idx >> 1), mask=mask2d, other=0).to(tl.int32)
        code = lo | (((hi_b >> ((v_idx & 1).to(tl.int32) * 4)) & 15) << 8)
        cb_ptr = CB3_U32

    u = tl.load(cb_ptr + code.to(tl.int64), mask=mask2d, other=0).to(tl.uint32)  # [BR, 16]
    lanes = tl.arange(0, 8).to(tl.uint32)
    nib = (u[:, :, None] >> (lanes[None, None, :] * 4)) & 0xF
    mag = (nib & 7).to(tl.float32) * 0.5
    q = tl.where((nib & 8) != 0, -mag, mag)  # [BR, 16, 8]

    c_loc = tl.arange(0, 128).to(tl.int64)
    c_mask = c_loc < (v_len * 8)
    gw_ptrs = GradW + m * rows * cols + r_offs[:, None] * cols + (v_st * 8 + c_loc[None, :])
    gw_128 = tl.load(gw_ptrs, mask=r_mask[:, None] & c_mask[None, :], other=0.0, eviction_policy="evict_first").to(tl.float32)
    gw = tl.reshape(gw_128, (BLOCK_ROWS, 16, 8))

    dot_row = tl.sum(tl.sum(gw * q, axis=2), axis=1)  # [BR]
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

        cb0_u32 = _get_packed_e2m1x8_cb(cb0)
        cb2_u32 = _get_packed_e2m1x8_cb(cb2)
        cb3_u32 = _get_packed_e2m1x8_cb(cb3)

        sc_c = scales_f32.contiguous().view(M_mats, rows, n_groups)
        ms_c = mat_scales_f32.float().contiguous().view(M_mats)
        out = torch.empty((M_mats, rows, cols), dtype=torch.bfloat16, device=codes_blob.device)

        BLOCK_ROWS = 16
        grid = (n_groups, triton.cdiv(rows, BLOCK_ROWS), M_mats)
        _e8_unpack_batched_bf16_vec_kernel[grid](
            codes_blob,
            mat_offsets,
            mat_rates,
            cb0_u32,
            cb2_u32,
            cb3_u32,
            sc_c,
            ms_c,
            grp_vstart,
            grp_vlen,
            out,
            rows,
            cols,
            n_vcols,
            n_groups,
            n_vec_per_mat,
            BLOCK_ROWS=BLOCK_ROWS,
            num_warps=4,
        )
        ctx.save_for_backward(codes_blob, mat_offsets, mat_rates, cb0_u32, cb2_u32, cb3_u32, sc_c, ms_c, grp_vstart, grp_vlen)
        ctx.rows = rows
        ctx.cols = cols
        ctx.orig_scales_shape = scales_f32.shape
        ctx.orig_ms_shape = mat_scales_f32.shape
        return out

    @staticmethod
    def backward(ctx, grad_w: torch.Tensor):
        codes_blob, mat_offsets, mat_rates, cb0_u32, cb2_u32, cb3_u32, sc_c, ms_c, grp_vstart, grp_vlen = ctx.saved_tensors
        M_mats = int(mat_offsets.shape[0])
        rows, cols = ctx.rows, ctx.cols
        n_vcols = cols // 8
        n_vec_per_mat = rows * n_vcols
        n_groups = int(grp_vstart.shape[0])

        dot_per_grp = torch.empty((M_mats, rows, n_groups), dtype=torch.float32, device=codes_blob.device)
        BLOCK_ROWS = 16
        grid = (n_groups, triton.cdiv(rows, BLOCK_ROWS), M_mats)
        _e8_scale_grad_batched_vec_kernel[grid](
            grad_w.contiguous(),
            codes_blob,
            mat_offsets,
            mat_rates,
            cb0_u32,
            cb2_u32,
            cb3_u32,
            grp_vstart,
            grp_vlen,
            dot_per_grp,
            rows,
            cols,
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
    """Unpack all M_mats E8 matrices in one vectorized Triton launch -> [M_mats, rows, cols] BF16."""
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
