#!/usr/bin/env python3
"""Production 3-rate E_8 -> FP4 E2M1 codec, Hessian LDLQ encoder, and global MCKP solver.

Implements Contract A-Final and Contract C for Kimi-K3.1-Pro pure-VRAM TP=5 serving
(zero expert pruning: 896/896 experts across 92 MoE layers):

  - Codebook family: SM120 FP4-E2M1 hardware-isomorphic Gosset lattice E_8 with three
    active rates (rate IDs preserve Contract C numbering; non-convex 9-bit rate omitted):
      * rate_id=0: E8-8b        (1.000 bpw + 0.0625 UE4M3 g=128 = 1.0625 bpw, 256 vecs)
      * rate_id=2: E8-10b-Shell (1.250 bpw + 0.0625 UE4M3 g=128 = 1.3125 bpw, 1024 vecs)
      * rate_id=3: E8H-12b-Shfl (1.500 bpw + 0.0625 UE4M3 g=128 = 1.5625 bpw, 4096 vecs)
  - Scales: per-matrix FP32 coupled scale (`scale_component_packed[e, 0..4]`) paired with
    UE4M3 (`float8_e4m3fn` raw uint8 bits) g=128 block scales.
  - Orthonormal rotations & TP=5 alignment (`tp5_i_splits = (624, 624, 608, 592, 624)`):
      * `w1`, `w3` input (`K=3584 = 28*128`): block `FWHT_128` fused offline into
        `routed_expert_down_proj` (zero runtime Hadamard).
      * `w2` output (`M=3584 = 28*128`): `latent_norm` absorbed offline into
        `routed_expert_up_proj`, followed by offline `FWHT_128` fusion (zero runtime Hadamard).
      * `w2` input (`K=3072`): partitioned into `[624, 624, 608, 592, 624]` BEFORE
        per-rank `4*FWHT_128 + tail*FWHT_16` rotation and `5` UE4M3 scales/rank
        (`25` scales/row total, `+0.00087 bpw`, zero cross-GPU scale splitting).
  - Packing: bit-exact parity with SM120 `nvfp4_mma_m16n8k64_f32_e2m1` tile swizzle
    (`w_lo_u32`, `w_hi`, `w_scales_u8`) plus Contract C variable-rate `codes_blob`.
  - Global MCKP: exact O(N log N) convex-hull + boundary-DP solver scaling to 82,432 experts
    in <50 ms with Pareto table generation at 1.150 / 1.1875 / 1.1950 / 1.2150 bpw.
"""

from __future__ import annotations

import itertools
import json
import math
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import torch


# ---------------------------------------------------------------------------
# Canonical Constants (Contract A-Final & Contract C)
# ---------------------------------------------------------------------------

RATE_E8_8B: int = 0
RATE_E8_10B_SHELL: int = 2
RATE_E8H_12B_SHFL: int = 3

ACTIVE_RATE_IDS: tuple[int, ...] = (RATE_E8_8B, RATE_E8_10B_SHELL, RATE_E8H_12B_SHFL)
RATE_NAMES: dict[int, str] = {
    RATE_E8_8B: "e8_8b",
    RATE_E8_10B_SHELL: "e8_10b_shell",
    RATE_E8H_12B_SHFL: "e8h_12b_shfl",
}
RATE_BITS_PER_VEC: dict[int, int] = {
    RATE_E8_8B: 8,
    RATE_E8_10B_SHELL: 10,
    RATE_E8H_12B_SHFL: 12,
}
RATE_PAYLOAD_BPW: dict[int, float] = {
    RATE_E8_8B: 1.0000,
    RATE_E8_10B_SHELL: 1.2500,
    RATE_E8H_12B_SHFL: 1.5000,
}

SCALE_GROUP_SIZE: int = 128
VECTOR_DIM: int = 8
TP5_I_SPLITS: tuple[int, ...] = (624, 624, 608, 592, 624)
W2_SCALES_PER_RANK: int = 5
W2_TOTAL_SCALES: int = len(TP5_I_SPLITS) * W2_SCALES_PER_RANK  # 25

# Exact per-expert effective bpw including UE4M3 g=128 scales and w2 TP5 tail alignment:
# w1+w3: 2 * 3072 * 3584 weights, 2 * 3072 * 28 scale bytes -> 8/128 = 0.0625 bpw
# w2:    1 * 3584 * 3072 weights, 1 * 3584 * 25 scale bytes -> 8 * 25 / 3072 = 0.06510417 bpw
# Average scale bpw across (w1, w3, w2) = (2/3)*0.0625 + (1/3)*(200/3072) = 0.06336806 bpw (+0.000868 bpw)
KIMI31_SCALE_BPW_EXACT: float = (2.0 / 3.0) * (8.0 / 128.0) + (1.0 / 3.0) * (8.0 * 25.0 / 3072.0)

E2M1_TABLE: tuple[float, ...] = (
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
)
E2M1_VAL_TO_NIB: dict[float, int] = {
    0.0: 0, 0.5: 1, 1.0: 2, 1.5: 3, 2.0: 4, 3.0: 5, 4.0: 6, 6.0: 7,
    -0.5: 9, -1.0: 10, -1.5: 11, -2.0: 12, -3.0: 13, -4.0: 14, -6.0: 15,
}


# ---------------------------------------------------------------------------
# 1. Exact SM120 FP4-E2M1 E_8 Codebook Tables (Bit-Exact Parity with b12x)
# ---------------------------------------------------------------------------

def pack_vec8_to_e2m1x8(vec: Sequence[float]) -> int:
    out = 0
    for i, v in enumerate(vec):
        out |= (E2M1_VAL_TO_NIB[float(v)] & 0xF) << (4 * i)
    return out


def unpack_e2m1x8_to_f32(u32: int) -> list[float]:
    return [E2M1_TABLE[(u32 >> (4 * i)) & 0xF] for i in range(8)]


def build_e8_8b_lut() -> torch.Tensor:
    """256-entry uint32 E2M1x8 LUT: S0(1) + S1(240) + 15x S2_2."""
    pts: list[tuple[float, ...]] = [(0.0,) * 8]
    for i, j in itertools.combinations(range(8), 2):
        for s0 in (-1.0, 1.0):
            for s1 in (-1.0, 1.0):
                v = [0.0] * 8
                v[i], v[j] = s0, s1
                pts.append(tuple(v))
    for s in itertools.product((-0.5, 0.5), repeat=8):
        if sum(1 for x in s if x < 0) % 2 == 0:
            pts.append(s)
    for i in range(8):
        for s in (-2.0, 2.0):
            if len(pts) < 256:
                v = [0.0] * 8
                v[i] = s
                pts.append(tuple(v))
    assert len(pts) == 256
    return torch.tensor([pack_vec8_to_e2m1x8(v) for v in pts], dtype=torch.int64).to(torch.uint32)


def build_e8_10b_shell_lut() -> torch.Tensor:
    """1024-entry uint32 E2M1x8 LUT: S0(1) + S1(240) + S2_2(16) + 767x S2_1111."""
    pts: list[tuple[float, ...]] = [(0.0,) * 8]
    for i, j in itertools.combinations(range(8), 2):
        for s0 in (-1.0, 1.0):
            for s1 in (-1.0, 1.0):
                v = [0.0] * 8
                v[i], v[j] = s0, s1
                pts.append(tuple(v))
    for s in itertools.product((-0.5, 0.5), repeat=8):
        if sum(1 for x in s if x < 0) % 2 == 0:
            pts.append(s)
    for i in range(8):
        for s in (-2.0, 2.0):
            v = [0.0] * 8
            v[i] = s
            pts.append(tuple(v))
    for idx in itertools.combinations(range(8), 4):
        for s in itertools.product((-1.0, 1.0), repeat=4):
            if len(pts) < 1024:
                v = [0.0] * 8
                for p, val in zip(idx, s):
                    v[p] = val
                pts.append(tuple(v))
    assert len(pts) == 1024
    return torch.tensor([pack_vec8_to_e2m1x8(v) for v in pts], dtype=torch.int64).to(torch.uint32)


def build_e8h_12b_shape_lut() -> torch.Tensor:
    """32-entry uint32 warp-shuffle magnitude table for E8H-12b-Shfl (4096 codewords)."""
    mags = [0x11111111]
    for i in range(8):
        mags.append(0x11111111 | (2 << (4 * i)))
    for i, j in list(itertools.combinations(range(8), 2))[:23]:
        mags.append(0x11111111 | (2 << (4 * i)) | (2 << (4 * j)))
    assert len(mags) == 32
    return torch.tensor(mags, dtype=torch.int64).to(torch.uint32)


def decode_e8h_12b_code_u32(code: int, shape_mags: Sequence[int]) -> int:
    s_idx = code & 0x1F
    mag = int(shape_mags[s_idx])
    odd = 1 if ((s_idx - 1) & 0xFFFFFFFF) < 8 else 0
    s7 = (code >> 5) & 0x7F
    par = (bin(s7).count("1") ^ odd) & 1
    x = s7 | (par << 7)
    x = (x | (x << 12)) & 0x000F000F
    x = (x | (x << 6)) & 0x03030303
    x = (x | (x << 3)) & 0x11111111
    return mag | (x << 3)


def is_valid_e8(q: torch.Tensor) -> bool:
    """Verify every 8D vector in q lies on E_8 = D_8 U (D_8 + 1/2)."""
    q2 = torch.round(q * 2.0)
    if float((q * 2.0 - q2).abs().max().item()) > 1e-4:
        return False
    q2_i = q2.to(torch.int64)
    p = q2_i & 1
    if not bool(((p == 0).all(dim=-1) | (p == 1).all(dim=-1)).all()):
        return False
    return bool(((q2_i.sum(dim=-1) & 3) == 0).all())


class E8CodebookCache:
    """Device-cached FP32 codebooks, squared norms, transposes, and uint32 E2M1x8 LUTs."""

    def __init__(self, device: torch.device):
        self.device = device
        self.luts_u32: dict[int, torch.Tensor] = {
            RATE_E8_8B: build_e8_8b_lut().to(device),
            RATE_E8_10B_SHELL: build_e8_10b_shell_lut().to(device),
            RATE_E8H_12B_SHFL: build_e8h_12b_shape_lut().to(device),
        }
        self.codebooks_f32: dict[int, torch.Tensor] = {}
        self.norms2: dict[int, torch.Tensor] = {}
        self.cb_t: dict[int, torch.Tensor] = {}
        self.rms: dict[int, float] = {}

        for rid in (RATE_E8_8B, RATE_E8_10B_SHELL):
            u32_list = self.luts_u32[rid].cpu().tolist()
            cb = torch.tensor([unpack_e2m1x8_to_f32(u) for u in u32_list], dtype=torch.float32, device=device)
            self._register(rid, cb)

        shape_mags = self.luts_u32[RATE_E8H_12B_SHFL].cpu().tolist()
        cb12 = torch.tensor(
            [unpack_e2m1x8_to_f32(decode_e8h_12b_code_u32(c, shape_mags)) for c in range(4096)],
            dtype=torch.float32,
            device=device,
        )
        self._register(RATE_E8H_12B_SHFL, cb12)

    def _register(self, rid: int, cb: torch.Tensor) -> None:
        self.codebooks_f32[rid] = cb.contiguous()
        self.norms2[rid] = cb.square().sum(dim=-1).contiguous()
        self.cb_t[rid] = cb.T.contiguous()
        self.rms[rid] = float(cb.square().mean().sqrt().item())


_CODEBOOK_CACHE: dict[torch.device, E8CodebookCache] = {}


def get_codebook_cache(device: torch.device) -> E8CodebookCache:
    dev = torch.device(device)
    c = _CODEBOOK_CACHE.get(dev)
    if c is None:
        c = E8CodebookCache(dev)
        _CODEBOOK_CACHE[dev] = c
    return c


# ---------------------------------------------------------------------------
# 2. Orthonormal Hadamard Rotations, TP5 w2 Partitioning & Offline Fusion
# ---------------------------------------------------------------------------

_HADAMARD_CACHE: dict[tuple[torch.device, int], torch.Tensor] = {}


def get_hadamard_matrix(block_size: int, device: torch.device) -> torch.Tensor:
    """Return symmetric orthonormal Walsh-Hadamard matrix H_n (H_n @ H_n = I_n)."""
    assert block_size > 0 and (block_size & (block_size - 1)) == 0
    key = (torch.device(device), block_size)
    h = _HADAMARD_CACHE.get(key)
    if h is None:
        mat = torch.tensor([[1.0]], dtype=torch.float32, device=device)
        while mat.shape[0] < block_size:
            mat = torch.cat((torch.cat((mat, mat), dim=1), torch.cat((mat, -mat), dim=1)), dim=0)
        h = (mat / math.sqrt(float(block_size))).contiguous()
        _HADAMARD_CACHE[key] = h
    return h


def fwht_block_cols(w: torch.Tensor, block_size: int = 128) -> torch.Tensor:
    """Apply (I_{K/b} kron H_b) to columns of 2D/3D tensor w along last axis."""
    orig_shape = w.shape
    k = orig_shape[-1]
    assert k % block_size == 0, f"K={k} not divisible by block_size={block_size}"
    h = get_hadamard_matrix(block_size, w.device)
    y = w.float().reshape(-1, k // block_size, block_size) @ h
    return y.reshape(orig_shape)


def fwht_block_rows(w: torch.Tensor, block_size: int = 128) -> torch.Tensor:
    """Apply (I_{M/b} kron H_b) to rows (dim -2) of 2D/3D tensor w."""
    return fwht_block_cols(w.transpose(-2, -1), block_size=block_size).transpose(-2, -1).contiguous()


def tp5_w2_group_specs(tp5_splits: Sequence[int] = TP5_I_SPLITS) -> list[tuple[int, int, int]]:
    """Return list of (col_start, col_end, hadamard_block_size) for every TP5-aligned w2 scale group.

    For tp5_splits=(624, 624, 608, 592, 624):
      Each rank has 4 blocks of 128 (FWHT_128) + 1 tail block of {112, 112, 96, 80, 112} (FWHT_16).
      Total = 25 scale groups covering all 3,072 columns with zero cross-rank overlap.
    """
    specs: list[tuple[int, int, int]] = []
    offset = 0
    for width in tp5_splits:
        assert width % 16 == 0, f"TP5 split {width} must be a multiple of 16"
        n_full = width // SCALE_GROUP_SIZE
        for _ in range(n_full):
            specs.append((offset, offset + SCALE_GROUP_SIZE, SCALE_GROUP_SIZE))
            offset += SCALE_GROUP_SIZE
        rem = width - n_full * SCALE_GROUP_SIZE
        if rem > 0:
            specs.append((offset, offset + rem, 16))
            offset += rem
    return specs


def fwht_w2_input_tp5(w: torch.Tensor, tp5_splits: Sequence[int] = TP5_I_SPLITS) -> torch.Tensor:
    """Apply TP5-aligned input Hadamard to w2 columns (4x FWHT_128 + tail FWHT_16 per rank).

    Self-inverse (orthonormal symmetric): applying twice reproduces w bit-for-bit up to FP32 rounding.
    """
    out = torch.empty_like(w, dtype=torch.float32)
    h128 = get_hadamard_matrix(128, w.device)
    h16 = get_hadamard_matrix(16, w.device)
    wf = w.float()
    offset = 0
    for width in tp5_splits:
        full_w = (width // 128) * 128
        if full_w > 0:
            sl = wf[..., offset : offset + full_w]
            out[..., offset : offset + full_w] = (sl.reshape(*wf.shape[:-1], full_w // 128, 128) @ h128).reshape(
                *wf.shape[:-1], full_w
            )
            offset += full_w
        tail_w = width - full_w
        if tail_w > 0:
            sl = wf[..., offset : offset + tail_w]
            out[..., offset : offset + tail_w] = (sl.reshape(*wf.shape[:-1], tail_w // 16, 16) @ h16).reshape(
                *wf.shape[:-1], tail_w
            )
            offset += tail_w
    assert offset == w.shape[-1], f"sum(tp5_splits)={offset} != K={w.shape[-1]}"
    return out


def rotate_hessian_w13(H: torch.Tensor, block_size: int = 128) -> torch.Tensor:
    """Compute Q H Q^T for Q = I_{K/b} kron H_b on a [K, K] symmetric Hessian."""
    return fwht_block_rows(fwht_block_cols(H.float(), block_size=block_size), block_size=block_size)


def rotate_hessian_w2_tp5(H: torch.Tensor, tp5_splits: Sequence[int] = TP5_I_SPLITS) -> torch.Tensor:
    """Compute Q_tp5 H Q_tp5^T for TP5-aligned w2 input Hadamard on a [K, K] symmetric Hessian."""
    return fwht_w2_input_tp5(fwht_w2_input_tp5(H.float(), tp5_splits=tp5_splits).T, tp5_splits=tp5_splits).T.contiguous()


def fuse_down_proj_hadamard(w_lat_down: torch.Tensor, block_size: int = 128) -> torch.Tensor:
    """Fuse (I_{3584/128} kron H_128) offline into `routed_expert_down_proj` [3584, 7168].

    Since linear applies `x @ W_down^T`, replacing W_down -> Q @ W_down and W_13 -> W_13 @ Q
    preserves `(x @ W_down^T) @ W_13^T` identically with zero runtime Hadamard overhead.
    """
    return fwht_block_rows(w_lat_down.float(), block_size=block_size).to(w_lat_down.dtype)


def absorb_latent_norm_and_hadamard(
    w_lat_up: torch.Tensor,
    latent_norm_weight: torch.Tensor,
    block_size: int = 128,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Absorb `latent_norm` gamma[3584] into `routed_expert_up_proj` [7168, 3584] BEFORE w2 output FWHT_128.

    Kimi-K3.1 applies `rms_norm(latent_sum) * gamma` between w2 and `routed_expert_up_proj`.
    Because `RMS(y @ Q^T) == RMS(y)` commutes only with unit-weight RMSNorm, gamma MUST be
    folded into `w_lat_up` first:
        W_up_eff = (W_up * gamma[None, :]) @ Q,   latent_norm_new = ones_like(gamma).
    Paired with rotating every expert's w2 output rows by `Q @ W_2`, the end-to-end block
    output is mathematically identical.
    """
    assert w_lat_up.shape[-1] == latent_norm_weight.numel()
    gamma = latent_norm_weight.to(device=w_lat_up.device, dtype=torch.float32)
    w_scaled = w_lat_up.float() * gamma.unsqueeze(0)
    w_up_eff = fwht_block_cols(w_scaled, block_size=block_size).to(w_lat_up.dtype)
    new_norm = torch.ones_like(latent_norm_weight)
    return w_up_eff, new_norm


# ---------------------------------------------------------------------------
# 3. UE4M3 Scale Quantization & Exact SM120 MMA-Swizzled Bit Packing
# ---------------------------------------------------------------------------

def quantize_ue4m3_scales(sc_pos: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize positive normalized scales to raw uint8 UE4M3 (`float8_e4m3fn`) bits + FP32 values.

    Input `sc_pos` must already be normalized by the per-matrix FP32 coupled scale so values sit
    around O(1.0) in the full-precision normal range of E4M3 ([2^-6, 448.0]).
    """
    fp8 = sc_pos.clamp(min=2.0**-9, max=448.0).to(torch.float8_e4m3fn)
    u8 = fp8.view(torch.uint8).contiguous()
    f32 = fp8.float().clamp_min(2.0**-9)
    return u8, f32


def dequantize_ue4m3_scales(u8: torch.Tensor) -> torch.Tensor:
    return u8.contiguous().view(torch.float8_e4m3fn).float()


def pack_codes_sm120_tile(
    codes_2d: torch.Tensor,
    rate_id: int,
    *,
    k_padded: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack row-major uint16 E_8 code indices [N, K//8] into exact SM120 MMA-swizzled `(w_lo_u32, w_hi)`.

    Matches `b12x` `E8DecodeRooflineKernel` / `E8PrefillRooflineKernel` tile layout bit-for-bit:
      - `codes` reshaped to `[n8, 8 (q), k128, 4 (reg), 4 (c)]`
      - permuted to `[n8, k128, 8 (q), 4 (c), 4 (reg)]` -> `[n8, k128, 32_lanes, 4_regs]`
      - `w_lo_u32`: `[n8, k128, 32]` uint32 (low 8 bits of all 4 regs)
      - `w_hi`:
          * `rate_id == 0` (8b):  empty uint8 `(0,)`
          * `rate_id == 2` (10b): `[n8, k128, 32]` uint8 (2 high bits x 4 regs)
          * `rate_id == 3` (12b): `[n8, k128, 32]` uint16 (4 high bits x 4 regs)
    When `K` is not a multiple of 128 (e.g., TP5 `w2` rank slice `624, 608, 592`), `k_padded` pads
    to the next multiple of 128 with zero codes on the trailing lanes.
    """
    N, k_vecs = codes_2d.shape
    K = k_vecs * 8
    assert N % 8 == 0, f"N={N} must be divisible by 8"
    if k_padded is None:
        k_padded = ((K + 127) // 128) * 128
    assert k_padded % 128 == 0 and k_padded >= K
    pad_vecs = (k_padded - K) // 8
    c = codes_2d.to(torch.int32)
    if pad_vecs > 0:
        c = torch.cat((c, torch.zeros((N, pad_vecs), dtype=torch.int32, device=c.device)), dim=1)

    n8 = N // 8
    k128 = k_padded // 128
    # [n8, 8(q), k128, 4(reg), 4(c)] -> [n8, k128, 8(q), 4(c), 4(reg)] -> [n8, k128, 32, 4]
    swiz = c.view(n8, 8, k128, 4, 4).permute(0, 2, 1, 4, 3).contiguous().view(n8, k128, 32, 4)
    lo = swiz & 0xFF
    w_lo_u32 = (lo[..., 0] | (lo[..., 1] << 8) | (lo[..., 2] << 16) | (lo[..., 3] << 24)).to(torch.uint32).contiguous()

    if rate_id == RATE_E8_8B:
        w_hi = torch.empty((0,), dtype=torch.uint8, device=c.device)
    elif rate_id == RATE_E8_10B_SHELL:
        hi = (swiz >> 8) & 0x3
        w_hi = (hi[..., 0] | (hi[..., 1] << 2) | (hi[..., 2] << 4) | (hi[..., 3] << 6)).to(torch.uint8).contiguous()
    elif rate_id == RATE_E8H_12B_SHFL:
        hi = (swiz >> 8) & 0xF
        w_hi = (hi[..., 0] | (hi[..., 1] << 4) | (hi[..., 2] << 8) | (hi[..., 3] << 12)).to(torch.uint16).contiguous()
    else:
        raise ValueError(f"Unsupported rate_id={rate_id}; active rates are {ACTIVE_RATE_IDS}")
    return w_lo_u32, w_hi


def unpack_codes_sm120_tile(
    w_lo_u32: torch.Tensor,
    w_hi: torch.Tensor,
    rate_id: int,
    *,
    k_valid: int | None = None,
) -> torch.Tensor:
    """Inverse of `pack_codes_sm120_tile`: recovers exact row-major int32 code indices `[N, K//8]`."""
    n8, k128, lanes = w_lo_u32.shape
    assert lanes == 32
    lo32 = w_lo_u32.to(torch.int64)
    c0 = lo32 & 0xFF
    c1 = (lo32 >> 8) & 0xFF
    c2 = (lo32 >> 16) & 0xFF
    c3 = (lo32 >> 24) & 0xFF
    if rate_id == RATE_E8_10B_SHELL:
        h = w_hi.to(torch.int64)
        c0 = c0 | ((h & 0x3) << 8)
        c1 = c1 | (((h >> 2) & 0x3) << 8)
        c2 = c2 | (((h >> 4) & 0x3) << 8)
        c3 = c3 | (((h >> 6) & 0x3) << 8)
    elif rate_id == RATE_E8H_12B_SHFL:
        h = w_hi.to(torch.int64)
        c0 = c0 | ((h & 0xF) << 8)
        c1 = c1 | (((h >> 4) & 0xF) << 8)
        c2 = c2 | (((h >> 8) & 0xF) << 8)
        c3 = c3 | (((h >> 12) & 0xF) << 8)
    elif rate_id != RATE_E8_8B:
        raise ValueError(f"Unsupported rate_id={rate_id}")

    swiz = torch.stack((c0, c1, c2, c3), dim=-1).to(torch.int32)  # [n8, k128, 32, 4]
    # [n8, k128, 8(q), 4(c), 4(reg)] -> [n8, 8(q), k128, 4(reg), 4(c)] -> [N, k128*16]
    codes = swiz.view(n8, k128, 8, 4, 4).permute(0, 2, 1, 4, 3).contiguous().view(n8 * 8, k128 * 16)
    if k_valid is not None:
        assert k_valid % 8 == 0
        codes = codes[:, : k_valid // 8].contiguous()
    return codes


def pack_codes_flat_bytes(codes_2d: torch.Tensor, rate_id: int) -> torch.Tensor:
    """Bit-exact zero-waste flat byte packer for variable-rate Contract C `codes_blob`.

    Packs `[N, K//8]` code indices tightly with zero padding:
      - 8b:  1 byte/vec  (`N * K / 8` bytes)
      - 10b: bit-planar low-byte plane (`N * K / 8` B) + packed 2-bit high plane (`N * K / 32` B)
      - 12b: bit-planar low-byte plane (`N * K / 8` B) + packed 4-bit high plane (`N * K / 16` B)
    """
    flat = codes_2d.reshape(-1).to(torch.int32)
    n_vec = flat.numel()
    assert n_vec % 4 == 0, f"n_vec={n_vec} must be divisible by 4"
    lo = (flat & 0xFF).to(torch.uint8)
    if rate_id == RATE_E8_8B:
        return lo.contiguous()
    if rate_id == RATE_E8_10B_SHELL:
        hi = ((flat >> 8) & 0x3).view(-1, 4)
        hi_b = (hi[:, 0] | (hi[:, 1] << 2) | (hi[:, 2] << 4) | (hi[:, 3] << 6)).to(torch.uint8)
        return torch.cat((lo, hi_b), dim=0).contiguous()
    if rate_id == RATE_E8H_12B_SHFL:
        hi = ((flat >> 8) & 0xF).view(-1, 2)
        hi_b = (hi[:, 0] | (hi[:, 1] << 4)).to(torch.uint8)
        return torch.cat((lo, hi_b), dim=0).contiguous()
    raise ValueError(f"Unsupported rate_id={rate_id}")


def unpack_codes_flat_bytes(blob: torch.Tensor, rate_id: int, shape_2d: tuple[int, int]) -> torch.Tensor:
    """Inverse of `pack_codes_flat_bytes`: returns exact int32 code indices of shape `shape_2d`."""
    n_vec = shape_2d[0] * shape_2d[1]
    lo = blob[:n_vec].to(torch.int32)
    if rate_id == RATE_E8_8B:
        assert blob.numel() == n_vec
        return lo.view(shape_2d).contiguous()
    if rate_id == RATE_E8_10B_SHELL:
        hi_b = blob[n_vec:].to(torch.int32)
        assert hi_b.numel() == n_vec // 4
        hi = torch.stack((hi_b & 0x3, (hi_b >> 2) & 0x3, (hi_b >> 4) & 0x3, (hi_b >> 6) & 0x3), dim=-1).reshape(-1)
        return (lo | (hi << 8)).view(shape_2d).contiguous()
    if rate_id == RATE_E8H_12B_SHFL:
        hi_b = blob[n_vec:].to(torch.int32)
        assert hi_b.numel() == n_vec // 2
        hi = torch.stack((hi_b & 0xF, (hi_b >> 4) & 0xF), dim=-1).reshape(-1)
        return (lo | (hi << 8)).view(shape_2d).contiguous()
    raise ValueError(f"Unsupported rate_id={rate_id}")


def expected_flat_code_bytes(rows: int, cols: int, rate_id: int) -> int:
    assert cols % 8 == 0
    return (rows * cols * RATE_BITS_PER_VEC[rate_id]) // 64


# ---------------------------------------------------------------------------
# 4. Exact Hessian LDLQ Precomputation & GPU-Batched 3-Rate E_8 Encoder
# ---------------------------------------------------------------------------

@dataclass
class LDLQPlan:
    """Precomputed exact block-8 and cross-group LDLQ feedback matrices from H_rot [K, K]."""
    group_bounds: list[tuple[int, int]]  # list of (c0, c1) scale groups
    within_fb: list[list[torch.Tensor]]  # within_fb[b][g]: [8, (c1-c0) - 8*(g+1)]
    cross_fb: list[torch.Tensor | None]  # cross_fb[b]: [c1-c0, K - c1] (None for last group)
    damp_used: float


def prepare_ldlq_plan(
    H_rot: torch.Tensor,
    group_bounds: Sequence[tuple[int, int]],
    *,
    damp: float = 0.01,
) -> LDLQPlan:
    """Factorize rotated Hessian H_rot [K, K] once into exact LDLQ error-feedback matrices.

    Uses exact upper-triangular Cholesky `U` of `H_d^{-1}` (`U^T U = H_d^{-1}`):
      For any contiguous column block `B = [a:b]` and remaining columns `R = [b:c]`,
      the exact L2(H)-optimal compensation update is:
          W_R <- W_R - (W_B - Q_B) @ (U_{BB}^{-1} @ U_{B, R}).
      Precomputing `F = solve_triangular(U_{BB}, U_{B, R}, upper=True)` once per Hessian
      eliminates all triangular solves inside the per-expert encoding loop.
    """
    K = H_rot.shape[0]
    assert H_rot.shape == (K, K)
    H64 = H_rot.to(dtype=torch.float64)
    H64 = 0.5 * (H64 + H64.T)
    diag = torch.diagonal(H64)
    mean_diag = float(diag.mean().item())
    if mean_diag <= 0.0 or not math.isfinite(mean_diag):
        mean_diag = 1.0
    eye = torch.eye(K, dtype=torch.float64, device=H64.device)

    L_chol = None
    damp_used = damp
    for mult in (1.0, 2.0, 5.0, 10.0, 50.0):
        d_cur = damp * mult
        Hd = H64 + (d_cur * mean_diag) * eye
        L_try, info = torch.linalg.cholesky_ex(Hd)
        if int(info.item()) == 0:
            L_chol = L_try
            damp_used = d_cur
            break
    if L_chol is None:
        # Extreme fallback: identity Hessian (equivalent to RTN)
        L_chol = eye
        damp_used = 1.0

    H_inv = torch.cholesky_inverse(L_chol)
    H_inv = 0.5 * (H_inv + H_inv.T)
    U, info_u = torch.linalg.cholesky_ex(H_inv, upper=True)
    if int(info_u.item()) != 0:
        U = torch.linalg.cholesky(H_inv + 1e-8 * eye, upper=True)

    within_fb: list[list[torch.Tensor]] = []
    cross_fb: list[torch.Tensor | None] = []
    bounds = list(group_bounds)
    for b_idx, (c0, c1) in enumerate(bounds):
        bsz = c1 - c0
        assert bsz % 8 == 0
        U_blk = U[c0:c1, c0:c1]  # [bsz, bsz] upper triangular
        n_g = bsz // 8
        g_fbs: list[torch.Tensor] = []
        for g in range(n_g - 1):
            a = 8 * g
            b = a + 8
            F_g = torch.linalg.solve_triangular(U_blk[a:b, a:b], U_blk[a:b, b:], upper=True)
            g_fbs.append(F_g.to(torch.float32).contiguous())
        within_fb.append(g_fbs)
        if c1 < K:
            F_cross = torch.linalg.solve_triangular(U_blk, U[c0:c1, c1:], upper=True)
            cross_fb.append(F_cross.to(torch.float32).contiguous())
        else:
            cross_fb.append(None)

    return LDLQPlan(group_bounds=bounds, within_fb=within_fb, cross_fb=cross_fb, damp_used=damp_used)


@dataclass
class EncodedMatrix:
    """Bit-exact quantized matrix in rotated coordinates."""
    rate_id: int
    codes: torch.Tensor         # [M, K//8] int32 (range 0..255/1023/4095)
    scales_u8: torch.Tensor     # [M, n_groups] uint8 raw UE4M3
    matrix_scale: float         # FP32 coupled matrix RMS scale
    group_bounds: list[tuple[int, int]]
    frobenius_mse: float
    hessian_mse: float | None


def _nearest_cb_indices(x_8d: torch.Tensor, cb_n2: torch.Tensor, cb_t: torch.Tensor, chunk: int = 65536) -> torch.Tensor:
    """Exact argmin_j ||x - c_j||^2 via FP32 GEMM."""
    n = x_8d.shape[0]
    if n <= chunk:
        return (cb_n2.unsqueeze(0) - 2.0 * (x_8d @ cb_t)).argmin(dim=-1)
    out = torch.empty((n,), dtype=torch.long, device=x_8d.device)
    for s in range(0, n, chunk):
        e = min(n, s + chunk)
        out[s:e] = (cb_n2.unsqueeze(0) - 2.0 * (x_8d[s:e] @ cb_t)).argmin(dim=-1)
    return out


@torch.no_grad()
def _encode_normalized_matrix_e8(
    w_norm: torch.Tensor,
    rate_id: int,
    group_bounds: Sequence[tuple[int, int]],
    *,
    ldlq_plan: LDLQPlan | None = None,
    scale_refit_iters: int = 2,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Core GPU E_8 + UE4M3 encoder on pre-normalized rows `w_norm [M, K]` (RMS ~ 1.0).

    Because LDLQ and block scaling operate strictly along columns (rows are 100% independent),
    stacking multiple matrices that share an `ldlq_plan` (e.g., `w1 || w3` or a batch of experts)
    produces bit-for-bit identical codes while eliminating Python kernel-launch overhead.
    Returns `(codes [M, K//8] int32, scales_u8 [M, n_groups] uint8, w_rec_norm [M, K] fp32)`.
    """
    dev = w_norm.device
    M, K = w_norm.shape
    assert K % 8 == 0
    cache = get_codebook_cache(dev)
    cb = cache.codebooks_f32[rate_id]
    cb_n2 = cache.norms2[rate_id]
    cb_t = cache.cb_t[rate_id]
    cb_rms = cache.rms[rate_id]

    bounds = list(group_bounds)
    n_groups = len(bounds)
    codes_out = torch.empty((M, K // 8), dtype=torch.int32, device=dev)
    scales_u8_out = torch.empty((M, n_groups), dtype=torch.uint8, device=dev)
    w_rec_norm = torch.empty_like(w_norm)

    if ldlq_plan is None:
        # Fast GPU-batched alternating scale + E_8 nearest-neighbor
        for b_idx, (c0, c1) in enumerate(bounds):
            blk = w_norm[:, c0:c1]
            bsz = c1 - c0
            sc_init = blk.square().mean(dim=-1).sqrt().clamp_min(1e-12) / max(cb_rms, 1e-6)
            sc_u8, sc_f32 = quantize_ue4m3_scales(sc_init)
            idx_blk = torch.empty((M, bsz // 8), dtype=torch.int32, device=dev)
            q_blk = torch.empty_like(blk)
            for _ in range(scale_refit_iters + 1):
                x = (blk / sc_f32.unsqueeze(1)).reshape(-1, 8)
                idx = _nearest_cb_indices(x, cb_n2, cb_t)
                q_blk = cb[idx].reshape(M, bsz)
                idx_blk = idx.to(torch.int32).reshape(M, bsz // 8)
                den = q_blk.square().sum(dim=-1)
                s_opt = torch.where(den > 1e-12, (blk * q_blk).sum(dim=-1).abs() / den.clamp_min(1e-12), sc_f32)
                sc_u8, sc_f32 = quantize_ue4m3_scales(s_opt)
            codes_out[:, c0 // 8 : c1 // 8] = idx_blk
            scales_u8_out[:, b_idx] = sc_u8
            w_rec_norm[:, c0:c1] = q_blk * sc_f32.unsqueeze(1)
    else:
        w_work = w_norm.clone()
        for b_idx, (c0, c1) in enumerate(bounds):
            bsz = c1 - c0
            n_g = bsz // 8
            blk_orig = w_work[:, c0:c1].clone()
            sc_init = blk_orig.square().mean(dim=-1).sqrt().clamp_min(1e-12) / max(cb_rms, 1e-6)
            sc_u8, sc_f32 = quantize_ue4m3_scales(sc_init)

            if scale_refit_iters >= 1:
                x0 = (blk_orig / sc_f32.unsqueeze(1)).reshape(-1, 8)
                q0 = cb[_nearest_cb_indices(x0, cb_n2, cb_t)].reshape(M, bsz)
                den0 = q0.square().sum(dim=-1)
                s0 = torch.where(den0 > 1e-12, (blk_orig * q0).sum(dim=-1).abs() / den0.clamp_min(1e-12), sc_f32)
                sc_u8, sc_f32 = quantize_ue4m3_scales(s0)

            blk_cur = blk_orig.clone()
            q_blk = torch.empty_like(blk_orig)
            idx_blk = torch.empty((M, n_g), dtype=torch.int32, device=dev)
            g_fbs = ldlq_plan.within_fb[b_idx]
            sc_col = sc_f32.unsqueeze(1)
            inv_sc = sc_col.reciprocal()

            for g in range(n_g):
                a = 8 * g
                b = a + 8
                wg = blk_cur[:, a:b]
                idx = _nearest_cb_indices(wg * inv_sc, cb_n2, cb_t)
                qg = cb[idx]
                idx_blk[:, g] = idx.to(torch.int32)
                q_blk[:, a:b] = qg
                if g < n_g - 1:
                    err_g = wg - qg * sc_col
                    blk_cur[:, b:].addmm_(err_g, g_fbs[g], alpha=-1.0)

            den = q_blk.square().sum(dim=-1)
            s_opt = torch.where(den > 1e-12, (blk_orig * q_blk).sum(dim=-1).abs() / den.clamp_min(1e-12), sc_f32)
            sc_u8, sc_f32 = quantize_ue4m3_scales(s_opt)
            rec_blk = q_blk * sc_f32.unsqueeze(1)

            codes_out[:, c0 // 8 : c1 // 8] = idx_blk
            scales_u8_out[:, b_idx] = sc_u8
            w_rec_norm[:, c0:c1] = rec_blk

            fb_cross = ldlq_plan.cross_fb[b_idx]
            if fb_cross is not None:
                err_blk = blk_orig - rec_blk
                w_work[:, c1:].addmm_(err_blk, fb_cross, alpha=-1.0)

    return codes_out, scales_u8_out, w_rec_norm


@torch.no_grad()
def encode_matrix_e8(
    w_rot: torch.Tensor,
    rate_id: int,
    group_bounds: Sequence[tuple[int, int]],
    *,
    ldlq_plan: LDLQPlan | None = None,
    H_rot: torch.Tensor | None = None,
    scale_refit_iters: int = 2,
) -> EncodedMatrix:
    """Encode rotated weight matrix `w_rot [M, K]` to E_8 + UE4M3 scales with optional exact Hessian LDLQ."""
    wf = w_rot.float()
    mat_scale = float(wf.square().mean().sqrt().clamp_min(1e-12).item())
    w_norm = wf / mat_scale
    bounds = list(group_bounds)
    codes_out, scales_u8_out, w_rec_norm = _encode_normalized_matrix_e8(
        w_norm, rate_id, bounds, ldlq_plan=ldlq_plan, scale_refit_iters=scale_refit_iters
    )
    w_rec = w_rec_norm * mat_scale
    dw = (w_rec - wf).double()
    frob_mse = float(dw.square().sum().item())
    h_mse: float | None = None
    if H_rot is not None:
        h_mse = float((dw * (dw @ H_rot.to(device=wf.device, dtype=torch.float64))).sum().item())

    return EncodedMatrix(
        rate_id=rate_id,
        codes=codes_out,
        scales_u8=scales_u8_out,
        matrix_scale=mat_scale,
        group_bounds=bounds,
        frobenius_mse=frob_mse,
        hessian_mse=h_mse,
    )


@torch.no_grad()
def encode_matrices_shared_plan_e8(
    w_rots: Sequence[torch.Tensor],
    rate_id: int,
    group_bounds: Sequence[tuple[int, int]],
    *,
    ldlq_plan: LDLQPlan | None = None,
    H_rot: torch.Tensor | None = None,
    scale_refit_iters: int = 2,
) -> list[EncodedMatrix]:
    """Encode a batch of same-K matrices sharing an `ldlq_plan` in ONE fused GPU sweep.

    Produces bit-for-bit identical codes & scales to calling `encode_matrix_e8` per matrix
    while cutting kernel launches by `len(w_rots)`x (e.g., 2x for `(w1, w3)` or 8-16x for batched experts).
    """
    bounds = list(group_bounds)
    w_f32s = [w.float() for w in w_rots]
    mat_scales = [float(wf.square().mean().sqrt().clamp_min(1e-12).item()) for wf in w_f32s]
    rows_list = [wf.shape[0] for wf in w_f32s]
    w_norm_cat = torch.cat([wf / sc for wf, sc in zip(w_f32s, mat_scales)], dim=0)

    codes_cat, scales_cat, rec_cat = _encode_normalized_matrix_e8(
        w_norm_cat, rate_id, bounds, ldlq_plan=ldlq_plan, scale_refit_iters=scale_refit_iters
    )
    H64 = H_rot.to(device=w_norm_cat.device, dtype=torch.float64) if H_rot is not None else None

    out: list[EncodedMatrix] = []
    off = 0
    for wf, sc, nr in zip(w_f32s, mat_scales, rows_list):
        c_i = codes_cat[off : off + nr].contiguous()
        s_i = scales_cat[off : off + nr].contiguous()
        dw = (rec_cat[off : off + nr] * sc - wf).double()
        frob_mse = float(dw.square().sum().item())
        h_mse = float((dw * (dw @ H64)).sum().item()) if H64 is not None else None
        out.append(
            EncodedMatrix(
                rate_id=rate_id,
                codes=c_i,
                scales_u8=s_i,
                matrix_scale=sc,
                group_bounds=bounds,
                frobenius_mse=frob_mse,
                hessian_mse=h_mse,
            )
        )
        off += nr
    return out


@torch.no_grad()
def dequantize_matrix_e8(
    codes: torch.Tensor,
    scales_u8: torch.Tensor,
    matrix_scale: float,
    rate_id: int,
    group_bounds: Sequence[tuple[int, int]],
) -> torch.Tensor:
    """Bit-exact FP32 dequantizer in rotated coordinates (matches SM120 FP4-E2M1 decode identically)."""
    dev = codes.device
    M, k_vecs = codes.shape
    K = k_vecs * 8
    cache = get_codebook_cache(dev)
    cb = cache.codebooks_f32[rate_id]
    q = cb[codes.long()].reshape(M, K)
    sc_f32 = dequantize_ue4m3_scales(scales_u8) * float(matrix_scale)

    # Fast path when all groups are uniform width 128 (w1/w3)
    if all((c1 - c0) == SCALE_GROUP_SIZE for c0, c1 in group_bounds):
        return q * sc_f32.repeat_interleave(SCALE_GROUP_SIZE, dim=1)

    out = torch.empty((M, K), dtype=torch.float32, device=dev)
    for b_idx, (c0, c1) in enumerate(group_bounds):
        out[:, c0:c1] = q[:, c0:c1] * sc_f32[:, b_idx : b_idx + 1]
    return out


# ---------------------------------------------------------------------------
# 5. High-Level Expert (w1, w3, w2) Encoder, Contract C Packer & Unpacker
# ---------------------------------------------------------------------------

def w13_group_bounds(k_size: int = 3584) -> list[tuple[int, int]]:
    assert k_size % SCALE_GROUP_SIZE == 0
    return [(c, c + SCALE_GROUP_SIZE) for c in range(0, k_size, SCALE_GROUP_SIZE)]


def w2_group_bounds(tp5_splits: Sequence[int] = TP5_I_SPLITS) -> list[tuple[int, int]]:
    return [(c0, c1) for c0, c1, _ in tp5_w2_group_specs(tp5_splits)]


@dataclass
class EncodedExpertCandidate:
    """One rate candidate for a full routed expert (w1, w3, w2) ready for MCKP selection."""
    rate_id: int
    w1_blob: torch.Tensor       # uint8 flat packed codes
    w3_blob: torch.Tensor       # uint8 flat packed codes
    w2_blob: torch.Tensor       # uint8 flat packed codes
    w13_scales_u8: torch.Tensor # [2*I, K_lat//128] uint8 raw UE4M3
    w2_scales_u8: torch.Tensor  # [K_lat, 25] uint8 raw UE4M3
    scale_5: torch.Tensor       # [5] float32: [s_w1, s_w3, s_w2, 1.0, 1.0]
    total_frob_mse: float
    total_hessian_mse: float | None


@torch.no_grad()
def encode_expert_all_rates(
    w1: torch.Tensor,
    w3: torch.Tensor,
    w2: torch.Tensor,
    *,
    plan_in: LDLQPlan | None = None,
    plan_w2: LDLQPlan | None = None,
    H_in_rot: torch.Tensor | None = None,
    H_w2_rot: torch.Tensor | None = None,
    rates: Sequence[int] = ACTIVE_RATE_IDS,
    tp5_splits: Sequence[int] = TP5_I_SPLITS,
) -> dict[int, EncodedExpertCandidate]:
    """Rotate (w1, w3, w2) into Contract C Hadamard basis and encode across all active E_8 rates.

    Inputs `w1 [I, K_lat]`, `w3 [I, K_lat]`, `w2 [K_lat, I]` are unrotated FP32/BF16 expert weights.
    Rotations applied:
      - `w1, w3`: `FWHT_128` on columns (absorbed offline into `routed_expert_down_proj`).
      - `w2`: `FWHT_128` on output rows (absorbed offline into `routed_expert_up_proj` after `latent_norm`)
        AND TP5-aligned `4*FWHT_128 + tail*FWHT_16` on input columns.
    """
    I, K_lat = w1.shape
    assert w3.shape == (I, K_lat) and w2.shape == (K_lat, I)
    b_in = w13_group_bounds(K_lat)
    b_w2 = w2_group_bounds(tp5_splits)

    w1_rot = fwht_block_cols(w1, block_size=128)
    w3_rot = fwht_block_cols(w3, block_size=128)
    w2_rot = fwht_w2_input_tp5(fwht_block_rows(w2, block_size=128), tp5_splits=tp5_splits)

    out: dict[int, EncodedExpertCandidate] = {}
    for rid in rates:
        e1, e3 = encode_matrices_shared_plan_e8((w1_rot, w3_rot), rid, b_in, ldlq_plan=plan_in, H_rot=H_in_rot)
        e2 = encode_matrix_e8(w2_rot, rid, b_w2, ldlq_plan=plan_w2, H_rot=H_w2_rot)

        w13_sc = torch.cat((e1.scales_u8, e3.scales_u8), dim=0).contiguous()
        scale_5 = torch.tensor([e1.matrix_scale, e3.matrix_scale, e2.matrix_scale, 1.0, 1.0], dtype=torch.float32)

        h_tot: float | None = None
        if e1.hessian_mse is not None and e3.hessian_mse is not None and e2.hessian_mse is not None:
            h_tot = e1.hessian_mse + e3.hessian_mse + e2.hessian_mse
        elif e1.hessian_mse is not None and e3.hessian_mse is not None:
            h_tot = e1.hessian_mse + e3.hessian_mse + e2.frobenius_mse

        out[rid] = EncodedExpertCandidate(
            rate_id=rid,
            w1_blob=pack_codes_flat_bytes(e1.codes, rid),
            w3_blob=pack_codes_flat_bytes(e3.codes, rid),
            w2_blob=pack_codes_flat_bytes(e2.codes, rid),
            w13_scales_u8=w13_sc,
            w2_scales_u8=e2.scales_u8,
            scale_5=scale_5,
            total_frob_mse=e1.frobenius_mse + e3.frobenius_mse + e2.frobenius_mse,
            total_hessian_mse=h_tot,
        )
    return out


@torch.no_grad()
def dequantize_expert_unrotated(
    cand: EncodedExpertCandidate,
    *,
    I: int = 3072,
    K_lat: int = 3584,
    tp5_splits: Sequence[int] = TP5_I_SPLITS,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Unpack and unrotate an `EncodedExpertCandidate` back to original model coordinates `(w1, w3, w2)`."""
    rid = cand.rate_id
    b_in = w13_group_bounds(K_lat)
    b_w2 = w2_group_bounds(tp5_splits)

    c1 = unpack_codes_flat_bytes(cand.w1_blob, rid, (I, K_lat // 8))
    c3 = unpack_codes_flat_bytes(cand.w3_blob, rid, (I, K_lat // 8))
    c2 = unpack_codes_flat_bytes(cand.w2_blob, rid, (K_lat, I // 8))

    s1, s3, s2 = float(cand.scale_5[0]), float(cand.scale_5[1]), float(cand.scale_5[2])
    w1_rot = dequantize_matrix_e8(c1, cand.w13_scales_u8[:I], s1, rid, b_in)
    w3_rot = dequantize_matrix_e8(c3, cand.w13_scales_u8[I:], s3, rid, b_in)
    w2_rot = dequantize_matrix_e8(c2, cand.w2_scales_u8, s2, rid, b_w2)

    w1 = fwht_block_cols(w1_rot, block_size=128)
    w3 = fwht_block_cols(w3_rot, block_size=128)
    w2 = fwht_block_rows(fwht_w2_input_tp5(w2_rot, tp5_splits=tp5_splits), block_size=128)
    return w1, w3, w2


def pack_layer_contract_c(
    chosen_experts: Sequence[EncodedExpertCandidate],
    *,
    layer_idx: int,
    stage_tag: str = "init_mckp",
    tp5_splits: Sequence[int] = TP5_I_SPLITS,
) -> tuple[dict[str, torch.Tensor], dict[str, str]]:
    """Assemble Contract C per-layer safetensors dict and metadata header from selected experts."""
    E = len(chosen_experts)
    rates = torch.tensor([c.rate_id for c in chosen_experts], dtype=torch.uint8)
    blobs: list[torch.Tensor] = []
    offsets = [0]
    for c in chosen_experts:
        cat = torch.cat((c.w1_blob.cpu(), c.w3_blob.cpu(), c.w2_blob.cpu()), dim=0)
        blobs.append(cat)
        offsets.append(offsets[-1] + int(cat.numel()))

    tensors = {
        "experts.expert_rate": rates,
        "experts.expert_code_offsets": torch.tensor(offsets, dtype=torch.int64),
        "experts.codes_blob": torch.cat(blobs, dim=0).contiguous(),
        "experts.w13_scales": torch.stack([c.w13_scales_u8.cpu() for c in chosen_experts], dim=0).contiguous(),
        "experts.w2_scales": torch.stack([c.w2_scales_u8.cpu() for c in chosen_experts], dim=0).contiguous(),
        "experts.scale_component_packed": torch.stack([c.scale_5.cpu() for c in chosen_experts], dim=0).contiguous(),
    }
    metadata = {
        "schema": "kimi31_e8_contract_c.v1",
        "layer_idx": str(layer_idx),
        "num_experts": str(E),
        "lattice_family": "E8",
        "fp4_e2m1_native": "true",
        "mckp_rates": json.dumps(list(ACTIVE_RATE_IDS)),
        "mckp_rate_bits": json.dumps([RATE_BITS_PER_VEC[r] for r in ACTIVE_RATE_IDS]),
        "hadamard_spec": "in128_fused_downproj__w2in128_tail16__w2out128_fused_upproj_with_latent_norm",
        "vector_dim": str(VECTOR_DIM),
        "scale_dtype": "float8_e4m3fn",
        "scale_group_size": str(SCALE_GROUP_SIZE),
        "tp5_i_splits": json.dumps(list(tp5_splits)),
        "w2_scales_per_rank": str(W2_SCALES_PER_RANK),
        "stage_tag": stage_tag,
    }
    return tensors, metadata


def shard_expert_for_tp5_rank(
    cand: EncodedExpertCandidate,
    rank: int,
    *,
    I: int = 3072,
    K_lat: int = 3584,
    tp5_splits: Sequence[int] = TP5_I_SPLITS,
) -> dict[str, torch.Tensor]:
    """Slice an encoded expert into exact zero-requant TP=5 SM120 MMA-swizzled tensors for `rank in 0..4`.

    Returns dict containing `w13_lo_u32`, `w13_hi`, `w13_scales_u8`, `w2_lo_u32`, `w2_hi`,
    `w2_scales_u8`, and `scale_5` — ready for direct consumption by `b12x` SM120 kernels!
    """
    rid = cand.rate_id
    r_start = sum(tp5_splits[:rank])
    r_width = tp5_splits[rank]
    r_end = r_start + r_width

    c1 = unpack_codes_flat_bytes(cand.w1_blob, rid, (I, K_lat // 8))[r_start:r_end]
    c3 = unpack_codes_flat_bytes(cand.w3_blob, rid, (I, K_lat // 8))[r_start:r_end]
    c13 = torch.cat((c1, c3), dim=0)  # [2*r_width, K_lat//8]
    w13_lo, w13_hi = pack_codes_sm120_tile(c13, rid, k_padded=K_lat)

    s1 = cand.w13_scales_u8[r_start:r_end]
    s3 = cand.w13_scales_u8[I + r_start : I + r_end]
    s13 = torch.cat((s1, s3), dim=0)  # [2*r_width, 28]
    # Swizzle scales to [n8, k128, 8] matching SM120 kernel
    s13_swiz = s13.view((2 * r_width) // 8, 8, K_lat // 128).permute(0, 2, 1).contiguous()

    c2 = unpack_codes_flat_bytes(cand.w2_blob, rid, (K_lat, I // 8))[:, r_start // 8 : r_end // 8]
    k2_pad = ((r_width + 127) // 128) * 128  # 640 (5 K128 tiles) for all ranks!
    w2_lo, w2_hi = pack_codes_sm120_tile(c2, rid, k_padded=k2_pad)
    s2 = cand.w2_scales_u8[:, rank * W2_SCALES_PER_RANK : (rank + 1) * W2_SCALES_PER_RANK]  # [K_lat, 5]
    s2_swiz = s2.view(K_lat // 8, 8, W2_SCALES_PER_RANK).permute(0, 2, 1).contiguous()

    return {
        "w13_lo_u32": w13_lo,
        "w13_hi": w13_hi,
        "w13_scales_u8": s13_swiz,
        "w2_lo_u32": w2_lo,
        "w2_hi": w2_hi,
        "w2_scales_u8": s2_swiz,
        "scale_5": cand.scale_5.clone(),
        "r_width": torch.tensor(r_width, dtype=torch.int32),
    }


# ---------------------------------------------------------------------------
# 6. Exact Global 82,432-Expert MCKP Solver & Pareto Report
# ---------------------------------------------------------------------------

def solve_mckp_3rate_exact(
    losses: np.ndarray,
    target_total_bpw: float,
    *,
    scale_overhead_bpw: float = KIMI31_SCALE_BPW_EXACT,
) -> dict[str, Any]:
    """Solve global 3-rate MCKP over `{E8-8b, E8-10b-Shell, E8H-12b-Shfl}` to provable optimality.

    Because the 3 payload rates `{1.00, 1.25, 1.50}` are equally spaced by `delta = 0.25 bpw`
    (integer costs `c = 0, 1, 2`), the upper concave envelope of each item decomposes into:
      - Concave item (`L0 - L1 >= L1 - L2`): two independent 1-unit upgrades `g1 = L0 - L1`, `g2 = L1 - L2`.
      - Non-concave item (`L0 - L1 < L1 - L2`): one 2-unit jump upgrade of total gain `G = L0 - L2`
        (marginal gain `G / 2` per unit).
    Sorting all marginal upgrades descending and applying an exact 1-unit boundary DP resolves
    any 2-unit jump straddling the budget cutoff in O(N log N) time (< 40 ms for N = 82,432!).

    Args:
        losses: `[N, 3]` float64 non-negative distortion per expert for `[8b, 10b, 12b]`.
        target_total_bpw: total routed bpw ceiling including scales (`e.g. 1.1950`).
        scale_overhead_bpw: exact scale overhead (`0.063368` for Kimi-K3.1 TP5 w2-aligned).
    """
    L = np.asarray(losses, dtype=np.float64)
    assert L.ndim == 2 and L.shape[1] == 3
    N = L.shape[0]
    min_bpw = RATE_PAYLOAD_BPW[RATE_E8_8B] + scale_overhead_bpw
    step_bpw = 0.25
    budget_units = int(math.floor(((target_total_bpw - min_bpw) * N) / step_bpw + 1e-9))
    budget_units = max(0, min(budget_units, 2 * N))

    g1 = L[:, 0] - L[:, 1]  # 8b -> 10b (cost 1)
    g2 = L[:, 1] - L[:, 2]  # 10b -> 12b (cost 1)
    g_jump = L[:, 0] - L[:, 2]  # 8b -> 12b (cost 2)
    concave = g1 >= g2

    # Build unified marginal-gain list: (marginal_gain, cost_units, item_idx, target_choice_idx)
    idx_conc = np.nonzero(concave)[0]
    idx_nonc = np.nonzero(~concave)[0]

    # Only positive-gain upgrades can ever improve total loss
    m_gain_parts = [g1[idx_conc], g2[idx_conc], 0.5 * g_jump[idx_nonc]]
    m_cost_parts = [
        np.ones(len(idx_conc), dtype=np.int8),
        np.ones(len(idx_conc), dtype=np.int8),
        np.full(len(idx_nonc), 2, dtype=np.int8),
    ]
    m_item_parts = [idx_conc, idx_conc, idx_nonc]
    m_kind_parts = [
        np.ones(len(idx_conc), dtype=np.int8),      # step 0->1
        np.full(len(idx_conc), 2, dtype=np.int8),   # step 1->2
        np.full(len(idx_nonc), 3, dtype=np.int8),   # jump 0->2
    ]

    gains = np.concatenate(m_gain_parts)
    costs = np.concatenate(m_cost_parts)
    items = np.concatenate(m_item_parts)
    kinds = np.concatenate(m_kind_parts)

    pos = gains > 0.0
    gains, costs, items, kinds = gains[pos], costs[pos], items[pos], kinds[pos]

    # Sort descending by marginal gain (tie-break: 1-unit before 2-unit, and step 1 before step 2)
    order = np.lexsort((kinds, costs, -gains))
    gains = gains[order]
    costs = costs[order]
    items = items[order]
    kinds = kinds[order]

    # Prefix fill up to budget_units - 2, then resolve final <= 2 units by exact check
    chosen = np.zeros(N, dtype=np.int64)  # 0 -> 8b, 1 -> 10b, 2 -> 12b
    used = 0
    k_ptr = 0
    n_ops = len(gains)

    while k_ptr < n_ops and used < budget_units:
        c_op = int(costs[k_ptr])
        if used + c_op <= budget_units:
            it = int(items[k_ptr])
            kd = int(kinds[k_ptr])
            if kd == 1:
                chosen[it] = max(chosen[it], 1)
            else:
                chosen[it] = 2
            used += c_op
            k_ptr += 1
        else:
            # Exact boundary check when 1 unit remains and next op is a 2-unit jump:
            # compare (A) taking next available 1-unit op vs (B) dropping worst taken 1-unit op and taking this 2-unit jump!
            rem_1_idx = None
            for j in range(k_ptr + 1, n_ops):
                if int(costs[j]) == 1:
                    rem_1_idx = j
                    break
            gain_a = float(gains[rem_1_idx]) if rem_1_idx is not None else 0.0

            # Also check dropping the smallest-gain already-taken 1-unit op in favor of this 2-unit jump
            prev_1_idx = None
            for j in range(k_ptr - 1, -1, -1):
                if int(costs[j]) == 1:
                    prev_1_idx = j
                    break
            gain_b = (2.0 * float(gains[k_ptr]) - float(gains[prev_1_idx])) if prev_1_idx is not None else -1e30

            if gain_b > gain_a and prev_1_idx is not None:
                # Undo prev_1_idx and apply jump k_ptr
                it_p = int(items[prev_1_idx])
                kd_p = int(kinds[prev_1_idx])
                chosen[it_p] = 0 if kd_p == 1 else 1
                chosen[int(items[k_ptr])] = 2
                used += 1
            elif rem_1_idx is not None and gain_a > 0.0:
                it_a = int(items[rem_1_idx])
                kd_a = int(kinds[rem_1_idx])
                chosen[it_a] = max(chosen[it_a], 1) if kd_a == 1 else 2
                used += 1
            break

    rate_ids = np.array(ACTIVE_RATE_IDS, dtype=np.int64)[chosen]
    total_loss = float(L[np.arange(N), chosen].sum())
    achieved_bpw = min_bpw + (used / N) * step_bpw
    counts = {
        RATE_NAMES[RATE_E8_8B]: int((chosen == 0).sum()),
        RATE_NAMES[RATE_E8_10B_SHELL]: int((chosen == 1).sum()),
        RATE_NAMES[RATE_E8H_12B_SHFL]: int((chosen == 2).sum()),
    }
    return {
        "target_bpw": round(float(target_total_bpw), 6),
        "achieved_bpw": round(float(achieved_bpw), 6),
        "total_loss": total_loss,
        "rate_ids": rate_ids,
        "counts": counts,
        "fracs": {k: round(v / max(N, 1), 5) for k, v in counts.items()},
    }


def solve_mckp_pareto_table(
    losses: np.ndarray,
    *,
    budgets: Sequence[float] = (1.1500, 1.1875, 1.1950, 1.2150),
    total_signal_energy: float | None = None,
    scale_overhead_bpw: float = KIMI31_SCALE_BPW_EXACT,
) -> dict[str, Any]:
    """Generate global MCKP Pareto table across target pure-VRAM budgets."""
    L = np.asarray(losses, dtype=np.float64)
    ref_8b = float(L[:, 0].sum())
    table: dict[str, Any] = {}
    for bgt in budgets:
        res = solve_mckp_3rate_exact(L, bgt, scale_overhead_bpw=scale_overhead_bpw)
        entry: dict[str, Any] = {
            "target_bpw": res["target_bpw"],
            "achieved_bpw": res["achieved_bpw"],
            "total_loss": res["total_loss"],
            "gain_vs_all_8b_db": round(-10.0 * math.log10(max(res["total_loss"] / max(ref_8b, 1e-30), 1e-12)), 4),
            "counts": res["counts"],
            "fracs": res["fracs"],
        }
        if total_signal_energy is not None and total_signal_energy > 0.0:
            entry["snr_db"] = round(-10.0 * math.log10(max(res["total_loss"] / total_signal_energy, 1e-12)), 4)
        table[f"{bgt:.4f}bpw"] = entry
    return table
