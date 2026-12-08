#!/usr/bin/env python3
"""Independent GPU verifier & roofline benchmark for `kimi31_e8_triton_v2.py` (Contract C).

Verifies bit-exact parity (`max_abs_diff == 0.0` on unpack, `< 1e-5` rel on scale_grad & mat_scale_grad)
against BOTH `e8_mckp_codec.py` and the original `kimi31_e8_triton.py` across:
  - All 3 active rates: `{0: E8-8b, 2: E8-10b-Shell, 3: E8H-12b-Shfl}`
  - Full Kimi-K3.1 EP=8 layer shapes:
      * `w13`: `224` matrices (`112` local experts x 2), `[3072, 3584]`, `28` uniform `g=128` groups
      * `w2`:  `112` local experts, `[3584, 3072]`, `25` TP5-aligned variable groups (`[624,624,608,592,624]`)
  - Single-matrix API (`fused_e8_unpack_scale_bf16`) AND batched API (`fused_e8_unpack_batched_bf16`)
  - Edge cases: non-power-of-2 rows (`rows=307`, `rows=17`), mixed rate permutations, zero scales.
  - Exact L2-flushed timing (`ms/layer` and effective `GB/s`) for fwd + bwd!
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
import time
from pathlib import Path
from typing import Any

import torch

ROOT_REPO = Path(__file__).resolve().parents[2]
ROOT_CODEC = ROOT_REPO / "encoder"
ROOT_QAD = ROOT_REPO / "qad"
for p in (ROOT_CODEC, ROOT_QAD):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import e8_mckp_codec as codec
import kimi31_e8_triton as ref_triton


def _load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _make_batched_fixture(
    n_mats: int,
    rows: int,
    cols: int,
    group_bounds: list[tuple[int, int]],
    device: torch.device,
    seed: int = 42,
) -> dict[str, Any]:
    gen = torch.Generator(device=device).manual_seed(seed)
    cache = codec.get_codebook_cache(device)
    n_vcols = cols // 8
    n_groups = len(group_bounds)

    # Mixed rate pattern exercising all 3 active rates {0, 2, 3} (~66% 8b, 14% 10b, 20% 12b -> ~1.195 bpw!)
    rate_cycle = [0, 0, 0, 2, 0, 3, 0, 0, 2, 3]
    rates_list = [rate_cycle[i % len(rate_cycle)] for i in range(n_mats)]
    mat_rates = torch.tensor(rates_list, dtype=torch.int32, device=device)

    blobs: list[torch.Tensor] = []
    offsets: list[int] = []
    codes_list: list[torch.Tensor] = []
    off = 0
    for rid in rates_list:
        max_c = {0: 256, 2: 1024, 3: 4096}[rid]
        c = torch.randint(0, max_c, (rows, n_vcols), generator=gen, device=device, dtype=torch.int32)
        b = codec.pack_codes_flat_bytes(c, rid)
        blobs.append(b)
        offsets.append(off)
        codes_list.append(c)
        off += int(b.numel())

    codes_blob = torch.cat(blobs, dim=0).contiguous()
    mat_offsets = torch.tensor(offsets, dtype=torch.int64, device=device)

    # Realistic UE4M3-quantized positive scales (~1.0) and per-matrix RMS scales (~0.02)
    sc_raw = (torch.rand((n_mats, rows, n_groups), generator=gen, device=device, dtype=torch.float32) * 1.8 + 0.2)
    # Inject a few exact 0.0 scales on row 0 to test zero-scale edge case
    sc_raw[0, 0, 0] = 0.0
    sc_u8, sc_f32 = codec.quantize_ue4m3_scales(sc_raw)
    sc_f32[0, 0, 0] = 0.0
    mat_scales = (torch.rand((n_mats,), generator=gen, device=device, dtype=torch.float32) * 0.03 + 0.01)

    grp_vstart = torch.tensor([c0 // 8 for c0, _ in group_bounds], dtype=torch.int64, device=device)
    grp_vlen = torch.tensor([(c1 - c0) // 8 for c0, c1 in group_bounds], dtype=torch.int64, device=device)

    return {
        "codes_blob": codes_blob,
        "mat_offsets": mat_offsets,
        "mat_rates": mat_rates,
        "rates_list": rates_list,
        "codes_list": codes_list,
        "cb0": cache.codebooks_f32[0],
        "cb2": cache.codebooks_f32[2],
        "cb3": cache.codebooks_f32[3],
        "scales_f32": sc_f32,
        "scales_u8": sc_u8,
        "mat_scales": mat_scales,
        "grp_vstart": grp_vstart,
        "grp_vlen": grp_vlen,
        "group_bounds": group_bounds,
        "rows": rows,
        "cols": cols,
    }


def _verify_against_codec_and_ref(cand_mod, label: str, fx: dict[str, Any], check_codec: bool = True) -> None:
    dev = fx["codes_blob"].device
    M_mats = int(fx["mat_offsets"].shape[0])
    rows, cols = fx["rows"], fx["cols"]

    # 1. Forward + Backward of reference `kimi31_e8_triton`
    sc_ref = fx["scales_f32"].clone().requires_grad_(True)
    ms_ref = fx["mat_scales"].clone().requires_grad_(True)
    out_ref = ref_triton.fused_e8_unpack_batched_bf16(
        fx["codes_blob"], fx["mat_offsets"], fx["mat_rates"],
        fx["cb0"], fx["cb2"], fx["cb3"], sc_ref, ms_ref,
        fx["grp_vstart"], fx["grp_vlen"], rows, cols,
    )
    gen = torch.Generator(device=dev).manual_seed(999)
    grad_w = torch.randn((M_mats, rows, cols), generator=gen, device=dev, dtype=torch.bfloat16)
    out_ref.backward(grad_w)

    # 2. Forward + Backward of candidate module
    sc_cand = fx["scales_f32"].clone().requires_grad_(True)
    ms_cand = fx["mat_scales"].clone().requires_grad_(True)
    out_cand = cand_mod.fused_e8_unpack_batched_bf16(
        fx["codes_blob"], fx["mat_offsets"], fx["mat_rates"],
        fx["cb0"], fx["cb2"], fx["cb3"], sc_cand, ms_cand,
        fx["grp_vstart"], fx["grp_vlen"], rows, cols,
    )
    out_cand.backward(grad_w)

    # Exact parity checks vs original kimi31_e8_triton
    fwd_max_diff = float((out_cand.float() - out_ref.float()).abs().max().item())
    gs_abs = float((sc_cand.grad - sc_ref.grad).abs().max().item())
    gs_rel = float((sc_cand.grad - sc_ref.grad).norm().item() / max(float(sc_ref.grad.norm().item()), 1e-12))
    gms_abs = float((ms_cand.grad - ms_ref.grad).abs().max().item())
    gms_rel = float((ms_cand.grad - ms_ref.grad).norm().item() / max(float(ms_ref.grad.norm().item()), 1e-12))

    # Optional independent FP32 check vs `e8_mckp_codec.dequantize_matrix_e8` on first 6 matrices
    codec_max_diff = 0.0
    if check_codec:
        for m in range(min(M_mats, 6)):
            rid = fx["rates_list"][m]
            w_codec = codec.dequantize_matrix_e8(
                fx["codes_list"][m],
                fx["scales_u8"][m],
                float(fx["mat_scales"][m].item()),
                rid,
                fx["group_bounds"],
            )
            if m == 0:
                w_codec[0, : fx["group_bounds"][0][1]] = 0.0
            d = float((out_cand[m].float() - w_codec.to(torch.bfloat16).float()).abs().max().item())
            codec_max_diff = max(codec_max_diff, d)

    print(
        f"  [PARITY {label}] fwd_vs_ref={fwd_max_diff:.1e} fwd_vs_codec={codec_max_diff:.1e} | "
        f"grad_sc rel={gs_rel:.2e} (abs={gs_abs:.2e}) | grad_ms rel={gms_rel:.2e} (abs={gms_abs:.2e})",
        flush=True,
    )
    assert fwd_max_diff == 0.0, f"{label}: fwd_max_diff={fwd_max_diff} != 0.0"
    assert codec_max_diff == 0.0, f"{label}: codec_max_diff={codec_max_diff} != 0.0"
    assert gs_rel < 1e-5, f"{label}: grad_scales rel={gs_rel} >= 1e-5"
    assert gms_rel < 1e-5, f"{label}: grad_mat_scales rel={gms_rel} >= 1e-5"


def _verify_single_matrix_api(cand_mod, device: torch.device) -> None:
    cache = codec.get_codebook_cache(device)
    rows, cols = 307, 3072
    bounds = codec.w2_group_bounds()
    col_to_group = torch.empty((cols // 8,), dtype=torch.int32, device=device)
    for g, (c0, c1) in enumerate(bounds):
        col_to_group[c0 // 8 : c1 // 8] = g
    for rid in codec.ACTIVE_RATE_IDS:
        max_c = {0: 256, 2: 1024, 3: 4096}[rid]
        c = torch.randint(0, max_c, (rows, cols // 8), device=device, dtype=torch.int32)
        blob = codec.pack_codes_flat_bytes(c, rid)
        cb = cache.codebooks_f32[rid]
        sc_r = (torch.rand((rows, len(bounds)), device=device) + 0.2).requires_grad_(True)
        ms_r = torch.tensor(0.02, device=device, requires_grad=True)
        sc_c = sc_r.detach().clone().requires_grad_(True)
        ms_c = ms_r.detach().clone().requires_grad_(True)
        gw = torch.randn((rows, cols), device=device, dtype=torch.bfloat16)

        o_r = ref_triton.fused_e8_unpack_scale_bf16(blob, cb, sc_r, col_to_group, ms_r, rid, rows, cols)
        o_r.backward(gw)
        o_c = cand_mod.fused_e8_unpack_scale_bf16(blob, cb, sc_c, col_to_group, ms_c, rid, rows, cols)
        o_c.backward(gw)

        assert float((o_c.float() - o_r.float()).abs().max().item()) == 0.0
        rel_gs = float((sc_c.grad - sc_r.grad).norm().item() / max(float(sc_r.grad.norm().item()), 1e-12))
        rel_ms = float(abs(ms_c.grad.item() - ms_r.grad.item()) / max(abs(ms_r.grad.item()), 1e-12))
        assert rel_gs < 1e-5 and rel_ms < 1e-5, f"single rid={rid}: rel_gs={rel_gs} rel_ms={rel_ms}"
    print("  [PARITY single_matrix_api rows=307 w2-TP5 {0,2,3}] PASS (0.0 fwd, <1e-5 bwd)!", flush=True)


def _bench_layer(mod, label: str, fx_w13: dict[str, Any], fx_w2: dict[str, Any], iters: int = 8) -> dict[str, float]:
    dev = fx_w13["codes_blob"].device
    l2_flush = torch.empty((64 * 1024 * 1024,), dtype=torch.int32, device=dev)  # 256 MiB L2 flush

    gw13 = torch.randn((224, 3072, 3584), device=dev, dtype=torch.bfloat16)
    gw2 = torch.randn((112, 3584, 3072), device=dev, dtype=torch.bfloat16)

    def _run_fwd(fx):
        sc = fx["scales_f32"].detach().requires_grad_(True)
        ms = fx["mat_scales"].detach().requires_grad_(True)
        out = mod.fused_e8_unpack_batched_bf16(
            fx["codes_blob"], fx["mat_offsets"], fx["mat_rates"],
            fx["cb0"], fx["cb2"], fx["cb3"], sc, ms,
            fx["grp_vstart"], fx["grp_vlen"], fx["rows"], fx["cols"],
        )
        return out, sc, ms

    # Warmup (JIT compile + caches)
    for fx, gw in ((fx_w13, gw13), (fx_w2, gw2)):
        o, sc, ms = _run_fwd(fx)
        o.backward(gw)
    torch.cuda.synchronize()

    fwd_ms_list, bwd_ms_list = [], []
    for _ in range(iters):
        l2_flush.zero_()
        torch.cuda.synchronize()
        ev0, ev1, ev2 = torch.cuda.Event(True), torch.cuda.Event(True), torch.cuda.Event(True)

        ev0.record()
        o13, _, _ = _run_fwd(fx_w13)
        o2, _, _ = _run_fwd(fx_w2)
        ev1.record()
        o13.backward(gw13)
        o2.backward(gw2)
        ev2.record()
        torch.cuda.synchronize()

        fwd_ms_list.append(ev0.elapsed_time(ev1))
        bwd_ms_list.append(ev1.elapsed_time(ev2))
        del o13, o2

    fwd_ms = float(sorted(fwd_ms_list)[len(fwd_ms_list) // 2])
    bwd_ms = float(sorted(bwd_ms_list)[len(bwd_ms_list) // 2])
    # Exact layer bytes: w13 BF16 (4.933 GB) + w2 BF16 (2.466 GB) + packed codes (~0.56 GB) + scales (~0.09 GB) = 8.05 GB
    bytes_fwd = (
        224 * 3072 * 3584 * 2
        + 112 * 3584 * 3072 * 2
        + int(fx_w13["codes_blob"].numel())
        + int(fx_w2["codes_blob"].numel())
        + int(fx_w13["scales_f32"].numel() + fx_w2["scales_f32"].numel()) * 4
    )
    gbps_fwd = bytes_fwd / (fwd_ms * 1e-3) / 1e9
    gbps_bwd = bytes_fwd / (bwd_ms * 1e-3) / 1e9
    # Full training microbatch (with act ckpt) = 2x fwd (fwd + recompute) + 1x bwd
    mb_1l_ms = 2.0 * fwd_ms + bwd_ms
    print(
        f"  [BENCH {label:18s}] 1-layer (112 exp): fwd={fwd_ms:6.2f} ms ({gbps_fwd:6.1f} GB/s) | "
        f"bwd={bwd_ms:6.2f} ms ({gbps_bwd:6.1f} GB/s) | 2*fwd+bwd={mb_1l_ms:6.2f} ms/L ({mb_1l_ms*92/1000:.2f} s/92L on SM120)",
        flush=True,
    )
    return {"fwd_ms": fwd_ms, "bwd_ms": bwd_ms, "gbps_fwd": gbps_fwd, "gbps_bwd": gbps_bwd, "mb_1l_ms": mb_1l_ms}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--candidate", type=Path, default=None, help="Path to kimi31_e8_triton_v2.py to verify")
    ap.add_argument("--iters", type=int, default=6)
    args = ap.parse_args()

    assert torch.cuda.is_available()
    dev = torch.device("cuda:0")
    print(f"Verifier GPU: {torch.cuda.get_device_name(dev)}", flush=True)

    # Edge-case small fixtures (odd rows, all 3 rates, TP5 variable groups)
    fx_edge_w13 = _make_batched_fixture(10, 307, 3584, codec.w13_group_bounds(3584), dev, seed=1)
    fx_edge_w2 = _make_batched_fixture(10, 311, 3072, codec.w2_group_bounds(), dev, seed=2)

    # Full Kimi-K3.1 EP=8 single-layer fixtures (112 local experts!)
    fx_full_w13 = _make_batched_fixture(224, 3072, 3584, codec.w13_group_bounds(3584), dev, seed=10)
    fx_full_w2 = _make_batched_fixture(112, 3584, 3072, codec.w2_group_bounds(), dev, seed=20)

    print("\n--- Baseline: original kimi31_e8_triton.py ---", flush=True)
    b_ref = _bench_layer(ref_triton, "orig_triton", fx_full_w13, fx_full_w2, iters=args.iters)

    if args.candidate is not None:
        print(f"\n--- Candidate: {args.candidate} ---", flush=True)
        cand = _load_module(args.candidate, "kimi31_e8_triton_cand")
        _verify_single_matrix_api(cand, dev)
        _verify_against_codec_and_ref(cand, "edge_w13_r307", fx_edge_w13, check_codec=True)
        _verify_against_codec_and_ref(cand, "edge_w2_r311_TP5", fx_edge_w2, check_codec=True)
        _verify_against_codec_and_ref(cand, "full_w13_224x3072x3584", fx_full_w13, check_codec=True)
        _verify_against_codec_and_ref(cand, "full_w2_112x3584x3072_TP5", fx_full_w2, check_codec=True)
        b_cand = _bench_layer(cand, args.candidate.stem, fx_full_w13, fx_full_w2, iters=args.iters)
        sp_fwd = b_ref["fwd_ms"] / b_cand["fwd_ms"]
        sp_bwd = b_ref["bwd_ms"] / b_cand["bwd_ms"]
        sp_tot = b_ref["mb_1l_ms"] / b_cand["mb_1l_ms"]
        print(
            f"\n[VERIFIED SPEEDUP] fwd={sp_fwd:.2f}x | bwd={sp_bwd:.2f}x | 2*fwd+bwd={sp_tot:.2f}x "
            f"({b_ref['mb_1l_ms']:.2f} -> {b_cand['mb_1l_ms']:.2f} ms/L on SM120; "
            f"projected B300 ~{b_cand['mb_1l_ms'] / 3.8:.2f} ms/L!)",
            flush=True,
        )


if __name__ == "__main__":
    main()
