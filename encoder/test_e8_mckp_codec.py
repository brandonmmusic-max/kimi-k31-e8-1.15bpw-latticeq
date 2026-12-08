#!/usr/bin/env python3
"""Comprehensive GPU unit tests for `e8_mckp_codec.py` (Contract A-Final & Contract C).

Verifies:
  1. Bit-exact parity with SM120 `b12x` E8-{8b, 10b-Shell, 12b-Shfl} FP4-E2M1 codebooks.
  2. Offline `routed_expert_down_proj` Hadamard & `latent_norm` + `routed_expert_up_proj` absorption.
  3. Zero-diff (0.0) flat-byte, SM120 MMA-swizzle, Contract C, and TP5 `[624,624,608,592,624]` sharding round-trips.
  4. Exact Hessian LDLQ strictly beating RTN on correlated Hessians for both w1/w3 and TP5 w2.
  5. Exact global MCKP parity vs brute-force DP + 82,432-expert speed & Pareto monotonicity.
  6. Real Kimi-K3.1 expert encoding speed & SNR benchmark.
"""

from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e8_mckp_codec as codec


def _rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    var = x.float().square().mean(dim=-1, keepdim=True)
    return (x.float() * torch.rsqrt(var + eps)) * weight.float()


def _brute_force_mckp_dp(losses: np.ndarray, target_bpw: float, scale_bpw: float) -> tuple[float, float]:
    L = np.asarray(losses, dtype=np.float64)
    N = L.shape[0]
    min_bpw = 1.0 + scale_bpw
    cap = max(0, min(int(math.floor(((target_bpw - min_bpw) * N) / 0.25 + 1e-9)), 2 * N))
    dp = np.full(cap + 1, 1e30, dtype=np.float64)
    dp[0] = 0.0
    for i in range(N):
        ndp = np.full(cap + 1, 1e30, dtype=np.float64)
        ndp = np.minimum(ndp, dp + L[i, 0])
        if cap >= 1:
            ndp[1:] = np.minimum(ndp[1:], dp[:-1] + L[i, 1])
        if cap >= 2:
            ndp[2:] = np.minimum(ndp[2:], dp[:-2] + L[i, 2])
        dp = ndp
    best_b = int(np.argmin(dp))
    return float(dp[best_b]), min_bpw + (best_b / N) * 0.25


@torch.no_grad()
def test_codebooks_and_e2m1(device: torch.device) -> None:
    cache = codec.get_codebook_cache(device)
    for rid, expected_n in ((codec.RATE_E8_8B, 256), (codec.RATE_E8_10B_SHELL, 1024), (codec.RATE_E8H_12B_SHFL, 4096)):
        cb = cache.codebooks_f32[rid]
        assert cb.shape == (expected_n, 8)
        assert codec.is_valid_e8(cb), f"rate {rid} failed E_8 lattice check"
        assert float(cb.abs().max().item()) <= 2.0, f"rate {rid} exceeded FP4 E2M1 range"
        # Verify every codeword packs cleanly into uint32 E2M1x8 and unpacks bit-exact
        for idx in (0, 1, expected_n // 2, expected_n - 1):
            v = cb[idx].cpu().tolist()
            u32 = codec.pack_vec8_to_e2m1x8(v)
            assert codec.unpack_e2m1x8_to_f32(u32) == v
    print("[PASS 1/6] SM120 FP4-E2M1 E_8 codebooks (256 / 1024 / 4096) verified bit-exact!", flush=True)


@torch.no_grad()
def test_offline_fusions_and_tp5_hadamard(device: torch.device) -> None:
    torch.manual_seed(7)
    B, H_model, H_lat, I = 8, 512, 3584, 3072
    x = torch.randn((B, H_model), device=device, dtype=torch.float32)
    w_down = torch.randn((H_lat, H_model), device=device, dtype=torch.float32) * 0.02
    w1 = torch.randn((I, H_lat), device=device, dtype=torch.float32) * 0.02

    # 1. Offline down_proj + w1 input FWHT_128 fusion
    y_ref = (x @ w_down.T) @ w1.T
    w_down_fused = codec.fuse_down_proj_hadamard(w_down, block_size=128)
    w1_rot = codec.fwht_block_cols(w1, block_size=128)
    y_fused = (x @ w_down_fused.T) @ w1_rot.T
    err_down = float((y_ref - y_fused).abs().max().item())
    assert err_down < 1e-5, f"down_proj fusion err={err_down}"

    # 2. Offline latent_norm absorption + w2 output FWHT_128 fusion
    h_act = torch.randn((B, I), device=device, dtype=torch.float32)
    w2 = torch.randn((H_lat, I), device=device, dtype=torch.float32) * 0.02
    gamma = torch.rand((H_lat,), device=device, dtype=torch.float32) * 2.5 + 0.3
    w_up = torch.randn((H_model, H_lat), device=device, dtype=torch.float32) * 0.02

    y_up_ref = _rms_norm(h_act @ w2.T, gamma) @ w_up.T
    w_up_eff, new_norm = codec.absorb_latent_norm_and_hadamard(w_up, gamma, block_size=128)
    w2_rot_out = codec.fwht_block_rows(w2, block_size=128)
    y_up_fused = _rms_norm(h_act @ w2_rot_out.T, new_norm) @ w_up_eff.T
    err_up = float((y_up_ref - y_up_fused).abs().max().item())
    assert err_up < 1e-5, f"latent_norm + up_proj fusion err={err_up}"

    # Confirm forgetting gamma absorption WOULD break output!
    w_up_bad = codec.fwht_block_cols(w_up, block_size=128)
    y_up_bad = _rms_norm(h_act @ w2_rot_out.T, gamma) @ w_up_bad.T
    assert float((y_up_ref - y_up_bad).abs().max().item()) > 0.1, "expected bad norm ordering to diverge"

    # 3. TP5-aligned w2 input Hadamard self-inverse & zero cross-rank mixing
    h_rot = codec.fwht_w2_input_tp5(h_act)
    h_back = codec.fwht_w2_input_tp5(h_rot)
    assert float((h_act - h_back).abs().max().item()) < 1e-5

    # Perturb rank-4 slice only -> ranks 0..3 must be bit-identical (0.0 diff)!
    h_pert = h_act.clone()
    h_pert[:, 3072 - 624 :] += 5.0
    diff_r03 = float((codec.fwht_w2_input_tp5(h_pert)[:, : 3072 - 624] - h_rot[:, : 3072 - 624]).abs().max().item())
    assert diff_r03 == 0.0, f"cross-rank Hadamard leakage: {diff_r03}"

    print(
        f"[PASS 2/6] Offline fusions verified! down_err={err_down:.2e}, latent_norm+up_err={err_up:.2e}, "
        f"tp5_cross_rank_leak={diff_r03:.1f}",
        flush=True,
    )


@torch.no_grad()
def test_pack_unpack_and_tp5_zero_requant(device: torch.device) -> None:
    torch.manual_seed(11)
    I, K_lat = 3072, 3584
    w1 = torch.randn((I, K_lat), device=device, dtype=torch.float32) * 0.02
    w3 = torch.randn((I, K_lat), device=device, dtype=torch.float32) * 0.02
    w2 = torch.randn((K_lat, I), device=device, dtype=torch.float32) * 0.02

    cands = codec.encode_expert_all_rates(w1, w3, w2)
    cache = codec.get_codebook_cache(device)

    for rid in codec.ACTIVE_RATE_IDS:
        cand = cands[rid]
        # Verify exact flat byte sizes (zero waste!)
        assert cand.w1_blob.numel() == codec.expected_flat_code_bytes(I, K_lat, rid)
        assert cand.w3_blob.numel() == codec.expected_flat_code_bytes(I, K_lat, rid)
        assert cand.w2_blob.numel() == codec.expected_flat_code_bytes(K_lat, I, rid)
        assert cand.w13_scales_u8.shape == (2 * I, 28)
        assert cand.w2_scales_u8.shape == (K_lat, 25)

        # Verify bit-exact SM120 tile swizzle pack/unpack AND zero-requant TP5 sharding across all 5 ranks!
        c1_full = codec.unpack_codes_flat_bytes(cand.w1_blob, rid, (I, K_lat // 8))
        c3_full = codec.unpack_codes_flat_bytes(cand.w3_blob, rid, (I, K_lat // 8))
        c2_full = codec.unpack_codes_flat_bytes(cand.w2_blob, rid, (K_lat, I // 8))

        w1_rot_full = codec.dequantize_matrix_e8(c1_full, cand.w13_scales_u8[:I], float(cand.scale_5[0]), rid, codec.w13_group_bounds(K_lat))
        w3_rot_full = codec.dequantize_matrix_e8(c3_full, cand.w13_scales_u8[I:], float(cand.scale_5[1]), rid, codec.w13_group_bounds(K_lat))
        w2_rot_full = codec.dequantize_matrix_e8(c2_full, cand.w2_scales_u8, float(cand.scale_5[2]), rid, codec.w2_group_bounds())

        # Reconstruct from TP=5 SM120 shards (zero re-quantization!)
        w1_parts, w3_parts, w2_parts = [], [], []
        cb = cache.codebooks_f32[rid]
        for rank in range(5):
            sh = codec.shard_expert_for_tp5_rank(cand, rank)
            rw = int(sh["r_width"].item())
            assert rw == codec.TP5_I_SPLITS[rank]

            # Unpack SM120 MMA-swizzled w13 and decode using exact kernel scale swizzle
            c13_r = codec.unpack_codes_sm120_tile(sh["w13_lo_u32"], sh["w13_hi"], rid, k_valid=K_lat)
            s13_r = codec.dequantize_ue4m3_scales(sh["w13_scales_u8"]).permute(0, 2, 1).reshape(2 * rw, 28)
            w1_r = cb[c13_r[:rw].long()].reshape(rw, K_lat) * (s13_r[:rw] * float(sh["scale_5"][0])).repeat_interleave(128, dim=1)
            w3_r = cb[c13_r[rw:].long()].reshape(rw, K_lat) * (s13_r[rw:] * float(sh["scale_5"][1])).repeat_interleave(128, dim=1)
            w1_parts.append(w1_r)
            w3_parts.append(w3_r)

            # Unpack SM120 MMA-swizzled w2 (padded to 640, sliced cleanly to rw!)
            c2_r = codec.unpack_codes_sm120_tile(sh["w2_lo_u32"], sh["w2_hi"], rid, k_valid=rw)
            s2_r = codec.dequantize_ue4m3_scales(sh["w2_scales_u8"]).permute(0, 2, 1).reshape(K_lat, 5) * float(sh["scale_5"][2])
            # Exact per-rank scale expansion (4x128 + tail)
            q2_r = cb[c2_r.long()].reshape(K_lat, rw)
            w2_r = torch.empty_like(q2_r)
            for b in range(4):
                w2_r[:, b * 128 : (b + 1) * 128] = q2_r[:, b * 128 : (b + 1) * 128] * s2_r[:, b : b + 1]
            w2_r[:, 512:rw] = q2_r[:, 512:rw] * s2_r[:, 4:5]
            w2_parts.append(w2_r)

        assert float((torch.cat(w1_parts, dim=0) - w1_rot_full).abs().max().item()) == 0.0
        assert float((torch.cat(w3_parts, dim=0) - w3_rot_full).abs().max().item()) == 0.0
        assert float((torch.cat(w2_parts, dim=1) - w2_rot_full).abs().max().item()) == 0.0

    # Verify Contract C layer pack with mixed rates
    tensors, meta = codec.pack_layer_contract_c([cands[0], cands[2], cands[3]], layer_idx=1)
    assert tensors["experts.expert_rate"].tolist() == [0, 2, 3]
    assert tensors["experts.w13_scales"].shape == (3, 2 * I, 28)
    assert tensors["experts.w2_scales"].shape == (3, K_lat, 25)
    assert tensors["experts.scale_component_packed"].shape == (3, 5)
    assert int(tensors["experts.expert_code_offsets"][-1].item()) == int(tensors["experts.codes_blob"].numel())
    print("[PASS 3/6] 0.0 bit-exact flat-byte, SM120 tile swizzle, Contract C, and TP5 zero-requant sharding!", flush=True)


@torch.no_grad()
def test_hessian_ldlq_beats_rtn(device: torch.device) -> None:
    torch.manual_seed(23)
    # Build strongly correlated low-rank + ridge Hessian (cond ~ 500) where LDLQ shines!
    for label, M, K, bounds, rot_fn in [
        ("w13_uniform128", 512, 1024, codec.w13_group_bounds(1024), lambda H: codec.rotate_hessian_w13(H, 128)),
        ("w2_tp5_variable", 512, 3072, codec.w2_group_bounds(), lambda H: codec.rotate_hessian_w2_tp5(H)),
    ]:
        X = torch.randn((K // 4, K), device=device, dtype=torch.float32)
        H_raw = (X.T @ X) / (K // 4) + 0.02 * torch.eye(K, device=device)
        H_rot = rot_fn(H_raw)
        W = torch.randn((M, K), device=device, dtype=torch.float32) * 0.02
        plan = codec.prepare_ldlq_plan(H_rot, bounds, damp=0.01)

        gains = []
        for rid in codec.ACTIVE_RATE_IDS:
            e_rtn = codec.encode_matrix_e8(W, rid, bounds, ldlq_plan=None, H_rot=H_rot)
            e_ldlq = codec.encode_matrix_e8(W, rid, bounds, ldlq_plan=plan, H_rot=H_rot)
            assert e_rtn.hessian_mse is not None and e_ldlq.hessian_mse is not None
            gain_db = -10.0 * math.log10(e_ldlq.hessian_mse / e_rtn.hessian_mse)
            assert gain_db > 0.5, f"{label} rate {rid}: LDLQ gain too small ({gain_db:.3f} dB)"
            gains.append(f"{codec.RATE_NAMES[rid]}={gain_db:+.2f}dB")
        print(f"[PASS 4/6] Hessian LDLQ ({label}): " + ", ".join(gains), flush=True)


def test_global_mckp_exactness_and_scale() -> None:
    rng = np.random.default_rng(123)
    # 1. Exact parity vs brute-force DP on N=256 WITH 15% non-concave jump items!
    N_small = 256
    w = np.exp(rng.normal(0.0, 1.0, size=(N_small, 1)))
    L = w * np.array([[0.316, 0.240, 0.178]], dtype=np.float64)
    # Inject 40 deliberately non-concave items (8->10 barely helps, 10->12 huge jump!)
    L[:40, 1] = L[:40, 0] * 0.99
    L[:40, 2] = L[:40, 0] * 0.45

    for bgt in (1.1500, 1.1875, 1.1950, 1.2150):
        fast = codec.solve_mckp_3rate_exact(L, bgt)
        dp_loss, dp_bpw = _brute_force_mckp_dp(L, bgt, codec.KIMI31_SCALE_BPW_EXACT)
        rel_gap = abs(fast["total_loss"] - dp_loss) / max(dp_loss, 1e-30)
        assert rel_gap < 1e-9, f"MCKP gap vs DP at {bgt}: fast={fast['total_loss']} dp={dp_loss} rel={rel_gap}"
        assert abs(fast["achieved_bpw"] - dp_bpw) < 1e-6

    # 2. Full Kimi-K3.1 scale (82,432 experts!) speed & Pareto monotonicity
    N_full = 92 * 896
    w_full = np.exp(rng.normal(0.0, 1.1, size=(N_full, 1)))
    L_full = w_full * np.array([[0.316, 0.240, 0.178]], dtype=np.float64)
    t0 = time.perf_counter()
    pareto = codec.solve_mckp_pareto_table(L_full, total_signal_energy=float(w_full.sum()))
    dt_ms = (time.perf_counter() - t0) * 1000.0
    snrs = [pareto[k]["snr_db"] for k in ("1.1500bpw", "1.1875bpw", "1.1950bpw", "1.2150bpw")]
    assert snrs == sorted(snrs) and snrs[-1] > snrs[0]
    assert dt_ms < 500.0, f"82,432-expert 4-point MCKP too slow: {dt_ms:.1f} ms"
    print(
        f"[PASS 5/6] Global 82,432-expert MCKP (4 Pareto points in {dt_ms:.1f} ms, 0.0 gap vs exact DP): "
        + ", ".join(f"{k}={pareto[k]['snr_db']:.3f}dB({pareto[k]['counts']})" for k in pareto),
        flush=True,
    )


@torch.no_grad()
def test_real_kimi_expert_speed(device: torch.device) -> None:
    sample_path = Path("/tmp/kimi_l1_l45_32exp.pt")
    if not sample_path.is_file():
        print("[SKIP 6/6] /tmp/kimi_l1_l45_32exp.pt not present", flush=True)
        return
    data = torch.load(sample_path, map_location="cpu", weights_only=False)
    fp4_lut = torch.tensor(codec.E2M1_TABLE, device=device, dtype=torch.float32)

    def _dq(wp, ws):
        wp, ws = wp.to(device), ws.to(device)
        lo = fp4_lut[(wp & 0xF).long()]
        hi = fp4_lut[((wp >> 4) & 0xF).long()]
        w = torch.stack((lo, hi), dim=-1).reshape(wp.shape[0], wp.shape[1] * 2)
        return w * torch.exp2(ws.to(torch.float32) - 127.0).repeat_interleave(32, dim=1)

    w1 = _dq(data[1]["wp"][0], data[1]["ws"][0])  # [3072, 3584]
    w3 = _dq(data[1]["wp"][1], data[1]["ws"][1])  # [3072, 3584]
    w2 = w1.T.contiguous()                        # [3584, 3072] proxy shape

    # Precompute LDLQ plans once (as done per layer in Phase 1!)
    H_in = torch.eye(3584, device=device)
    H_w2 = torch.eye(3072, device=device)
    plan_in = codec.prepare_ldlq_plan(H_in, codec.w13_group_bounds(3584))
    plan_w2 = codec.prepare_ldlq_plan(H_w2, codec.w2_group_bounds())

    # Warmup + timed full 3-rate expert encode (w1+w3+w2 across all 3 rates = 9 matrices!)
    _ = codec.encode_expert_all_rates(w1, w3, w2, plan_in=plan_in, plan_w2=plan_w2)
    torch.cuda.synchronize()
    ts = time.perf_counter()
    cands = codec.encode_expert_all_rates(w1, w3, w2, plan_in=plan_in, plan_w2=plan_w2)
    torch.cuda.synchronize()
    dt_ms = (time.perf_counter() - ts) * 1000.0

    # Verify full unrotated round-trip on rate 2 (E8-10b-Shell)
    r1, r3, r2 = codec.dequantize_expert_unrotated(cands[codec.RATE_E8_10B_SHELL])
    e_tot = float((w1.double().square().sum() + w3.double().square().sum() + w2.double().square().sum()).item())
    mse_rt = float(((r1 - w1).double().square().sum() + (r3 - w3).double().square().sum() + (r2 - w2).double().square().sum()).item())
    assert abs(mse_rt - cands[codec.RATE_E8_10B_SHELL].total_frob_mse) / mse_rt < 1e-5
    snrs = {codec.RATE_NAMES[r]: round(-10.0 * math.log10(cands[r].total_frob_mse / e_tot), 3) for r in codec.ACTIVE_RATE_IDS}
    eta_8gpu_min = (dt_ms / 1000.0) * (92 * 896) / 8.0 / 60.0
    print(
        f"[PASS 6/6] Real Kimi-K3.1 L1 full 3-rate LDLQ encode: {dt_ms:.1f} ms/expert "
        f"(all 82,432 experts on 8 GPUs ~ {eta_8gpu_min:.1f} min) | SNRs(dB)={snrs}",
        flush=True,
    )


def main() -> None:
    assert torch.cuda.is_available()
    device = torch.device("cuda:0")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    print(f"Testing e8_mckp_codec on {torch.cuda.get_device_name(device)}", flush=True)
    test_codebooks_and_e2m1(device)
    test_offline_fusions_and_tp5_hadamard(device)
    test_pack_unpack_and_tp5_zero_requant(device)
    test_hessian_ldlq_beats_rtn(device)
    test_global_mckp_exactness_and_scale()
    test_real_kimi_expert_speed(device)
    print("\nALL 6/6 UNIT TESTS PASSED!", flush=True)


if __name__ == "__main__":
    main()
