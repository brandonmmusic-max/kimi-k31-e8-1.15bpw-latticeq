#!/usr/bin/env python3
"""CPU-only verification for SGLang hooks, AST validity, 16-site AttnRes SP-MoE parity, and stage3_1500 split."""
import ast
import os
import subprocess
import sys
import tempfile
from collections import Counter

import torch

sys.path.insert(0, "/mnt/nvme/kimi31/code")
import drive_qad_sparse as drv
import kimi31_qad_hooks as h


def main() -> None:
    for p in (
        "/mnt/nvme/kimi31/code/kimi31_logit_hook.py",
        "/mnt/nvme/kimi31/code/kimi31_qad_hooks.py",
        "/mnt/nvme/kimi31/code/install_all_hooks.py",
        "/mnt/nvme/kimi31/code/drive_qad_sparse.py",
    ):
        ast.parse(open(p).read())
        print(f"[PASS] AST OK: {p}")

    for run_i in (1, 2):
        out = subprocess.check_output(
            [sys.executable, "/mnt/nvme/kimi31/code/install_all_hooks.py"],
            text=True,
        )
        print(f"[PASS] install_all_hooks.py run {run_i}: {out.strip().splitlines()[-1]}")

    for p in (
        "/sgl-workspace/sglang/python/sglang/srt/models/kimi_k3.py",
        "/sgl-workspace/sglang/python/sglang/srt/layers/attention/dsa/dsa_indexer.py",
        "/sgl-workspace/sglang/python/sglang/srt/layers/attn_residual.py",
    ):
        ast.parse(open(p).read())
        print(f"[PASS] Patched SGLang AST OK: {p}")

    class MockMod:
        def __init__(self, w: torch.Tensor, eps: float = 1e-5):
            self.weight = w
            self.variance_epsilon = eps

    class MockLayer:
        def __init__(self) -> None:
            self.self_attention_res_proj = MockMod(torch.randn(1, 256, dtype=torch.bfloat16) * 0.05)
            self.self_attention_res_norm = MockMod(torch.ones(256, dtype=torch.float32))
            self.mlp_res_proj = MockMod(torch.randn(1, 256, dtype=torch.bfloat16) * 0.05)
            self.mlp_res_norm = MockMod(torch.ones(256, dtype=torch.float32))

    class MockModel:
        def __init__(self) -> None:
            self.layers = [MockLayer() for _ in range(93)]
            self.output_attn_res_proj = MockMod(torch.randn(1, 256, dtype=torch.bfloat16) * 0.05)
            self.output_attn_res_norm = MockMod(torch.ones(256, dtype=torch.float32))

    torch.manual_seed(42)
    m = MockModel()
    assert h.tag_attn_res_sites(m) == 16
    assert h.tag_attn_res_sites(m) == 16

    for T in (8192, 4096):
        H, STRIDE = 256, 8
        bank_full = torch.randn(T, 8, H, dtype=torch.bfloat16)
        prefix_full = torch.randn(T, H, dtype=torch.bfloat16)
        h._ACTIVE_QAD = {"tp_rank": 0, "seq_len": T, "attn_res_stride": STRIDE, "capture_attn_res": True, "attn_res": {}}
        for site_idx, layer_idx, kind, exp_r in h.ATTN_RES_SITES:
            nvb = exp_r - 1
            sp, sn = (
                (m.layers[layer_idx].self_attention_res_proj, m.layers[layer_idx].self_attention_res_norm)
                if kind == 0
                else (m.layers[layer_idx].mlp_res_proj, m.layers[layer_idx].mlp_res_norm)
                if kind == 1
                else (m.output_attn_res_proj, m.output_attn_res_norm)
            )
            h.record_attn_res(site_idx, prefix_full, bank_full, nvb, sp, sn, rows=None)
        rep_stack = torch.stack([h._ACTIVE_QAD["attn_res"][s][0] for s in range(16)], dim=0)

        chunk = T // 8
        rank_stacks = []
        for r in range(8):
            rows = slice(r * chunk, (r + 1) * chunk)
            h._ACTIVE_QAD = {"tp_rank": r, "seq_len": T, "attn_res_stride": STRIDE, "capture_attn_res": True, "attn_res": {}}
            for site_idx, layer_idx, kind, exp_r in h.ATTN_RES_SITES:
                nvb = exp_r - 1
                sp, sn = (
                    (m.layers[layer_idx].self_attention_res_proj, m.layers[layer_idx].self_attention_res_norm)
                    if kind == 0
                    else (m.layers[layer_idx].mlp_res_proj, m.layers[layer_idx].mlp_res_norm)
                    if kind == 1
                    else (m.output_attn_res_proj, m.output_attn_res_norm)
                )
                h.record_attn_res(site_idx, prefix_full[rows], bank_full[rows], nvb, sp, sn, rows=rows)
            rank_stacks.append(torch.stack([h._ACTIVE_QAD["attn_res"][s][0] for s in range(16)], dim=0))
        sharded = torch.cat(rank_stacks, dim=1)
        assert torch.equal(rep_stack, sharded)
        with tempfile.TemporaryDirectory() as td:
            sp_f = os.path.join(td, "smoke.pt")
            torch.save({"attn_res_routing_probs": sharded, "attn_res_site_valid_r": torch.tensor([x[3] for x in h.ATTN_RES_SITES], dtype=torch.int8)}, sp_f)
            drv.verify_smoke_shard(sp_f, T, STRIDE)
        print(f"[PASS] T={T}: rep==sp_moe_8rank bit-exact")

    # Verify stage3_1500 stratified split from Wave 3_nv
    w3 = torch.load("/mnt/nvme/kimi31/corpus/kimi31_stage2_wave3_nv.pt", weights_only=False)
    li = drv._stratified_subset_indices(w3["long_domains"], 1109)
    si = drv._stratified_subset_indices(w3["short_domains"], 391)
    assert len(li) == len(set(li)) == 1109
    assert len(si) == len(set(si)) == 391
    tot_tok = len(li) * 8192 + len(si) * 4096
    grp = Counter()
    for i in li:
        grp[str(w3["long_groups"][i])] += 8192
    for i in si:
        grp[str(w3["short_groups"][i])] += 4096
    print(f"[PASS] stage3_1500: seqs={len(li)+len(si)} (1109x8K + 391x4K) tokens={tot_tok:,} ({tot_tok/262144:.2f} steps)")
    print("  Length mix:", f"8K={100*len(li)*8192/tot_tok:.2f}% / 4K={100*len(si)*4096/tot_tok:.2f}%")
    print("  Group mix:", {k: f"{v/1e6:.2f}M ({100*v/tot_tok:.2f}%)" for k, v in sorted(grp.items())})
    assert abs(100 * grp["anchor"] / tot_tok - 50.0) < 0.2
    assert abs(100 * grp["agentic"] / tot_tok - 28.0) < 0.2
    assert abs(100 * grp["swe"] / tot_tok - 22.0) < 0.2
    print("[PASS] ALL RECOVERY CODE & STAGE 3 1500-SEQ SPLIT CHECKS PASSED!")


if __name__ == "__main__":
    main()
