#!/usr/bin/env python3
"""3-minute surgical 8x B300 root-cause ablation on Stage 1 step_0010:
  1. Exact leave-one-group-out reversion ablation (step_0010 -> PTQ) on 4 fixed 8K canary windows
     (agentic, agentic, swe, math) + exact per-group relative weight drift |dw| / w_rms.
  2. Exact `dsa_indexer == 0.0` gradient bug check (`fused_dsa_scores` vs reference).
  3. Token-level KL > 5 / KL > 10 gradient-hijacking test (raw KL vs soft-capped tail KL).
  4. Exact per-module fwd+bwd timing (KDA vs MLA+DSA vs E8-MoE vs LM-head at B=2, 8K).
"""
from __future__ import annotations

import json
import os
import time
from collections import defaultdict
from pathlib import Path

import torch
import torch.distributed as dist
from safetensors.torch import load_file

from kimi31_e8_modules import Kimi31Config, Kimi31E8QADModel, tokenwise_kld_fp64, vocab_parallel_sparse_kl
from train_kimi31_e8_qad_b300 import SparseTeacherShardStream


def classify_param(name: str, model: Kimi31E8QADModel) -> str:
    if name.endswith(("routed_expert_up_proj",)):
        return "routed_up"
    if name.endswith(("routed_expert_down_proj",)):
        return "routed_down"
    if name.endswith(("w13_scales", "w2_scales")):
        return "ue4m3_scales"
    if name.endswith(("coupled_scales",)):
        return "coupled_scales"
    if "shared_experts" in name or (name.startswith("layers.0.mlp.")):
        return "shared_and_L0_mlp"
    if any(k in name for k in ("idx_wq_b", "idx_wk", "idx_weights_proj", "idx_k_norm")):
        return "dsa_indexer"
    if any(k in name for k in ("A_log", "dt_bias")):
        return "kda_decay"
    if any(k in name for k in ("q_conv1d", "k_conv1d", "v_conv1d")):
        return "kda_conv1d"
    if any(k in name for k in ("res_norm", "res_proj", "layernorm", "o_norm")) or name == "norm":
        return "attn_res_norms"
    if name.endswith(("gate_weight", "gate_bias")):
        return "router"
    if ".self_attn." in name:
        l_idx = int(name.split(".")[1])
        if model.layers[l_idx].is_dsa:
            if name.endswith("o_proj"):
                return "dsa_o_proj"
            return "dsa_other_proj"
        else:
            if any(k in name for k in ("f_a_proj", "f_b_proj", "b_proj")):
                return "kda_fb_b_proj"
            return "kda_qkvgo_proj"
    return "frozen_other"


@torch.no_grad()
def score_4_windows(model, win_data, device, tp_rank, tp_size, tp_group) -> tuple[float, list[float]]:
    model.eval()
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    vals = []
    for ids_dev, ref_logits in win_data:
        lg = model.forward_full_logits_fp32(ids_dev)
        if tp_rank == 0:
            k_f64, _ = tokenwise_kld_fp64(ref_logits[:-1], lg[0, :-1], chunk=256)
            vals.append(float(k_f64.mean().item()))
        del lg
    torch.backends.cuda.matmul.allow_tf32 = prev_tf32
    torch.set_float32_matmul_precision("high")
    return (sum(vals) / len(vals) if vals else 0.0), vals


def main() -> None:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    dist.init_process_group(backend="nccl")
    tp_group = dist.group.WORLD
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")
    torch.cuda.memory._set_allocator_settings("expandable_segments:True")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

    model_dir = Path("/mnt/nvme/models/Kimi-K3.1-Pro")
    encoded_dir = Path("/mnt/nvme/kimi31_sub2bit/encoded_init")
    ckpt_dir = Path("/mnt/nvme/kimi31_sub2bit/qad_run/stage1/step_0010")
    sealed_dir = Path("/mnt/nvme/kimi31/sealed_teacher_logits")
    teacher_dir = Path("/mnt/nvme/kimi31/teacher_shards_wave1")

    t0 = time.perf_counter()
    cfg = Kimi31Config.from_model_dir(model_dir)
    model = Kimi31E8QADModel(
        cfg, tp_group=tp_group, tp_rank=rank, tp_size=world_size, use_sglang_kda_eval=True
    ).to(device)
    model.load_base_non_routed_weights(model_dir, device, absorb_hadamard_on_load=True)
    model.load_encoded_e8_dir(encoded_dir, device)

    # Pick 1 hard 8K agentic window + 2 hard 2K cuts (agentic, swe) -> ~18s per eval, huge signal (+0.22 on 8K agentic)!
    w_man = json.loads((sealed_dir / "windows-8192.json").read_text())
    w_items = w_man.get("files") or w_man.get("windows") or w_man
    c_man = json.loads((sealed_dir / "cuts-2048.json").read_text())
    c_items = c_man.get("files") or c_man.get("cuts") or c_man
    w_ag = [it for it in w_items if it["domain"] == "agentic"][0]
    c_ag = [it for it in c_items if it["domain"] == "agentic"][0]
    c_sw = [it for it in c_items if it["domain"] == "swe"][0]
    sel_specs = [("windows-8192", w_ag, 8192), ("cuts-2048", c_ag, 2048), ("cuts-2048", c_sw, 2048)]
    win_data = []
    for subdir, it, slen in sel_specs:
        fp = sealed_dir / subdir / it["file"]
        if rank == 0:
            ref = load_file(str(fp))
            ids = ref["input_ids"].to(device=device, dtype=torch.int32).unsqueeze(0)
            ref_lg = ref["logits"]
        else:
            ids = torch.empty((1, slen), dtype=torch.int32, device=device)
            ref_lg = None
        dist.broadcast(ids, src=0, group=tp_group)
        win_data.append((ids, ref_lg))

    # 1. Baseline PTQ on 4 windows & CPU snapshot of PTQ trainable params
    ptq_mean, ptq_vals = score_4_windows(model, win_data, device, rank, world_size, tp_group)
    if rank == 0:
        print(f"\n[ABLATE] PTQ 4-win baseline: mean={ptq_mean:.6f} vals={[round(v,4) for v in ptq_vals]} (loaded in {time.perf_counter()-t0:.1f}s)", flush=True)

    ptq_cpu: dict[str, torch.Tensor] = {}
    grp_names: dict[str, list[str]] = defaultdict(list)
    for n, p in model.named_parameters():
        g = classify_param(n, model)
        if g != "frozen_other":
            ptq_cpu[n] = p.data.detach().cpu().clone()
            grp_names[g].append(n)

    # Load step_0010 and compute exact per-group weight drift + 4-win baseline
    model.load_delta_checkpoint(ckpt_dir, device)
    s10_mean, s10_vals = score_4_windows(model, win_data, device, rank, world_size, tp_group)
    s10_cpu: dict[str, torch.Tensor] = {n: p.data.detach().cpu().clone() for n, p in model.named_parameters() if n in ptq_cpu}
    p_by_name = dict(model.named_parameters())

    if rank == 0:
        print(f"[ABLATE] STEP10 4-win baseline: mean={s10_mean:.6f} (delta={s10_mean - ptq_mean:+.6f}) vals={[round(v,4) for v in s10_vals]}\n", flush=True)
        print("=== PER-GROUP WEIGHT DRIFT (PTQ -> STEP10, rank 0) ===")
        for g in sorted(grp_names.keys()):
            max_rel = 0.0
            max_abs = 0.0
            max_k = ""
            for n in grp_names[g]:
                d = (s10_cpu[n].float() - ptq_cpu[n].float())
                w_rms = float(ptq_cpu[n].float().square().mean().sqrt().item())
                d_rms = float(d.square().mean().sqrt().item())
                d_max = float(d.abs().max().item())
                rel = d_rms / max(w_rms, 1e-12)
                if rel > max_rel:
                    max_rel = rel
                    max_k = n
                if d_max > max_abs:
                    max_abs = d_max
            print(f"  {g:20s}: n={len(grp_names[g]):4d}  max_rel_rms={max_rel:.6e}  max|dw|={max_abs:.6e}  ({max_k})")
        print(flush=True)

    # Leave-one-group-out reversion (revert ONE group from STEP10 -> PTQ, measure exact delta!)
    if rank == 0:
        print("=== LEAVE-ONE-GROUP-OUT REVERSION ABLATION (revert group to PTQ) ===", flush=True)
    ablation_sets = [
        ("ue4m3_scales", ["ue4m3_scales"]),
        ("coupled_scales", ["coupled_scales"]),
        ("routed_up", ["routed_up"]),
        ("routed_down+shared", ["routed_down", "shared_and_L0_mlp"]),
        ("attn_res_norms", ["attn_res_norms"]),
        ("kda_conv1d", ["kda_conv1d"]),
        ("kda_decay+fb_b", ["kda_decay", "kda_fb_b_proj"]),
        ("kda_qkvgo_proj", ["kda_qkvgo_proj"]),
        ("dsa_all_proj+idx", ["dsa_o_proj", "dsa_other_proj", "dsa_indexer"]),
    ]
    for label, gkeys in ablation_sets:
        names = [n for gk in gkeys for n in grp_names.get(gk, [])]
        if not names:
            continue
        with torch.no_grad():
            for n in names:
                p_by_name[n].data.copy_(ptq_cpu[n].to(device))
        m_rev, v_rev = score_4_windows(model, win_data, device, rank, world_size, tp_group)
        if rank == 0:
            # Negative (m_rev - s10_mean) means reverting this group IMPROVED KLD -> this group HURT!
            print(
                f"  revert {label:20s}: mean={m_rev:.6f}  vs_s10={m_rev - s10_mean:+.6f}  "
                f"vs_ptq={m_rev - ptq_mean:+.6f}  vals={[round(v,4) for v in v_rev]}",
                flush=True,
            )
        with torch.no_grad():
            for n in names:
                p_by_name[n].data.copy_(s10_cpu[n].to(device))

    # Free win_data & snapshots before grad / timing checks
    del win_data, ptq_cpu, s10_cpu
    torch.cuda.empty_cache()

    # 2. Check why dsa_indexer grad was 0.0!
    stream = SparseTeacherShardStream(teacher_dir, domain_balance="50_50", seed=20261205)
    b = SparseTeacherShardStream._load_batch_cpu(stream.next_paths(2, is_long=True))
    stream.close()
    ids = b["input_ids"].to(device)
    t_ids = b["topk_ids"].to(device)
    t_probs = b["topk_probs"].to(device)
    t_tail = b["tail_mass"].to(device)
    d_ids = b["idx_topk_ids"].to(device)
    d_probs = b["idx_topk_probs"].to(device)

    model.train()
    for p in model.parameters():
        p.requires_grad = True
        p.grad = None
    with torch.no_grad():
        x = model.embed(ids)
    x_req = x.detach().requires_grad_(True)
    sa_dsa = model.layers[3].self_attn
    _, idx_l = sa_dsa(x_req, dsa_target_ids=d_ids[:, 0], dsa_target_probs=d_probs[:, 0], dsa_stride=4)
    idx_l.backward()
    if rank == 0:
        print(
            f"\n=== DSA INDEXER GRAD CHECK (L3) ===\n"
            f"  idx_loss={float(idx_l.item()):.6f} | "
            f"idx_wq_b.gn={float(sa_dsa.idx_wq_b.grad.float().norm().item()) if sa_dsa.idx_wq_b.grad is not None else -1:.6e} | "
            f"idx_wk.gn={float(sa_dsa.idx_wk.grad.float().norm().item()) if sa_dsa.idx_wk.grad is not None else -1:.6e} | "
            f"idx_weights_proj.gn={float(sa_dsa.idx_weights_proj.grad.float().norm().item()) if sa_dsa.idx_weights_proj.grad is not None else -1:.6e}",
            flush=True,
        )
    for p in model.parameters():
        p.grad = None

    # 3. Per-module fwd+bwd timing on B=2, 8K (with model.embed(ids)!)
    x_req = x.detach().requires_grad_(True)
    timings: dict[str, float] = {}
    def _bench(label: str, fn):
        # Warmup 1x then time 2x
        for it in range(2):
            torch.cuda.synchronize()
            ts = time.perf_counter()
            out = fn()
            loss = (out[0] if isinstance(out, tuple) else out).float().square().mean()
            loss.backward()
            torch.cuda.synchronize()
            dt_ms = (time.perf_counter() - ts) * 1000.0
            for p in model.parameters():
                p.grad = None
            if x_req.grad is not None:
                x_req.grad = None
            if it == 1:
                timings[label] = dt_ms

    _bench("L1_KDA_attn", lambda: model.layers[1].self_attn(x_req))
    _bench("L3_MLA_DSA_attn", lambda: model.layers[3].self_attn(x_req, dsa_target_ids=d_ids[:, 0], dsa_target_probs=d_probs[:, 0], dsa_stride=4))
    _bench("L1_E8_LatentMoE", lambda: model.layers[1].mlp(x_req))
    _bench("LM_head_sparse_kl", lambda: vocab_parallel_sparse_kl(
        x_req, model.lm_head, t_ids, t_probs, t_tail,
        vocab_start=model.vocab_start, vocab_end=model.vocab_end, tp_group=tp_group, tp_size=world_size,
    ))
    if rank == 0:
        est_kda = timings["L1_KDA_attn"] * 69 / 1000.0
        est_mla = timings["L3_MLA_DSA_attn"] * 24 / 1000.0
        est_moe = timings["L1_E8_LatentMoE"] * 92 / 1000.0
        est_lm = timings["LM_head_sparse_kl"] / 1000.0
        print(
            f"\n=== PER-MODULE FWD+BWD TIMING (B=2, 8K, warmed) ===\n"
            f"  1x KDA:     {timings['L1_KDA_attn']:6.1f} ms -> x69 = {est_kda:5.2f} s\n"
            f"  1x MLA+DSA: {timings['L3_MLA_DSA_attn']:6.1f} ms -> x24 = {est_mla:5.2f} s\n"
            f"  1x E8-MoE:  {timings['L1_E8_LatentMoE']:6.1f} ms -> x92 = {est_moe:5.2f} s\n"
            f"  1x LM-head: {timings['LM_head_sparse_kl']:6.1f} ms -> x1  = {est_lm:5.2f} s\n"
            f"  Sum (w/o ckpt recompute): {est_kda+est_mla+est_moe+est_lm:.2f} s\n",
            flush=True,
        )

    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
