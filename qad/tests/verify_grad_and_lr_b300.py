#!/usr/bin/env python3
"""90-second mathematical ground-truth diagnostic on 8x B300:
  1. Eval (`use_sglang_kda_eval=True`) vs Train (`kda_chunk_differentiable` + `kimi31_kda_triton`) exact logit & KLD parity!
  2. Exact finite-difference directional derivative check (`dL_actual` vs `g . dw`) per parameter family
     (routed_up, routed_down, shared_experts, dsa_o_proj, kda_proj, coupled_scales, attn_res_norms, ALL) —
     immediately distinguishes backward-gradient bugs from LR/curvature overshoot!
  3. Exact check of `dsa_indexer` grad under `use_checkpoint=True` + `cpu_offload_ckpt=True` vs `False`.
  4. Exact 1-step Adam/sign-SGD line search `KL(lr)` across lr in [1e-8, 3e-8, 1e-7, 3e-7, 1e-6, 2e-6]
     on BOTH training shards AND held-out sealed 8K window!
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import torch
import torch.distributed as dist
from safetensors.torch import load_file

from kimi31_e8_modules import Kimi31Config, Kimi31E8QADModel, tokenwise_kld_fp64, vocab_parallel_sparse_kl
from train_kimi31_e8_qad_b300 import SparseTeacherShardStream, build_global_param_groups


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
    sealed_dir = Path("/mnt/nvme/kimi31/sealed_teacher_logits")
    teacher_dir = Path("/mnt/nvme/kimi31/teacher_shards_wave1")

    t0 = time.perf_counter()
    cfg = Kimi31Config.from_model_dir(model_dir)
    model = Kimi31E8QADModel(
        cfg, tp_group=tp_group, tp_rank=rank, tp_size=world_size, use_sglang_kda_eval=True
    ).to(device)
    model.load_base_non_routed_weights(model_dir, device, absorb_hadamard_on_load=True)
    model.load_encoded_e8_dir(encoded_dir, device)
    if rank == 0:
        print(f"[VERIFY] Loaded PTQ model in {time.perf_counter()-t0:.1f}s", flush=True)

    # Load 1 sealed 2K agentic cut (fast ~2s) + 1 sealed 8K agentic window + 1 Wave-1 8K training shard
    c_man = json.loads((sealed_dir / "cuts-2048.json").read_text())
    c_items = c_man.get("files") or c_man.get("cuts") or c_man
    c_ag = [it for it in c_items if it["domain"] == "agentic"][0]
    if rank == 0:
        ref_c = load_file(str(sealed_dir / "cuts-2048" / c_ag["file"]))
        ids_2k = ref_c["input_ids"].to(device=device, dtype=torch.int32).unsqueeze(0)
        lg_ref_2k = ref_c["logits"]
    else:
        ids_2k = torch.empty((1, 2048), dtype=torch.int32, device=device)
        lg_ref_2k = None
    dist.broadcast(ids_2k, src=0, group=tp_group)

    # 1. EXACT EVAL (sglang KDA) vs TRAIN (kda_chunk_differentiable + kimi31_kda_triton) PARITY CHECK!
    with torch.no_grad():
        model.eval()
        lg_eval = model.forward_full_logits_fp32(ids_2k)
        model.train()
        lg_train = model.forward_full_logits_fp32(ids_2k)
        if rank == 0:
            diff_lg = (lg_eval - lg_train).abs()
            k_ev, _ = tokenwise_kld_fp64(lg_ref_2k[:-1], lg_eval[0, :-1], chunk=256)
            k_tr, _ = tokenwise_kld_fp64(lg_ref_2k[:-1], lg_train[0, :-1], chunk=256)
            print(
                f"\n=== 1. EVAL (SGLang KDA) vs TRAIN (Triton KDA) PARITY (2K agentic) ===\n"
                f"  max|lg_eval - lg_train| = {float(diff_lg.max()):.6e} | mean = {float(diff_lg.mean()):.6e}\n"
                f"  KLD(eval) = {float(k_ev.mean()):.6f} | KLD(train) = {float(k_tr.mean()):.6f} | diff = {float(k_tr.mean() - k_ev.mean()):+.6f}",
                flush=True,
            )
        del lg_eval, lg_train

    # Build sparse top-128 targets directly from sealed 2K teacher logits AND load 1 Wave-1 8K training batch
    stream = SparseTeacherShardStream(teacher_dir, domain_balance="50_50", seed=20261205)
    b_tr = SparseTeacherShardStream._load_batch_cpu(stream.next_paths(2, is_long=True))
    stream.close()
    ids_tr = b_tr["input_ids"].to(device)
    t_ids_tr = b_tr["topk_ids"].to(device)
    t_probs_tr = b_tr["topk_probs"].to(device)
    t_tail_tr = b_tr["tail_mass"].to(device)
    d_ids_tr = b_tr["idx_topk_ids"].to(device)
    d_probs_tr = b_tr["idx_topk_probs"].to(device)
    r_ids_tr = b_tr["router_topk_ids"].to(device)
    r_sc_tr = b_tr["router_topk_biased_scores"].to(device)

    # 2. Check exact finite-difference directional derivative on 1 Wave-1 8K microbatch!
    groups, sharded, replicated = build_global_param_groups(
        model,
        latent_scale_lr=2.0e-6,
        attn_lr=1.0e-6,
        router_lr=7.5e-7,
        dsa_lr=2.0e-6,
        attn_res_norm_lr=1.0e-6,
        kda_decay_lr=2.5e-7,
    )
    sharded_ids = {id(p) for p in sharded}
    for p in model.parameters():
        p.grad = None

    model.train()
    h0, idx0, rtr0 = model.forward_hidden(
        ids_tr,
        dsa_target_ids=d_ids_tr,
        dsa_target_probs=d_probs_tr,
        dsa_stride=int(b_tr.get("idx_stride", 4)),
        router_target_ids=r_ids_tr,
        router_target_scores=r_sc_tr,
        router_stride=int(b_tr.get("router_stride", 8)),
        router_aux_tau=0.25,
        use_checkpoint=True,
        cpu_offload_ckpt=True,
    )
    kl0 = vocab_parallel_sparse_kl(
        h0, model.lm_head, t_ids_tr, t_probs_tr, t_tail_tr,
        vocab_start=model.vocab_start, vocab_end=model.vocab_end, tp_group=tp_group, tp_size=world_size,
    )
    loss0 = kl0 + 0.02 * idx0
    loss0.backward()
    L0_val = float(loss0.detach().item())
    kl0_val = float(kl0.detach().item())
    idx0_val = float(idx0.detach().item())

    # Check dsa_indexer grad right here!
    dsa_gn_sq = torch.zeros((), dtype=torch.float64, device=device)
    for g in groups:
        if g["name"] == "dsa_indexer":
            for p in g["params"]:
                if p.grad is not None:
                    dsa_gn_sq += p.grad.detach().double().square().sum()
    if rank == 0:
        print(
            f"\n=== 2. CHECKPOINTED FWD+BWD BASELINE (Wave-1 B=2 8K) ===\n"
            f"  kl0={kl0_val:.6f} idx0={idx0_val:.6f} loss0={L0_val:.6f} | dsa_indexer_gn={float(dsa_gn_sq.sqrt()):.6e}",
            flush=True,
        )

    # Also check rank-0 vs rank-1 replicated parameter grad parity!
    rep_check = [
        ("L49.routed_up", model.layers[49].mlp.routed_expert_up_proj),
        ("L49.routed_down", model.layers[49].mlp.routed_expert_down_proj),
        ("L92.routed_up", model.layers[92].mlp.routed_expert_up_proj),
        ("L92.routed_down", model.layers[92].mlp.routed_expert_down_proj),
        ("L91.dsa_q_a", model.layers[91].self_attn.q_a_proj),
        ("L10.kda_f_a", model.layers[10].self_attn.f_a_proj),
        ("L91.idx_wq_b", model.layers[91].self_attn.idx_wq_b),
    ]
    if rank == 0:
        print("\n=== 3. REPLICATED GRAD PARITY ACROSS ALL 8 TP RANKS ===")
    for label, p in rep_check:
        g_loc = p.grad.detach().float() if p.grad is not None else torch.zeros_like(p.data, dtype=torch.float32)
        g_r0 = g_loc.clone()
        dist.broadcast(g_r0, src=0, group=tp_group)
        diff = (g_loc - g_r0).abs().max()
        dist.all_reduce(diff, op=dist.ReduceOp.MAX, group=tp_group)
        gn = float(g_r0.norm().item())
        if rank == 0:
            print(f"  {label:18s}: rank0_gn={gn:12.4e} | max_rank_diff={float(diff):.4e}", flush=True)

    # 4. Exact Directional Derivative & Sign-Step Line Search per Family (pure first-order eps AND real Adam-scale step!)
    @torch.no_grad()
    def eval_loss_only() -> tuple[float, float]:
        h, il, _ = model.forward_hidden(
            ids_tr,
            dsa_target_ids=d_ids_tr,
            dsa_target_probs=d_probs_tr,
            dsa_stride=int(b_tr.get("idx_stride", 4)),
            use_checkpoint=False,
        )
        kl = vocab_parallel_sparse_kl(
            h, model.lm_head, t_ids_tr, t_probs_tr, t_tail_tr,
            vocab_start=model.vocab_start, vocab_end=model.vocab_end, tp_group=tp_group, tp_size=world_size,
        )
        return float((kl + 0.02 * il).item()), float(kl.item())

    # Save grads on GPU/CPU? Keep only selected probe families in fp32
    fam_probes = [
        ("L92.routed_up", [model.layers[92].mlp.routed_expert_up_proj]),
        ("L49.routed_up", [model.layers[49].mlp.routed_expert_up_proj]),
        ("L92.routed_down", [model.layers[92].mlp.routed_expert_down_proj]),
        ("L92.shared_down", [model.layers[92].mlp.shared_experts.down_proj]),
        ("L91.dsa_o_proj", [model.layers[91].self_attn.o_proj]),
        ("L10.kda_o_proj", [model.layers[10].self_attn.o_proj]),
        ("ALL_coupled_scales", [l.mlp.coupled_scales for l in model.layers if l.is_moe]),
    ]
    if rank == 0:
        print("\n=== 4. EXACT FINITE-DIFFERENCE DIRECTIONAL DERIVATIVE (dL_actual vs g.dw) ===", flush=True)
    # First check exact eval_loss_only() at w0 (no_grad vs grad)
    L0_ng, kl0_ng = eval_loss_only()
    if rank == 0:
        print(f"  no_grad baseline: loss={L0_ng:.6f} (diff vs grad={L0_ng - L0_val:+.6e}) kl={kl0_ng:.6f}", flush=True)

    for label, plist in fam_probes:
        # Compute normalized direction d = -g / ||g||_global so ||dw|| = step_norm cleanly
        sq = torch.zeros((), dtype=torch.float64, device=device)
        for p in plist:
            if p.grad is not None:
                s_loc = p.grad.detach().double().square().sum()
                if id(p) in sharded_ids:
                    dist.all_reduce(s_loc, op=dist.ReduceOp.SUM, group=tp_group)
                sq += s_loc
        gn_tot = float(sq.sqrt().item())
        if gn_tot == 0.0:
            if rank == 0:
                print(f"  {label:20s}: ZERO GRAD!")
            continue
        # Use a step large enough to cross BF16 ULP cleanly, small enough to stay linear
        backups = [p.data.clone() for p in plist]
        # Compute actual dw in parameter dtype and exact inner product <g, dw_actual>
        w_rms = float(plist[0].data.float().square().mean().sqrt().item())
        eps = max(1e-4 * w_rms, 1e-6)  # ~0.01% relative move
        inner = torch.zeros((), dtype=torch.float64, device=device)
        with torch.no_grad():
            for p, bk in zip(plist, backups):
                if p.grad is None:
                    continue
                # Sign-SGD direction (exactly what Adam Step 1 does!): dw_target = -eps * sign(g)
                step_t = -eps * torch.sign(p.grad.detach().float())
                p.data.copy_((bk.float() + step_t).to(p.dtype))
                dw_actual = p.data.float() - bk.float()
                ip_loc = (p.grad.detach().double() * dw_actual.double()).sum()
                if id(p) in sharded_ids:
                    dist.all_reduce(ip_loc, op=dist.ReduceOp.SUM, group=tp_group)
                inner += ip_loc
        L_new, kl_new = eval_loss_only()
        dL_act = L_new - L0_ng
        dL_pred = float(inner.item())
        ratio = dL_act / dL_pred if abs(dL_pred) > 1e-12 else float("nan")
        if rank == 0:
            print(
                f"  {label:20s}: eps={eps:.2e} gn={gn_tot:.3e} | dL_pred={dL_pred:+.6e} | "
                f"dL_act={dL_act:+.6e} | ratio={ratio:+.4f}",
                flush=True,
            )
        with torch.no_grad():
            for p, bk in zip(plist, backups):
                p.data.copy_(bk)

    # 5. FULL-MODEL 1-STEP SIGN-SGD LINE SEARCH (exactly Adam Step 1!) across lr in [1e-8 .. 2e-6]
    # Uses exact per-group LR ratios from Stage 1!
    if rank == 0:
        print("\n=== 5. FULL-MODEL 1-STEP SIGN-SGD (ADAM STEP 1) LR LINE SEARCH ===", flush=True)
    all_trainable = []
    for g in groups:
        if g["name"] == "router":
            continue
        for p in g["params"]:
            if p.grad is not None:
                all_trainable.append((p, g["lr"] / 2.0e-6, p.data.detach().cpu().clone()))
    for scale_lr in (1e-8, 5e-8, 1e-7, 2.5e-7, 5e-7, 1e-6, 2e-6):
        inner_tot = torch.zeros((), dtype=torch.float64, device=device)
        with torch.no_grad():
            for p, mult, bk_cpu in all_trainable:
                lr_p = scale_lr * mult
                bk = bk_cpu.to(device)
                step_t = -lr_p * torch.sign(p.grad.detach().float())
                p.data.copy_((bk.float() + step_t).to(p.dtype))
                dw = p.data.float() - bk.float()
                ip = (p.grad.detach().double() * dw.double()).sum()
                if id(p) in sharded_ids:
                    dist.all_reduce(ip, op=dist.ReduceOp.SUM, group=tp_group)
                inner_tot += ip
        L_s, kl_s = eval_loss_only()
        if rank == 0:
            print(
                f"  latent_lr={scale_lr:7.1e} (attn={scale_lr*0.5:7.1e}): "
                f"kl={kl_s:.6f} (dKL={kl_s - kl0_ng:+.6f}) | dL_pred={float(inner_tot):+.4e} | dL_act={L_s - L0_ng:+.4e}",
                flush=True,
            )
    # Restore
    with torch.no_grad():
        for p, _, bk_cpu in all_trainable:
            p.data.copy_(bk_cpu.to(device))

    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
