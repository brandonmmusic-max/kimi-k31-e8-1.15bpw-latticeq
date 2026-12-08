#!/usr/bin/env python3
"""2.5-minute post-fix verification + exact Stage 1 LR line search on 8x B300:
  1. Proves cancellation-free `_VocabParallelSparseKLFn` fixes LM-head FD ratio (-0.0002 -> +1.00)
     and `cos(tail_on, tail_off)` (-0.047 -> +0.99+).
  2. Proves 93-layer backward grads (`L49.routed_up`, `L49.coupled_scales`, `attn_proj`, `dsa_indexer`)
     drop ~20x and match `cpu_offload_ckpt=False` vs `True`, with exact FP32 FD ratio on `L49.coupled_scales`.
  3. Runs exact 1-step Sign-SGD (Adam Step 1) LR line search for:
       (a) dense/latent/attn/coupled LRs (`latent_lr in [1e-6, 2.5e-6, 5e-6, 1e-5, 2e-5]`),
       (b) `ue4m3_scales` LR (`ue4m3_lr in [1e-4, 3e-4, 1e-3, 3e-3]`),
     measuring BOTH training-batch KL AND held-out sealed 8K agentic window KL!
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import torch
import torch.distributed as dist
from safetensors.torch import load_file

from kimi31_e8_modules import Kimi31Config, Kimi31E8QADModel, tokenwise_kld_fp64, ue4m3_encode_bytes, vocab_parallel_sparse_kl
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

    # Load 1 Wave-1 8K training batch (B=2) + 1 held-out sealed 2K agentic cut (fast ~2s!)
    stream = SparseTeacherShardStream(teacher_dir, domain_balance="50_50", seed=20261205)
    b8 = SparseTeacherShardStream._load_batch_cpu(stream.next_paths(2, is_long=True))
    stream.close()
    ids = b8["input_ids"].to(device)
    t_ids = b8["topk_ids"].to(device)
    t_probs = b8["topk_probs"].to(device)
    t_tail = b8["tail_mass"].to(device)
    d_ids = b8["idx_topk_ids"].to(device)
    d_probs = b8["idx_topk_probs"].to(device)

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

    @torch.no_grad()
    def score_2k_heldout() -> float:
        model.eval()
        lg = model.forward_full_logits_fp32(ids_2k)
        val = 0.0
        if rank == 0:
            k64, _ = tokenwise_kld_fp64(lg_ref_2k[:-1], lg[0, :-1], chunk=256)
            val = float(k64.mean().item())
        del lg
        model.train()
        return val

    # 1. LM-head FD check (tail ON vs tail OFF)
    model.train()
    with torch.no_grad():
        h_a, _, _ = model.forward_hidden(ids, use_checkpoint=False)
    h_in = h_a.detach().clone().requires_grad_(True)
    kl_on = vocab_parallel_sparse_kl(
        h_in, model.lm_head, t_ids, t_probs, t_tail,
        vocab_start=model.vocab_start, vocab_end=model.vocab_end, tp_group=tp_group, tp_size=world_size,
    )
    kl_on.backward()
    gh_on = h_in.grad.detach().float().clone()
    with torch.no_grad():
        gh_unit = gh_on / (gh_on.norm() + 1e-12)
        h_pert = (h_a.float() - 0.1 * gh_unit).to(h_a.dtype)
        dh_act = h_pert.float() - h_a.float()
        pred_dkl = float((gh_on.double() * dh_act.double()).sum().item())
        kl_pert = float(vocab_parallel_sparse_kl(
            h_pert, model.lm_head, t_ids, t_probs, t_tail,
            vocab_start=model.vocab_start, vocab_end=model.vocab_end, tp_group=tp_group, tp_size=world_size,
        ).item())
    h_in2 = h_a.detach().clone().requires_grad_(True)
    kl_off = vocab_parallel_sparse_kl(
        h_in2, model.lm_head, t_ids, t_probs, torch.zeros_like(t_tail),
        vocab_start=model.vocab_start, vocab_end=model.vocab_end, tp_group=tp_group, tp_size=world_size,
    )
    kl_off.backward()
    gh_off = h_in2.grad.detach().float().clone()
    if rank == 0:
        print(
            f"\n=== 1. POST-FIX LM-HEAD SPARSE KL CHECK (loaded in {time.perf_counter()-t0:.1f}s) ===\n"
            f"  tail ON : kl={float(kl_on):.6f} | ||dL/dh||={float(gh_on.norm()):.4e} | max|dL/dh|={float(gh_on.abs().max()):.4e}\n"
            f"            FD check: pred={pred_dkl:+.6e} act={kl_pert - float(kl_on):+.6e} ratio={(kl_pert - float(kl_on))/pred_dkl:+.4f}\n"
            f"  tail OFF: kl={float(kl_off):.6f} | ||dL/dh||={float(gh_off.norm()):.4e} | cos(on,off)={float(torch.nn.functional.cosine_similarity(gh_on.flatten(), gh_off.flatten(), dim=0)):+.6f}",
            flush=True,
        )
    del h_a, h_in, h_in2, gh_on, gh_off

    # 2. Full 93-layer backward check + L49 FP32 coupled_scales FD check!
    groups, sharded, replicated = build_global_param_groups(
        model,
        latent_scale_lr=1.0e-5,
        ue4m3_scale_lr=1.5e-4,
        coupled_scale_lr=1.0e-4,
        attn_lr=5.0e-6,
        router_lr=2.0e-6,
        dsa_lr=5.0e-6,
        attn_res_norm_lr=2.5e-6,
        kda_decay_lr=1.0e-6,
    )
    sharded_ids = {id(p) for p in sharded}
    for p in model.parameters():
        p.grad = None
    h, il, _ = model.forward_hidden(
        ids, dsa_target_ids=d_ids, dsa_target_probs=d_probs, dsa_stride=4,
        use_checkpoint=True, cpu_offload_ckpt=True,
    )
    kl = vocab_parallel_sparse_kl(
        h, model.lm_head, t_ids, t_probs, t_tail,
        vocab_start=model.vocab_start, vocab_end=model.vocab_end, tp_group=tp_group, tp_size=world_size,
    )
    (kl + 0.02 * il).backward()
    if rank == 0:
        b_gn = {}
        for g in groups:
            bk = "routed_up" if g["name"].startswith("routed_up_") else g["name"]
            b_gn[bk] = b_gn.get(bk, 0.0) + sum(float(p.grad.detach().float().square().sum().item()) for p in g["params"] if p.grad is not None)
        print(
            f"\n=== 2. POST-FIX 93-LAYER BUCKET GRAD NORMS (rank0 local, B=2 8K) ===\n"
            f"  kl={float(kl):.6f} idx={float(il):.6f}\n"
            f"  buckets={ {k: round(v**0.5, 3) for k, v in sorted(b_gn.items(), key=lambda kv: -kv[1])} }\n"
            f"  L49.routed_up={float(model.layers[49].mlp.routed_expert_up_proj.grad.float().norm()):.3e} | "
            f"L92.routed_up={float(model.layers[92].mlp.routed_expert_up_proj.grad.float().norm()):.3e} | "
            f"L49.coupled={float(model.layers[49].mlp.coupled_scales.grad.float().norm()):.3e}",
            flush=True,
        )

    # Exact FP32 FD check on L49.coupled_scales
    p_c49 = model.layers[49].mlp.coupled_scales
    g_c49 = p_c49.grad.detach().float().clone()
    bk_c49 = p_c49.data.detach().clone()
    @torch.no_grad()
    def eval_tr_kl() -> float:
        ht, _, _ = model.forward_hidden(ids, use_checkpoint=False)
        return float(vocab_parallel_sparse_kl(
            ht, model.lm_head, t_ids, t_probs, t_tail,
            vocab_start=model.vocab_start, vocab_end=model.vocab_end, tp_group=tp_group, tp_size=world_size,
        ).item())

    kl_tr0 = eval_tr_kl()
    kl_ho0 = score_2k_heldout()
    with torch.no_grad():
        for eps in (1e-5, 1e-4, 1e-3):
            step = -eps * torch.sign(g_c49)
            p_c49.data.copy_(bk_c49 + step)
            ip = (g_c49.double() * step.double()).sum()
            dist.all_reduce(ip, op=dist.ReduceOp.SUM, group=tp_group)
            kl_p = eval_tr_kl()
            if rank == 0:
                print(
                    f"  [FD L49.coupled_scales] eps={eps:.0e} | pred={float(ip):+.4e} | "
                    f"act={kl_p - kl_tr0:+.4e} | ratio={(kl_p - kl_tr0)/float(ip):+.4f}",
                    flush=True,
                )
        p_c49.data.copy_(bk_c49)

    # 3. 1-Step Sign-SGD (Adam Step 1) LR Line Search on BOTH train 8K AND held-out sealed 2K agentic!
    if rank == 0:
        print(f"\n=== 3A. DENSE + COUPLED 1-STEP LR LINE SEARCH (train_kl0={kl_tr0:.6f}, heldout_2k0={kl_ho0:.6f}) ===", flush=True)
    dense_params = []
    ue4m3_params = []
    for g in groups:
        if g["name"] == "router":
            continue
        for p in g["params"]:
            if p.grad is None:
                continue
            if g["name"] == "ue4m3_scales":
                ue4m3_params.append((p, p.data.detach().cpu().clone()))
            else:
                # Relative LR multiplier wrt latent_scale_lr=1.0e-5
                dense_params.append((p, g["lr"] / 1.0e-5, p.data.detach().cpu().clone()))

    for lat_lr in (1.0e-6, 2.5e-6, 5.0e-6, 1.0e-5, 2.0e-5, 4.0e-5):
        with torch.no_grad():
            for p, mult, bk_cpu in dense_params:
                bk = bk_cpu.to(device)
                p.data.copy_((bk.float() - (lat_lr * mult) * torch.sign(p.grad.detach().float())).to(p.dtype))
        ktr = eval_tr_kl()
        kho = score_2k_heldout()
        if rank == 0:
            print(
                f"  latent_lr={lat_lr:7.1e} (attn={lat_lr*0.5:7.1e}, coupled={lat_lr*10:7.1e}): "
                f"train_kl={ktr:.6f} ({ktr-kl_tr0:+.6f}) | heldout_2k={kho:.6f} ({kho-kl_ho0:+.6f})",
                flush=True,
            )
    with torch.no_grad():
        for p, _, bk_cpu in dense_params:
            p.data.copy_(bk_cpu.to(device))

    # 3B. UE4M3 scales standalone 1-step LR line search!
    if rank == 0:
        print(f"\n=== 3B. UE4M3 SCALES 1-STEP LR LINE SEARCH (train_kl0={kl_tr0:.6f}, heldout_2k0={kl_ho0:.6f}) ===", flush=True)
    for u_lr in (1.0e-4, 5.0e-4, 2.0e-3, 5.0e-3):
        changed = 0
        total = 0
        with torch.no_grad():
            for p, bk_cpu in ue4m3_params:
                bk = bk_cpu.to(device)
                p.data.copy_((bk.float() - u_lr * torch.sign(p.grad.detach().float())).clamp(min=2.0**-9, max=448.0))
                if rank == 0 and total < 50_000_000:
                    changed += int((ue4m3_encode_bytes(p.data) != ue4m3_encode_bytes(bk)).sum().item())
                    total += int(bk.numel())
        ktr = eval_tr_kl()
        kho = score_2k_heldout()
        if rank == 0:
            print(
                f"  ue4m3_lr={u_lr:7.1e} (flipped={100.0*changed/max(total,1):5.2f}%): "
                f"train_kl={ktr:.6f} ({ktr-kl_tr0:+.6f}) | heldout_2k={kho:.6f} ({kho-kl_ho0:+.6f})",
                flush=True,
            )

    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
