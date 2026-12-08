#!/usr/bin/env python3
"""Fast 8x B300 X-ray diagnostic on Stage 1 step_0010:
  1. Official 16x8K + 16x2K FP64 sealed canary on step_0010 (exact ground truth vs Post-PTQ).
  2. Per-bucket AND Top-30 individual-parameter grad-norm breakdown on Step 6 (8K) & Step 10 (4K) shards,
     pinpointing which exact parameter inside `attn_proj` produced gn=31,757 / gn=38,218.
  3. Per-module forward+backward timing breakdown (KDA vs MLA+DSA vs Latent-MoE vs LM-head) at mb=2 8K.
"""
from __future__ import annotations

import json
import os
import time
from collections import defaultdict
from pathlib import Path

import torch
import torch.distributed as dist

from eval_kimi31_fp64_b300 import run_sealed_eval_kimi31
from kimi31_e8_modules import Kimi31Config, Kimi31E8QADModel, vocab_parallel_sparse_kl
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
    ckpt_dir = Path("/mnt/nvme/kimi31_sub2bit/qad_run/stage1/step_0010")
    sealed_dir = Path("/mnt/nvme/kimi31/sealed_teacher_logits")
    teacher_dir = Path("/mnt/nvme/kimi31/teacher_shards_wave1")
    out_json = Path("/mnt/nvme/kimi31_sub2bit/qad_run/eval_canary_stage1_step0010.json")

    t0 = time.perf_counter()
    cfg = Kimi31Config.from_model_dir(model_dir)
    model = Kimi31E8QADModel(
        cfg, tp_group=tp_group, tp_rank=rank, tp_size=world_size, use_sglang_kda_eval=True
    ).to(device)
    model.load_base_non_routed_weights(model_dir, device, absorb_hadamard_on_load=True)
    model.load_encoded_e8_dir(encoded_dir, device)
    model.load_delta_checkpoint(ckpt_dir, device)
    if rank == 0:
        print(f"[DIAG] Loaded step_0010 in {time.perf_counter() - t0:.1f}s", flush=True)

    # 1. Exact 16x8K + 16x2K FP64 sealed canary on step_0010
    model.eval()
    ev = run_sealed_eval_kimi31(
        model, sealed_dir, device=device, tp_rank=rank, tp_size=world_size, tp_group=tp_group,
        full_suite=False, include_2k=True,
    )
    if rank == 0 and ev:
        out_json.write_text(json.dumps(ev, indent=2) + "\n")
        os.chmod(out_json, 0o644)
        c8 = ev["canary_8k"]
        c2 = ev["canary_2k"]
        print(
            f"\n=== STEP_0010 SEALED CANARY ===\n"
            f"8K: mean={c8['mean_kld']:.6f} eq11={c8['equal_11_domain_kld']:.6f} "
            f"med={c8['median']:.6f} p90={c8['p90']:.4f} p99={c8['p99']:.4f} p99.9={c8['p99_9']:.4f} top1={c8['top1_pct']:.2f}%\n"
            f"    domains={c8['per_domain']}\n"
            f"2K: mean={c2['mean_kld']:.6f} eq11={c2['equal_11_domain_kld']:.6f} "
            f"med={c2['median']:.6f} p90={c2['p90']:.4f} p99={c2['p99']:.4f} p99.9={c2['p99_9']:.4f} top1={c2['top1_pct']:.2f}%\n"
            f"    domains={c2['per_domain']}\n",
            flush=True,
        )

    # 2. Exact per-parameter grad-norm X-ray on Step 6 (8K) & Step 10 (4K) microbatches!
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
    replicated_ids = {id(p) for p in replicated}
    p_to_bucket: dict[int, str] = {}
    for g in groups:
        bk = "routed_up" if g["name"].startswith("routed_up_") else g["name"]
        for p in g["params"]:
            p_to_bucket[id(p)] = bk
    name_by_id = {id(p): n for n, p in model.named_parameters()}

    # Advance shard stream to exact Step 6 (after 4x32=128 long + 1x64=64 short) and Step 10!
    stream = SparseTeacherShardStream(teacher_dir, domain_balance="50_50", seed=20261205)
    step_batches = {}
    for st in range(1, 11):
        is_long = (st % 5) != 0
        n_seqs = 32 if is_long else 64
        ps = stream.next_paths(n_seqs, is_long)
        if st in (6, 10):
            step_batches[st] = (ps, is_long)
    stream.close()

    model.train()
    for tag_step, max_mbs in ((6, 4), (10, 4)):
        ps, is_long = step_batches[tag_step]
        mb = 2 if is_long else 4
        for p in model.parameters():
            p.grad = None
        torch.cuda.synchronize()
        t_fb = time.perf_counter()
        tot_kl = 0.0
        for mi in range(max_mbs):
            batch = SparseTeacherShardStream._load_batch_cpu(ps[mi * mb : (mi + 1) * mb])
            ids = batch["input_ids"].to(device)
            t_ids = batch["topk_ids"].to(device)
            t_probs = batch["topk_probs"].to(device)
            t_tail = batch["tail_mass"].to(device)
            d_ids = batch["idx_topk_ids"].to(device) if "idx_topk_ids" in batch else None
            d_probs = batch["idx_topk_probs"].to(device) if "idx_topk_probs" in batch else None
            r_ids = batch["router_topk_ids"].to(device) if "router_topk_ids" in batch else None
            r_sc = batch["router_topk_biased_scores"].to(device) if "router_topk_biased_scores" in batch else None
            hidden, idx_loss, rtr_loss = model.forward_hidden(
                ids,
                dsa_target_ids=d_ids,
                dsa_target_probs=d_probs,
                dsa_stride=int(batch.get("idx_stride", 4)),
                router_target_ids=r_ids,
                router_target_scores=r_sc,
                router_stride=int(batch.get("router_stride", 8)),
                router_aux_tau=0.25,
                use_checkpoint=True,
                cpu_offload_ckpt=True,
            )
            kl = vocab_parallel_sparse_kl(
                hidden, model.lm_head, t_ids, t_probs, t_tail,
                vocab_start=model.vocab_start, vocab_end=model.vocab_end, tp_group=tp_group, tp_size=world_size,
            )
            ((kl + 0.02 * idx_loss) / float(max_mbs)).backward()
            tot_kl += float(kl.detach().item()) / float(max_mbs)
        torch.cuda.synchronize()
        dt_fb = time.perf_counter() - t_fb

        # Compute exact TP-aggregated grad norm per parameter and per logical bucket/suffix
        b_sq: dict[str, float] = defaultdict(float)
        suf_sq: dict[str, float] = defaultdict(float)
        per_param: list[tuple[float, float, str, str]] = []
        for n, p in model.named_parameters():
            if p.grad is None:
                continue
            sq_loc = p.grad.detach().float().square().sum()
            if id(p) in sharded_ids:
                dist.all_reduce(sq_loc, op=dist.ReduceOp.SUM, group=tp_group)
            gn = float(sq_loc.sqrt().item())
            w_rms = float(p.data.detach().float().square().mean().sqrt().item())
            bk = p_to_bucket.get(id(p), "other")
            b_sq[bk] += gn * gn
            if bk == "attn_proj":
                suf = n.split(".")[-1]
                kind = "dsa" if model.layers[int(n.split(".")[1])].is_dsa else "kda"
                suf_sq[f"{kind}.{suf}"] += gn * gn
            per_param.append((gn, gn / max(w_rms, 1e-8), bk, n))

        if rank == 0:
            print(f"\n=== GRAD X-RAY ON STEP {tag_step} ({'8K' if is_long else '4K'}, {max_mbs} mbs, kl={tot_kl:.5f}, {dt_fb/max_mbs:.2f}s/mb) ===", flush=True)
            print("Bucket grad norms:", {k: round(v ** 0.5, 2) for k, v in sorted(b_sq.items(), key=lambda kv: -kv[1])}, flush=True)
            print("attn_proj sub-family grad norms:", {k: round(v ** 0.5, 2) for k, v in sorted(suf_sq.items(), key=lambda kv: -kv[1])}, flush=True)
            per_param.sort(key=lambda t: -t[0])
            print("Top-25 params by grad_norm:")
            for gn, ratio, bk, n in per_param[:25]:
                print(f"  gn={gn:11.2f}  gn/w_rms={ratio:13.1f}  [{bk:20s}]  {n}")
            print(flush=True)

    # 3. Quick single-layer module timing breakdown on 1x (B=2, T=8192) microbatch (KDA vs MLA vs MoE vs LM-head)
    batch = SparseTeacherShardStream._load_batch_cpu(step_batches[6][0][:2])
    ids = batch["input_ids"].to(device)
    t_ids = batch["topk_ids"].to(device)
    t_probs = batch["topk_probs"].to(device)
    t_tail = batch["tail_mass"].to(device)
    d_ids = batch["idx_topk_ids"].to(device)
    d_probs = batch["idx_topk_probs"].to(device)
    with torch.no_grad():
        x = model.embed_tokens(ids).to(torch.bfloat16)
    x_req = x.detach().requires_grad_(True)

    timings: dict[str, float] = {}
    def _bench(label: str, fn):
        torch.cuda.synchronize()
        ts = time.perf_counter()
        out = fn()
        if isinstance(out, tuple):
            loss = out[0].float().square().mean()
        else:
            loss = out.float().square().mean()
        loss.backward()
        torch.cuda.synchronize()
        timings[label] = (time.perf_counter() - ts) * 1000.0
        for p in model.parameters():
            p.grad = None
        if x_req.grad is not None:
            x_req.grad = None

    _bench("L1_KDA_attn (x69)", lambda: model.layers[1].self_attn(x_req))
    _bench("L3_MLA_DSA_attn (x24)", lambda: model.layers[3].self_attn(x_req, dsa_target_ids=d_ids[:, 0], dsa_target_probs=d_probs[:, 0], dsa_stride=4))
    _bench("L1_E8_LatentMoE (x92)", lambda: model.layers[1].mlp(x_req))
    _bench("LM_head_sparse_kl (x1)", lambda: vocab_parallel_sparse_kl(
        x_req, model.lm_head, t_ids, t_probs, t_tail,
        vocab_start=model.vocab_start, vocab_end=model.vocab_end, tp_group=tp_group, tp_size=world_size,
    ))
    if rank == 0:
        est_kda = timings["L1_KDA_attn (x69)"] * 69 / 1000.0
        est_mla = timings["L3_MLA_DSA_attn (x24)"] * 24 / 1000.0
        est_moe = timings["L1_E8_LatentMoE (x92)"] * 92 / 1000.0
        est_lm = timings["LM_head_sparse_kl (x1)"] / 1000.0
        print(
            f"\n=== PER-MODULE FWD+BWD TIMING (B=2, 8K) ===\n"
            f"  1x KDA: {timings['L1_KDA_attn (x69)']:.1f}ms -> x69 = {est_kda:.2f}s\n"
            f"  1x MLA+DSA: {timings['L3_MLA_DSA_attn (x24)']:.1f}ms -> x24 = {est_mla:.2f}s\n"
            f"  1x E8-MoE: {timings['L1_E8_LatentMoE (x92)']:.1f}ms -> x92 = {est_moe:.2f}s\n"
            f"  1x LM-head: {timings['LM_head_sparse_kl (x1)']:.1f}ms -> x1 = {est_lm:.2f}s\n"
            f"  Sum (w/o ckpt recompute): {est_kda+est_mla+est_moe+est_lm:.2f}s\n",
            flush=True,
        )

    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
