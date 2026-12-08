#!/usr/bin/env python3
"""Quick 1-load B300 determinism check after patching use_sglang_kda_eval checkpoint guard."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import torch
import torch.distributed as dist

from kimi31_e8_modules import Kimi31Config, Kimi31E8QADModel, vocab_parallel_sparse_kl
from train_kimi31_e8_qad_b300 import SparseTeacherShardStream


def _cos_rel(a: torch.Tensor, b: torch.Tensor) -> tuple[float, float, float]:
    af = a.reshape(-1).double()
    bf = b.reshape(-1).double()
    dot = float((af * bf).sum().item())
    na = float(af.norm().item())
    nb = float(bf.norm().item())
    nd = float((af - bf).norm().item())
    return round(dot / max(na * nb, 1e-30), 6), round(nd / max(na, 1e-30), 6), round(nb / max(na, 1e-30), 6)


def main() -> None:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    dist.init_process_group(backend="nccl")
    tp_group = dist.group.WORLD
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

    t0 = time.perf_counter()
    model_dir = Path("/mnt/nvme/models/Kimi-K3.1-Pro")
    cfg = Kimi31Config.from_model_dir(model_dir)
    model = Kimi31E8QADModel(cfg, tp_group=tp_group, tp_rank=rank, tp_size=world_size, use_sglang_kda_eval=True).to(device)
    model.load_base_non_routed_weights(model_dir, device, absorb_hadamard_on_load=True)
    model.load_encoded_e8_dir(Path("/mnt/nvme/kimi31_sub2bit/encoded_swapped"), device)
    model.load_delta_checkpoint(Path("/mnt/nvme/kimi31_sub2bit/encoded_swapped/swapped_delta"), device)

    stream = SparseTeacherShardStream("/mnt/nvme/kimi31/teacher_shards_stage2_w2", domain_balance="50_50", seed=20261207)
    b = stream._load_batch_cpu(stream.next_paths(1, is_long=True))
    stream.close()
    ids = b["input_ids"].to(device)
    t_ids = b["topk_ids"].to(device)
    t_probs = b["topk_probs"].to(device)
    t_tail = b["tail_mass"].to(device)

    for p in model.parameters():
        p.requires_grad = False
    moe = model.layers[49].mlp
    moe.coupled_scales.requires_grad = True
    moe.routed_expert_down_proj.requires_grad = True

    model.eval()
    with torch.no_grad():
        pref, pdel, blks = model.forward_prefix_to_layer(ids, stop_layer=49)

    def _run_once(use_ckpt: bool) -> tuple[float, torch.Tensor, torch.Tensor]:
        moe.coupled_scales.grad = None
        moe.routed_expert_down_proj.grad = None
        h, _, _ = model.forward_from_layer(49, pref, pdel, blks, use_checkpoint=use_ckpt, cpu_offload_ckpt=False)
        kl = vocab_parallel_sparse_kl(
            h, model.lm_head, t_ids, t_probs, t_tail,
            vocab_start=model.vocab_start, vocab_end=model.vocab_end, tp_group=tp_group, tp_size=world_size,
        )
        kl.backward()
        return float(kl.item()), moe.coupled_scales.grad.detach().float().clone(), moe.routed_expert_down_proj.grad.detach().float().clone()

    kl_a, gcp_a, gdn_a = _run_once(True)
    kl_b, gcp_b, gdn_b = _run_once(True)
    kl_nc, gcp_nc, gdn_nc = _run_once(False)

    res = {
        "kl_ckpt_1": round(kl_a, 6),
        "kl_ckpt_2": round(kl_b, 6),
        "kl_nockpt": round(kl_nc, 6),
        "kl_diff_ckpt_12": float(f"{abs(kl_a - kl_b):.2e}"),
        "kl_diff_ckpt_vs_nockpt": float(f"{abs(kl_a - kl_nc):.2e}"),
        "rep_ckpt_cp": _cos_rel(gcp_a, gcp_b),
        "rep_ckpt_dn": _cos_rel(gdn_a, gdn_b),
        "ckpt_vs_nockpt_cp": _cos_rel(gcp_a, gcp_nc),
        "ckpt_vs_nockpt_dn": _cos_rel(gdn_a, gdn_nc),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    if rank == 0:
        print(f"[DET-CHECK L49] {json.dumps(res)}", flush=True)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
