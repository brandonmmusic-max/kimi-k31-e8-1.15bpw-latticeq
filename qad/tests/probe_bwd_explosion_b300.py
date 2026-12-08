#!/usr/bin/env python3
"""90-second surgical backward-explosion & determinism probe on 8x B300:
  1. Check determinism of `forward_hidden(use_checkpoint=False)` twice in a row + `use_checkpoint=True`
     with `cpu_offload_ckpt=False` vs `True`.
  2. Inspect `vocab_parallel_sparse_kl` gradient `dL/dh` at L92 output (with `kl_tail` ON vs OFF,
     min `1 - q_topk_sum`, max `|dL/dh|`, exact finite-diff check on `h`!).
  3. Record exact `||dL/d(prefix_l)||` and `||dL/d(delta_l)||` across ALL 93 layers `L92 -> L0`
     to pinpoint the EXACT layer & submodule where gradient norm explodes (e.g., L49 `routed_up` = 34,250).
  4. Compare `kimi31_kda_triton` vs PyTorch fallback KDA on `L49`..`L92` if KDA is where grad jumps.
"""
from __future__ import annotations

import os
import time
from pathlib import Path

import torch
import torch.distributed as dist

from kimi31_e8_modules import Kimi31Config, Kimi31E8QADModel, vocab_parallel_sparse_kl
from train_kimi31_e8_qad_b300 import SparseTeacherShardStream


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
    teacher_dir = Path("/mnt/nvme/kimi31/teacher_shards_wave1")

    t0 = time.perf_counter()
    cfg = Kimi31Config.from_model_dir(model_dir)
    model = Kimi31E8QADModel(
        cfg, tp_group=tp_group, tp_rank=rank, tp_size=world_size, use_sglang_kda_eval=True
    ).to(device)
    model.load_base_non_routed_weights(model_dir, device, absorb_hadamard_on_load=True)
    model.load_encoded_e8_dir(encoded_dir, device)

    # Use 1 single 4K sequence (fast ~2s/pass, zero OOM even without offload!) AND 1 8K sequence
    stream = SparseTeacherShardStream(teacher_dir, domain_balance="50_50", seed=20261205)
    b8 = SparseTeacherShardStream._load_batch_cpu(stream.next_paths(2, is_long=True))
    stream.close()
    ids = b8["input_ids"].to(device)
    t_ids = b8["topk_ids"].to(device)
    t_probs = b8["topk_probs"].to(device)
    t_tail = b8["tail_mass"].to(device)

    # 1. Determinism check on identical weights!
    model.train()
    with torch.no_grad():
        h_a, _, _ = model.forward_hidden(ids, use_checkpoint=False)
        kl_a = float(vocab_parallel_sparse_kl(
            h_a, model.lm_head, t_ids, t_probs, t_tail,
            vocab_start=model.vocab_start, vocab_end=model.vocab_end, tp_group=tp_group, tp_size=world_size,
        ).item())
        h_b, _, _ = model.forward_hidden(ids, use_checkpoint=False)
        kl_b = float(vocab_parallel_sparse_kl(
            h_b, model.lm_head, t_ids, t_probs, t_tail,
            vocab_start=model.vocab_start, vocab_end=model.vocab_end, tp_group=tp_group, tp_size=world_size,
        ).item())
        h_diff = float((h_a - h_b).abs().max().item())
    if rank == 0:
        print(
            f"\n=== 1. FORWARD DETERMINISM (B=2, 8K, load={time.perf_counter()-t0:.1f}s) ===\n"
            f"  runA kl={kl_a:.6f} | runB kl={kl_b:.6f} | diff={kl_b - kl_a:+.6e} | max|hA-hB|={h_diff:.6e}",
            flush=True,
        )

    # 2. Direct inspection of vocab_parallel_sparse_kl backward on h_a (tail ON vs tail OFF + finite diff on h_a!)
    h_in = h_a.detach().clone().requires_grad_(True)
    kl_on = vocab_parallel_sparse_kl(
        h_in, model.lm_head, t_ids, t_probs, t_tail,
        vocab_start=model.vocab_start, vocab_end=model.vocab_end, tp_group=tp_group, tp_size=world_size,
    )
    kl_on.backward()
    gh_on = h_in.grad.detach().float().clone()

    # Exact finite diff on h_a along gh_on direction!
    with torch.no_grad():
        gh_unit = gh_on / (gh_on.norm() + 1e-12)
        eps_h = 1e-2  # small in hidden space (h_rms ~ 2.0, BF16 ULP ~ 0.015)
        h_pert = (h_a.float() - eps_h * gh_unit).to(h_a.dtype)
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
            f"\n=== 2. LM-HEAD SPARSE KL GRADIENT CHECK ===\n"
            f"  tail ON : kl={float(kl_on):.6f} | ||dL/dh||={float(gh_on.norm()):.4e} | max|dL/dh|={float(gh_on.abs().max()):.4e}\n"
            f"            FD check: pred={pred_dkl:+.6e} act={kl_pert - float(kl_on):+.6e} ratio={(kl_pert - float(kl_on))/pred_dkl:+.4f}\n"
            f"  tail OFF: kl={float(kl_off):.6f} | ||dL/dh||={float(gh_off.norm()):.4e} | max|dL/dh|={float(gh_off.abs().max()):.4e} | cos(on,off)={float(torch.nn.functional.cosine_similarity(gh_on.flatten(), gh_off.flatten(), dim=0)):+.4f}",
            flush=True,
        )
    del h_a, h_b, h_in, h_in2, gh_on, gh_off

    # 3. Layer-by-layer ||dL/d(prefix_l)|| and ||dL/d(mlp_out_l)|| profile across ALL 93 layers (B=1, 8K)!
    # Also test BOTH cpu_offload_ckpt=False AND cpu_offload_ckpt=True!
    ids1 = ids[:1]
    t_ids1, t_probs1, t_tail1 = t_ids[:1], t_probs[:1], t_tail[:1]
    for offload_flag in (False, True):
        for p in model.parameters():
            p.grad = None
        layer_gn: dict[int, tuple[float, float]] = {}
        handles = []
        for l_idx, layer in enumerate(model.layers):
            def _make_hook(li):
                def _hk(_mod, _gin, gout):
                    # gout[0] is grad wrt prefix_out, gout[1] is grad wrt mlp_delta
                    g0 = float(gout[0].detach().float().norm().item()) if gout[0] is not None else -1.0
                    g1 = float(gout[1].detach().float().norm().item()) if gout[1] is not None else -1.0
                    layer_gn[li] = (g0, g1)
                return _hk
            handles.append(layer.register_full_backward_hook(_make_hook(l_idx)))

        h, _, _ = model.forward_hidden(ids1, use_checkpoint=True, cpu_offload_ckpt=offload_flag)
        kl = vocab_parallel_sparse_kl(
            h, model.lm_head, t_ids1, t_probs1, t_tail1,
            vocab_start=model.vocab_start, vocab_end=model.vocab_end, tp_group=tp_group, tp_size=world_size,
        )
        kl.backward()
        for hh in handles:
            hh.remove()

        if rank == 0:
            g49 = float(model.layers[49].mlp.routed_expert_up_proj.grad.float().norm().item())
            g92 = float(model.layers[92].mlp.routed_expert_up_proj.grad.float().norm().item())
            gc49 = float(model.layers[49].mlp.coupled_scales.grad.float().norm().item())
            print(
                f"\n=== 3. LAYER GRAD PROFILE (B=1 8K, cpu_offload_ckpt={offload_flag}) ===\n"
                f"  kl={float(kl):.6f} | L49.routed_up.gn={g49:.4e} | L92.routed_up.gn={g92:.4e} | L49.coupled.gn={gc49:.4e}",
                flush=True,
            )
            # Print every 6th layer + any layer where grad norm jumps > 2x!
            prev_g = None
            for li in range(92, -1, -1):
                g0, g1 = layer_gn.get(li, (-1.0, -1.0))
                jump = (prev_g is not None and g0 > 1.8 * max(prev_g, 1e-9))
                if li % 6 == 0 or li in (92, 91, 90, 51, 50, 49, 48, 37, 36, 1, 0) or jump:
                    kind = "DSA" if model.layers[li].is_dsa else "KDA"
                    wup = float(model.layers[li].mlp.routed_expert_up_proj.grad.float().norm().item()) if model.layers[li].is_moe else 0.0
                    print(f"  L{li:02d} ({kind}): d_pref={g0:10.3e}  d_mlp={g1:10.3e}  up_gn={wup:10.3e}{'  <-- JUMP!' if jump else ''}")
                prev_g = g0
            print(flush=True)

    # 4. Exact small-step FP32 finite-difference check on L49.routed_up (no BF16 quantization!)
    # Compare kl(w49 - eps*g49/||g49||) vs kl(w49) at eps=1e-7 (tiny relative to w_rms=1.25e-4 -> 0.08%!)
    # Wait: L49.routed_up is BF16! Convert ONLY L49.routed_up's perturbation to check exact linearity in FP32?
    # Better: check exact linearity on L49.coupled_scales (which IS FP32!!) at eps = 1e-6 (0.0001% move!!)!
    p_c49 = model.layers[49].mlp.coupled_scales
    g_c49 = p_c49.grad.detach().float().clone()
    bk_c49 = p_c49.data.detach().clone()
    with torch.no_grad():
        h0, _, _ = model.forward_hidden(ids1, use_checkpoint=False)
        kl_base = float(vocab_parallel_sparse_kl(
            h0, model.lm_head, t_ids1, t_probs1, t_tail1,
            vocab_start=model.vocab_start, vocab_end=model.vocab_end, tp_group=tp_group, tp_size=world_size,
        ).item())
        for eps in (1e-6, 1e-5, 1e-4, 1e-3):
            step = -eps * torch.sign(g_c49)
            p_c49.data.copy_(bk_c49 + step)
            ip = (g_c49.double() * step.double()).sum()
            dist.all_reduce(ip, op=dist.ReduceOp.SUM, group=tp_group)
            hp, _, _ = model.forward_hidden(ids1, use_checkpoint=False)
            kl_p = float(vocab_parallel_sparse_kl(
                hp, model.lm_head, t_ids1, t_probs1, t_tail1,
                vocab_start=model.vocab_start, vocab_end=model.vocab_end, tp_group=tp_group, tp_size=world_size,
            ).item())
            if rank == 0:
                print(
                    f"  [FD L49.coupled_scales (FP32)] eps={eps:.0e} | pred={float(ip):+.6e} | "
                    f"act={kl_p - kl_base:+.6e} | ratio={(kl_p - kl_base)/float(ip):+.4f}",
                    flush=True,
                )
        p_c49.data.copy_(bk_c49)

    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
