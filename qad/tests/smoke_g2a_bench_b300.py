#!/usr/bin/env python3
"""Gate G2a Block-0 Smoke Benchmark on 8x B300 (1-load, 0-save, exact Stage 2 loop).

Benchmarks (K, mb_8k) tuples using the exact promoted Stage 2 Voronoi-Init +
Pinned-CPU AdamW + Pinned-CPU Grad Offload + Checkpoint CPU Offload pipeline on
Block 0 (L1..L{K}, worst-case HBM & runtime), sampling nvidia-smi HBM/power and
Host /proc/meminfo MemAvailable every 1.0s.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
import torch.nn as nn

from kimi31_e8_modules import (
    Blockwise8BitAdamW,
    Kimi31Config,
    Kimi31E8QADModel,
    PinnedCPUGradOffload,
    compute_xtml_assistant_token_weights,
    vocab_parallel_sparse_kl,
)
from train_kimi31_e8_qad_b300 import (
    SparseTeacherShardStream,
    cosine_lr_multiplier,
    sync_replicated_params,
    tp_clip_grad_norm,
)


def _read_host_mem_avail_gib() -> float:
    with open("/proc/meminfo", "r", encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("MemAvailable:"):
                kb = int(line.split()[1])
                return kb / (1024.0 * 1024.0)
    return -1.0


class _TelemetrySampler:
    def __init__(self, interval_s: float = 1.0):
        self.interval_s = interval_s
        self._stop = threading.Event()
        self.max_gpu_mib: float = 0.0
        self.min_mem_avail_gib: float = 1e9
        self.power_samples_w: list[float] = []
        self._thread: threading.Thread | None = None

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                out = subprocess.check_output(
                    [
                        "nvidia-smi",
                        "--query-gpu=memory.used,power.draw",
                        "--format=csv,noheader,nounits",
                    ],
                    text=True,
                    timeout=3.0,
                )
                mibs = []
                pwrs = []
                for ln in out.strip().splitlines():
                    parts = [p.strip() for p in ln.split(",")]
                    if len(parts) >= 2:
                        mibs.append(float(parts[0]))
                        pwrs.append(float(parts[1]))
                if mibs:
                    self.max_gpu_mib = max(self.max_gpu_mib, max(mibs))
                if pwrs:
                    self.power_samples_w.append(sum(pwrs) / len(pwrs))
            except Exception:
                pass
            ma = _read_host_mem_avail_gib()
            if ma > 0:
                self.min_mem_avail_gib = min(self.min_mem_avail_gib, ma)
            self._stop.wait(self.interval_s)

    def start(self) -> None:
        self._stop.clear()
        self.max_gpu_mib = 0.0
        self.min_mem_avail_gib = _read_host_mem_avail_gib()
        self.power_samples_w = []
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> dict[str, float]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
        avg_w = sum(self.power_samples_w) / max(len(self.power_samples_w), 1)
        max_w = max(self.power_samples_w) if self.power_samples_w else 0.0
        return {
            "max_gpu_mib": round(self.max_gpu_mib, 1),
            "max_gpu_gib": round(self.max_gpu_mib / 1024.0, 2),
            "min_mem_avail_gib": round(self.min_mem_avail_gib, 1),
            "avg_power_w": round(avg_w, 1),
            "max_power_w": round(max_w, 1),
        }


def run_one_config(
    model: Kimi31E8QADModel,
    shard_stream: SparseTeacherShardStream,
    model_dir: Path,
    *,
    block_k: int,
    mb_8k: int,
    offload_grad: bool = True,
    smoke_steps: int,
    global_tokens: int,
    device: torch.device,
    rank: int,
    world_size: int,
    tp_group,
) -> dict[str, Any]:
    l_st = 1
    l_en = min(block_k, model.cfg.num_hidden_layers - 1)
    paretoq_lr = 4.0e-5
    scale_lr = 4.0e-3
    coupled_lr = 3.0e-5
    latent_lr = 5.0e-6
    voronoi_tau = 0.75
    asst_weight = 1.5
    grad_clip = 0.5

    # Snapshot exact pre-block state to restore cleanly after benchmark
    pre_snap: dict[int, dict[str, torch.Tensor]] = {}
    for l in range(l_st, l_en + 1):
        moe = model.layers[l].mlp
        pre_snap[l] = {
            "codes_blob": moe.codes_blob.detach().cpu().clone(),
            "offsets": moe.expert_code_offsets.detach().cpu().clone(),
            "w13_scales": moe.w13_scales.data.detach().cpu().clone(),
            "w2_scales": moe.w2_scales.data.detach().cpu().clone(),
            "coupled_scales": moe.coupled_scales.data.detach().cpu().clone(),
            "down_proj": moe.routed_expert_down_proj.data.detach().cpu().clone(),
            "up_proj": moe.routed_expert_up_proj.data.detach().cpu().clone(),
        }

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    sampler = _TelemetrySampler(interval_s=1.0) if rank == 0 else None
    if sampler is not None:
        sampler.start()

    for p in model.parameters():
        p.requires_grad = False

    paretoq_params: list[nn.Parameter] = []
    block_scale_params: list[nn.Parameter] = []
    block_cp_params: list[nn.Parameter] = []
    block_latent_params: list[nn.Parameter] = []
    block_up_groups: list[dict[str, Any]] = []
    block_up_params: list[nn.Parameter] = []
    replicated_b: list[nn.Parameter] = []

    t_init0 = time.perf_counter()
    for l in range(l_st, l_en + 1):
        moe = model.layers[l].mlp
        pq_ps = moe.activate_paretoq_ste(
            master_dtype=torch.bfloat16,
            voronoi_tau=voronoi_tau,
            source_model_dir=model_dir,
        )
        paretoq_params.extend(pq_ps)
        for sp in (moe.w13_scales, moe.w2_scales):
            sp.requires_grad = True
            block_scale_params.append(sp)
        moe.coupled_scales.requires_grad = True
        block_cp_params.append(moe.coupled_scales)
        moe.routed_expert_down_proj.requires_grad = True
        block_latent_params.append(moe.routed_expert_down_proj)
        replicated_b.append(moe.routed_expert_down_proj)
        moe.routed_expert_up_proj.requires_grad = True
        w_rms = float(moe.routed_expert_up_proj.data.detach().float().square().mean().sqrt().item())
        up_lr_l = min(latent_lr, (latent_lr / 0.04) * max(w_rms, 1e-6))
        block_up_groups.append(
            {
                "name": f"block_up_L{l}",
                "params": [moe.routed_expert_up_proj],
                "lr": up_lr_l,
                "stochastic_rounding_bf16": False,
            }
        )
        block_up_params.append(moe.routed_expert_up_proj)
        replicated_b.append(moe.routed_expert_up_proj)

    init_sec = time.perf_counter() - t_init0
    v_stats = [model.layers[l].mlp._voronoi_init_stats for l in range(l_st, l_en + 1)]
    mean_t = sum(s.get("mean_t", 0.0) for s in v_stats) / max(len(v_stats), 1)
    mean_fc = sum(s.get("facet_clamped_pct", 0.0) for s in v_stats) / max(len(v_stats), 1)

    opt_b = Blockwise8BitAdamW(
        [
            {
                "name": "paretoq_w",
                "params": paretoq_params,
                "lr": paretoq_lr,
                "stochastic_rounding_bf16": True,
                "cpu_offload_states": True,
            },
            {"name": "block_scales", "params": block_scale_params, "lr": scale_lr},
            {"name": "block_coupled", "params": block_cp_params, "lr": coupled_lr},
            {"name": "block_latent", "params": block_latent_params, "lr": latent_lr, "stochastic_rounding_bf16": False},
            *block_up_groups,
        ],
        betas=(0.9, 0.95),
        eps=1e-8,
        weight_decay=0.0,
        use_8bit_moments=True,
    )
    pq_grad_offload = PinnedCPUGradOffload(paretoq_params) if offload_grad else None

    model.train()
    step_recs: list[dict[str, float]] = []
    try:
        for st in range(1, smoke_steps + 1):
            torch.cuda.synchronize(device)
            t_st0 = time.perf_counter()
            flips_l = [model.layers[l].mlp.refresh_paretoq_step_cache() for l in range(l_st, l_en + 1)]
            step_flip_pct = 100.0 * sum(flips_l) / float(max(len(flips_l), 1))
            t_proj = time.perf_counter() - t_st0

            # Use steady full LR on Step 1 & Step 2 (so Step 2 measures realistic steady-state flips!)
            mult = 1.0
            for g in opt_b.param_groups:
                g["lr"] = g["base_lr"] * mult

            first_paths = shard_stream.next_paths(mb_8k, is_long=True)
            first_batch = shard_stream._load_batch_cpu(first_paths)
            seqlen = int(first_batch["input_ids"].shape[1])
            ga_steps = max(1, global_tokens // max(mb_8k * seqlen, 1))

            opt_b.zero_grad()
            st_kl = 0.0
            st_toks = 0
            next_fut = shard_stream.submit_load(shard_stream.next_paths(mb_8k, is_long=True)) if ga_steps > 1 else None
            for ga in range(ga_steps):
                cur_b = first_batch if ga == 0 else next_fut.result()
                if ga + 1 < ga_steps:
                    next_fut = shard_stream.submit_load(shard_stream.next_paths(mb_8k, is_long=True))
                ids_dev = cur_b["input_ids"].to(device, non_blocking=True)
                t_ids = cur_b["topk_ids"].to(device, non_blocking=True)
                t_probs = cur_b["topk_probs"].to(device, non_blocking=True)
                t_tail = cur_b["tail_mass"].to(device, non_blocking=True)
                tok_w = compute_xtml_assistant_token_weights(cur_b["input_ids"], asst_weight=asst_weight).to(
                    device=device, non_blocking=True
                )
                with torch.no_grad():
                    pref_d, pdel_d, blks_d = model.forward_prefix_to_layer(ids_dev, stop_layer=l_st)
                hidden, _, _ = model.forward_from_layer(
                    l_st, pref_d, pdel_d, blks_d, use_checkpoint=True, cpu_offload_ckpt=True
                )
                kl = vocab_parallel_sparse_kl(
                    hidden, model.lm_head, t_ids, t_probs, t_tail,
                    vocab_start=model.vocab_start, vocab_end=model.vocab_end,
                    tp_group=tp_group, tp_size=world_size,
                    token_weights=tok_w,
                )
                (kl / float(ga_steps)).backward()
                st_kl += float(kl.detach().item()) / float(ga_steps)
                st_toks += int(ids_dev.numel())

            t_opt0 = time.perf_counter()
            bo = getattr(model, "_boundary_offloader", None)
            if bo is not None and hasattr(bo, "clear_pool"):
                bo.clear_pool()
            ma_now = _read_host_mem_avail_gib()
            abort_t = torch.tensor([1 if (rank == 0 and ma_now > 0 and ma_now < 250.0) else 0], dtype=torch.int32, device=device)
            if tp_group is not None and world_size > 1:
                dist.broadcast(abort_t, src=0, group=tp_group)
            if int(abort_t.item()) == 1:
                raise RuntimeError(f"Aborted BEFORE opt_b.step(): MemAvailable={ma_now:.1f} GiB < 250 GiB guard")
            gn_pq = tp_clip_grad_norm(paretoq_params, [], grad_clip, tp_group, world_size, device)
            gn_sc = tp_clip_grad_norm(block_scale_params, [], grad_clip, tp_group, world_size, device)
            tp_clip_grad_norm(block_cp_params, [], grad_clip, tp_group, world_size, device)
            tp_clip_grad_norm([], block_latent_params, grad_clip, tp_group, world_size, device)
            tp_clip_grad_norm([], block_up_params, grad_clip, tp_group, world_size, device)
            opt_b.step()
            with torch.no_grad():
                for p in block_cp_params:
                    p.data.clamp_(min=1e-4)
            sync_replicated_params(replicated_b, tp_group, world_size)
            torch.cuda.synchronize(device)
            t_opt = time.perf_counter() - t_opt0
            dt_st = time.perf_counter() - t_st0
            step_recs.append(
                {
                    "step": st,
                    "dt_sec": round(dt_st, 2),
                    "proj_sec": round(t_proj, 2),
                    "opt_sec": round(t_opt, 2),
                    "tok_s": round(st_toks / max(dt_st, 1e-6), 1),
                    "kl": round(st_kl, 5),
                    "flip_pct": round(step_flip_pct, 4),
                    "gn_pq": round(gn_pq, 3),
                    "gn_sc": round(gn_sc, 3),
                }
            )
            if rank == 0:
                pa = torch.cuda.max_memory_allocated(device) / (1024**3)
                pr = torch.cuda.max_memory_reserved(device) / (1024**3)
                print(
                    f"  [G2a K={block_k:02d} mb={mb_8k} offg={int(offload_grad)} ST {st}/{smoke_steps}] "
                    f"dt={dt_st:.1f}s (proj={t_proj:.1f}s opt={t_opt:.1f}s) tok/s={st_toks/dt_st:.0f} "
                    f"kl={st_kl:.5f} flip={step_flip_pct:.3f}% gn_pq={gn_pq:.3f} gn_sc={gn_sc:.3f} "
                    f"alloc/res={pa:.1f}/{pr:.1f}GiB ram={_read_host_mem_avail_gib():.0f}GiB",
                    flush=True,
                )
    finally:
        if pq_grad_offload is not None:
            pq_grad_offload.close()
        if hasattr(opt_b, "clear_pin_cache"):
            opt_b.clear_pin_cache()
        bo_fin = getattr(model, "_boundary_offloader", None)
        if bo_fin is not None and hasattr(bo_fin, "clear_pool"):
            bo_fin.clear_pool()
        del opt_b

    # Repack to measure net byte flip after 2 steps, then restore exact pre_snap
    net_flips = []
    for l in range(l_st, l_en + 1):
        fs = model.layers[l].mlp.repack_and_deactivate_paretoq(pre_codes_blob=pre_snap[l]["codes_blob"])
        net_flips.append(fs["byte_flip_pct"])
    for l in range(l_st, l_en + 1):
        moe = model.layers[l].mlp
        snap = pre_snap[l]
        moe.codes_blob = snap["codes_blob"].to(device).contiguous()
        moe.expert_code_offsets.copy_(snap["offsets"].to(device))
        moe.sync_host_code_meta()
        moe.w13_scales.data.copy_(snap["w13_scales"].to(device))
        moe.w2_scales.data.copy_(snap["w2_scales"].to(device))
        moe.coupled_scales.data.copy_(snap["coupled_scales"].to(device))
        moe.routed_expert_down_proj.data.copy_(snap["down_proj"].to(device))
        moe.routed_expert_up_proj.data.copy_(snap["up_proj"].to(device))
    del pre_snap
    gc.collect()
    torch.cuda.empty_cache()

    peak_alloc = torch.cuda.max_memory_allocated(device) / (1024**3)
    peak_res = torch.cuda.max_memory_reserved(device) / (1024**3)
    peak_t = torch.tensor([peak_alloc, peak_res], dtype=torch.float64, device=device)
    if tp_group is not None and world_size > 1:
        dist.all_reduce(peak_t, op=dist.ReduceOp.MAX, group=tp_group)
    telem = sampler.stop() if sampler is not None else {}

    last_st = step_recs[-1]
    steady_tok_s = last_st["tok_s"]
    res = {
        "K": block_k,
        "mb_8k": mb_8k,
        "offload_grad": bool(offload_grad),
        "n_blocks_92L": math.ceil(92 / block_k),
        "init_sec": round(init_sec, 1),
        "voronoi_mean_t": round(mean_t, 3),
        "voronoi_facet_clamped_pct": round(mean_fc, 2),
        "peak_alloc_gib": round(float(peak_t[0].item()), 2),
        "peak_reserved_gib": round(float(peak_t[1].item()), 2),
        **telem,
        "steps": step_recs,
        "steady_step_sec": last_st["dt_sec"],
        "steady_tok_s": steady_tok_s,
        "K_x_tok_s": round(block_k * steady_tok_s, 1),
        "step2_flip_pct": last_st["flip_pct"],
        "net_byte_flip_pct": round(sum(net_flips) / max(len(net_flips), 1), 4),
    }
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=str, default="/mnt/nvme/models/Kimi-K3.1-Pro")
    ap.add_argument("--encoded-dir", type=str, default="/mnt/nvme/kimi31_sub2bit/encoded_swapped")
    ap.add_argument("--init-delta", type=str, default="/mnt/nvme/kimi31_sub2bit/encoded_swapped/swapped_delta")
    ap.add_argument("--teacher-dir", type=str, default="/mnt/nvme/kimi31/teacher_shards_wave1")
    ap.add_argument("--out-json", type=str, default="/mnt/nvme/kimi31_sub2bit/qad_run/smoke_g2a_bench.json")
    ap.add_argument("--smoke-steps", type=int, default=2)
    ap.add_argument("--global-tokens", type=int, default=262144)
    args = ap.parse_args()

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world_size > 1:
        dist.init_process_group(backend="nccl")
        tp_group = dist.group.WORLD
    else:
        tp_group = None

    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")
    torch.cuda.memory._set_allocator_settings("expandable_segments:True")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

    t0 = time.perf_counter()
    model_dir = Path(args.model_dir)
    cfg = Kimi31Config.from_model_dir(model_dir)
    model = Kimi31E8QADModel(cfg, tp_group=tp_group, tp_rank=rank, tp_size=world_size, use_sglang_kda_eval=True).to(device)
    model.load_base_non_routed_weights(model_dir, device, absorb_hadamard_on_load=True)
    model.load_encoded_e8_dir(Path(args.encoded_dir), device)
    model.load_delta_checkpoint(Path(args.init_delta), device)
    if rank == 0:
        print(f"[G2a-INIT] Loaded encoded_swapped + swapped_delta in {time.perf_counter()-t0:.1f}s | Host MemAvail={_read_host_mem_avail_gib():.1f} GiB", flush=True)

    shard_stream = SparseTeacherShardStream(args.teacher_dir, domain_balance="50_50", seed=20261206)

    results: list[dict[str, Any]] = []
    # Owner directive #178 + OMP=16 1-way CPU AVX-512 offload speedup:
    # Compare (K=12, mb=4, offg=1), (K=12, mb=8, offg=1 if fits), (K=16, mb=2, offg=1), (K=8, mb=2, offg=0)!
    r12_4 = run_one_config(
        model, shard_stream, model_dir,
        block_k=12, mb_8k=4, offload_grad=True, smoke_steps=args.smoke_steps,
        global_tokens=args.global_tokens, device=device, rank=rank, world_size=world_size, tp_group=tp_group,
    )
    results.append(r12_4)

    # Try (K=12, mb=8, offg=1) if (K=12, mb=4) <= 254 GiB HBM
    try_12_8 = 1 if (rank == 0 and r12_4.get("max_gpu_gib", 999.0) <= 254.0 and r12_4.get("min_mem_avail_gib", 0.0) >= 400.0) else 0
    f12_8 = torch.tensor([try_12_8], dtype=torch.int32, device=device)
    if tp_group is not None and world_size > 1:
        dist.broadcast(f12_8, src=0, group=tp_group)
    if int(f12_8.item()) == 1:
        r12_8 = run_one_config(
            model, shard_stream, model_dir,
            block_k=12, mb_8k=8, offload_grad=True, smoke_steps=args.smoke_steps,
            global_tokens=args.global_tokens, device=device, rank=rank, world_size=world_size, tp_group=tp_group,
        )
        results.append(r12_8)
    elif rank == 0:
        print(f"[G2a-SKIP] Skipping (K=12, mb=8) (K=12 mb=4 max_gpu={r12_4.get('max_gpu_gib')}GiB, min_ram={r12_4.get('min_mem_avail_gib')}GiB)", flush=True)

    # Test (K=16, mb=2, offg=1): 6 blocks total (~32 steps/expert!), ~240 GiB HBM!
    r16_2 = run_one_config(
        model, shard_stream, model_dir,
        block_k=16, mb_8k=2, offload_grad=True, smoke_steps=args.smoke_steps,
        global_tokens=args.global_tokens, device=device, rank=rank, world_size=world_size, tp_group=tp_group,
    )
    results.append(r16_2)

    # Test (K=8, mb=2, offg=0): 12 blocks total, ZERO grad offload PCIe traffic!
    r8_2 = run_one_config(
        model, shard_stream, model_dir,
        block_k=8, mb_8k=2, offload_grad=False, smoke_steps=args.smoke_steps,
        global_tokens=args.global_tokens, device=device, rank=rank, world_size=world_size, tp_group=tp_group,
    )
    results.append(r8_2)

    if rank == 0:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps({"configs": results, "elapsed_sec": round(time.perf_counter() - t0, 1)}, indent=2) + "\n")
        os.chmod(out_p, 0o644)
        print(f"\n[G2a-DONE] Wrote {out_p} in {(time.perf_counter()-t0)/60:.1f} min", flush=True)

    shard_stream.close()
    if world_size > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
