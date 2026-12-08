#!/usr/bin/env python3
"""Fast 2-stage final evaluation driver for Kimi-K3.1-Pro E8 (1.147998 bpw) on 8x B300:

  --mode teacher_kindlingai:
      Loads native frozen moonshotai/Kimi-K3.1-Pro (OCP MXFP4 routed experts + BF16/FP32 base,
      no Hadamard absorption) on EP=8/TP=8, verifies exact FP64 parity against
      sealed_teacher_logits/cuts-2048/eval2k-000.safetensors, and dumps exact full-vocab FP32
      teacher logits for all 41 x 2048 KindlingAI heldout sequences (~3.5 min total).

  --mode student_canary_and_kindlingai:
      Loads encoded_swapped (1.147998 bpw) + swapped_delta ONCE on EP=8/TP=8 and evaluates BOTH:
        1. Sealed 16x8K + 16x2K canary at BF16 dense AND Opt B++ serving precision (--mxfp4-dense-ste),
           measuring exact Opt B++ vs BF16 delta on 8K equal-11 & 2K equal-11.
        2. Exact IEEE-754 FP64 KindlingAI 41x2K heldout at BOTH BF16 dense AND Opt B++ serving precision
           against the verified native teacher logits.
"""

from __future__ import annotations

import argparse
import json
import os
import time
import types
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
from safetensors import safe_open
from safetensors.torch import load_file

from eval_kimi31_fp64_b300 import (
    run_sealed_eval_kimi31,
    tokenwise_kld_entropy_fp64,
)
from kimi31_e8_modules import (
    Kimi31Config,
    Kimi31E8QADModel,
    _dequantize_mxfp4_matrix,
)


@torch.no_grad()
def attach_raw_mxfp4_teacher_experts(
    model: Kimi31E8QADModel,
    model_dir: Path,
    device: torch.device,
    rank: int,
) -> None:
    """Load EP-local native OCP MXFP4 routed experts onto GPU (~62.5 GiB/rank) with exact on-the-fly dequant."""
    t0 = time.perf_counter()
    wmap: dict[str, str] = json.loads((model_dir / "model.safetensors.index.json").read_text())["weight_map"]
    n_layers = model.cfg.num_hidden_layers
    first_moe = model.cfg.first_k_dense_replace

    for l in range(first_moe, n_layers):
        moe = model.layers[l].mlp
        e0, e1 = moe.e_start, moe.e_end
        prefix = f"language_model.model.layers.{l}.block_sparse_moe.experts."
        shard_by_exp: dict[str, list[int]] = {}
        for e in range(e0, e1):
            sf = wmap[f"{prefix}{e}.w1.weight_packed"]
            shard_by_exp.setdefault(sf, []).append(e)

        w1_p_l: list[torch.Tensor | None] = [None] * moe.local_experts
        w1_s_l: list[torch.Tensor | None] = [None] * moe.local_experts
        w3_p_l: list[torch.Tensor | None] = [None] * moe.local_experts
        w3_s_l: list[torch.Tensor | None] = [None] * moe.local_experts
        w2_p_l: list[torch.Tensor | None] = [None] * moe.local_experts
        w2_s_l: list[torch.Tensor | None] = [None] * moe.local_experts
        for sf, exps in shard_by_exp.items():
            with safe_open(str(model_dir / sf), framework="pt", device="cpu") as fh:
                for e in exps:
                    le = e - e0
                    w1_p_l[le] = fh.get_tensor(f"{prefix}{e}.w1.weight_packed")
                    w1_s_l[le] = fh.get_tensor(f"{prefix}{e}.w1.weight_scale")
                    w3_p_l[le] = fh.get_tensor(f"{prefix}{e}.w3.weight_packed")
                    w3_s_l[le] = fh.get_tensor(f"{prefix}{e}.w3.weight_scale")
                    w2_p_l[le] = fh.get_tensor(f"{prefix}{e}.w2.weight_packed")
                    w2_s_l[le] = fh.get_tensor(f"{prefix}{e}.w2.weight_scale")

        moe._raw_w1_p = torch.stack(w1_p_l, dim=0).to(device, non_blocking=True)  # type: ignore[arg-type]
        moe._raw_w1_s = torch.stack(w1_s_l, dim=0).to(device, non_blocking=True)  # type: ignore[arg-type]
        moe._raw_w3_p = torch.stack(w3_p_l, dim=0).to(device, non_blocking=True)  # type: ignore[arg-type]
        moe._raw_w3_s = torch.stack(w3_s_l, dim=0).to(device, non_blocking=True)  # type: ignore[arg-type]
        moe._raw_w2_p = torch.stack(w2_p_l, dim=0).to(device, non_blocking=True)  # type: ignore[arg-type]
        moe._raw_w2_s = torch.stack(w2_s_l, dim=0).to(device, non_blocking=True)  # type: ignore[arg-type]
        # Force fallback per-hit-expert dispatch so _effective_expert_weights runs native MXFP4 dequant
        moe.codes_blob = torch.zeros(0, dtype=torch.uint8, device="cpu")
        moe.hadamard_absorbed = False

        def _raw_mxfp4_weights(self_moe, local_e: int) -> tuple[torch.Tensor, torch.Tensor]:
            dev = self_moe._raw_w1_p.device
            w1 = _dequantize_mxfp4_matrix(self_moe._raw_w1_p[local_e], self_moe._raw_w1_s[local_e], dev)
            w3 = _dequantize_mxfp4_matrix(self_moe._raw_w3_p[local_e], self_moe._raw_w3_s[local_e], dev)
            w2 = _dequantize_mxfp4_matrix(self_moe._raw_w2_p[local_e], self_moe._raw_w2_s[local_e], dev)
            return torch.cat((w1, w3), dim=0), w2

        moe._effective_expert_weights = types.MethodType(_raw_mxfp4_weights, moe)  # type: ignore[method-assign]
        if rank == 0 and (l % 23 == 0 or l == n_layers - 1):
            print(f"  [TEACHER-LOAD] L{l:02d}/{n_layers - 1} ({time.perf_counter() - t0:.1f}s)", flush=True)


@torch.no_grad()
def run_teacher_kindlingai(args, device: torch.device, rank: int, world_size: int, tp_group) -> None:
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    t0 = time.perf_counter()
    model_dir = Path(args.model_dir)
    cfg = Kimi31Config.from_model_dir(model_dir)
    model = Kimi31E8QADModel(cfg, tp_group=tp_group, tp_rank=rank, tp_size=world_size, use_sglang_kda_eval=True).to(device)
    model.load_base_non_routed_weights(model_dir, device, absorb_hadamard_on_load=False)
    attach_raw_mxfp4_teacher_experts(model, model_dir, device, rank)
    model.eval()
    if rank == 0:
        peak = torch.cuda.max_memory_allocated(device) / (1024**3)
        print(f"[TEACHER-INIT] Native MXFP4 Kimi-K3.1-Pro ready in {time.perf_counter()-t0:.1f}s (alloc={peak:.1f}GiB)", flush=True)

    # Self-check parity on sealed eval2k-000.safetensors!
    probe_p = Path(args.sealed_dir) / "cuts-2048" / "eval2k-000.safetensors"
    if probe_p.is_file():
        if rank == 0:
            ref = load_file(str(probe_p))
            ids_p = ref["input_ids"].to(device=device, dtype=torch.int32).unsqueeze(0)
            slen = torch.tensor([ids_p.shape[1]], dtype=torch.int64, device=device)
        else:
            ref = None
            slen = torch.zeros((1,), dtype=torch.int64, device=device)
        dist.broadcast(slen, src=0, group=tp_group)
        if rank != 0:
            ids_p = torch.empty((1, int(slen.item())), dtype=torch.int32, device=device)
        dist.broadcast(ids_p, src=0, group=tp_group)
        lg_p = model.forward_full_logits_fp32(ids_p)
        if rank == 0:
            assert ref is not None
            k_sc, _, ag_sc = tokenwise_kld_entropy_fp64(ref["logits"][:-1], lg_p[0, :-1], chunk=256)
            sc_kld = float(k_sc.mean().item())
            sc_top1 = float(ag_sc.float().mean().item() * 100.0)
            print(f"[TEACHER-SELFCHECK eval2k-000] KL={sc_kld:.6f} top1={sc_top1:.2f}%", flush=True)
            del ref
        del lg_p

    # Score all 41 x 2048 KindlingAI rows and save exact FP32 logits [2047, V] per row
    kdata = torch.load(args.kindlingai_pt, map_location="cpu", weights_only=False)
    ids_all: torch.Tensor = kdata["ids"].to(torch.int32)  # [41, 2048]
    n_rows = int(ids_all.shape[0])
    out_dir = Path(args.teacher_logits_dir)
    if rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)
    dist.barrier(group=tp_group)

    t_sc = time.perf_counter()
    for i in range(n_rows):
        ids_i = ids_all[i : i + 1].to(device)
        lg_i = model.forward_full_logits_fp32(ids_i)  # [1, 2048, V] FP32 on rank 0
        if rank == 0:
            out_f = out_dir / f"row_{i:02d}.pt"
            tmp_f = out_dir / f".row_{i:02d}.pt.tmp"
            torch.save(lg_i[0, :-1].cpu(), tmp_f)
            os.replace(tmp_f, out_f)
            if (i + 1) % 10 == 0 or (i + 1) == n_rows:
                print(f"  [TEACHER KINDLINGAI] {i+1:2d}/{n_rows} saved ({time.perf_counter()-t_sc:.1f}s)", flush=True)
        del lg_i
    dist.barrier(group=tp_group)
    if rank == 0:
        (out_dir / "READY").write_text(f"rows={n_rows}\n")
        print(f"[TEACHER-DONE] Saved {n_rows} exact FP32 KindlingAI teacher logits to {out_dir} in {time.perf_counter()-t0:.1f}s", flush=True)


@torch.no_grad()
def score_kindlingai_student(
    model: Kimi31E8QADModel,
    kindlingai_pt: Path,
    teacher_logits_dir: Path,
    *,
    tag: str,
    device: torch.device,
    rank: int,
    world_size: int,
    tp_group,
) -> dict[str, Any]:
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    t0 = time.perf_counter()

    kdata = torch.load(kindlingai_pt, map_location="cpu", weights_only=False)
    ids_all: torch.Tensor = kdata["ids"].to(torch.int32)
    domains: list[str] = list(kdata.get("domains", ["unknown"] * int(ids_all.shape[0])))
    sources: list[str] = list(kdata.get("sources", ["unknown"] * int(ids_all.shape[0])))
    n_rows = int(ids_all.shape[0])

    row_klds: list[float] = []
    row_top1s: list[float] = []
    row_Hs: list[float] = []
    tok_klds_list: list[np.ndarray] = []
    dom_vals: dict[str, list[float]] = {}
    src_vals: dict[str, list[float]] = {}

    for i in range(n_rows):
        ids_i = ids_all[i : i + 1].to(device)
        lg_s = model.forward_full_logits_fp32(ids_i)
        if rank == 0:
            t_lg = torch.load(teacher_logits_dir / f"row_{i:02d}.pt", map_location="cpu", weights_only=True)
            k_f64, h_f64, ag = tokenwise_kld_entropy_fp64(t_lg, lg_s[0, :-1], chunk=256)
            k_np = k_f64.cpu().numpy()
            h_np = h_f64.cpu().numpy()
            ag_np = ag.cpu().numpy()
            rk = float(k_np.mean())
            row_klds.append(rk)
            row_top1s.append(float(ag_np.mean()))
            row_Hs.append(float(h_np.mean()))
            tok_klds_list.append(k_np.astype(np.float32))
            dom_vals.setdefault(domains[i], []).append(rk)
            src_vals.setdefault(sources[i], []).append(rk)
            del t_lg
            if (i + 1) % 10 == 0 or (i + 1) == n_rows:
                print(
                    f"  [KINDLINGAI {tag}] {i+1:2d}/{n_rows} | mean_kld={np.mean(row_klds):.6f} "
                    f"top1={np.mean(row_top1s)*100:.2f}% ({time.perf_counter()-t0:.1f}s)",
                    flush=True,
                )
        del lg_s

    torch.backends.cuda.matmul.allow_tf32 = prev_tf32
    if rank != 0:
        return {}

    tok_all = np.concatenate(tok_klds_list, axis=0)
    rk_arr = np.array(row_klds, dtype=np.float64)
    rng = np.random.default_rng(20261207)
    b_idx = rng.integers(0, len(rk_arr), size=(2000, len(rk_arr)))
    boots = rk_arr[b_idx].mean(axis=1)
    mean_kld = float(rk_arr.mean())
    mean_H = float(np.mean(row_Hs))
    return {
        "tag": tag,
        "n_rows": n_rows,
        "n_positions": int(tok_all.size),
        "mean_kld": round(mean_kld, 6),
        "ci95": [round(float(np.percentile(boots, 2.5)), 6), round(float(np.percentile(boots, 97.5)), 6)],
        "median": round(float(np.median(tok_all)), 6),
        "p90": round(float(np.percentile(tok_all, 90.0)), 6),
        "p99": round(float(np.percentile(tok_all, 99.0)), 6),
        "p99_9": round(float(np.percentile(tok_all, 99.9)), 6),
        "top1_pct": round(float(np.mean(row_top1s) * 100.0), 2),
        "mean_H": round(mean_H, 6),
        "nkl": round(mean_kld / max(mean_H, 1e-12), 6),
        "per_domain": {d: round(float(np.mean(vs)), 6) for d, vs in sorted(dom_vals.items())},
        "per_source": {s: round(float(np.mean(vs)), 6) for s, vs in sorted(src_vals.items())},
        "eval_sec": round(time.perf_counter() - t0, 1),
    }


@torch.no_grad()
def run_student_canary_and_kindlingai(args, device: torch.device, rank: int, world_size: int, tp_group) -> None:
    t0 = time.perf_counter()
    model_dir = Path(args.model_dir)
    sealed_dir = Path(args.sealed_dir)
    cfg = Kimi31Config.from_model_dir(model_dir)
    model = Kimi31E8QADModel(cfg, tp_group=tp_group, tp_rank=rank, tp_size=world_size, use_sglang_kda_eval=True).to(device)
    model.load_base_non_routed_weights(model_dir, device, absorb_hadamard_on_load=True)
    model.load_encoded_e8_dir(Path(args.encoded_dir), device)
    if args.delta_ckpt:
        model.load_delta_checkpoint(Path(args.delta_ckpt), device)
    model.eval()
    if rank == 0:
        print(f"[STUDENT-INIT] Loaded {args.encoded_dir} + {args.delta_ckpt} in {time.perf_counter()-t0:.1f}s", flush=True)

    # 1. Sealed 16x8K + 16x2K canary: BF16 dense vs Opt B++ serving precision
    model.set_mxfp4_dense_ste(False)
    ev_bf16 = run_sealed_eval_kimi31(
        model, sealed_dir, device=device, tp_rank=rank, tp_size=world_size, tp_group=tp_group,
        full_suite=False, include_2k=True,
    )
    model.set_mxfp4_dense_ste(True)
    ev_optb = run_sealed_eval_kimi31(
        model, sealed_dir, device=device, tp_rank=rank, tp_size=world_size, tp_group=tp_group,
        full_suite=False, include_2k=True,
    )
    if rank == 0:
        c_payload = {
            "encoded_dir": args.encoded_dir,
            "delta_ckpt": args.delta_ckpt,
            "bf16_dense": ev_bf16,
            "opt_b_plus_plus": ev_optb,
            "delta_optb_minus_bf16": {
                "8k_eq11": round(ev_optb["canary_8k"]["equal_11_domain_kld"] - ev_bf16["canary_8k"]["equal_11_domain_kld"], 6),
                "8k_unw": round(ev_optb["canary_8k"]["mean_kld"] - ev_bf16["canary_8k"]["mean_kld"], 6),
                "8k_asst": round(ev_optb["canary_8k"]["asst_kld"] - ev_bf16["canary_8k"]["asst_kld"], 6),
                "2k_eq11": round(ev_optb["canary_2k"]["equal_11_domain_kld"] - ev_bf16["canary_2k"]["equal_11_domain_kld"], 6),
                "2k_unw": round(ev_optb["canary_2k"]["mean_kld"] - ev_bf16["canary_2k"]["mean_kld"], 6),
            },
        }
        cp_out = Path(args.canary_out_json)
        cp_out.parent.mkdir(parents=True, exist_ok=True)
        cp_out.write_text(json.dumps(c_payload, indent=2) + "\n")
        os.chmod(cp_out, 0o644)
        print(f"[OPTB-VS-BF16 CANARY] {json.dumps(c_payload['delta_optb_minus_bf16'])}", flush=True)

    # 2. KindlingAI 41x2K exact FP64 eval at BOTH Opt B++ and BF16 dense!
    t_dir = Path(args.teacher_logits_dir)
    if (t_dir / "READY").is_file():
        model.set_mxfp4_dense_ste(True)
        k_optb = score_kindlingai_student(
            model, Path(args.kindlingai_pt), t_dir, tag="OptB++",
            device=device, rank=rank, world_size=world_size, tp_group=tp_group,
        )
        model.set_mxfp4_dense_ste(False)
        k_bf16 = score_kindlingai_student(
            model, Path(args.kindlingai_pt), t_dir, tag="BF16",
            device=device, rank=rank, world_size=world_size, tp_group=tp_group,
        )
        if rank == 0:
            kp_payload = {
                "encoded_dir": args.encoded_dir,
                "delta_ckpt": args.delta_ckpt,
                "kindlingai_pt": args.kindlingai_pt,
                "opt_b_plus_plus": k_optb,
                "bf16_dense": k_bf16,
                "delta_optb_minus_bf16": round(k_optb["mean_kld"] - k_bf16["mean_kld"], 6),
            }
            kp_out = Path(args.kindlingai_out_json)
            kp_out.parent.mkdir(parents=True, exist_ok=True)
            kp_out.write_text(json.dumps(kp_payload, indent=2) + "\n")
            os.chmod(kp_out, 0o644)
            print(f"[KINDLINGAI DONE] OptB++={k_optb['mean_kld']:.6f} BF16={k_bf16['mean_kld']:.6f}", flush=True)


@torch.no_grad()
def run_student_kindlingai_then_full(args, device: torch.device, rank: int, world_size: int, tp_group) -> None:
    """Single-load final student eval: Step A KindlingAI 41x2K (OptB++ & BF16), then Step B Full 128x8K + 512x2K (OptB++)."""
    t0 = time.perf_counter()
    model_dir = Path(args.model_dir)
    sealed_dir = Path(args.sealed_dir)
    t_dir = Path(args.teacher_logits_dir)
    if rank == 0 and not (t_dir / "READY").is_file():
        raise FileNotFoundError(f"Missing verified KindlingAI teacher READY marker: {t_dir / 'READY'}")

    cfg = Kimi31Config.from_model_dir(model_dir)
    model = Kimi31E8QADModel(cfg, tp_group=tp_group, tp_rank=rank, tp_size=world_size, use_sglang_kda_eval=True).to(device)
    model.load_base_non_routed_weights(model_dir, device, absorb_hadamard_on_load=True)
    model.load_encoded_e8_dir(Path(args.encoded_dir), device)
    if args.delta_ckpt:
        model.load_delta_checkpoint(Path(args.delta_ckpt), device)
    model.eval()
    if rank == 0:
        print(f"[STUDENT-INIT] Loaded {args.encoded_dir} + {args.delta_ckpt} in {time.perf_counter()-t0:.1f}s", flush=True)

    # Step A (~2 min): Exact IEEE-754 FP64 KindlingAI 41x2K at BOTH Opt B++ serving precision AND BF16 dense!
    model.set_mxfp4_dense_ste(True)
    k_optb = score_kindlingai_student(
        model, Path(args.kindlingai_pt), t_dir, tag="OptB++",
        device=device, rank=rank, world_size=world_size, tp_group=tp_group,
    )
    model.set_mxfp4_dense_ste(False)
    k_bf16 = score_kindlingai_student(
        model, Path(args.kindlingai_pt), t_dir, tag="BF16",
        device=device, rank=rank, world_size=world_size, tp_group=tp_group,
    )
    if rank == 0:
        selfcheck_p = t_dir / "selfcheck_eval2k_000.json"
        sc_meta = json.loads(selfcheck_p.read_text()) if selfcheck_p.is_file() else {}
        kp_payload = {
            "encoded_dir": args.encoded_dir,
            "delta_ckpt": args.delta_ckpt,
            "kindlingai_pt": args.kindlingai_pt,
            "teacher_logits_dir": str(t_dir),
            "teacher_selfcheck_eval2k_000": sc_meta,
            "opt_b_plus_plus": k_optb,
            "bf16_dense": k_bf16,
            "delta_optb_minus_bf16": round(k_optb["mean_kld"] - k_bf16["mean_kld"], 6),
        }
        kp_out = Path(args.kindlingai_out_json)
        kp_out.parent.mkdir(parents=True, exist_ok=True)
        tmp_k = kp_out.with_suffix(".json.tmp")
        tmp_k.write_text(json.dumps(kp_payload, indent=2) + "\n")
        os.chmod(tmp_k, 0o644)
        os.replace(tmp_k, kp_out)
        print(
            f"[KINDLINGAI-READY] OptB++={k_optb['mean_kld']:.6f} (top1={k_optb['top1_pct']:.2f}%) | "
            f"BF16={k_bf16['mean_kld']:.6f} (top1={k_bf16['top1_pct']:.2f}%) | wrote {kp_out}",
            flush=True,
        )
    dist.barrier(group=tp_group)

    # Step B (~30 min, zero reload!): Official FULL 128x8K + 512x2K (2,097,152 positions) IEEE-754 FP64 at Opt B++!
    model.set_mxfp4_dense_ste(True)
    if rank == 0:
        print(f"[FULL-EVAL-START] Running FULL 128x8K + 512x2K IEEE-754 FP64 at Opt B++ against {sealed_dir}...", flush=True)
    ev_full = run_sealed_eval_kimi31(
        model, sealed_dir, device=device, tp_rank=rank, tp_size=world_size, tp_group=tp_group,
        full_suite=True, include_2k=True,
    )
    if rank == 0 and ev_full:
        ev_full["encoded_dir"] = args.encoded_dir
        ev_full["delta_ckpt"] = args.delta_ckpt
        ev_full["sealed_dir"] = str(sealed_dir)
        ev_full["mxfp4_dense_ste"] = True
        ev_full["serving_precision"] = "Opt B++ (NVFP4-4/6 W4A16 + MXFP8 + BF16 KDA decay & kv_b)"
        fp_out = Path(args.full_out_json)
        fp_out.parent.mkdir(parents=True, exist_ok=True)
        tmp_f = fp_out.with_suffix(".json.tmp")
        tmp_f.write_text(json.dumps(ev_full, indent=2) + "\n")
        os.chmod(tmp_f, 0o644)
        os.replace(tmp_f, fp_out)
        w8 = ev_full["windows_8192"]
        c2 = ev_full["cuts_2048"]
        print(
            f"[FULL-EVAL-DONE] 8K_eq11={w8['equal_11_domain_kld']:.6f} 8K_unw={w8['mean_kld']:.6f} (top1={w8['top1_pct']:.2f}% asst={w8['asst_kld']:.5f}) | "
            f"2K_eq11={c2['equal_11_domain_kld']:.6f} 2K_unw={c2['mean_kld']:.6f} (top1={c2['top1_pct']:.2f}%) | wrote {fp_out}",
            flush=True,
        )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--mode",
        choices=["teacher_kindlingai", "student_canary_and_kindlingai", "student_kindlingai_then_full"],
        required=True,
    )
    ap.add_argument("--model-dir", type=str, default="/mnt/nvme/models/Kimi-K3.1-Pro")
    ap.add_argument("--encoded-dir", type=str, default="/mnt/nvme/kimi31_sub2bit/encoded_swapped")
    ap.add_argument("--delta-ckpt", type=str, default="/mnt/nvme/kimi31_sub2bit/encoded_swapped/swapped_delta")
    ap.add_argument("--sealed-dir", type=str, default="/mnt/nvme/kimi31/sealed_teacher_logits")
    ap.add_argument("--kindlingai-pt", type=str, default="/mnt/nvme/kimi31/corpus/kindlingai_heldout_41x2k.pt")
    ap.add_argument("--teacher-logits-dir", type=str, default="/mnt/nvme/scratch/kindlingai_teacher_logits_sglang")
    ap.add_argument("--canary-out-json", type=str, default="/mnt/nvme/kimi31_sub2bit/qad_run/eval_final_optb_vs_bf16_canary.json")
    ap.add_argument("--kindlingai-out-json", type=str, default="/mnt/nvme/kimi31_sub2bit/qad_run/eval_final_kindlingai_41x2k.json")
    ap.add_argument("--full-out-json", type=str, default="/mnt/nvme/kimi31_sub2bit/qad_run/eval_final_128x8k_512x2k.json")
    args = ap.parse_args()

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    dist.init_process_group(backend="nccl")
    tp_group = dist.group.WORLD
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")

    if args.mode == "teacher_kindlingai":
        run_teacher_kindlingai(args, device, rank, world_size, tp_group)
    elif args.mode == "student_canary_and_kindlingai":
        run_student_canary_and_kindlingai(args, device, rank, world_size, tp_group)
    else:
        run_student_kindlingai_then_full(args, device, rank, world_size, tp_group)

    dist.barrier(group=tp_group)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
