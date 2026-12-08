#!/usr/bin/env python3
"""Stage 4 50/50 Mixed-Replay On-Policy GKD Trainer for Kimi-K3.1-Pro E8 Opt B++.

Starts from the immutable `stage3/best` Opt B++ checkpoint (never overwrites `stage3/best`),
keeps `Opt B++` dense QAT STE active (`NVFP4-4/6 W4A16 + MXFP8 W8A16 + BF16 KDA decay & MLA
kv_b`), and trains for 40 steps (~10.49M tokens) at 0.4x Stage 3 LR with 4-step warmup + cosine
decay, mixing inside EVERY optimizer step:
  - 50% teacher-scored on-policy student rollouts (`0.5x` prompt / `1.0x` student-generated
    assistant weighting via exact `generated_mask`, `0.0x` padding weight on variable lengths)
  - 50% disjoint unweighted `1.0x` Wave-4 replay shards (`teacher_shards_stage4_replay_w4/`)

Enforces Strict Gate G4 using equal-11 domain KLD as the primary headline alongside raw
full-window mean, all 11 per-domain KLDs, p99.9 tail, Top-1%, and XTML assistant + `high_H`
decision-point diagnostics. Promotes `stage4/best` ONLY on strict Gate G4 pass; retains
immutable `stage3/best` as fallback otherwise.
"""

from __future__ import annotations

import argparse
import datetime
import json
import math
import os
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Optional

import torch
import torch.distributed as dist
import torch.nn as nn

# Ensure sibling /scripts/ modules are importable when invoked from /scripts_stage4/
_THIS_DIR = Path(__file__).resolve().parent
_DEFAULT_SCRIPTS_DIR = _THIS_DIR.parent / "scripts"
for _p in (_THIS_DIR, _DEFAULT_SCRIPTS_DIR):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from eval_kimi31_fp64_b300 import run_sealed_eval_kimi31
from kimi31_e8_modules import (
    Blockwise8BitAdamW,
    Kimi31Config,
    Kimi31E8QADModel,
    vocab_parallel_sparse_kl,
)
from train_kimi31_e8_qad_b300 import (
    SparseTeacherShardStream,
    build_global_param_groups,
    cosine_lr_multiplier,
    sync_replicated_params,
    tp_clip_grad_norm,
)

DEFAULT_PAD_ID: int = 163839


# ---------------------------------------------------------------------------
# 1. Stage 4 Variable-Length Rollout + Fixed-Length Replay Mixed Stream
# ---------------------------------------------------------------------------


class Stage4RolloutShardStream:
    """Length-bucketed async stream of teacher-scored student rollout shards with `generated_mask`.

    Groups rollouts into length-matched microbatches to minimize right-padding, constructs exact
    next-token weights (`prompt_weight` on prompt positions, `gen_weight` on student-generated
    positions, `0.0` on padded tail positions), and maintains deterministic checkpointable cursor
    state for preemption resume.
    """

    def __init__(
        self,
        rollout_dir: Path,
        *,
        mb_seqs: int = 2,
        prompt_weight: float = 0.5,
        gen_weight: float = 1.0,
        pad_token_id: int = DEFAULT_PAD_ID,
        seed: int = 20261207,
    ):
        self.rollout_dir = Path(rollout_dir)
        self.mb_seqs = max(1, int(mb_seqs))
        self.prompt_weight = float(prompt_weight)
        self.gen_weight = float(gen_weight)
        self.pad_token_id = int(pad_token_id)

        paths = sorted(self.rollout_dir.glob("rollout_*.pt"))
        if not paths:
            paths = sorted(p for p in self.rollout_dir.glob("*.pt") if not p.name.endswith(".tmp"))
        assert paths, f"No rollout shards found in {self.rollout_dir}"

        # Read sequence lengths from manifest.json when present (O(1) startup), else inspect shard metadata
        len_by_name: dict[str, int] = {}
        man_p = self.rollout_dir / "manifest.json"
        if man_p.is_file():
            m = json.loads(man_p.read_text(encoding="utf-8"))
            entries = m.get("shards") or m.get("files") or (m if isinstance(m, list) else [])
            for rec in entries:
                if isinstance(rec, dict):
                    fn = (
                        rec.get("file")
                        or (Path(rec["path"]).name if "path" in rec else None)
                        or (f"{rec['seq_id']}.pt" if "seq_id" in rec else None)
                    )
                    if fn and "seq_len" in rec:
                        len_by_name[str(fn)] = int(rec["seq_len"])

        sized: list[tuple[int, Path]] = []
        for p in paths:
            sl = len_by_name.get(p.name)
            if sl is None:
                d = torch.load(str(p), map_location="cpu", weights_only=False)
                sl = int(d["input_ids"].numel())
            sized.append((sl, p))

        # Sort by length to form tight length-matched microbatches, then deterministically shuffle batches!
        sized.sort(key=lambda x: (x[0], x[1].name))
        self.batches: list[list[tuple[int, Path]]] = [
            sized[i : i + self.mb_seqs] for i in range(0, len(sized), self.mb_seqs)
        ]
        rng = random.Random(int(seed))
        rng.shuffle(self.batches)
        self._ptr: int = 0
        self._pool = ThreadPoolExecutor(max_workers=2)

    def state_dict(self) -> dict[str, int]:
        return {"ptr": self._ptr}

    def load_state_dict(self, st: dict[str, int]) -> None:
        self._ptr = int(st.get("ptr", 0))

    def next_batch_paths(self) -> tuple[list[Path], int]:
        """Return `(paths, valid_token_count)` for the next length-matched rollout microbatch."""
        entry = self.batches[self._ptr % len(self.batches)]
        self._ptr += 1
        return [p for _, p in entry], int(sum(sl for sl, _ in entry))

    def plan_step_batches(self, target_tokens: int) -> list[list[Path]]:
        """Draw rollout microbatches until valid tokens reach `target_tokens` (at least 1 microbatch)."""
        planned: list[list[Path]] = []
        acc = 0
        while not planned or acc < target_tokens:
            paths, n_tok = self.next_batch_paths()
            planned.append(paths)
            acc += n_tok
            if acc >= target_tokens:
                break
        return planned

    def load_batch_cpu(self, paths: list[Path]) -> dict[str, Any]:
        """Collate variable-length rollout shards into a right-padded batch with exact `token_weights`."""
        samples = [torch.load(str(p), map_location="cpu", weights_only=False) for p in paths]
        B = len(samples)
        lens = [int(s["input_ids"].numel()) for s in samples]
        t_max = max(lens)
        t_min = min(lens)
        k_top = int(samples[0]["topk_ids"].shape[-1])

        input_ids = torch.full((B, t_max), self.pad_token_id, dtype=samples[0]["input_ids"].dtype)
        topk_ids = torch.zeros((B, t_max - 1, k_top), dtype=samples[0]["topk_ids"].dtype)
        topk_probs = torch.zeros((B, t_max - 1, k_top), dtype=samples[0]["topk_probs"].dtype)
        tail_mass = torch.zeros((B, t_max - 1), dtype=samples[0]["tail_mass"].dtype)
        token_weights = torch.zeros((B, t_max - 1), dtype=torch.float32)

        valid_tokens = 0
        gen_tokens = 0
        for b, s in enumerate(samples):
            sl = lens[b]
            valid_tokens += sl
            input_ids[b, :sl] = s["input_ids"].reshape(-1)
            topk_ids[b, : sl - 1] = s["topk_ids"][: sl - 1]
            topk_probs[b, : sl - 1] = s["topk_probs"][: sl - 1]
            tail_mass[b, : sl - 1] = s["tail_mass"][: sl - 1]

            if "generated_mask" in s:
                gm = s["generated_mask"].reshape(-1)[:sl].to(torch.bool)
                # Next-token position t predicts token t+1 -> weight determined by gm[t+1]
                is_gen_next = gm[1:sl]
                gen_tokens += int(is_gen_next.sum().item())
                w_seq = torch.where(
                    is_gen_next,
                    torch.full((sl - 1,), self.gen_weight, dtype=torch.float32),
                    torch.full((sl - 1,), self.prompt_weight, dtype=torch.float32),
                )
            else:
                w_seq = torch.full((sl - 1,), self.gen_weight, dtype=torch.float32)
                gen_tokens += sl - 1
            token_weights[b, : sl - 1] = w_seq

        out: dict[str, Any] = {
            "kind": "rollout",
            "input_ids": input_ids,
            "topk_ids": topk_ids,
            "topk_probs": topk_probs,
            "tail_mass": tail_mass,
            "token_weights": token_weights,
            "weight_sum": float(token_weights.sum().item()),
            "valid_tokens": int(valid_tokens),
            "gen_tokens": int(gen_tokens),
        }
        # Only attach DSA/router aux targets when all sequences in the batch have identical unpadded length
        if t_min == t_max:
            if "idx_topk_ids" in samples[0]:
                out["idx_topk_ids"] = torch.stack([s["idx_topk_ids"] for s in samples], dim=0)
                out["idx_topk_probs"] = torch.stack([s["idx_topk_probs"] for s in samples], dim=0)
                out["idx_stride"] = int(samples[0].get("idx_stride", 4))
            if "router_topk_ids" in samples[0]:
                out["router_topk_ids"] = torch.stack([s["router_topk_ids"] for s in samples], dim=0)
                out["router_topk_biased_scores"] = torch.stack(
                    [s["router_topk_biased_scores"] for s in samples], dim=0
                )
                out["router_stride"] = int(samples[0].get("router_stride", 8))
        return out

    def submit_load(self, paths: list[Path]):
        return self._pool.submit(self.load_batch_cpu, paths)

    def close(self) -> None:
        self._pool.shutdown(wait=True)


# ---------------------------------------------------------------------------
# 2. Strict Gate G4 Evaluator & Equal-11 Headline Formatter (12-07 Standing Rule)
# ---------------------------------------------------------------------------


def evaluate_gate_g4(
    cand_ev: dict[str, Any],
    base_ev: dict[str, Any],
    *,
    max_unw_regress_ratio: float = 1.005,
    max_p999_regress_ratio: float = 1.01,
    max_asst_regress_ratio: float = 1.005,
) -> tuple[bool, dict[str, Any]]:
    """Evaluate Strict Gate G4 using equal-11 KLD as primary headline (no custom composites!)."""
    c8 = cand_ev["canary_8k"]
    b8 = base_ev["canary_8k"]
    c2 = cand_ev.get("canary_2k")
    b2 = base_ev.get("canary_2k")

    eq11_8 = float(c8["equal_11_domain_kld"])
    base_eq11_8 = float(b8["equal_11_domain_kld"])
    unw_8 = float(c8["mean_kld"])
    base_unw_8 = float(b8["mean_kld"])
    p999_8 = float(c8["p99_9"])
    base_p999_8 = float(b8["p99_9"])
    asst_8 = float(c8.get("asst_kld", float("nan")))
    base_asst_8 = float(b8.get("asst_kld", float("nan")))

    if c2 and b2:
        eq11_2 = float(c2["equal_11_domain_kld"])
        base_eq11_2 = float(b2["equal_11_domain_kld"])
        eq11_avg = 0.5 * (eq11_8 + eq11_2)
        base_eq11_avg = 0.5 * (base_eq11_8 + base_eq11_2)
    else:
        eq11_2 = float("nan")
        base_eq11_2 = float("nan")
        eq11_avg = eq11_8
        base_eq11_avg = base_eq11_8

    asst_ok = True
    if math.isfinite(asst_8) and math.isfinite(base_asst_8) and base_asst_8 > 0.0:
        asst_ok = asst_8 <= base_asst_8 * max_asst_regress_ratio

    passed = (
        (eq11_avg < base_eq11_avg)
        and (eq11_8 <= base_eq11_8)
        and (unw_8 <= base_unw_8 * max_unw_regress_ratio)
        and (p999_8 <= base_p999_8 * max_p999_regress_ratio)
        and asst_ok
    )
    summary = {
        "passed": bool(passed),
        "eq11_avg": eq11_avg,
        "base_eq11_avg": base_eq11_avg,
        "eq11_8k": eq11_8,
        "base_eq11_8k": base_eq11_8,
        "eq11_2k": eq11_2,
        "base_eq11_2k": base_eq11_2,
        "unw_8k": unw_8,
        "base_unw_8k": base_unw_8,
        "p999_8k": p999_8,
        "base_p999_8k": base_p999_8,
        "asst_8k": asst_8,
        "base_asst_8k": base_asst_8,
        "asst_ok": bool(asst_ok),
    }
    return passed, summary


def _fmt_stage4_eval_line(tag: str, ev: dict[str, Any]) -> str:
    """Format owner 12-07 compliant canary summary: 8K/2K equal-11 primary + raw mean + spans + all 11 domains."""
    c8 = ev["canary_8k"]
    c2 = ev.get("canary_2k")
    eq8 = float(c8["equal_11_domain_kld"])
    unw8 = float(c8["mean_kld"])
    p999 = float(c8["p99_9"])
    top1 = float(c8["top1_pct"])
    asst = float(c8.get("asst_kld", float("nan")))
    nkl_a = float(c8.get("nkl_asst", float("nan")))
    hi_k = float(c8.get("asst_high_H_kld", float("nan")))
    hi_t1 = float(c8.get("asst_high_H_top1_pct", float("nan")))
    s2_str = ""
    if c2:
        s2_str = (
            f" | 2K_eq11={float(c2['equal_11_domain_kld']):.6f} "
            f"(unw={float(c2['mean_kld']):.6f}, top1={float(c2['top1_pct']):.2f}%)"
        )
    dom_str = ", ".join(f"{k}={v:.4f}" for k, v in sorted(c8["per_domain"].items()))
    return (
        f"[{tag}] 8K_eq11={eq8:.6f} (unw={unw8:.6f}, p99.9={p999:.4f}, top1={top1:.2f}%)"
        f"{s2_str} | asst={asst:.4f} (nkl={nkl_a:.4f}, high_H={hi_k:.4f}/{hi_t1:.1f}%) "
        f"| 11dom=[{dom_str}]"
    )


# ---------------------------------------------------------------------------
# 3. Stage 4 50/50 Mixed-Replay GKD Training Loop
# ---------------------------------------------------------------------------


def run_stage4_mixed_replay_gkd(
    model: Kimi31E8QADModel,
    rollout_stream: Stage4RolloutShardStream,
    replay_stream: SparseTeacherShardStream,
    *,
    out_dir: Path,
    immutable_s3_dir: Optional[Path],
    sealed_dir: Optional[Path],
    device: torch.device,
    tp_rank: int,
    tp_size: int,
    tp_group,
    max_steps: int = 40,
    warmup_steps: int = 4,
    global_tokens: int = 262144,
    rollout_frac: float = 0.5,
    mb_replay_8k: int = 2,
    latent_scale_lr: float = 1.2e-6,
    ue4m3_scale_lr: float = 6.0e-4,
    coupled_scale_lr: float = 1.2e-5,
    attn_lr: float = 6.0e-7,
    router_lr: float = 2.0e-7,
    dsa_lr: float = 8.0e-7,
    attn_res_norm_lr: float = 4.0e-7,
    kda_decay_lr: float = 1.2e-7,
    min_lr_ratio: float = 1.0 / 60.0,
    lambda_idx: float = 0.02,
    lambda_router: float = 0.02,
    router_aux_tau: float = 0.25,
    grad_clip: float = 0.5,
    save_every_steps: int = 10,
    eval_every_steps: int = 8,
    use_checkpoint: bool = True,
    cpu_offload_ckpt: bool = False,
    use_8bit_adam: bool = True,
    opt_b_pp_ste: bool = True,
    eval_max_items: int = 0,
) -> dict[str, Any]:
    """Run 40-step Stage 4 50/50 Mixed-Replay On-Policy GKD with Strict Gate G4."""
    if immutable_s3_dir is not None:
        assert out_dir.resolve() != immutable_s3_dir.resolve(), (
            f"Safety violation: Stage 4 out_dir ({out_dir}) must NEVER equal immutable stage3/best ({immutable_s3_dir})!"
        )
    out_dir.mkdir(parents=True, exist_ok=True)
    history_p = out_dir / "stage4_history.json"
    history: list[dict[str, Any]] = json.loads(history_p.read_text()) if history_p.is_file() else []

    # Keep Opt B++ dense QAT STE active throughout Stage 4!
    model.set_mxfp4_dense_ste(bool(opt_b_pp_ste))

    groups, sharded, replicated = build_global_param_groups(
        model,
        latent_scale_lr=latent_scale_lr,
        ue4m3_scale_lr=ue4m3_scale_lr,
        coupled_scale_lr=coupled_scale_lr,
        attn_lr=attn_lr,
        router_lr=router_lr,
        dsa_lr=dsa_lr,
        attn_res_norm_lr=attn_res_norm_lr,
        kda_decay_lr=kda_decay_lr,
    )
    opt = Blockwise8BitAdamW(groups, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.0, use_8bit_moments=use_8bit_adam)

    # Preemption resume from out_dir/latest/READY (never mutates immutable stage3/best!)
    start_step = 0
    seen_tokens = 0
    seen_rollout_tokens = 0
    seen_replay_tokens = 0
    best_eq11_avg = float("inf")
    base_ev: Optional[dict[str, Any]] = None
    best_ev: Optional[dict[str, Any]] = None
    gate_g4_promoted = False

    base_ev_p = out_dir / "eval_stage3_baseline.json"
    if base_ev_p.is_file():
        base_ev = json.loads(base_ev_p.read_text(encoding="utf-8"))
    best_ev_p = out_dir / "eval_stage4_best.json"
    if best_ev_p.is_file():
        best_ev = json.loads(best_ev_p.read_text(encoding="utf-8"))

    latest_dir = out_dir / "latest"
    if (latest_dir / "READY").is_file():
        meta = model.load_delta_checkpoint(latest_dir, device)
        start_step = int(meta.get("step", 0))
        seen_tokens = int(meta.get("seen_tokens", 0))
        seen_rollout_tokens = int(meta.get("seen_rollout_tokens", 0))
        seen_replay_tokens = int(meta.get("seen_replay_tokens", 0))
        best_eq11_avg = float(meta.get("best_eq11_avg", float("inf")))
        gate_g4_promoted = bool(meta.get("gate_g4_promoted", False))
        if "rollout_stream_state" in meta:
            rollout_stream.load_state_dict(meta["rollout_stream_state"])
        if "replay_stream_state" in meta:
            replay_stream.load_state_dict(meta["replay_stream_state"])
        if tp_rank == 0:
            print(
                f"[STAGE4 RESUME] Resumed from {latest_dir} at step {start_step}/{max_steps} "
                f"(seen={seen_tokens/1e6:.2f}M tok, best_eq11_avg={best_eq11_avg:.6f}, promoted={gate_g4_promoted})",
                flush=True,
            )

    # Step 0 immutable stage3/best baseline canary (required for Strict Gate G4!)
    if base_ev is None and sealed_dir is not None and (sealed_dir / "windows-8192.json").is_file():
        model.eval()
        ev0 = run_sealed_eval_kimi31(
            model, sealed_dir, device=device, tp_rank=tp_rank, tp_size=tp_size, tp_group=tp_group,
            full_suite=False, include_2k=True, max_items_override=eval_max_items,
        )
        model.train()
        if tp_rank == 0 and ev0:
            base_ev = ev0
            base_ev_p.write_text(json.dumps(ev0, indent=2) + "\n", encoding="utf-8")
            os.chmod(base_ev_p, 0o644)
            c8 = ev0["canary_8k"]
            c2 = ev0.get("canary_2k")
            eq8 = float(c8["equal_11_domain_kld"])
            eq2 = float(c2["equal_11_domain_kld"]) if c2 else eq8
            best_eq11_avg = 0.5 * (eq8 + eq2)
            history.append({"step": 0, "tokens": 0, "tag": "stage3_best_baseline", **ev0})
            history_p.write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")
            print(_fmt_stage4_eval_line("STAGE4 STEP 0000 BASELINE (stage3/best)", ev0), flush=True)
        if tp_group is not None and tp_size > 1:
            bt = torch.tensor([best_eq11_avg], dtype=torch.float64, device=device)
            dist.broadcast(bt, src=0, group=tp_group)
            best_eq11_avg = float(bt.item())

    sharded_ids = {id(p) for p in sharded}
    replicated_ids = {id(p) for p in replicated}
    bucket_sh: dict[str, list[nn.Parameter]] = {}
    bucket_rep: dict[str, list[nn.Parameter]] = {}
    for g in opt.param_groups:
        bkey = "routed_up" if g["name"].startswith("routed_up_") else g["name"]
        for p in g["params"]:
            if id(p) in sharded_ids:
                bucket_sh.setdefault(bkey, []).append(p)
            elif id(p) in replicated_ids:
                bucket_rep.setdefault(bkey, []).append(p)

    rollout_budget = int(round(float(global_tokens) * float(rollout_frac)))
    replay_budget = max(0, int(global_tokens) - rollout_budget)

    t_stage0 = time.perf_counter()
    model.train()
    for step in range(start_step + 1, max_steps + 1):
        mult = cosine_lr_multiplier(step - 1, max_steps, warmup_steps, min_lr_ratio)
        if start_step > 0 and (step - start_step) <= 2:
            mult *= float(step - start_step) / 2.0
        for g in opt.param_groups:
            g["lr"] = g["base_lr"] * mult

        # Plan exact 50/50 microbatch schedule for this step upfront so gradient weighting is exact!
        roll_path_batches = rollout_stream.plan_step_batches(rollout_budget) if rollout_budget > 0 else []
        rep_path_batches: list[list[Path]] = []
        if replay_budget > 0:
            first_rep_p = replay_stream.next_paths(mb_replay_8k, is_long=True)
            first_rep_b = replay_stream._load_batch_cpu(first_rep_p)
            rep_mb_toks = max(int(first_rep_b["input_ids"].numel()), 1)
            n_rep_mb = max(1, int(round(float(replay_budget) / float(rep_mb_toks))))
            rep_path_batches.append(first_rep_p)
            for _ in range(n_rep_mb - 1):
                rep_path_batches.append(replay_stream.next_paths(mb_replay_8k, is_long=True))
        else:
            first_rep_b = None

        # Pre-load rollout batches to know exact token-weight total for distortion-free 50% weighting
        roll_batches_cpu = [rollout_stream.load_batch_cpu(ps) for ps in roll_path_batches]
        step_roll_toks = sum(int(b["valid_tokens"]) for b in roll_batches_cpu)
        step_roll_wsum = sum(float(b["weight_sum"]) for b in roll_batches_cpu)
        step_roll_gen_toks = sum(int(b["gen_tokens"]) for b in roll_batches_cpu)

        # Interleave rollout and replay microbatches cleanly
        work_items: list[tuple[str, Any]] = []
        n_roll = len(roll_batches_cpu)
        n_rep = len(rep_path_batches)
        step_rep_toks = 0
        rep_batches_cpu: list[dict[str, Any]] = []
        for ri, rpaths in enumerate(rep_path_batches):
            rb = first_rep_b if (ri == 0 and first_rep_b is not None) else replay_stream._load_batch_cpu(rpaths)
            rb["kind"] = "replay"
            rb["valid_tokens"] = int(rb["input_ids"].numel())
            rep_batches_cpu.append(rb)
            step_rep_toks += int(rb["valid_tokens"])

        for k in range(max(n_roll, n_rep)):
            if k < n_roll:
                work_items.append(("rollout", roll_batches_cpu[k]))
            if k < n_rep:
                work_items.append(("replay", rep_batches_cpu[k]))

        w_roll_total = rollout_frac if (n_roll > 0 and n_rep > 0) else (1.0 if n_roll > 0 else 0.0)
        w_rep_total = (1.0 - w_roll_total) if n_rep > 0 else 0.0

        opt.zero_grad()
        step_roll_kl = 0.0
        step_rep_kl = 0.0
        step_idx_l = 0.0
        step_rtr_l = 0.0

        for kind, cur_b in work_items:
            ids = cur_b["input_ids"].to(device=device, non_blocking=True)
            topk_ids = cur_b["topk_ids"].to(device=device, non_blocking=True)
            topk_probs = cur_b["topk_probs"].to(device=device, non_blocking=True)
            tail_mass = cur_b["tail_mass"].to(device=device, non_blocking=True)
            tok_w = cur_b["token_weights"].to(device=device, non_blocking=True) if "token_weights" in cur_b else None
            d_ids = cur_b["idx_topk_ids"].to(device=device, non_blocking=True) if "idx_topk_ids" in cur_b else None
            d_probs = cur_b["idx_topk_probs"].to(device=device, non_blocking=True) if "idx_topk_probs" in cur_b else None
            r_ids = cur_b["router_topk_ids"].to(device=device, non_blocking=True) if "router_topk_ids" in cur_b else None
            r_sc = (
                cur_b["router_topk_biased_scores"].to(device=device, non_blocking=True)
                if "router_topk_biased_scores" in cur_b
                else None
            )

            hidden, idx_loss, rtr_loss = model.forward_hidden(
                ids,
                dsa_target_ids=d_ids,
                dsa_target_probs=d_probs,
                dsa_stride=int(cur_b.get("idx_stride", 4)),
                router_target_ids=r_ids,
                router_target_scores=r_sc,
                router_stride=int(cur_b.get("router_stride", 8)),
                router_aux_tau=router_aux_tau,
                use_checkpoint=use_checkpoint,
                cpu_offload_ckpt=cpu_offload_ckpt,
            )
            kl_loss = vocab_parallel_sparse_kl(
                hidden,
                model.lm_head,
                topk_ids,
                topk_probs,
                tail_mass,
                vocab_start=model.vocab_start,
                vocab_end=model.vocab_end,
                tp_group=tp_group,
                tp_size=tp_size,
                token_weights=tok_w,
            )

            if kind == "rollout":
                # Algebraic cancellation of per-microbatch weight_sum inside vocab_parallel_sparse_kl
                frac_r = float(cur_b["weight_sum"]) / max(step_roll_wsum, 1e-12)
                mb_w = w_roll_total * frac_r
                step_roll_kl += float(kl_loss.detach().item()) * frac_r
            else:
                frac_p = float(cur_b["valid_tokens"]) / float(max(step_rep_toks, 1))
                mb_w = w_rep_total * frac_p
                step_rep_kl += float(kl_loss.detach().item()) * frac_p

            loss = mb_w * (kl_loss + lambda_idx * idx_loss + lambda_router * rtr_loss)
            loss.backward()
            step_idx_l += float(idx_loss.detach().item()) * mb_w
            step_rtr_l += float(rtr_loss.detach().item()) * mb_w

        # Release pageable boundary slabs before AdamW step!
        bo = getattr(model, "_boundary_offloader", None)
        if bo is not None and hasattr(bo, "clear_pool"):
            bo.clear_pool()

        grad_norm = 0.0
        for bkey in sorted(set(bucket_sh) | set(bucket_rep)):
            bgn = tp_clip_grad_norm(
                bucket_sh.get(bkey, []), bucket_rep.get(bkey, []), grad_clip, tp_group, tp_size, device
            )
            if bkey == "attn_proj":
                grad_norm = bgn

        opt.step()
        with torch.no_grad():
            for l_mod in model.layers:
                if l_mod.is_moe:
                    l_mod.mlp.coupled_scales.data.clamp_(min=1e-4)
        sync_replicated_params(replicated, tp_group, tp_size)

        seen_rollout_tokens += step_roll_toks
        seen_replay_tokens += step_rep_toks
        seen_tokens += step_roll_toks + step_rep_toks

        if tp_rank == 0 and (step <= 4 or step % 4 == 0 or step == max_steps):
            dt = time.perf_counter() - t_stage0
            peak_gib = torch.cuda.max_memory_allocated(device) / (1024**3) if torch.cuda.is_available() else 0.0
            print(
                f"[STAGE4 STEP {step:02d}/{max_steps:02d}] tok={seen_tokens/1e6:5.2f}M "
                f"(roll={seen_rollout_tokens/1e6:.2f}M gen_step={step_roll_gen_toks/1e3:.1f}k, rep={seen_replay_tokens/1e6:.2f}M) "
                f"kl_roll={step_roll_kl:.5f} kl_rep={step_rep_kl:.5f} idx={step_idx_l:.4f} rtr={step_rtr_l:.4f} "
                f"gn={grad_norm:.3f} lr={opt.param_groups[0]['lr']:.2e} peak={peak_gib:.1f}GiB "
                f"({seen_tokens/max(dt,1e-6):.0f} tok/s, {dt/60:.1f}m)",
                flush=True,
            )

        # Periodic Strict Gate G4 Canary Eval
        if (
            sealed_dir is not None
            and (sealed_dir / "windows-8192.json").is_file()
            and eval_every_steps > 0
            and (step % eval_every_steps == 0 or step == max_steps)
        ):
            model.eval()
            ev = run_sealed_eval_kimi31(
                model, sealed_dir, device=device, tp_rank=tp_rank, tp_size=tp_size, tp_group=tp_group,
                full_suite=False, include_2k=True, max_items_override=eval_max_items,
            )
            model.train()
            is_best = False
            g4_sum: dict[str, Any] = {}
            if tp_rank == 0 and ev:
                if base_ev is not None:
                    passed_g4, g4_sum = evaluate_gate_g4(ev, base_ev)
                    cand_eq11_avg = float(g4_sum["eq11_avg"])
                    is_best = bool(passed_g4 and cand_eq11_avg < best_eq11_avg)
                else:
                    c8 = ev["canary_8k"]
                    c2 = ev.get("canary_2k")
                    cand_eq11_avg = 0.5 * (
                        float(c8["equal_11_domain_kld"]) + float((c2 or c8)["equal_11_domain_kld"])
                    )
                    is_best = cand_eq11_avg < best_eq11_avg
                    g4_sum = {"passed": is_best, "eq11_avg": cand_eq11_avg}
                if is_best:
                    best_eq11_avg = cand_eq11_avg
                    best_ev = ev
                    gate_g4_promoted = True
                    best_ev_p.write_text(json.dumps(ev, indent=2) + "\n", encoding="utf-8")
                    os.chmod(best_ev_p, 0o644)
                history.append(
                    {
                        "step": step,
                        "tokens": seen_tokens,
                        "kl_roll": step_roll_kl,
                        "kl_rep": step_rep_kl,
                        "gate_g4": g4_sum,
                        "promoted_best": is_best,
                        **ev,
                    }
                )
                history_p.write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")
                verdict_s = "PROMOTE stage4/best" if is_best else ("GATE_G4_PASS_NOT_BEST" if g4_sum.get("passed") else "HOLD_STAGE3_BEST")
                print(f"{_fmt_stage4_eval_line(f'STAGE4 EVAL {step:02d}', ev)} | {verdict_s}", flush=True)
            if tp_group is not None and tp_size > 1:
                bt = torch.tensor([1.0 if is_best else 0.0, best_eq11_avg], dtype=torch.float64, device=device)
                dist.broadcast(bt, src=0, group=tp_group)
                is_best = bool(bt[0].item() > 0.5)
                best_eq11_avg = float(bt[1].item())
                if is_best:
                    gate_g4_promoted = True

            if is_best:
                model.save_delta_checkpoint(
                    out_dir / "best",
                    meta={
                        "stage": "stage4_opd_gkd",
                        "step": step,
                        "seen_tokens": seen_tokens,
                        "seen_rollout_tokens": seen_rollout_tokens,
                        "seen_replay_tokens": seen_replay_tokens,
                        "best_eq11_avg": best_eq11_avg,
                        "gate_g4_promoted": True,
                        "rollout_stream_state": rollout_stream.state_dict(),
                        "replay_stream_state": replay_stream.state_dict(),
                    },
                )

        if save_every_steps > 0 and (step % save_every_steps == 0 or step == max_steps):
            model.save_delta_checkpoint(
                latest_dir,
                meta={
                    "stage": "stage4_opd_gkd",
                    "step": step,
                    "seen_tokens": seen_tokens,
                    "seen_rollout_tokens": seen_rollout_tokens,
                    "seen_replay_tokens": seen_replay_tokens,
                    "best_eq11_avg": best_eq11_avg,
                    "gate_g4_promoted": gate_g4_promoted,
                    "rollout_stream_state": rollout_stream.state_dict(),
                    "replay_stream_state": replay_stream.state_dict(),
                },
            )

    # Write final Gate G4 report (stage4/best promoted vs fallback to immutable stage3/best)
    report: dict[str, Any] = {
        "stage": "stage4_opd_gkd",
        "gate_g4_verdict": "PROMOTE_STAGE4_BEST" if gate_g4_promoted else "FALLBACK_TO_STAGE3_BEST",
        "recommended_delta_ckpt": str(out_dir / "best") if gate_g4_promoted else str(immutable_s3_dir or ""),
        "steps_completed": max_steps,
        "seen_tokens": seen_tokens,
        "seen_rollout_tokens": seen_rollout_tokens,
        "seen_replay_tokens": seen_replay_tokens,
        "best_eq11_avg": best_eq11_avg,
        "stage3_baseline": base_ev,
        "stage4_best": best_ev,
    }
    if tp_rank == 0:
        rep_p = out_dir / "stage4_gate_g4_report.json"
        rep_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        os.chmod(rep_p, 0o644)
        print(
            f"[STAGE4 COMPLETE] verdict={report['gate_g4_verdict']} | "
            f"recommended={report['recommended_delta_ckpt']} | best_eq11_avg={best_eq11_avg:.6f}",
            flush=True,
        )
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage 4 50/50 Mixed-Replay On-Policy GKD Trainer (Opt B++)")
    ap.add_argument("--model-dir", type=str, default="/mnt/nvme/models/Kimi-K3.1-Pro")
    ap.add_argument("--encoded-dir", type=str, default="/mnt/nvme/kimi31_sub2bit/qad_run/stage2_committed")
    ap.add_argument("--init-delta", type=str, default="/mnt/nvme/kimi31_sub2bit/qad_run/stage3/best", help="Immutable stage3/best starting checkpoint")
    ap.add_argument("--rollout-dir", type=str, default="/mnt/nvme/kimi31/teacher_shards_stage4_opd")
    ap.add_argument("--replay-dir", type=str, default="/mnt/nvme/kimi31/teacher_shards_stage4_replay_w4")
    ap.add_argument("--sealed-dir", type=str, default="/mnt/nvme/kimi31/sealed_teacher_logits")
    ap.add_argument("--out-dir", type=str, default="/mnt/nvme/kimi31_sub2bit/qad_run/stage4")

    # Stage 4 GKD hyperparams (40 steps = 10.49M tok, 0.4x Stage 3 LR, 4-step warmup, 50/50 mixed replay)
    ap.add_argument("--s4-steps", type=int, default=40)
    ap.add_argument("--s4-warmup", type=int, default=4)
    ap.add_argument("--s4-eval-every", type=int, default=8)
    ap.add_argument("--s4-save-every", type=int, default=10)
    ap.add_argument("--s4-rollout-frac", type=float, default=0.5)
    ap.add_argument("--s4-prompt-weight", type=float, default=0.5)
    ap.add_argument("--s4-gen-weight", type=float, default=1.0)
    ap.add_argument("--s4-latent-lr", type=float, default=1.2e-6)
    ap.add_argument("--s4-ue4m3-lr", type=float, default=6.0e-4)
    ap.add_argument("--s4-coupled-lr", type=float, default=1.2e-5)
    ap.add_argument("--s4-attn-lr", type=float, default=6.0e-7)
    ap.add_argument("--s4-router-lr", type=float, default=2.0e-7)
    ap.add_argument("--s4-dsa-lr", type=float, default=8.0e-7)
    ap.add_argument("--s4-res-lr", type=float, default=4.0e-7)
    ap.add_argument("--s4-kda-decay-lr", type=float, default=1.2e-7)

    ap.add_argument("--global-tokens", type=int, default=262144)
    ap.add_argument("--mb-rollout", type=int, default=2)
    ap.add_argument("--mb-replay-8k", type=int, default=2)
    ap.add_argument("--lambda-idx", type=float, default=0.02)
    ap.add_argument("--lambda-router", type=float, default=0.02)
    ap.add_argument("--router-aux-tau", type=float, default=0.25)
    ap.add_argument("--grad-clip", type=float, default=0.5)
    ap.add_argument("--no-grad-checkpoint", action="store_true")
    ap.add_argument("--cpu-offload-ckpt", action="store_true")
    ap.add_argument("--no-8bit-adam", action="store_true")
    ap.add_argument("--no-opt-bpp-ste", action="store_true")
    ap.add_argument("--eval-full-at-end", action="store_true")
    ap.add_argument("--seed", type=int, default=20261207)
    args = ap.parse_args()

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))

    if world_size > 1:
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        dist.init_process_group(backend=backend, timeout=datetime.timedelta(minutes=60))
        tp_group = dist.group.WORLD
    else:
        tp_group = None

    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
        torch.cuda.memory._set_allocator_settings("expandable_segments:True")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
    else:
        device = torch.device("cpu")

    cfg = Kimi31Config.from_model_dir(Path(args.model_dir))
    model = Kimi31E8QADModel(
        cfg, tp_group=tp_group, tp_rank=rank, tp_size=world_size, use_sglang_kda_eval=True
    ).to(device)
    model.load_base_non_routed_weights(Path(args.model_dir), device, absorb_hadamard_on_load=True)
    model.load_encoded_e8_dir(Path(args.encoded_dir), device)
    init_delta = Path(args.init_delta)
    model.load_delta_checkpoint(init_delta, device)

    rollout_stream = Stage4RolloutShardStream(
        Path(args.rollout_dir),
        mb_seqs=args.mb_rollout,
        prompt_weight=args.s4_prompt_weight,
        gen_weight=args.s4_gen_weight,
        seed=args.seed,
    )
    replay_stream = SparseTeacherShardStream(
        Path(args.replay_dir), domain_balance="natural", long_ratio_80pct=False, seed=args.seed
    )
    sealed_dir = Path(args.sealed_dir) if args.sealed_dir else None

    rep = run_stage4_mixed_replay_gkd(
        model,
        rollout_stream,
        replay_stream,
        out_dir=Path(args.out_dir),
        immutable_s3_dir=init_delta,
        sealed_dir=sealed_dir,
        device=device,
        tp_rank=rank,
        tp_size=world_size,
        tp_group=tp_group,
        max_steps=args.s4_steps,
        warmup_steps=args.s4_warmup,
        global_tokens=args.global_tokens,
        rollout_frac=args.s4_rollout_frac,
        mb_replay_8k=args.mb_replay_8k,
        latent_scale_lr=args.s4_latent_lr,
        ue4m3_scale_lr=args.s4_ue4m3_lr,
        coupled_scale_lr=args.s4_coupled_lr,
        attn_lr=args.s4_attn_lr,
        router_lr=args.s4_router_lr,
        dsa_lr=args.s4_dsa_lr,
        attn_res_norm_lr=args.s4_res_lr,
        kda_decay_lr=args.s4_kda_decay_lr,
        lambda_idx=args.lambda_idx,
        lambda_router=args.lambda_router,
        router_aux_tau=args.router_aux_tau,
        grad_clip=args.grad_clip,
        save_every_steps=args.s4_save_every,
        eval_every_steps=args.s4_eval_every,
        use_checkpoint=not args.no_grad_checkpoint,
        cpu_offload_ckpt=args.cpu_offload_ckpt,
        use_8bit_adam=not args.no_8bit_adam,
        opt_b_pp_ste=not args.no_opt_bpp_ste,
    )

    if args.eval_full_at_end and sealed_dir is not None and (sealed_dir / "windows-8192.json").is_file():
        # Reload winning checkpoint (stage4/best if promoted by Gate G4, else immutable stage3/best!)
        rec_ckpt = rep.get("recommended_delta_ckpt", "")
        winner_dir = Path(rec_ckpt) if (rec_ckpt and (Path(rec_ckpt) / "READY").is_file()) else init_delta
        model.load_delta_checkpoint(winner_dir, device)
        model.set_mxfp4_dense_ste(not args.no_opt_bpp_ste)
        model.eval()
        ev_full = run_sealed_eval_kimi31(
            model, sealed_dir, device=device, tp_rank=rank, tp_size=world_size, tp_group=tp_group,
            full_suite=True, include_2k=True,
        )
        if rank == 0 and ev_full:
            fp = Path(args.out_dir) / "eval_full_128_512_stage4_winner.json"
            fp.write_text(json.dumps({"winner": str(winner_dir), **ev_full}, indent=2) + "\n", encoding="utf-8")
            os.chmod(fp, 0o644)
            w8 = ev_full["windows_8192"]
            c2 = ev_full.get("cuts_2048", {})
            dom_s = ", ".join(f"{k}={v:.4f}" for k, v in sorted(w8["per_domain"].items()))
            print(
                f"[STAGE4 FULL 128x8K + 512x2K ({winner_dir.name})] "
                f"8K_eq11={w8['equal_11_domain_kld']:.6f} (unw={w8['mean_kld']:.6f}, p99.9={w8['p99_9']:.4f}, top1={w8['top1_pct']:.2f}%) | "
                f"2K_eq11={c2.get('equal_11_domain_kld', float('nan')):.6f} "
                f"(unw={c2.get('mean_kld', float('nan')):.6f}, top1={c2.get('top1_pct', float('nan')):.2f}%) | "
                f"asst={w8.get('asst_kld', float('nan')):.4f} (nkl={w8.get('nkl_asst', float('nan')):.4f}, "
                f"high_H={w8.get('asst_high_H_kld', float('nan')):.4f}/{w8.get('asst_high_H_top1_pct', float('nan')):.1f}%) | "
                f"11dom=[{dom_s}]",
                flush=True,
            )

    rollout_stream.close()
    replay_stream.close()
    if world_size > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
