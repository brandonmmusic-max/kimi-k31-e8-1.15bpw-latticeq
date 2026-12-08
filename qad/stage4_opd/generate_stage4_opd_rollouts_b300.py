#!/usr/bin/env python3
"""TP=8 Batched Option-C Student Rollout Generator for Stage 4 On-Policy Distillation (OPD).

Decodes directly from the immutable `stage3/best` `Opt B++` (`1.148 bpw` E8 + NVFP4-4/6 W4A16 +
MXFP8 W8A16 + BF16 KDA decay) student checkpoint using bit-exact incremental KV + KDA + DSA
caches (`stage4_opd_decode.py`), with zero repack or quantization mismatch.

Outputs `/mnt/nvme/kimi31/corpus/kimi31_stage4_opd_rollouts.pt` matching the locked Stage 4
teacher-scoring contract (`sequences`, `generated_masks`, `prompt_lens`, `gen_lens`, `eos_reached`,
`domains`, `domain_groups`, `prompt_ids`, `sampling_config`) with atomic per-wave `--resume`
check-pointing for preemption safety.
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Optional

import torch
import torch.distributed as dist

# Ensure sibling /scripts/ modules are importable when invoked from /scripts_stage4/
_THIS_DIR = Path(__file__).resolve().parent
_DEFAULT_SCRIPTS_DIR = _THIS_DIR.parent / "scripts"
for _p in (_THIS_DIR, _DEFAULT_SCRIPTS_DIR):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from kimi31_e8_modules import Kimi31Config, Kimi31E8QADModel
from stage4_opd_decode import (
    Stage4DecodeCache,
    bake_opt_bpp_weights_inplace,
    decode_step,
    prefill_into_cache,
    sample_next_tokens,
)

DEFAULT_EOS_IDS: tuple[int, ...] = (163586, 163585)  # <|end_of_msg|> and [EOS]
DEFAULT_PAD_ID: int = 163839


def _parse_eos_ids(spec: str) -> tuple[int, ...]:
    vals = [int(x.strip()) for x in str(spec).split(",") if x.strip()]
    if not vals:
        raise ValueError(f"Empty --eos-token-ids spec: {spec!r}")
    return tuple(vals)


@torch.no_grad()
def generate_rollout_wave(
    model: Kimi31E8QADModel,
    cache: Stage4DecodeCache,
    wave_prompts: list[torch.Tensor],
    wave_max_new: list[int],
    *,
    temperature: float = 1.0,
    top_p: float = 0.95,
    top_k: int = 0,
    eos_token_ids: tuple[int, ...] = DEFAULT_EOS_IDS,
    pad_token_id: int = DEFAULT_PAD_ID,
    prefill_batch: int = 4,
    tp_rank: int = 0,
    tp_size: int = 1,
    tp_group=None,
    seed: int = 20261207,
    log_every_steps: int = 256,
    wave_tag: str = "W00",
) -> dict[str, Any]:
    """Prefill and concurrently decode one wave of `n_wave <= cache.batch_size` prompts.

    Returns exact unpadded per-sequence tensors (`sequences`, `generated_masks`, `prompt_lens`,
    `gen_lens`, `eos_reached`) on rank 0 (and empty dict on non-zero ranks).
    """
    n_wave = len(wave_prompts)
    B = cache.batch_size
    assert 1 <= n_wave <= B, f"Wave size {n_wave} exceeds cache.batch_size={B}"
    dev = cache.device
    max_seq = cache.max_seq_len
    eos_set = set(int(e) for e in eos_token_ids)

    cache.reset()
    # Clamp per-sequence max_new so `prompt_len + gen_len <= max_seq` strictly
    p_lens_list = [int(p.numel()) for p in wave_prompts]
    eff_max_new = [max(1, min(int(mn), max_seq - pl)) for pl, mn in zip(p_lens_list, wave_max_new)]
    max_steps = max(eff_max_new)

    # 1. Sub-batched right-padded causal prefill into cache slots [0 .. n_wave-1]
    t_pf0 = time.perf_counter()
    logits_chunks: list[torch.Tensor] = []
    pfb = max(1, int(prefill_batch))
    for s0 in range(0, n_wave, pfb):
        s1 = min(s0 + pfb, n_wave)
        sub_p = wave_prompts[s0:s1]
        sub_lens = [int(p.numel()) for p in sub_p]
        t_max = max(sub_lens)
        padded = torch.full((s1 - s0, t_max), int(pad_token_id), dtype=torch.int64, device=dev)
        for j, p_t in enumerate(sub_p):
            padded[j, : sub_lens[j]] = p_t.to(device=dev, dtype=torch.int64)
        lens_t = torch.tensor(sub_lens, dtype=torch.int64, device=dev)
        lg_sub = prefill_into_cache(model, cache, padded, lens_t, slot_start=s0)
        logits_chunks.append(lg_sub)
    if n_wave < B:
        # Pad inactive tail slots in logits_0 so decode_step always runs fixed shape [B, 1]
        pad_lg = torch.zeros((B - n_wave, logits_chunks[0].shape[-1]), dtype=logits_chunks[0].dtype, device=dev)
        logits_chunks.append(pad_lg)
    logits = torch.cat(logits_chunks, dim=0)  # [B, V] on rank 0
    dt_pf = time.perf_counter() - t_pf0

    # 2. Concurrent batched decode loop across all B slots
    gen_rng = torch.Generator(device=dev).manual_seed(int(seed)) if tp_rank == 0 else None
    finished = torch.zeros((B,), dtype=torch.bool, device=dev)
    if n_wave < B:
        finished[n_wave:] = True
    eos_hit = [False] * n_wave
    generated_lists: list[list[int]] = [[] for _ in range(n_wave)]
    total_gen_tokens = 0
    t_dec0 = time.perf_counter()

    for step_idx in range(max_steps):
        next_tok = sample_next_tokens(
            logits,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            tp_rank=tp_rank,
            tp_size=tp_size,
            tp_group=tp_group,
            generator=gen_rng,
        )  # [B] int64 synchronized on ALL ranks

        active_now = ~finished
        tok_cpu = next_tok.tolist()
        fin_cpu = finished.tolist()
        for b in range(n_wave):
            if not fin_cpu[b]:
                tid = int(tok_cpu[b])
                generated_lists[b].append(tid)
                total_gen_tokens += 1
                if tid in eos_set:
                    eos_hit[b] = True
                    finished[b] = True
                elif len(generated_lists[b]) >= eff_max_new[b] or (p_lens_list[b] + len(generated_lists[b])) >= max_seq:
                    finished[b] = True

        if bool(finished.all().item()):
            break

        # Feed newly generated tokens for still-active sequences (inactive slots stay frozen!)
        next_in = torch.where(active_now, next_tok, torch.full_like(next_tok, int(pad_token_id)))
        # Only slots still needing ANOTHER token after this one must advance cache state;
        # slots that just emitted EOS can safely stay frozen (`~finished`).
        logits = decode_step(model, cache, next_in, active_mask=~finished)

        if tp_rank == 0 and log_every_steps > 0 and ((step_idx + 1) % log_every_steps == 0):
            n_act = int((~finished[:n_wave]).sum().item())
            dt_d = max(time.perf_counter() - t_dec0, 1e-6)
            print(
                f"  [{wave_tag} step {step_idx+1:4d}/{max_steps:4d}] active={n_act:3d}/{n_wave:3d} "
                f"gen_tok={total_gen_tokens:7d} ({total_gen_tokens/dt_d:6.0f} dec tok/s)",
                flush=True,
            )

    dt_dec = time.perf_counter() - t_dec0
    if tp_rank != 0:
        return {}

    sequences: list[torch.Tensor] = []
    generated_masks: list[torch.Tensor] = []
    gen_lens: list[int] = []
    for b in range(n_wave):
        p_t = wave_prompts[b].to(dtype=torch.int32, device="cpu").contiguous()
        g_t = torch.tensor(generated_lists[b], dtype=torch.int32, device="cpu")
        seq = torch.cat((p_t, g_t), dim=0).contiguous()
        mask = torch.zeros((seq.numel(),), dtype=torch.uint8, device="cpu")
        mask[p_t.numel() :] = 1
        sequences.append(seq)
        generated_masks.append(mask)
        gen_lens.append(int(g_t.numel()))

    return {
        "sequences": sequences,
        "generated_masks": generated_masks,
        "prompt_lens": p_lens_list,
        "gen_lens": gen_lens,
        "eos_reached": eos_hit,
        "prefill_sec": round(dt_pf, 2),
        "decode_sec": round(dt_dec, 2),
        "total_prompt_tokens": int(sum(p_lens_list)),
        "total_gen_tokens": int(sum(gen_lens)),
    }


def _load_prompts_file(path: Path) -> tuple[list[torch.Tensor], list[str], list[str], list[str], list[int]]:
    data = torch.load(str(path), map_location="cpu", weights_only=False)
    raw_prompts = data.get("prompts")
    if raw_prompts is None:
        raw_prompts = data.get("prompt_ids_list")
    if raw_prompts is None:
        raw_prompts = data.get("input_ids")
    assert raw_prompts is not None, f"Unrecognized prompt keys in {path}: {list(data.keys())}"

    prompts: list[torch.Tensor] = []
    for p in raw_prompts:
        t = p if isinstance(p, torch.Tensor) else torch.tensor(p, dtype=torch.int32)
        prompts.append(t.to(dtype=torch.int32).reshape(-1).contiguous())

    n = len(prompts)
    domains = [str(x) for x in data.get("domains", ["unknown"] * n)]
    domain_groups = [str(x) for x in data.get("domain_groups", ["anchor"] * n)]
    prompt_ids = [str(x) for x in data.get("prompt_ids", [f"opd_{i:05d}" for i in range(n)])]
    raw_mn = data.get("max_new_tokens", 2048)
    if isinstance(raw_mn, int):
        max_new = [int(raw_mn)] * n
    else:
        max_new = [int(x) for x in raw_mn]
    assert len(domains) == n and len(domain_groups) == n and len(prompt_ids) == n and len(max_new) == n
    return prompts, domains, domain_groups, prompt_ids, max_new


def run_rollout_generation(
    model: Kimi31E8QADModel,
    prompts_path: Path,
    out_pt: Path,
    *,
    work_dir: Path,
    batch_size: int = 96,
    prefill_batch: int = 4,
    max_seq_len: int = 8192,
    max_new_tokens_cap: int = 2048,
    temperature: float = 1.0,
    top_p: float = 0.95,
    top_k: int = 0,
    eos_token_ids: tuple[int, ...] = DEFAULT_EOS_IDS,
    pad_token_id: int = DEFAULT_PAD_ID,
    seed: int = 20261207,
    max_prompts: int = 0,
    resume: bool = True,
    bake_opt_bpp: bool = True,
    source_ckpt_desc: str = "",
    device: torch.device,
    tp_rank: int = 0,
    tp_size: int = 1,
    tp_group=None,
) -> dict[str, Any]:
    """Run full length-bucketed TP=8 rollout generation with atomic per-wave preemption resume."""
    t_all = time.perf_counter()
    if bake_opt_bpp:
        bake_stats = bake_opt_bpp_weights_inplace(model)
        if tp_rank == 0:
            print(f"[OPD-ROLLOUT] Baked Opt B++ weights in-place (0.0 bit-exact): {bake_stats}", flush=True)
    model.eval()

    prompts, domains, domain_groups, prompt_ids, max_new_list = _load_prompts_file(prompts_path)
    if max_prompts > 0:
        prompts = prompts[:max_prompts]
        domains = domains[:max_prompts]
        domain_groups = domain_groups[:max_prompts]
        prompt_ids = prompt_ids[:max_prompts]
        max_new_list = max_new_list[:max_prompts]
    n_total = len(prompts)
    eff_mn_cap = [min(int(mn), int(max_new_tokens_cap)) for mn in max_new_list]

    # Sort by prompt length to minimize prefill padding and group similar lengths into waves
    order = sorted(range(n_total), key=lambda i: (int(prompts[i].numel()), i))
    eff_bs = min(int(batch_size), max(n_total, 1))
    waves = [order[s0 : s0 + eff_bs] for s0 in range(0, n_total, eff_bs)]

    work_dir.mkdir(parents=True, exist_ok=True)
    cache = Stage4DecodeCache.allocate(model, batch_size=eff_bs, max_seq_len=max_seq_len, device=device)
    if tp_rank == 0:
        print(
            f"[OPD-ROLLOUT] n_prompts={n_total} | waves={len(waves)} (B={eff_bs}, prefill_B={prefill_batch}) "
            f"| cache={cache.memory_gib():.2f} GiB/GPU | temp={temperature} top_p={top_p} eos={eos_token_ids}",
            flush=True,
        )

    wave_files: list[Path] = []
    for wi, idxs in enumerate(waves):
        wf = work_dir / f"wave_{wi:04d}.pt"
        wave_files.append(wf)
        skip_flag = 1 if (resume and wf.is_file()) else 0
        if tp_group is not None and tp_size > 1:
            st = torch.tensor([skip_flag], dtype=torch.int32, device=device)
            dist.broadcast(st, src=0, group=tp_group)
            skip_flag = int(st.item())
        if skip_flag:
            if tp_rank == 0:
                print(f"[OPD-ROLLOUT] Skipping completed wave {wi+1}/{len(waves)} ({wf.name})", flush=True)
            continue

        w_prompts = [prompts[i] for i in idxs]
        w_mn = [eff_mn_cap[i] for i in idxs]
        w_res = generate_rollout_wave(
            model,
            cache,
            w_prompts,
            w_mn,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            eos_token_ids=eos_token_ids,
            pad_token_id=pad_token_id,
            prefill_batch=prefill_batch,
            tp_rank=tp_rank,
            tp_size=tp_size,
            tp_group=tp_group,
            seed=int(seed) + wi * 10007,
            wave_tag=f"W{wi:02d}/{len(waves):02d}",
        )
        if tp_rank == 0:
            payload_w = {"orig_indices": idxs, **w_res}
            tmp_wf = wf.with_suffix(".pt.tmp")
            torch.save(payload_w, str(tmp_wf))
            os.chmod(tmp_wf, 0o644)
            os.replace(tmp_wf, wf)
            eos_pct = 100.0 * sum(1 for x in w_res["eos_reached"] if x) / max(len(idxs), 1)
            avg_gen = w_res["total_gen_tokens"] / max(len(idxs), 1)
            print(
                f"[OPD-ROLLOUT WAVE {wi+1:02d}/{len(waves):02d}] n={len(idxs)} "
                f"pf={w_res['prefill_sec']:.1f}s dec={w_res['decode_sec']:.1f}s "
                f"({w_res['total_gen_tokens']/max(w_res['decode_sec'],1e-6):.0f} dec tok/s) "
                f"avg_gen={avg_gen:.0f} eos={eos_pct:.1f}%",
                flush=True,
            )
        if tp_group is not None and tp_size > 1:
            dist.barrier(group=tp_group)

    del cache
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    if tp_rank != 0:
        return {}

    # Reassemble all waves in original prompt order 0..n_total-1
    seq_all: list[Optional[torch.Tensor]] = [None] * n_total
    mask_all: list[Optional[torch.Tensor]] = [None] * n_total
    plen_all: list[int] = [0] * n_total
    glen_all: list[int] = [0] * n_total
    eos_all: list[bool] = [False] * n_total
    tot_pf_s = 0.0
    tot_dec_s = 0.0

    for wf in wave_files:
        w = torch.load(str(wf), map_location="cpu", weights_only=False)
        tot_pf_s += float(w.get("prefill_sec", 0.0))
        tot_dec_s += float(w.get("decode_sec", 0.0))
        for loc_i, orig_i in enumerate(w["orig_indices"]):
            seq_all[orig_i] = w["sequences"][loc_i]
            mask_all[orig_i] = w["generated_masks"][loc_i]
            plen_all[orig_i] = int(w["prompt_lens"][loc_i])
            glen_all[orig_i] = int(w["gen_lens"][loc_i])
            eos_all[orig_i] = bool(w["eos_reached"][loc_i])

    assert all(s is not None for s in seq_all), "Missing rollout sequence after wave assembly!"
    sampling_cfg = {
        "temperature": float(temperature),
        "top_p": float(top_p),
        "top_k": int(top_k),
        "eos_token_ids": list(eos_token_ids),
        "pad_token_id": int(pad_token_id),
        "max_seq_len": int(max_seq_len),
        "max_new_tokens_cap": int(max_new_tokens_cap),
        "seed": int(seed),
    }
    out_pt.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = out_pt.with_suffix(".pt.tmp")
    torch.save(
        {
            "sequences": seq_all,
            "generated_masks": mask_all,
            "prompt_lens": plen_all,
            "gen_lens": glen_all,
            "eos_reached": eos_all,
            "domains": domains,
            "domain_groups": domain_groups,
            "prompt_ids": prompt_ids,
            "sampling_config": sampling_cfg,
            "source_ckpt": source_ckpt_desc,
        },
        str(tmp_out),
    )
    os.chmod(tmp_out, 0o644)
    os.replace(tmp_out, out_pt)

    by_dom: dict[str, dict[str, Any]] = {}
    for d, pl, gl, er in zip(domains, plen_all, glen_all, eos_all):
        rec = by_dom.setdefault(d, {"n": 0, "prompt_tok": 0, "gen_tok": 0, "eos": 0})
        rec["n"] += 1
        rec["prompt_tok"] += pl
        rec["gen_tok"] += gl
        rec["eos"] += int(er)
    for rec in by_dom.values():
        rec["avg_gen"] = round(rec["gen_tok"] / max(rec["n"], 1), 1)
        rec["eos_pct"] = round(100.0 * rec["eos"] / max(rec["n"], 1), 1)

    report = {
        "out_pt": str(out_pt),
        "n_rollouts": n_total,
        "total_prompt_tokens": int(sum(plen_all)),
        "total_gen_tokens": int(sum(glen_all)),
        "total_tokens": int(sum(plen_all) + sum(glen_all)),
        "mean_prompt_len": round(sum(plen_all) / max(n_total, 1), 1),
        "mean_gen_len": round(sum(glen_all) / max(n_total, 1), 1),
        "eos_reached_pct": round(100.0 * sum(1 for x in eos_all if x) / max(n_total, 1), 2),
        "prefill_sec": round(tot_pf_s, 1),
        "decode_sec": round(tot_dec_s, 1),
        "decode_tok_per_s": round(sum(glen_all) / max(tot_dec_s, 1e-6), 1),
        "total_elapsed_min": round((time.perf_counter() - t_all) / 60.0, 2),
        "sampling_config": sampling_cfg,
        "source_ckpt": source_ckpt_desc,
        "per_domain": by_dom,
    }
    rep_p = out_pt.with_name(out_pt.stem + "_report.json")
    rep_tmp = rep_p.with_suffix(".json.tmp")
    rep_tmp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    os.chmod(rep_tmp, 0o644)
    os.replace(rep_tmp, rep_p)
    print(
        f"[OPD-ROLLOUT DONE] {n_total} rollouts -> {out_pt} | "
        f"gen={report['total_gen_tokens']/1e6:.2f}M tok (mean={report['mean_gen_len']:.0f}, "
        f"eos={report['eos_reached_pct']:.1f}%) | {report['decode_tok_per_s']:.0f} dec tok/s "
        f"({report['total_elapsed_min']:.1f} min)",
        flush=True,
    )
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="TP=8 Batched Option-C Stage 4 OPD Rollout Generator")
    ap.add_argument("--model-dir", type=str, default="/mnt/nvme/models/Kimi-K3.1-Pro")
    ap.add_argument("--encoded-dir", type=str, default="/mnt/nvme/kimi31_sub2bit/qad_run/stage2_committed")
    ap.add_argument("--delta-ckpt", type=str, default="/mnt/nvme/kimi31_sub2bit/qad_run/stage3/best")
    ap.add_argument("--prompts-pt", type=str, default="/mnt/nvme/kimi31/corpus/kimi31_stage4_opd_prompts.pt")
    ap.add_argument("--out-pt", type=str, default="/mnt/nvme/kimi31/corpus/kimi31_stage4_opd_rollouts.pt")
    ap.add_argument("--work-dir", type=str, default="/mnt/nvme/kimi31_sub2bit/qad_run/stage4_rollout_waves")
    ap.add_argument("--batch-size", type=int, default=96, help="Concurrent sequences decoded per wave (64..128 on 8x B300)")
    ap.add_argument("--prefill-batch", type=int, default=4, help="Sub-batch size during prompt prefill to bound HBM")
    ap.add_argument("--max-seq-len", type=int, default=8192)
    ap.add_argument("--max-new-tokens", type=int, default=2048)
    ap.add_argument("--temperature", type=float, default=1.0, help="Kimi-K3.1-Pro official default temperature=1.0")
    ap.add_argument("--top-p", type=float, default=0.95, help="Kimi-K3.1-Pro official default top_p=0.95")
    ap.add_argument("--top-k", type=int, default=0)
    ap.add_argument("--eos-token-ids", type=str, default="163586,163585")
    ap.add_argument("--pad-token-id", type=int, default=DEFAULT_PAD_ID)
    ap.add_argument("--seed", type=int, default=20261207)
    ap.add_argument("--max-prompts", type=int, default=0, help="Optional cap for fast smoke tests (0 = all)")
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--no-bake-opt-bpp", action="store_true", help="Keep unquantized BF16 dense weights instead of Opt B++")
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
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
    else:
        device = torch.device("cpu")

    t_load = time.perf_counter()
    cfg = Kimi31Config.from_model_dir(Path(args.model_dir))
    model = Kimi31E8QADModel(
        cfg, tp_group=tp_group, tp_rank=rank, tp_size=world_size, use_sglang_kda_eval=False
    ).to(device)
    model.load_base_non_routed_weights(Path(args.model_dir), device, absorb_hadamard_on_load=True)
    model.load_encoded_e8_dir(Path(args.encoded_dir), device)
    if args.delta_ckpt:
        model.load_delta_checkpoint(Path(args.delta_ckpt), device)
    if rank == 0:
        print(
            f"[OPD-ROLLOUT] Loaded Opt B++ student (encoded={args.encoded_dir}, delta={args.delta_ckpt}) "
            f"in {time.perf_counter() - t_load:.1f}s",
            flush=True,
        )

    run_rollout_generation(
        model,
        Path(args.prompts_pt),
        Path(args.out_pt),
        work_dir=Path(args.work_dir),
        batch_size=args.batch_size,
        prefill_batch=args.prefill_batch,
        max_seq_len=args.max_seq_len,
        max_new_tokens_cap=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        eos_token_ids=_parse_eos_ids(args.eos_token_ids),
        pad_token_id=args.pad_token_id,
        seed=args.seed,
        max_prompts=args.max_prompts,
        resume=not args.no_resume,
        bake_opt_bpp=not args.no_bake_opt_bpp,
        source_ckpt_desc=f"{args.encoded_dir} + {args.delta_ckpt}",
        device=device,
        tp_rank=rank,
        tp_size=world_size,
        tp_group=tp_group,
    )

    if world_size > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
