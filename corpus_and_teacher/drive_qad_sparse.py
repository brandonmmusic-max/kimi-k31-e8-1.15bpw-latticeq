import argparse
import json
import os
import time
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

import torch

TARGET_DEFAULT = "/mnt/nvme/kimi31/logs/TARGET.json"
EXPECTED_ATTN_RES_VALID_R = [2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 9]


def wait_for_health(base_url: str, timeout_s: int = 900) -> None:
    t0 = time.time()
    url = f"{base_url}/health"
    while time.time() - t0 < timeout_s:
        try:
            with urllib.request.urlopen(url, timeout=5) as resp:
                if resp.status == 200:
                    print(f"[qad-driver] Server healthy after {time.time() - t0:.1f}s", flush=True)
                    return
        except Exception:
            pass
        time.sleep(2.0)
    raise RuntimeError(f"Server at {url} did not become healthy within {timeout_s}s")


def post_generate(base_url: str, input_ids: List[int]) -> Dict[str, Any]:
    payload = json.dumps(
        {
            "input_ids": input_ids,
            "sampling_params": {
                "max_new_tokens": 1,
                "temperature": 0.0,
            },
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url}/generate",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=300) as resp:
        return json.loads(resp.read().decode("utf-8"))


def write_target_atomic(target_path: str, spec: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(target_path), exist_ok=True)
    tmp = target_path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(spec, f)
    os.replace(tmp, target_path)


def wait_for_done(done_path: str, timeout_s: int = 300) -> Dict[str, Any]:
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        if os.path.exists(done_path):
            with open(done_path, "r") as f:
                rec = json.load(f)
            if rec.get("error"):
                raise RuntimeError(f"QAD writer failed for {done_path}: {rec['error']}")
            return rec
        time.sleep(0.05)
    raise RuntimeError(f"Timed out waiting for QAD done file: {done_path}")


def verify_smoke_shard(shard_path: str, expected_seq_len: int, attn_res_stride: int) -> None:
    d = torch.load(shard_path, weights_only=False)
    ar = d["attn_res_routing_probs"]
    vr = d["attn_res_site_valid_r"].tolist()
    exp_t = expected_seq_len // attn_res_stride
    if tuple(ar.shape) != (16, exp_t, 9):
        raise RuntimeError(f"Smoke AttnRes shape mismatch: {tuple(ar.shape)} vs (16, {exp_t}, 9)")
    if vr != EXPECTED_ATTN_RES_VALID_R:
        raise RuntimeError(f"Smoke AttnRes valid_r mismatch: {vr} vs {EXPECTED_ATTN_RES_VALID_R}")
    if torch.isnan(ar).any() or torch.isinf(ar).any():
        raise RuntimeError("Smoke AttnRes contains NaN/Inf!")
    row_sums = ar.float().sum(dim=-1)
    min_s, max_s = float(row_sums.min().item()), float(row_sums.max().item())
    if min_s < 0.99 or max_s > 1.01:
        raise RuntimeError(f"Smoke AttnRes prob sum out of [0.99, 1.01]: min={min_s:.4f} max={max_s:.4f}")
    for s_i, r_v in enumerate(vr):
        if r_v < 9 and float(ar[s_i, :, r_v:].abs().max().item()) > 0.0:
            raise RuntimeError(f"Smoke AttnRes non-zero padding at site {s_i} beyond valid_r={r_v}")
    print(
        f"[qad-driver:smoke] AttnRes PASS: shape={tuple(ar.shape)} dtype={ar.dtype} "
        f"sum_range=[{min_s:.5f}, {max_s:.5f}] valid_r={vr}",
        flush=True,
    )


def _stratified_subset_indices(domains: List[Any], target_n: int) -> List[int]:
    """Deterministic largest-remainder stratified subset preserving exact domain proportions."""
    total = len(domains)
    if target_n >= total:
        return list(range(total))
    by_dom: Dict[str, List[int]] = {}
    for i, d in enumerate(domains):
        by_dom.setdefault(str(d), []).append(i)
    quotas: Dict[str, int] = {}
    rems: List[Tuple[float, str]] = []
    for dom in sorted(by_dom.keys()):
        exact = target_n * len(by_dom[dom]) / total
        q = int(exact)
        quotas[dom] = q
        rems.append((exact - q, dom))
    rem_need = target_n - sum(quotas.values())
    rems.sort(key=lambda x: (-x[0], x[1]))
    for _, dom in rems[:rem_need]:
        quotas[dom] += 1
    picked: List[int] = []
    for dom in sorted(by_dom.keys()):
        idxs = by_dom[dom]
        q = quotas[dom]
        if q <= 0:
            continue
        # Evenly spaced across domain positions
        step = len(idxs) / q
        chosen = [idxs[int(k * step)] for k in range(q)]
        picked.extend(chosen)
    picked.sort()
    return picked


def dump_split(
    base_url: str,
    target_path: str,
    corpus_pt: str,
    out_dir: str,
    split_name: str,
    idx_stride: int,
    router_stride: int,
    attn_res_stride: int,
    max_inflight: int,
    smoke: bool = False,
    target_long: Optional[int] = None,
    target_short: Optional[int] = None,
) -> Dict[str, Any]:
    data = torch.load(corpus_pt, weights_only=False)
    done_dir = os.path.join(out_dir, ".done")
    os.makedirs(done_dir, exist_ok=True)

    items: List[Tuple[str, List[int], str, str, str, str]] = []
    long_ids = data["long_ids"]
    long_doms = data["long_domains"]
    long_grps = data["long_groups"]
    if smoke:
        long_indices = [0]
    elif target_long is not None:
        long_indices = _stratified_subset_indices(long_doms, target_long)
    else:
        long_indices = list(range(int(long_ids.shape[0])))
    for i in long_indices:
        sid = f"long_{i:05d}"
        items.append(
            (
                sid,
                long_ids[i].tolist(),
                os.path.join(out_dir, f"{sid}.pt"),
                os.path.join(done_dir, f"{sid}.json"),
                str(long_doms[i]),
                str(long_grps[i]),
            )
        )
    if not smoke and "short_ids" in data:
        short_ids = data["short_ids"]
        short_doms = data["short_domains"]
        short_grps = data["short_groups"]
        if target_short is not None:
            short_indices = _stratified_subset_indices(short_doms, target_short)
        else:
            short_indices = list(range(int(short_ids.shape[0])))
        for i in short_indices:
            sid = f"short_{i:05d}"
            items.append(
                (
                    sid,
                    short_ids[i].tolist(),
                    os.path.join(out_dir, f"{sid}.pt"),
                    os.path.join(done_dir, f"{sid}.json"),
                    str(short_doms[i]),
                    str(short_grps[i]),
                )
            )

    t0 = time.time()
    pending: List[Tuple[str, str]] = []
    recs: Dict[str, Dict[str, Any]] = {}
    dumped_new = 0
    tokens_new = 0

    for idx, (sid, ids, out_path, done_path, dom, grp) in enumerate(items):
        if not smoke and os.path.exists(out_path) and os.path.exists(done_path):
            with open(done_path, "r") as f:
                rec = json.load(f)
            if (
                not rec.get("error")
                and rec.get("bytes") == os.path.getsize(out_path)
                and rec.get("n_attn_res_sites") == 16
            ):
                recs[sid] = rec
                continue

        while len(pending) >= max_inflight:
            p_sid, p_done = pending.pop(0)
            recs[p_sid] = wait_for_done(p_done)

        if os.path.exists(done_path):
            os.unlink(done_path)

        spec = {
            "mode": "qad_sparse",
            "seq_id": sid,
            "expected_len": len(ids),
            "out_path": out_path,
            "done_path": done_path,
            "idx_stride": idx_stride,
            "router_stride": router_stride,
            "attn_res_stride": attn_res_stride,
            "capture_attn_res": True,
            "vocab_topk": 128,
            "idx_topk": 32,
            "router_topk": 24,
            "domain": dom,
            "domain_group": grp,
        }
        write_target_atomic(target_path, spec)
        post_generate(base_url, ids)
        if os.path.exists(target_path):
            raise RuntimeError(f"TARGET.json was NOT consumed by QAD hook for {sid}!")

        pending.append((sid, done_path))
        dumped_new += 1
        tokens_new += len(ids)

        if dumped_new <= 3 or dumped_new % 100 == 0 or idx == len(items) - 1:
            elapsed = time.time() - t0
            tok_s = tokens_new / max(elapsed, 1e-6)
            eta_s = (len(items) - idx - 1) * (elapsed / max(dumped_new, 1))
            print(
                f"[qad-driver:{split_name}] {idx + 1}/{len(items)} {sid} "
                f"({len(ids)} tok, {dom}) | {tok_s:.0f} tok/s | ETA {eta_s / 60:.1f}m",
                flush=True,
            )

    for p_sid, p_done in pending:
        recs[p_sid] = wait_for_done(p_done)

    ordered = [recs[sid] for sid, *_ in items]
    for r in ordered:
        if (
            r.get("n_idx_layers") != 24
            or r.get("n_router_layers") != 92
            or r.get("n_attn_res_sites") != 16
        ):
            sid_r = r.get("seq_id")
            raise RuntimeError(
                f"Layer/site count mismatch in {sid_r}: "
                f"idx={r.get("n_idx_layers")} rtr={r.get("n_router_layers")} "
                f"ar={r.get("n_attn_res_sites")}"
            )

    if smoke:
        verify_smoke_shard(items[0][2], len(items[0][1]), attn_res_stride)

    total_bytes = sum(int(r["bytes"]) for r in ordered)
    total_toks = sum(int(r["seq_len"]) for r in ordered)
    mean_acc = sum(float(r["top1_next_acc"]) for r in ordered) / max(len(ordered), 1)
    mean_tail = sum(float(r["mean_tail_mass"]) for r in ordered) / max(len(ordered), 1)

    manifest = {
        "model": "moonshotai/Kimi-K3.1-Pro",
        "split": split_name,
        "corpus_pt": corpus_pt,
        "num_shards": len(ordered),
        "total_tokens": total_toks,
        "total_bytes": total_bytes,
        "total_gib": round(total_bytes / (1024 ** 3), 3),
        "idx_stride": idx_stride,
        "router_stride": router_stride,
        "attn_res_stride": attn_res_stride,
        "vocab_topk": 128,
        "idx_topk": 32,
        "router_topk": 24,
        "n_idx_layers": 24,
        "n_router_layers": 92,
        "n_attn_res_sites": 16,
        "attn_res_max_r": 9,
        "attn_res_site_layers": [12, 12, 24, 24, 36, 36, 48, 48, 60, 60, 72, 72, 84, 84, 92, 93],
        "attn_res_site_kinds": [0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 1, 2],
        "attn_res_site_valid_r": EXPECTED_ATTN_RES_VALID_R,
        "mean_top1_next_acc": round(mean_acc, 6),
        "mean_tail_mass": round(mean_tail, 6),
        "elapsed_s": round(time.time() - t0, 1),
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "shards": [
            {
                "file": os.path.basename(out_path),
                "id": sid,
                "domain": dom,
                "domain_group": grp,
                "seq_len": len(ids),
                "bytes": int(recs[sid]["bytes"]),
            }
            for sid, ids, out_path, _, dom, grp in items
        ],
    }
    if not smoke:
        mpath = os.path.join(out_dir, "manifest.json")
        with open(mpath + ".tmp", "w") as f:
            json.dump(manifest, f, indent=2)
        os.replace(mpath + ".tmp", mpath)
    summary = {k: v for k, v in manifest.items() if k != "shards"}
    print(f"[qad-driver:{split_name}] DONE: {json.dumps(summary)}", flush=True)
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=30000)
    ap.add_argument("--target-file", default=TARGET_DEFAULT)
    ap.add_argument("--idx-stride", type=int, default=4)
    ap.add_argument("--router-stride", type=int, default=8)
    ap.add_argument("--attn-res-stride", type=int, default=8)
    ap.add_argument("--max-inflight", type=int, default=8)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument(
        "--split",
        choices=[
            "dev",
            "wave1",
            "both",
            "stage2_w2",
            "stage2_wave2",
            "stage2_wave2_25m",
            "stage3_1500",
            "stage2_w2_plus_s3",
            "stage2_w3",
            "stage2_wave3",
            "stage2_both",
        ],
        default="stage2_w2_plus_s3",
    )
    args = ap.parse_args()

    base_url = f"http://127.0.0.1:{args.port}"
    wait_for_health(base_url)

    if args.smoke:
        smoke_corpus = (
            "/mnt/nvme/kimi31/corpus/kimi31_stage2_wave3_nv.pt"
            if args.split in ("stage2_w3", "stage2_wave3", "stage3_1500")
            else "/mnt/nvme/kimi31/corpus/kimi31_stage2_wave2_nv.pt"
        )
        dump_split(
            base_url,
            args.target_file,
            smoke_corpus,
            "/mnt/nvme/kimi31/gate_check/qad_stage2_smoke",
            "smoke",
            args.idx_stride,
            args.router_stride,
            args.attn_res_stride,
            1,
            smoke=True,
        )
        return

    if args.split in ("dev", "both"):
        dump_split(
            base_url,
            args.target_file,
            "/mnt/nvme/kimi31/corpus/kimi31_dev_canary_8k.pt",
            "/mnt/nvme/kimi31/teacher_shards_dev",
            "dev_canary",
            args.idx_stride,
            args.router_stride,
            args.attn_res_stride,
            args.max_inflight,
        )
    if args.split in ("wave1", "both"):
        dump_split(
            base_url,
            args.target_file,
            "/mnt/nvme/kimi31/corpus/kimi31_qad_wave1_8k.pt",
            "/mnt/nvme/kimi31/teacher_shards_wave1",
            "qad_wave1",
            args.idx_stride,
            args.router_stride,
            args.attn_res_stride,
            args.max_inflight,
        )
    if args.split == "stage2_wave2_25m":
        dump_split(
            base_url,
            args.target_file,
            "/mnt/nvme/kimi31/corpus/kimi31_stage2_wave2_nv.pt",
            "/mnt/nvme/kimi31/teacher_shards_stage2_w2",
            "stage2_wave2_25m",
            args.idx_stride,
            args.router_stride,
            args.attn_res_stride,
            args.max_inflight,
            target_long=2600,
            target_short=918,
        )
    if args.split in ("stage2_w2", "stage2_wave2", "stage2_w2_plus_s3", "stage2_both"):
        dump_split(
            base_url,
            args.target_file,
            "/mnt/nvme/kimi31/corpus/kimi31_stage2_wave2_nv.pt",
            "/mnt/nvme/kimi31/teacher_shards_stage2_w2",
            "stage2_wave2_nv",
            args.idx_stride,
            args.router_stride,
            args.attn_res_stride,
            args.max_inflight,
        )
    if args.split in ("stage3_1500", "stage2_w2_plus_s3"):
        # Exact 1,500 disjoint sequences from Wave 3_nv: 1,109 x 8K + 391 x 4K = 10,686,464 tok (~40.8 steps @ 262K)
        dump_split(
            base_url,
            args.target_file,
            "/mnt/nvme/kimi31/corpus/kimi31_stage2_wave3_nv.pt",
            "/mnt/nvme/kimi31/teacher_shards_stage3",
            "stage3_1500_nv",
            args.idx_stride,
            args.router_stride,
            args.attn_res_stride,
            args.max_inflight,
            target_long=1109,
            target_short=391,
        )
    if args.split in ("stage2_w3", "stage2_wave3", "stage2_both"):
        dump_split(
            base_url,
            args.target_file,
            "/mnt/nvme/kimi31/corpus/kimi31_stage2_wave3_nv.pt",
            "/mnt/nvme/kimi31/teacher_shards_stage2_w3",
            "stage2_wave3_nv",
            args.idx_stride,
            args.router_stride,
            args.attn_res_stride,
            args.max_inflight,
        )


if __name__ == "__main__":
    main()
