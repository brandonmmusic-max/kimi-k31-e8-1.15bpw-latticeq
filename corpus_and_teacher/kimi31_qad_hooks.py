import concurrent.futures
import json
import os
import time
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.distributed as dist
import torch.nn.functional as F

TARGET_ENV = "KIMI31_LOGIT_DUMP_TARGET"
DEFAULT_TARGET = "/mnt/nvme/kimi31/logs/TARGET.json"
CHUNK_TOKENS = 2048

# 16 canonical Kimi-K3.1 AttnRes depth-routing sites (stride=8 -> ~1.8 GB for Wave 2 / 50.12M tok):
#   - 7 block-commit boundaries L in {12, 24, 36, 48, 60, 72, 84}: pre-commit attn_res + post-commit mlp_res (14 sites)
#   - L92 mlp_res (1 site) + terminal output_attn_res (1 site) = 16 sites total
# Tuple: (site_idx, layer_idx [93=output_attn_res], kind [0=attn, 1=mlp, 2=output], expected_valid_r)
ATTN_RES_SITES: Tuple[Tuple[int, int, int, int], ...] = (
    (0,  12, 0, 2), (1,  12, 1, 3),
    (2,  24, 0, 3), (3,  24, 1, 4),
    (4,  36, 0, 4), (5,  36, 1, 5),
    (6,  48, 0, 5), (7,  48, 1, 6),
    (8,  60, 0, 6), (9,  60, 1, 7),
    (10, 72, 0, 7), (11, 72, 1, 8),
    (12, 84, 0, 8), (13, 84, 1, 9),
    (14, 92, 1, 9), (15, 93, 2, 9),
)
ATTN_RES_MAX_R = 9

_ACTIVE_QAD: Optional[Dict[str, Any]] = None
_WRITER_POOL: Optional[concurrent.futures.ThreadPoolExecutor] = None


def _get_writer_pool() -> concurrent.futures.ThreadPoolExecutor:
    global _WRITER_POOL
    if _WRITER_POOL is None:
        max_workers = int(os.environ.get("KIMI31_DUMP_WRITERS", "4"))
        _WRITER_POOL = concurrent.futures.ThreadPoolExecutor(
            max_workers=max_workers, thread_name_prefix="kimi31-qad-writer"
        )
    return _WRITER_POOL


def _read_target() -> Optional[Dict[str, Any]]:
    path = os.environ.get(TARGET_ENV, DEFAULT_TARGET)
    if not path or not os.path.exists(path):
        return None
    try:
        with open(path, "r") as f:
            return json.load(f)
    except Exception:
        return None


def tag_attn_res_sites(model: Any) -> int:
    """Attach `_kimi31_ar_site` integer IDs onto the 16 canonical AttnRes score_proj modules once."""
    if model is None:
        return 0
    if getattr(model, "_kimi31_ar_tagged", False):
        return 16
    layers = getattr(model, "layers", None)
    if layers is None or len(layers) < 93:
        return 0
    tagged = 0
    for site_idx, layer_idx, kind, _ in ATTN_RES_SITES:
        if kind == 0:
            proj = getattr(layers[layer_idx], "self_attention_res_proj", None)
        elif kind == 1:
            proj = getattr(layers[layer_idx], "mlp_res_proj", None)
        else:
            proj = getattr(model, "output_attn_res_proj", None)
        if proj is not None:
            proj._kimi31_ar_site = site_idx
            tagged += 1
    if tagged == len(ATTN_RES_SITES):
        model._kimi31_ar_tagged = True
    return tagged


def begin_qad_forward(
    input_ids: torch.Tensor,
    positions: torch.Tensor,
    forward_batch: Any,
    model: Any = None,
) -> None:
    global _ACTIVE_QAD
    _ACTIVE_QAD = None
    if model is not None:
        tag_attn_res_sites(model)
    if not forward_batch.forward_mode.is_extend():
        return
    spec = _read_target()
    if spec is None or spec.get("mode") != "qad_sparse":
        return
    seq_len = int(positions.shape[0])
    if seq_len != int(spec["expected_len"]):
        return
    if int(positions[0].item()) != 0:
        return

    from sglang.srt.distributed.parallel_state import get_parallel

    tp_group = get_parallel().tp_group
    tp_rank = tp_group.rank_in_group
    _ACTIVE_QAD = {
        "spec": spec,
        "tp_rank": tp_rank,
        "seq_len": seq_len,
        "idx_stride": int(spec.get("idx_stride", 4)),
        "router_stride": int(spec.get("router_stride", 8)),
        "attn_res_stride": int(spec.get("attn_res_stride", 8)),
        "capture_attn_res": bool(spec.get("capture_attn_res", True)),
        "vocab_topk": int(spec.get("vocab_topk", 128)),
        "idx_topk": int(spec.get("idx_topk", 32)),
        "router_topk": int(spec.get("router_topk", 24)),
        "indexers": {},
        "routers": {},
        "attn_res": {},
        "t0": time.time(),
    }


def record_attn_res(
    site_idx: int,
    prefix: torch.Tensor,
    block_residual: torch.Tensor,
    nvb: int,
    score_proj: Any,
    score_norm: Any,
    rows: Optional[slice] = None,
) -> None:
    """Capture exact FP32 AttnRes depth-routing softmax distribution at one of the 16 canonical sites."""
    state = _ACTIVE_QAD
    if state is None or not state["capture_attn_res"] or nvb <= 0:
        return
    seq_len = state["seq_len"]
    stride = state["attn_res_stride"]
    t_loc = int(prefix.shape[0])
    is_sharded = rows is not None

    if not is_sharded:
        if state["tp_rank"] != 0 or t_loc != seq_len:
            return
        local_idx = slice(0, seq_len, stride)
    else:
        row_start = int(rows.start or 0)
        row_stop = int(rows.stop)
        if (row_stop - row_start) != t_loc:
            return
        first_off = (-row_start) % stride
        local_idx = slice(first_off, t_loc, stride)

    b_sub = block_residual[local_idx, :nvb, :].detach().float()   # [n_loc, nvb, H]
    p_sub = prefix[local_idx].detach().float().unsqueeze(1)       # [n_loc, 1, H]
    cat_rows = torch.cat([b_sub, p_sub], dim=1)                   # [n_loc, R, H], R = nvb + 1
    cw = score_norm.weight.detach().float() * score_proj.weight.detach().squeeze().float()
    eps = float(getattr(score_norm, "variance_epsilon", getattr(score_norm, "eps", 1e-5)))
    rstd = torch.rsqrt(cat_rows.square().mean(dim=-1) + eps)      # [n_loc, R]
    scores = (cat_rows * cw).sum(dim=-1) * rstd                   # [n_loc, R]
    probs = torch.softmax(scores, dim=-1).to(torch.float16)       # [n_loc, R]

    r_val = nvb + 1
    padded = torch.zeros((probs.shape[0], ATTN_RES_MAX_R), dtype=torch.float16, device=prefix.device)
    padded[:, :r_val] = probs
    state["attn_res"][int(site_idx)] = (padded if is_sharded else padded.cpu(), r_val, is_sharded)


def record_router(
    layer_idx: int,
    router_logits: torch.Tensor,
    correction_bias: Optional[torch.Tensor] = None,
) -> None:
    state = _ACTIVE_QAD
    if state is None or state["tp_rank"] != 0:
        return
    if router_logits.shape[0] != state["seq_len"]:
        return
    stride = state["router_stride"]
    k = state["router_topk"]
    r = router_logits[::stride].detach().to(torch.float32)
    scores = torch.sigmoid(r)
    if correction_bias is not None:
        scores = scores + correction_bias.detach().to(device=scores.device, dtype=torch.float32)
    topv, topi = torch.topk(scores, k=k, dim=-1)
    centered = (topv - topv[:, :1]).to(torch.float16)
    state["routers"][int(layer_idx)] = (
        topi.to(torch.int16).cpu(),
        centered.cpu(),
    )


def record_indexer(
    layer_id: int,
    indexer_mod: Any,
    x: Any,
    query: torch.Tensor,
    key: torch.Tensor,
    weights_raw: Optional[torch.Tensor] = None,
) -> None:
    state = _ACTIVE_QAD
    if state is None or state["tp_rank"] != 0:
        return
    seq_len = state["seq_len"]
    if query.shape[0] != seq_len or key.shape[0] != seq_len:
        return
    stride = state["idx_stride"]
    k_top = state["idx_topk"]

    if weights_raw is not None:
        head_gate = weights_raw.detach().to(torch.float32) * (
            indexer_mod.n_heads ** -0.5
        ) * indexer_mod.softmax_scale
    else:
        if isinstance(x, tuple):
            x_in = x[2] if len(x) >= 3 else x[0]
        else:
            x_in = x
        w_out = indexer_mod.weights_proj(x_in.to(torch.bfloat16))[0]
        head_gate = w_out.detach().to(torch.float32) * (
            indexer_mod.n_heads ** -0.5
        ) * indexer_mod.softmax_scale

    q_pos = torch.arange(0, seq_len, stride, device=query.device, dtype=torch.long)
    n_q = int(q_pos.shape[0])
    q_sub = query[q_pos].detach().to(torch.float32)
    k_all = key.detach().to(torch.float32)
    w_sub = head_gate[q_pos]

    top_ids_out = torch.empty((n_q, k_top), dtype=torch.int16, device="cpu")
    top_probs_out = torch.empty((n_q, k_top), dtype=torch.float16, device="cpu")

    q_chunk = 256
    key_idx = torch.arange(seq_len, device=query.device, dtype=torch.long).unsqueeze(0)
    for c0 in range(0, n_q, q_chunk):
        c1 = min(c0 + q_chunk, n_q)
        qc = q_sub[c0:c1]
        wc = w_sub[c0:c1]
        dots = torch.einsum("chd,td->cht", qc, k_all)
        scores = torch.einsum("ch,cht->ct", wc, F.relu(dots))
        causal = key_idx > q_pos[c0:c1].unsqueeze(1)
        scores.masked_fill_(causal, float("-inf"))
        probs = torch.softmax(scores, dim=-1)
        kv, ki = torch.topk(probs, k=k_top, dim=-1)
        valid_len = (q_pos[c0:c1] + 1).unsqueeze(1)
        rank_idx = torch.arange(k_top, device=query.device).unsqueeze(0)
        invalid = rank_idx >= valid_len
        kv = kv.masked_fill(invalid, 0.0)
        ki = ki.masked_fill(invalid, -1)
        top_ids_out[c0:c1].copy_(ki.to(torch.int16))
        top_probs_out[c0:c1].copy_(kv.to(torch.float16))
        del dots, scores, probs, kv, ki

    state["indexers"][int(layer_id)] = (top_ids_out, top_probs_out)


def _save_qad_worker(
    out_path: str,
    done_path: str,
    payload: Dict[str, Any],
    meta: Dict[str, Any],
) -> None:
    try:
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        os.makedirs(os.path.dirname(done_path), exist_ok=True)
        tmp_pt = out_path + ".tmp"
        torch.save(payload, tmp_pt)
        os.replace(tmp_pt, out_path)
        meta["bytes"] = os.path.getsize(out_path)
        tmp_done = done_path + ".tmp"
        with open(tmp_done, "w") as f:
            json.dump(meta, f)
        os.replace(tmp_done, done_path)
    except Exception as e:
        err_rec = {"error": repr(e), **meta}
        try:
            with open(done_path + ".tmp", "w") as f:
                json.dump(err_rec, f)
            os.replace(done_path + ".tmp", done_path)
        except Exception:
            pass


def finish_qad_forward(
    input_ids: torch.Tensor,
    hidden_states: torch.Tensor,
    lm_head: Any,
    forward_batch: Any = None,
    logit_scale: float = 1.0,
) -> bool:
    global _ACTIVE_QAD
    state = _ACTIVE_QAD
    _ACTIVE_QAD = None
    if state is None:
        return False

    from sglang.srt.distributed.parallel_state import get_parallel

    tp_group = get_parallel().tp_group
    tp_size = tp_group.world_size
    tp_rank = tp_group.rank_in_group
    pg = tp_group.device_group
    dst_global = tp_group.ranks[0]

    spec = state["spec"]
    target_path = os.environ.get(TARGET_ENV, DEFAULT_TARGET)
    if tp_rank == 0:
        try:
            os.unlink(target_path)
        except FileNotFoundError:
            pass

    ar_dict = state["attn_res"]
    sharded_sites = sorted(s for s, (_, _, sh) in ar_dict.items() if sh)
    ar_gathered_cpu: Dict[int, torch.Tensor] = {}
    if sharded_sites:
        attn_tp_group = get_parallel().attn_tp_group
        attn_tp_size = attn_tp_group.world_size
        attn_tp_rank = attn_tp_group.rank_in_group
        attn_pg = attn_tp_group.device_group
        attn_dst = attn_tp_group.ranks[0]
        local_stack = torch.stack([ar_dict[s][0] for s in sharded_sites], dim=0).contiguous()
        if attn_tp_size > 1:
            glist = [torch.empty_like(local_stack) for _ in range(attn_tp_size)] if attn_tp_rank == 0 else None
            dist.gather(local_stack, gather_list=glist, dst=attn_dst, group=attn_pg)
            if attn_tp_rank == 0:
                full_stack = torch.cat(glist, dim=1).cpu()
                for idx_i, s in enumerate(sharded_sites):
                    ar_gathered_cpu[s] = full_stack[idx_i]
                del glist, full_stack
        else:
            full_stack = local_stack.cpu()
            for idx_i, s in enumerate(sharded_sites):
                ar_gathered_cpu[s] = full_stack[idx_i]
        del local_stack

    seq_len = state["seq_len"]
    n_pred = seq_len - 1
    k_vocab = state["vocab_topk"]
    v_local = int(lm_head.weight.shape[0])
    org_vocab = int(getattr(lm_head, "org_vocab_size", v_local * tp_size))
    v_offset = tp_rank * v_local

    w_fp32 = lm_head.weight.detach().to(torch.float32)

    if tp_rank == 0:
        topk_ids_cpu = torch.empty((n_pred, k_vocab), dtype=torch.int32)
        topk_probs_cpu = torch.empty((n_pred, k_vocab), dtype=torch.float16)
        tail_mass_cpu = torch.empty((n_pred,), dtype=torch.float16)
        teacher_lse_cpu = torch.empty((n_pred,), dtype=torch.float32)
    else:
        topk_ids_cpu = topk_probs_cpu = tail_mass_cpu = teacher_lse_cpu = None

    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        for s0 in range(0, n_pred, CHUNK_TOKENS):
            s1 = min(s0 + CHUNK_TOKENS, n_pred)
            h_fp32 = hidden_states[s0:s1].detach().to(torch.float32)
            loc = F.linear(h_fp32, w_fp32)
            if logit_scale is not None and logit_scale != 1.0:
                loc.mul_(logit_scale)
            if v_offset + v_local > org_vocab:
                valid_cols = max(0, org_vocab - v_offset)
                if valid_cols < v_local:
                    loc[:, valid_cols:] = float("-inf")

            lse_loc = torch.logsumexp(loc, dim=-1)
            topv_loc, topi_loc = torch.topk(loc, k=k_vocab, dim=-1)
            topi_loc = topi_loc.to(torch.int32) + v_offset

            if tp_size > 1:
                lse_list = [torch.empty_like(lse_loc) for _ in range(tp_size)] if tp_rank == 0 else None
                topv_list = [torch.empty_like(topv_loc) for _ in range(tp_size)] if tp_rank == 0 else None
                topi_list = [torch.empty_like(topi_loc) for _ in range(tp_size)] if tp_rank == 0 else None
                dist.gather(lse_loc, gather_list=lse_list, dst=dst_global, group=pg)
                dist.gather(topv_loc, gather_list=topv_list, dst=dst_global, group=pg)
                dist.gather(topi_loc, gather_list=topi_list, dst=dst_global, group=pg)
                if tp_rank == 0:
                    lse_full = torch.logsumexp(torch.stack(lse_list, dim=-1), dim=-1)
                    all_v = torch.cat(topv_list, dim=-1)
                    all_i = torch.cat(topi_list, dim=-1)
                    gv, gidx = torch.topk(all_v, k=k_vocab, dim=-1)
                    gi = all_i.gather(-1, gidx)
                    gp = (gv - lse_full.unsqueeze(-1)).exp()
                    tail = (1.0 - gp.sum(dim=-1)).clamp(min=0.0)
                    topk_ids_cpu[s0:s1].copy_(gi)
                    topk_probs_cpu[s0:s1].copy_(gp.to(torch.float16))
                    tail_mass_cpu[s0:s1].copy_(tail.to(torch.float16))
                    teacher_lse_cpu[s0:s1].copy_(lse_full)
                    del lse_list, topv_list, topi_list, lse_full, all_v, all_i, gv, gidx, gi, gp, tail
            else:
                gp = (topv_loc - lse_loc.unsqueeze(-1)).exp()
                tail = (1.0 - gp.sum(dim=-1)).clamp(min=0.0)
                topk_ids_cpu[s0:s1].copy_(topi_loc)
                topk_probs_cpu[s0:s1].copy_(gp.to(torch.float16))
                tail_mass_cpu[s0:s1].copy_(tail.to(torch.float16))
                teacher_lse_cpu[s0:s1].copy_(lse_loc)
            del h_fp32, loc, lse_loc, topv_loc, topi_loc
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32
        del w_fp32

    if tp_rank != 0:
        return True

    _ids = input_ids if input_ids is not None else forward_batch.input_ids
    input_ids_i32 = _ids.detach().to(device="cpu", dtype=torch.int32).contiguous()
    top1_next_acc = float(
        (topk_ids_cpu[:, 0].to(torch.long) == input_ids_i32[1:].to(torch.long))
        .float()
        .mean()
        .item()
    )

    idx_layers = sorted(state["indexers"].keys())
    rtr_layers = sorted(state["routers"].keys())

    payload: Dict[str, Any] = {
        "input_ids": input_ids_i32,
        "topk_ids": topk_ids_cpu,
        "topk_probs": topk_probs_cpu,
        "tail_mass": tail_mass_cpu,
        "teacher_lse": teacher_lse_cpu,
        "idx_layer_ids": torch.tensor(idx_layers, dtype=torch.int32),
        "idx_topk_ids": torch.stack([state["indexers"][l][0] for l in idx_layers], dim=0),
        "idx_topk_probs": torch.stack([state["indexers"][l][1] for l in idx_layers], dim=0),
        "idx_stride": state["idx_stride"],
        "router_layer_ids": torch.tensor(rtr_layers, dtype=torch.int32),
        "router_topk_ids": torch.stack([state["routers"][l][0] for l in rtr_layers], dim=0),
        "router_topk_biased_scores": torch.stack([state["routers"][l][1] for l in rtr_layers], dim=0),
        "router_stride": state["router_stride"],
        "domain": spec.get("domain", "unknown"),
        "domain_group": spec.get("domain_group", "unknown"),
    }

    ar_sites = sorted(ar_dict.keys())
    if state["capture_attn_res"] and ar_sites:
        ar_tensors = []
        ar_valid_r = []
        for s in ar_sites:
            t_val, r_val, is_sh = ar_dict[s]
            ar_tensors.append(ar_gathered_cpu[s] if is_sh else t_val)
            ar_valid_r.append(r_val)
        payload["attn_res_routing_probs"] = torch.stack(ar_tensors, dim=0)
        payload["attn_res_site_layers"] = torch.tensor([ATTN_RES_SITES[s][1] for s in ar_sites], dtype=torch.int32)
        payload["attn_res_site_kinds"] = torch.tensor([ATTN_RES_SITES[s][2] for s in ar_sites], dtype=torch.int8)
        payload["attn_res_site_valid_r"] = torch.tensor(ar_valid_r, dtype=torch.int8)
        payload["attn_res_stride"] = state["attn_res_stride"]

    meta = {
        "seq_id": spec.get("seq_id"),
        "seq_len": seq_len,
        "n_idx_layers": len(idx_layers),
        "n_router_layers": len(rtr_layers),
        "n_attn_res_sites": len(ar_sites),
        "n_attn_res_sharded": len(sharded_sites),
        "top1_next_acc": round(top1_next_acc, 6),
        "mean_tail_mass": round(float(tail_mass_cpu.float().mean().item()), 6),
        "capture_s": round(time.time() - state["t0"], 3),
    }
    _get_writer_pool().submit(
        _save_qad_worker,
        spec["out_path"],
        spec["done_path"],
        payload,
        meta,
    )
    return True
