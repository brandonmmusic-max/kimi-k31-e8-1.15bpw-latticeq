import sys

KIMI_PATH = "/sgl-workspace/sglang/python/sglang/srt/models/kimi_k3.py"
IDX_PATH = "/sgl-workspace/sglang/python/sglang/srt/layers/attention/dsa/dsa_indexer.py"
ATTN_RES_PATH = "/sgl-workspace/sglang/python/sglang/srt/layers/attn_residual.py"


def patch_once(path: str, marker: str, old: str, new: str, label: str) -> None:
    txt = open(path, "r").read()
    if marker in txt:
        print(f"[hooks] Already installed: {label}")
        return
    c = txt.count(old)
    if c != 1:
        raise RuntimeError(f"[hooks] Expected 1 match for {label} in {path}, found {c}")
    txt = txt.replace(old, new, 1)
    with open(path, "w") as f:
        f.write(txt)
    print(f"[hooks] Installed: {label}")


patch_once(
    KIMI_PATH,
    "KIMI31_ALL_HOOKS_CAUSALLM",
    """        embeds = input_embeds if input_embeds is not None else inputs_embeds
        if is_cp_active(forward_batch):""",
    """        # KIMI31_ALL_HOOKS_CAUSALLM
        import sys as _sys
        if "/mnt/nvme/kimi31/code" not in _sys.path:
            _sys.path.insert(0, "/mnt/nvme/kimi31/code")
        import kimi31_qad_hooks as _k31_qad
        _k31_qad.begin_qad_forward(input_ids, positions, forward_batch, model=self.model)
        embeds = input_embeds if input_embeds is not None else inputs_embeds
        if is_cp_active(forward_batch):""",
    "KimiK3LinearForCausalLM.begin",
)

patch_once(
    KIMI_PATH,
    "KIMI31_ALL_HOOKS_END",
    """            return self.logits_processor(
                input_ids,
                hidden_states,
                self.lm_head,
                forward_batch,
                aux_hidden_states,
            )""",
    """            # KIMI31_ALL_HOOKS_END
            import sys as _sys
            if "/mnt/nvme/kimi31/code" not in _sys.path:
                _sys.path.insert(0, "/mnt/nvme/kimi31/code")
            import kimi31_logit_hook as _k31_hook
            import kimi31_qad_hooks as _k31_qad
            _k31_scale = getattr(self.config, "logit_scale", 1.0) or 1.0
            _k31_qad_done = _k31_qad.finish_qad_forward(
                input_ids, hidden_states, self.lm_head, forward_batch=forward_batch, logit_scale=_k31_scale
            )
            _k31_pending = None
            if not _k31_qad_done:
                _k31_pending = _k31_hook.capture_full_logits(
                    input_ids,
                    positions,
                    hidden_states,
                    self.lm_head,
                    forward_batch,
                    logit_scale=_k31_scale,
                )
            _k31_out = self.logits_processor(
                input_ids,
                hidden_states,
                self.lm_head,
                forward_batch,
                aux_hidden_states,
            )
            _k31_hook.finalize_full_logits(_k31_pending, _k31_out)
            return _k31_out""",
    "KimiK3LinearForCausalLM.end",
)

patch_once(
    KIMI_PATH,
    "KIMI31_ALL_HOOKS_ROUTER_1",
    """    def _forward_routed(self, hidden_states, router_logits, routed_input, latent):
        if self._route_quant_fuse_eligible:""",
    """    def _forward_routed(self, hidden_states, router_logits, routed_input, latent):
        # KIMI31_ALL_HOOKS_ROUTER_1
        import kimi31_qad_hooks as _k31_qad
        if _k31_qad._ACTIVE_QAD is not None:
            _cb = getattr(getattr(self.topk, "topk_config", None), "correction_bias", None)
            _k31_qad.record_router(self.layer_idx, router_logits, _cb)
        if self._route_quant_fuse_eligible:""",
    "KimiK3MoE._forward_routed",
)

patch_once(
    KIMI_PATH,
    "KIMI31_ALL_HOOKS_ROUTER_2",
    """    def _forward_routed_deferred(self, hidden_states, router_logits, routed_input):
        \"\"\"Routed experts with the in-op finalize skipped: returns the""",
    """    def _forward_routed_deferred(self, hidden_states, router_logits, routed_input):
        # KIMI31_ALL_HOOKS_ROUTER_2
        import kimi31_qad_hooks as _k31_qad
        if _k31_qad._ACTIVE_QAD is not None:
            _cb = getattr(getattr(self.topk, "topk_config", None), "correction_bias", None)
            _k31_qad.record_router(self.layer_idx, router_logits, _cb)
        \"\"\"Routed experts with the in-op finalize skipped: returns the""",
    "KimiK3MoE._forward_routed_deferred",
)

patch_once(
    IDX_PATH,
    "KIMI31_ALL_HOOKS_INDEXER",
    """            query, key, weights_raw = self._get_q_k_bf16(
                q_lora,
                x,
                positions,
                enable_dual_stream,
                forward_batch=forward_batch,
            )""",
    """            query, key, weights_raw = self._get_q_k_bf16(
                q_lora,
                x,
                positions,
                enable_dual_stream,
                forward_batch=forward_batch,
            )
            # KIMI31_ALL_HOOKS_INDEXER
            import sys as _sys
            if "/mnt/nvme/kimi31/code" in _sys.path:
                import kimi31_qad_hooks as _k31_qad
                if _k31_qad._ACTIVE_QAD is not None:
                    _k31_qad.record_indexer(layer_id, self, x, query, key, weights_raw)""",
    "Indexer.forward_cuda",
)

patch_once(
    ATTN_RES_PATH,
    "KIMI31_ALL_HOOKS_ATTN_RES_FWD",
    """        if fused_write:
            self._count_write(rows)  # row nvb written in-kernel
        elif write:
            self.write(prefix, rows)
        return normed, prefix""",
    """        if fused_write:
            self._count_write(rows)  # row nvb written in-kernel
        elif write:
            self.write(prefix, rows)
        # KIMI31_ALL_HOOKS_ATTN_RES_FWD
        _k31_site = getattr(score_proj, "_kimi31_ar_site", None)
        if _k31_site is not None:
            import sys as _sys
            if "/mnt/nvme/kimi31/code" in _sys.path:
                import kimi31_qad_hooks as _k31_qad
                if _k31_qad._ACTIVE_QAD is not None:
                    _k31_qad.record_attn_res(_k31_site, prefix, block_residual, nvb, score_proj, score_norm, rows)
        return normed, prefix""",
    "AttnResidual.forward",
)

patch_once(
    ATTN_RES_PATH,
    "KIMI31_ALL_HOOKS_ATTN_RES_SP_AG",
    """        if normed is None:
            return None
        if write:
            self._count_write(rows)
        return normed, prefix""",
    """        if normed is None:
            return None
        if write:
            self._count_write(rows)
        # KIMI31_ALL_HOOKS_ATTN_RES_SP_AG
        _k31_site = getattr(score_proj, "_kimi31_ar_site", None)
        if _k31_site is not None:
            import sys as _sys
            if "/mnt/nvme/kimi31/code" in _sys.path:
                import kimi31_qad_hooks as _k31_qad
                if _k31_qad._ACTIVE_QAD is not None:
                    _k31_qad.record_attn_res(_k31_site, prefix, bank, nvb, score_proj, score_norm, rows)
        return normed, prefix""",
    "AttnResidual.forward_sp_all_gather",
)

patch_once(
    ATTN_RES_PATH,
    "KIMI31_ALL_HOOKS_ATTN_RES_SP_RS",
    """        return k3_sp_collective.reduce_scatter_attn_res(
            hidden_states,
            residual,
            bank,
            cw,
            out_norm.weight,
            nvb,
            score_norm.variance_epsilon,
        )""",
    """        # KIMI31_ALL_HOOKS_ATTN_RES_SP_RS
        _k31_res = k3_sp_collective.reduce_scatter_attn_res(
            hidden_states,
            residual,
            bank,
            cw,
            out_norm.weight,
            nvb,
            score_norm.variance_epsilon,
        )
        if _k31_res is not None:
            _k31_site = getattr(score_proj, "_kimi31_ar_site", None)
            if _k31_site is not None:
                import sys as _sys
                if "/mnt/nvme/kimi31/code" in _sys.path:
                    import kimi31_qad_hooks as _k31_qad
                    if _k31_qad._ACTIVE_QAD is not None:
                        _k31_qad.record_attn_res(_k31_site, _k31_res[1], bank, nvb, score_proj, score_norm, rows)
        return _k31_res""",
    "AttnResidual.forward_sp_reduce_scatter",
)

print("[hooks] All 8 hooks installed successfully (incl. 16-site AttnRes depth-routing).")
