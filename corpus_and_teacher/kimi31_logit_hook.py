"""Companion sealed-FP32 logit capture hook interface for KimiK3LinearForCausalLM.end.

No-op when qad_sparse capture is active (finish_qad_forward returns True) or when no sealed_fp32 TARGET.json is armed.
"""
from typing import Any, Optional


def capture_full_logits(
    input_ids: Any,
    positions: Any,
    hidden_states: Any,
    lm_head: Any,
    forward_batch: Any,
    logit_scale: float = 1.0,
) -> Optional[Any]:
    return None


def finalize_full_logits(pending: Optional[Any], logits_out: Any) -> None:
    return None
