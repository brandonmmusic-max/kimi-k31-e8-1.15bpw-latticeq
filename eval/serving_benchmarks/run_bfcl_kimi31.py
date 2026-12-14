#!/usr/bin/env python3
"""Run unmodified `bfcl-eval` CLI with one OpenAI-compatible FC entry for Kimi-K3.1-Pro on Flare."""

from bfcl_eval.constants import model_config as mc
from bfcl_eval.model_handler.api_inference.openai_completion import OpenAICompletionsHandler

mc.MODEL_CONFIG_MAPPING["Kimi-K3.1-Pro-E8-1.15bpw-FC"] = mc.ModelConfig(
    model_name="Kimi-K3.1-Pro",
    display_name="Kimi-K3.1-Pro E8 1.15bpw on Flare (FC)",
    url="https://huggingface.co/brandonmusic/Kimi-K3.1-Pro-E8-1.15bpw",
    org="Moonshot AI / brandonmusic",
    license="kimi-k3.1-pro",
    model_handler=OpenAICompletionsHandler,
    input_price=None,
    output_price=None,
    is_fc_model=True,
    underscore_to_dot=True,
)

from bfcl_eval.__main__ import cli

cli()
