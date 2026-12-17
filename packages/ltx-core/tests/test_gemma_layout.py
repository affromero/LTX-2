"""Check the two attention widths against Transformers' native buffers."""

import torch
from transformers import AutoModelForImageTextToText, Gemma4UnifiedConfig

from ltx_core.text_encoders.gemma.encoders.encoder_configurator import (
    LTXGemmaTextEncoder,
    _populate_language_model_buffers,
)


def test_layout_rotary_buffers_match_native_layer_types() -> None:
    """Restore Gemma 4 frequencies without downloading model weights."""
    config = Gemma4UnifiedConfig()
    with torch.device("meta"):
        model = AutoModelForImageTextToText.from_config(config)
    text = model.model.language_model
    native = type(text.rotary_emb)(config.text_config)
    _populate_language_model_buffers(LTXGemmaTextEncoder(model=model))
    for kind in ("sliding_attention", "full_attention"):
        key = f"{kind}_inv_freq"
        torch.testing.assert_close(getattr(text.rotary_emb, key), getattr(native, key))
