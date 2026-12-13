"""Shared fixtures.

The Hugging Face fixtures talk to the real Hub but only ever fetch
metadata files (config.json, the safetensors index, README.md, custom
modeling code).  Tests skip if the Hub is unreachable.
"""

from __future__ import annotations

import pytest

from backend.errors import IngestionError
from backend.ingestor import HFBundle, fetch_hf_metadata

HF_MODELS = {
    "qwen": "Qwen/Qwen3-30B-A3B",
    "mixtral": "mistralai/Mixtral-8x7B-v0.1",
    "deepseek": "deepseek-ai/DeepSeek-V3",
}


@pytest.fixture(scope="session")
def hf_bundles() -> dict[str, HFBundle]:
    bundles: dict[str, HFBundle] = {}
    for key, model_id in HF_MODELS.items():
        try:
            bundles[key] = fetch_hf_metadata(model_id)
        except IngestionError as exc:
            pytest.skip(f"Hugging Face is unreachable: {exc}")
    return bundles


@pytest.fixture
def tiny_config() -> dict:
    """A 2-layer toy model whose parameter counts can be checked by hand."""

    config = {
        "model_type": "llama",
        "hidden_size": 8,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "intermediate_size": 16,
        "vocab_size": 100,
        "max_position_embeddings": 64,
        "torch_dtype": "bfloat16",
        "tie_word_embeddings": False,
        "rms_norm_eps": 1e-6,
        "hidden_act": "silu",
    }
    return config
