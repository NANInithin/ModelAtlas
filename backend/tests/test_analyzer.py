"""Deterministic math: parameter counts, layer grouping, KV cache, shapes."""

from __future__ import annotations

import pytest

from backend.analyzer import (
    analyze,
    attention_param_breakdown,
    ffn_param_breakdown,
    format_layer_ranges,
    format_params,
    kv_cache_bytes_per_token,
)
from backend.analyzer import Arch
from backend.errors import UnsupportedModelError

CANONICAL_KEYS = [
    "input", "attn_norm", "q_proj", "k_proj", "v_proj", "rope", "attn_scores", "o_proj",
    "residual_1", "ffn_norm", "router", "experts", "ffn_out", "residual_2",
]


def approx(value: int, expected: float, tolerance: float = 0.005) -> bool:
    return abs(value - expected) <= tolerance * expected


# ---------------------------------------------------------------------------
# hand-checkable toy configs
# ---------------------------------------------------------------------------


def test_dense_counts_match_hand_math(tiny_config):
    spec = analyze(tiny_config, model_name="tiny")
    m = spec.metrics
    # attention: q 8*8 + k 8*4 + v 8*4 + o 8*8 = 192; SwiGLU: 3*8*16 = 384; norms: 16
    assert attention_param_breakdown(Arch.from_config(tiny_config))["total"] == 192
    assert ffn_param_breakdown(Arch.from_config(tiny_config), False)["total"] == 384
    assert m.total_params == 2 * (192 + 384 + 16) + 800 + 800 + 8
    assert m.active_params == m.total_params
    assert m.kv_cache_bytes_per_token == 32  # 2 (K and V) * 2 layers * 2 kv heads * 2 dims * 2 bytes
    assert m.params_source == "config_formula"
    assert [g.id for g in spec.layer_groups] == ["embedding", "layers_0_1", "lm_head"]
    assert spec.layer_groups[1].block_type == "dense_transformer"
    assert spec.layer_groups[1].attention.type.startswith("GQA")


def test_tied_embeddings_counted_once(tiny_config):
    tied = dict(tiny_config, tie_word_embeddings=True)
    assert analyze(tied).metrics.total_params == analyze(tiny_config).metrics.total_params - 800


def test_moe_active_params(tiny_config):
    moe = dict(
        tiny_config,
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=16,
        decoder_sparse_step=1,
    )
    spec = analyze(moe)
    m = spec.metrics
    # per layer: 192 attn + (4*384 routed + 32 router) + 16 norms = 1776
    assert m.total_params == 2 * 1776 + 1608
    # active per layer: 192 + (2*384 + 32) + 16 = 1008
    assert m.active_params == 2 * 1008 + 1608
    group = spec.layer_groups[1]
    assert group.block_type == "moe_transformer"
    assert (group.ffn.num_experts, group.ffn.active_experts) == (4, 2)
    assert [s.key for s in group.tensor_flow] == CANONICAL_KEYS


def test_first_k_dense_splits_groups(tiny_config):
    cfg = dict(
        tiny_config,
        num_hidden_layers=4,
        n_routed_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=16,
        first_k_dense_replace=1,
    )
    spec = analyze(cfg)
    assert [(g.id, g.layer_indices, g.block_type) for g in spec.layer_groups[1:-1]] == [
        ("layer_0", [0], "dense_transformer"),
        ("layers_1_3", [1, 2, 3], "moe_transformer"),
    ]
    assert spec.metrics.dense_layers == 1 and spec.metrics.moe_layers == 3


def test_sliding_window_pattern_groups_non_contiguous_layers(tiny_config):
    cfg = dict(tiny_config, num_hidden_layers=6, sliding_window=4, sliding_window_pattern=3)
    spec = analyze(cfg)
    sliding, full = spec.layer_groups[1], spec.layer_groups[2]
    assert sliding.layer_indices == [0, 1, 3, 4]
    assert full.layer_indices == [2, 5]
    assert sliding.block_type == "sparse_attention"
    assert sliding.attention.pattern == "sliding_window"
    assert sliding.attention.window_size == 4
    assert full.attention.pattern == "causal"
    assert format_layer_ranges(sliding.layer_indices) == "0-1, 3-4"


def test_mla_counts_and_latent_kv_cache(tiny_config):
    cfg = dict(
        tiny_config,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        kv_lora_rank=4,
        q_lora_rank=3,
        qk_nope_head_dim=2,
        qk_rope_head_dim=1,
        v_head_dim=2,
    )
    arch = Arch.from_config(cfg)
    # q: 8*3 + 3 + 3*2*3 = 45; kv: 8*5 + 4 + 4*2*4 = 76; o: 2*2*8 = 32
    assert attention_param_breakdown(arch)["total"] == 153
    assert kv_cache_bytes_per_token(arch)[0] == 10  # (4 + 1) * 2 bytes, K and V share the latent
    spec = analyze(cfg)
    keys = [s.key for s in spec.layer_groups[1].tensor_flow]
    assert keys[:6] == ["input", "attn_norm", "q_down", "q_up", "kv_down", "kv_up"]
    assert spec.layer_groups[1].attention.type.startswith("MLA")


def test_index_bytes_are_authoritative_when_they_agree(tiny_config):
    index = {"metadata": {"total_size": 2792 * 2}, "weight_map": {"lm_head.weight": "model.safetensors"}}
    spec = analyze(tiny_config, index)
    assert spec.metrics.params_source == "safetensors_index"
    assert spec.metrics.total_params == 2792


def test_index_mismatch_falls_back_to_formula_with_warning(tiny_config):
    index = {"metadata": {"total_size": 10_000_000}, "weight_map": {}}
    spec = analyze(tiny_config, index)
    assert spec.metrics.params_source == "config_formula"
    assert spec.metrics.total_params == 2792
    assert any("safetensors index" in w for w in spec.warnings)


def test_unsupported_config_is_rejected():
    with pytest.raises(UnsupportedModelError):
        analyze({"model_type": "mystery", "vocab_size": 10})


def test_formatting_helpers():
    assert format_params(30_532_122_624) == "30.53B"
    assert format_params(66_000_000_000) == "66B"
    assert format_params(2_740_000_000_000) == "2.74T"
    assert format_layer_ranges([0, 1, 2, 5]) == "0-2, 5"


# ---------------------------------------------------------------------------
# weight matrices (exact shapes for the 3D view)
# ---------------------------------------------------------------------------


def _stored(weights) -> int:
    return sum(w.params * w.count for w in weights if w.stored)


def _read(weights) -> int:
    return sum(w.params * w.active_count for w in weights if w.stored)


def _by_key(group):
    return {w.key: w for w in group.weights}


def test_dense_block_weights_match_the_parameter_count(tiny_config):
    group = analyze(tiny_config).layer_groups[1]
    assert [w.key for w in group.weights] == [
        "attn_norm", "q_proj", "k_proj", "v_proj", "o_proj", "ffn_norm", "gate_proj", "up_proj", "down_proj",
    ]
    by = _by_key(group)
    assert (by["q_proj"].rows, by["q_proj"].cols) == (8, 8)  # [hidden, heads x head_dim]
    assert (by["k_proj"].rows, by["k_proj"].cols) == (8, 4)
    assert (by["down_proj"].rows, by["down_proj"].cols) == (16, 8)
    assert by["attn_norm"].role == "norm" and by["attn_norm"].bytes == 16  # 8 params x 2 bytes
    assert _stored(group.weights) == 592 == group.param_count // group.repeat
    assert _read(group.weights) == 592


def test_moe_weights_count_every_expert_but_read_only_the_top_k(tiny_config):
    cfg = dict(tiny_config, num_experts=4, num_experts_per_tok=2, moe_intermediate_size=16, decoder_sparse_step=1)
    group = analyze(cfg).layer_groups[1]
    by = _by_key(group)
    assert (by["router"].rows, by["router"].cols) == (8, 4)
    expert = by["expert_gate_proj"]
    assert (expert.rows, expert.cols, expert.count, expert.active_count) == (8, 16, 4, 2)
    assert expert.bytes == 4 * 128 * 2 and expert.active_bytes == 2 * 128 * 2
    assert _stored(group.weights) == 1776 == group.param_count // group.repeat
    assert _read(group.weights) == 1008 == group.active_param_count // group.repeat


def test_mla_and_tied_head_weights(tiny_config):
    cfg = dict(
        tiny_config,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        kv_lora_rank=4,
        q_lora_rank=3,
        qk_nope_head_dim=2,
        qk_rope_head_dim=1,
        v_head_dim=2,
    )
    spec = analyze(cfg)
    group = spec.layer_groups[1]
    by = _by_key(group)
    assert (by["kv_down"].rows, by["kv_down"].cols) == (8, 5)  # latent + rope dims: what is cached
    assert (by["kv_up"].rows, by["kv_up"].cols) == (4, 8)  # 2 heads x (2 nope + 2 value dims)
    assert (by["o_proj"].rows, by["o_proj"].cols) == (4, 8)
    assert _stored(group.weights) == group.param_count == 553
    tied = analyze(dict(tiny_config, tie_word_embeddings=True))
    head = _by_key(tied.layer_groups[-1])
    assert head["lm_head"].stored is False and head["lm_head"].bytes == 0
    assert head["lm_head"].params == 800
    assert _stored(tied.layer_groups[-1].weights) == tied.layer_groups[-1].param_count == 8


def test_vision_weights_match_the_generic_vit_formula(tiny_config):
    cfg = dict(
        tiny_config,
        vision_config={
            "hidden_size": 64,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "intermediate_size": 128,
            "image_size": 56,
            "patch_size": 14,
        },
    )
    vision = next(g for g in analyze(cfg).layer_groups if g.block_type == "vision_encoder")
    by = _by_key(vision)
    assert (by["vision_q_proj"].rows, by["vision_q_proj"].cols, by["vision_q_proj"].count) == (64, 64, 2)
    assert (by["patch_embed"].rows, by["patch_embed"].cols) == (14 * 14 * 3, 64)
    assert _stored(vision.weights) == vision.param_count == 104448


# ---------------------------------------------------------------------------
# real public MoE models (metadata only, no weights)
# ---------------------------------------------------------------------------


def test_qwen3_30b_a3b_matches_published_numbers(hf_bundles):
    spec = analyze(hf_bundles["qwen"].config, hf_bundles["qwen"].index, model_name="Qwen/Qwen3-30B-A3B")
    m = spec.metrics
    assert approx(m.total_params, 30.5e9)
    assert approx(m.active_params, 3.3e9, 0.03)
    assert (m.num_layers, m.hidden_size, m.vocab_size, m.context_length) == (48, 2048, 151936, 40960)
    assert m.kv_cache_bytes_per_token == 2 * 48 * 4 * 128 * 2
    assert m.params_source == "safetensors_index"
    moe = spec.layer_groups[1]
    assert moe.layer_indices == list(range(48))
    assert (moe.ffn.num_experts, moe.ffn.active_experts, moe.ffn.intermediate_size) == (128, 8, 768)
    assert moe.attention.num_heads == 32 and moe.attention.num_kv_heads == 4 and moe.attention.head_dim == 128


def test_mixtral_8x7b_matches_published_numbers(hf_bundles):
    spec = analyze(hf_bundles["mixtral"].config, hf_bundles["mixtral"].index, model_name="mistralai/Mixtral-8x7B-v0.1")
    m = spec.metrics
    assert approx(m.total_params, 46.7e9)
    assert approx(m.active_params, 12.9e9)
    assert m.num_layers == 32
    assert m.kv_cache_bytes_per_token == 2 * 32 * 8 * 128 * 2
    assert (spec.layer_groups[1].ffn.num_experts, spec.layer_groups[1].ffn.active_experts) == (8, 2)


def test_deepseek_v3_matches_published_numbers(hf_bundles):
    bundle = hf_bundles["deepseek"]
    spec = analyze(bundle.config, bundle.index, model_name="deepseek-ai/DeepSeek-V3")
    m = spec.metrics
    assert approx(m.total_params, 671e9)
    assert approx(m.active_params, 37e9, 0.02)
    assert m.num_layers == 61
    assert m.kv_cache_bytes_per_token == 61 * (512 + 64) * 2
    dense, moe = spec.layer_groups[1], spec.layer_groups[2]
    assert dense.layer_indices == [0, 1, 2] and dense.block_type == "dense_transformer"
    assert moe.layer_indices == list(range(3, 61)) and moe.block_type == "moe_transformer"
    assert (moe.ffn.num_experts, moe.ffn.active_experts, moe.ffn.shared_experts) == (256, 8, 1)
    assert any("multi-token-prediction" in w for w in spec.warnings)
