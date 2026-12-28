"""Toy-scale forward pass: shapes, determinism, hand-built circuits, labels."""

from __future__ import annotations

import math

import numpy as np
import pytest

from backend.analyzer import TRANSFORMER_BLOCKS, Arch, analyze
from backend.schemas import PaperArchConfig
from backend.toy import TOY_TOKENS, build_bundle, toy_dims


def _tensor(trace, key: str) -> np.ndarray:
    item = next(t for t in trace.tensors if t.key == key)
    return np.array(item.values).reshape(item.shape)


def _matrix(trace, key: str) -> np.ndarray:
    item = next(m for m in trace.matrices if m.key == key)
    return np.array(item.values).reshape(item.shape)


def _keys(trace) -> set[str]:
    return {t.key for t in trace.tensors}


@pytest.fixture
def qwen_like() -> dict:
    """GQA + QK-Norm + MoE with the proportions of Qwen3-30B-A3B."""

    return {
        "model_type": "qwen3",
        "hidden_size": 2048,
        "num_hidden_layers": 2,
        "num_attention_heads": 32,
        "num_key_value_heads": 4,
        "head_dim": 128,
        "intermediate_size": 6144,
        "moe_intermediate_size": 768,
        "num_experts": 128,
        "num_experts_per_tok": 8,
        "vocab_size": 151936,
        "max_position_embeddings": 40960,
        "torch_dtype": "bfloat16",
        "tie_word_embeddings": False,
        "rms_norm_eps": 1e-6,
        "hidden_act": "silu",
        "rope_theta": 1_000_000.0,
        "use_qk_norm": True,
    }


@pytest.fixture
def mixtral_like() -> dict:
    """GQA without QK-Norm, two KV heads at toy scale."""

    return {
        "model_type": "mixtral",
        "hidden_size": 4096,
        "num_hidden_layers": 2,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "intermediate_size": 14336,
        "moe_intermediate_size": 14336,
        "num_experts": 8,
        "num_experts_per_tok": 2,
        "vocab_size": 32000,
        "max_position_embeddings": 32768,
        "torch_dtype": "bfloat16",
        "tie_word_embeddings": False,
        "rms_norm_eps": 1e-5,
        "hidden_act": "silu",
        "rope_theta": 1_000_000.0,
    }


# ---------------------------------------------------------------------------
# scale
# ---------------------------------------------------------------------------


def test_toy_dims_keep_the_ratios_and_cap_the_sizes(qwen_like):
    dims = toy_dims(Arch.from_config(qwen_like))
    assert dims.hidden_size == 32
    assert (dims.num_heads, dims.num_kv_heads, dims.head_dim) == (8, 1, 4)  # 32:4 heads -> 8:1
    assert (dims.num_experts, dims.active_experts) == (16, 2)  # top-8 of 128 -> top-2 of 16
    assert dims.expert_intermediate_size == round(768 * 32 / 2048)
    assert dims.intermediate_size == 96  # 6144 scaled by 1/64


def test_a_small_model_runs_at_its_real_size(tiny_config):
    dims = toy_dims(Arch.from_config(tiny_config))
    assert (dims.hidden_size, dims.num_heads, dims.num_kv_heads, dims.head_dim) == (8, 4, 2, 2)
    assert dims.intermediate_size == 16


def test_the_router_never_narrows_to_one_expert_when_the_model_uses_more(qwen_like, mixtral_like):
    qwen = build_bundle(Arch.from_config(qwen_like), "qwen").traces[0]
    assert (qwen.toy.num_experts, qwen.toy.active_experts) == (16, 2)
    assert "16 of 128 experts (top-2 instead of top-8)" in qwen.scale_note
    # A pool that is not capped keeps the model's own routing.
    mixtral = build_bundle(Arch.from_config(mixtral_like), "mixtral").traces[0]
    assert (mixtral.toy.num_experts, mixtral.toy.active_experts) == (8, 2)
    assert "experts" not in mixtral.scale_note


def test_the_trace_says_it_is_toy_scale(qwen_like):
    trace = build_bundle(Arch.from_config(qwen_like), "qwen").traces[0]
    assert "hidden 32 instead of 2,048" in trace.scale_note
    assert "random and seeded" in trace.scale_note
    assert trace.real.hidden_size == 2048 and trace.toy.hidden_size == 32
    assert trace.tokens == TOY_TOKENS


# ---------------------------------------------------------------------------
# the numbers are real math
# ---------------------------------------------------------------------------


def test_attention_is_causal_and_every_row_sums_to_one(qwen_like):
    trace = build_bundle(Arch.from_config(qwen_like), "qwen").traces[0]
    weights = _tensor(trace, "attn_weights")
    mask = _tensor(trace, "attn_mask").astype(bool)
    assert weights.shape == (8, TOY_TOKENS, TOY_TOKENS)
    assert np.allclose(weights.sum(axis=-1), 1.0, atol=5e-3)
    for head in range(weights.shape[0]):
        assert np.all(np.triu(weights[head], k=1) == 0)
    assert np.all(weights[:, ~mask] == 0)


def test_logits_are_the_dot_product_of_the_exported_q_and_k(qwen_like):
    trace = build_bundle(Arch.from_config(qwen_like), "qwen").traces[0]
    q = _tensor(trace, "rope_q")
    k = _tensor(trace, "rope_k")
    heads, kv_heads = trace.toy.num_heads, trace.toy.num_kv_heads
    k_rep = np.repeat(k, heads // kv_heads, axis=1)
    expected = np.einsum("shd,thd->hst", q, k_rep) / math.sqrt(trace.toy.head_dim)
    logits = _tensor(trace, "attn_logits")
    allowed = np.repeat(_tensor(trace, "attn_mask").astype(bool)[None], heads, axis=0)
    assert np.allclose(logits[allowed], expected[allowed], atol=1e-2)
    shifted = np.exp(logits - logits.max(axis=-1, keepdims=True))
    assert np.allclose(_tensor(trace, "attn_weights"), shifted / shifted.sum(axis=-1, keepdims=True), atol=5e-3)


def test_projections_are_the_exported_matrix_times_the_exported_input(qwen_like):
    trace = build_bundle(Arch.from_config(qwen_like), "qwen").traces[0]
    x = _tensor(trace, "attn_norm")
    assert np.allclose(_tensor(trace, "q_proj"), x @ _matrix(trace, "q_proj"), atol=1e-2)
    assert np.allclose(_tensor(trace, "v_proj"), x @ _matrix(trace, "v_proj"), atol=1e-2)
    # QK-Norm is a separate step, so the raw projection is still what x·W_q gives.
    assert {"q_norm", "k_norm"} <= _keys(trace)
    # The residual stream really is the input plus each sub-layer's output.
    assert np.allclose(_tensor(trace, "residual_1"), _tensor(trace, "input") + _tensor(trace, "o_proj"), atol=5e-3)
    assert np.allclose(_tensor(trace, "residual_2"), _tensor(trace, "residual_1") + _tensor(trace, "ffn_out"), atol=5e-3)


def test_router_keeps_the_top_k_experts_with_weights_that_sum_to_one(qwen_like):
    trace = build_bundle(Arch.from_config(qwen_like), "qwen").traces[0]
    logits = _tensor(trace, "router")
    assert logits.shape == (TOY_TOKENS, 16)
    for token in range(TOY_TOKENS):
        assert len(trace.topk[token]) == trace.toy.active_experts
        assert [int(i) for i in np.argsort(-logits[token])[: len(trace.topk[token])]] == trace.topk[token]
        assert abs(sum(trace.topk_weights[token]) - 1.0) < 1e-2
    assert _matrix(trace, "expert_gate_proj").shape == (16, 32, 12)
    assert {"router", "router_probs", "experts"} <= _keys(trace)


def test_nothing_is_nan_or_infinite(qwen_like):
    trace = build_bundle(Arch.from_config(qwen_like), "qwen").traces[0]
    for item in trace.tensors + trace.matrices:
        assert np.isfinite(np.array(item.values)).all(), item.key


def test_the_same_model_always_gives_the_same_trace(qwen_like):
    first = build_bundle(Arch.from_config(qwen_like), "Qwen/Qwen3-30B-A3B")
    second = build_bundle(Arch.from_config(qwen_like), "Qwen/Qwen3-30B-A3B")
    other = build_bundle(Arch.from_config(qwen_like), "someone-else/model")
    assert first.model_dump() == second.model_dump()
    assert first.model_dump() != other.model_dump()


def test_every_transformer_group_gets_a_trace(qwen_like):
    cfg = dict(qwen_like, num_hidden_layers=4, first_k_dense_replace=1)
    spec = analyze(cfg)
    bundle = build_bundle(Arch.from_config(cfg), "mixed")
    assert [t.group_id for t in bundle.traces] == [
        g.id for g in spec.layer_groups if g.block_type in TRANSFORMER_BLOCKS
    ]
    dense, moe = bundle.traces
    assert dense.ffn_type == "dense" and moe.ffn_type == "moe"
    assert {"ffn_in", "ffn_act"} <= _keys(dense)
    assert {m.key for m in dense.matrices} >= {"gate_proj", "up_proj", "down_proj"}
    assert "router" not in _keys(dense)


# ---------------------------------------------------------------------------
# hand-built circuits
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("fixture", ["qwen_like", "mixtral_like"])
def test_hand_built_heads_do_what_their_labels_say(request, fixture):
    cfg = request.getfixturevalue(fixture)
    trace = build_bundle(Arch.from_config(cfg), fixture).traces[0]
    weights = _tensor(trace, "attn_weights")
    assert trace.heads[0].planted and "Previous-token" in trace.heads[0].label
    assert trace.heads[1].planted and "Sink" in trace.heads[1].label
    assert not any(head.planted for head in trace.heads[2:])
    for token in range(1, trace.tokens):
        assert weights[0, token].argmax() == token - 1
    assert (weights[1].argmax(axis=-1) == 0).all()
    assert "Hand-built" in trace.planted_note


def test_the_sliding_window_bounds_the_sink(qwen_like):
    cfg = dict(qwen_like, num_hidden_layers=6, sliding_window=1024, sliding_window_pattern=3)
    bundle = build_bundle(Arch.from_config(cfg), "windowed")
    sliding = next(t for t in bundle.traces if t.attention_kind == "sliding")
    mask = _tensor(sliding, "attn_mask")
    for token in range(sliding.tokens):
        assert int(mask[token].sum()) == min(token, 2) + 1  # window scaled to 3 tokens
    weights = _tensor(sliding, "attn_weights")
    assert (weights[1].argmax(axis=-1)[:3] == 0).all()
    assert "sliding window" in sliding.planted_note


def test_sparse_attention_only_builds_the_sink_head():
    paper = PaperArchConfig(
        model_name="sparse-model",
        hidden_size=7168,
        num_layers=2,
        num_attention_heads=128,
        num_kv_heads=1,
        head_dim=256,
        expert_intermediate_size=5120,
        num_experts=384,
        active_experts=4,
        activation="SwiGLU",
        attention_pattern="sparse",
        rope="RoPE",
    )
    trace = build_bundle(Arch.from_paper(paper), "sparse-model").traces[0]
    mask = _tensor(trace, "attn_mask")
    assert trace.attention_kind == "sparse"
    assert mask[0].tolist() == [1, 1, 0, 0, 0, 0, 0, 0]  # own block and the first block
    row = mask[6]
    assert row[0] == row[1] == 1 and row[6] == row[7] == 1
    assert sum(row[2 * b] for b in range(1, 3)) == 1  # exactly one earlier block
    assert trace.heads[0].planted is False and trace.heads[1].planted is True
    weights = _tensor(trace, "attn_weights")
    assert (weights[1].argmax(axis=-1) == 0).all()


def test_mla_runs_the_latent_kv_path_without_planted_heads(qwen_like):
    cfg = dict(
        qwen_like,
        num_attention_heads=128,
        num_key_value_heads=128,
        kv_lora_rank=512,
        q_lora_rank=1536,
        qk_nope_head_dim=128,
        qk_rope_head_dim=64,
        v_head_dim=128,
        use_qk_norm=False,
    )
    trace = build_bundle(Arch.from_config(cfg), "mla").traces[0]
    assert {"q_down", "q_up", "kv_down", "kv_up", "rope_q", "rope_k"} <= _keys(trace)
    latent = _tensor(trace, "kv_down")
    assert latent.shape == (TOY_TOKENS, trace.toy.kv_lora_rank + trace.toy.qk_rope_head_dim)
    # W_kvb reads the normed latent, which is exported so the product can be checked.
    normed = _tensor(trace, "kv_latent")
    assert normed.shape == (TOY_TOKENS, trace.toy.kv_lora_rank)
    assert np.allclose(_tensor(trace, "kv_up"), normed @ _matrix(trace, "kv_up"), atol=1e-2)
    assert _tensor(trace, "rope_k").shape == (TOY_TOKENS, trace.toy.num_heads, trace.toy.head_dim)
    assert not any(head.planted for head in trace.heads)
    assert trace.planted_note == ""
