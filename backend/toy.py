"""Toy-scale forward pass of one transformer block, for the 3D inspector.

The 3D view needs numbers to animate: attention weights, router choices,
activation values.  Real weights are never downloaded, so this module runs
the same block topology on a scaled-down twin of the model, with seeded
random weights, and returns every intermediate tensor.  Everything is
computed here in Python; the frontend only draws it.

What is preserved: the attention kind (causal / sliding window / sparse /
linear), the GQA head ratio, QK-Norm, RoPE, the norm type, the activation,
the gated or non-gated FFN shape, MoE top-k routing with shared experts and
the MLA latent KV path.

What is scaled down: hidden size (<= 32), heads (<= 8), experts (<= 16) and
FFN width (<= 128), each keeping its ratio to the real model.  A model
whose hidden size is already <= 32 runs at its real size.  The router keeps
the real top-k ratio, with a floor of two experts when the model routes to
more than one, so the weighted sum of experts stays visible.

Two attention heads are hand-built ("planted") so the picture shows a
recognisable circuit instead of noise: a previous-token head and an
attention-sink head on token 0.  Every trace says so in its head labels.
"""

from __future__ import annotations

import hashlib
import math
from typing import Callable, Optional

import numpy as np

from .analyzer import Arch, activation_label, rope_label, stack_signatures
from .schemas import ToyBundle, ToyDims, ToyHead, ToyMatrix, ToyTensor, ToyTrace

#: Bump when the toy math changes, so cached traces are not mixed with new ones.
TOY_VERSION = "2"
TOY_TOKENS = 8
MAX_HIDDEN = 32
MAX_HEADS = 8
MAX_EXPERTS = 16
MAX_INTERMEDIATE = 128
MIN_INTERMEDIATE = 8
#: Window used when the real sliding window is wider than the toy sequence.
TOY_WINDOW = 3
#: Logit written where the mask forbids a query/key pair.
MASK_VALUE = -1.0e4
EPS = 1e-6
#: Strength of the hand-built circuits, relative to the random weights.
PREVIOUS_STRENGTH = 1.2
SINK_STRENGTH = 1.0
#: Size of the directions the hand-built circuits read (in residual units).
SHARED_DIRECTION = 6.0
SINK_DIRECTION = 8.0


def seed_for(name: str) -> int:
    """Stable 32-bit seed for a model name."""

    return int.from_bytes(hashlib.sha256(name.encode("utf-8")).digest()[:4], "big")


def _divisor_at_most(value: int, limit: int) -> int:
    for candidate in range(min(value, limit), 0, -1):
        if value % candidate == 0:
            return candidate
    return 1


def _scaled(value: int, ratio: float) -> int:
    return max(MIN_INTERMEDIATE, min(MAX_INTERMEDIATE, round(value * ratio)))


def real_dims(a: Arch) -> ToyDims:
    """The model's own dimensions, in the same shape as the toy ones."""

    return ToyDims(
        hidden_size=a.D,
        num_heads=a.H,
        num_kv_heads=a.Hkv,
        head_dim=a.qk_nope + a.qk_rope if a.mla else a.dh,
        intermediate_size=a.I,
        expert_intermediate_size=a.I_moe if a.n_experts else 0,
        shared_intermediate_size=a.I_shared if a.n_shared else 0,
        num_experts=a.n_experts,
        active_experts=min(a.k_active, a.n_experts) if a.n_experts else 0,
        shared_experts=a.n_shared,
        q_lora_rank=a.q_lora_rank if a.mla else 0,
        kv_lora_rank=a.kv_lora_rank if a.mla else 0,
        qk_nope_head_dim=a.qk_nope if a.mla else 0,
        qk_rope_head_dim=a.qk_rope if a.mla else 0,
        v_head_dim=a.v_head_dim if a.mla else 0,
    )


def toy_dims(a: Arch) -> ToyDims:
    """Dimensions of the toy twin: capped, but keeping the real ratios."""

    d = min(a.D, MAX_HIDDEN)
    heads = _divisor_at_most(d, min(a.H, MAX_HEADS))
    kv_target = max(1, round(heads * a.Hkv / a.H)) if a.H else 1
    kv = _divisor_at_most(heads, min(kv_target, heads))
    dh = d // heads
    ratio = d / a.D
    experts = min(a.n_experts, MAX_EXPERTS)
    k = 0
    if experts:
        # Keep the real top-k ratio, with a floor of two experts whenever the
        # model routes to more than one: a single expert would hide the
        # weighted sum that MoE is about.  The scale note says when it differs.
        scaled = round(a.k_active * experts / a.n_experts)
        k = min(experts, max(1, min(a.k_active, max(scaled, 2 if a.k_active > 1 else 1))))
    shared = min(a.n_shared, 2) if experts else 0
    return ToyDims(
        hidden_size=d,
        num_heads=heads,
        num_kv_heads=kv,
        head_dim=dh,
        intermediate_size=_scaled(a.I, ratio),
        expert_intermediate_size=_scaled(a.I_moe, ratio) if experts else 0,
        shared_intermediate_size=_scaled(a.I_shared, ratio) if shared else 0,
        num_experts=experts,
        active_experts=k,
        shared_experts=shared,
        q_lora_rank=d // 2 if a.mla else 0,
        kv_lora_rank=d // 2 if a.mla else 0,
        qk_nope_head_dim=dh // 2 if a.mla else 0,
        qk_rope_head_dim=dh - dh // 2 if a.mla else 0,
        v_head_dim=dh if a.mla else 0,
    )


# ---------------------------------------------------------------------------
# primitives
# ---------------------------------------------------------------------------


def _softmax(x: np.ndarray) -> np.ndarray:
    shifted = x - np.max(x, axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=-1, keepdims=True)


def _activation(name: str) -> Callable[[np.ndarray], np.ndarray]:
    key = (name or "").lower()
    if key in {"silu", "swish", "swiglu"}:
        return lambda x: x / (1.0 + np.exp(-x))
    if key.startswith("gelu"):
        # tanh approximation: numpy has no erf.
        return lambda x: 0.5 * x * (1.0 + np.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * x**3)))
    if key == "relu":
        return lambda x: np.maximum(x, 0.0)
    if key == "tanh":
        return np.tanh
    if key == "sigmoid":
        return lambda x: 1.0 / (1.0 + np.exp(-x))
    if key == "leaky_relu":
        return lambda x: np.where(x > 0, x, 0.01 * x)
    return lambda x: x


def _norm(x: np.ndarray, kind: str, gamma: np.ndarray) -> np.ndarray:
    """RMSNorm or LayerNorm (without a bias) over the last axis."""

    if kind.lower().startswith("rms"):
        return x / np.sqrt(np.mean(x**2, axis=-1, keepdims=True) + EPS) * gamma
    mean = x.mean(axis=-1, keepdims=True)
    var = x.var(axis=-1, keepdims=True)
    return (x - mean) / np.sqrt(var + EPS) * gamma


def _rope(x: np.ndarray, theta: float) -> np.ndarray:
    """Rotary embedding on interleaved pairs (2i, 2i+1) of the last axis.

    x is [tokens, heads, dims]; pair i rotates by position * theta^(-2i/dims).
    """

    tokens, heads, dims = x.shape
    half = dims // 2
    inv_freq = 1.0 / (theta ** (2.0 * np.arange(half) / dims))
    angle = np.arange(tokens)[:, None] * inv_freq[None, :]
    cos = np.cos(angle)[:, None, :]
    sin = np.sin(angle)[:, None, :]
    out = x.copy()
    even = x[:, :, 0:dims:2]
    odd = x[:, :, 1:dims:2]
    out[:, :, 0:dims:2] = even * cos - odd * sin
    out[:, :, 1:dims:2] = even * sin + odd * cos
    return out


def _mask(kind: str, tokens: int, window: int, rng: np.random.Generator) -> np.ndarray:
    """Allowed query -> key pairs [tokens, tokens] for a decoder block."""

    idx = np.arange(tokens)
    causal = idx[None, :] <= idx[:, None]
    if kind == "sliding":
        width = window if 0 < window < tokens else TOY_WINDOW
        return causal & (idx[None, :] >= idx[:, None] - width + 1)
    if kind == "sparse":
        # Same illustrative block rule as the 2D inspector: 2-token blocks,
        # each query block sees its own block, the first block and one
        # earlier block.
        block = 2
        allowed = np.zeros((tokens, tokens), dtype=bool)
        for i in range(tokens):
            own = i // block
            picked = 1 + int(rng.integers(0, own - 1)) if own >= 2 else -1
            for j in range(tokens):
                if j // block in (own, 0, picked):
                    allowed[i, j] = True
        return allowed
    return causal


def _linear_attention(q: np.ndarray, k: np.ndarray, v: np.ndarray) -> np.ndarray:
    """S_t = S_{t-1} + phi(k_t) v_t^T,  o_t = phi(q_t) S_t / (phi(q_t) z_t)."""

    phi = lambda t: np.log1p(np.exp(t))  # noqa: E731
    tokens, heads, dims = q.shape
    state = np.zeros((heads, dims, dims))
    z = np.zeros((heads, dims))
    out = np.zeros((tokens, heads, dims))
    for t in range(tokens):
        kt = phi(k[t])
        state += kt[:, :, None] * v[t][:, None, :]
        z += kt
        qt = phi(q[t])
        out[t] = np.einsum("hd,hde->he", qt, state) / (np.einsum("hd,hd->h", qt, z)[:, None] + EPS)
    return out


def _plant_previous_token(
    wq: np.ndarray,
    wk: np.ndarray,
    direction: np.ndarray,
    *,
    head: int,
    kv_head: int,
    dh: int,
) -> None:
    """Make a head attend to the token one position back.

    The first rotary pair of q is the same direction as k, rotated by one
    position: after RoPE, q_i . k_j peaks at j = i - 1.  The query reads
    nothing else, so the head is a clean circuit rather than a bias.
    """

    wq[:, head * dh : (head + 1) * dh] = 0.0
    wq[:, head * dh : head * dh + 2] = PREVIOUS_STRENGTH * np.outer(direction, [math.cos(1.0), -math.sin(1.0)])
    wk[:, kv_head * dh : kv_head * dh + 2] = PREVIOUS_STRENGTH * np.outer(direction, [1.0, 0.0])


def _plant_sink(
    wq: np.ndarray,
    wk: np.ndarray,
    shared_dir: np.ndarray,
    sink_dir: np.ndarray,
    *,
    head: int,
    kv_head: int,
    dh: int,
) -> None:
    """Make a head park its attention on token 0.

    Every query reads the direction all tokens share, every key reads the
    direction only token 0 carries, and the second rotary pair turns about
    a hundred times slower than the first, so distance barely matters.
    The query reads nothing else.
    """

    wq[:, head * dh : (head + 1) * dh] = 0.0
    wq[:, head * dh + 2 : head * dh + 4] = SINK_STRENGTH * np.outer(shared_dir, [1.0, 0.0])
    wk[:, kv_head * dh + 2 : kv_head * dh + 4] = SINK_STRENGTH * np.outer(sink_dir, [1.0, 0.0])


def _tensor(key: str, label: str, array: np.ndarray) -> ToyTensor:
    return ToyTensor(
        key=key,
        label=label,
        shape=list(array.shape),
        values=[round(float(v), 3) for v in array.reshape(-1)],
    )


def _matrix(key: str, label: str, array: np.ndarray) -> ToyMatrix:
    return ToyMatrix(
        key=key,
        label=label,
        shape=list(array.shape),
        values=[round(float(v), 3) for v in array.reshape(-1)],
    )


def _scale_note(a: Arch, real: ToyDims, toy: ToyDims, kind: str, planted: int) -> str:
    if (toy.hidden_size, toy.num_heads, toy.num_experts) == (real.hidden_size, real.num_heads, real.num_experts):
        note = f"Toy block at the model's real size (hidden {real.hidden_size}), with random seeded weights"
    else:
        parts: list[str] = []
        if toy.hidden_size != real.hidden_size:
            parts.append(f"hidden {toy.hidden_size} instead of {real.hidden_size:,}")
        if toy.num_heads != real.num_heads:
            parts.append(f"{toy.num_heads} of {real.num_heads} heads")
        if toy.num_experts and toy.num_experts != real.num_experts:
            routing = f"top-{toy.active_experts}"
            if toy.active_experts != real.active_experts:
                routing += f" instead of top-{real.active_experts}"
            parts.append(f"{toy.num_experts} of {real.num_experts} experts ({routing})")
        if kind == "sliding" and (a.sliding_window <= 0 or a.sliding_window >= TOY_TOKENS):
            parts.append(f"window scaled to {TOY_WINDOW} tokens")
        note = "Toy scale: " + ", ".join(parts) + ". Weights are random and seeded"
    if planted == 2:
        return note + "; two heads are hand-built."
    if planted == 1:
        return note + "; one head is hand-built."
    return note + "."


def _planted_note(
    planted_previous: bool,
    planted_sink: bool,
    kv_heads: int,
    heads: int,
    kind: str,
    window: int,
) -> str:
    """What was hand-built, and what that means for the other heads."""

    built: list[str] = []
    if planted_previous:
        built.append("head 0 to attend to the previous token")
    if planted_sink:
        built.append("head 1 to park on token 0")
    if not built:
        return ""
    note = "Hand-built: " + " and ".join(built) + ". "
    if kv_heads == 1:
        note += "The other heads have random query weights and read the same hand-built KV head."
    elif heads // kv_heads > 2:
        note += (
            f"Heads 1-{heads // kv_heads - 1} have random query weights and read the same hand-built KV head; "
            "the remaining heads are fully random."
        )
    else:
        note += "The remaining heads are fully random."
    if planted_sink and kind == "sliding":
        note += f" Token 0 leaves the sliding window, so the sink head only holds for the first {window} queries."
    return note


# ---------------------------------------------------------------------------
# one block
# ---------------------------------------------------------------------------


def run_block(
    a: Arch,
    *,
    group_id: str,
    kind: str,
    is_moe: bool,
    seed: int,
    tokens: int = TOY_TOKENS,
) -> ToyTrace:
    """Run one transformer block at toy scale and return every stage."""

    dims = toy_dims(a)
    real = real_dims(a)
    rng = np.random.default_rng(seed)
    d, heads, kv_heads, dh = dims.hidden_size, dims.num_heads, dims.num_kv_heads, dims.head_dim
    S = tokens
    norm_name = a.norm_type
    act = _activation(a.act)
    use_rope = rope_label(a) is not None
    theta = a.rope_theta or 10_000.0

    def normal(fan_in: int, *shape: int) -> np.ndarray:
        return rng.normal(0.0, 1.0 / math.sqrt(fan_in), shape)

    # Synthetic residual stream: stands in for the previous layer's output.
    x = rng.normal(0.0, 1.0, (S, d))
    # Hand-built circuits need a query head and a KV head of their own, two
    # rotary pairs, and a mask that lets the previous token be seen.
    can_plant = not a.mla and heads >= 2 and dh >= 4
    window = a.sliding_window if 0 < a.sliding_window < S else TOY_WINDOW
    plant_previous = can_plant and use_rope and kind in {"full", "sliding"} and (kind != "sliding" or window >= 2)
    plant_sink = can_plant and kind != "linear"
    shared_dir = rng.normal(0.0, 1.0, d)
    shared_dir /= np.linalg.norm(shared_dir)
    sink_dir = rng.normal(0.0, 1.0, d)
    sink_dir /= np.linalg.norm(sink_dir)
    if plant_previous or plant_sink:
        x += SHARED_DIRECTION * shared_dir  # every token carries it: lets a head read a constant
        x[0] += SINK_DIRECTION * sink_dir  # only token 0 carries it: the attention sink

    tensors: list[ToyTensor] = [_tensor("input", "Residual stream in", x)]
    matrices: list[ToyMatrix] = []
    head_info: list[ToyHead] = []

    # --- attention -------------------------------------------------------
    xn = _norm(x, norm_name, 1.0 + rng.normal(0.0, 0.05, d))
    tensors.append(_tensor("attn_norm", f"{norm_name} out", xn))

    if a.mla:
        nope, rope_dims, vdim = dims.qk_nope_head_dim, dims.qk_rope_head_dim, dims.v_head_dim
        qk = nope + rope_dims
        q_lora, kv_lora = dims.q_lora_rank, dims.kv_lora_rank
        if q_lora:
            w_qa = normal(d, d, q_lora)
            q_lat = _norm(xn @ w_qa, norm_name, 1.0 + rng.normal(0.0, 0.05, q_lora))
            w_qb = normal(q_lora, q_lora, heads * qk)
            q = (q_lat @ w_qb).reshape(S, heads, qk)
            matrices += [_matrix("q_down", "W_qa", w_qa), _matrix("q_up", "W_qb", w_qb)]
            tensors.append(_tensor("q_down", "q latent = x·W_qa", q_lat))
        else:
            w_q = normal(d, d, heads * qk)
            q = (xn @ w_q).reshape(S, heads, qk)
            matrices.append(_matrix("q_up", "W_q", w_q))
        tensors.append(_tensor("q_up", "q = latent·W_qb" if q_lora else "q = x·W_q", q.reshape(S, heads * qk)))

        w_kva = normal(d, d, kv_lora + rope_dims)
        kv_lat = xn @ w_kva
        latent = _norm(kv_lat[:, :kv_lora], norm_name, 1.0 + rng.normal(0.0, 0.05, kv_lora))
        k_rope = kv_lat[:, kv_lora:]
        w_kvb = normal(kv_lora, kv_lora, heads * (nope + vdim))
        kv = latent @ w_kvb
        k_nope = kv[:, : heads * nope].reshape(S, heads, nope)
        v = kv[:, heads * nope :].reshape(S, heads, vdim)
        q_rope = q[:, :, nope:]
        qr = np.concatenate([q[:, :, :nope], _rope(q_rope, theta) if use_rope else q_rope], axis=-1)
        k_rope_rot = _rope(k_rope[:, None, :], theta) if use_rope else k_rope[:, None, :]
        kr = np.concatenate([k_nope, np.repeat(k_rope_rot, heads, axis=1)], axis=-1)
        k_rep, v_rep = kr, v
        out_dim = heads * vdim
        matrices += [_matrix("kv_down", "W_kva", w_kva), _matrix("kv_up", "W_kvb", w_kvb)]
        tensors += [
            _tensor("kv_down", "latent KV = x·W_kva (cached)", kv_lat),
            _tensor("kv_latent", "latent KV after the norm (not cached)", latent),
            _tensor("kv_up", "K, V = latent·W_kvb (not cached)", kv),
            _tensor("rope_q", "q after RoPE", qr),
            _tensor("rope_k", "k after RoPE", kr),
        ]
        for h in range(heads):
            head_info.append(ToyHead(index=h, label="Random head"))
    else:
        w_q = normal(d, d, heads * dh)
        w_k = normal(d, d, kv_heads * dh)
        w_v = normal(d, d, kv_heads * dh)
        if plant_previous:
            _plant_previous_token(w_q, w_k, shared_dir, head=0, kv_head=0, dh=dh)
        if plant_sink:
            _plant_sink(w_q, w_k, shared_dir, sink_dir, head=1, kv_head=0, dh=dh)
        q = (xn @ w_q).reshape(S, heads, dh)
        k = (xn @ w_k).reshape(S, kv_heads, dh)
        v = (xn @ w_v).reshape(S, kv_heads, dh)
        matrices += [_matrix("q_proj", "W_q", w_q), _matrix("k_proj", "W_k", w_k), _matrix("v_proj", "W_v", w_v)]
        tensors += [
            _tensor("q_proj", "q = x·W_q", q.reshape(S, heads * dh)),
            _tensor("k_proj", "k = x·W_k (cached)", k.reshape(S, kv_heads * dh)),
            _tensor("v_proj", "v = x·W_v (cached)", v.reshape(S, kv_heads * dh)),
        ]
        if a.qk_norm:
            q = _norm(q, "rms", 1.0 + rng.normal(0.0, 0.05, dh))
            k = _norm(k, "rms", 1.0 + rng.normal(0.0, 0.05, dh))
            tensors += [
                _tensor("q_norm", "q after QK-Norm", q.reshape(S, heads * dh)),
                _tensor("k_norm", "k after QK-Norm", k.reshape(S, kv_heads * dh)),
            ]
        qr = _rope(q, theta) if use_rope else q
        kr = _rope(k, theta) if use_rope else k
        k_rep = np.repeat(kr, heads // kv_heads, axis=1)
        v_rep = np.repeat(v, heads // kv_heads, axis=1)
        qk = dh
        out_dim = heads * dh
        tensors += [
            _tensor("rope_q", "q after RoPE", qr),
            _tensor("rope_k", "k after RoPE", kr),
        ]
        for h in range(heads):
            if plant_previous and h == 0:
                head_info.append(ToyHead(index=h, label="Previous-token head (hand-built)", planted=True))
            elif plant_sink and h == 1:
                head_info.append(ToyHead(index=h, label="Sink head on t0 (hand-built)", planted=True))
            else:
                head_info.append(ToyHead(index=h, label="Random query weights"))

    if kind == "linear":
        context = _linear_attention(qr, k_rep, v_rep)
    else:
        mask = _mask(kind, S, a.sliding_window, rng)
        logits = np.einsum("shd,thd->hst", qr, k_rep) / math.sqrt(qk)
        logits = np.where(mask[None], logits, MASK_VALUE)
        weights = _softmax(logits)
        context = np.einsum("hst,thd->shd", weights, v_rep)
        tensors += [
            _tensor("attn_logits", "q·kᵀ / √d (masked)", logits),
            _tensor("attn_weights", "softmax(q·kᵀ / √d)", weights),
            _tensor("attn_mask", "allowed query → key pairs", mask.astype(float)),
        ]

    attn_out = context.reshape(S, out_dim)
    w_o = normal(out_dim, out_dim, d)
    o = attn_out @ w_o
    res1 = x + o
    matrices.append(_matrix("o_proj", "W_o", w_o))
    tensors += [
        _tensor("attn_out", "heads concatenated", attn_out),
        _tensor("o_proj", "o = heads·W_o", o),
        _tensor("residual_1", "residual + attention out", res1),
    ]

    # --- feed-forward ----------------------------------------------------
    xn2 = _norm(res1, norm_name, 1.0 + rng.normal(0.0, 0.05, d))
    tensors.append(_tensor("ffn_norm", f"{norm_name} out", xn2))
    topk: list[list[int]] = []
    topk_weights: list[list[float]] = []

    if is_moe and dims.num_experts:
        experts, width, k = dims.num_experts, dims.expert_intermediate_size, dims.active_experts
        w_router = normal(d, d, experts)
        router_logits = xn2 @ w_router
        order = np.argsort(-router_logits, axis=1)[:, :k]
        gates = _softmax(np.take_along_axis(router_logits, order, axis=1))
        w_gate = normal(d, experts, d, width)
        w_up = normal(d, experts, d, width)
        w_down = normal(d, experts, width, d)
        expert_out = np.zeros((S, d))
        expert_gate = np.zeros((S, k, width))
        expert_up = np.zeros((S, k, width))
        expert_hidden = np.zeros((S, k, width))
        expert_down = np.zeros((S, k, d))
        for t in range(S):
            row = xn2[t]
            for rank, e in enumerate(order[t]):
                up = row @ w_up[e]
                gate = row @ w_gate[e] if a.gated else up
                hidden = act(gate) * up if a.gated else act(up)
                down = hidden @ w_down[e]
                expert_out[t] += gates[t, rank] * down
                expert_gate[t, rank] = gate
                expert_up[t, rank] = up
                expert_hidden[t, rank] = hidden
                expert_down[t, rank] = down
        ffn_out = expert_out
        matrices += [
            _matrix("router", "W_router", w_router),
            _matrix("expert_gate_proj", "W_gate (per expert)", w_gate),
            _matrix("expert_up_proj", "W_up (per expert)", w_up),
            _matrix("expert_down_proj", "W_down (per expert)", w_down),
        ]
        tensors += [
            _tensor("router", "router logits = x·W_router", router_logits),
            _tensor("router_probs", "softmax over experts", _softmax(router_logits)),
            _tensor("experts", "Σ g_i · E_i(x)", expert_out),
            # Per token and rank: what the chosen experts computed, in the
            # same order as "topk".
            _tensor("expert_up", "up = x·W_up (chosen experts)", expert_up),
            _tensor("expert_hidden", "act(gate) ⊙ up (chosen experts)", expert_hidden),
            _tensor("expert_down", "down = hidden·W_down (chosen experts)", expert_down),
        ]
        if a.gated:
            tensors.append(_tensor("expert_gate", "gate = x·W_gate (chosen experts)", expert_gate))
        if dims.shared_experts:
            shared, shared_width = dims.shared_experts, dims.shared_intermediate_size
            w_sg = normal(d, shared, d, shared_width)
            w_su = normal(d, shared, d, shared_width)
            w_sd = normal(d, shared, shared_width, d)
            shared_out = np.zeros((S, d))
            shared_gate = np.zeros((S, shared, shared_width))
            shared_up = np.zeros((S, shared, shared_width))
            shared_hidden = np.zeros((S, shared, shared_width))
            shared_down = np.zeros((S, shared, shared_width and d))
            for e in range(shared):
                up = xn2 @ w_su[e]
                gate = xn2 @ w_sg[e] if a.gated else up
                hidden = act(gate) * up if a.gated else act(up)
                down = hidden @ w_sd[e]
                shared_out += down
                shared_gate[:, e] = gate
                shared_up[:, e] = up
                shared_hidden[:, e] = hidden
                shared_down[:, e] = down
            ffn_out = expert_out + shared_out
            matrices += [
                _matrix("shared_gate_proj", "W_gate (shared)", w_sg),
                _matrix("shared_up_proj", "W_up (shared)", w_su),
                _matrix("shared_down_proj", "W_down (shared)", w_sd),
            ]
            tensors.append(_tensor("shared_experts", "shared expert(s), always on", shared_out))
            if a.gated:
                tensors.append(_tensor("shared_gate", "gate = x·W_gate (shared experts)", shared_gate))
            tensors += [
                _tensor("shared_up", "up = x·W_up (shared experts)", shared_up),
                _tensor("shared_hidden", "act(gate) ⊙ up (shared experts)", shared_hidden),
                _tensor("shared_down", "down = hidden·W_down (shared experts)", shared_down),
            ]
        topk = [[int(e) for e in row] for row in order]
        topk_weights = [[round(float(g), 3) for g in row] for row in gates]
    else:
        width = dims.intermediate_size
        w_up = normal(d, d, width)
        w_down = normal(d, width, d)
        up = xn2 @ w_up
        if a.gated:
            w_gate = normal(d, d, width)
            gate = xn2 @ w_gate
            hidden = act(gate) * up
            matrices.append(_matrix("gate_proj", "W_gate", w_gate))
            tensors.append(_tensor("ffn_gate", "gate = x·W_gate", gate))
        else:
            hidden = act(up)
        ffn_out = hidden @ w_down
        matrices += [_matrix("up_proj", "W_up", w_up), _matrix("down_proj", "W_down", w_down)]
        tensors += [
            _tensor("ffn_in", "up = x·W_up", up),
            _tensor("ffn_act", f"{activation_label(a.act, a.gated)} applied", hidden),
        ]

    tensors.append(_tensor("ffn_out", "FFN output", ffn_out))
    tensors.append(_tensor("residual_2", "residual + FFN out (layer output)", res1 + ffn_out))

    return ToyTrace(
        group_id=group_id,
        attention_kind=kind,
        ffn_type="moe" if is_moe and dims.num_experts else "dense",
        norm_type=norm_name,
        activation=activation_label(a.act, a.gated),
        rope=use_rope,
        tokens=S,
        real=real,
        toy=dims,
        scale_note=_scale_note(a, real, dims, kind, int(plant_previous) + int(plant_sink)),
        planted_note=_planted_note(plant_previous, plant_sink, kv_heads, heads, kind, window),
        heads=head_info,
        tensors=tensors,
        matrices=matrices,
        topk=topk,
        topk_weights=topk_weights,
    )


def build_bundle(
    a: Arch,
    model_name: str,
    *,
    seed: Optional[int] = None,
    tokens: int = TOY_TOKENS,
) -> ToyBundle:
    """One toy trace per transformer group of the model, in stack order."""

    base = seed_for(model_name) if seed is None else seed
    traces = [
        run_block(a, group_id=gid, kind=sig[0], is_moe=is_moe, seed=base + index * 7919, tokens=tokens)
        for index, (gid, sig, is_moe, _) in enumerate(stack_signatures(a))
    ]
    return ToyBundle(version=TOY_VERSION, model_name=model_name, seed=base, traces=traces)
