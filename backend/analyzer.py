"""Deterministic architecture math: parameter counts, tensor shapes, KV cache.

Everything in this module is computed from config.json (and, when
available, the tensor-name map in model.safetensors.index.json).  No value
produced here comes from an LLM and no weight file is ever read.

Definitions used throughout
---------------------------
* total_params  - parameters stored in the checkpoint (embedding + every
  layer + final norm + untied LM head + vision tower).
* active_params - parameters read per token in one forward pass: the
  embedding lookup, every attention block, the top-k routed experts plus
  shared experts and the router of every MoE layer, all dense FFNs, the
  final norm and an untied LM head.
* kv_cache_bytes_per_token - bytes of K and V state one token adds to the
  cache across all layers, at the checkpoint dtype.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Iterable, Optional

from .errors import UnsupportedModelError
from .schemas import (
    ArchitectureSpec,
    AttentionPattern,
    AttentionSpec,
    BlockType,
    Equation,
    FFNSpec,
    LayerGroup,
    Metrics,
    NormSpec,
    PaperArchConfig,
    SourceInfo,
    TensorFlowStage,
    TrainingSpecs,
    VisionInfo,
    WeightMatrix,
)

DTYPE_BYTES: dict[str, float] = {
    "float32": 4, "float": 4, "fp32": 4,
    "float16": 2, "fp16": 2, "half": 2,
    "bfloat16": 2, "bf16": 2,
    "float64": 8,
    "float8_e4m3fn": 1, "float8_e4m3fnuz": 1, "float8_e5m2": 1,
    "fp8": 1, "fp8_e4m3": 1, "fp8_e5m2": 1,
    "int8": 1, "uint8": 1, "int4": 0.5, "uint4": 0.5, "nf4": 0.5, "fp4": 0.5,
    "int32": 4, "int64": 8, "bool": 1,
}

TRANSFORMER_BLOCKS = {"dense_transformer", "moe_transformer", "sparse_attention"}


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------


def _first(cfg: dict[str, Any], *keys: str, default: Any = None) -> Any:
    for key in keys:
        value = cfg.get(key)
        if value is not None:
            return value
    return default


def _int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def format_params(n: int) -> str:
    """Human-readable parameter count: 30532123648 -> "30.53B"."""

    def trim(value: float, digits: int) -> str:
        text = f"{value:.{digits}f}"
        return text.rstrip("0").rstrip(".") if "." in text else text

    if n >= 1e12:
        return f"{trim(n / 1e12, 2)}T"
    if n >= 1e9:
        return f"{trim(n / 1e9, 2)}B"
    if n >= 1e6:
        return f"{trim(n / 1e6, 1)}M"
    return f"{n:,}"


def format_layer_ranges(indices: Iterable[int]) -> str:
    """[0,1,2,5,6] -> "0-2, 5-6" (used in deterministic group names)."""

    idx = sorted(set(indices))
    if not idx:
        return ""
    parts: list[str] = []
    start = prev = idx[0]
    for i in idx[1:]:
        if i == prev + 1:
            prev = i
            continue
        parts.append(f"{start}-{prev}" if prev > start else str(start))
        start = prev = i
    parts.append(f"{start}-{prev}" if prev > start else str(start))
    return ", ".join(parts)


def unwrap_text_config(config: dict[str, Any]) -> dict[str, Any]:
    """Return the text-backbone config of a (possibly multimodal) config."""

    for key in ("text_config", "llm_config", "language_config"):
        sub = config.get(key)
        if isinstance(sub, dict) and _first(sub, "num_hidden_layers", "n_layer", "num_layers") is not None:
            return {**config, **sub}
    return config


def activation_label(act: str, gated: bool) -> str:
    a = (act or "").lower()
    if gated and a in {"silu", "swish", "swiglu"}:
        return "SwiGLU"
    if a in {"silu", "swish", "swiglu"}:
        return "SiLU"
    if a.startswith("gelu"):
        return "GELU"
    if a == "relu":
        return "ReLU"
    if a == "tanh":
        return "Tanh"
    if a in {"sigmoid", "glu"}:
        return a.capitalize()
    return act or "Unknown"


# ---------------------------------------------------------------------------
# normalised view of a config.json (or of paper-reported hyperparameters)
# ---------------------------------------------------------------------------


@dataclass
class Arch:
    cfg: dict[str, Any]
    model_type: str = ""
    D: int = 0          # hidden size
    L: int = 0          # transformer layers (MTP / nextn layers excluded)
    H: int = 0          # query heads
    Hkv: int = 0        # key/value heads
    dh: int = 0         # head dim
    V: int = 0          # vocabulary
    I: int = 0          # dense FFN intermediate size
    I_moe: int = 0      # expert FFN intermediate size
    n_experts: int = 0
    k_active: int = 0
    n_shared: int = 0
    I_shared: int = 0
    tie: bool = False
    dtype: str = "bfloat16"
    dtype_bytes: float = 2
    max_pos: int = 0
    act: str = "silu"
    gated: bool = True
    attn_bias: bool = False
    mlp_bias: bool = False
    qk_norm: bool = False
    mla: bool = False
    q_lora_rank: int = 0
    kv_lora_rank: int = 0
    qk_nope: int = 0
    qk_rope: int = 0
    v_head_dim: int = 0
    sliding_window: int = 0
    sliding_window_pattern: int = 0
    layer_types: list[str] = field(default_factory=list)
    rope_theta: Optional[float] = None
    rope_scaling: dict[str, Any] = field(default_factory=dict)
    norm_type: str = "RMSNorm"
    norm_placement: str = "pre-norm"
    first_k_dense: Optional[int] = None
    dense_layers: list[int] = field(default_factory=list)
    decoder_sparse_step: int = 0
    mlp_only_layers: list[int] = field(default_factory=list)
    moe_layer_freq: Any = None
    num_nextn: int = 0
    vision: Optional[dict[str, Any]] = None
    index_names: list[str] = field(default_factory=list)
    # paper-only overrides (closed-weight models)
    paper: bool = False
    attn_name: Optional[str] = None
    attn_pattern_override: Optional[str] = None
    attn_notes: str = ""
    layer_overrides: dict[int, dict[str, Any]] = field(default_factory=dict)
    rope_override: Optional[str] = None
    vision_paper: Optional[VisionInfo] = None
    reported_total: Optional[int] = None
    reported_active: Optional[int] = None
    evidence: dict[str, str] = field(default_factory=dict)
    dense_estimated: bool = False
    warnings: list[str] = field(default_factory=list)
    moe_set: set[int] = field(default_factory=set)
    kinds: list[str] = field(default_factory=list)

    # -- construction ------------------------------------------------------

    @classmethod
    def from_config(cls, config: dict[str, Any], index: dict[str, Any] | None = None) -> "Arch":
        cfg = unwrap_text_config(config)
        names = list((index or {}).get("weight_map", {}).keys())
        a = cls(cfg=cfg, index_names=names)
        a.model_type = str(cfg.get("model_type") or "")
        a.D = _int(_first(cfg, "hidden_size", "n_embd", "d_model", "model_dim"))
        a.L = _int(_first(cfg, "num_hidden_layers", "n_layer", "num_layers"))
        a.H = _int(_first(cfg, "num_attention_heads", "n_head", "num_heads"))
        a.Hkv = _int(_first(cfg, "num_key_value_heads", "num_kv_heads"), a.H)
        a.dh = _int(_first(cfg, "head_dim"), a.D // a.H if a.H else 0)
        a.V = _int(_first(cfg, "vocab_size"))
        a.I = _int(_first(cfg, "intermediate_size", "ffn_dim", "n_inner"), 4 * a.D)
        a.I_moe = _int(_first(cfg, "moe_intermediate_size", "expert_intermediate_size", "moe_ffn_dim"), a.I)
        a.n_experts = _int(
            _first(cfg, "n_routed_experts", "num_local_experts", "num_experts", "moe_num_experts", "n_experts")
        )
        a.k_active = _int(_first(cfg, "num_experts_per_tok", "num_experts_per_token", "moe_top_k", "top_k"))
        a.n_shared = _int(_first(cfg, "n_shared_experts", "num_shared_experts"))
        a.I_shared = _int(_first(cfg, "shared_expert_intermediate_size"), a.I_moe)
        if a.n_shared == 0 and "shared_expert_intermediate_size" in cfg:
            a.n_shared = 1

        dtype = _first(cfg, "torch_dtype", "dtype") or _first(config, "torch_dtype", "dtype") or "bfloat16"
        if isinstance(dtype, dict):
            dtype = dtype.get("torch_dtype") or dtype.get("dtype") or "bfloat16"
        a.dtype = str(dtype)
        a.dtype_bytes = DTYPE_BYTES.get(a.dtype.lower(), 2)
        quant = config.get("quantization_config") or cfg.get("quantization_config")
        if isinstance(quant, dict) and quant.get("bits"):
            bits = _int(quant.get("bits"), 16)
            a.dtype_bytes = bits / 8
            a.dtype = f"{a.dtype} (quantized to {bits}-bit)"
            a.warnings.append(
                "Repository stores quantized weights; parameter counts are for the quantized checkpoint."
            )

        a.act = str(_first(cfg, "hidden_act", "activation_function", "act_fn", default="silu")).lower()
        if names:
            mlp_names = [n for n in names if any(key in n for key in ("gate_proj", "gate_up_proj", ".w1.", "mlp", "ffn"))]
            a.gated = (
                any(("gate_proj" in n) or ("gate_up_proj" in n) or re.search(r"\.w1\.", n) for n in mlp_names)
                if mlp_names
                else a.act in {"silu", "swish", "swiglu"}
            )
            a.qk_norm = bool(cfg.get("use_qk_norm")) or any("q_norm" in n for n in names)
            has_head = any(re.search(r"(^|\.)lm_head\.weight$", n) for n in names)
            a.tie = bool(cfg.get("tie_word_embeddings", False)) and not has_head
            layer_ids = [int(m.group(1)) for n in names if (m := re.search(r"layers\.(\d+)\.", n))]
            max_layer = max(layer_ids, default=-1)
            a.num_nextn = _int(cfg.get("num_nextn_predict_layers"), max(0, max_layer + 1 - a.L))
        else:
            a.gated = a.act in {"silu", "swish", "swiglu"}
            a.qk_norm = bool(cfg.get("use_qk_norm"))
            a.tie = bool(cfg.get("tie_word_embeddings", False))
            a.num_nextn = _int(cfg.get("num_nextn_predict_layers"))

        a.attn_bias = bool(cfg.get("attention_bias", False))
        a.mlp_bias = bool(cfg.get("mlp_bias", False))
        a.mla = _int(cfg.get("kv_lora_rank")) > 0
        a.q_lora_rank = _int(cfg.get("q_lora_rank"))
        a.kv_lora_rank = _int(cfg.get("kv_lora_rank"))
        a.qk_nope = _int(cfg.get("qk_nope_head_dim"), a.dh)
        a.qk_rope = _int(cfg.get("qk_rope_head_dim"))
        a.v_head_dim = _int(cfg.get("v_head_dim"), a.dh)
        a.sliding_window = _int(_first(cfg, "sliding_window", "attention_window_size", "window_size"))
        a.sliding_window_pattern = _int(cfg.get("sliding_window_pattern"))
        layer_types = cfg.get("layer_types")
        a.layer_types = [str(x) for x in layer_types] if isinstance(layer_types, list) else []

        rope_params = cfg.get("rope_parameters") if isinstance(cfg.get("rope_parameters"), dict) else {}
        theta = _first(cfg, "rope_theta") or rope_params.get("rope_theta")
        try:
            a.rope_theta = float(theta) if theta is not None else None
        except (TypeError, ValueError):
            a.rope_theta = None
        scaling = _first(cfg, "rope_scaling") or rope_params
        a.rope_scaling = scaling if isinstance(scaling, dict) else {}

        a.norm_type = (
            "RMSNorm"
            if ("rms_norm_eps" in cfg or "rms_norm_eps" in config or any("rms" in n.lower() for n in names))
            else "LayerNorm"
        )
        a.norm_placement = "post-norm" if a.model_type in {"opt"} else "pre-norm"

        first_k = cfg.get("first_k_dense_replace")
        a.first_k_dense = _int(first_k) if first_k is not None else None
        a.decoder_sparse_step = _int(cfg.get("decoder_sparse_step"))
        only = cfg.get("mlp_only_layers")
        a.mlp_only_layers = [int(x) for x in only] if isinstance(only, list) else []
        a.moe_layer_freq = cfg.get("moe_layer_freq")
        a.vision = config.get("vision_config") if isinstance(config.get("vision_config"), dict) else None
        a.max_pos = _int(
            _first(cfg, "max_position_embeddings", "max_sequence_length", "n_positions", "seq_length")
        )
        a._finalize()
        return a

    @classmethod
    def from_paper(cls, p: PaperArchConfig) -> "Arch":
        """Build the same normalised view from paper-reported hyperparameters."""

        head_dim = p.head_dim or (p.hidden_size // p.num_attention_heads if p.num_attention_heads else 0)
        cfg: dict[str, Any] = {
            "model_type": "paper",
            "hidden_size": p.hidden_size,
            "num_hidden_layers": p.num_layers,
            "num_attention_heads": p.num_attention_heads,
            "num_key_value_heads": p.num_kv_heads or p.num_attention_heads,
            "head_dim": head_dim,
            "vocab_size": p.vocab_size or 0,
            "max_position_embeddings": p.context_length or 0,
            "intermediate_size": p.intermediate_size or p.expert_intermediate_size or 0,
            "moe_intermediate_size": p.expert_intermediate_size or p.intermediate_size or 0,
            "num_experts": p.num_experts or 0,
            "num_experts_per_tok": p.active_experts or 0,
            "n_shared_experts": p.shared_experts or 0,
            "hidden_act": (p.activation or "silu").lower().replace("swiglu", "silu"),
            "torch_dtype": p.dtype or "bfloat16",
            "tie_word_embeddings": False,
            "first_k_dense_replace": p.first_k_dense,
        }
        if (p.norm_type or "RMSNorm").lower().startswith("rms"):
            cfg["rms_norm_eps"] = 1e-6
        a = cls.from_config(cfg, None)
        a.paper = True
        a.attn_name = p.attention_name
        a.attn_pattern_override = p.attention_pattern
        a.attn_notes = p.attention_notes
        a.layer_overrides = {int(k): dict(v) for k, v in p.layer_overrides.items()}
        a.rope_override = p.rope
        a.norm_type = p.norm_type or a.norm_type
        a.norm_placement = p.norm_placement
        a.vision_paper = p.vision
        a.reported_total = p.reported_total_params
        a.reported_active = p.reported_active_params
        a.evidence = dict(p.evidence)
        a.dense_layers = list(p.dense_layers)
        if p.intermediate_size is None and p.expert_intermediate_size:
            a.dense_estimated = True
        a._finalize()
        return a

    # -- derived sets ------------------------------------------------------

    def _compute_moe_set(self) -> set[int]:
        if self.n_experts <= 0:
            return set()
        layers = set(range(self.L))
        if self.paper:
            dense = set(self.dense_layers) if self.dense_layers else set(range(self.first_k_dense or 0))
            return layers - dense
        if self.first_k_dense is not None:
            layers = {i for i in layers if i >= self.first_k_dense}
        elif isinstance(self.moe_layer_freq, list) and self.moe_layer_freq:
            layers = {i for i in layers if i < len(self.moe_layer_freq) and bool(self.moe_layer_freq[i])}
        elif isinstance(self.moe_layer_freq, int) and self.moe_layer_freq > 1:
            layers = {i for i in layers if i % self.moe_layer_freq == 0}
        if self.decoder_sparse_step and self.decoder_sparse_step > 1:
            layers = {i for i in layers if (i + 1) % self.decoder_sparse_step == 0}
        for i in self.mlp_only_layers:
            layers.discard(i)
        return layers

    def _attention_kind(self, i: int) -> str:
        """full | sliding | linear | sparse for layer i."""

        base: Optional[str] = None
        if self.paper and self.attn_pattern_override in {"sliding_window", "linear", "sparse", "full"}:
            base = {"sliding_window": "sliding", "linear": "linear", "sparse": "sparse", "full": "full"}[
                self.attn_pattern_override
            ]
        if base is None:
            s = self.layer_types[i].lower() if i < len(self.layer_types) else ""
            if "sliding" in s or "local" in s or "chunk" in s:
                base = "sliding"
            elif any(k in s for k in ("linear", "lightning", "recurrent", "delta", "mamba", "conv")):
                base = "linear"
            elif "sparse" in s:
                base = "sparse"
            elif s:
                base = "full"
            elif self.sliding_window_pattern:
                base = "full" if (i + 1) % self.sliding_window_pattern == 0 else "sliding"
            elif self.sliding_window:
                base = "sliding"
            else:
                base = "full"
        override = self.layer_overrides.get(i, {})
        return str(override.get("attention_kind") or base)

    def override_key(self, i: int) -> str:
        override = self.layer_overrides.get(i)
        return repr(sorted(override.items())) if override else ""

    def _finalize(self) -> None:
        if self.I == 0 and self.I_moe > 0:
            self.I = self.I_moe
            self.dense_estimated = True
        if self.I_moe == 0 and self.I > 0:
            self.I_moe = self.I
        if self.I_shared == 0:
            self.I_shared = self.I_moe
        self.moe_set = self._compute_moe_set()
        self.kinds = [self._attention_kind(i) for i in range(self.L)]


# ---------------------------------------------------------------------------
# parameter math
# ---------------------------------------------------------------------------


def attention_param_breakdown(a: Arch) -> dict[str, int]:
    """Parameters of one attention sub-layer (all layers share one shape)."""

    D, H, Hkv, dh = a.D, a.H, a.Hkv, a.dh
    if a.mla:
        qk = a.qk_nope + a.qk_rope
        if a.q_lora_rank:
            q = D * a.q_lora_rank + a.q_lora_rank + a.q_lora_rank * H * qk
        else:
            q = D * H * qk
        kv = (
            D * (a.kv_lora_rank + a.qk_rope)
            + a.kv_lora_rank
            + a.kv_lora_rank * H * (a.qk_nope + a.v_head_dim)
        )
        o = H * a.v_head_dim * D
        return {"q": q, "k": 0, "v": 0, "o": o, "other": kv, "total": q + kv + o}
    q = D * H * dh
    k = D * Hkv * dh
    v = D * Hkv * dh
    o = H * dh * D
    other = 2 * dh if a.qk_norm else 0
    if a.attn_bias:
        other += H * dh + 2 * Hkv * dh + D
    return {"q": q, "k": k, "v": v, "o": o, "other": other, "total": q + k + v + o + other}


def ffn_param_breakdown(a: Arch, is_moe: bool) -> dict[str, int]:
    """Parameters of one feed-forward sub-layer (dense MLP or MoE)."""

    D = a.D
    mult = 3 if a.gated else 2

    def bias(inter: int) -> int:
        if not a.mlp_bias:
            return 0
        return (2 * inter + D) if a.gated else (inter + D)

    if not is_moe or a.n_experts <= 0:
        p = mult * D * a.I + bias(a.I)
        return {"dense": p, "routed": 0, "shared": 0, "router": 0, "total": p, "active": p, "per_expert": 0}
    per_expert = mult * D * a.I_moe + bias(a.I_moe)
    routed = a.n_experts * per_expert
    per_shared = mult * D * a.I_shared + bias(a.I_shared)
    shared = a.n_shared * per_shared
    router = D * a.n_experts
    active = a.k_active * per_expert + shared + router
    return {
        "dense": 0,
        "routed": routed,
        "shared": shared,
        "router": router,
        "total": routed + shared + router,
        "active": active,
        "per_expert": per_expert,
    }


def _wm(
    key: str,
    label: str,
    role: str,
    rows: int,
    cols: int,
    a: Arch,
    *,
    count: int = 1,
    active: Optional[int] = None,
    stored: bool = True,
    note: str = "",
) -> WeightMatrix:
    """One weight entry: the shape of a single copy, scaled by its copy count.

    "count" is how many copies the architecture defines (n_experts for a
    routed expert matrix); "active" is how many of them one token reads.
    stored=False marks a matrix that shares its storage with another one
    (a tied LM head), so it contributes no bytes of its own.
    """

    params = rows * cols
    copies = count if stored else 0
    read = min(count, active if active is not None else count) if stored else 0
    return WeightMatrix(
        key=key,
        label=label,
        role=role,  # type: ignore[arg-type]
        rows=rows,
        cols=cols,
        params=params,
        count=count,
        active_count=read,
        dtype=a.dtype,
        bytes=int(round(copies * params * a.dtype_bytes)),
        active_bytes=int(round(read * params * a.dtype_bytes)),
        stored=stored,
        note=note,
    )


def attention_weights(a: Arch) -> list[WeightMatrix]:
    """Weight matrices of one attention sub-layer (every layer has the same set)."""

    D, H, Hkv, dh = a.D, a.H, a.Hkv, a.dh
    out: list[WeightMatrix] = []
    if a.mla:
        qk = a.qk_nope + a.qk_rope
        if a.q_lora_rank:
            out.append(_wm("q_down", "W_qa", "attention", D, a.q_lora_rank, a, note=f"queries compressed to rank {a.q_lora_rank}"))
            out.append(_wm("q_down_norm", "q_a_norm", "norm", a.q_lora_rank, 1, a))
            out.append(_wm("q_up", "W_qb", "attention", a.q_lora_rank, H * qk, a, note=f"{H} heads x {qk} dims"))
        else:
            out.append(_wm("q_up", "W_q", "attention", D, H * qk, a, note=f"{H} heads x {qk} dims"))
        out.append(_wm("kv_down", "W_kva", "attention", D, a.kv_lora_rank + a.qk_rope, a, note="latent KV vector: this is what is cached per token"))
        out.append(_wm("kv_down_norm", "kv_a_norm", "norm", a.kv_lora_rank, 1, a))
        out.append(_wm("kv_up", "W_kvb", "attention", a.kv_lora_rank, H * (a.qk_nope + a.v_head_dim), a, note="expanded per head; not cached"))
        out.append(_wm("o_proj", "W_o", "attention", H * a.v_head_dim, D, a, note="heads mixed back into the residual stream"))
        return out
    out.append(_wm("q_proj", "W_q", "attention", D, H * dh, a, note=f"{H} query heads x {dh}"))
    out.append(_wm("k_proj", "W_k", "attention", D, Hkv * dh, a, note=f"{Hkv} KV heads x {dh}, cached per token"))
    out.append(_wm("v_proj", "W_v", "attention", D, Hkv * dh, a, note="cached per token"))
    if a.qk_norm:
        out.append(_wm("q_norm", "q_norm", "norm", dh, 1, a, note="per head, before RoPE"))
        out.append(_wm("k_norm", "k_norm", "norm", dh, 1, a, note="per head, before RoPE"))
    out.append(_wm("o_proj", "W_o", "attention", H * dh, D, a, note="heads mixed back into the residual stream"))
    if a.attn_bias:
        out.append(_wm("q_bias", "b_q", "attention", H * dh, 1, a))
        out.append(_wm("k_bias", "b_k", "attention", Hkv * dh, 1, a))
        out.append(_wm("v_bias", "b_v", "attention", Hkv * dh, 1, a))
        out.append(_wm("o_bias", "b_o", "attention", D, 1, a))
    return out


def ffn_weights(a: Arch, is_moe: bool) -> list[WeightMatrix]:
    """Weight matrices of one feed-forward sub-layer (dense MLP or MoE)."""

    D = a.D
    gated = 2 if a.gated else 1
    out: list[WeightMatrix] = []
    if not is_moe or a.n_experts <= 0:
        if a.gated:
            out.append(_wm("gate_proj", "W_gate", "ffn", D, a.I, a))
            out.append(_wm("up_proj", "W_up", "ffn", D, a.I, a))
        else:
            out.append(_wm("up_proj", "W_up", "ffn", D, a.I, a, note="single up projection (not gated)"))
        out.append(_wm("down_proj", "W_down", "ffn", a.I, D, a))
        if a.mlp_bias:
            out.append(_wm("ffn_bias_up", "b_up", "ffn", gated * a.I, 1, a))
            out.append(_wm("ffn_bias_down", "b_down", "ffn", D, 1, a))
        return out
    k = min(a.k_active, a.n_experts)
    out.append(_wm("router", "W_router", "router", D, a.n_experts, a, note=f"softmax over {a.n_experts} experts, keep top-{k}"))
    out.append(_wm("expert_gate_proj", "W_gate (per expert)", "ffn", D, a.I_moe, a, count=a.n_experts, active=k))
    out.append(_wm("expert_up_proj", "W_up (per expert)", "ffn", D, a.I_moe, a, count=a.n_experts, active=k))
    out.append(_wm("expert_down_proj", "W_down (per expert)", "ffn", a.I_moe, D, a, count=a.n_experts, active=k))
    if a.n_shared:
        out.append(_wm("shared_gate_proj", "W_gate (shared)", "ffn", D, a.I_shared, a, count=a.n_shared))
        out.append(_wm("shared_up_proj", "W_up (shared)", "ffn", D, a.I_shared, a, count=a.n_shared))
        out.append(_wm("shared_down_proj", "W_down (shared)", "ffn", a.I_shared, D, a, count=a.n_shared))
    if a.mlp_bias:
        out.append(_wm("expert_bias", "b (per expert)", "ffn", gated * a.I_moe + D, 1, a, count=a.n_experts, active=k))
        if a.n_shared:
            out.append(_wm("shared_bias", "b (shared)", "ffn", gated * a.I_shared + D, 1, a, count=a.n_shared))
    return out


def block_weights(a: Arch, is_moe: bool) -> list[WeightMatrix]:
    """Every weight matrix of one transformer block, in forward-pass order."""

    return [
        _wm("attn_norm", "γ_attn", "norm", a.D, 1, a, note=f"{a.norm_type} scale, applied before attention"),
        *attention_weights(a),
        _wm("ffn_norm", "γ_ffn", "norm", a.D, 1, a, note=f"{a.norm_type} scale, applied before the FFN"),
        *ffn_weights(a, is_moe),
    ]


def embedding_weights(a: Arch) -> list[WeightMatrix]:
    if not a.V:
        return []
    return [_wm("embed", "W_embed", "embedding", a.V, a.D, a, note="one row per vocabulary token")]


def head_weights(a: Arch) -> list[WeightMatrix]:
    out = [_wm("final_norm", "γ_final", "norm", a.D, 1, a, note=f"{a.norm_type} scale, applied before the LM head")]
    if a.V:
        out.append(
            _wm(
                "lm_head",
                "W_lm_head",
                "head",
                a.D,
                a.V,
                a,
                stored=not a.tie,
                note="weights tied to the embedding" if a.tie else "logits over the vocabulary",
            )
        )
    return out


def vision_weights(a: Arch) -> list[WeightMatrix]:
    """Generic ViT shapes of the vision encoder (one block, repeated per layer)."""

    if a.vision_paper is not None:
        v = a.vision_paper
        Dv, Lv, Iv = v.hidden_size or 0, v.num_layers or 0, v.intermediate_size or 0
        patch = image = 0
    elif a.vision:
        vc = a.vision
        Dv = _int(_first(vc, "hidden_size"))
        Lv = _int(_first(vc, "num_hidden_layers"))
        Iv = _int(_first(vc, "intermediate_size"), 4 * Dv)
        patch = _int(_first(vc, "patch_size"), 14)
        image = _int(_first(vc, "image_size"))
    else:
        return []
    if Dv <= 0 or Lv <= 0:
        return []
    Iv = Iv or 4 * Dv
    note = "generic ViT block shapes; the projector is not included"
    out = [
        _wm("vision_q_proj", "W_q (vision)", "vision", Dv, Dv, a, count=Lv, note=note),
        _wm("vision_k_proj", "W_k (vision)", "vision", Dv, Dv, a, count=Lv, note=note),
        _wm("vision_v_proj", "W_v (vision)", "vision", Dv, Dv, a, count=Lv, note=note),
        _wm("vision_o_proj", "W_o (vision)", "vision", Dv, Dv, a, count=Lv, note=note),
        _wm("vision_fc1", "W_1 (vision)", "vision", Dv, Iv, a, count=Lv, note=note),
        _wm("vision_fc2", "W_2 (vision)", "vision", Iv, Dv, a, count=Lv, note=note),
        _wm("vision_norm", "γ (vision)", "norm", Dv, 1, a, count=2 * Lv, note=note),
    ]
    if patch:
        out.append(_wm("patch_embed", "W_patch", "vision", patch * patch * 3, Dv, a, note="one row per pixel of a patch"))
    if patch and image:
        out.append(_wm("patch_pos", "W_pos", "vision", (image // patch) ** 2, Dv, a, note="position embeddings"))
    return out


def kv_cache_bytes_per_token(a: Arch) -> tuple[int, str]:
    """Bytes of K+V state one token adds across all layers, and the formula."""

    b = a.dtype_bytes
    if a.mla:
        per_layer = (a.kv_lora_rank + a.qk_rope) * b
        formula = (
            f"num_layers x (kv_lora_rank + qk_rope_head_dim) x {b:g} byte(s) "
            "= MLA latent cache (K and V share one latent vector)"
        )
    else:
        per_layer = 2 * a.Hkv * a.dh * b
        formula = f"2 x num_layers x num_kv_heads x head_dim x {b:g} byte(s)  (K and V)"
    return int(round(a.L * per_layer)), formula


def vision_params_from_config(vc: dict[str, Any]) -> tuple[int, bool]:
    """Generic ViT parameter estimate from a vision_config (exact=False)."""

    Dv = _int(_first(vc, "hidden_size"))
    Lv = _int(_first(vc, "num_hidden_layers"))
    Iv = _int(_first(vc, "intermediate_size"), 4 * Dv)
    patch = _int(_first(vc, "patch_size"), 14)
    image = _int(_first(vc, "image_size"))
    if Dv <= 0 or Lv <= 0:
        return 0, True
    per_layer = 4 * Dv * Dv + 2 * Dv * Iv + 2 * Dv
    total = Lv * per_layer
    if image and patch:
        total += (image // patch) ** 2 * Dv
    total += patch * patch * 3 * Dv
    return total, False


# ---------------------------------------------------------------------------
# prose (deterministic templates - no LLM involved)
# ---------------------------------------------------------------------------


def rope_label(a: Arch) -> Optional[str]:
    if a.rope_override:
        return a.rope_override
    if a.rope_theta is None and not a.rope_scaling:
        return None
    base = f"RoPE (theta={a.rope_theta:,.0f})" if a.rope_theta else "RoPE"
    kind = a.rope_scaling.get("rope_type") or a.rope_scaling.get("type")
    if kind and kind != "default":
        extra: list[str] = []
        if a.rope_scaling.get("factor"):
            extra.append(f"factor {float(a.rope_scaling['factor']):g}")
        if a.rope_scaling.get("original_max_position_embeddings"):
            extra.append(f"trained at {_int(a.rope_scaling['original_max_position_embeddings']):,} tokens")
        name = "YaRN" if kind == "yarn" else kind.capitalize()
        base = f"{name} {base}" + (f" [{', '.join(extra)}]" if extra else "")
    return base


def attention_explanation(a: Arch, kind: str, override: dict[str, Any]) -> str:
    parts: list[str] = []
    if a.mla:
        qk = a.qk_nope + a.qk_rope
        parts.append(
            f"Multi-head latent attention with {a.H} query heads (Q/K head dim {qk}, V head dim {a.v_head_dim}). "
            f"Keys and values are compressed into a {a.kv_lora_rank}-dim latent vector plus {a.qk_rope} RoPE dims, "
            f"so only {a.kv_lora_rank + a.qk_rope} values per token per layer are cached instead of "
            f"{2 * a.Hkv * qk:,}."
        )
    elif a.Hkv == 1 and a.H > 1:
        parts.append(
            f"Multi-query attention: {a.H} query heads share one KV head (head dim {a.dh}), "
            f"so each token caches only 2 x {a.dh} values per layer."
        )
    elif a.Hkv < a.H:
        parts.append(
            f"Grouped-query attention: {a.H} query heads share {a.Hkv} KV heads "
            f"({a.H // a.Hkv} queries per KV head, head dim {a.dh}), so each token caches "
            f"2 x {a.Hkv} x {a.dh} = {2 * a.Hkv * a.dh:,} values per layer."
        )
    else:
        parts.append(f"Multi-head attention with {a.H} heads of dim {a.dh}, each with its own key and value.")
    if kind == "sliding":
        window = f"the previous {a.sliding_window:,} tokens" if a.sliding_window else "a local window"
        parts.append(f"Causal sliding window: each token attends to {window} only.")
    elif kind == "linear":
        parts.append(
            "Linear attention: no softmax over an S x S score matrix; a fixed-size state is updated per token instead."
        )
    elif kind == "sparse":
        parts.append("Sparse attention: only a selected subset of past key/value blocks is scored per query.")
    if kind != "linear":
        rope = rope_label(a)
        if rope:
            parts.append(f"Positions are encoded with {rope}.")
    if a.qk_norm and not a.mla:
        parts.append("Per-head QK-Norm is applied to queries and keys before RoPE.")
    notes = override.get("attention_notes") or a.attn_notes
    if notes:
        parts.append(str(notes))
    return " ".join(parts)


def ffn_explanation(a: Arch, is_moe: bool, act_label: str, fb: dict[str, int]) -> str:
    if is_moe and a.n_experts > 0:
        text = (
            f"Mixture-of-Experts: a linear router ({a.D} -> {a.n_experts}) selects {a.k_active} of "
            f"{a.n_experts} routed experts per token. Each expert is a {act_label} FFN "
            f"{a.D} -> {a.I_moe} -> {a.D} ({fb['per_expert']:,} params)."
        )
        if a.n_shared:
            text += f" {a.n_shared} shared expert(s) of width {a.I_shared} always fire."
        pct = 100.0 * fb["active"] / fb["total"] if fb["total"] else 0.0
        text += f" Active FFN params per token: {fb['active']:,} of {fb['total']:,} ({pct:.1f}%)."
        return text
    text = f"Dense {act_label} feed-forward: {a.D} -> {a.I} -> {a.D} ({fb['total']:,} params)."
    if a.dense_estimated:
        text += " Width not disclosed by the source; estimated with the expert FFN width."
    return text


# ---------------------------------------------------------------------------
# tensor flow / equations
# ---------------------------------------------------------------------------


def _stage(key: str, stage: str, inp: str, out: str, note: str = "") -> TensorFlowStage:
    return TensorFlowStage(key=key, stage=stage, input_shape=inp, output_shape=out, note=note)


def transformer_tensor_flow(a: Arch, kind: str, is_moe: bool, act_label: str) -> list[TensorFlowStage]:
    D, H, Hkv, dh = a.D, a.H, a.Hkv, a.dh
    res = f"[B, S, {D}]"
    norm = a.norm_type
    stages = [
        _stage("input", "Residual stream in", res, res, "hidden states from the previous layer"),
        _stage("attn_norm", f"{norm} (pre-attention)", res, res, "normalises each token vector"),
    ]
    if a.mla:
        qk = a.qk_nope + a.qk_rope
        if a.q_lora_rank:
            stages.append(
                _stage("q_down", "q_a_proj (low-rank)", res, f"[B, S, {a.q_lora_rank}]", f"queries compressed to rank {a.q_lora_rank}")
            )
            stages.append(
                _stage("q_up", "q_b_proj", f"[B, S, {a.q_lora_rank}]", f"[B, S, {H * qk}]", f"{H} heads x {qk} dims")
            )
        else:
            stages.append(_stage("q_up", "q_proj", res, f"[B, S, {H * qk}]", f"{H} heads x {qk} dims"))
        stages.append(
            _stage(
                "kv_down",
                "kv_a_proj_with_mqa",
                res,
                f"[B, S, {a.kv_lora_rank + a.qk_rope}]",
                "latent KV vector - this is what is cached per token",
            )
        )
        stages.append(
            _stage(
                "kv_up",
                "kv_b_proj",
                f"[B, S, {a.kv_lora_rank + a.qk_rope}]",
                f"[B, S, {H * (a.qk_nope + a.v_head_dim)}]",
                "expanded per head; not cached",
            )
        )
        stages.append(
            _stage(
                "rope",
                "RoPE + head split",
                f"[B, S, {H * qk}]",
                f"q: [B, {H}, S, {qk}]  k: [B, {H}, S, {qk}]",
                "rotary embedding on the rope dims",
            )
        )
        stages.append(
            _stage("attn_scores", "Attention (causal softmax)", f"q: [B, {H}, S, {qk}]", "[B, H, S, S]", "per-head weights over past tokens")
        )
        stages.append(
            _stage("o_proj", "o_proj", f"[B, S, {H * a.v_head_dim}]", res, "heads concatenated, mixed back to the residual width")
        )
    else:
        stages.append(_stage("q_proj", "q_proj", res, f"[B, S, {H * dh}]", f"{H} query heads x {dh}"))
        stages.append(_stage("k_proj", "k_proj", res, f"[B, S, {Hkv * dh}]", f"{Hkv} KV heads x {dh} - cached per token"))
        stages.append(_stage("v_proj", "v_proj", res, f"[B, S, {Hkv * dh}]", "cached per token"))
        rope = rope_label(a)
        stages.append(
            _stage(
                "rope",
                "RoPE + head split" if rope else "Head split",
                f"[B, S, {H * dh}]",
                f"q: [B, {H}, S, {dh}]  k: [B, {Hkv}, S, {dh}]",
                "rotary position embedding" if rope else "split into heads",
            )
        )
        if kind == "linear":
            stages.append(
                _stage("attn_scores", "Linear attention state update", f"q: [B, {H}, S, {dh}]", f"[B, {H}, S, {dh}]", "no S x S score matrix")
            )
        else:
            mask = {
                "causal": "causal mask",
                "sliding": f"causal + {a.sliding_window:,}-token window" if a.sliding_window else "causal + local window",
                "sparse": "causal + block-sparse selection",
                "full": "no mask",
            }.get(kind, "causal mask")
            stages.append(
                _stage("attn_scores", "Attention scores", f"q: [B, {H}, S, {dh}]", "[B, H, S, S]", mask)
            )
        stages.append(_stage("o_proj", "o_proj", f"[B, S, {H * dh}]", res, "heads concatenated, mixed back to the residual width"))
    stages.append(_stage("residual_1", "Residual add", res, res, "attention output added back to the stream"))
    stages.append(_stage("ffn_norm", f"{norm} (pre-FFN)", res, res, "second normalisation"))
    if is_moe and a.n_experts > 0:
        stages.append(
            _stage("router", "Router logits", res, f"[B, S, {a.n_experts}]", f"softmax over {a.n_experts} experts, keep top-{a.k_active}")
        )
        stages.append(
            _stage(
                "experts",
                f"Top-{a.k_active} routed experts",
                res,
                f"[B, S, {a.I_moe}]",
                f"each expert: {act_label} FFN {D} -> {a.I_moe} -> {D}",
            )
        )
        if a.n_shared:
            stages.append(
                _stage("shared_experts", "Shared expert(s)", res, f"[B, S, {a.I_shared}]", f"{a.n_shared} always-on expert(s)")
            )
        stages.append(
            _stage("ffn_out", "Weighted expert sum", f"[B, S, {a.I_moe}]", res, "router-weighted combination of expert outputs")
        )
    else:
        stages.append(
            _stage("ffn_in", "gate / up projections" if a.gated else "up projection", res, f"[B, S, {a.I}]", "expand to the FFN width")
        )
        stages.append(_stage("ffn_act", act_label, f"[B, S, {a.I}]", f"[B, S, {a.I}]", "element-wise activation"))
        stages.append(_stage("ffn_out", "down projection", f"[B, S, {a.I}]", res, "projected back to the residual width"))
    stages.append(_stage("residual_2", "Residual add -> layer output", res, res, "FFN output added back to the stream"))
    return stages


def transformer_equations(a: Arch, kind: str, is_moe: bool, act_label: str) -> list[Equation]:
    eqs: list[Equation] = []
    if a.mla:
        eqs.append(Equation(label="Latent KV", formula="c = W_kv·x  (cached)    K, V = W_up·c"))
    eqs.append(Equation(label="Attention", formula="Attn(Q, K, V) = softmax(Q·Kᵀ / √d_k + M) · V"))
    if not a.mla and 0 < a.Hkv < a.H:
        eqs.append(Equation(label="GQA", formula=f"K, V repeated {a.H // a.Hkv}x so {a.H} query heads share {a.Hkv} KV heads"))
    if kind == "sliding" and a.sliding_window:
        eqs.append(Equation(label="Window mask", formula=f"M[i, j] = -inf  if  j > i  or  j < i - {a.sliding_window}"))
    elif kind == "linear":
        eqs.append(Equation(label="Linear attention", formula="S_t = S_{t-1} + φ(k_t)·v_tᵀ    o_t = φ(q_t)·S_t / (φ(q_t)·z_t)"))
    else:
        eqs.append(Equation(label="Causal mask", formula="M[i, j] = -inf  if  j > i"))
    if a.norm_type == "RMSNorm":
        eqs.append(Equation(label="RMSNorm", formula="RMSNorm(x) = x / √(mean(x²) + eps) ⊙ γ"))
    else:
        eqs.append(Equation(label="LayerNorm", formula="LayerNorm(x) = (x - μ) / √(σ² + eps) ⊙ γ + β"))
    if is_moe and a.n_experts > 0:
        eqs.append(Equation(label="Router", formula=f"g = softmax(W_router · x)    keep top-{a.k_active} of {a.n_experts}"))
        shared = " + E_shared(x)" if a.n_shared else ""
        eqs.append(Equation(label="MoE", formula=f"y = Σ_(i in top-{a.k_active}) g_i · E_i(x){shared}"))
        eqs.append(Equation(label="Expert", formula=f"E_i(x) = W_down( act(W_gate·x) ⊙ W_up·x )   [{a.D} -> {a.I_moe} -> {a.D}]"))
    elif act_label == "SwiGLU":
        eqs.append(Equation(label="SwiGLU", formula=f"FFN(x) = W_down( SiLU(W_gate·x) ⊙ W_up·x )   [{a.D} -> {a.I} -> {a.D}]"))
    elif act_label == "GELU":
        eqs.append(Equation(label="GELU", formula=f"FFN(x) = W_2( GELU(W_1·x) )   [{a.D} -> {a.I} -> {a.D}]"))
    else:
        eqs.append(Equation(label=act_label, formula=f"FFN(x) = W_down( {act_label}(W_up·x) )   [{a.D} -> {a.I} -> {a.D}]"))
    return eqs


# ---------------------------------------------------------------------------
# layer groups
# ---------------------------------------------------------------------------


def attention_spec(a: Arch, kind: str, override: dict[str, Any]) -> AttentionSpec:
    if a.mla:
        base = "MLA (multi-head latent attention)"
        heads, kv_heads, head_dim = a.H, a.Hkv, a.qk_nope + a.qk_rope
    else:
        if a.Hkv == 1 and a.H > 1:
            base = "MQA (multi-query attention)"
        elif a.Hkv < a.H:
            base = "GQA (grouped-query attention)"
        else:
            base = "MHA (multi-head attention)"
        if kind == "sliding":
            base += " - sliding window"
        elif kind == "linear":
            base = "Linear attention"
        elif kind == "sparse":
            base += " - sparse"
        heads, kv_heads, head_dim = a.H, a.Hkv, a.dh
    pattern: AttentionPattern = {
        "sliding": "sliding_window",
        "linear": "linear",
        "sparse": "sparse",
    }.get(kind, "causal")
    type_ = str(override.get("attention_name") or a.attn_name or base)
    return AttentionSpec(
        type=type_,
        pattern=pattern,
        num_heads=heads,
        num_kv_heads=kv_heads,
        head_dim=head_dim,
        rope_type=None if kind == "linear" else rope_label(a),
        window_size=a.sliding_window or None if kind == "sliding" else None,
        explanation=attention_explanation(a, kind, override),
    )


def ffn_spec(a: Arch, is_moe: bool, act_label: str) -> FFNSpec:
    fb = ffn_param_breakdown(a, is_moe)
    if is_moe and a.n_experts > 0:
        spec = FFNSpec(
            type="moe",
            activation=act_label,
            num_experts=a.n_experts,
            active_experts=a.k_active,
            shared_experts=a.n_shared or None,
            intermediate_size=a.I_moe,
        )
    else:
        spec = FFNSpec(type="dense", activation=act_label, intermediate_size=a.I)
    spec.explanation = ffn_explanation(a, is_moe, act_label, fb)
    return spec


def block_type(kind: str, ffn_kind: str) -> BlockType:
    if kind in {"sliding", "linear", "sparse"}:
        return "sparse_attention"
    return "moe_transformer" if ffn_kind == "moe" else "dense_transformer"


def group_name(a: Arch, sig: tuple[str, str, str], indices: list[int]) -> str:
    kind, ffn_kind, _ = sig
    if kind == "sliding":
        base = "Sliding-Window Attention Blocks"
    elif kind == "linear":
        base = "Linear Attention Blocks"
    elif kind == "sparse":
        base = "Sparse Attention Blocks"
    elif ffn_kind == "moe":
        base = "MoE Transformer Blocks"
    elif a.mla:
        base = "Dense MLA Blocks"
    else:
        base = "Dense Transformer Blocks"
    return f"{base} x{len(indices)} (layers {format_layer_ranges(indices)})"


def vision_group(a: Arch) -> Optional[LayerGroup]:
    if a.vision_paper is not None:
        v = a.vision_paper
        n = v.num_layers or 0
        Dv = v.hidden_size
        name = f"{v.name} x{n}" if n else v.name
        stages = [
            _stage("patch_embed", "Patch embedding", "[B, frames, H, W, 3]", f"[B, N, {Dv}]" if Dv else "[B, N, D_v]", "images / video -> visual tokens"),
            _stage("vision_blocks", f"{n or 'ViT'} transformer blocks", f"[B, N, {Dv}]" if Dv else "[B, N, D_v]", f"[B, N, {Dv}]" if Dv else "[B, N, D_v]", "bidirectional self-attention + MLP"),
            _stage("projector", "Projector", f"[B, N, {Dv}]" if Dv else "[B, N, D_v]", f"[B, N, {a.D}]", "visual tokens mapped into the text residual stream"),
        ]
        attn = AttentionSpec(
            type="ViT self-attention (bidirectional)",
            pattern="full",
            num_heads=v.num_heads,
            num_kv_heads=v.num_heads,
            head_dim=(Dv // v.num_heads) if Dv and v.num_heads else None,
            rope_type=v.rope,
            explanation=v.notes or "Bidirectional self-attention inside the vision encoder.",
        )
        ffn = FFNSpec(
            type="dense",
            activation=v.activation or "GELU",
            intermediate_size=v.intermediate_size,
            explanation="Feed-forward layers of the vision encoder.",
        )
        return LayerGroup(
            id="vision_encoder",
            name=name,
            layer_indices=[],
            block_type="vision_encoder",
            attention=attn,
            ffn=ffn,
            norm=NormSpec(type=v.norm_type or "LayerNorm", placement=v.norm_placement),
            tensor_flow=stages,
            equations=[Equation(label="Vision", formula="v = Projector(ViT(patches))    h_0 = [text_emb ; v]")],
            weights=vision_weights(a),
            param_count=v.params or 0,
            active_param_count=v.params or 0,
            repeat=n or 1,
            dtype=a.dtype,
        )
    if not a.vision:
        return None
    vc = a.vision
    params, exact = vision_params_from_config(vc)
    Dv = _int(_first(vc, "hidden_size"))
    Lv = _int(_first(vc, "num_hidden_layers"))
    Hv = _int(_first(vc, "num_attention_heads"))
    Iv = _int(_first(vc, "intermediate_size"), 4 * Dv)
    if not exact:
        a.warnings.append("Vision-encoder parameter count could not be derived from vision_config.")
    else:
        a.warnings.append(
            "Vision-encoder parameter count uses a generic ViT formula from vision_config and may omit the projector."
        )
    act = activation_label(str(_first(vc, "hidden_act", default="gelu")), False)
    return LayerGroup(
        id="vision_encoder",
        name=f"Vision Encoder x{Lv}",
        layer_indices=[],
        block_type="vision_encoder",
        attention=AttentionSpec(
            type="ViT self-attention (bidirectional)",
            pattern="full",
            num_heads=Hv or None,
            num_kv_heads=Hv or None,
            head_dim=(Dv // Hv) if Dv and Hv else None,
            explanation=f"Bidirectional self-attention over {Lv} vision blocks.",
        ),
        ffn=FFNSpec(type="dense", activation=act, intermediate_size=Iv or None, explanation="Vision MLP."),
        norm=NormSpec(type="LayerNorm", placement="pre-norm"),
        tensor_flow=[
            _stage("patch_embed", "Patch embedding", "[B, H, W, 3]", f"[B, N, {Dv}]", "image patches -> tokens"),
            _stage("vision_blocks", f"{Lv} ViT blocks", f"[B, N, {Dv}]", f"[B, N, {Dv}]", "self-attention + MLP"),
            _stage("projector", "Projector", f"[B, N, {Dv}]", f"[B, N, {a.D}]", "visual tokens mapped into the text residual stream"),
        ],
        equations=[Equation(label="Vision", formula="v = Projector(ViT(patches))    h_0 = [text_emb ; v]")],
        weights=vision_weights(a),
        param_count=params,
        active_param_count=params,
        repeat=Lv or 1,
        dtype=a.dtype,
    )


def stack_signatures(a: Arch) -> list[tuple[str, tuple[str, str, str], bool, list[int]]]:
    """Transformer groups in stack order.

    Returns (group id, name signature, is_moe, layer indices) for every run
    of layers that share one attention kind, FFN kind and override.
    """

    order: list[tuple[str, str, str]] = []
    buckets: dict[tuple[str, str, str], list[int]] = {}
    for i in range(a.L):
        sig = (a.kinds[i], "moe" if i in a.moe_set else "dense", a.override_key(i))
        if sig not in buckets:
            buckets[sig] = []
            order.append(sig)
        buckets[sig].append(i)
    out: list[tuple[str, tuple[str, str, str], bool, list[int]]] = []
    for sig in order:
        idx = buckets[sig]
        gid = f"layers_{idx[0]}_{idx[-1]}" if idx[-1] != idx[0] else f"layer_{idx[0]}"
        out.append((gid, sig, sig[1] == "moe" and a.n_experts > 0, idx))
    return out


def build_layer_groups(a: Arch) -> list[LayerGroup]:
    groups: list[LayerGroup] = []
    act_label = activation_label(a.act, a.gated)
    norm = NormSpec(type=a.norm_type, placement=a.norm_placement)
    none_attn = AttentionSpec(type="none", pattern="none", explanation="No attention sub-layer in this block.")
    none_ffn = FFNSpec(type="dense", activation="n/a", explanation="No feed-forward sub-layer in this block.")
    no_norm = NormSpec(type="none", placement="pre-norm")

    vocab_note = f"vocabulary {a.V:,} x {a.D}" if a.V else "vocabulary size not disclosed by the source"
    groups.append(
        LayerGroup(
            id="embedding",
            name="Token Embedding",
            layer_indices=[],
            block_type="embedding",
            attention=none_attn,
            ffn=none_ffn,
            norm=no_norm,
            tensor_flow=[
                _stage(
                    "embed",
                    "Token embedding lookup",
                    "[B, S]",
                    f"[B, S, {a.D}]",
                    vocab_note + (" (tied to the LM head)" if a.tie else ""),
                )
            ],
            equations=[Equation(label="Embedding", formula="h_0 = Embedding[input_ids]")],
            weights=embedding_weights(a),
            param_count=a.V * a.D,
            active_param_count=a.V * a.D,
            repeat=1,
            dtype=a.dtype,
        )
    )

    attn_params = attention_param_breakdown(a)
    for gid, sig, is_moe, idx in stack_signatures(a):
        kind, ffn_kind = sig[0], sig[1]
        override = a.layer_overrides.get(idx[0], {})
        fb = ffn_param_breakdown(a, is_moe)
        per_layer = attn_params["total"] + fb["total"] + 2 * a.D
        per_layer_active = attn_params["total"] + fb["active"] + 2 * a.D
        groups.append(
            LayerGroup(
                id=gid,
                name=group_name(a, sig, idx),
                layer_indices=idx,
                block_type=block_type(kind, ffn_kind),
                attention=attention_spec(a, kind, override),
                ffn=ffn_spec(a, is_moe, act_label),
                norm=norm,
                tensor_flow=transformer_tensor_flow(a, kind, is_moe, act_label),
                equations=transformer_equations(a, kind, is_moe, act_label),
                weights=block_weights(a, is_moe),
                param_count=per_layer * len(idx),
                active_param_count=per_layer_active * len(idx),
                repeat=len(idx),
                dtype=a.dtype,
            )
        )

    vision = vision_group(a)
    if vision is not None:
        groups.append(vision)

    head_params = 0 if a.tie else a.V * a.D
    res = f"[B, S, {a.D}]"
    groups.append(
        LayerGroup(
            id="lm_head",
            name="Final Norm + LM Head",
            layer_indices=[],
            block_type="lm_head",
            attention=none_attn,
            ffn=none_ffn,
            norm=norm,
            tensor_flow=[
                _stage("final_norm", f"{a.norm_type} (final)", res, res, "last normalisation of the residual stream"),
                _stage(
                    "lm_head",
                    "LM head projection",
                    res,
                    f"[B, S, {a.V}]" if a.V else "[B, S, V]",
                    "logits over the vocabulary" + (" (weights tied to the embedding)" if a.tie else ""),
                ),
                _stage("softmax", "Softmax / sampling", f"[B, S, {a.V}]" if a.V else "[B, S, V]", f"[B, S, {a.V}]" if a.V else "[B, S, V]", "next-token probabilities"),
            ],
            equations=[
                Equation(label="LM head", formula="logits = RMSNorm(h_L) · W_lm_headᵀ" if a.norm_type == "RMSNorm" else "logits = LayerNorm(h_L) · W_lm_headᵀ"),
                Equation(label="Next token", formula="p(next) = softmax(logits / T)"),
            ],
            weights=head_weights(a),
            param_count=head_params + a.D,
            active_param_count=head_params + a.D,
            repeat=1,
            dtype=a.dtype,
        )
    )
    return groups


# ---------------------------------------------------------------------------
# public entry point
# ---------------------------------------------------------------------------


def build_summary(model_name: str, a: Arch, m: Metrics) -> str:
    if m.moe_layers and m.dense_layers:
        kind = "hybrid dense/MoE"
    elif m.moe_layers:
        kind = "Mixture-of-Experts"
    else:
        kind = "dense"
    text = (
        f"{model_name} is a {a.L}-layer {kind} transformer with hidden size {a.D:,}, "
        f"{a.H} attention heads"
    )
    if a.Hkv and a.Hkv < a.H:
        text += f" over {a.Hkv} KV head{'s' if a.Hkv > 1 else ''}"
    if m.context_length:
        text += f" and a {m.context_length:,}-token context window"
    text += (
        f". It holds {format_params(m.total_params)} parameters in total, of which "
        f"{format_params(m.active_params)} ({100.0 * m.active_params / max(m.total_params, 1):.1f}%) "
        "are active per token."
    )
    if m.moe_layers:
        text += f" Each MoE layer routes every token to {a.k_active} of {a.n_experts} experts"
        text += f" plus {a.n_shared} shared expert{'s' if a.n_shared > 1 else ''}." if a.n_shared else "."
    if a.mla:
        text += f" Attention is multi-head latent attention, caching a {a.kv_lora_rank}-dim latent vector per token."
    elif "sparse" in a.kinds or "linear" in a.kinds:
        kind = "sparse" if "sparse" in a.kinds else "linear"
        text += f" Attention is {kind} in every layer" + (f" ({a.attn_name})." if a.attn_name else ".")
    if a.vision_paper is not None or a.vision:
        text += " Visual tokens are encoded separately and interleaved with text embeddings."
    if m.vocab_size:
        text += f" Vocabulary: {m.vocab_size:,} tokens."
    return text


def analyze(
    config: dict[str, Any] | None = None,
    index: dict[str, Any] | None = None,
    *,
    paper: PaperArchConfig | None = None,
    model_name: str | None = None,
    source_type: str = "huggingface",
    source: SourceInfo | None = None,
) -> ArchitectureSpec:
    """Compile a verified ArchitectureSpec from config.json (+ index), or from
    paper-reported hyperparameters.  Pure function: no network, no LLM."""

    a = Arch.from_paper(paper) if paper is not None else Arch.from_config(config or {}, index)
    if a.D <= 0 or a.L <= 0 or a.H <= 0:
        raise UnsupportedModelError(
            "config.json does not describe a transformer language model "
            "(hidden_size / num_hidden_layers / num_attention_heads are missing)."
        )

    groups = build_layer_groups(a)
    warnings = list(a.warnings)
    if a.dense_estimated:
        warnings.append(
            "Dense FFN intermediate size is not disclosed; dense-layer FFN parameters are estimated "
            f"with the expert width ({a.I_moe:,})."
        )
    if a.num_nextn:
        warnings.append(
            f"Checkpoint also contains {a.num_nextn} multi-token-prediction (MTP) layer(s); "
            "they are excluded from the layer count and from the computed parameter total."
        )

    embed = a.V * a.D
    head = 0 if a.tie else a.V * a.D
    layer_total = sum(g.param_count for g in groups if g.block_type in TRANSFORMER_BLOCKS)
    layer_active = sum(g.active_param_count for g in groups if g.block_type in TRANSFORMER_BLOCKS)
    vision_params = sum(g.param_count for g in groups if g.block_type == "vision_encoder")
    computed_total = embed + layer_total + a.D + head + vision_params
    computed_active = embed + layer_active + a.D + head

    index_total: Optional[int] = None
    if index:
        size = (index.get("metadata") or {}).get("total_size")
        if size:
            index_total = int(round(int(size) / a.dtype_bytes))

    if a.paper and (a.reported_total or a.reported_active):
        params_source = "reported"
        total = a.reported_total or computed_total
        active = a.reported_active or computed_active
        if a.reported_total and abs(computed_total - a.reported_total) > 0.02 * a.reported_total:
            warnings.append(
                f"Parameters computed from the reported hyperparameters ({format_params(computed_total)}) differ from "
                f"the reported total ({format_params(a.reported_total)}); the reported figure is shown."
            )
        if a.reported_active and abs(computed_active - a.reported_active) > 0.02 * a.reported_active:
            warnings.append(
                f"Active parameters computed from the reported hyperparameters ({format_params(computed_active)}) differ "
                f"from the reported figure ({format_params(a.reported_active)}); the source does not state how it counts them."
            )
    elif index_total is not None and a.num_nextn == 0 and abs(index_total - computed_total) <= 0.01 * max(computed_total, 1):
        params_source = "safetensors_index"
        total = index_total
        active = computed_active
    else:
        params_source = "config_formula"
        total = computed_total
        active = computed_active
        if index_total is not None and abs(index_total - computed_total) > 0.01 * max(computed_total, 1):
            warnings.append(
                f"safetensors index implies {format_params(index_total)} parameters but the config formula gives "
                f"{format_params(computed_total)} (extra modules, tied weights or mixed dtypes); the formula is shown."
            )
    if a.tie:
        warnings.append("Embedding and LM head share weights (tie_word_embeddings=true); counted once.")

    kv_bytes, kv_formula = kv_cache_bytes_per_token(a)
    metrics = Metrics(
        total_params=total,
        active_params=active,
        num_layers=a.L,
        hidden_size=a.D,
        vocab_size=a.V,
        context_length=a.max_pos,
        kv_cache_bytes_per_token=kv_bytes,
        num_attention_heads=a.H,
        num_kv_heads=a.Hkv,
        head_dim=a.qk_nope + a.qk_rope if a.mla else a.dh,
        num_experts=a.n_experts or None,
        active_experts=a.k_active or None,
        shared_experts=a.n_shared or None,
        dense_layers=a.L - len(a.moe_set),
        moe_layers=len(a.moe_set),
        dtype=a.dtype,
        params_source=params_source,
        total_params_computed=computed_total,
        active_params_computed=computed_active,
        kv_cache_formula=kv_formula,
        kv_cache_dtype=a.dtype,
    )
    if not a.V:
        warnings.append("Vocabulary size is not disclosed by the source.")
    if not a.max_pos:
        warnings.append("Context length is not disclosed by the source.")

    name = model_name or str((config or {}).get("_name_or_path") or (paper.model_name if paper else "Unknown model"))
    return ArchitectureSpec(
        model_name=name,
        source_type=source_type,  # type: ignore[arg-type]
        summary=build_summary(name, a, metrics),
        metrics=metrics,
        layer_groups=groups,
        training_specs=TrainingSpecs(),
        source=source or SourceInfo(),
        generator="deterministic",
        warnings=warnings,
    )
