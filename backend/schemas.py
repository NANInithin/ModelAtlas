"""Pydantic models for the ModelAtlas ArchitectureSpec.

ArchitectureSpec is the single contract between backend and frontend;
frontend/src/types.ts mirrors it field by field.

Design rule: every numeric field (parameter counts, tensor shapes, KV-cache
bytes, layer indices) is produced by analyzer.py and is never taken from an
LLM.  The LLM only contributes prose through NarrativeSpec, which
deliberately contains no numeric fields.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator

NOT_DISCLOSED = "Not disclosed"

SourceType = Literal["huggingface", "paper_url", "hybrid"]
BlockType = Literal[
    "embedding",
    "dense_transformer",
    "moe_transformer",
    "sparse_attention",
    "vision_encoder",
    "lm_head",
]
FFNType = Literal["dense", "moe"]
NormPlacement = Literal["pre-norm", "post-norm"]
AttentionPattern = Literal["causal", "sliding_window", "sparse", "full", "linear", "none"]
Generator = Literal["llm", "deterministic", "preset"]
ParamsSource = Literal["safetensors_index", "config_formula", "reported"]


class AttentionSpec(BaseModel):
    """Attention sub-layer of a block."""

    model_config = ConfigDict(extra="ignore")

    type: str
    pattern: AttentionPattern = "causal"
    num_heads: Optional[int] = None
    num_kv_heads: Optional[int] = None
    head_dim: Optional[int] = None
    rope_type: Optional[str] = None
    window_size: Optional[int] = None
    explanation: str = ""


class FFNSpec(BaseModel):
    """Feed-forward sub-layer of a block (dense MLP or MoE)."""

    model_config = ConfigDict(extra="ignore")

    type: FFNType
    activation: str
    num_experts: Optional[int] = None
    active_experts: Optional[int] = None
    shared_experts: Optional[int] = None
    intermediate_size: Optional[int] = None
    explanation: str = ""


class NormSpec(BaseModel):
    model_config = ConfigDict(extra="ignore")

    type: str
    placement: NormPlacement


class TensorFlowStage(BaseModel):
    """One stage of a block's forward pass with concrete tensor shapes.

    The "key" field is a stable identifier the frontend uses to bind stages
    to its animated pipeline (input, attn_norm, q_proj, k_proj, v_proj,
    rope, attn_scores, o_proj, residual_1, ffn_norm, router, experts,
    ffn_out, residual_2, output, ...).
    """

    model_config = ConfigDict(extra="ignore")

    key: str
    stage: str
    input_shape: str
    output_shape: str
    note: str = ""


class Equation(BaseModel):
    model_config = ConfigDict(extra="ignore")

    label: str
    formula: str


class WeightMatrix(BaseModel):
    """One stored weight tensor, or a stack of identical ones (e.g. experts).

    rows x cols is the shape of one copy, "count" how many copies the
    checkpoint stores (n_experts for a routed expert matrix) and
    "active_count" how many of them a single token reads.  Every number is
    computed by analyzer.py; the 3D view sizes its weight slabs from them.
    """

    model_config = ConfigDict(extra="ignore")

    key: str
    label: str
    role: Literal["attention", "ffn", "router", "norm", "embedding", "head", "vision"]
    rows: int
    cols: int
    params: int
    count: int = 1
    active_count: int = 1
    dtype: str = "bfloat16"
    bytes: int = 0
    active_bytes: int = 0
    stored: bool = True
    note: str = ""


class LayerGroup(BaseModel):
    """A run of layers that share one architecture signature.

    layer_indices is explicit (not a range) so that non-contiguous groups,
    e.g. alternating sliding-window and full-attention layers, stay exact.
    Embedding, vision-encoder and LM-head groups have an empty list because
    they are not part of the numbered transformer stack.
    """

    model_config = ConfigDict(extra="ignore")

    id: str
    name: str
    layer_indices: list[int] = Field(default_factory=list)
    block_type: BlockType
    attention: AttentionSpec
    ffn: FFNSpec
    norm: NormSpec
    tensor_flow: list[TensorFlowStage] = Field(default_factory=list)
    equations: list[Equation] = Field(default_factory=list)
    #: Every weight matrix of one block, with exact shapes (analyzer.py).
    weights: list[WeightMatrix] = Field(default_factory=list)
    param_count: int = 0
    active_param_count: int = 0
    repeat: int = 1
    dtype: str = "bfloat16"


class Metrics(BaseModel):
    model_config = ConfigDict(extra="ignore")

    total_params: int
    active_params: int
    num_layers: int
    hidden_size: int
    vocab_size: int
    context_length: int
    kv_cache_bytes_per_token: int
    # --- deterministic extras -------------------------------------------
    num_attention_heads: Optional[int] = None
    num_kv_heads: Optional[int] = None
    head_dim: Optional[int] = None
    num_experts: Optional[int] = None
    active_experts: Optional[int] = None
    shared_experts: Optional[int] = None
    dense_layers: Optional[int] = None
    moe_layers: Optional[int] = None
    dtype: Optional[str] = None
    params_source: ParamsSource = "config_formula"
    total_params_computed: Optional[int] = None
    active_params_computed: Optional[int] = None
    kv_cache_formula: str = ""
    kv_cache_dtype: Optional[str] = None


class TrainingSpecs(BaseModel):
    """Training recipe. Every field defaults to "Not disclosed"."""

    model_config = ConfigDict(extra="ignore")

    optimizer: str = NOT_DISCLOSED
    precision: str = NOT_DISCLOSED
    schedule: str = NOT_DISCLOSED
    post_training: str = NOT_DISCLOSED
    notes: str = NOT_DISCLOSED


class SourceInfo(BaseModel):
    model_config = ConfigDict(extra="ignore")

    model_id: Optional[str] = None
    url: Optional[str] = None
    revision: Optional[str] = None
    readme_url: Optional[str] = None
    title: Optional[str] = None
    files_fetched: list[str] = Field(default_factory=list)
    # field -> sentence quoted from the source that states it (paper path)
    evidence: dict[str, str] = Field(default_factory=dict)


class ArchitectureSpec(BaseModel):
    """The compiled, verified description of one model architecture."""

    model_config = ConfigDict(extra="ignore")

    model_name: str
    source_type: SourceType
    summary: str
    metrics: Metrics
    layer_groups: list[LayerGroup]
    training_specs: TrainingSpecs
    source: SourceInfo = Field(default_factory=SourceInfo)
    generator: Generator = "deterministic"
    #: Model that wrote the prose, when an LLM produced it.
    generator_model: Optional[str] = None
    generated_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds")
    )
    warnings: list[str] = Field(default_factory=list)
    cache_hit: bool = False

    @field_validator("generator", mode="before")
    @classmethod
    def _accept_legacy_generator(cls, value: object) -> object:
        """Specs compiled while the LLM layer was MiniMax-only still load."""

        return "llm" if value == "minimax-m4" else value


# ---------------------------------------------------------------------------
# What the LLM is allowed to say (prose only - no numeric fields by design)
# ---------------------------------------------------------------------------


class NarrativeStage(BaseModel):
    model_config = ConfigDict(extra="ignore")

    key: str
    note: str = ""


class NarrativeAttention(BaseModel):
    model_config = ConfigDict(extra="ignore")

    explanation: str = ""


class NarrativeFFN(BaseModel):
    model_config = ConfigDict(extra="ignore")

    explanation: str = ""


class NarrativeGroup(BaseModel):
    model_config = ConfigDict(extra="ignore")

    id: str
    name: Optional[str] = None
    attention: Optional[NarrativeAttention] = None
    ffn: Optional[NarrativeFFN] = None
    tensor_flow: list[NarrativeStage] = Field(default_factory=list)


class NarrativeSpec(BaseModel):
    """LLM-authored prose layer over the deterministic skeleton."""

    model_config = ConfigDict(extra="ignore")

    model_name: Optional[str] = None
    summary: str = ""
    layer_groups: list[NarrativeGroup] = Field(default_factory=list)
    training_specs: TrainingSpecs = Field(default_factory=TrainingSpecs)


# ---------------------------------------------------------------------------
# Hyperparameters extracted from a paper / blog for a closed-weight model
# ---------------------------------------------------------------------------


class VisionInfo(BaseModel):
    model_config = ConfigDict(extra="ignore")

    name: str = "Vision encoder"
    num_layers: Optional[int] = None
    hidden_size: Optional[int] = None
    num_heads: Optional[int] = None
    intermediate_size: Optional[int] = None
    params: Optional[int] = None
    activation: Optional[str] = None
    norm_type: Optional[str] = None
    norm_placement: NormPlacement = "pre-norm"
    rope: Optional[str] = None
    notes: str = ""


class PaperArchConfig(BaseModel):
    """Architecture hyperparameters as reported by a paper or blog.

    Only these few numbers come from prose; every derived quantity
    (parameter counts, KV-cache bytes, tensor shapes) is computed from them
    by analyzer.py.  Each numeric field should be backed by a sentence in
    "evidence" so grounding.check_numbers can verify it against the source.
    """

    model_config = ConfigDict(extra="ignore")

    model_name: str
    hidden_size: int
    num_layers: int
    num_attention_heads: int
    num_kv_heads: Optional[int] = None
    head_dim: Optional[int] = None
    first_k_dense: Optional[int] = None
    dense_layers: list[int] = Field(default_factory=list)
    vocab_size: Optional[int] = None
    context_length: Optional[int] = None
    intermediate_size: Optional[int] = None
    expert_intermediate_size: Optional[int] = None
    num_experts: Optional[int] = None
    active_experts: Optional[int] = None
    shared_experts: Optional[int] = None
    activation: Optional[str] = None
    norm_type: Optional[str] = None
    norm_placement: NormPlacement = "pre-norm"
    rope: Optional[str] = None
    dtype: Optional[str] = None
    attention_name: Optional[str] = None
    attention_pattern: AttentionPattern = "causal"
    attention_notes: str = ""
    layer_overrides: dict[str, dict] = Field(default_factory=dict)
    vision: Optional[VisionInfo] = None
    reported_total_params: Optional[int] = None
    reported_active_params: Optional[int] = None
    source_url: Optional[str] = None
    evidence: dict[str, str] = Field(default_factory=dict)


class LLMConfig(BaseModel):
    """An OpenAI-compatible endpoint supplied with one request (bring your own key).

    The key is used for that request only: it never reaches a spec, a cache
    entry or a log line (see byok.py).
    """

    model_config = ConfigDict(extra="ignore")

    base_url: str = ""
    model: str = ""
    api_key: str = Field(default="", repr=False)


class AnalyzeRequest(BaseModel):
    model_id: Optional[str] = None
    url: Optional[str] = None
    force_refresh: bool = False
    llm: Optional[LLMConfig] = None


class LLMVerifyRequest(BaseModel):
    """Body of POST /api/llm/verify: the endpoint to try with a one-line prompt."""

    llm: LLMConfig


class LLMVerifyResult(BaseModel):
    """Answer of POST /api/llm/verify."""

    ok: bool
    model: str = ""
    #: Text the model replied with, when the call succeeded.
    reply: str = ""
    #: Why the call failed, with the key scrubbed.
    error: str = ""


class ToyDims(BaseModel):
    """Architecture dimensions, either of the real model or of its toy twin."""

    model_config = ConfigDict(extra="ignore")

    hidden_size: int
    num_heads: int
    num_kv_heads: int
    head_dim: int
    intermediate_size: int
    expert_intermediate_size: int = 0
    shared_intermediate_size: int = 0
    num_experts: int = 0
    active_experts: int = 0
    shared_experts: int = 0
    q_lora_rank: int = 0
    kv_lora_rank: int = 0
    qk_nope_head_dim: int = 0
    qk_rope_head_dim: int = 0
    v_head_dim: int = 0


class ToyHead(BaseModel):
    """One attention head of the toy block and what its weights were built to do."""

    model_config = ConfigDict(extra="ignore")

    index: int
    label: str
    planted: bool = False


class ToyTensor(BaseModel):
    """An activation tensor of the toy forward pass (row-major, rounded)."""

    model_config = ConfigDict(extra="ignore")

    key: str
    label: str
    shape: list[int]
    values: list[float]


class ToyMatrix(BaseModel):
    """A toy weight matrix, or a stack of them ([count, rows, cols])."""

    model_config = ConfigDict(extra="ignore")

    key: str
    label: str
    shape: list[int]
    values: list[float]


class ToyTrace(BaseModel):
    """Forward pass of one transformer block at toy scale (see backend/toy.py)."""

    model_config = ConfigDict(extra="ignore")

    group_id: str
    attention_kind: str
    ffn_type: FFNType
    norm_type: str
    activation: str
    rope: bool
    tokens: int
    real: ToyDims
    toy: ToyDims
    scale_note: str
    planted_note: str = ""
    heads: list[ToyHead] = Field(default_factory=list)
    tensors: list[ToyTensor] = Field(default_factory=list)
    matrices: list[ToyMatrix] = Field(default_factory=list)
    topk: list[list[int]] = Field(default_factory=list)
    topk_weights: list[list[float]] = Field(default_factory=list)


class ToyBundle(BaseModel):
    """One toy trace per transformer group of a model."""

    model_config = ConfigDict(extra="ignore")

    version: str
    model_name: str
    seed: int
    traces: list[ToyTrace] = Field(default_factory=list)


class ToyRequest(BaseModel):
    model_id: Optional[str] = None


class PresetSummary(BaseModel):
    id: str
    model_name: str
    source_type: SourceType
    description: str
    total_params: int
    active_params: int
    num_layers: int
    generator: Generator


class RegistryEntry(BaseModel):
    """One model an account saved to its registry (backend/registry.py)."""

    id: str
    model_name: str
    source_type: SourceType
    model_id: Optional[str] = None
    url: Optional[str] = None
    total_params: int
    active_params: int
    num_layers: int
    generator: Generator
    #: When the account saved it (UTC, ISO 8601).
    saved_at: str
