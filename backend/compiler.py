"""LLM compiler: prose over the deterministic skeleton.

The LLM never produces numbers.  It receives the verified ArchitectureSpec
skeleton (every parameter count, shape and KV-cache byte already computed
by analyzer.py) plus the source text, and returns a NarrativeSpec: summary,
per-group explanations, per-stage notes and the training recipe.
merge_narrative() then copies only those prose fields onto the skeleton.

For closed-weight models described by a paper or blog, the LLM does extract
a handful of hyperparameters (PaperArchConfig).  Each one must be backed by
a verbatim sentence in the source text; analyzer.py computes everything
else from them.

The provider is any OpenAI-compatible chat completions endpoint, selected by
LLM_BASE_URL / LLM_MODEL (see config.py).  Without one the Hugging Face path
still works end to end: explanations come from templates and training specs
from a keyword search.

A caller may also send an endpoint with a request (bring your own key, see
byok.py).  It takes precedence over the server configuration and its key is
used for that request only.
"""

from __future__ import annotations

import ast
import json
import re
from typing import Any, Optional

from pydantic import ValidationError

from . import config as settings
from .analyzer import analyze, format_layer_ranges
from .byok import EndpointError, describe_error, http_client, redact, validate_endpoint
from .errors import ExtractionError
from .grounding import check_evidence, extract_training_specs, is_undisclosed, verify_quotes
from .ingestor import fetch_hf_metadata, fetch_url_text, select_relevant_chunks
from .schemas import (
    ArchitectureSpec,
    LLMConfig,
    NarrativeGroup,
    NarrativeSpec,
    PaperArchConfig,
    SourceInfo,
    TrainingSpecs,
)

ARCH_KEYWORDS = (
    "hidden size", "hidden_size", "layers", "attention heads", "query heads", "kv head", "key-value head",
    "head dimension", "head dim", "experts", "routing", "top-", "intermediate", "vocab", "context window",
    "context length", "rope", "rotary", "yarn", "rmsnorm", "layernorm", "swiglu", "gelu", "silu",
    "parameters", "vision", "vit", "encoder", "mla", "kv cache", "kv-cache", "sparse attention",
    "sliding window", "linear attention", "index branch", "main branch", "shared expert", "activation",
)
TRAINING_KEYWORDS = (
    "optimizer", "adamw", "muon", "learning rate", "warmup", "cosine", "schedule", "weight decay",
    "batch size", "precision", "bf16", "bfloat16", "fp8", "fp4", "fp16", "quantization", "tokens",
    "pre-training", "pretraining", "mid-training", "post-training", "sft", "supervised fine",
    "reinforcement learning", "rlhf", "dpo", "grpo", "distillation", "epochs", "training stage",
    "sequence length", "compute budget",
)

NARRATIVE_SYSTEM = """You are a precise ML architecture analyst writing for an interactive architecture atlas.
You receive (1) a VERIFIED skeleton of one model architecture, in which every number has already been computed from config.json / the safetensors index, and (2) source text (a model card and/or a paper excerpt).

Rules:
- Reply with ONE JSON object and nothing else. No markdown fences, no commentary.
- The skeleton's numbers are authoritative. Never contradict, replace or "correct" them; refer to them in prose only.
- Explanations must be specific to this model and explain the mechanism and why it matters for compute or memory: 2-4 sentences each. Do not write generic textbook filler.
- Training details (optimizer, precision, schedule, post_training) must come ONLY from the source text. If the source does not state a field, set it to "Not disclosed". Never guess from general knowledge. When you do state a detail, include a short verbatim quote from the source in double quotes inside the string.
- Use the group ids and tensor-flow keys exactly as they appear in the skeleton."""

EXTRACTION_SYSTEM = """You extract architecture hyperparameters from a technical report or blog post.
Reply with ONE JSON object and nothing else.
Only report numbers that the text states explicitly. Never infer, estimate or compute a value. If a field is not stated, use null.
For every numeric field you fill, add an entry to "evidence" whose key is the field name and whose value is a sentence copied VERBATIM from the text that states it."""

_FENCE_RE = re.compile(r"\x60{3}(?:json)?\s*(.*?)\x60{3}", re.S | re.I)


# ---------------------------------------------------------------------------
# JSON repair
# ---------------------------------------------------------------------------


def _strip_fences(text: str) -> str:
    match = _FENCE_RE.search(text)
    return match.group(1) if match else text


def _balanced_object(text: str) -> Optional[str]:
    start = text.find("{")
    if start < 0:
        return None
    depth = 0
    in_string = False
    escaped = False
    for i in range(start, len(text)):
        char = text[i]
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char in "{[":
            depth += 1
        elif char in "}]":
            depth -= 1
            if depth == 0:
                return text[start : i + 1]
    return None


def _complete(text: str) -> str:
    """Close a JSON object that was cut off by the token limit."""

    stack: list[str] = []
    in_string = False
    escaped = False
    for char in text:
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char == "{":
            stack.append("}")
        elif char == "[":
            stack.append("]")
        elif char in "}]" and stack:
            stack.pop()
    out = text
    if escaped:
        out = out[:-1]
    if in_string:
        out += '"'
    out = re.sub(r",\s*$", "", out.rstrip())
    out = re.sub(r'"[^"]*"\s*:\s*$', "", out)
    return out + "".join(reversed(stack))


def loads_lenient(raw: str) -> Any:
    """Parse LLM output as JSON, repairing the usual damage.

    Handles code fences, prose around the object, trailing commas, control
    characters, single-quoted Python-style literals and truncation.
    Returns None when nothing usable is left.
    """

    base = _strip_fences(raw or "").strip()
    candidates = [base]
    balanced = _balanced_object(base)
    if balanced:
        candidates.append(balanced)
    for candidate in list(candidates):
        cleaned = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", candidate)
        cleaned = re.sub(r",\s*([}\]])", r"\1", cleaned)
        if cleaned != candidate:
            candidates.append(cleaned)
        if not cleaned.rstrip().endswith("}"):
            candidates.append(_complete(cleaned))
    for candidate in candidates:
        try:
            return json.loads(candidate)
        except (json.JSONDecodeError, TypeError):
            pass
        try:
            value = ast.literal_eval(candidate)
        except (ValueError, SyntaxError, MemoryError, RecursionError):
            continue
        if isinstance(value, dict):
            return value
    return None


def parse_narrative(raw: str) -> NarrativeSpec:
    """Validate an LLM reply as NarrativeSpec, salvaging the parts that fit."""

    obj = loads_lenient(raw)
    if not isinstance(obj, dict):
        raise ValueError("no JSON object found in the model reply")
    try:
        return NarrativeSpec.model_validate(obj)
    except ValidationError:
        pass
    data: dict[str, Any] = {}
    for key in ("model_name", "summary"):
        if isinstance(obj.get(key), str):
            data[key] = obj[key]
    groups: list[NarrativeGroup] = []
    for item in obj.get("layer_groups") or []:
        try:
            groups.append(NarrativeGroup.model_validate(item))
        except ValidationError:
            continue
    data["layer_groups"] = groups
    training = obj.get("training_specs")
    if isinstance(training, dict):
        cleaned = {k: v for k, v in training.items() if isinstance(v, str)}
        data["training_specs"] = TrainingSpecs.model_validate(cleaned)
    return NarrativeSpec.model_validate(data)


def _as_int(value: Any) -> Any:
    if isinstance(value, str):
        cleaned = value.replace(",", "").replace("_", "").strip()
        if re.fullmatch(r"-?\d+", cleaned):
            return int(cleaned)
    return value


def parse_paper_config(raw: str) -> Optional[PaperArchConfig]:
    """Validate an LLM reply as PaperArchConfig; None if it is unusable."""

    obj = loads_lenient(raw)
    if not isinstance(obj, dict):
        return None
    for key in (
        "hidden_size", "num_layers", "num_attention_heads", "num_kv_heads", "head_dim", "first_k_dense",
        "vocab_size", "context_length", "intermediate_size", "expert_intermediate_size", "num_experts",
        "active_experts", "shared_experts", "reported_total_params", "reported_active_params",
    ):
        if key in obj:
            obj[key] = _as_int(obj[key])
    evidence = obj.get("evidence")
    if isinstance(evidence, dict):
        obj["evidence"] = {str(k): str(v) for k, v in evidence.items() if isinstance(v, str)}
    try:
        paper = PaperArchConfig.model_validate(obj)
    except ValidationError:
        return None
    if paper.hidden_size <= 0 or paper.num_layers <= 0 or paper.num_attention_heads <= 0:
        return None
    return paper


# ---------------------------------------------------------------------------
# LLM call
# ---------------------------------------------------------------------------


def llm_configured(llm: Optional[LLMConfig] = None) -> bool:
    """True when an endpoint supplied with the request, or the server's own, can be used."""

    if llm is not None:
        return bool(llm.base_url.strip() and llm.model.strip())
    return settings.llm_configured()


def llm_model(llm: Optional[LLMConfig] = None) -> str:
    """Model id of an endpoint supplied with the request, or of the server's."""

    return llm.model.strip() if llm is not None and llm.model.strip() else settings.LLM_MODEL


def make_client(
    llm: Optional[LLMConfig] = None,
    *,
    timeout: Optional[float] = None,
    max_retries: Optional[int] = None,
) -> Any:
    """Client for the server's endpoint, or for one supplied with the request."""

    if llm is not None:
        base_url = validate_endpoint(llm.base_url)
        if not llm.model.strip():
            raise EndpointError("Provide the model id for the LLM endpoint.")
        from openai import OpenAI

        seconds = timeout or settings.LLM_TIMEOUT
        kwargs: dict[str, Any] = {
            "base_url": base_url,
            # Keyless servers ignore the header, but the SDK wants a value.
            "api_key": llm.api_key.strip() or "not-needed",
            "timeout": seconds,
            # Redirects are not followed: a public host must not bounce the
            # request to an address inside the server's network.
            "http_client": http_client(seconds),
        }
        if max_retries is not None:
            kwargs["max_retries"] = max_retries
        return OpenAI(**kwargs)

    if not settings.llm_configured():
        raise ExtractionError(
            "The LLM is not configured. Set LLM_BASE_URL and LLM_MODEL in .env (plus LLM_API_KEY for "
            "hosted providers) to enable the narrative and paper extraction."
        )
    from openai import OpenAI

    return OpenAI(
        base_url=settings.LLM_BASE_URL,
        # Keyless local servers ignore the header, but the SDK wants a value.
        api_key=settings.LLM_API_KEY or "not-needed",
        timeout=settings.LLM_TIMEOUT,
    )


def _response_text(response: Any) -> str:
    """Assistant text, tolerating the shapes different providers return."""

    try:
        message = response.choices[0].message
    except (AttributeError, IndexError, TypeError):
        return ""
    content = getattr(message, "content", None)
    if isinstance(content, list):  # content parts: [{"type": "text", "text": ...}]
        content = "".join(
            part.get("text", "") if isinstance(part, dict) else getattr(part, "text", "") for part in content
        )
    if isinstance(content, str) and content.strip():
        return content
    # Reasoning models sometimes leave "content" empty and answer in a side field.
    for field in ("reasoning_content", "reasoning"):
        value = getattr(message, field, None)
        if isinstance(value, str) and value.strip():
            return value
    return ""


# Optional request parameters, with the words a server uses when it refuses one.
_OPTIONAL_PARAMS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("response_format", ("response_format", "json_object")),
    ("reasoning_effort", ("reasoning_effort",)),
    ("max_completion_tokens", ("max_completion_tokens",)),
    ("temperature", ("temperature",)),
)
_REJECTION_WORDS = (
    "unsupported",
    "unknown parameter",
    "unrecognized",
    "not supported",
    "invalid parameter",
    "unexpected",
)


def _rejected_parameter(exc: Exception) -> Optional[str]:
    """Name of the optional parameter a server refused, if that is why the call failed."""

    text = str(exc).lower()
    if not any(word in text for word in _REJECTION_WORDS):
        return None
    for name, hints in _OPTIONAL_PARAMS:
        if any(hint in text for hint in hints):
            return name
    return None


def chat(
    client: Any,
    messages: list[dict[str, str]],
    *,
    max_tokens: int = 8192,
    model: Optional[str] = None,
    allow_empty: bool = False,
) -> str:
    """One chat completion against any OpenAI-compatible endpoint.

    Providers differ in which optional parameters they accept, so the call
    starts with the richest request and drops what the server rejects:
    response_format (JSON mode), reasoning_effort, max_completion_tokens
    (replaced by max_tokens) and temperature.

    model overrides the server's model (an endpoint supplied with the
    request).  allow_empty returns "" instead of failing when the provider
    answers with no text, which some reasoning models do on short prompts.
    """

    params: dict[str, Any] = {
        "model": model or settings.LLM_MODEL,
        "messages": messages,
        "max_completion_tokens": max_tokens,
        "temperature": 0.2,
    }
    if settings.LLM_REASONING_EFFORT:
        params["reasoning_effort"] = settings.LLM_REASONING_EFFORT

    mode = settings.LLM_JSON_MODE
    use_json = mode != "off"
    dropped: set[str] = set()
    last_error: Optional[Exception] = None
    empty_reply = False

    for _ in range(len(_OPTIONAL_PARAMS) + 2):
        kwargs = dict(params)
        if use_json:
            kwargs["response_format"] = {"type": "json_object"}
        try:
            response = client.chat.completions.create(**kwargs)
        except TypeError:  # a test double that does not accept response_format
            if not use_json:
                raise
            use_json = False
            continue
        except Exception as exc:
            name = _rejected_parameter(exc)
            if name is None or name in dropped:
                raise
            dropped.add(name)
            last_error = exc
            if name == "response_format":
                use_json = False
            elif name == "max_completion_tokens":
                params.pop("max_completion_tokens", None)
                params["max_tokens"] = max_tokens
            else:
                params.pop(name, None)
            continue
        text = _response_text(response)
        if text.strip():
            return text
        empty_reply = True
        last_error = ExtractionError("the model returned an empty reply")
        if use_json and mode == "auto":  # JSON mode can silence some providers
            use_json = False
            continue
        break
    if allow_empty and empty_reply:
        return ""
    raise ExtractionError(f"LLM call failed: {last_error}")


# ---------------------------------------------------------------------------
# prompts
# ---------------------------------------------------------------------------


def skeleton_for_prompt(spec: ArchitectureSpec) -> dict[str, Any]:
    """Compact, number-complete view of the skeleton for the LLM."""

    return {
        "model_name": spec.model_name,
        "source_type": spec.source_type,
        "metrics": spec.metrics.model_dump(exclude_none=True),
        "layer_groups": [
            {
                "id": group.id,
                "name": group.name,
                "layers": format_layer_ranges(group.layer_indices) or None,
                "block_type": group.block_type,
                "attention": group.attention.model_dump(exclude_none=True),
                "ffn": group.ffn.model_dump(exclude_none=True),
                "norm": group.norm.model_dump(),
                "param_count": group.param_count,
                "active_param_count": group.active_param_count,
                "tensor_flow": [
                    {"key": stage.key, "stage": stage.stage, "input_shape": stage.input_shape, "output_shape": stage.output_shape}
                    for stage in group.tensor_flow
                ],
            }
            for group in spec.layer_groups
        ],
    }


def build_narrative_messages(spec: ArchitectureSpec, texts: dict[str, str]) -> list[dict[str, str]]:
    sources = "\n\n".join(f"### {label}\n{text}" for label, text in texts.items() if text.strip())
    shape = {
        "summary": "3-4 sentences describing the architecture and what makes it distinctive",
        "layer_groups": [
            {
                "id": "group id from the skeleton",
                "attention": {"explanation": "2-4 sentences"},
                "ffn": {"explanation": "2-4 sentences"},
                "tensor_flow": [{"key": "stage key from the skeleton", "note": "one short sentence"}],
            }
        ],
        "training_specs": {
            "optimizer": "from the source text, with a short verbatim quote, or 'Not disclosed'",
            "precision": "...",
            "schedule": "...",
            "post_training": "...",
            "notes": "any other training facts stated by the source, or 'Not disclosed'",
        },
    }
    user = (
        f"MODEL: {spec.model_name}\n\n"
        "VERIFIED SKELETON (JSON):\n"
        + json.dumps(skeleton_for_prompt(spec), indent=1, ensure_ascii=False)
        + "\n\nSOURCE TEXT:\n"
        + (sources or "(no source text was provided)")
        + "\n\nReturn a JSON object with exactly this shape:\n"
        + json.dumps(shape, indent=1, ensure_ascii=False)
    )
    return [{"role": "system", "content": NARRATIVE_SYSTEM}, {"role": "user", "content": user}]


def build_extraction_messages(title: str, url: str, text: str) -> list[dict[str, str]]:
    shape = {
        "model_name": "string",
        "hidden_size": "int",
        "num_layers": "int (transformer layers)",
        "num_attention_heads": "int (query heads)",
        "num_kv_heads": "int or null",
        "head_dim": "int or null",
        "first_k_dense": "int or null (how many leading layers use a dense FFN instead of MoE)",
        "vocab_size": "int or null",
        "context_length": "int or null",
        "intermediate_size": "int or null (dense FFN width)",
        "expert_intermediate_size": "int or null (MoE expert FFN width)",
        "num_experts": "int or null (routed experts per MoE layer)",
        "active_experts": "int or null (experts per token)",
        "shared_experts": "int or null (always-on experts)",
        "activation": "SwiGLU | GELU | SiLU | ReLU | null",
        "norm_type": "RMSNorm | LayerNorm | null",
        "norm_placement": "pre-norm | post-norm",
        "rope": "short description of the positional encoding, or null",
        "dtype": "bf16 | fp16 | fp8 | fp4 | null (precision of the KV cache / attention)",
        "attention_name": "e.g. 'GQA', 'MLA', or the name the report gives the attention",
        "attention_pattern": "causal | sliding_window | sparse | full | linear",
        "attention_notes": "1-2 sentences with the attention details the text states",
        "reported_total_params": "int or null",
        "reported_active_params": "int or null",
        "vision": {
            "name": "string",
            "num_layers": "int or null",
            "params": "int or null",
            "activation": "string or null",
            "norm_type": "string or null",
            "rope": "string or null",
            "notes": "one sentence",
        },
        "evidence": {"field_name": "verbatim sentence from the text that states this value"},
    }
    user = (
        f"SOURCE: {title or url}\nURL: {url}\n\nTEXT EXCERPT:\n{text}\n\n"
        "Return a JSON object with exactly these keys:\n" + json.dumps(shape, indent=1, ensure_ascii=False)
    )
    return [{"role": "system", "content": EXTRACTION_SYSTEM}, {"role": "user", "content": user}]


# ---------------------------------------------------------------------------
# merge
# ---------------------------------------------------------------------------


def merge_narrative(skeleton: ArchitectureSpec, narrative: NarrativeSpec) -> ArchitectureSpec:
    """Copy prose from the LLM onto the skeleton.  Numbers are never touched."""

    by_id = {group.id: group for group in narrative.layer_groups}
    for group in skeleton.layer_groups:
        incoming = by_id.get(group.id)
        if incoming is None:
            continue
        if incoming.attention and incoming.attention.explanation.strip():
            group.attention.explanation = incoming.attention.explanation.strip()
        if incoming.ffn and incoming.ffn.explanation.strip():
            group.ffn.explanation = incoming.ffn.explanation.strip()
        notes = {stage.key: stage.note.strip() for stage in incoming.tensor_flow if stage.note.strip()}
        for stage in group.tensor_flow:
            if stage.key in notes:
                stage.note = notes[stage.key]
    if narrative.summary.strip():
        skeleton.summary = narrative.summary.strip()
    skeleton.training_specs = narrative.training_specs
    return skeleton


# ---------------------------------------------------------------------------
# enrichment
# ---------------------------------------------------------------------------


def enrich(
    spec: ArchitectureSpec,
    texts: dict[str, str],
    *,
    full_text: str = "",
    client: Any = None,
    llm: Optional[LLMConfig] = None,
) -> ArchitectureSpec:
    """Add LLM prose and grounded training specs to a skeleton.

    llm is an endpoint supplied with the request (bring your own key); it
    takes precedence over the server configuration.  Falls back to the
    deterministic skeleton (templates + keyword search) when no LLM endpoint
    is configured or the call fails.
    """

    # Quotes are verified against the complete source, not the excerpt sent to the model.
    combined = full_text or "\n\n".join(texts.values())
    model = llm_model(llm)
    secret = llm.api_key.strip() if llm is not None else ""
    if client is None and not llm_configured(llm):
        spec.warnings.append(
            "No LLM endpoint is configured (LLM_BASE_URL / LLM_MODEL, or a key in the settings panel): "
            "explanations come from templates and training specs from a keyword search of the source text."
        )
        return spec

    messages = build_narrative_messages(spec, texts)
    narrative: Optional[NarrativeSpec] = None
    try:
        llm_client = client or make_client(llm)
        raw = chat(llm_client, messages, model=model)
        try:
            narrative = parse_narrative(raw)
        except ValueError as exc:
            repair = messages + [
                {"role": "assistant", "content": raw[:2000]},
                {
                    "role": "user",
                    "content": f"That reply could not be parsed ({exc}). Reply with the corrected JSON object only.",
                },
            ]
            narrative = parse_narrative(chat(llm_client, repair, model=model))
    except Exception as exc:
        # Provider errors often echo the key: scrub it before the text is stored and shown.
        detail = redact(describe_error(exc), secret)[:160]
        spec.warnings.append(f"LLM narrative unavailable ({detail}); using deterministic templates.")
        return spec

    if narrative is None:
        spec.warnings.append("The model returned unusable JSON; using deterministic templates.")
        return spec

    for field in ("optimizer", "precision", "schedule", "post_training", "notes"):
        value = getattr(narrative.training_specs, field)
        for warning in verify_quotes(field, value, combined):
            spec.warnings.append(warning)
            setattr(narrative.training_specs, field, "Not disclosed")
    spec = merge_narrative(spec, narrative)
    spec.generator = "llm"
    spec.generator_model = model or None
    return spec


# ---------------------------------------------------------------------------
# public entry points
# ---------------------------------------------------------------------------


def compile_hf(
    model_id: str, *, client: Any = None, force: bool = False, llm: Optional[LLMConfig] = None
) -> ArchitectureSpec:
    """Compile a Hugging Face repository: config.json + index -> spec."""

    bundle = fetch_hf_metadata(model_id, force=force)
    source = SourceInfo(
        model_id=model_id,
        revision=bundle.revision,
        readme_url=f"https://huggingface.co/{model_id}",
        files_fetched=bundle.fetched,
    )
    spec = analyze(bundle.config, bundle.index, model_name=model_id, source_type="huggingface", source=source)
    spec.warnings.extend(bundle.warnings)
    spec.training_specs = extract_training_specs(bundle.readme)
    texts = {"Model card (README.md)": select_relevant_chunks(bundle.readme, TRAINING_KEYWORDS, 16000)}
    return enrich(spec, texts, full_text=bundle.readme, client=client, llm=llm)


def compile_paper(
    url: str, *, client: Any = None, force: bool = False, llm: Optional[LLMConfig] = None
) -> ArchitectureSpec:
    """Compile a closed-weight model from its paper / blog URL."""

    if client is None and not llm_configured(llm):
        raise ExtractionError(
            "Extracting architecture hyperparameters from a paper or blog needs an LLM endpoint. Add your "
            "own key in the settings panel (base URL, model, key), or set LLM_BASE_URL and LLM_MODEL in "
            ".env on the server, or analyse a Hugging Face model id instead (config.json needs no LLM)."
        )
    bundle = fetch_url_text(url, force=force)
    llm_client = client or make_client(llm)
    arch_text = select_relevant_chunks(bundle.text, ARCH_KEYWORDS, 60000)
    paper = parse_paper_config(
        chat(
            llm_client,
            build_extraction_messages(bundle.title, bundle.final_url, arch_text),
            max_tokens=4096,
            model=llm_model(llm),
        )
    )
    if paper is None:
        raise ExtractionError(
            "The model could not extract a usable architecture (hidden size, layer count, attention heads) "
            "from this URL."
        )
    paper.source_url = bundle.url
    grounding_warnings = check_evidence(paper, bundle.text)
    source = SourceInfo(url=bundle.url, title=bundle.title, evidence=paper.evidence)
    spec = analyze(paper=paper, model_name=paper.model_name, source_type="paper_url", source=source)
    spec.warnings = grounding_warnings + spec.warnings
    spec.training_specs = extract_training_specs(bundle.text)
    texts = {"Technical report / blog": select_relevant_chunks(bundle.text, TRAINING_KEYWORDS, 30000)}
    return enrich(spec, texts, full_text=bundle.text, client=llm_client, llm=llm)


def compile_hybrid(
    model_id: str, url: str, *, client: Any = None, force: bool = False, llm: Optional[LLMConfig] = None
) -> ArchitectureSpec:
    """Hugging Face math + a paper / blog for training specs and narrative."""

    bundle = fetch_hf_metadata(model_id, force=force)
    page = fetch_url_text(url, force=force)
    source = SourceInfo(
        model_id=model_id,
        revision=bundle.revision,
        readme_url=f"https://huggingface.co/{model_id}",
        url=page.url,
        title=page.title,
        files_fetched=bundle.fetched,
    )
    spec = analyze(bundle.config, bundle.index, model_name=model_id, source_type="hybrid", source=source)
    spec.warnings.extend(bundle.warnings)
    spec.training_specs = extract_training_specs(page.text + "\n\n" + bundle.readme)
    texts = {
        "Model card (README.md)": select_relevant_chunks(bundle.readme, TRAINING_KEYWORDS, 12000),
        "Technical report / blog": select_relevant_chunks(page.text, TRAINING_KEYWORDS, 24000),
    }
    return enrich(spec, texts, full_text=page.text + "\n\n" + bundle.readme, client=client, llm=llm)


def compile_spec(
    model_id: Optional[str] = None,
    url: Optional[str] = None,
    *,
    client: Any = None,
    force: bool = False,
    llm: Optional[LLMConfig] = None,
) -> ArchitectureSpec:
    if model_id and url:
        return compile_hybrid(model_id, url, client=client, force=force, llm=llm)
    if model_id:
        return compile_hf(model_id, client=client, force=force, llm=llm)
    if url:
        return compile_paper(url, client=client, force=force, llm=llm)
    raise ValueError("Provide a Hugging Face model id and/or a paper / blog URL.")
