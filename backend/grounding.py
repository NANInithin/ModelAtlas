"""Strict grounding: every reported fact must be traceable to the source text.

Two mechanisms:

* check_evidence  - for paper/blog sources, each reported hyperparameter
  must be backed by a sentence that occurs verbatim in the source text and
  that contains the value.
* verify_quotes   - training-spec strings may embed verbatim quotes (text
  inside double quotes); each quote must occur in the source text.
  Anything else is flagged.

extract_training_specs is the no-LLM fallback: a conservative keyword
search over the model card / paper that copies the matching sentence, or
returns "Not disclosed".
"""

from __future__ import annotations

import re
from typing import Any

from .schemas import PaperArchConfig, TrainingSpecs

NUMBER_WORDS = {
    0: "zero", 1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six",
    7: "seven", 8: "eight", 9: "nine", 10: "ten", 11: "eleven", 12: "twelve",
}

EVIDENCE_FIELDS = (
    "hidden_size",
    "num_layers",
    "num_attention_heads",
    "num_kv_heads",
    "head_dim",
    "first_k_dense",
    "vocab_size",
    "context_length",
    "intermediate_size",
    "expert_intermediate_size",
    "num_experts",
    "active_experts",
    "shared_experts",
    "reported_total_params",
    "reported_active_params",
)

_EMPTY = {"", "n/a", "na", "none", "unknown", "not disclosed", "not available", "unspecified", "-"}


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def is_undisclosed(value: Any) -> bool:
    return not isinstance(value, str) or normalize(value).lower() in _EMPTY


def _number_forms(value: Any) -> list[str]:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return []
    n = int(value)
    forms = [f"{n:,}", str(n)]
    for scale, suffix in ((1e12, "T"), (1e9, "B"), (1e6, "M")):
        if n >= scale:
            forms.append(f"{n / scale:g}{suffix}")
    if n in NUMBER_WORDS:
        forms.append(NUMBER_WORDS[n])
    return forms


def check_evidence(paper: PaperArchConfig, text: str) -> list[str]:
    """Warnings for reported numbers that cannot be traced to the source."""

    haystack = normalize(text)
    warnings: list[str] = []
    for field in EVIDENCE_FIELDS:
        value = getattr(paper, field, None)
        if value in (None, 0, []) or (field == "first_k_dense" and paper.dense_layers):
            continue
        quote = paper.evidence.get(field)
        if not quote:
            warnings.append(f"Reported value '{field}' = {value} has no supporting quote in the source.")
            continue
        needle = normalize(quote)
        if needle not in haystack:
            warnings.append(f"Supporting quote for '{field}' was not found in the source text: {quote[:100]!r}")
            continue
        if not any(form in needle for form in _number_forms(value)):
            warnings.append(f"Supporting quote for '{field}' does not state the value {value}: {quote[:100]!r}")
    for field, quote in paper.evidence.items():
        if field in EVIDENCE_FIELDS or not quote:
            continue
        if normalize(quote) not in haystack:
            warnings.append(f"Supporting quote for '{field}' was not found in the source text: {quote[:100]!r}")
    return warnings


_QUOTE_RE = re.compile(r"[\"\u201c]([^\"\u201d]{12,})[\"\u201d]")


def verify_quotes(field: str, value: str, text: str) -> list[str]:
    """Flag a training-spec string whose quoted fragments are not in the source."""

    if is_undisclosed(value):
        return []
    haystack = normalize(text)
    fragments = _QUOTE_RE.findall(value) or [value]
    warnings: list[str] = []
    for fragment in fragments:
        needle = normalize(fragment)
        if len(needle) < 12:
            continue
        if needle not in haystack:
            warnings.append(
                f"Training spec '{field}' is not supported verbatim by the source text: {fragment[:100]!r}"
            )
    return warnings


# ---------------------------------------------------------------------------
# no-LLM fallback extraction
# ---------------------------------------------------------------------------

SPEC_PATTERNS: dict[str, list[str]] = {
    "optimizer": [
        r"\bAdamW\b", r"\bMuon\b", r"\bAdam\b", r"\bLion\b", r"\bSGD\b", r"\bAdafactor\b", r"\bLAMB\b",
    ],
    "precision": [
        r"\bbf16\b", r"\bbfloat16\b", r"\bfp16\b", r"\bfloat16\b", r"\bfp8\b", r"\bfloat8\b",
        r"\bfp4\b", r"\bnvfp4\b", r"mixed[- ]precision", r"FP32 master weights",
    ],
    "schedule": [
        r"cosine (?:decay|annealing|schedule)", r"warmup[- ]stable[- ]decay", r"\bWSD\b", r"linear decay",
        r"learning[- ]rate schedule", r"constant learning rate", r"peak learning rate",
    ],
    "post_training": [
        r"\bSFT\b", r"supervised fine-?tuning", r"\bRLHF\b", r"\bDPO\b", r"\bGRPO\b", r"\bPPO\b", r"\bRLVR\b",
        r"reinforcement learning", r"on-policy distillation", r"post-?training", r"instruction tuning",
    ],
}
_CONTEXT_RE = re.compile(
    r"train|fine-?tun|optimi[sz]|learning rate|precision|epoch|pretrain|pre-train|post-?train|checkpoint|stage",
    re.I,
)


_LIST_RE = re.compile(r"^\s*(?:[-*+\u2022]|\d+[.)])\s+")


def _is_heading(sentence: str) -> bool:
    """True for "Label: short value" lines that carry no real sentence."""

    for index, char in enumerate(sentence):
        if char != ":":
            continue
        head = sentence[:index].split()
        tail = sentence[index + 1 :].strip()
        if len(head) <= 4 and len(tail) < 40:
            return True
    return False


def _sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"(\[])|\n+", text or "")
    out: list[str] = []
    for part in parts:
        sentence = _LIST_RE.sub("", part.strip())
        if not sentence or sentence.startswith(("#", "|")):
            continue
        if len(sentence.split()) < 5 or _is_heading(sentence):
            continue
        out.append(sentence)
    return out


def _clip(sentence: str, position: int, width: int = 260) -> str:
    if len(sentence) <= width:
        return sentence
    start = max(0, position - width // 3)
    snippet = sentence[start : start + width].strip()
    return ("..." if start > 0 else "") + snippet + ("..." if start + width < len(sentence) else "")


def extract_training_specs(text: str, window: int = 1) -> TrainingSpecs:
    """Keyword-search a model card / paper for training facts.

    Only sentences that match a known term and sit in a training context are
    used; the sentence is copied, not paraphrased.  Everything else stays
    "Not disclosed".
    """

    sentences = _sentences(text)
    specs = TrainingSpecs()
    found: list[str] = []
    for field, patterns in SPEC_PATTERNS.items():
        for i, sentence in enumerate(sentences):
            match = next((m for p in patterns if (m := re.search(p, sentence, re.I))), None)
            if match is None:
                continue
            context = " ".join(sentences[max(0, i - window) : i + window + 1])
            if not _CONTEXT_RE.search(context):
                continue
            setattr(specs, field, f"{match.group(0)}: {_clip(sentence, match.start())}")
            found.append(field)
            break
    if found:
        specs.notes = (
            "Extracted by keyword search from the source text (no LLM); check the original before relying on it."
        )
    return specs
