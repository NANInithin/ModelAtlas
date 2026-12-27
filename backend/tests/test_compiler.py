"""LLM compiler: JSON repair, prose merge, grounding, provider fallbacks."""

from __future__ import annotations

import json
from types import SimpleNamespace

import httpx
import pytest

from backend import compiler, config as settings
from backend.analyzer import analyze
from backend.byok import EndpointError
from backend.errors import ExtractionError
from backend.ingestor import UrlBundle
from backend.schemas import ArchitectureSpec, LLMConfig, NarrativeSpec, TrainingSpecs

FENCE = chr(96) * 3

NARRATIVE = {
    "summary": "A compact MoE transformer.",
    "layer_groups": [
        {
            "id": "layers_0_1",
            "attention": {"explanation": "Grouped-query attention shares KV heads."},
            "ffn": {"explanation": "Four experts, two active."},
            "tensor_flow": [{"key": "router", "note": "top-2 of 4"}],
        }
    ],
    "training_specs": {
        "optimizer": "Muon (\"We train with Muon\")",
        "precision": "Not disclosed",
        "schedule": "Not disclosed",
        "post_training": "Not disclosed",
        "notes": "Not disclosed",
    },
}
SOURCE = "Model card. We train with Muon and nothing else is said about precision."


class FakeCompletions:
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls: list[dict] = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        message = SimpleNamespace(content=reply, reasoning_content=None)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])


class FakeClient:
    def __init__(self, replies):
        self.completions = FakeCompletions(replies)
        self.chat = SimpleNamespace(completions=self.completions)


def moe_spec(tiny_config):
    cfg = dict(tiny_config, num_experts=4, num_experts_per_tok=2, moe_intermediate_size=16, decoder_sparse_step=1)
    return analyze(cfg, model_name="tiny-moe")


# ---------------------------------------------------------------------------
# JSON repair
# ---------------------------------------------------------------------------


def test_loads_lenient_repairs_common_damage():
    good = json.dumps(NARRATIVE)
    assert compiler.loads_lenient(good)["summary"] == "A compact MoE transformer."
    assert compiler.loads_lenient("Sure!\n" + FENCE + "json\n" + good + "\n" + FENCE + "\nDone.")["summary"]
    assert compiler.loads_lenient('{"a": 1,}') == {"a": 1}
    assert compiler.loads_lenient("{'a': True, 'b': None}") == {"a": True, "b": None}
    truncated = compiler.loads_lenient('{"summary": "cut off mid str')
    assert truncated == {"summary": "cut off mid str"}
    assert compiler.loads_lenient("I cannot help with that.") is None


def test_parse_narrative_salvages_valid_parts():
    raw = json.dumps({"summary": "kept", "layer_groups": "oops", "training_specs": {"optimizer": 5}})
    narrative = compiler.parse_narrative(raw)
    assert narrative.summary == "kept"
    assert narrative.layer_groups == []
    assert narrative.training_specs.optimizer == "Not disclosed"


def test_parse_paper_config_coerces_numbers_and_rejects_incomplete():
    paper = compiler.parse_paper_config(
        '{"model_name": "X", "hidden_size": "7,168", "num_layers": 68, "num_attention_heads": "128"}'
    )
    assert (paper.hidden_size, paper.num_layers, paper.num_attention_heads) == (7168, 68, 128)
    assert compiler.parse_paper_config('{"model_name": "X"}') is None


# ---------------------------------------------------------------------------
# merge: prose only, numbers untouched
# ---------------------------------------------------------------------------


def test_merge_applies_prose_and_never_changes_numbers(tiny_config):
    spec = moe_spec(tiny_config)
    before = spec.model_dump()
    narrative = NarrativeSpec.model_validate(
        {
            "summary": "New summary.",
            "layer_groups": [
                {
                    "id": "layers_0_1",
                    "name": "LLM says 999 layers and 1e99 params",
                    "attention": {"explanation": "Attention prose."},
                    "ffn": {"explanation": "FFN prose."},
                    "tensor_flow": [{"key": "router", "note": "router note"}, {"key": "nope", "note": "ignored"}],
                }
            ],
        }
    )
    merged = compiler.merge_narrative(spec, narrative)
    after = merged.model_dump()
    assert merged.summary == "New summary."
    assert merged.layer_groups[1].attention.explanation == "Attention prose."
    assert merged.layer_groups[1].ffn.explanation == "FFN prose."
    assert next(s for s in merged.layer_groups[1].tensor_flow if s.key == "router").note == "router note"
    # names and every numeric field are unchanged
    assert [g.name for g in merged.layer_groups] == [g.name for g in spec.layer_groups]
    assert after["metrics"] == before["metrics"]
    assert [g.param_count for g in merged.layer_groups] == [g.param_count for g in spec.layer_groups]
    assert [g.layer_indices for g in merged.layer_groups] == [g.layer_indices for g in spec.layer_groups]


# ---------------------------------------------------------------------------
# enrich
# ---------------------------------------------------------------------------


def test_enrich_with_valid_reply(tiny_config):
    spec = moe_spec(tiny_config)
    client = FakeClient([json.dumps(NARRATIVE)])
    out = compiler.enrich(spec, {"Model card": SOURCE}, client=client)
    assert out.generator == "llm"
    assert out.summary == "A compact MoE transformer."
    assert out.training_specs.optimizer == 'Muon ("We train with Muon")'
    assert len(client.completions.calls) == 1
    prompt = client.completions.calls[0]["messages"][-1]["content"]
    assert "VERIFIED SKELETON" in prompt and '"total_params"' in prompt


def test_enrich_accepts_fenced_json(tiny_config):
    client = FakeClient([FENCE + "json\n" + json.dumps(NARRATIVE) + "\n" + FENCE])
    out = compiler.enrich(moe_spec(tiny_config), {"Model card": SOURCE}, client=client)
    assert out.generator == "llm"


def test_enrich_retries_once_on_unparsable_reply(tiny_config):
    client = FakeClient(["I am afraid I cannot output JSON.", json.dumps(NARRATIVE)])
    out = compiler.enrich(moe_spec(tiny_config), {"Model card": SOURCE}, client=client)
    assert out.generator == "llm"
    assert len(client.completions.calls) == 2
    assert "corrected JSON" in client.completions.calls[1]["messages"][-1]["content"]


def test_enrich_falls_back_when_the_model_fails(tiny_config):
    spec = moe_spec(tiny_config)
    before = spec.model_dump()
    client = FakeClient([RuntimeError("upstream 503")])
    out = compiler.enrich(spec, {"Model card": SOURCE}, client=client)
    assert out.generator == "deterministic"
    assert any("narrative unavailable" in w for w in out.warnings)
    assert out.model_dump()["metrics"] == before["metrics"]


def test_training_spec_not_supported_by_the_source_is_dropped(tiny_config):
    narrative = json.loads(json.dumps(NARRATIVE))
    narrative["training_specs"]["optimizer"] = "AdamW with a cosine schedule we never mentioned"
    out = compiler.enrich(moe_spec(tiny_config), {"Model card": SOURCE}, client=FakeClient([json.dumps(narrative)]))
    assert out.training_specs.optimizer == "Not disclosed"
    assert any("not supported verbatim" in w for w in out.warnings)


def test_without_an_llm_enrich_is_a_no_op(tiny_config, monkeypatch):
    monkeypatch.setattr(settings, "LLM_BASE_URL", "")
    monkeypatch.setattr(settings, "LLM_MODEL", "")
    spec = moe_spec(tiny_config)
    out = compiler.enrich(spec, {"Model card": SOURCE})
    assert out.generator == "deterministic"
    assert any("No LLM endpoint is configured" in w for w in out.warnings)


# ---------------------------------------------------------------------------
# paper path
# ---------------------------------------------------------------------------

PAPER_TEXT = (
    "MiniMax-M4 is a Mixture-of-Experts model with 2.74T total parameters, 66B active parameters per token, "
    "and a 1M-token context window. M4 has a hidden size of 7,168 and comprises 68 layers, of which the first "
    "four are dense layers. Each attention layer uses 128 query heads and a single KV head with a head dimension "
    "of 256. Each MoE layer comprises 384 routed experts with top-4 routing alongside one shared expert, where "
    "each expert has an FFN intermediate size of 5,120. We train with Muon."
)
EXTRACTION = {
    "model_name": "MiniMax-M4",
    "hidden_size": 7168,
    "num_layers": 68,
    "num_attention_heads": 128,
    "num_kv_heads": 1,
    "head_dim": 256,
    "first_k_dense": 4,
    "context_length": 1000000,
    "expert_intermediate_size": 5120,
    "num_experts": 384,
    "active_experts": 4,
    "shared_experts": 1,
    "activation": "SwiGLU",
    "attention_name": "MSA2",
    "attention_pattern": "sparse",
    "reported_total_params": 2740000000000,
    "reported_active_params": 66000000000,
    "evidence": {
        "hidden_size": "M4 has a hidden size of 7,168 and comprises 68 layers, of which the first four are dense layers.",
        "num_layers": "M4 has a hidden size of 7,168 and comprises 68 layers, of which the first four are dense layers.",
        "first_k_dense": "M4 has a hidden size of 7,168 and comprises 68 layers, of which the first four are dense layers.",
        "num_attention_heads": "Each attention layer uses 128 query heads and a single KV head with a head dimension of 256",
        "num_kv_heads": "Each attention layer uses 128 query heads and a single KV head with a head dimension of 256",
        "head_dim": "Each attention layer uses 128 query heads and a single KV head with a head dimension of 256",
        "num_experts": "Each MoE layer comprises 384 routed experts with top-4 routing alongside one shared expert, where each expert has an FFN intermediate size of 5,120.",
        "active_experts": "Each MoE layer comprises 384 routed experts with top-4 routing alongside one shared expert, where each expert has an FFN intermediate size of 5,120.",
        "shared_experts": "Each MoE layer comprises 384 routed experts with top-4 routing alongside one shared expert, where each expert has an FFN intermediate size of 5,120.",
        "expert_intermediate_size": "Each MoE layer comprises 384 routed experts with top-4 routing alongside one shared expert, where each expert has an FFN intermediate size of 5,120.",
        "context_length": "2.74T total parameters, 66B active parameters per token, and a 1M-token context window",
        "reported_total_params": "2.74T total parameters, 66B active parameters per token, and a 1M-token context window",
        "reported_active_params": "2.74T total parameters, 66B active parameters per token, and a 1M-token context window",
    },
}
NARRATIVE_PAPER = {
    "summary": "M4 pairs sparse attention with a 384-way MoE.",
    "layer_groups": [],
    "training_specs": {
        "optimizer": "Muon (\"We train with Muon\")",
        "precision": "Not disclosed",
        "schedule": "Not disclosed",
        "post_training": "Not disclosed",
        "notes": "Not disclosed",
    },
}


def test_compile_paper_with_fake_model(monkeypatch):
    page = UrlBundle(url="https://example.com/m4", final_url="https://example.com/m4", kind="html", title="M4", text=PAPER_TEXT)
    monkeypatch.setattr(compiler, "fetch_url_text", lambda url, **kwargs: page)
    client = FakeClient([json.dumps(EXTRACTION), json.dumps(NARRATIVE_PAPER)])
    spec = compiler.compile_paper("https://example.com/m4", client=client)
    assert spec.source_type == "paper_url"
    assert spec.generator == "llm"
    assert spec.metrics.total_params == 2_740_000_000_000
    assert spec.metrics.params_source == "reported"
    assert spec.metrics.kv_cache_bytes_per_token == 2 * 68 * 1 * 256 * 2  # bfloat16 default
    transformer = [g for g in spec.layer_groups if g.layer_indices]
    assert [(len(g.layer_indices), g.ffn.type) for g in transformer] == [(4, "dense"), (64, "moe")]
    assert transformer[1].ffn.num_experts == 384 and transformer[1].ffn.active_experts == 4
    assert transformer[1].attention.pattern == "sparse"
    assert spec.source.evidence["hidden_size"].startswith("M4 has a hidden size")
    assert not any("not found in the source" in w for w in spec.warnings)
    assert spec.training_specs.optimizer == 'Muon ("We train with Muon")'
    assert len(client.completions.calls) == 2


def test_compile_paper_flags_unsupported_numbers(monkeypatch):
    extraction = dict(EXTRACTION, num_experts=512, evidence={k: v for k, v in EXTRACTION["evidence"].items() if k != "num_experts"})
    page = UrlBundle(url="https://example.com/m4", final_url="https://example.com/m4", kind="html", text=PAPER_TEXT)
    monkeypatch.setattr(compiler, "fetch_url_text", lambda url, **kwargs: page)
    spec = compiler.compile_paper("https://example.com/m4", client=FakeClient([json.dumps(extraction), json.dumps(NARRATIVE_PAPER)]))
    assert any("'num_experts'" in w for w in spec.warnings)


def test_compile_paper_needs_an_llm(monkeypatch):
    monkeypatch.setattr(settings, "LLM_BASE_URL", "")
    monkeypatch.setattr(settings, "LLM_MODEL", "")
    with pytest.raises(ExtractionError):
        compiler.compile_paper("https://example.com/m4")


# ---------------------------------------------------------------------------
# the real OpenAI SDK against a mock transport
# ---------------------------------------------------------------------------


def _completion(content):
    return {
        "id": "x",
        "object": "chat.completion",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
    }


def test_chat_uses_openai_sdk_and_falls_back_from_json_mode(monkeypatch):
    from openai import OpenAI

    monkeypatch.setattr(settings, "LLM_MODEL", "mock-model")
    monkeypatch.setattr(settings, "LLM_JSON_MODE", "auto")
    monkeypatch.setattr(settings, "LLM_REASONING_EFFORT", "")
    requests: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        requests.append({"url": str(request.url), "auth": request.headers.get("authorization"), "body": body})
        if "response_format" in body:
            return httpx.Response(400, json={"error": {"message": "unknown parameter: response_format"}})
        return httpx.Response(200, json=_completion(json.dumps(NARRATIVE)))

    client = OpenAI(
        base_url="https://llm.example.com/v1",
        api_key="test-key",
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    text = compiler.chat(client, [{"role": "user", "content": "hi"}])
    assert json.loads(text)["summary"] == "A compact MoE transformer."
    assert len(requests) == 2
    assert requests[0]["url"] == "https://llm.example.com/v1/chat/completions"
    assert requests[0]["auth"] == "Bearer test-key"
    assert requests[0]["body"]["model"] == "mock-model"
    assert requests[0]["body"]["max_completion_tokens"] == 8192
    assert "reasoning_effort" not in requests[0]["body"]
    assert "response_format" not in requests[1]["body"]


def test_chat_adapts_to_a_strict_provider(monkeypatch):
    """A server that refuses response_format, reasoning_effort and max_completion_tokens."""

    from openai import OpenAI

    monkeypatch.setattr(settings, "LLM_MODEL", "strict-model")
    monkeypatch.setattr(settings, "LLM_JSON_MODE", "auto")
    monkeypatch.setattr(settings, "LLM_REASONING_EFFORT", "medium")
    bodies: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        bodies.append(body)
        for name in ("response_format", "reasoning_effort", "max_completion_tokens"):
            if name in body:
                return httpx.Response(
                    400, json={"error": {"message": f"Unrecognized request argument supplied: {name}"}}
                )
        return httpx.Response(200, json=_completion(json.dumps(NARRATIVE)))

    client = OpenAI(
        base_url="http://127.0.0.1:1234/v1",
        api_key="not-needed",
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    text = compiler.chat(client, [{"role": "user", "content": "hi"}], max_tokens=4096)
    assert json.loads(text)["summary"] == "A compact MoE transformer."
    assert len(bodies) == 4  # three rejections, then the accepted request
    final = bodies[-1]
    assert final["max_tokens"] == 4096
    assert "max_completion_tokens" not in final
    assert "reasoning_effort" not in final
    assert "response_format" not in final
    assert final["temperature"] == 0.2


def test_response_text_handles_content_parts_and_reasoning_fields():
    def reply(**message):
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(**message))])

    parts = reply(content=[{"type": "text", "text": "a"}, {"type": "text", "text": "b"}], reasoning_content=None)
    assert compiler._response_text(parts) == "ab"
    assert compiler._response_text(reply(content="", reasoning_content="thought")) == "thought"
    assert compiler._response_text(reply(content=None, reasoning="answer")) == "answer"
    assert compiler._response_text(reply(content="", reasoning_content="")) == ""


def test_make_client_allows_a_keyless_local_endpoint(monkeypatch):
    monkeypatch.setattr(settings, "LLM_BASE_URL", "http://127.0.0.1:11434/v1")
    monkeypatch.setattr(settings, "LLM_MODEL", "llama3")
    monkeypatch.setattr(settings, "LLM_API_KEY", "")
    client = compiler.make_client()
    assert str(client.base_url).startswith("http://127.0.0.1:11434/v1")
    assert client.api_key == "not-needed"


def test_make_client_requires_an_endpoint_and_a_model(monkeypatch):
    monkeypatch.setattr(settings, "LLM_BASE_URL", "")
    monkeypatch.setattr(settings, "LLM_MODEL", "llama3")
    with pytest.raises(ExtractionError):
        compiler.make_client()
    monkeypatch.setattr(settings, "LLM_BASE_URL", "http://127.0.0.1:11434/v1")
    monkeypatch.setattr(settings, "LLM_MODEL", "")
    with pytest.raises(ExtractionError):
        compiler.make_client()


def test_enrich_records_the_model(tiny_config, monkeypatch):
    monkeypatch.setattr(settings, "LLM_MODEL", "mock-model")
    out = compiler.enrich(moe_spec(tiny_config), {"Model card": SOURCE}, client=FakeClient([json.dumps(NARRATIVE)]))
    assert out.generator == "llm"
    assert out.generator_model == "mock-model"


def test_legacy_generator_value_still_loads(tiny_config):
    spec = moe_spec(tiny_config).model_dump()
    spec["generator"] = "minimax-m4"
    assert ArchitectureSpec.model_validate(spec).generator == "llm"


# ---------------------------------------------------------------------------
# bring your own key
# ---------------------------------------------------------------------------


def _visitor_endpoint(**overrides) -> LLMConfig:
    return LLMConfig.model_validate(
        {"base_url": "https://llm.example.test/v1", "model": "visitor-model", "api_key": "visitor-secret-123", **overrides}
    )


def test_a_visitor_endpoint_is_used_when_the_server_has_none(tiny_config, monkeypatch):
    monkeypatch.setattr(settings, "LLM_BASE_URL", "")
    monkeypatch.setattr(settings, "LLM_MODEL", "")
    monkeypatch.setattr(compiler, "validate_endpoint", lambda url: url.rstrip("/"))
    client = FakeClient([json.dumps(NARRATIVE)])
    out = compiler.enrich(moe_spec(tiny_config), {"Model card": SOURCE}, client=client, llm=_visitor_endpoint())
    assert out.generator == "llm"
    assert out.generator_model == "visitor-model"
    assert client.completions.calls[0]["model"] == "visitor-model"
    assert "visitor-secret-123" not in out.model_dump_json()


def test_a_visitor_endpoint_beats_the_server_configuration(tiny_config, monkeypatch):
    monkeypatch.setattr(settings, "LLM_BASE_URL", "https://server.example/v1")
    monkeypatch.setattr(settings, "LLM_MODEL", "server-model")
    client = FakeClient([json.dumps(NARRATIVE)])
    out = compiler.enrich(moe_spec(tiny_config), {"Model card": SOURCE}, client=client, llm=_visitor_endpoint())
    assert out.generator_model == "visitor-model"
    assert client.completions.calls[0]["model"] == "visitor-model"


def test_a_failed_visitor_call_does_not_leak_the_key(tiny_config, monkeypatch):
    monkeypatch.setattr(settings, "LLM_BASE_URL", "")
    monkeypatch.setattr(settings, "LLM_MODEL", "")
    client = FakeClient([RuntimeError("Error code: 401 - Incorrect API key provided: visitor-secret-123")])
    out = compiler.enrich(moe_spec(tiny_config), {"Model card": SOURCE}, client=client, llm=_visitor_endpoint())
    assert out.generator == "deterministic"
    assert any("narrative unavailable" in w for w in out.warnings)
    assert "visitor-secret-123" not in out.model_dump_json()
    assert "***" in "".join(out.warnings)


def test_a_visitor_endpoint_reaches_the_paper_path(monkeypatch):
    page = UrlBundle(url="https://example.com/m4", final_url="https://example.com/m4", kind="html", title="M4", text=PAPER_TEXT)
    monkeypatch.setattr(compiler, "fetch_url_text", lambda url, **kwargs: page)
    monkeypatch.setattr(settings, "LLM_BASE_URL", "")
    monkeypatch.setattr(settings, "LLM_MODEL", "")
    client = FakeClient([json.dumps(EXTRACTION), json.dumps(NARRATIVE_PAPER)])
    built: list[LLMConfig] = []

    def fake_make_client(llm=None, **kwargs):
        built.append(llm)
        return client

    monkeypatch.setattr(compiler, "make_client", fake_make_client)
    spec = compiler.compile_paper("https://example.com/m4", llm=_visitor_endpoint())
    assert spec.generator == "llm" and spec.generator_model == "visitor-model"
    assert [call["model"] for call in client.completions.calls] == ["visitor-model", "visitor-model"]
    assert built[0].api_key == "visitor-secret-123"


def test_make_client_for_a_visitor_endpoint(monkeypatch):
    monkeypatch.setattr(compiler, "validate_endpoint", lambda url: url)
    client = compiler.make_client(_visitor_endpoint(), max_retries=0)
    assert str(client.base_url).startswith("https://llm.example.test/v1")
    assert client.api_key == "visitor-secret-123"
    assert client.max_retries == 0
    assert client._client.follow_redirects is False  # no redirect into the server's network
    with pytest.raises(EndpointError):
        compiler.make_client(_visitor_endpoint(model="  "))


def test_chat_can_accept_an_empty_reply(monkeypatch):
    monkeypatch.setattr(settings, "LLM_JSON_MODE", "off")
    assert compiler.chat(FakeClient([""]), [{"role": "user", "content": "hi"}], allow_empty=True) == ""
    with pytest.raises(ExtractionError):
        compiler.chat(FakeClient([""]), [{"role": "user", "content": "hi"}])
