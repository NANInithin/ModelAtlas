"""HTTP surface: health, presets, analyze, caching, error mapping."""

from __future__ import annotations

import socket

import pytest
from fastapi.testclient import TestClient

from backend import auth, byok, config as settings
from backend import main
from backend.analyzer import analyze
from backend.errors import ModelNotFoundError
from backend.ingestor import HFBundle
from backend.main import app

client = TestClient(app)
AUTH_HEADER = {"X-ModelAtlas-Request": "1"}
IDENTITY = {"email": "atlas@example.test", "password": "operator-test-password"}


@pytest.fixture
def account(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(settings, "SESSION_SECURE", True)
    auth.set_password(**IDENTITY)


@pytest.fixture
def signed_in(account):
    with TestClient(app, base_url="https://testserver", headers=AUTH_HEADER) as browser:
        response = browser.post("/api/auth/login", json=IDENTITY)
        assert response.status_code == 200
        yield browser


def test_health(monkeypatch, signed_in):
    monkeypatch.setattr(settings, "LLM_BASE_URL", "https://llm.example.test/v1")
    monkeypatch.setattr(settings, "LLM_MODEL", "example-model")
    monkeypatch.setattr(settings, "LLM_API_KEY", "")
    response = signed_in.get("/api/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["llm_configured"] is True
    assert body["model"] == "example-model"
    assert body["base_url"] == "https://llm.example.test/v1"
    assert body["api_key_set"] is False  # keyless local servers are supported
    assert body["presets"] >= 2
    guest = client.get("/api/health").json()
    assert guest["model"] == guest["base_url"] == guest["cache_dir"] == ""
    assert guest["llm_configured"] is False


def test_health_without_an_llm_endpoint(monkeypatch):
    monkeypatch.setattr(settings, "LLM_BASE_URL", "")
    monkeypatch.setattr(settings, "LLM_MODEL", "")
    monkeypatch.setattr(settings, "LLM_API_KEY", "")
    body = client.get("/api/health").json()
    assert body["llm_configured"] is False
    assert body["model"] == ""
    assert body["base_url"] == ""
    assert body["api_key_set"] is False


def test_presets_are_listed_and_loadable():
    listing = client.get("/api/presets").json()
    ids = [entry["id"] for entry in listing]
    assert "qwen3-30b-a3b" in ids and "minimax-m4" in ids
    spec = client.get("/api/presets/qwen3-30b-a3b").json()
    assert spec["metrics"]["num_layers"] == 48
    assert spec["generator"] == "preset"
    assert client.get("/api/presets/minimax-m4").json()["source_type"] == "paper_url"


def test_preset_toy_forward_pass_is_served():
    body = client.get("/api/presets/qwen3-30b-a3b/toy").json()
    assert body["version"] and body["model_name"] == "Qwen/Qwen3-30B-A3B"
    assert [trace["group_id"] for trace in body["traces"]] == ["layers_0_47"]
    assert body["traces"][0]["toy"]["hidden_size"] == 32
    assert "hidden 32 instead of 2,048" in body["traces"][0]["scale_note"]
    assert client.get("/api/presets/nope/toy").status_code == 404
    assert client.get("/api/presets/..%2F..%2Fetc/toy").status_code in (400, 404)


def test_toy_endpoint_runs_the_fetched_metadata(monkeypatch, tiny_config):
    def fake_fetch(model_id, **kwargs):
        return HFBundle(model_id=model_id, config=tiny_config)

    monkeypatch.setattr(main, "fetch_hf_metadata", fake_fetch)
    body = client.post("/api/toy", json={"model_id": "fake/model"}).json()
    assert body["model_name"] == "fake/model"
    assert [trace["group_id"] for trace in body["traces"]] == ["layers_0_1"]
    assert body["traces"][0]["toy"]["hidden_size"] == 8  # small models run at their real size
    assert client.post("/api/toy", json={}).status_code == 400
    assert client.post("/api/toy", json={"model_id": "not a valid id!"}).status_code == 400


def test_unknown_and_invalid_presets():
    assert client.get("/api/presets/nope").status_code == 404
    assert client.get("/api/presets/..%2F..%2Fetc").status_code in (400, 404)


def test_analyze_input_validation():
    assert client.post("/api/analyze", json={}).status_code == 400
    assert client.post("/api/analyze", json={"model_id": "not a valid id!"}).status_code == 400
    assert client.post("/api/analyze", json={"url": "ftp://example.com"}).status_code == 400


def test_analyze_compiles_once_then_serves_the_cache(monkeypatch, tmp_path, tiny_config, signed_in):
    monkeypatch.setattr(settings, "SPEC_CACHE_DIR", tmp_path)
    monkeypatch.setattr(settings, "LLM_BASE_URL", "")
    monkeypatch.setattr(settings, "LLM_MODEL", "")
    calls: list[tuple] = []

    def fake_compile(model_id=None, url=None, llm=None):
        calls.append((model_id, url))
        return analyze(tiny_config, model_name=model_id or "paper")

    monkeypatch.setattr(main, "compile_spec", fake_compile)
    first = client.post("/api/analyze", json={"model_id": "https://huggingface.co/fake/model"}).json()
    assert first["model_name"] == "fake/model"
    assert first["cache_hit"] is False
    second = client.post("/api/analyze", json={"model_id": "fake/model"}).json()
    assert second["cache_hit"] is True
    assert calls == [("fake/model", None)]
    assert len(list(tmp_path.glob("*.json"))) == 1
    refreshed = signed_in.post("/api/analyze", json={"model_id": "fake/model", "force_refresh": True}).json()
    assert refreshed["cache_hit"] is False
    assert len(calls) == 2


def test_analyze_maps_domain_errors(monkeypatch):
    def not_found(model_id=None, url=None, llm=None):
        raise ModelNotFoundError("no such repo")

    monkeypatch.setattr(main, "compile_spec", not_found)
    response = client.post("/api/analyze", json={"model_id": "fake/missing"})
    assert response.status_code == 404
    assert response.json()["detail"] == "no such repo"


def test_clear_cache(monkeypatch, tmp_path, signed_in):
    monkeypatch.setattr(settings, "SPEC_CACHE_DIR", tmp_path)
    (tmp_path / "a.json").write_text("{}")
    assert client.delete("/api/cache").status_code == 401
    assert (tmp_path / "a.json").exists()
    assert signed_in.delete("/api/cache").json() == {"removed": 1}
    assert list(tmp_path.glob("*.json")) == []


# ---------------------------------------------------------------------------
# bring your own key
# ---------------------------------------------------------------------------


def _public_dns(monkeypatch) -> None:
    """Resolve every host to a public address so endpoint checks stay offline."""

    monkeypatch.setattr(
        byok.socket,
        "getaddrinfo",
        lambda host, port, **kwargs: [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", port))],
    )


def test_analyze_with_a_visitor_endpoint_is_scoped_per_model(monkeypatch, tmp_path, tiny_config, signed_in):
    _public_dns(monkeypatch)
    monkeypatch.setattr(settings, "SPEC_CACHE_DIR", tmp_path)
    monkeypatch.setattr(settings, "LLM_BASE_URL", "")
    monkeypatch.setattr(settings, "LLM_MODEL", "")
    seen: list[dict] = []

    def fake_compile(model_id=None, url=None, llm=None):
        seen.append({"model_id": model_id, "llm": llm.model_dump() if llm else None})
        spec = analyze(tiny_config, model_name=model_id or "paper")
        if llm is not None:  # a narrative was written with the visitor's key
            spec.generator = "llm"
            spec.generator_model = llm.model
        return spec

    monkeypatch.setattr(main, "compile_spec", fake_compile)
    key = {"base_url": "https://llm.example.test/v1", "model": "model-a", "api_key": "visitor-secret-123"}
    first = signed_in.post("/api/analyze", json={"model_id": "fake/model", "llm": key}).json()
    assert first["cache_hit"] is False and first["generator_model"] == "model-a"
    again = signed_in.post("/api/analyze", json={"model_id": "fake/model", "llm": key}).json()
    assert again["cache_hit"] is True
    assert len(seen) == 1
    assert seen[0]["llm"] == key  # the key reaches the compiler, and nothing else

    # another model, or the server's own configuration, is another cache entry
    signed_in.post("/api/analyze", json={"model_id": "fake/model", "llm": dict(key, model="model-b")})
    signed_in.post("/api/analyze", json={"model_id": "fake/model"})
    assert len(seen) == 3
    assert seen[2]["llm"] is None
    cached = list(tmp_path.glob("*.json"))
    assert len(cached) == 3
    assert "visitor-secret-123" not in "".join(path.read_text() for path in cached)


def test_analyze_refuses_a_private_endpoint(monkeypatch, tmp_path, signed_in):
    monkeypatch.setattr(settings, "SPEC_CACHE_DIR", tmp_path)
    calls: list[str] = []
    monkeypatch.setattr(main, "compile_spec", lambda model_id=None, url=None, llm=None: calls.append(model_id))
    response = signed_in.post(
        "/api/analyze",
        json={
            "model_id": "fake/model",
            "llm": {"base_url": "http://127.0.0.1:11434/v1", "model": "llama3", "api_key": "k"},
        },
    )
    assert response.status_code == 400
    assert "public internet" in response.json()["detail"]
    assert calls == []


def test_analyze_needs_a_model_for_a_visitor_endpoint(signed_in):
    response = signed_in.post(
        "/api/analyze",
        json={"model_id": "fake/model", "llm": {"base_url": "https://llm.example.test/v1", "model": "  ", "api_key": "k"}},
    )
    assert response.status_code == 400
    assert "model id" in response.json()["detail"]


def test_a_missing_narrative_is_not_cached(monkeypatch, tmp_path, tiny_config, signed_in):
    """A wrong key must not stick: the next request has to try again."""

    _public_dns(monkeypatch)
    monkeypatch.setattr(settings, "SPEC_CACHE_DIR", tmp_path)
    calls: list[int] = []

    def fake_compile(model_id=None, url=None, llm=None):
        calls.append(1)
        return analyze(tiny_config, model_name=model_id or "paper")  # generator: deterministic

    monkeypatch.setattr(main, "compile_spec", fake_compile)
    body = {"model_id": "fake/model", "llm": {"base_url": "https://llm.example.test/v1", "model": "m", "api_key": "k"}}
    signed_in.post("/api/analyze", json=body)
    signed_in.post("/api/analyze", json=body)
    assert len(calls) == 2
    assert list(tmp_path.glob("*.json")) == []


def test_analyze_never_returns_the_key(monkeypatch, tmp_path, signed_in):
    _public_dns(monkeypatch)
    monkeypatch.setattr(settings, "SPEC_CACHE_DIR", tmp_path)
    secret = "visitor-secret-123"

    def boom(model_id=None, url=None, llm=None):
        raise RuntimeError(f"provider said: Incorrect API key provided: {secret}")

    monkeypatch.setattr(main, "compile_spec", boom)
    response = signed_in.post(
        "/api/analyze",
        json={
            "model_id": "fake/model",
            "llm": {"base_url": "https://llm.example.test/v1", "model": "m", "api_key": secret},
        },
    )
    assert response.status_code == 500
    assert secret not in response.text
    assert "***" in response.json()["detail"]


def test_verify_reports_a_working_endpoint(monkeypatch, signed_in):
    _public_dns(monkeypatch)
    seen: dict = {}

    def fake_make_client(llm, **kwargs):
        seen["llm"] = llm
        seen["kwargs"] = kwargs
        return "client"

    def fake_chat(client, messages, **kwargs):
        seen["chat"] = kwargs
        return "ok"

    monkeypatch.setattr(main, "make_client", fake_make_client)
    monkeypatch.setattr(main, "chat", fake_chat)
    response = signed_in.post(
        "/api/llm/verify",
        json={"llm": {"base_url": "https://llm.example.test/v1", "model": "model-a", "api_key": "visitor-secret-123"}},
    )
    assert response.status_code == 200
    assert response.json() == {"ok": True, "model": "model-a", "reply": "ok", "error": ""}
    assert seen["llm"].api_key == "visitor-secret-123"
    assert seen["chat"]["model"] == "model-a"
    assert seen["kwargs"]["max_retries"] == 0


def test_verify_reports_a_provider_failure_without_the_key(monkeypatch, signed_in):
    _public_dns(monkeypatch)
    secret = "visitor-secret-123"

    def failing_chat(client, messages, **kwargs):
        raise RuntimeError(f"Error code: 401 - Incorrect API key provided: {secret}")

    monkeypatch.setattr(main, "make_client", lambda llm, **kwargs: "client")
    monkeypatch.setattr(main, "chat", failing_chat)
    body = signed_in.post(
        "/api/llm/verify",
        json={"llm": {"base_url": "https://llm.example.test/v1", "model": "m", "api_key": secret}},
    ).json()
    assert body["ok"] is False
    assert secret not in body["error"]
    assert "401" in body["error"]


def test_verify_refuses_a_private_endpoint(signed_in):
    response = signed_in.post(
        "/api/llm/verify",
        json={"llm": {"base_url": "http://169.254.169.254/v1", "model": "m", "api_key": "k"}},
    )
    assert response.status_code == 400


def test_login_is_optional_and_cookie_is_secure(account):
    with TestClient(app, base_url="https://testserver", headers=AUTH_HEADER) as browser:
        assert browser.get("/api/auth/session").json() == {"email": None}
        assert browser.get("/api/presets").status_code == 200
        response = browser.post("/api/auth/login", json=IDENTITY)
        assert response.json() == {"email": IDENTITY["email"]}
        cookie = response.headers["set-cookie"]
        assert cookie.startswith("__Host-modelatlas-session=")
        assert {"HttpOnly", "SameSite=strict", "Secure", "Path=/"} <= set(cookie.split("; "))
        token = browser.cookies["__Host-modelatlas-session"]
        assert browser.get("/api/auth/session").json() == {"email": IDENTITY["email"]}
        assert browser.post("/api/auth/logout").status_code == 204
        browser.cookies.set("__Host-modelatlas-session", token)
        assert browser.get("/api/auth/session").json() == {"email": None}


def test_cross_origin_writes_rejected(signed_in, monkeypatch):
    monkeypatch.setattr(settings, "CORS_ORIGINS", ["https://testserver"])
    headers = {"Origin": "https://unrelated.example.test"}
    assert signed_in.post("/api/auth/login", json=IDENTITY, headers=headers).status_code == 403
    assert signed_in.post("/api/auth/logout", headers=headers).status_code == 403
    assert signed_in.delete("/api/cache", headers=headers).status_code == 403
    assert signed_in.get("/api/auth/session").json()["email"] == IDENTITY["email"]


def test_protected_requests_require_login_before_external_work(monkeypatch):
    def forbid(*args, **kwargs):
        pytest.fail("Unauthenticated request reached provider or source ingestion")

    monkeypatch.setattr(main, "compile_spec", forbid)
    monkeypatch.setattr(main, "make_client", forbid)
    llm = {"base_url": "https://llm.example.test/v1", "model": "m", "api_key": "fixture-key"}
    assert client.post("/api/analyze", json={"url": "https://paper.example.test/"}).status_code == 401
    assert client.post("/api/analyze", json={"model_id": "fake/model", "llm": llm}).status_code == 401
    assert client.post("/api/analyze", json={"model_id": "fake/model", "force_refresh": True}).status_code == 401
    assert client.post("/api/llm/verify", json={"llm": llm}).status_code == 401


def test_invalid_login_payload_omits_password(account):
    secret = "fixture-password-that-must-stay-out-of-the-response"
    response = client.post("/api/auth/login", json={**IDENTITY, "password": secret * 4}, headers=AUTH_HEADER)
    assert response.status_code == 422
    assert secret not in response.text


def test_rotating_password_revokes_sessions(signed_in):
    auth.set_password(IDENTITY["email"], "another-fixture-password")
    assert signed_in.get("/api/auth/session").json() == {"email": None}
    assert signed_in.post("/api/auth/login", json=IDENTITY).status_code == 401
