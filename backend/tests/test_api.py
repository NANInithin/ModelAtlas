"""HTTP surface: health, presets, analyze, caching, error mapping."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from backend import config as settings
from backend import main
from backend.analyzer import analyze
from backend.errors import ModelNotFoundError
from backend.main import app

client = TestClient(app)


def test_health(monkeypatch):
    monkeypatch.setattr(settings, "LLM_BASE_URL", "https://llm.example.test/v1")
    monkeypatch.setattr(settings, "LLM_MODEL", "example-model")
    monkeypatch.setattr(settings, "LLM_API_KEY", "")
    response = client.get("/api/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["llm_configured"] is True
    assert body["model"] == "example-model"
    assert body["base_url"] == "https://llm.example.test/v1"
    assert body["api_key_set"] is False  # keyless local servers are supported
    assert body["presets"] >= 2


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


def test_unknown_and_invalid_presets():
    assert client.get("/api/presets/nope").status_code == 404
    assert client.get("/api/presets/..%2F..%2Fetc").status_code in (400, 404)


def test_analyze_input_validation():
    assert client.post("/api/analyze", json={}).status_code == 400
    assert client.post("/api/analyze", json={"model_id": "not a valid id!"}).status_code == 400
    assert client.post("/api/analyze", json={"url": "ftp://example.com"}).status_code == 400


def test_analyze_compiles_once_then_serves_the_cache(monkeypatch, tmp_path, tiny_config):
    monkeypatch.setattr(settings, "SPEC_CACHE_DIR", tmp_path)
    calls: list[tuple] = []

    def fake_compile(model_id=None, url=None):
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
    refreshed = client.post("/api/analyze", json={"model_id": "fake/model", "force_refresh": True}).json()
    assert refreshed["cache_hit"] is False
    assert len(calls) == 2


def test_analyze_maps_domain_errors(monkeypatch):
    def not_found(model_id=None, url=None):
        raise ModelNotFoundError("no such repo")

    monkeypatch.setattr(main, "compile_spec", not_found)
    response = client.post("/api/analyze", json={"model_id": "fake/missing"})
    assert response.status_code == 404
    assert response.json()["detail"] == "no such repo"


def test_clear_cache(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "SPEC_CACHE_DIR", tmp_path)
    (tmp_path / "a.json").write_text("{}")
    assert client.delete("/api/cache").json() == {"removed": 1}
    assert list(tmp_path.glob("*.json")) == []
