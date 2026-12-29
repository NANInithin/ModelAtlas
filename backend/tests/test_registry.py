"""Per-account registry: save, list, load, delete, and who may do what."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from backend import auth, config as settings, registry
from backend.analyzer import analyze
from backend.main import app

AUTH_HEADER = {"X-ModelAtlas-Request": "1"}
IDENTITY = {"email": "atlas@example.test", "password": "operator-test-password"}
OTHER = {"email": "other@example.test", "password": "another-test-password"}


@pytest.fixture
def accounts(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(settings, "SESSION_SECURE", True)
    auth.set_password(**IDENTITY)
    auth.set_password(**OTHER)


def sign_in(identity: dict[str, str]) -> TestClient:
    browser = TestClient(app, base_url="https://testserver", headers=AUTH_HEADER)
    assert browser.post("/api/auth/login", json=identity).status_code == 200
    return browser


@pytest.fixture
def signed_in(accounts):
    with sign_in(IDENTITY) as browser:
        yield browser


@pytest.fixture
def other(accounts):
    with sign_in(OTHER) as browser:
        yield browser


def spec_json(tiny_config, model_id="fake/model", summary="first"):
    spec = analyze(tiny_config, model_name=model_id)
    spec.source.model_id = model_id
    spec.summary = summary
    return spec.model_dump(mode="json")


def test_registry_needs_an_account(tiny_config):
    guest = TestClient(app)
    assert guest.get("/api/registry").status_code == 401
    assert guest.post("/api/registry", json=spec_json(tiny_config)).status_code == 401
    assert guest.delete("/api/registry/0123456789ab").status_code == 401


def test_save_list_load_delete(signed_in, tiny_config):
    assert signed_in.get("/api/registry").json() == []
    saved = signed_in.post("/api/registry", json=spec_json(tiny_config))
    assert saved.status_code == 201
    entry = saved.json()
    assert entry["model_name"] == "fake/model"
    assert entry["model_id"] == "fake/model"
    assert entry["num_layers"] == 2
    assert entry["generator"] == "deterministic"
    assert entry["saved_at"].endswith("+00:00")

    listing = signed_in.get("/api/registry").json()
    assert [item["id"] for item in listing] == [entry["id"]]
    assert listing[0] == entry

    spec = signed_in.get("/api/registry/" + entry["id"]).json()
    assert spec["model_name"] == "fake/model"
    assert spec["summary"] == "first"
    assert spec["metrics"]["num_layers"] == 2

    assert signed_in.delete("/api/registry/" + entry["id"]).status_code == 204
    assert signed_in.get("/api/registry").json() == []
    assert signed_in.get("/api/registry/" + entry["id"]).status_code == 404
    assert signed_in.delete("/api/registry/" + entry["id"]).status_code == 404


def test_saving_the_same_model_replaces_its_entry(signed_in, tiny_config):
    first = signed_in.post("/api/registry", json=spec_json(tiny_config, summary="first")).json()
    again = signed_in.post("/api/registry", json=spec_json(tiny_config, summary="second")).json()
    assert again["id"] == first["id"]
    assert len(signed_in.get("/api/registry").json()) == 1
    assert signed_in.get("/api/registry/" + first["id"]).json()["summary"] == "second"

    other = signed_in.post("/api/registry", json=spec_json(tiny_config, model_id="fake/other")).json()
    assert other["id"] != first["id"]
    assert len(signed_in.get("/api/registry").json()) == 2


def test_a_saved_spec_is_served_as_stored(signed_in, tiny_config):
    entry = signed_in.post("/api/registry", json=spec_json(tiny_config)).json()
    spec = signed_in.get("/api/registry/" + entry["id"]).json()
    assert spec["cache_hit"] is False
    assert spec["layer_groups"]


def test_entries_are_private_to_their_account(signed_in, other, tiny_config):
    entry = signed_in.post("/api/registry", json=spec_json(tiny_config)).json()
    assert other.get("/api/registry").json() == []
    assert other.get("/api/registry/" + entry["id"]).status_code == 404
    assert other.delete("/api/registry/" + entry["id"]).status_code == 404
    assert [item["id"] for item in signed_in.get("/api/registry").json()] == [entry["id"]]


def test_writes_must_come_from_modelatlas(signed_in, tiny_config, monkeypatch):
    monkeypatch.setattr(settings, "CORS_ORIGINS", ["https://testserver"])
    spec = spec_json(tiny_config)
    assert signed_in.post("/api/registry", json=spec, headers={"X-ModelAtlas-Request": "0"}).status_code == 403
    foreign = {"Origin": "https://unrelated.example.test", "X-ModelAtlas-Request": "1"}
    assert signed_in.post("/api/registry", json=spec, headers=foreign).status_code == 403
    assert signed_in.get("/api/registry", headers={"X-ModelAtlas-Request": "0"}).status_code == 403
    assert signed_in.get("/api/registry").json() == []


def test_invalid_requests(signed_in, tiny_config):
    assert signed_in.post("/api/registry", json={"not": "a spec"}).status_code == 422
    assert signed_in.post("/api/registry", content=b"{not json").status_code == 422
    assert signed_in.get("/api/registry/..%2F..%2Fetc%2Fpasswd").status_code in (400, 404)
    assert signed_in.get("/api/registry/short").status_code == 400
    assert signed_in.delete("/api/registry/short").status_code == 400
    assert signed_in.get("/api/registry").json() == []


def test_an_oversized_spec_is_refused(signed_in, tiny_config, monkeypatch):
    monkeypatch.setattr(registry, "MAX_SPEC_BYTES", 1000)
    response = signed_in.post("/api/registry", json=spec_json(tiny_config))
    assert response.status_code == 413
    assert signed_in.get("/api/registry").json() == []


def test_the_oldest_entry_is_dropped_at_the_limit(signed_in, tiny_config, monkeypatch):
    monkeypatch.setattr(registry, "MAX_ENTRIES", 2)
    ids = [
        signed_in.post("/api/registry", json=spec_json(tiny_config, model_id=f"fake/model-{index}")).json()["id"]
        for index in range(3)
    ]
    listing = signed_in.get("/api/registry").json()
    assert [item["id"] for item in listing] == [ids[2], ids[1]]
    assert signed_in.get("/api/registry/" + ids[0]).status_code == 404


def test_an_unreadable_entry_is_reported(signed_in, tiny_config, monkeypatch):
    entry = signed_in.post("/api/registry", json=spec_json(tiny_config)).json()
    monkeypatch.setattr(registry, "load", lambda email, entry_id: "{}")
    response = signed_in.get("/api/registry/" + entry["id"])
    assert response.status_code == 500
    assert "could not be read" in response.json()["detail"]
