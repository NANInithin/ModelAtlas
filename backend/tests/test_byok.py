"""Bring your own key: endpoint rules and key redaction."""

from __future__ import annotations

import socket

import pytest

from backend import byok, config as settings
from backend.byok import EndpointError, describe_error, redact, validate_endpoint


def _resolve(monkeypatch, *addresses: str) -> None:
    """Answer every lookup with the given addresses, so no test needs the network."""

    monkeypatch.setattr(
        byok.socket,
        "getaddrinfo",
        lambda host, port, **kwargs: [
            (socket.AF_INET6 if ":" in address else socket.AF_INET, socket.SOCK_STREAM, 6, "", (address, port))
            for address in addresses
        ],
    )


def test_public_endpoints_are_normalised(monkeypatch):
    _resolve(monkeypatch, "93.184.216.34")
    assert validate_endpoint("https://api.openai.com/v1") == "https://api.openai.com/v1"
    assert validate_endpoint("  https://api.openai.com/v1/  ") == "https://api.openai.com/v1"
    assert validate_endpoint("http://llm.example.com:8080/v1?x=1#frag") == "http://llm.example.com:8080/v1"
    assert validate_endpoint("https://gateway.example.com/openai") == "https://gateway.example.com/openai"


def test_private_loopback_and_link_local_literals_are_refused():
    for url in (
        "http://127.0.0.1:11434/v1",
        "http://localhost:11434/v1",
        "http://[::1]/v1",
        "http://10.0.0.5/v1",
        "http://192.168.1.10/v1",
        "http://172.16.0.1/v1",
        "http://169.254.169.254/latest",
        "http://100.100.100.200/",
        "http://192.0.0.192/",
        "http://[::ffff:127.0.0.1]/v1",
        "http://[64:ff9b::7f00:1]/v1",
        "http://[2002:7f00:1::]/v1",
    ):
        with pytest.raises(EndpointError):
            validate_endpoint(url)


def test_a_host_that_resolves_to_a_private_address_is_refused(monkeypatch):
    _resolve(monkeypatch, "93.184.216.34", "10.1.2.3")
    with pytest.raises(EndpointError):
        validate_endpoint("https://rebind.example/v1")


def test_an_unknown_host_is_reported(monkeypatch):
    def fail(host, port, **kwargs):
        raise socket.gaierror("Name or service not known")

    monkeypatch.setattr(byok.socket, "getaddrinfo", fail)
    with pytest.raises(EndpointError, match="resolve"):
        validate_endpoint("https://nope.example/v1")


def test_private_endpoints_are_allowed_on_a_self_hosted_instance(monkeypatch):
    monkeypatch.setattr(settings, "BYOK_ALLOW_PRIVATE", True)
    assert validate_endpoint("http://127.0.0.1:11434/v1") == "http://127.0.0.1:11434/v1"


def test_malformed_endpoints_are_refused():
    for url in (
        "",
        "   ",
        "ftp://example.com/v1",
        "file:///etc/passwd",
        "https://",
        "not a url",
        "https://user:pass@example.com/v1",
        "https://example.com:port/v1",
    ):
        with pytest.raises(EndpointError):
            validate_endpoint(url)


def test_redact_masks_the_key_and_common_token_shapes():
    key = "sk-proj-abcdefghijklmnop"
    text = (
        f"Error code: 401 - Incorrect API key provided: {key}. "
        "Header Authorization: Bearer abcdefghijklmnopqrst "
        "token gsk_abcdefghijklmnop "
        "jwt eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.dBjftJeZ4CVPmB92K27uhbUJU1p1r"
    )
    out = redact(text, key)
    for fragment in (
        key,
        "abcdefghijklmnopqrst",
        "gsk_abcdefghijklmnop",
        "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.dBjftJeZ4CVPmB92K27uhbUJU1p1r",
    ):
        assert fragment not in out
    assert "401" in out and "***" in out


def test_redact_masks_a_key_of_any_shape():
    assert redact("Incorrect API key provided: 7f3a9c1e5b2d4a6f8c0e", "7f3a9c1e5b2d4a6f8c0e") == (
        "Incorrect API key provided: ***"
    )
    assert redact("nothing to hide", "") == "nothing to hide"


def test_describe_error_explains_a_redirect():
    class Redirected(Exception):
        status_code = 301

    assert "redirect" in describe_error(Redirected("moved"))
    assert describe_error(ValueError("boom")) == "ValueError: boom"
