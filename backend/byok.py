"""Bring-your-own-key support: endpoint rules and key redaction.

A caller may send an OpenAI-compatible endpoint with a request.  The server
calls that endpoint on their behalf, so two rules apply:

* the endpoint must be a public http(s) address.  Private, loopback and
  link-local addresses are refused unless MODELATLAS_BYOK_ALLOW_PRIVATE
  is set, which only makes sense on a self-hosted instance: on a public
  deployment a visitor could otherwise make the server call services that
  are only reachable from inside the host.
* the key is used for that one request.  It is never stored, logged or
  echoed, and provider error text is scrubbed before it reaches a
  response, a spec warning or a log line.

Residual risk: a hostname is resolved again when the connection is opened,
so a DNS record that flips to a private address after this check is not
caught here.  A host that must not reach internal services at all should
also restrict the service user's outbound traffic.
"""

from __future__ import annotations

import ipaddress
import re
import socket
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import httpx

from . import config as settings
from .errors import ModelAtlasError

MAX_URL_LENGTH = 2048

_TOKEN_RE = re.compile(r"\b(?:sk|rk|pk|ak|xai|gsk|key)[-_][A-Za-z0-9_\-]{8,}")
_JWT_RE = re.compile(r"\beyJ[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]{8,}")
_BEARER_RE = re.compile(r"(?i)\b(bearer\s+)[A-Za-z0-9._\-]{8,}")


class EndpointError(ModelAtlasError):
    """The endpoint sent with the request is missing, malformed or not allowed."""

    status_code = 400


# Ranges the ipaddress flags do not cover on every Python version, or that
# carry an IPv4 address inside an IPv6 one.
_NOT_PUBLIC = (
    ipaddress.ip_network("100.64.0.0/10"),  # shared address space; Alibaba Cloud metadata is 100.100.100.200
    ipaddress.ip_network("192.0.0.0/24"),  # IETF assignments; Oracle Cloud metadata is 192.0.0.192
    ipaddress.ip_network("64:ff9b::/96"),  # NAT64: the low 32 bits are an IPv4 address
    ipaddress.ip_network("64:ff9b:1::/48"),  # local-use NAT64
    ipaddress.ip_network("2002::/16"),  # 6to4: the next 32 bits are an IPv4 address
)


def _is_public_address(address: str) -> bool:
    """True when an IP literal is a normal, globally routable address."""

    try:
        ip = ipaddress.ip_address(address)
    except ValueError:
        return False
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    if any(ip in network for network in _NOT_PUBLIC):
        return False
    return not (
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
    )


def validate_endpoint(base_url: str) -> str:
    """Return the caller's endpoint without a trailing slash, or raise EndpointError."""

    value = (base_url or "").strip()
    if not value:
        raise EndpointError("Provide the LLM base URL, for example https://api.openai.com/v1.")
    if len(value) > MAX_URL_LENGTH:
        raise EndpointError("The LLM base URL is too long.")
    parts = urlsplit(value)
    scheme = parts.scheme.lower()
    if scheme not in ("http", "https"):
        raise EndpointError("The LLM base URL must start with http:// or https://.")
    if parts.username or parts.password:
        raise EndpointError("Put the key in the API key field, not in the URL.")
    try:
        port = parts.port
    except ValueError as exc:
        raise EndpointError("The LLM base URL has an invalid port.") from exc
    host = parts.hostname
    if not host:
        raise EndpointError("The LLM base URL has no host.")

    if not settings.BYOK_ALLOW_PRIVATE:
        try:
            infos = socket.getaddrinfo(host, port or (443 if scheme == "https" else 80), type=socket.SOCK_STREAM)
        except socket.gaierror as exc:
            raise EndpointError(f"Could not resolve the LLM endpoint host '{host}'.") from exc
        if not infos or not all(_is_public_address(info[4][0]) for info in infos):
            raise EndpointError(
                "This LLM endpoint is not reachable from the public internet (private, loopback or "
                "link-local address). Use a public http(s) endpoint."
            )
    # The query and fragment are dropped; the path is kept (gateways live under a prefix).
    return urlunsplit((scheme, parts.netloc, parts.path.rstrip("/"), "", ""))


def http_client(timeout: float) -> httpx.Client:
    """HTTP client for a caller's endpoint: redirects are not followed.

    A public host must not be able to bounce the request to an internal
    address; OpenAI-compatible endpoints do not redirect chat completions.
    """

    return httpx.Client(follow_redirects=False, timeout=timeout)


def redact(text: str, *secrets: str) -> str:
    """Mask keys in provider error text before it is shown, stored or logged."""

    out = text or ""
    for secret in secrets:
        if secret and len(secret) >= 4:
            out = out.replace(secret, "***")
    out = _BEARER_RE.sub(r"\1***", out)
    out = _TOKEN_RE.sub("***", out)
    out = _JWT_RE.sub("***", out)
    return out


def describe_error(exc: Any) -> str:
    """Short description of a failed LLM call, with a hint for redirects."""

    status = getattr(exc, "status_code", None)
    if isinstance(status, int) and 300 <= status < 400:
        return f"the endpoint answered with a redirect (HTTP {status}); use the final URL as the base URL"
    return f"{type(exc).__name__}: {exc}"
