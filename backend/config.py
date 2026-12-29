"""Runtime configuration: paths and environment variables.

Nothing secret is ever stored in code.  The LLM key is read from the
LLM_API_KEY environment variable (a local .env file is loaded when present)
and the optional Hugging Face token from HF_TOKEN.

The LLM layer talks to any OpenAI-compatible chat completions endpoint.
LLM_BASE_URL and LLM_MODEL select the provider and the model, and they have
no built-in default: without both of them ModelAtlas runs in deterministic
mode.  LLM_API_KEY is optional, so keyless local servers (Ollama, llama.cpp,
vLLM) work too.

The older MINIMAX_* variables are still read as fallbacks for each setting,
so an existing .env keeps working; they are deprecated.
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent

# Load .env from the project root without overriding real environment variables.
load_dotenv(ROOT / ".env", override=False)


def _env(name: str, default: str = "") -> str:
    """Environment variable as a stripped string."""

    return os.environ.get(name, default).strip()


CACHE_DIR = Path(_env("MODELATLAS_CACHE_DIR", str(ROOT / "cache"))).resolve()
HF_CACHE_DIR = CACHE_DIR / "hf"
URL_CACHE_DIR = CACHE_DIR / "urls"
SPEC_CACHE_DIR = CACHE_DIR / "specs"
PRESETS_DIR = Path(__file__).resolve().parent / "presets"


def accounts_database() -> Path:
    """SQLite file with the accounts, their sessions and their registries (auth.py, registry.py)."""

    return CACHE_DIR / "accounts.sqlite3"


# --- LLM provider: any OpenAI-compatible chat completions endpoint -------
# LLM_* wins; MINIMAX_* is the deprecated fallback.
LLM_API_KEY = _env("LLM_API_KEY") or _env("MINIMAX_API_KEY")
LLM_BASE_URL = _env("LLM_BASE_URL") or _env("MINIMAX_BASE_URL")
LLM_MODEL = _env("LLM_MODEL") or _env("MINIMAX_MODEL")
# auto | on | off: whether to ask for response_format=json_object.
LLM_JSON_MODE = (_env("LLM_JSON_MODE") or _env("MINIMAX_JSON_MODE") or "auto").lower()
# Sent only when set: most providers reject reasoning_effort.
LLM_REASONING_EFFORT = _env("LLM_REASONING_EFFORT") or _env("MINIMAX_REASONING_EFFORT")


def _timeout() -> float:
    """Request timeout in seconds (LLM_TIMEOUT, default 300)."""

    try:
        value = float(_env("LLM_TIMEOUT", "300"))
    except ValueError:
        return 300.0
    return value if value > 0 else 300.0


LLM_TIMEOUT = _timeout()

# Bring your own key: whether an endpoint sent with a request may point at a
# private, loopback or link-local address.  Only for self-hosted instances.
BYOK_ALLOW_PRIVATE = _env("MODELATLAS_BYOK_ALLOW_PRIVATE").lower() in {"1", "true", "yes", "on"}

# Set to 0 only for local development over HTTP.
SESSION_SECURE = _env("MODELATLAS_SESSION_SECURE", "1").lower() not in {"0", "false", "no", "off"}

HF_TOKEN = _env("HF_TOKEN") or None

CORS_ORIGINS = [
    origin.strip()
    for origin in _env(
        "MODELATLAS_CORS_ORIGINS",
        "http://localhost:5173,http://127.0.0.1:5173,http://localhost:4173,http://127.0.0.1:4173",
    ).split(",")
    if origin.strip()
]


def llm_configured() -> bool:
    """True when an endpoint and a model are set (the key may be absent for local servers)."""

    return bool(LLM_BASE_URL and LLM_MODEL)


def ensure_dirs() -> None:
    """Create the local cache directories (idempotent)."""

    for directory in (CACHE_DIR, HF_CACHE_DIR, URL_CACHE_DIR, SPEC_CACHE_DIR):
        directory.mkdir(parents=True, exist_ok=True)
