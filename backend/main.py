"""FastAPI application: /api/analyze, /api/presets, /api/registry, /api/toy, /api/health, /api/cache, /api/llm/verify.

Run from the project root:

    .venv/bin/uvicorn backend.main:app --reload --port 8000
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import traceback
from pathlib import Path
from typing import Any, Optional

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import ValidationError

from . import config as settings
from . import registry
from .auth import require_account, require_session, router as auth_router, session_email
from .byok import EndpointError, describe_error, redact, validate_endpoint
from .analyzer import Arch
from .compiler import chat, compile_spec, make_client
from .errors import ModelAtlasError
from .ingestor import fetch_hf_metadata
from .schemas import (
    AnalyzeRequest,
    ArchitectureSpec,
    LLMConfig,
    LLMVerifyRequest,
    LLMVerifyResult,
    PresetSummary,
    RegistryEntry,
    ToyBundle,
    ToyRequest,
)
from .toy import build_bundle

log = logging.getLogger("modelatlas")

# Bump to invalidate every cached spec (e.g. after changing prompts or math).
CACHE_VERSION = "2"
MODEL_ID_RE = re.compile(r"^[A-Za-z0-9][\w.\-]*(?:/[A-Za-z0-9][\w.\-]*)?$")
PRESET_ID_RE = re.compile(r"^[a-z0-9][a-z0-9\-]*$")
REGISTRY_ID_RE = re.compile(r"^[a-z0-9][a-z0-9\-]{7,39}$")
URL_RE = re.compile(r"^https?://\S+$", re.I)

# Bodies larger than this are refused before they are read (a spec plus its JSON envelope).
REGISTRY_BODY_LIMIT = registry.MAX_SPEC_BYTES + 200_000

# "Test connection": one short prompt, no retries, a short timeout.
VERIFY_TIMEOUT = 30.0
VERIFY_PROMPT = "Reply with the single word: ok"

app = FastAPI(
    title="ModelAtlas API",
    version="0.1.0",
    description=(
        "Compiles a Hugging Face model id and/or a paper / blog URL into a verified ArchitectureSpec: "
        "exact parameter counts, per-layer tensor shapes and KV-cache bytes are computed in Python; "
        "the LLM only adds prose."
    ),
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["*"],
)
app.include_router(auth_router)


@app.exception_handler(RequestValidationError)
async def validation_error(_request: Request, exc: RequestValidationError) -> JSONResponse:
    # FastAPI's default validation response can include the submitted value.
    details = [{key: error[key] for key in ("loc", "msg", "type")} for error in exc.errors()]
    return JSONResponse(status_code=422, content={"detail": details})


def _normalize_model_id(raw: str) -> str:
    value = raw.strip()
    value = re.sub(r"^https?://(?:www\.)?(?:huggingface\.co|hf\.co)/", "", value, flags=re.I)
    value = value.split("?")[0].split("#")[0].strip("/")
    if value.lower().startswith("models/"):
        value = value[len("models/") :]
    if not MODEL_ID_RE.match(value):
        raise HTTPException(
            status_code=400,
            detail=f"'{raw}' is not a valid Hugging Face model id (expected something like Qwen/Qwen3-30B-A3B).",
        )
    return value


def _normalize_url(raw: str) -> str:
    value = raw.strip()
    if not URL_RE.match(value):
        raise HTTPException(status_code=400, detail=f"'{raw}' is not a valid http(s) URL.")
    return value


def _cache_path(model_id: Optional[str], url: Optional[str], scope: str = "") -> Path:
    key = "|".join([CACHE_VERSION, model_id or "", url or "", scope])
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:12]
    name = (model_id or "url").replace("/", "__") + "-" + digest
    return settings.SPEC_CACHE_DIR / f"{name}.json"


def _llm_scope(llm: LLMConfig) -> str:
    """Cache scope of an endpoint sent with the request: its URL and model, never its key.

    A narrative written by one model is not served to someone using another,
    and a visitor never receives a spec compiled with the server's endpoint.
    """

    endpoint = validate_endpoint(llm.base_url)
    return hashlib.sha256(f"{endpoint}|{llm.model.strip()}".encode("utf-8")).hexdigest()[:10]


def _manifest() -> list[dict[str, str]]:
    path = settings.PRESETS_DIR / "index.json"
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    return [entry for entry in data if isinstance(entry, dict) and entry.get("id")]


def _load_preset(preset_id: str) -> ArchitectureSpec:
    if not PRESET_ID_RE.match(preset_id):
        raise HTTPException(status_code=400, detail="Invalid preset id.")
    path = settings.PRESETS_DIR / f"{preset_id}.json"
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"Unknown preset '{preset_id}'.")
    return ArchitectureSpec.model_validate_json(path.read_text(encoding="utf-8"))


@app.get("/api/health")
def health(request: Request, response: Response) -> dict[str, Any]:
    signed_in = session_email(request) is not None
    response.headers["Cache-Control"] = "no-store"
    return {
        "status": "ok",
        "llm_configured": signed_in and settings.llm_configured(),
        "model": settings.LLM_MODEL if signed_in else "",
        "base_url": settings.LLM_BASE_URL if signed_in else "",
        "api_key_set": signed_in and bool(settings.LLM_API_KEY),
        "presets": len(_manifest()),
        "cache_dir": str(settings.CACHE_DIR) if signed_in else "",
    }


@app.get("/api/presets", response_model=list[PresetSummary])
def list_presets() -> list[PresetSummary]:
    summaries: list[PresetSummary] = []
    for entry in _manifest():
        spec = _load_preset(entry["id"])
        summaries.append(
            PresetSummary(
                id=entry["id"],
                model_name=spec.model_name,
                source_type=spec.source_type,
                description=entry.get("description", ""),
                total_params=spec.metrics.total_params,
                active_params=spec.metrics.active_params,
                num_layers=spec.metrics.num_layers,
                generator=spec.generator,
            )
        )
    return summaries


@app.get("/api/presets/{preset_id}", response_model=ArchitectureSpec)
def get_preset(preset_id: str) -> ArchitectureSpec:
    return _load_preset(preset_id)


@app.get("/api/presets/{preset_id}/toy", response_model=ToyBundle)
def get_preset_toy(preset_id: str) -> ToyBundle:
    """Toy-scale forward pass bundled with a preset (see backend/toy.py)."""

    if not PRESET_ID_RE.match(preset_id):
        raise HTTPException(status_code=400, detail="Invalid preset id.")
    path = settings.PRESETS_DIR / f"{preset_id}.toy.json"
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"No toy forward pass is bundled for preset '{preset_id}'.")
    return ToyBundle.model_validate_json(path.read_text(encoding="utf-8"))


async def _read_registry_body(request: Request) -> bytes:
    """The request body, refused as soon as it is larger than a registry entry can be."""

    chunks: list[bytes] = []
    size = 0
    async for chunk in request.stream():
        size += len(chunk)
        if size > REGISTRY_BODY_LIMIT:
            raise HTTPException(status_code=413, detail="This model is too large to save.")
        chunks.append(chunk)
    return b"".join(chunks)


@app.get("/api/registry", response_model=list[RegistryEntry])
def list_registry(request: Request, response: Response) -> list[RegistryEntry]:
    """The signed-in account's saved models, most recently saved first."""

    response.headers["Cache-Control"] = "no-store"
    return registry.list_entries(require_account(request))


@app.get("/api/registry/{entry_id}", response_model=ArchitectureSpec)
def get_registry_entry(entry_id: str, request: Request, response: Response) -> ArchitectureSpec:
    email = require_account(request)
    response.headers["Cache-Control"] = "no-store"
    if not REGISTRY_ID_RE.fullmatch(entry_id):
        raise HTTPException(status_code=400, detail="Invalid registry id.")
    payload = registry.load(email, entry_id)
    if payload is None:
        raise HTTPException(status_code=404, detail="This model is not in your registry.")
    try:
        return ArchitectureSpec.model_validate_json(payload)
    except ValidationError as exc:
        log.error("Unreadable registry entry %s: %s", entry_id, exc)
        raise HTTPException(
            status_code=500, detail="This saved model could not be read. Analyze it again and save it."
        ) from exc


@app.post("/api/registry", response_model=RegistryEntry, status_code=201)
async def save_registry_entry(request: Request) -> RegistryEntry:
    """Save a compiled spec to the signed-in account's registry (backend/registry.py)."""

    email = require_account(request)
    body = await _read_registry_body(request)
    try:
        spec = ArchitectureSpec.model_validate_json(body)
    except ValidationError as exc:
        raise HTTPException(status_code=422, detail="This is not a valid architecture spec.") from exc
    try:
        return registry.save(email, spec)
    except registry.SpecTooLargeError as exc:
        raise HTTPException(status_code=413, detail=str(exc)) from exc
    except registry.RegistryBusyError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.delete("/api/registry/{entry_id}", status_code=204)
def delete_registry_entry(entry_id: str, request: Request) -> Response:
    email = require_account(request)
    if not REGISTRY_ID_RE.fullmatch(entry_id):
        raise HTTPException(status_code=400, detail="Invalid registry id.")
    if not registry.delete(email, entry_id):
        raise HTTPException(status_code=404, detail="This model is not in your registry.")
    return Response(status_code=204, headers={"Cache-Control": "no-store"})


@app.post("/api/toy", response_model=ToyBundle)
def toy(request: ToyRequest, http_request: Request) -> ToyBundle:
    """Toy-scale forward pass of a Hugging Face model's blocks.

    Reads the same metadata files as /api/analyze (config.json and the
    safetensors index, never weights) and runs one scaled-down block per
    transformer group with seeded random weights.
    """

    if not request.model_id:
        raise HTTPException(status_code=400, detail="Provide a Hugging Face model id.")
    if settings.HF_TOKEN:
        require_session(http_request)
    model_id = _normalize_model_id(request.model_id)
    try:
        bundle = fetch_hf_metadata(model_id)
    except ModelAtlasError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
    arch = Arch.from_config(bundle.config, bundle.index)
    if arch.D <= 0 or arch.L <= 0 or arch.H <= 0:
        raise HTTPException(
            status_code=422,
            detail="config.json does not describe a transformer language model, so there is no block to run.",
        )
    return build_bundle(arch, model_id)


@app.post("/api/analyze", response_model=ArchitectureSpec)
def analyze(request: AnalyzeRequest, http_request: Request) -> ArchitectureSpec:
    model_id = _normalize_model_id(request.model_id) if request.model_id else None
    url = _normalize_url(request.url) if request.url else None
    if not model_id and not url:
        raise HTTPException(
            status_code=400, detail="Provide a Hugging Face model id and/or a paper / blog URL."
        )
    if url or request.llm or request.force_refresh or settings.llm_configured() or settings.HF_TOKEN:
        require_session(http_request)
    secret = ""
    scope = ""
    if request.llm is not None:
        # Bring your own key: check the endpoint before anything is fetched or compiled.
        if not request.llm.model.strip():
            raise HTTPException(status_code=400, detail="Provide the model id for the LLM endpoint.")
        try:
            scope = _llm_scope(request.llm)
        except EndpointError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        secret = request.llm.api_key.strip()

    settings.ensure_dirs()
    path = _cache_path(model_id, url, scope)
    if path.exists() and not request.force_refresh:
        try:
            spec = ArchitectureSpec.model_validate_json(path.read_text(encoding="utf-8"))
            spec.cache_hit = True
            return spec
        except Exception as exc:  # stale or corrupt entry: recompile
            log.warning("Ignoring unreadable cache entry %s: %s", path, exc)

    try:
        spec = compile_spec(model_id=model_id, url=url, llm=request.llm)
    except ModelAtlasError as exc:
        raise HTTPException(status_code=exc.status_code, detail=redact(str(exc), secret)) from exc
    except Exception as exc:
        # A provider error can echo the key, so the traceback is scrubbed before it is logged.
        log.error(
            "Analysis failed for model_id=%s url=%s\n%s",
            model_id,
            url,
            redact(traceback.format_exc(), secret),
        )
        raise HTTPException(
            status_code=500, detail=redact(f"Analysis failed: {describe_error(exc)}", secret)
        ) from exc

    # A spec whose narrative was expected but not produced (wrong key, provider
    # outage) is not cached, so the next request tries again.
    narrative_expected = request.llm is not None or settings.llm_configured()
    if not (narrative_expected and spec.generator != "llm"):
        path.write_text(spec.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return spec


@app.post("/api/llm/verify", response_model=LLMVerifyResult)
def verify_llm(request: LLMVerifyRequest, http_request: Request) -> LLMVerifyResult:
    """Try an endpoint sent with the request (the settings panel's "Test connection").

    A provider failure is a normal answer here: ok is false and the reason is
    returned with the key scrubbed.  Only a malformed or disallowed endpoint
    is a bad request.
    """

    require_session(http_request)
    llm = request.llm
    model = llm.model.strip()
    secret = llm.api_key.strip()
    if not model:
        raise HTTPException(status_code=400, detail="Provide the model id for the LLM endpoint.")
    try:
        client = make_client(llm, timeout=min(settings.LLM_TIMEOUT, VERIFY_TIMEOUT), max_retries=0)
        reply = chat(
            client,
            [{"role": "user", "content": VERIFY_PROMPT}],
            max_tokens=512,
            model=model,
            allow_empty=True,
        )
    except EndpointError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        return LLMVerifyResult(ok=False, model=model, error=redact(describe_error(exc), secret)[:300])
    return LLMVerifyResult(ok=True, model=model, reply=reply.strip()[:200])


@app.delete("/api/cache")
def clear_cache(request: Request) -> dict[str, int]:
    require_session(request)
    settings.ensure_dirs()
    removed = 0
    for path in settings.SPEC_CACHE_DIR.glob("*.json"):
        path.unlink(missing_ok=True)
        removed += 1
    return {"removed": removed}


if __name__ == "__main__":  # pragma: no cover
    import uvicorn

    uvicorn.run("backend.main:app", host="127.0.0.1", port=8000, reload=True)
