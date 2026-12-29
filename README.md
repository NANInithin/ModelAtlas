# ModelAtlas

ModelAtlas turns a Hugging Face model id and/or a technical blog / arXiv URL into three views of that model:

1. **Macro mindmap** - the whole spine in React Flow, with expandable layer groups and a colour-coded mini-map of every layer.
2. **Forward-pass inspector** - an animated, step-by-step walk through one layer (norm, QKV + RoPE, attention pattern, residual, MoE router, activation curve).
3. **Infographic poster** - a self-contained dark-mode poster with PNG (2x) and SVG export.

The design rule is *deterministic math first*: every number on screen (parameter counts, tensor shapes, KV-cache bytes) is computed in Python from `config.json` and the safetensors index. The LLM only writes prose, and training details are quoted from the source or marked "Not disclosed".

## Quick start

```bash
cd /home/naninithin/Documents/ModelAtlas

# backend environment (uv)
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -r backend/requirements.txt

# optional: point ModelAtlas at any OpenAI-compatible LLM endpoint (see below)
cp .env.example .env

# frontend
(cd frontend && npm install)

# run both servers
./scripts/dev.sh
```

Then open <http://localhost:5173>. The backend listens on <http://127.0.0.1:8000>.

To run them separately:

```bash
.venv/bin/uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
(cd frontend && npm run dev)
```

## What works without an LLM endpoint

- **Hugging Face models**: fully analysed. Parameter counts, layer groups, tensor shapes and KV cache are computed in Python; the summary and explanations fall back to deterministic templates.
- **Presets**: three pre-cached models are bundled with the frontend, so the UI is usable even with the backend offline. They are listed under **Registry** → **Presets**.
- **Paper / blog URLs**: require a signed-in account and an LLM endpoint. Use your own provider key or configure `LLM_BASE_URL` and `LLM_MODEL` on the server. Hyperparameters are extracted from the source with evidence quotes.

## Bring your own key

The public atlas runs without a server-side LLM key. Use **Sign in** in the top bar when you want to test or use an OpenAI-compatible provider. The adjacent key button opens the provider settings. You can save the base URL, model ID, and API key in your browser before signing in. The provider list prefills the base URL, and **Custom** accepts another endpoint.

For local development, create or update an account with `.venv/bin/python -m backend.auth you@example.com`. The command prompts for a password and stores an Argon2 hash in `accounts.sqlite3` under the cache directory. Set `MODELATLAS_SESSION_SECURE=0` in `.env` for development over plain HTTP. Production uses secure cookies by default.

- **Storage is the visitor's choice.** "Until I close this tab" keeps the key in `sessionStorage`, "On this device until I clear it" keeps it in `localStorage`. Nothing is saved until one of the two is chosen, and "Forget key" removes it again.
- **Test connection** sends one short prompt to the endpoint and shows the reply or the provider's error.
- **Use.** Every analysis request then carries the endpoint as `llm: { base_url, model, api_key }` in its JSON body. The server uses it for that request only and never stores or logs it; provider error text is scrubbed of keys before it is returned.
- **Endpoint rules.** The base URL must be a public `http(s)` address. Private, loopback, link-local, metadata and shared-address-space addresses are refused with HTTP 400, redirects are not followed, and the endpoint is checked again on every request. `MODELATLAS_BYOK_ALLOW_PRIVATE=1` lifts the address rule for a self-hosted instance that should reach a model server on its own network.
- **Caching.** A spec compiled with a visitor endpoint is cached under a scope derived from the endpoint URL and model, never from the key: a narrative written by one model is not served to someone using another, and a visitor never receives a spec compiled with the server's endpoint. Everyone who uses the same endpoint URL and model shares that cached spec; it holds no key material.
- **Fallback.** A request without `llm` uses the server's own `LLM_BASE_URL` / `LLM_MODEL` / `LLM_API_KEY`, exactly as before.

## How the numbers are produced

| Quantity | Source |
| --- | --- |
| Total parameters | `model.safetensors.index.json` when it agrees with the config formula within 1%, otherwise the formula (with a warning) |
| Active parameters | embedding + every attention block + top-k routed experts + shared experts + router + dense FFNs + final norm + untied LM head |
| Per-layer tensor shapes | `hidden_size`, head counts, `head_dim`, `intermediate_size`, MLA ranks and expert counts from `config.json` |
| KV cache per token | `2 x layers x kv_heads x head_dim x bytes`; for MLA, `layers x (kv_lora_rank + qk_rope_head_dim) x bytes` |
| Layer groups | consecutive layers are merged while their block type, attention and FFN configuration are identical; dense / MoE / sparse-attention / vision / embedding / LM head stay separate |

The LLM (any OpenAI-compatible chat completions endpoint, selected with `LLM_BASE_URL` and `LLM_MODEL` or sent with the request by the visitor) receives those verified numbers and may only return prose: the summary, per-group explanations, tensor-flow notes and training specs. Its output has no numeric fields, and `merge_narrative` copies the prose onto the deterministic skeleton without touching numbers or group names.

Training specs (optimizer, precision, schedule, post-training, notes) are accepted only when the value embeds a verbatim quote from the full source text; otherwise the field is reset to `Not disclosed` and a warning is recorded.

## API

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/api/health` | status and preset count. Signed-in users can also see server LLM configuration |
| GET | `/api/presets` | preset summaries |
| GET | `/api/presets/{id}` | a full pre-cached `ArchitectureSpec` |
| GET | `/api/registry` | the signed-in account's saved models, most recently saved first. Requires sign-in |
| GET | `/api/registry/{id}` | one saved `ArchitectureSpec`. Requires sign-in |
| POST | `/api/registry` | save the `ArchitectureSpec` in the request body to the account's registry. Requires sign-in |
| DELETE | `/api/registry/{id}` | remove a saved model. Requires sign-in |
| GET | `/api/auth/session` | current account email or `null` |
| POST | `/api/auth/login` | sign in with email and password |
| POST | `/api/auth/logout` | revoke the current browser session |
| POST | `/api/analyze` | Analyze a Hugging Face model ID, a paper or blog URL, or both. URL analysis, BYOK, configured server credentials, and `force_refresh` require sign-in |
| POST | `/api/llm/verify` | Send a short test prompt to a BYOK provider. Requires sign-in |
| DELETE | `/api/cache` | Drop compiled specs. Requires sign-in |

Protected writes use the browser session cookie and the `X-ModelAtlas-Request: 1` header; the registry reads are sent with the same header.

## Environment variables

| Variable | Default | Meaning |
| --- | --- | --- |
| `LLM_BASE_URL` | empty | OpenAI-compatible base URL, e.g. `https://api.openai.com/v1` or `http://127.0.0.1:11434/v1`. Together with `LLM_MODEL` it enables the narrative and paper extraction |
| `LLM_MODEL` | empty | model id sent to that endpoint |
| `LLM_API_KEY` | empty | API key, optional so keyless local servers (Ollama, llama.cpp, vLLM) work. Never stored in code; read from the environment or a local `.env` |
| `LLM_JSON_MODE` | `auto` | `auto` tries `response_format=json_object` and retries without it; `on` / `off` force one behaviour |
| `LLM_REASONING_EFFORT` | empty | reasoning effort; sent only when set, because most providers reject it |
| `LLM_TIMEOUT` | `300` | request timeout in seconds |
| `HF_TOKEN` | empty | Optional Hugging Face token (rate limits, gated repos) |
| `MODELATLAS_CACHE_DIR` | `./cache` | local cache root |
| `MODELATLAS_CORS_ORIGINS` | localhost 5173 / 4173 | comma-separated allowed origins |
| `MODELATLAS_BYOK_ALLOW_PRIVATE` | empty | `1` lets a visitor-supplied LLM endpoint point at a private, loopback or link-local address; only for a self-hosted instance |

There is no built-in provider: with `LLM_BASE_URL` and `LLM_MODEL` empty the app runs in deterministic mode. MiniMax is one of the compatible providers:

```bash
LLM_BASE_URL=https://api.minimax.io/v1
LLM_MODEL=MiniMax-M4
LLM_API_KEY=...
```

The older `MINIMAX_*` variables are still read as deprecated per-variable fallbacks (`LLM_*` wins).

## Caching

`./cache/` holds three directories:

- `hf/` - the lightweight Hugging Face files that were fetched
- `urls/` - extracted text of fetched pages / PDFs, keyed by URL hash
- `specs/` - compiled `ArchitectureSpec` JSON, keyed by `sha256(CACHE_VERSION | model_id | url | scope)`, where `scope` is empty for the server's endpoint and derived from the URL and model of a visitor-supplied one (never from its key)

A repeated analyze request is served from `specs/` in well under a second and is flagged with `cache_hit: true`. A spec whose narrative was expected but could not be produced (wrong key, provider outage) is not cached, so the next request tries again.

## Zero weight downloads

Only `config.json`, `model.safetensors.index.json`, `README.md` and the `modeling_*.py` files referenced by `auto_map` are fetched. A deny-list of weight extensions (`.safetensors`, `.bin`, `.pt`, `.gguf`, `.onnx`, ...) is checked before every download, so a weight file can never be requested.

## Presets

| Id | Model | Source |
| --- | --- | --- |
| `qwen3-30b-a3b` | Qwen/Qwen3-30B-A3B | Hugging Face metadata |
| `deepseek-v3` | deepseek-ai/DeepSeek-V3 | Hugging Face metadata |
| `minimax-m4` | MiniMax-M4 | hyperparameters quoted from its technical report, each quote verified against the fetched text |

Regenerate them with:

```bash
.venv/bin/python -m backend.scripts.build_presets
```

This rewrites `backend/presets/` and copies the result into `frontend/src/presets/`.

## Registry

**Registry** in the top bar is where a signed-in account keeps the models it wants to reuse; the presets are one section of the same menu. Every account has its own list, stored on the server in the `registry` table of `accounts.sqlite3` under the cache directory, next to the accounts and sessions.

- **Save the current model** stores the spec that is on screen as it is. Saving a model that is already saved replaces that entry (the button then reads **Update the saved copy**), so there is one entry per model.
- **My models** lists the saved models, most recently saved first, with their parameter count, layer count and the date they were saved. Choosing one loads it from the registry without analyzing the model or calling the LLM again; the bin button removes it.
- **Presets** lists the bundled demo models.
- Signed out, the menu still offers the presets and asks for sign-in before anything can be saved.
- An account can keep 200 models; saving beyond that drops its oldest entry. A spec over 4 MB is refused.

A saved spec holds no key material: `byok.py` keeps a visitor's key out of every spec, and the registry stores nothing else.

## Full screen and exports

- **Full screen** (the button in the top-right corner of each view, or `F`) shows the current view on its own: mindmap, forward pass, poster or 3D. A slim bar switches between the views and leaves full screen; `F` or `Esc` does the same.
- **Poster**: the footer prints the site link beside "Generated by ModelAtlas", in the SVG and in the PNG exported from it.
- **3D**: **PNG** saves the current view, and **Record** saves a video of the play, as *One layer* (the forward pass inside the selected layer, step by step) or *End to end* (one token up the tower, through every layer). The video is saved when the play ends or when **Stop** is pressed, and is dropped if the view is left before that.
- The WebGL canvas holds the scene only, so every exported frame is composed on a 2D canvas: the model name, the layer and step the view is on, the labels of the scene, the description lines and the footer with the site link are in the PNG and in every frame of the video.
- Video needs `MediaRecorder` and `canvas.captureStream`; a browser without them says so when **Record** is pressed. The file is WebM (VP9 or VP8) when the browser offers it, otherwise MP4, at 30 frames a second.

## Tests

```bash
.venv/bin/python -m pytest backend/tests -q
(cd frontend && npm run build)      # tsc -b && vite build
```

## Deploy to UpCloud

CI publishes the tested container to GHCR on pushes to `main`. The manual production workflow connects to UpCloud over Tailscale and deploys that verified image to the shared Caddy network. See the [deployment runbook](deploy/README.md).

## Project layout

```text
backend/
  main.py              FastAPI app: /api/analyze, /api/presets, /api/registry, /api/health, /api/cache, /api/llm/verify
  ingestor.py          zero-weight-download Hugging Face fetcher + URL / PDF text extraction
  analyzer.py          deterministic parameter, shape and KV-cache maths
  compiler.py          OpenAI-compatible LLM call, JSON repair, narrative merge
  byok.py              bring-your-own-key endpoint rules, key redaction
  grounding.py         quote verification for training specs and paper evidence
  schemas.py           pydantic models (ArchitectureSpec and friends)
  registry.py          per-account registry of saved specs (SQLite, beside the accounts)
  presets/             pre-cached demo specs (+ sources/ for the paper preset)
  scripts/             build_presets.py
  tests/               pytest suite
frontend/
  src/App.tsx          search bar, registry menu, mode switcher, full screen, model header
  src/types.ts         TypeScript mirror of ArchitectureSpec
  src/lib/             api client, BYOK settings storage and provider list, formatting, theme, activation curves, poster SVG builder, site link
  src/components/      MacroMindmap, LayerInspector, InfographicPoster, LayerDetailDrawer, LlmSettings, RegistryMenu, three/ (3D view, engine, PNG and video capture)
  src/presets/         bundled preset JSON (works with the backend offline)
scripts/dev.sh         start backend + frontend
cache/                 local caches
```

## Known limits

- The paper / blog path needs an LLM endpoint (the visitor's key or `LLM_BASE_URL` + `LLM_MODEL` on the server); it is not available in deterministic mode.
- Providers disagree on optional request parameters. The compiler starts with the richest request and drops whatever the server rejects (`response_format`, `reasoning_effort`, `max_completion_tokens` swapped for `max_tokens`, `temperature`), and it reads the reply from `content`, content parts or `reasoning_content`.
- Poster text metrics are measured in the browser, so line breaks can shift slightly between operating systems.
