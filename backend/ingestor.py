"""Zero-weight-download metadata ingestion.

Hugging Face
    Only lightweight text files are fetched: config.json, the safetensors
    index, README.md and the custom modeling code referenced by auto_map.
    A deny-list guard runs before every download, so a .safetensors / .bin
    weight file can never be requested.

arXiv / blogs / PDFs
    HTML is parsed with BeautifulSoup (LaTeXML math is replaced by its TeX
    source), PDFs with pypdf.  Extracted text is cached by URL hash.
"""

from __future__ import annotations

import hashlib
import json
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from typing import Any, Iterable, Optional
from urllib.parse import urlsplit, urlunsplit

import httpx
from bs4 import BeautifulSoup

from . import config as settings
from .errors import IngestionError, ModelNotFoundError, UnsupportedModelError

# Extensions that may hold model weights.  Never requested, never downloaded.
WEIGHT_EXTENSIONS = (
    ".safetensors",
    ".bin",
    ".pt",
    ".pth",
    ".ckpt",
    ".gguf",
    ".ggml",
    ".onnx",
    ".h5",
    ".msgpack",
    ".npz",
    ".pkl",
    ".pickle",
    ".pt2",
    ".tflite",
    ".mlmodel",
    ".engine",
    ".pte",
)

MAX_METADATA_BYTES = 16 * 1024 * 1024      # per metadata file (index files can be a few MB)
MAX_HTML_BYTES = 8 * 1024 * 1024
MAX_PDF_BYTES = 48 * 1024 * 1024
USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/126.0 Safari/537.36 ModelAtlas/1.0"
)

BLOCK_TAGS = {
    "p", "div", "section", "article", "li", "ul", "ol", "h1", "h2", "h3", "h4", "h5", "h6",
    "table", "tr", "td", "th", "blockquote", "pre", "figcaption", "header", "footer", "main",
    "aside", "nav", "br", "hr", "dl", "dt", "dd", "figure", "details", "summary",
}


def is_weight_file(name: str) -> bool:
    lower = name.lower()
    return any(lower.endswith(ext) for ext in WEIGHT_EXTENSIONS)


# ---------------------------------------------------------------------------
# Hugging Face
# ---------------------------------------------------------------------------


@dataclass
class HFBundle:
    model_id: str
    revision: Optional[str] = None
    config: dict[str, Any] = field(default_factory=dict)
    index: Optional[dict[str, Any]] = None
    readme: str = ""
    modeling_files: dict[str, str] = field(default_factory=dict)
    file_names: list[str] = field(default_factory=list)
    fetched: list[str] = field(default_factory=list)
    sizes: dict[str, int] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


def _auto_map_files(config: dict[str, Any]) -> list[str]:
    """Custom-code files referenced by auto_map (e.g. modeling_deepseek.py)."""

    found: list[str] = []

    def walk(cfg: Any) -> None:
        if not isinstance(cfg, dict):
            return
        auto_map = cfg.get("auto_map")
        if isinstance(auto_map, dict):
            for value in auto_map.values():
                for item in value if isinstance(value, list) else [value]:
                    if not isinstance(item, str) or "." not in item:
                        continue
                    module = item.rsplit(".", 1)[0]
                    if module.endswith(".py"):
                        found.append(module)
                    elif re.fullmatch(r"[\w/]+", module):
                        found.append(f"{module}.py")
        for key in ("text_config", "vision_config", "audio_config", "llm_config", "decoder"):
            walk(cfg.get(key))

    walk(config)
    return sorted(set(found))


def plan_files(file_names: Iterable[str], config: dict[str, Any]) -> list[str]:
    """The exact set of files ModelAtlas is allowed to fetch from a repo."""

    names = list(file_names)
    lower = {n.lower(): n for n in names}
    wanted: list[str] = []

    def add(name: Optional[str]) -> None:
        if name and name in names and name not in wanted and not is_weight_file(name):
            wanted.append(name)

    add(lower.get("config.json"))
    indexes = [n for n in names if n.lower().endswith(".safetensors.index.json")]
    preferred = next((n for n in indexes if n.lower() == "model.safetensors.index.json"), None)
    add(preferred or (sorted(indexes)[0] if indexes else None))
    add(next((n for n in names if n.lower() == "readme.md"), None))
    for extra in ("generation_config.json", "params.json"):
        add(lower.get(extra))
    for code in _auto_map_files(config):
        add(lower.get(code.lower()))
    return wanted


def fetch_hf_metadata(model_id: str, *, token: Optional[str] = None, force: bool = False) -> HFBundle:
    """Fetch config.json, the safetensors index, README.md and auto_map code.

    Never downloads weights.  Raises ModelNotFoundError / UnsupportedModelError
    with user-facing messages.
    """

    settings.ensure_dirs()
    token = token or settings.HF_TOKEN
    try:
        from huggingface_hub import HfApi, hf_hub_download

        try:
            from huggingface_hub.errors import EntryNotFoundError, HfHubHTTPError, RepositoryNotFoundError
        except ImportError:  # huggingface_hub < 1.0
            from huggingface_hub.utils import EntryNotFoundError, HfHubHTTPError, RepositoryNotFoundError
    except ImportError as exc:  # pragma: no cover
        raise IngestionError(f"huggingface_hub is not installed: {exc}") from exc

    api = HfApi(token=token)
    try:
        info = api.model_info(model_id, files_metadata=True)
    except RepositoryNotFoundError as exc:
        raise ModelNotFoundError(
            f"Hugging Face repository '{model_id}' was not found, or it is private."
        ) from exc
    except HfHubHTTPError as exc:
        status = getattr(getattr(exc, "response", None), "status_code", None)
        if status in (401, 403):
            raise ModelNotFoundError(
                f"Repository '{model_id}' is gated or private. Set HF_TOKEN to access it."
            ) from exc
        raise IngestionError(f"Hugging Face API error for '{model_id}': {exc}") from exc
    except Exception as exc:  # network, DNS, timeouts
        raise IngestionError(f"Could not reach Hugging Face for '{model_id}': {exc}") from exc

    siblings = info.siblings or []
    names = [s.rfilename for s in siblings]
    sizes = {s.rfilename: int(s.size) for s in siblings if getattr(s, "size", None) is not None}
    revision = getattr(info, "sha", None)
    bundle = HFBundle(model_id=model_id, revision=revision, file_names=names, sizes=sizes)

    def download(name: str) -> str:
        if is_weight_file(name):
            raise IngestionError(f"Refusing to download weight file '{name}'.")
        size = sizes.get(name)
        if size is not None and size > MAX_METADATA_BYTES:
            raise IngestionError(f"Metadata file '{name}' is unexpectedly large ({size} bytes); skipped.")
        path = hf_hub_download(
            repo_id=model_id,
            filename=name,
            revision=revision,
            cache_dir=str(settings.HF_CACHE_DIR),
            token=token,
            force_download=force,
        )
        return Path(path).read_text(encoding="utf-8", errors="replace")

    if "config.json" not in names:
        raise UnsupportedModelError(
            f"'{model_id}' has no config.json, so it is not a transformers model ModelAtlas can analyse."
        )
    try:
        bundle.config = json.loads(download("config.json"))
    except EntryNotFoundError as exc:
        raise UnsupportedModelError(f"'{model_id}' has no readable config.json.") from exc
    except json.JSONDecodeError as exc:
        raise UnsupportedModelError(f"config.json of '{model_id}' is not valid JSON: {exc}") from exc
    bundle.fetched.append("config.json")

    rest = [n for n in plan_files(names, bundle.config) if n != "config.json"]
    texts: dict[str, str] = {}
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = {pool.submit(download, name): name for name in rest}
        for future in as_completed(futures):
            name = futures[future]
            try:
                texts[name] = future.result()
                bundle.fetched.append(name)
            except Exception as exc:
                bundle.warnings.append(f"Could not fetch {name}: {exc}")

    for name, text in texts.items():
        low = name.lower()
        if low.endswith(".safetensors.index.json"):
            try:
                bundle.index = json.loads(text)
            except json.JSONDecodeError as exc:
                bundle.warnings.append(f"{name} is not valid JSON: {exc}")
        elif low == "readme.md":
            bundle.readme = strip_front_matter(text)
        elif low.endswith(".py"):
            bundle.modeling_files[name] = text
    bundle.fetched.sort()
    return bundle


def strip_front_matter(text: str) -> str:
    """Remove the YAML header of a Hugging Face model card."""

    if text.startswith("---"):
        parts = text.split("---", 2)
        if len(parts) == 3:
            return parts[2].lstrip()
    return text


# ---------------------------------------------------------------------------
# URLs: arXiv, blogs, PDFs
# ---------------------------------------------------------------------------


@dataclass
class UrlBundle:
    url: str
    final_url: str
    kind: str          # html | pdf | markdown | text
    title: str = ""
    text: str = ""
    cached: bool = False


def _normalize_url(url: str) -> str:
    parts = urlsplit(url.strip())
    if parts.scheme not in ("http", "https"):
        raise IngestionError(f"Only http(s) URLs are supported: {url}")
    return urlunsplit((parts.scheme, parts.netloc, parts.path, parts.query, ""))


_ARXIV_RE = re.compile(
    r"^https?://(?:www.)?arxiv.org/(?:abs|pdf|html|format)/([0-9]{4}\.[0-9]{4,5}(?:v\d+)?)(?:\.pdf)?/?$",
    re.I,
)
_GITHUB_RE = re.compile(r"^https?://(?:www\.)?github\.com/([^/]+)/([^/#?]+)/?(?:tree/([^/?#]+))?$", re.I)


def _candidate_urls(url: str) -> list[str]:
    """Preferred sources for a URL, best first."""

    arxiv = _ARXIV_RE.match(url)
    if arxiv:
        paper_id = arxiv.group(1)
        return [f"https://arxiv.org/html/{paper_id}", f"https://arxiv.org/pdf/{paper_id}"]
    github = _GITHUB_RE.match(url)
    if github:
        owner, repo, branch = github.group(1), github.group(2), github.group(3) or "HEAD"
        return [f"https://raw.githubusercontent.com/{owner}/{repo}/{branch}/README.md", url]
    return [url]


def _http_get(url: str, timeout: float, max_bytes: int) -> tuple[bytes, str, str]:
    headers = {"User-Agent": USER_AGENT, "Accept": "text/html,application/xhtml+xml,application/pdf;q=0.9,*/*;q=0.8"}
    with httpx.Client(follow_redirects=True, timeout=timeout, headers=headers) as client:
        with client.stream("GET", url) as response:
            response.raise_for_status()
            chunks: list[bytes] = []
            total = 0
            for chunk in response.iter_bytes():
                total += len(chunk)
                if total > max_bytes:
                    raise IngestionError(f"{url} is larger than {max_bytes // (1024 * 1024)} MB; refusing to download it.")
                chunks.append(chunk)
            return b"".join(chunks), str(response.url), response.headers.get("content-type", "")


def _clean_text(text: str) -> str:
    text = text.replace("\u00a0", " ").replace("\u200b", "")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def html_to_text(html: str) -> tuple[str, str]:
    """Extract readable text and the page title from HTML."""

    soup = BeautifulSoup(html, "lxml")
    title = ""
    if soup.title and soup.title.string:
        title = soup.title.string.strip()
    for tag in soup(["script", "style", "noscript", "svg", "iframe", "form", "button", "template"]):
        tag.decompose()
    for math in soup.find_all("math"):
        tex = math.get("alttext") or math.get_text(" ", strip=True)
        math.replace_with(f" {tex} ")
    for tag in soup.find_all(BLOCK_TAGS):
        tag.insert_before("\n")
        tag.insert_after("\n")
    return _clean_text(soup.get_text(" ")), title


def pdf_to_text(data: bytes, max_pages: int = 160) -> str:
    from pypdf import PdfReader

    reader = PdfReader(BytesIO(data))
    pages: list[str] = []
    for page in reader.pages[:max_pages]:
        try:
            pages.append(page.extract_text() or "")
        except Exception:
            pages.append("")
    return _clean_text("\n\n".join(pages))


def _extract(data: bytes, content_type: str) -> tuple[str, str, str]:
    ctype = content_type.split(";")[0].strip().lower()
    if ctype == "application/pdf" or data[:5] == b"%PDF-":
        return "pdf", "", pdf_to_text(data)
    if "html" in ctype or data.lstrip()[:1] == b"<":
        text, title = html_to_text(data.decode("utf-8", errors="replace"))
        return "html", title, text
    decoded = data.decode("utf-8", errors="replace")
    return ("markdown" if "markdown" in ctype or decoded.lstrip().startswith("#") else "text"), "", _clean_text(decoded)


def fetch_url_text(url: str, *, force: bool = False, timeout: float = 40.0) -> UrlBundle:
    """Fetch a blog / paper / README URL and return its plain text (cached)."""

    settings.ensure_dirs()
    normalized = _normalize_url(url)
    key = hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:20]
    meta_path = settings.URL_CACHE_DIR / f"{key}.json"
    text_path = settings.URL_CACHE_DIR / f"{key}.txt"
    if not force and meta_path.exists() and text_path.exists():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            return UrlBundle(
                url=meta.get("url", normalized),
                final_url=meta.get("final_url", normalized),
                kind=meta.get("kind", "text"),
                title=meta.get("title", ""),
                text=text_path.read_text(encoding="utf-8"),
                cached=True,
            )
        except (OSError, json.JSONDecodeError):
            pass

    last_error: Optional[Exception] = None
    for candidate in _candidate_urls(normalized):
        try:
            data, final_url, content_type = _http_get(
                candidate, timeout, MAX_PDF_BYTES if candidate.lower().endswith(".pdf") else MAX_HTML_BYTES
            )
            kind, title, text = _extract(data, content_type)
        except Exception as exc:
            last_error = exc
            continue
        if len(text) < 200:
            last_error = IngestionError("the page contained almost no extractable text")
            continue
        text_path.write_text(text, encoding="utf-8")
        meta_path.write_text(
            json.dumps(
                {
                    "url": normalized,
                    "final_url": final_url,
                    "kind": kind,
                    "title": title,
                    "fetched_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        return UrlBundle(url=normalized, final_url=final_url, kind=kind, title=title, text=text)

    raise IngestionError(f"Could not extract text from {url}: {last_error}")


# ---------------------------------------------------------------------------
# text utilities for prompting
# ---------------------------------------------------------------------------


def split_chunks(text: str, chunk_chars: int = 1400) -> list[str]:
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks: list[str] = []
    current = ""
    for paragraph in paragraphs:
        if current and len(current) + len(paragraph) + 2 > chunk_chars:
            chunks.append(current)
            current = ""
        if len(paragraph) > chunk_chars:
            for i in range(0, len(paragraph), chunk_chars):
                chunks.append(paragraph[i : i + chunk_chars])
        elif current:
            current = f"{current}\n\n{paragraph}"
        else:
            current = paragraph
    if current:
        chunks.append(current)
    return chunks


def select_relevant_chunks(text: str, keywords: Iterable[str], budget: int = 24000) -> str:
    """Keyword-dense passages in document order, capped at a character budget.

    Keeps the LLM prompt small while making sure the sentences that state
    architecture and training facts are present.
    """

    chunks = split_chunks(text)
    keys = [k.lower() for k in keywords]
    scored = [(sum(chunk.lower().count(k) for k in keys), i) for i, chunk in enumerate(chunks)]
    scored = [item for item in scored if item[0] > 0]
    scored.sort(key=lambda item: (-item[0], item[1]))
    chosen: list[int] = []
    total = 0
    for _, index in scored:
        size = len(chunks[index])
        if total + size > budget:
            continue
        chosen.append(index)
        total += size
    if not chosen:
        if not scored:
            return text[:budget]
        # Budget smaller than one chunk: centre the excerpt on the first keyword hit.
        chunk = chunks[scored[0][1]]
        lower = chunk.lower()
        position = min((lower.find(key) for key in keys if lower.find(key) >= 0), default=0)
        start = max(0, position - budget // 4)
        return chunk[start : start + budget]
    chosen.sort()
    return "\n\n[...]\n\n".join(chunks[i] for i in chosen)
