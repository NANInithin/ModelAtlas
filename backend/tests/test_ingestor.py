"""Zero-download Hugging Face ingestion and URL text extraction."""

from __future__ import annotations

import pytest

from backend import config as settings
from backend.errors import IngestionError, ModelNotFoundError, UnsupportedModelError
from backend.ingestor import (
    fetch_hf_metadata,
    fetch_url_text,
    html_to_text,
    is_weight_file,
    pdf_to_text,
    plan_files,
    select_relevant_chunks,
)


def test_weight_detection():
    for name in ("model-00001-of-00002.safetensors", "pytorch_model.bin", "weights.gguf", "model.onnx", "model.pt"):
        assert is_weight_file(name)
    for name in ("config.json", "model.safetensors.index.json", "README.md", "modeling_deepseek.py"):
        assert not is_weight_file(name)


def test_plan_files_never_includes_weights():
    names = [
        "model-00001-of-00002.safetensors",
        "pytorch_model.bin",
        "config.json",
        "README.md",
        "model.safetensors.index.json",
        "generation_config.json",
        "modeling_x.py",
    ]
    planned = plan_files(names, {"auto_map": {"AutoModelForCausalLM": "modeling_x.XForCausalLM"}})
    assert planned == ["config.json", "model.safetensors.index.json", "README.md", "generation_config.json", "modeling_x.py"]


def test_plan_files_handles_list_valued_auto_map():
    planned = plan_files(
        ["config.json", "modeling_y.py", "configuration_y.py"],
        {"auto_map": {"AutoModel": ["modeling_y.YModel", "modeling_y.YForCausalLM"], "AutoConfig": "configuration_y.YConfig"}},
    )
    assert planned == ["config.json", "configuration_y.py", "modeling_y.py"]


def test_real_moe_model_is_fetched_without_weights(hf_bundles):
    bundle = hf_bundles["qwen"]
    assert bundle.config["num_experts"] == 128
    assert bundle.index is not None and bundle.index["weight_map"]
    assert len(bundle.readme) > 500
    assert all(not is_weight_file(name) for name in bundle.fetched)
    cached_weights = [p.name for p in settings.HF_CACHE_DIR.rglob("*") if p.is_file() and is_weight_file(p.name)]
    assert cached_weights == []


def test_custom_code_referenced_by_auto_map_is_fetched(hf_bundles):
    bundle = hf_bundles["deepseek"]
    assert "modeling_deepseek.py" in bundle.modeling_files
    assert "class DeepseekV3" in bundle.modeling_files["modeling_deepseek.py"]


def test_unknown_repository_raises_model_not_found():
    with pytest.raises(ModelNotFoundError):
        fetch_hf_metadata("model-atlas-tests/this-repository-does-not-exist")


def test_repository_without_config_is_rejected(monkeypatch):
    class Sibling:
        def __init__(self, name: str, size: int) -> None:
            self.rfilename = name
            self.size = size

    class Info:
        sha = "deadbeef"
        siblings = [Sibling("model.safetensors", 4_000_000_000)]

    monkeypatch.setattr("huggingface_hub.HfApi.model_info", lambda self, *args, **kwargs: Info())
    with pytest.raises(UnsupportedModelError):
        fetch_hf_metadata("fake/weights-only")


def test_html_to_text_uses_tex_and_drops_scripts():
    html = (
        "<html><head><title>Report</title><style>p{}</style></head><body>"
        "<script>evil()</script><p>Hello <math alttext='x^2'><mi>x</mi></math> world.</p>"
        "<p>Second paragraph.</p></body></html>"
    )
    text, title = html_to_text(html)
    assert title == "Report"
    assert "evil" not in text and "p{}" not in text
    assert "x^2" in text and "Hello" in text and "Second paragraph." in text


def make_pdf(body: str) -> bytes:
    stream = f"BT /F1 18 Tf 20 100 Td ({body}) Tj ET".encode()
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 200] /Contents 4 0 R "
        b"/Resources << /Font << /F1 5 0 R >> >> >>",
        b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n" + stream + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for number, obj in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{number} 0 obj\n".encode() + obj + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n".encode() + b"0000000000 65535 f \n"
    for offset in offsets:
        out += f"{offset:010d} 00000 n \n".encode()
    out += f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    return bytes(out)


def test_pdf_to_text():
    assert "Hello ModelAtlas" in pdf_to_text(make_pdf("Hello ModelAtlas"))


def test_select_relevant_chunks_respects_budget_and_order():
    text = "\n\n".join(
        ["filler paragraph about nothing in particular. " * 20] * 10
        + ["The optimizer is Muon with a peak learning rate of 2e-4."]
        + ["more filler. " * 40] * 10
    )
    selected = select_relevant_chunks(text, ["optimizer", "learning rate"], budget=2000)
    assert "Muon" in selected
    assert len(selected) <= 2000
    assert "more filler" not in selected
    # a budget smaller than one chunk still yields the best-matching passage
    assert "Muon" in select_relevant_chunks(text, ["optimizer", "learning rate"], budget=100)


def test_arxiv_url_is_fetched_and_cached():
    try:
        bundle = fetch_url_text("https://arxiv.org/abs/2612.11484")
    except IngestionError as exc:
        pytest.skip(f"arXiv is unreachable: {exc}")
    assert bundle.kind == "html"
    assert "hidden size of 7,168" in bundle.text
    assert "384 routed experts" in bundle.text
    again = fetch_url_text("https://arxiv.org/abs/2612.11484")
    assert again.cached and again.text == bundle.text


def test_non_http_url_is_rejected():
    with pytest.raises(IngestionError):
        fetch_url_text("ftp://example.com/paper.pdf")
