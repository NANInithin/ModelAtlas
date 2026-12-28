"""Regenerate the pre-cached demo presets in backend/presets/.

Run from the project root:

    .venv/bin/python -m backend.scripts.build_presets

Hugging Face presets are compiled from live Hub metadata with the
deterministic analyzer (no weights are downloaded).  The MiniMax-M4 preset
is compiled from the hyperparameters quoted in its technical report
(presets/sources/*.paper.json); every quoted number is checked against the
fetched report text before anything is compiled.

Every preset also gets a toy-scale forward pass (<id>.toy.json, see
backend/toy.py) that the 3D view animates.
"""

from __future__ import annotations

import json
import shutil

from .. import config as settings
from ..analyzer import Arch, analyze
from ..grounding import check_evidence, extract_training_specs, verify_quotes
from ..ingestor import fetch_hf_metadata, fetch_url_text
from ..schemas import ArchitectureSpec, PaperArchConfig, SourceInfo
from ..toy import build_bundle

HF_PRESETS: dict[str, dict[str, str]] = {
    "qwen3-30b-a3b": {
        "model_id": "Qwen/Qwen3-30B-A3B",
        "description": "48-layer MoE, 128 experts, top-8 routing, GQA",
    },
    "deepseek-v3": {
        "model_id": "deepseek-ai/DeepSeek-V3",
        "description": "61 layers, MLA latent KV cache, 256 experts, top-8 + 1 shared",
    },
}
PAPER_PRESETS: dict[str, dict[str, str]] = {
    "minimax-m4": {
        "source": "minimax-m4.paper.json",
        "description": "68 layers, MSA2 sparse attention, 384 experts, top-4 + 1 shared",
    },
}


def build_hf(model_id: str) -> tuple[ArchitectureSpec, Arch]:
    bundle = fetch_hf_metadata(model_id)
    source = SourceInfo(
        model_id=model_id,
        revision=bundle.revision,
        readme_url=f"https://huggingface.co/{model_id}",
        files_fetched=bundle.fetched,
    )
    spec = analyze(bundle.config, bundle.index, model_name=model_id, source_type="huggingface", source=source)
    spec.training_specs = extract_training_specs(bundle.readme)
    spec.warnings.extend(bundle.warnings)
    spec.generator = "preset"
    return spec, Arch.from_config(bundle.config, bundle.index)


def build_paper(source_file: str) -> tuple[ArchitectureSpec, Arch]:
    raw = json.loads((settings.PRESETS_DIR / "sources" / source_file).read_text(encoding="utf-8"))
    training = raw.pop("training_specs", {})
    paper = PaperArchConfig.model_validate(raw)
    bundle = fetch_url_text(paper.source_url)
    grounding_warnings = check_evidence(paper, bundle.text)
    source = SourceInfo(url=bundle.url, title=bundle.title, evidence=paper.evidence)
    spec = analyze(paper=paper, model_name=paper.model_name, source_type="paper_url", source=source)
    spec.warnings = grounding_warnings + spec.warnings
    for field, value in training.items():
        spec.warnings.extend(verify_quotes(field, value, bundle.text))
        setattr(spec.training_specs, field, value)
    spec.generator = "preset"
    return spec, Arch.from_paper(paper)


def write_preset(preset_id: str, spec: ArchitectureSpec, arch: Arch, description: str) -> dict[str, str]:
    """Write the spec and its toy forward pass; return the manifest entry."""

    (settings.PRESETS_DIR / f"{preset_id}.json").write_text(
        spec.model_dump_json(indent=2) + "\n", encoding="utf-8"
    )
    toy = build_bundle(arch, spec.model_name)
    (settings.PRESETS_DIR / f"{preset_id}.toy.json").write_text(toy.model_dump_json() + "\n", encoding="utf-8")
    print(f"   toy: {len(toy.traces)} block trace(s), {sum(len(t.values) for tr in toy.traces for t in tr.tensors + tr.matrices):,} values")
    return {
        "id": preset_id,
        "file": f"{preset_id}.json",
        "toy": f"{preset_id}.toy.json",
        "description": description,
    }


def main() -> None:
    settings.ensure_dirs()
    settings.PRESETS_DIR.mkdir(parents=True, exist_ok=True)
    manifest: list[dict[str, str]] = []
    for preset_id, cfg in HF_PRESETS.items():
        spec, arch = build_hf(cfg["model_id"])
        manifest.append(write_preset(preset_id, spec, arch, cfg["description"]))
        print(f"{preset_id}: {spec.metrics.total_params:,} total / {spec.metrics.active_params:,} active")
    for preset_id, cfg in PAPER_PRESETS.items():
        spec, arch = build_paper(cfg["source"])
        manifest.append(write_preset(preset_id, spec, arch, cfg["description"]))
        print(f"{preset_id}: {spec.metrics.total_params:,} total / {spec.metrics.active_params:,} active")
        for warning in spec.warnings:
            print(f"   note: {warning}")
    (settings.PRESETS_DIR / "index.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    frontend_presets = settings.ROOT / "frontend" / "src" / "presets"
    if frontend_presets.parent.is_dir():
        frontend_presets.mkdir(parents=True, exist_ok=True)
        for entry in manifest:
            for key in ("file", "toy"):
                shutil.copyfile(settings.PRESETS_DIR / entry[key], frontend_presets / entry[key])
        shutil.copyfile(settings.PRESETS_DIR / "index.json", frontend_presets / "index.json")
        print(f"copied {len(manifest)} presets to {frontend_presets}")


if __name__ == "__main__":
    main()
