"""Expected, user-facing errors raised by the ModelAtlas pipeline."""

from __future__ import annotations


class ModelAtlasError(Exception):
    """Base class for errors that map to a clean HTTP response."""

    status_code = 400


class ModelNotFoundError(ModelAtlasError):
    """The Hugging Face repository does not exist or is not accessible."""

    status_code = 404


class UnsupportedModelError(ModelAtlasError):
    """The repository exists but is not a transformer LM we can analyse."""

    status_code = 422


class IngestionError(ModelAtlasError):
    """An upstream source (HF Hub, arXiv, a blog) could not be read."""

    status_code = 502


class ExtractionError(ModelAtlasError):
    """Architecture extraction from prose requires a configured LLM endpoint."""

    status_code = 503
