"""Error hierarchy: one named type per failure mode, so callers match on type."""

from __future__ import annotations

__all__ = [
    "AnswerLabError",
    "ConfigError",
    "IngestionError",
    "ExtractionError",
    "ChunkingError",
    "EmbeddingError",
    "RetrievalError",
    "GenerationError",
    "EvaluationError",
    "ArtifactError",
]


class AnswerLabError(Exception):
    """Base class for every error raised by this package."""


class ConfigError(AnswerLabError):
    """Raised when configuration is missing, malformed or contradictory."""


class IngestionError(AnswerLabError):
    """Raised when a document cannot be discovered, read or written."""


class ExtractionError(IngestionError):
    """Raised when text cannot be extracted from a document."""


class ChunkingError(AnswerLabError):
    """Raised when chunking parameters are invalid or chunking fails."""


class EmbeddingError(AnswerLabError):
    """Raised when an embedding request fails or returns an invalid vector."""


class EmbeddingContentError(EmbeddingError):
    """Raised when the endpoint's content safety screening rejects an input."""


class RetrievalError(AnswerLabError):
    """Raised when the vector index cannot be built or queried."""


class GenerationError(AnswerLabError):
    """Raised when a generation request fails or returns an invalid payload."""


class EvaluationError(AnswerLabError):
    """Raised when an evaluation dataset or metric computation is invalid."""


class ArtifactError(AnswerLabError):
    """Raised when a stored artefact is missing or unreadable."""
