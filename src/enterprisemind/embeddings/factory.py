"""Select the implemented embedding provider from validated configuration."""

from enterprisemind.core.config import EmbeddingSettings
from .base import EmbeddingProvider
from .ollama import OllamaEmbeddingProvider


def create_embedding_provider(settings: EmbeddingSettings) -> EmbeddingProvider:
    """Construct a provider without contacting the model service."""
    if settings.provider == "ollama":
        return OllamaEmbeddingProvider(settings)
    raise ValueError(f"Unsupported embedding provider: {settings.provider}")
