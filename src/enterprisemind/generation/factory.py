"""Choose only an implemented generation provider from validated configuration."""

from enterprisemind.core.config import GenerationSettings
from .base import GenerationProvider
from .ollama import OllamaGenerationProvider


def create_generation_provider(settings: GenerationSettings) -> GenerationProvider:
    if settings.provider == "ollama":
        return OllamaGenerationProvider(settings)
    raise ValueError(f"Unsupported generation provider: {settings.provider}")
