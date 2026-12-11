"""Provider-independent generation contract and operational errors."""

from typing import Protocol
from .models import GenerationIdentity, GenerationResponse


class GenerationError(RuntimeError):
    """A service/model/transport failure, never an evidence-not-found result."""


class GenerationUnavailableError(GenerationError):
    """The service timed out or cannot be reached."""


class GenerationModelError(GenerationError):
    """The requested model is absent, incompatible or changed identity."""


class GenerationResponseError(GenerationError):
    """The provider envelope is unusable; raw model content has separate validation."""


class GenerationProvider(Protocol):
    @property
    def identity(self) -> GenerationIdentity: ...

    def generate(self, messages: list[dict[str, str]], schema: dict) -> GenerationResponse: ...
