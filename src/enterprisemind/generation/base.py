"""Provider-independent generation contract and operational errors."""

from typing import Protocol
from enterprisemind.generation.models import GenerationIdentity, GenerationResponse, ModelStage, ServiceFailure


class GenerationError(RuntimeError):
    """A service/model/transport failure, never an evidence-not-found result.

    Each provider fills in ``provider`` and ``model`` before the error leaves ``generate``, and a
    hosted provider adds the HTTP ``status_code`` it received. The user message is chosen from
    these fields, so a hosted outage is never reported as a local Ollama problem.
    """

    def __init__(self, message: str, *, provider: str | None = None, model: str | None = None,
                 status_code: int | None = None) -> None:
        super().__init__(message)
        self.provider = provider
        self.model = model
        self.status_code = status_code


class GenerationUnavailableError(GenerationError):
    """The service timed out, cannot be reached, is overloaded or rate limited."""


class GenerationModelError(GenerationError):
    """The requested model is absent, incompatible, changed identity or was rejected."""


class GenerationResponseError(GenerationError):
    """The provider envelope is unusable; raw model content has separate validation."""


class GenerationProvider(Protocol):
    @property
    def identity(self) -> GenerationIdentity: ...

    def generate(self, messages: list[dict[str, str]], schema: dict) -> GenerationResponse: ...


def service_failure(stage: ModelStage, error: GenerationError, *, provider: str | None = None,
                    model: str | None = None) -> ServiceFailure:
    """Describe a failed model call. ``provider``/``model`` are used only if the error has none."""
    return ServiceFailure(stage=stage, provider=error.provider or provider, model=error.model or model,
                          error_type=type(error).__name__, status_code=error.status_code)
