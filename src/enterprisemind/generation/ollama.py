"""Answer and routing model calls through LangChain's ``ChatOllama``.

ChatOllama builds the request, sends the JSON schema and parses the reply. This module keeps
what LangChain does not do: check which model answered, retry only safe failures, and turn
library errors into the application's own error types.
"""

from collections.abc import Callable
import logging
import re
import time
from typing import TypeVar

import httpx
from langchain_core.messages import AIMessage
from langchain_ollama import ChatOllama
from langsmith import tracing_context
import ollama

from enterprisemind.core.config import GenerationSettings
from enterprisemind.generation.base import (GenerationError, GenerationModelError, GenerationResponseError,
                                            GenerationUnavailableError)
from enterprisemind.generation.models import GenerationIdentity, GenerationResponse

logger = logging.getLogger(__name__)
Result = TypeVar("Result")
TOKEN_COUNTS = ("prompt_eval_count", "eval_count", "prompt_eval_cached_count")
DURATIONS = ("total_duration", "load_duration", "prompt_eval_duration", "eval_duration")


def _tagged(name: str) -> str:
    if ":" in name.rsplit("/", 1)[-1]:
        return name
    return name + ":latest"


class OllamaGenerationProvider:
    """One reusable ChatOllama model plus a small client for model metadata.

    Both share one HTTP transport, so ``close`` releases every connection. Tests inject a
    transport; an injected transport belongs to its caller and is not closed here.
    """

    def __init__(self, settings: GenerationSettings, *, transport: httpx.BaseTransport | None = None,
                 sleep: Callable[[float], None] = time.sleep) -> None:
        """Set up the Ollama clients; no network call happens until the first request.

        ``transport`` and ``sleep`` are injectable so tests can fake HTTP and retries.
        """
        self.settings = settings
        self._owns_transport = transport is None
        self._transport = transport if transport is not None else httpx.HTTPTransport()
        self._sleep = sleep
        self._identity: GenerationIdentity | None = None
        connection = {"timeout": settings.timeout_seconds, "transport": self._transport}
        self._metadata_client = ollama.Client(host=settings.base_url, **connection)
        self.chat_model = ChatOllama(
            model=settings.name, base_url=settings.base_url, temperature=settings.temperature,
            num_ctx=settings.context_window, num_predict=settings.output_tokens,
            keep_alive=settings.keep_alive, sync_client_kwargs=connection)

    def close(self) -> None:
        if self._owns_transport:
            self._transport.close()

    def generate(self, messages: list[dict[str, str]], schema: dict) -> GenerationResponse:
        """One complete structured reply from the pinned model; failures name Ollama and the model."""
        try:
            return self._generate(messages, schema)
        except GenerationError as error:
            error.provider = "ollama"
            error.model = self.settings.name
            raise

    def _generate(self, messages: list[dict[str, str]], schema: dict) -> GenerationResponse:
        """Run one structured chat call, constrained by Ollama to the JSON ``schema``.

        The installed model digest is checked before and after the call, so an answer can never
        come from a different model than the one recorded in its identity.
        """
        identity = self.identity
        if self._installed_digest() != identity.digest:
            raise GenerationModelError("Generation model tag changed during this provider lifecycle")
        # stream=False: one reply, so the timeout covers the whole generation.
        structured_model = self.chat_model.bind(format=schema, stream=False)
        started = time.perf_counter()
        with tracing_context(enabled=False):
            reply, attempts = self._with_retries(lambda: structured_model.invoke(messages))
        wall_seconds = time.perf_counter() - started
        if self._installed_digest() != identity.digest:
            raise GenerationModelError("Generation model tag changed while answering")
        return self._to_response(reply, identity, wall_seconds, attempts)

    @property
    def identity(self) -> GenerationIdentity:
        """Read the model's metadata once, without inference; its digest is rechecked per request."""
        if self._identity is None:
            digest = self._installed_digest()
            try:
                details, _ = self._with_retries(lambda: self._metadata_client.show(self.settings.name))
            except GenerationResponseError as error:
                raise GenerationModelError("Ollama model metadata is missing or invalid") from error
            self._identity = self._checked_identity(digest, details)
        return self._identity

    def _installed_digest(self) -> str:
        inventory, _ = self._with_retries(self._metadata_client.list)
        for model in inventory.models:
            if _tagged(model.model or model.name or "") == _tagged(self.settings.name):
                digest = model.digest or ""
                if not re.fullmatch(r"[0-9a-f]{64}", digest):
                    raise GenerationModelError("Ollama returned an unverifiable model digest")
                if self.settings.expected_digest and digest != self.settings.expected_digest:
                    raise GenerationModelError("Installed generation model differs from expected_digest")
                return digest
        raise GenerationModelError(f"Generation model {self.settings.name} is not installed; pull it explicitly")

    def _checked_identity(self, digest: str, shown: ollama.ShowResponse) -> GenerationIdentity:
        """Build the model identity from ``ollama show``, refusing a model that cannot serve us.

        The model must support completion and a context at least as large as the configured
        window, and must report its quantization and size so results can be reproduced.
        """
        if "completion" not in (shown.capabilities or []):
            raise GenerationModelError("Configured model does not report completion capability")
        context_length = None
        for key, value in (shown.modelinfo or {}).items():
            if key.endswith(".context_length"):
                context_length = value
                break
        if type(context_length) is not int or context_length < self.settings.context_window:
            raise GenerationModelError("Configured context window exceeds reported model context length")
        quantization = ((shown.details and shown.details.quantization_level) or "").strip()
        parameter_size = ((shown.details and shown.details.parameter_size) or "").strip()
        if not quantization or not parameter_size:
            raise GenerationModelError("Ollama model quantization or size metadata is missing")
        return GenerationIdentity(model=self.settings.name, digest=digest, quantization=quantization,
                                  parameter_size=parameter_size, model_context_length=context_length,
                                  configured_context_window=self.settings.context_window,
                                  temperature=self.settings.temperature)

    @staticmethod
    def _to_response(reply: AIMessage, identity: GenerationIdentity, wall_seconds: float,
                     attempts: int) -> GenerationResponse:
        """Copy the token counts, timings and finish reason that ChatOllama reports."""
        metadata = reply.response_metadata
        done_reason = metadata.get("done_reason")
        if metadata.get("done") is not True or not isinstance(done_reason, str):
            raise GenerationResponseError("Ollama returned an incomplete reply")
        if _tagged(str(metadata.get("model", ""))) != _tagged(identity.model):
            raise GenerationModelError("Completion came from an unexpected model")
        for key in TOKEN_COUNTS + DURATIONS:
            if (metadata.get(key) or 0) < 0:
                raise GenerationResponseError("Invalid usage metadata")
        usage = {key: metadata[key] for key in TOKEN_COUNTS if metadata.get(key) is not None}
        timings = {"wall": wall_seconds}
        for key in DURATIONS:
            if metadata.get(key) is not None:
                timings[key.removesuffix("_duration")] = metadata[key] / 1_000_000_000
        return GenerationResponse(content=str(reply.content), identity=identity, usage=usage,
                                  timings_seconds=timings, done_reason=done_reason, http_attempts=attempts)

    def _with_retries(self, operation: Callable[[], Result]) -> tuple[Result, int]:
        """Retry refused connections and 5xx only. A slow reply or a 4xx would fail the same way again."""
        for attempt in range(1, self.settings.max_retries + 2):
            last_attempt = attempt > self.settings.max_retries
            try:
                return operation(), attempt
            except (ConnectionError, httpx.ConnectTimeout) as error:
                if last_attempt:
                    raise GenerationUnavailableError("Ollama generation service is unreachable") from error
            except httpx.TransportError as error:
                raise GenerationUnavailableError("Ollama generation request timed out or transport failed") from error
            except ollama.ResponseError as error:
                if error.status_code == 404:
                    raise GenerationModelError("Configured generation model or endpoint is unavailable") from error
                if last_attempt or error.status_code < 500:
                    raise GenerationResponseError(f"Ollama returned HTTP {error.status_code}") from error
            except (ValueError, TypeError) as error:  # the client could not parse the reply
                raise GenerationResponseError("Ollama returned a malformed reply") from error
            logger.warning("Transient Ollama generation failure; bounded retry %d", attempt)
            self._sleep(self.settings.retry_backoff_seconds * attempt)
        raise AssertionError("unreachable")


def create_generation_provider(settings: GenerationSettings) -> OllamaGenerationProvider:
    if settings.provider == "ollama":
        return OllamaGenerationProvider(settings)
    raise ValueError(f"Unsupported generation provider: {settings.provider}")
