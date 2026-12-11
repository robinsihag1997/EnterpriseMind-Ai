"""Ollama chat transport, model identity, structured-output requests and usage metadata."""

from collections.abc import Callable
import logging
import re
import time

import httpx

from enterprisemind.core.config import GenerationSettings
from .base import GenerationModelError, GenerationResponseError, GenerationUnavailableError
from .models import GenerationIdentity, GenerationResponse

logger = logging.getLogger(__name__)


def _tagged(name: str) -> str:
    if ":" in name.rsplit("/", 1)[-1]:
        return name
    return name + ":latest"


class OllamaGenerationProvider:
    """Reusable HTTP client; Ollama manages model residency via keep_alive."""

    def __init__(self, settings: GenerationSettings, *, client: httpx.Client | None = None,
                 sleep: Callable[[float], None] = time.sleep) -> None:
        self.settings = settings
        self._client = client if client is not None else httpx.Client(
            base_url=settings.base_url.rstrip("/"), timeout=settings.timeout_seconds)
        self._owns_client = client is None
        self._sleep = sleep
        self._identity: GenerationIdentity | None = None
        self.request_count = 0

    def close(self) -> None:
        """Close only a client this provider created; an injected client belongs to its caller."""
        if self._owns_client:
            self._client.close()

    def _installed_digest(self) -> str:
        inventory = self._request_json("GET", "/api/tags")
        models = inventory.get("models")
        if not isinstance(models, list):
            raise GenerationResponseError("Ollama model inventory is not a list")
        for model in models:
            if not isinstance(model, dict) or not isinstance(model.get("name"), str):
                raise GenerationResponseError("Ollama model inventory entry is invalid")
            if _tagged(model["name"]) == _tagged(self.settings.name):
                digest = model.get("digest", "")
                if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
                    raise GenerationModelError("Ollama returned an unverifiable model digest")
                if self.settings.expected_digest and digest != self.settings.expected_digest:
                    raise GenerationModelError("Installed generation model differs from expected_digest")
                return digest
        raise GenerationModelError(f"Generation model {self.settings.name} is not installed; pull it explicitly")

    @property
    def identity(self) -> GenerationIdentity:
        """Resolve once without inference or a model load; verify tag before/after requests."""
        if self._identity is None:
            digest = self._installed_digest()
            details = self._request_json("POST", "/api/show", {"model": self.settings.name})
            capabilities = details.get("capabilities")
            if not isinstance(capabilities, list) or "completion" not in capabilities:
                raise GenerationModelError("Configured model does not report completion capability")
            context_length = None
            model_info = details.get("model_info")
            if not isinstance(model_info, dict):
                raise GenerationModelError("Ollama model_info metadata is missing")
            for key, value in model_info.items():
                if key.endswith(".context_length"):
                    context_length = value
                    break
            if type(context_length) is not int or context_length < self.settings.context_window:
                raise GenerationModelError("Configured context window exceeds reported model context length")
            model_details = details.get("details") or {}
            if not isinstance(model_details, dict):
                raise GenerationModelError("Ollama model details are invalid")
            quantization = model_details.get("quantization_level")
            parameter_size = model_details.get("parameter_size")
            # Wrong types must become a typed model error, not an escaping Pydantic error.
            if not isinstance(quantization, str) or not quantization.strip():
                raise GenerationModelError("Ollama model quantization metadata is missing or invalid")
            if not isinstance(parameter_size, str) or not parameter_size.strip():
                raise GenerationModelError("Ollama model parameter-size metadata is missing or invalid")
            self._identity = GenerationIdentity(model=self.settings.name, digest=digest,
                                                quantization=quantization, parameter_size=parameter_size,
                                                model_context_length=context_length,
                                                configured_context_window=self.settings.context_window,
                                                temperature=self.settings.temperature)
        return self._identity

    def generate(self, messages: list[dict[str, str]], schema: dict) -> GenerationResponse:
        """Request nonstreaming JSON-schema output; keep HTTP failures separate from draft errors."""
        identity = self.identity
        if self._installed_digest() != identity.digest:
            raise GenerationModelError("Generation model tag changed during this provider lifecycle")
        body = {"model": self.settings.name, "messages": messages, "format": schema, "stream": False,
                "keep_alive": self.settings.keep_alive,
                "options": {"temperature": self.settings.temperature, "num_ctx": self.settings.context_window,
                            "num_predict": self.settings.output_tokens}}
        started = time.perf_counter()
        before = self.request_count
        response = self._request_json("POST", "/api/chat", body)
        if self._installed_digest() != identity.digest:
            raise GenerationModelError("Generation model tag changed while answering")
        return self._parse_completion(response, identity, time.perf_counter() - started,
                                      self.request_count - before)

    def _parse_completion(self, response: dict, identity: GenerationIdentity,
                          wall_seconds: float, attempts: int) -> GenerationResponse:
        model = response.get("model")
        if not isinstance(model, str) or _tagged(model) != _tagged(identity.model):
            raise GenerationModelError("Completion came from an unexpected model")
        message = response.get("message")
        if response.get("done") is not True or not isinstance(message, dict):
            raise GenerationResponseError("Ollama returned an incomplete chat envelope")
        content = message.get("content")
        if message.get("role") != "assistant" or not isinstance(content, str):
            raise GenerationResponseError("Ollama returned an invalid assistant message")
        usage = {}
        timings = {"wall": wall_seconds}
        for key in ("prompt_eval_count", "eval_count", "prompt_eval_cached_count"):
            value = response.get(key)
            if value is not None:
                if type(value) is not int or value < 0:
                    raise GenerationResponseError("Invalid token usage metadata")
                usage[key] = value
        for key in ("total_duration", "load_duration", "prompt_eval_duration", "eval_duration"):
            value = response.get(key)
            if value is not None:
                if type(value) is not int or value < 0:
                    raise GenerationResponseError("Invalid generation timing metadata")
                timings[key.removesuffix("_duration")] = value / 1_000_000_000
        reason = response.get("done_reason")
        if not isinstance(reason, str):
            raise GenerationResponseError("Missing generation completion reason")
        return GenerationResponse(content=content, identity=identity, usage=usage,
                                  timings_seconds=timings, done_reason=reason, http_attempts=attempts)

    def _request_json(self, method: str, path: str, body: dict | None = None) -> dict:
        """Retry connection failures and 5xx, never a read timeout or 4xx/model error."""
        for attempt in range(self.settings.max_retries + 1):
            last_attempt = attempt == self.settings.max_retries
            try:
                if path == "/api/chat":
                    self.request_count += 1
                response = self._client.request(method, path, json=body)
            except (httpx.ConnectError, httpx.ConnectTimeout) as error:
                if last_attempt:
                    raise GenerationUnavailableError("Ollama generation service is unreachable") from error
                self._retry_delay(attempt)
                continue
            except httpx.TransportError as error:
                raise GenerationUnavailableError("Ollama generation request timed out or transport failed") from error
            if response.status_code >= 500 and not last_attempt:
                self._retry_delay(attempt)
                continue
            if response.status_code == 404:
                raise GenerationModelError("Configured generation model or chat endpoint is unavailable")
            if response.status_code != 200:
                raise GenerationResponseError(f"Ollama generation returned HTTP {response.status_code}")
            try:
                parsed = response.json()
            except ValueError as error:
                raise GenerationResponseError("Ollama returned a malformed JSON envelope") from error
            if not isinstance(parsed, dict):
                raise GenerationResponseError("Ollama JSON envelope is not an object")
            return parsed
        raise AssertionError("unreachable")

    def _retry_delay(self, attempt: int) -> None:
        logger.warning("Transient Ollama generation failure; bounded retry %d", attempt + 1)
        self._sleep(self.settings.retry_backoff_seconds * (attempt + 1))
