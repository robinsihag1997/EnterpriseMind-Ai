"""Hosted chat through optional LangChain integrations."""

from collections.abc import Mapping
from copy import deepcopy
import os
from time import perf_counter
from urllib.parse import urlsplit

import httpx
from langchain_core.exceptions import ModelConnectionError, ModelTimeoutError
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langsmith import tracing_context
from pydantic import SecretStr

from enterprisemind.core.config import GenerationSettings
from enterprisemind.generation.base import (
    GenerationError, GenerationModelError, GenerationResponseError, GenerationUnavailableError,
)
from enterprisemind.generation.models import GenerationIdentity, GenerationResponse

OFFICIAL_ENDPOINTS = {
    "openai": "https://api.openai.com/v1",
    "anthropic": "https://api.anthropic.com",
    "google": "https://generativelanguage.googleapis.com",
}
KEY_ENV = {
    "openai": "OPENAI_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
    "google": "GOOGLE_API_KEY",
    "openai_compatible": "ENTERPRISEMIND_COMPATIBLE_API_KEY",
}
OPENAI_SEARCH_MODELS = ("gpt-5-search-api", "gpt-4o-search-preview", "gpt-4o-mini-search-preview")


def hosted_endpoint(settings: GenerationSettings) -> str:
    """Official APIs have fixed destinations. A compatible URL needs exact operator approval."""
    if settings.provider in OFFICIAL_ENDPOINTS:
        return OFFICIAL_ENDPOINTS[settings.provider]
    endpoint = (settings.base_url or "").rstrip("/")
    try:
        parsed = urlsplit(endpoint)
        host = parsed.hostname or ""
        valid = (parsed.scheme == "https" and parsed.netloc == host and "." in host
                 and not host.endswith((".local", ".localhost", ".internal"))
                 and not host.replace(".", "").isdigit() and not parsed.query and not parsed.fragment
                 and not any(char.isspace() or char in "\\@%?#" for char in endpoint)
                 and not any(part in (".", "..") for part in parsed.path.split("/")))
    except ValueError:
        valid = False
    approved = os.getenv("ENTERPRISEMIND_APPROVED_CHAT_ENDPOINTS", "").split(",")
    if not valid or endpoint not in {entry.strip().rstrip("/") for entry in approved}:
        raise GenerationModelError("Compatible chat requires an operator-approved HTTPS base URL")
    return endpoint


def credentials_for(settings: GenerationSettings, keys: Mapping[str, SecretStr]) -> SecretStr:
    """Return the API key for the selected hosted endpoint.

    A key typed in the current browser session wins; otherwise the provider's environment
    variable is used. An environment key is never sent to a different compatible endpoint than
    the one it was configured for. Raises GenerationModelError when no key is available.
    """
    endpoint = hosted_endpoint(settings)
    if endpoint in keys and keys[endpoint].get_secret_value():
        return keys[endpoint]
    if settings.provider == "openai_compatible":
        configured_endpoint = os.getenv("ENTERPRISEMIND_COMPATIBLE_BASE_URL", "").strip().rstrip("/")
        if endpoint != configured_endpoint:
            raise GenerationModelError("Set a key for this compatible endpoint")
    env_name = KEY_ENV[settings.provider]
    key = os.getenv(env_name, "").strip()
    if not key:
        raise GenerationModelError(f"Provide a session key or set {env_name}")
    return SecretStr(key)


def _chat_model(settings: GenerationSettings, endpoint: str, key: SecretStr,
                transport: httpx.Client) -> BaseChatModel:
    """Select the provider's native JSON-schema transport, with SDK retries disabled."""
    common = {"model": settings.name, "api_key": key, "max_retries": 0}
    if settings.temperature is not None:
        common["temperature"] = settings.temperature
    if settings.provider in ("openai", "openai_compatible"):
        from langchain_openai import ChatOpenAI

        options = {"store": False} if settings.provider == "openai" else {}
        return ChatOpenAI(**common, base_url=endpoint, http_client=transport, max_tokens=settings.output_tokens,
                          timeout=settings.timeout_seconds, use_responses_api=False, **options)
    if settings.provider == "anthropic":
        from langchain_anthropic import ChatAnthropic

        return ChatAnthropic(**common, base_url=endpoint, http_client=transport, max_tokens=settings.output_tokens,
                             timeout=settings.timeout_seconds)
    from langchain_google_genai import ChatGoogleGenerativeAI

    # This LangChain adapter maps max_retries to Gemini SDK total attempts.
    common["max_retries"] = 1
    return ChatGoogleGenerativeAI(
        **common, vertexai=False, base_url=endpoint, max_output_tokens=settings.output_tokens,
        timeout=settings.timeout_seconds, client_args={"follow_redirects": False, "trust_env": False},
    )


CONNECTION_ERROR_NAMES = ("APIConnectionError", "APITimeoutError", "ConnectError", "ReadTimeout")


def _error_chain(error: BaseException) -> list[BaseException]:
    """The error followed by the errors it wraps (``raise ... from ...``), oldest last.

    LangChain adapters often wrap the provider SDK's error in their own exception type.
    The HTTP status may then exist only on the wrapped SDK error, so all of them are checked.
    """
    chain: list[BaseException] = []
    current: BaseException | None = error
    while current is not None and current not in chain:
        chain.append(current)
        current = current.__cause__ or current.__context__
    return chain


def _http_status(chain: list[BaseException]) -> int | None:
    """The first HTTP status found in the chain. SDKs name it ``status_code`` or ``code``."""
    for error in chain:
        for attribute in ("status_code", "code"):
            value = getattr(error, attribute, None)
            if type(value) is int and 100 <= value <= 599:
                return value
    return None


def _is_connection_failure(chain: list[BaseException]) -> bool:
    for error in chain:
        if isinstance(error, (httpx.TransportError, TimeoutError, ModelConnectionError, ModelTimeoutError)):
            return True
        if type(error).__name__ in CONNECTION_ERROR_NAMES:
            return True
    return False


def _failure(error: Exception) -> GenerationModelError | GenerationUnavailableError | GenerationResponseError:
    """Use fixed error strings. SDK exception bodies can contain headers, inputs or outputs.

    Only an integer HTTP status is kept; nothing else from the exception is copied. The same
    rules apply to every hosted provider, because only the shared chain and status are read.
    """
    chain = _error_chain(error)
    status = _http_status(chain)
    if status in (401, 403):
        return GenerationModelError("Chat provider rejected the credential or permission", status_code=status)
    if status in (400, 404, 422) or isinstance(error, NotImplementedError):
        return GenerationModelError("Chat provider rejected the model, decoding options or native JSON schema",
                                    status_code=status)
    if status == 429:
        return GenerationUnavailableError("Chat provider rate limit or quota reached", status_code=status)
    if status is not None and status >= 500:
        return GenerationUnavailableError("Chat provider is temporarily unavailable", status_code=status)
    if _is_connection_failure(chain):
        return GenerationUnavailableError("Chat provider timed out or could not be reached")
    return GenerationResponseError("Chat provider could not return a usable structured reply", status_code=status)


class HostedGenerationProvider:
    """Convert native structured replies to the existing, locally validated answer contract."""

    def __init__(self, settings: GenerationSettings, keys: Mapping[str, SecretStr], *, consent: bool) -> None:
        """Create the hosted chat client after the user's explicit consent.

        Models with built-in web search are refused, because answers must come only from the
        retrieved documents. The HTTP client ignores proxy environment variables and redirects.
        Raises GenerationModelError for missing consent, a missing key or optional package.
        """
        if not consent:
            raise GenerationModelError("Consent is required before enabling hosted chat")
        if settings.provider in ("openai", "openai_compatible") and any(
            settings.name == model or settings.name.startswith(f"{model}-") for model in OPENAI_SEARCH_MODELS
        ):
            raise GenerationModelError("Select a chat model without built-in web search")
        self.settings = settings
        self.endpoint = hosted_endpoint(settings)
        self._key = credentials_for(settings, keys)
        if self._key.get_secret_value() in settings.name:
            raise GenerationModelError("Enter the credential in the API key field")
        self._transport = httpx.Client(timeout=settings.timeout_seconds, follow_redirects=False, trust_env=False)
        try:
            self._model = _chat_model(settings, self.endpoint, self._key, self._transport)
        except ImportError:
            self.close()
            raise GenerationModelError(f"Install the optional chat dependency for {settings.provider}") from None
        except Exception as error:
            self.close()
            raise _failure(error) from None

    @property
    def identity(self) -> GenerationIdentity:
        return GenerationIdentity(provider=self.settings.provider, model=self.settings.name,
                                  configured_context_window=self.settings.context_window,
                                  temperature=self.settings.temperature)

    def close(self) -> None:
        if self.settings.provider == "google" and hasattr(self, "_model"):
            self._model.client.close()
        self._transport.close()

    def generate(self, messages: list[dict[str, str]], schema: dict) -> GenerationResponse:
        """One structured reply; any failure names this provider and model for the user message."""
        try:
            return self._generate(messages, schema)
        except GenerationError as error:
            error.provider = self.settings.provider
            error.model = self.settings.name
            raise

    def _generate(self, messages: list[dict[str, str]], schema: dict) -> GenerationResponse:
        """Ask the hosted model for JSON that follows ``schema`` and return the raw reply.

        Refusals, tool calls and replies that echo the API key are rejected. Token usage is
        mapped to the Ollama field names so the rest of the pipeline treats both providers alike.
        """
        started = perf_counter()
        options = {"strict": True} if self.settings.provider in ("openai", "openai_compatible") else {}
        try:
            with tracing_context(enabled=False):
                try:
                    structured = self._model.with_structured_output(
                        deepcopy(schema), method="json_schema", include_raw=True, **options,
                    )
                except (ValueError, TypeError, NotImplementedError):
                    raise GenerationModelError("This model cannot use the required native JSON schema") from None
                result = structured.invoke(messages)
        except GenerationModelError:
            raise
        except Exception as error:
            raise _failure(error) from None
        raw = result.get("raw") if isinstance(result, dict) else None
        if not isinstance(raw, AIMessage) or raw.tool_calls or raw.invalid_tool_calls:
            raise GenerationResponseError("Chat provider returned an unexpected response type")
        metadata = raw.response_metadata
        reason = str(metadata.get("finish_reason") or metadata.get("stop_reason") or "").lower()
        if raw.additional_kwargs.get("refusal") or reason in ("refusal", "content_filter", "safety", "blocked"):
            raise GenerationResponseError("Chat provider declined to return structured content")
        content = raw.text
        if not isinstance(content, str) or self._key.get_secret_value() in content:
            raise GenerationResponseError("Chat provider returned unsafe or unusable content")
        reported = metadata.get("model_name") or metadata.get("model") or metadata.get("model_version")
        identity = self.identity
        if isinstance(reported, str) and reported and self._key.get_secret_value() not in reported:
            identity = identity.model_copy(update={"model": reported})
        usage = {}
        for source, target in (("input_tokens", "prompt_eval_count"), ("output_tokens", "eval_count")):
            value = (raw.usage_metadata or {}).get(source)
            if type(value) is int and value >= 0:
                usage[target] = value
        done = "stop" if reason in ("stop", "end_turn", "stop_sequence") else "incomplete"
        return GenerationResponse(content=content, identity=identity, usage=usage,
                                  timings_seconds={"wall": perf_counter() - started}, done_reason=done)
