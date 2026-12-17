"""Chat provider contracts (Ollama and hosted) with scripted replies and no SDK, model or network calls."""

import json
import sys
from types import ModuleType, SimpleNamespace

import httpx
from langchain_core.messages import AIMessage
from pydantic import SecretStr, ValidationError
import pytest
from streamlit.testing.v1 import AppTest
import yaml

from enterprisemind.core.config import ChatSettings, GenerationSettings, load_chat_settings
from enterprisemind.generation import hosted
from enterprisemind.generation.base import GenerationModelError, GenerationResponseError, GenerationUnavailableError
from enterprisemind.generation.prompts import build_messages
from enterprisemind.memory.models import IntentDraft
from enterprisemind.services.factory import build_application_services, create_chat_provider
from fakes import ROOT


# Stands in for a LangChain hosted chat model, so no SDK or network is needed.
class FakeChatModel:
    def __init__(self, **options):
        self.options = options
        self.client = SimpleNamespace(close=lambda: None)
        self.requests = []

    def with_structured_output(self, schema, **options):
        self.requests.append((schema, options))
        return self

    def invoke(self, messages):
        self.requests.append(messages)
        return {"raw": AIMessage(content='{"intent":"greeting"}', response_metadata={"finish_reason": "STOP"},
                                 usage_metadata={"input_tokens": 3, "output_tokens": 2, "total_tokens": 5})}


@pytest.mark.parametrize(("provider_name", "module_name", "class_name", "env_name"), [
    ("openai", "langchain_openai", "ChatOpenAI", "OPENAI_API_KEY"),
    ("google", "langchain_google_genai", "ChatGoogleGenerativeAI", "GOOGLE_API_KEY"),
    ("anthropic", "langchain_anthropic", "ChatAnthropic", "ANTHROPIC_API_KEY"),
    ("openai_compatible", "langchain_openai", "ChatOpenAI", "ENTERPRISEMIND_COMPATIBLE_API_KEY"),
])
def test_provider_uses_native_schema_and_normalizes_raw_reply(monkeypatch, provider_name, module_name, class_name,
                                                              env_name):
    module = ModuleType(module_name)
    setattr(module, class_name, FakeChatModel)
    monkeypatch.setitem(sys.modules, module_name, module)
    monkeypatch.setenv(env_name, "test-key-provider-specific")
    base_url = None
    if provider_name == "openai_compatible":
        base_url = "https://gateway.example/v1"
        monkeypatch.setenv("ENTERPRISEMIND_APPROVED_CHAT_ENDPOINTS", base_url)
        monkeypatch.setenv("ENTERPRISEMIND_COMPATIBLE_BASE_URL", base_url)
    settings = GenerationSettings(provider=provider_name, name="chosen-model", base_url=base_url)
    provider = create_chat_provider(settings, consent=True)
    try:
        schema = IntentDraft.model_json_schema()
        response = provider.generate([{"role": "user", "content": "Synthetic"}], schema)
        assert IntentDraft.model_validate_json(response.content).intent == "greeting"
        assert response.identity.provider == provider_name and response.done_reason == "stop"
        assert response.usage == {"prompt_eval_count": 3, "eval_count": 2}
        assert "test-key-provider-specific" not in response.model_dump_json()
        actual_schema, options = provider._model.requests[0]
        assert actual_schema == schema and actual_schema is not schema
        assert options["method"] == "json_schema" and options["include_raw"] is True
        assert "tools" not in options
        assert provider._model.options["base_url"] == hosted.hosted_endpoint(settings)
        if provider_name == "google":
            assert provider._model.options["vertexai"] is False
            assert provider._model.options["client_args"] == {"follow_redirects": False, "trust_env": False}
            assert provider._model.options["max_retries"] == 1
        else:
            assert provider._model.options["max_retries"] == 0
    finally:
        provider.close()


@pytest.mark.parametrize("endpoint", [
    "http://gateway.example/v1", "https://other.example/v1", "https://127.0.0.1/v1",
    "https://alice:password@gateway.example/v1", "https://gateway.example/v1?key=secret",
])
def test_compatible_endpoints_reject_untrusted_destinations(monkeypatch, endpoint):
    monkeypatch.setenv("ENTERPRISEMIND_APPROVED_CHAT_ENDPOINTS", "https://gateway.example/v1,https://127.0.0.1/v1")
    settings = GenerationSettings(provider="openai_compatible", name="model", base_url=endpoint)
    with pytest.raises(GenerationModelError, match="operator-approved"):
        hosted.hosted_endpoint(settings)


def test_compatible_environment_key_is_bound_to_one_endpoint(monkeypatch):
    endpoint = "https://gateway.example/v1"
    monkeypatch.setenv("ENTERPRISEMIND_APPROVED_CHAT_ENDPOINTS", endpoint)
    monkeypatch.setenv("ENTERPRISEMIND_COMPATIBLE_BASE_URL", "https://other.example/v1")
    monkeypatch.setenv("ENTERPRISEMIND_COMPATIBLE_API_KEY", "private-key-for-other")
    settings = GenerationSettings(provider="openai_compatible", name="model", base_url=endpoint)
    with pytest.raises(GenerationModelError, match="Set a key"):
        hosted.credentials_for(settings, {})
    with pytest.raises(GenerationModelError, match="Consent"):
        create_chat_provider(settings, consent=False)


def test_model_with_built_in_web_search_is_rejected_before_client_creation():
    settings = GenerationSettings(provider="openai", name="gpt-5-search-api")
    with pytest.raises(GenerationModelError, match="without built-in web search"):
        create_chat_provider(settings, consent=True)


def test_explicit_provider_failure_does_not_leak_secret_or_retry(monkeypatch):
    key = "test-key-hidden-even-in-sdk-errors"
    model = FakeChatModel()

    def rate_limited(messages):
        model.requests.append(messages)
        error = RuntimeError(f"Authorization: {key}")
        error.status_code = 429
        raise error

    monkeypatch.setattr(model, "invoke", rate_limited)
    monkeypatch.setattr(hosted, "_chat_model", lambda *args: model)
    settings = GenerationSettings(provider="openai", name="test")
    provider = create_chat_provider(settings, {"https://api.openai.com/v1": SecretStr(key)}, consent=True)
    try:
        with pytest.raises(GenerationUnavailableError, match="rate limit") as failure:
            provider.generate([], IntentDraft.model_json_schema())
        assert key not in str(failure.value) and failure.value.__suppress_context__
        assert len(model.requests) == 2
        monkeypatch.setattr(model, "invoke", lambda _: {"raw": AIMessage(content=key)})
        with pytest.raises(GenerationResponseError, match="unsafe"):
            provider.generate([], IntentDraft.model_json_schema())
    finally:
        provider.close()


def test_default_model_is_shared_and_stage_overrides_get_separate_contexts(monkeypatch):
    default, answering = load_chat_settings(ROOT / "config.yaml")
    assert default.mode == "offline" and default.intent == default.understanding == default.answer
    assert default.answer.provider == "ollama" and default.answer.name == "qwen2.5:14b"
    assert answering.prompt_version == "grounded-single-turn-v10"
    hosted_intent = GenerationSettings(provider="openai", name="intent-model", context_window=4096)
    independent = ChatSettings(mode="hybrid", intent=hosted_intent, understanding=default.answer, answer=default.answer)
    with pytest.raises(ValidationError, match="Offline chat"):
        ChatSettings(mode="offline", intent=hosted_intent, understanding=default.answer, answer=default.answer)
    monkeypatch.setattr(hosted, "_chat_model", lambda *args: FakeChatModel())
    credentials = {"https://api.openai.com/v1": SecretStr("mock-intent-api-key")}
    with build_application_services(ROOT / "config.yaml", chat=independent, credentials=credentials,
                                    consent=True) as services:
        router = services.conversation.router
        assert router.provider is services.answering.provider
        assert router.intent_provider is not router.provider
        assert router.intent_budget == 4096 - hosted_intent.output_tokens - answering.prompt_reserve_tokens
        assert router.prompt_budget > router.intent_budget
        assert services.answering.retrieval.index_settings.embeddings.model == "nomic-embed-text"
        assert "mock-intent-api-key" not in json.dumps(services.chat.model_dump(mode="json"))
        result = router.understand_question("Hello", ())
        assert result.route == "greeting"


def test_yaml_override_for_a_different_provider_drops_ollama_options(tmp_path):
    document = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    document["chat"]["mode"] = "hybrid"
    document["models"]["understanding"] = {"provider": "anthropic", "name": "configured-model", "context_window": 4096}
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump(document), encoding="utf-8")
    chat, _ = load_chat_settings(config)
    assert chat.understanding.name == "configured-model" and chat.understanding.temperature is None
    assert chat.understanding.expected_digest is None and chat.understanding.base_url is None
    assert chat.intent == chat.answer and chat.answer.expected_digest is not None


def test_session_settings_do_not_leak_or_send_calls_on_apply(monkeypatch):
    calls = []

    def unexpected_inference(*args):
        pytest.fail("Settings should not invoke a model during Apply")

    monkeypatch.setattr(FakeChatModel, "invoke", unexpected_inference)
    monkeypatch.setattr(hosted, "_chat_model", lambda *args: calls.append(args[2]) or FakeChatModel())
    script = f"""
from pathlib import Path
import streamlit as st
from enterprisemind.services.factory import build_application_services
from enterprisemind.ui.screens.chat_settings import browser_chat, render_chat_settings
root = Path({str(ROOT)!r})
def build(workspace, **options):
    return build_application_services(root / 'config.yaml', **options)
render_chat_settings(root, 'Assessment', build)
st.session_state['shown_services'] = browser_chat().services
"""
    first = AppTest.from_string(script).run()
    second = AppTest.from_string(script).run()
    assert not first.exception and not second.exception and calls == []
    first.radio[0].set_value("hybrid").run()
    first.selectbox[0].select("openai").run()
    first.text_input[0].set_value("mock-hosted-model").run()
    api_key = next(widget for widget in first.text_input if widget.label.startswith("API key for"))
    api_key.set_value("key-only-in-first-session").run()
    consent = next(widget for widget in first.checkbox if widget.label.startswith("Allow these providers"))
    consent.check().run()
    apply = next(widget for widget in first.button if widget.label == "Save & Apply")
    apply.click().run()
    assert not first.exception and not first.error
    hosted_services = first.session_state["shown_services"]
    assert hosted_services.chat.answer.provider == "openai"
    second.run()
    assert second.session_state["shown_services"] is None
    assert [key.get_secret_value() for key in calls] == ["key-only-in-first-session"]
    assert not any("key-only-in-first-session" in str(item.value) for item in first.text)
    first.radio[0].set_value("offline").run()
    next(widget for widget in first.button if widget.label == "Save & Apply").click().run()
    assert not first.exception and not first.error
    assert hosted_services.closed
    assert first.session_state["shown_services"].chat.answer.provider == "ollama"


def test_v9_wire_input_keeps_company_evidence_in_data_message():
    messages = build_messages("Fixture question", [], version="grounded-single-turn-v9")
    assert "Fixture question" not in messages[0]["content"]
    assert "Fixture question" in messages[1]["content"]


def test_operator_preferences_round_trip_without_session_credentials(tmp_path):
    from enterprisemind.ui.screens.chat_settings import BrowserChat, Preferences, load_preferences

    default, _ = load_chat_settings(ROOT / "config.yaml")
    gemini = GenerationSettings(provider="google", name="gemini-fixture", context_window=16384, output_tokens=1200)
    chat = ChatSettings(mode="hybrid", intent=default.intent, understanding=default.understanding, answer=gemini)
    path = tmp_path / "preferences.json"
    first = BrowserChat(preferences_path=path, credentials={"google": SecretStr("session-key-fixture")})
    first.save(Preferences(chat=chat, retrieval_mode="hybrid", show_diagnostics=True, page="AI Assistant"))
    fresh = BrowserChat(preferences_path=path, preferences=load_preferences(path))
    assert fresh.preferences == first.preferences and fresh.services is None
    assert "session-key-fixture" not in path.read_text(encoding="utf-8")
    assert fresh.credentials == {}
    first.forget()
    assert first.credentials == {} and load_preferences(path).chat == chat
    path.write_text('{"chat":null,"retrieval_mode":"invalid"}', encoding="utf-8")
    assert load_preferences(path) == Preferences()


def test_restored_gemini_answer_invokes_provider_and_offline_invokes_ollama(tmp_path, monkeypatch):
    from enterprisemind.services import factory
    from enterprisemind.ui.screens.chat_settings import Preferences, load_preferences, save_preferences

    invoked = []

    class RecordingModel(FakeChatModel):
        def invoke(self, messages):
            invoked.append("google")
            return super().invoke(messages)

    monkeypatch.setattr(hosted, "_chat_model", lambda *args: RecordingModel())
    monkeypatch.setenv("GOOGLE_API_KEY", "fixture-environment-key")
    offline, _ = load_chat_settings(ROOT / "config.yaml")
    hybrid = ChatSettings(mode="hybrid", intent=offline.intent, understanding=offline.understanding,
                          answer=GenerationSettings(provider="google", name="gemini-fixture"))
    path = tmp_path / "preferences.json"
    save_preferences(path, Preferences(chat=hybrid))
    with pytest.raises(GenerationModelError, match="Consent"):
        build_application_services(ROOT / "config.yaml", chat=load_preferences(path).chat, consent=False)
    with build_application_services(ROOT / "config.yaml", chat=load_preferences(path).chat, consent=True) as services:
        services.answering.provider.generate([], IntentDraft.model_json_schema())
    original = factory.create_ollama_provider

    def record_ollama(settings):
        provider = original(settings)
        monkeypatch.setattr(provider, "generate", lambda *args: invoked.append("ollama"))
        return provider

    monkeypatch.setattr(factory, "create_ollama_provider", record_ollama)
    with build_application_services(ROOT / "config.yaml", chat=offline) as services:
        services.answering.provider.generate([], IntentDraft.model_json_schema())
    assert invoked == ["google", "ollama"]


# --- regressions: provider-aware failure messages ---------------------------------------

def failing_google_provider(monkeypatch, status_code, key="test-google-key-never-shown"):
    """A mocked Gemini answer provider whose SDK call fails with an HTTP status carrying the key."""
    model = FakeChatModel()

    def fail(messages):
        model.requests.append(messages)
        error = RuntimeError(f"upstream said: x-goog-api-key={key}")
        error.status_code = status_code
        raise error

    monkeypatch.setattr(model, "invoke", fail)
    monkeypatch.setattr(hosted, "_chat_model", lambda *args: model)
    settings = GenerationSettings(provider="google", name="gemini-test")
    provider = create_chat_provider(settings, {"https://generativelanguage.googleapis.com": SecretStr(key)},
                                    consent=True)
    return provider, settings, model


@pytest.mark.parametrize("status_code,expected", [
    (503, "Google Gemini is temporarily unavailable during answer generation (HTTP 503). Please try again."),
    (401, "Google Gemini rejected the API key or its permissions during answer generation (HTTP 401)."),
    (429, "Google Gemini rate limit or quota was reached during answer generation (HTTP 429)."),
])
def test_hosted_answer_failure_names_gemini_never_ollama_and_hides_the_key(monkeypatch, status_code, expected):
    from enterprisemind.core.config import AnsweringSettings, MemorySettings
    from enterprisemind.memory.router import IntentRouter
    from enterprisemind.memory.store import ConversationMemoryStore
    from enterprisemind.pipelines.answering import AnsweringPipeline
    from enterprisemind.pipelines.conversation import ConversationPipeline
    from fakes import REWRITE_BUDGET, RecordingRetriever, ScriptedGenerationProvider

    provider, settings, model = failing_google_provider(monkeypatch, status_code)
    try:
        answering = AnsweringPipeline(RecordingRetriever(), provider, settings, AnsweringSettings())
        memory = MemorySettings()
        store = ConversationMemoryStore(memory)
        router = IntentRouter(ScriptedGenerationProvider(), memory, REWRITE_BUDGET)
        conversation = ConversationPipeline(answering, router, store, memory)
        result = conversation.ask(store.create_session(), "What is the password rule?")
    finally:
        provider.close()
    assert result.status == "operational_error" and result.message.startswith(expected)
    assert "Ollama" not in result.message and len(model.requests) == 2  # one attempt, no transport retry
    failure = result.answer.failure
    assert (failure.stage, failure.provider, failure.model, failure.status_code) == (
        "answer_generation", "google", "gemini-test", status_code)
    assert "test-google-key-never-shown" not in result.model_dump_json()


def test_hosted_intent_failure_names_the_stage(monkeypatch):
    from enterprisemind.core.config import MemorySettings
    from enterprisemind.memory.router import IntentRouter
    from enterprisemind.pipelines.support.failures import failure_message

    provider, _, _ = failing_google_provider(monkeypatch, 503)
    try:
        router = IntentRouter(provider, MemorySettings(), 6000)
        result = router.understand_question("What is the password rule?", ())
    finally:
        provider.close()
    assert result.failure.stage == "intent_classification" and result.failure.status_code == 503
    message = failure_message(result.error, "fallback", result.failure)
    assert message.startswith("Google Gemini is temporarily unavailable during intent classification")


def test_timeouts_get_no_invented_status_and_local_ollama_keeps_its_advice():
    from enterprisemind.generation.models import ServiceFailure
    from enterprisemind.pipelines.support.failures import OLLAMA_UNAVAILABLE, failure_message

    timeout = ServiceFailure(stage="query_understanding", provider="openai", model="m",
                             error_type="GenerationUnavailableError")
    message = failure_message("GenerationUnavailableError: x", "fallback", timeout)
    assert "HTTP" not in message and message.startswith("OpenAI did not reply in time")
    local = ServiceFailure(stage="answer_generation", provider="ollama", model="qwen2.5:14b",
                           error_type="GenerationUnavailableError")
    assert failure_message("GenerationUnavailableError: x", "fallback", local) == OLLAMA_UNAVAILABLE
    assert failure_message("GenerationUnavailableError: x", "fallback") == OLLAMA_UNAVAILABLE


# --- NEW-09: the HTTP status can sit on a wrapped SDK error -------------------------------------

SECRET = "sk-test-secret-never-shown"


class SdkStatusError(Exception):
    """Shaped like OpenAI and Anthropic SDK errors, which carry ``status_code``."""

    def __init__(self, status_code):
        super().__init__(f"Authorization: Bearer {SECRET}")
        self.status_code = status_code


class AdapterError(Exception):
    """A LangChain adapter error that does not repeat the wrapped SDK status."""


def wrapped(inner):
    """Raise ``AdapterError`` from ``inner``, as LangChain adapters do, and return it."""
    try:
        try:
            raise inner
        except Exception as cause:
            raise AdapterError(f"request failed for key {SECRET}") from cause
    except AdapterError as outer:
        return outer


def gemini_wrapped(status_code):
    """The real langchain-google-genai path: the status is only on the chained ``ClientError``.

    Needs the optional ``chat-google`` integration; without it only these cases are skipped.
    """
    reason = "optional Gemini integration not installed (pip install langchain-google-genai==4.5.4)"
    ClientError = pytest.importorskip("google.genai.errors", reason=reason).ClientError
    _handle_client_error = pytest.importorskip("langchain_google_genai.chat_models",
                                               reason=reason)._handle_client_error

    try:
        _handle_client_error(ClientError(status_code, {"error": {"message": f"key {SECRET} invalid"}}), {"model": "m"})
    except Exception as outer:
        assert getattr(outer, "code", None) is None and getattr(outer, "status_code", None) is None
        return outer
    raise AssertionError("the adapter did not raise")


@pytest.mark.parametrize("make_error", [lambda status: wrapped(SdkStatusError(status)), gemini_wrapped],
                         ids=["openai-or-anthropic-shape", "gemini-real-adapter"])
@pytest.mark.parametrize(("status", "error_type"), [
    (401, GenerationModelError), (403, GenerationModelError), (429, GenerationUnavailableError),
])
def test_wrapped_provider_errors_keep_their_http_status(make_error, status, error_type):
    failure = hosted._failure(make_error(status))
    assert type(failure) is error_type and failure.status_code == status
    assert SECRET not in str(failure) and SECRET not in repr(failure)


def test_wrapped_server_and_connection_errors_are_reported_as_unavailable():
    from langchain_core.exceptions import ModelTimeoutError

    server = hosted._failure(wrapped(SdkStatusError(503)))
    assert type(server) is GenerationUnavailableError and server.status_code == 503
    for cause in (httpx.ConnectError("no route"), ModelTimeoutError("slow")):
        failure = hosted._failure(wrapped(cause))
        assert type(failure) is GenerationUnavailableError and failure.status_code is None
    unknown = hosted._failure(wrapped(ValueError("bad JSON")))
    assert type(unknown) is GenerationResponseError and unknown.status_code is None


def test_non_http_integer_codes_are_not_reported_as_a_status():
    error = wrapped(SdkStatusError(7))
    assert hosted._failure(error).status_code is None


@pytest.mark.parametrize(("provider_name", "service"), [
    ("google", "Google Gemini"), ("openai", "OpenAI"), ("anthropic", "Anthropic Claude"),
])
@pytest.mark.parametrize(("status", "expected"), [
    (401, "rejected the API key or its permissions during answer generation (HTTP 401)"),
    (429, "rate limit or quota was reached during answer generation (HTTP 429)"),
    (503, "is temporarily unavailable during answer generation (HTTP 503)"),
])
def test_wrapped_failure_message_names_the_provider_never_ollama(monkeypatch, provider_name, service, status, expected):
    from enterprisemind.generation.models import ServiceFailure
    from enterprisemind.pipelines.support.failures import failure_message

    model = FakeChatModel()

    def fail(messages):
        raise wrapped(SdkStatusError(status))

    monkeypatch.setattr(model, "invoke", fail)
    monkeypatch.setattr(hosted, "_chat_model", lambda *args: model)
    settings = GenerationSettings(provider=provider_name, name="hosted-test")
    provider = create_chat_provider(settings, {hosted.OFFICIAL_ENDPOINTS[provider_name]: SecretStr(SECRET)},
                                    consent=True)
    try:
        with pytest.raises(GenerationUnavailableError if status != 401 else GenerationModelError) as raised:
            provider.generate([{"role": "user", "content": "q"}], IntentDraft.model_json_schema())
    finally:
        provider.close()
    error = raised.value
    failure = ServiceFailure(stage="answer_generation", provider=error.provider, model=error.model,
                             error_type=type(error).__name__, status_code=error.status_code)
    message = failure_message(f"{type(error).__name__}: x", "fallback", failure)
    assert message.startswith(f"{service} {expected}")
    assert "Ollama" not in message and SECRET not in message and error.__cause__ is None


# --- regressions: applying settings keeps the conversation ------------------------------

SETTINGS_WITH_CONVERSATION = f"""
from pathlib import Path
import streamlit as st
from enterprisemind.core.config import MemorySettings
from enterprisemind.generation.base import GenerationModelError
from enterprisemind.memory.models import PendingClarification
from enterprisemind.memory.store import ConversationMemoryStore
from enterprisemind.services.factory import build_application_services
from enterprisemind.ui.screens.chat_settings import browser_chat, render_chat_settings
from enterprisemind.ui.state import STATE_KEY, BrowserConversation
root = Path({str(ROOT)!r})

@st.cache_resource
def load_memory():
    return ConversationMemoryStore(MemorySettings())

memory = load_memory()
if STATE_KEY not in st.session_state:
    conversation = BrowserConversation(session_id=memory.create_session())
    conversation.exchanges.append("earlier exchange")
    snapshot = memory.snapshot(conversation.session_id)
    memory.commit_unanswered(snapshot, original_question="What policies do you have?",
                             standalone_question="What policies do you have?", rewrite_outcome="not_needed",
                             status="direct_response", retrieval_mode="reranked")
    memory.set_pending(memory.snapshot(conversation.session_id),
                       PendingClarification(original_question="And that?", clarification="Which policy?"))
    st.session_state[STATE_KEY] = conversation

def build(workspace, **options):
    if st.session_state.get("fail_build"):
        raise GenerationModelError("Fixture build failure")
    return build_application_services(root / 'config.yaml', memory=memory, **options)

render_chat_settings(root, 'Assessment', build)
st.session_state['shown_services'] = browser_chat().services
st.session_state['memory'] = memory
"""


def switch_to_hosted_openai(app):
    app.radio[0].set_value("hybrid").run()
    app.selectbox[0].select("openai").run()
    app.text_input[0].set_value("mock-hosted-model").run()
    api_key = next(widget for widget in app.text_input if widget.label.startswith("API key for"))
    api_key.set_value("fixture-key").run()
    next(widget for widget in app.checkbox if widget.label.startswith("Allow these providers")).check().run()


def test_save_and_apply_keeps_transcript_memory_and_pending_clarification(monkeypatch):
    from enterprisemind.ui.state import STATE_KEY

    monkeypatch.setattr(hosted, "_chat_model", lambda *args: FakeChatModel())
    app = AppTest.from_string(SETTINGS_WITH_CONVERSATION).run()
    conversation = app.session_state[STATE_KEY]
    session_id = conversation.session_id
    switch_to_hosted_openai(app)
    assert any("Consent: given" in caption.value for caption in app.caption)
    assert any("unsaved changes" in caption.value for caption in app.caption)
    next(widget for widget in app.button if widget.label == "Save & Apply").click().run()
    assert not app.exception and not app.error
    services = app.session_state["shown_services"]
    memory = app.session_state["memory"]
    # Same browser conversation, same memory session, same pending clarification.
    assert app.session_state[STATE_KEY] is conversation and conversation.session_id == session_id
    assert conversation.exchanges == ["earlier exchange"] and services.memory is memory
    assert memory.history(session_id)[0].original_question == "What policies do you have?"
    assert memory.pending_clarification(session_id).original_question == "And that?"
    assert any("conversation continues" in item.value for item in app.success)
    # Restoring defaults also keeps the conversation and closes the hosted clients.
    next(widget for widget in app.button if widget.label == "Restore Defaults").click().run()
    assert services.closed and app.session_state[STATE_KEY].session_id == session_id
    assert len(memory.history(session_id)) == 1


def test_failed_apply_keeps_the_active_services(monkeypatch):
    monkeypatch.setattr(hosted, "_chat_model", lambda *args: FakeChatModel())
    app = AppTest.from_string(SETTINGS_WITH_CONVERSATION).run()
    switch_to_hosted_openai(app)
    next(widget for widget in app.button if widget.label == "Save & Apply").click().run()
    active = app.session_state["shown_services"]
    app.session_state["fail_build"] = True
    app.text_input[0].set_value("another-model").run()
    next(widget for widget in app.checkbox if widget.label.startswith("Allow these providers")).check().run()
    next(widget for widget in app.button if widget.label == "Save & Apply").click().run()
    assert any("Fixture build failure" in item.value for item in app.error)
    assert app.session_state["shown_services"] is active and not active.closed
    assert active.chat.answer.name == "mock-hosted-model"


def test_settings_sections_follow_the_required_order(monkeypatch):
    app = AppTest.from_string(SETTINGS_WITH_CONVERSATION).run()
    headings = [item.value for item in app.subheader]
    assert headings == ["Execution mode", "Chat model", "API key", "Test and apply"]
    assert [expander.label for expander in app.expander] == ["Advanced settings"]  # limits and overrides
    assert not any(button.label == "Online" for button in app.button)
    assert any("Online mode" in item.value and "not available" in item.value for item in app.caption)
    assert any(item.value.startswith("Status: Active now") for item in app.caption)
    assert any("Not needed" in item.value for item in app.text)


def test_factory_reuses_a_given_memory_store():
    from enterprisemind.core.config import MemorySettings
    from enterprisemind.memory.store import ConversationMemoryStore

    store = ConversationMemoryStore(MemorySettings())
    with build_application_services(ROOT / "config.yaml", memory=store) as services:
        assert services.memory is store and services.conversation.store is store
    assert not store.history(store.create_session())  # closing services leaves the store usable


def test_diagnostics_name_the_failed_stage_provider_and_provider_default_sampling(monkeypatch):
    from enterprisemind.core.config import AnsweringSettings
    from enterprisemind.memory.models import ConversationResult, RewriteResult
    from enterprisemind.pipelines.answering import AnsweringPipeline
    from enterprisemind.ui.components.diagnostics import diagnostic_rows
    from enterprisemind.ui.state import ChatExchange
    from fakes import RecordingRetriever

    provider, settings, _ = failing_google_provider(monkeypatch, 503)
    try:
        answer = AnsweringPipeline(RecordingRetriever(), provider, settings, AnsweringSettings()).answer(
            "What is the password rule?", "reranked")
    finally:
        provider.close()
    result = ConversationResult(session_id="s", status="operational_error", message="m", original_question="q",
                                retrieval_mode="reranked", answer=answer,
                                rewrite=RewriteResult(outcome="not_needed", prompt_version="v"))
    hosted_answer = settings.model_copy(update={"temperature": None})
    exchange = ChatExchange(question="q", result=result, ui_elapsed_seconds=0.1,
                            models={"answer_generation": hosted_answer})
    rows = {(row["Group"], row["Item"]): row["Value"] for row in diagnostic_rows(exchange)}
    assert rows[("Answer generation", "Configured model")] == "Google Gemini · gemini-test"
    assert rows[("Answer generation", "Model reported by the provider")] == "no reply received"
    assert rows[("Answer generation", "Requested temperature / effective sampling")] == "not sent / Provider default"
    assert rows[("Failure", "Stage · provider · model · HTTP status")] == (
        "Answer generation · Google Gemini · gemini-test · 503")
    assert rows[("Intent classification", "Configured model")] == "not reported"
