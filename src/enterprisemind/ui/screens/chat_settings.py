"""Configure chat clients owned by one Streamlit browser session."""

from collections.abc import Callable
from contextlib import closing
from dataclasses import dataclass, field
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import sqlite3
from tempfile import NamedTemporaryFile
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, SecretStr, ValidationError
import streamlit as st

from enterprisemind.core.config import (ChatSettings, GenerationSettings, load_chat_settings, load_index_settings,
                                        load_retrieval_settings)
from enterprisemind.generation.base import GenerationError, GenerationResponseError
from enterprisemind.generation.hosted import OFFICIAL_ENDPOINTS, credentials_for, hosted_endpoint
from enterprisemind.generation.models import NeedsAnswerDraft
from enterprisemind.memory.models import IntentDraft, UnderstandingDraft
from enterprisemind.services.documents import mutable_settings
from enterprisemind.services.factory import ApplicationServices, create_chat_provider
from enterprisemind.ui.components.chat import close_custom_reply
from enterprisemind.ui.components.diagnostics import PROVIDER_LABELS
from enterprisemind.ui.screens.assistant import CLARIFICATION_FOR_KEY, PENDING_KEY
from enterprisemind.ui.state import STATE_KEY

STAGES = {"intent": "Intent classification", "understanding": "Query understanding", "answer": "Answer generation"}


class Preferences(BaseModel):
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)
    chat: ChatSettings | None = None
    retrieval_mode: Literal["baseline", "hybrid", "reranked"] = "reranked"
    show_diagnostics: bool = False
    page: str = "AI Assistant"


def operator_preferences_path(root: Path) -> Path | None:
    """An explicit operator opt-in is required even on a loopback listener."""
    headers = st.context.headers
    host = headers.get("Host", "").partition(":")[0].lower()
    if (os.getenv("ENTERPRISEMIND_LOCAL_PROFILE") == "yes"
            and st.get_option("server.address") in ("127.0.0.1", "localhost")
            and host in ("127.0.0.1", "localhost")
            and not any(name.lower().startswith(("forwarded", "x-forwarded-")) for name in headers)):
        return root / ".operator" / "preferences.json"
    return None


def load_preferences(path: Path | None) -> Preferences:
    if path is not None:
        try:
            return Preferences.model_validate_json(path.read_bytes())
        except (OSError, ValidationError):
            pass
    return Preferences()


def save_preferences(path: Path, preferences: Preferences) -> None:
    """Write preferences atomically: a temporary file is flushed, then renamed over the old one.

    API keys are not part of Preferences, so they are never written to disk.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as temporary:
        temporary_path = Path(temporary.name)
        try:
            temporary.write(preferences.model_dump_json().encode("utf-8"))
            temporary.flush()
            os.fsync(temporary.fileno())
        except BaseException:
            temporary.close()
            temporary_path.unlink(missing_ok=True)
            raise
    try:
        os.replace(temporary_path, path)
    finally:
        temporary_path.unlink(missing_ok=True)


def clear_chat_turn() -> None:
    """Forget this browser's displayed conversation (used when the workspace changes)."""
    for key in (STATE_KEY, PENDING_KEY, CLARIFICATION_FOR_KEY):
        st.session_state.pop(key, None)
    close_custom_reply()


# One browser's chat state: its services, session-only API keys and saved preferences.
@dataclass
class BrowserChat:
    services: ApplicationServices | None = None
    credentials: dict[str, SecretStr] = field(default_factory=dict, repr=False)
    preferences: Preferences | None = None
    preferences_path: Path | None = None
    tests: list[str] = field(default_factory=list)
    tested_scope: tuple | None = field(default=None, repr=False)

    def save(self, preferences: Preferences) -> None:
        if self.preferences_path is not None:
            save_preferences(self.preferences_path, preferences)
        self.preferences = preferences

    def forget(self) -> None:
        self.close()
        self.credentials.clear()
        self.tests.clear()
        self.tested_scope = None

    def close(self) -> None:
        if self.services is not None:
            self.services.close()
            self.services = None

    def replace(self, services: ApplicationServices) -> None:
        self.close()
        self.services = services


@st.cache_resource(scope="session", on_release=BrowserChat.close)
def _browser_chat(owner: str) -> BrowserChat:
    """Release browser-owned clients when their session resource is released."""
    return BrowserChat()


def browser_chat() -> BrowserChat:
    owner = st.session_state.get("chat_client_owner")
    if owner is None:
        owner = uuid4().hex
        st.session_state["chat_client_owner"] = owner
    return _browser_chat(owner)


def _model_fields(prefix: str, default: GenerationSettings, available: list[str], *,
                  limits_area=None) -> GenerationSettings:
    """Provider, model identifier and token limits for one model.

    ``limits_area`` is where the context and output limits are drawn (the Advanced settings
    section for the shared model); None draws them right here, under the model.
    """
    fallback = default.provider if default.provider in available else "ollama"
    provider = st.selectbox("Provider", available, index=available.index(fallback),
                            format_func=PROVIDER_LABELS.__getitem__, key=f"{prefix}_provider_{len(available)}")
    name = st.text_input("Model identifier", value=default.name if default.provider == provider else "",
                         key=f"{prefix}_{provider}_model").strip()
    base_url = None
    if provider == "ollama":
        base_url = default.base_url if default.provider == provider else "http://127.0.0.1:11434"
    if provider == "openai_compatible":
        base_url = st.text_input("Approved API base URL", value=default.base_url or "",
                                key=f"{prefix}_compatible_base").strip()
    with limits_area if limits_area is not None else st.container():
        if limits_area is not None:
            st.markdown("**Model limits**")
        context = st.number_input("Context window", min_value=1024, value=default.context_window,
                                  step=1024, key=f"{prefix}_context")
        output = st.number_input("Output tokens", min_value=1, value=default.output_tokens,
                                 step=128, key=f"{prefix}_output")
    same_local_model = provider == default.provider == "ollama" and name == default.name
    return GenerationSettings(provider=provider, name=name, base_url=base_url, context_window=context,
                              output_tokens=output, temperature=default.temperature if provider == default.provider else None,
                              expected_digest=default.expected_digest if same_local_model else None)


def _test_connection(chat: ChatSettings, credentials: dict[str, SecretStr], consent: bool) -> list[str]:
    """Use the application's three schemas with synthetic input and no workspace data."""
    probes = (
        (chat.intent, IntentDraft, "Classify the synthetic message 'Hello'."),
        (chat.understanding, UnderstandingDraft, "Rewrite the synthetic question 'What is the office schedule?'"),
        (chat.answer, NeedsAnswerDraft, "No evidence is provided. Return one need with empty claims."),
    )
    results = []
    for label, (settings, draft, prompt) in zip(STAGES.values(), probes):
        provider = None
        result = "Structured response passed"
        try:
            provider = create_chat_provider(settings, credentials, consent=consent)
            response = provider.generate([{"role": "user", "content": prompt}], draft.model_json_schema())
            if response.done_reason != "stop":
                raise GenerationResponseError("Connection test returned an incomplete structured reply")
            draft.model_validate_json(response.content)
        except GenerationError as error:
            result = str(error)
        except ValidationError:
            result = "Response failed the application schema"
        finally:
            close = getattr(provider, "close", None)
            if callable(close):
                close()
        timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        results.append(f"{label} · {settings.name} · {result} · {timestamp}")
    return results


HOSTED_DATA_NOTICE = (
    "Hosted models receive data from this conversation, including questions asked before this change. "
    "Intent classification receives the current message and the previous question. Query understanding "
    "receives earlier questions and clarification text. Answer generation receives the standalone question "
    "and the selected company document passages.")
CONSENT_LABEL = ("Allow these providers to receive this conversation's earlier and new questions and the "
                 "selected company document passages for this workspace")


def _render_knowledge_and_retrieval(root: Path, workspace: str, retrieval_mode: str) -> None:
    """Read-only facts about the local index; nothing here contacts a model."""
    index = load_index_settings(root / "config.yaml")
    if workspace == "Mutable workspace":
        index = mutable_settings(index, root / "data/workspaces/mutable")
    _, reranker = load_retrieval_settings(root / "config.yaml")
    generation_id = "No active generation"
    if index.storage.metadata_db.is_file():
        try:
            uri = index.storage.metadata_db.resolve().as_uri() + "?mode=ro"
            with closing(sqlite3.connect(uri, uri=True)) as connection:
                row = connection.execute("SELECT generation_id FROM active_generation WHERE corpus_id=?",
                                         (index.ingestion.corpus_id,)).fetchone()
            if row is not None:
                generation_id = row[0]
        except sqlite3.Error:
            generation_id = "Index status unavailable"
    st.text(f"Embeddings · {index.embeddings.provider} · {index.embeddings.model}")
    st.text(f"Vector database · Local Chroma · {generation_id}")
    st.text(f"Reranker · {reranker.name} · Retrieval · {retrieval_mode}")


def _settings_status(chat: ChatSettings, active: ChatSettings | None, saved: ChatSettings | None,
                     configured: ChatSettings, credentials_changed: bool) -> str:
    """Whether the form shows the active, the saved or an unsaved configuration."""
    running = active or configured
    parts = ["Active now" if chat == running else "Not active"]
    if saved is not None:
        parts.append("saved" if chat == saved else "differs from the saved settings")
    if chat != running or credentials_changed:
        parts.append("unsaved changes: Save & Apply to use them")
    return "Status: " + " · ".join(parts)


def render_chat_settings(root: Path, workspace: str, build_services: Callable[..., ApplicationServices]) -> None:
    """Settings for this browser. Nothing here calls a hosted model unless the user tests or applies.

    Page order: execution mode, chat model, API key, test and apply, then Advanced settings.
    Streamlit draws elements where they are created, so an empty container is created for each
    section first and filled later: the API key section depends on the stage overrides that are
    read in Advanced settings at the bottom of the page.
    """
    session = browser_chat()
    configured, _ = load_chat_settings(root / "config.yaml")
    active = session.services.chat if session.services is not None else None
    saved = session.preferences.chat if session.preferences is not None else None
    defaults = active or saved or configured
    _apply_requested_resets()

    st.subheader("Execution mode")
    mode = st.radio("Execution mode", ["offline", "hybrid"], index=int(defaults.mode == "hybrid"),
                    format_func=str.title, horizontal=True, key="chat_settings_mode",
                    help="Offline: every model runs locally in Ollama. Hybrid: chat stages can use a hosted provider.")
    st.caption("Online mode (hosted embeddings and reranking) is not available.")
    status_area = st.container()
    _render_active_models(session, active, saved)
    if mode == "offline" and configured.mode == "offline" and defaults.mode == "hybrid":
        defaults = configured
    available = ["ollama"] if mode == "offline" else list(PROVIDER_LABELS)

    model_area = st.container()
    credentials_area = st.container()
    actions_area = st.container()
    advanced_area = st.expander("Advanced settings", icon=":material/tune:")

    with model_area:
        st.subheader("Chat model")
        try:
            shared = _model_fields("shared_chat", defaults.answer, available, limits_area=advanced_area)
        except ValidationError:
            session.tests.clear()
            st.info("Enter a model identifier and compatible token limits to continue.")
            return
        summary_area = st.container()
    with advanced_area:
        stages = _stage_overrides(session, defaults, shared, available)
        if stages is None:
            return
        st.markdown("**Knowledge and retrieval** (local, read-only)")
        _render_knowledge_and_retrieval(root, workspace, session.preferences.retrieval_mode
                                        if session.preferences is not None else "reranked")
    with model_area:
        validated = _validated_chat(mode, stages)
    if validated is None:
        return
    chat, destinations = validated
    with summary_area:
        _render_stage_summary(stages)
    with credentials_area:
        credentials, consent = _render_credentials(session, workspace, chat, stages, destinations)
    with status_area:
        st.caption(_settings_status(chat, active, saved, configured, credentials != session.credentials))
    with actions_area:
        _render_test_and_apply(session, workspace, chat, stages, credentials, consent, destinations, build_services)


def _apply_requested_resets() -> None:
    """Finish a reset that a button asked for in the previous run (widget values are cleared)."""
    if st.session_state.pop("reset_chat_settings", False):
        for key in list(st.session_state):
            if key.startswith(("chat_", "shared_chat_", "intent_", "understanding_", "answer_")) and key != "chat_client_owner":
                st.session_state.pop(key)
    if st.session_state.pop("clear_chat_key_inputs", False):
        for key in list(st.session_state):
            if key.startswith("chat_api_key_"):
                st.session_state.pop(key)
        st.success("Settings applied. Your conversation continues with the new models.")


def _render_active_models(session: BrowserChat, active: ChatSettings | None, saved: ChatSettings | None) -> None:
    if saved is not None and active is None:
        st.info("Saved configuration selected. Apply it to reconnect and renew hosted consent.")
    if active is not None:
        st.text("Active in this browser")
        for stage, label in STAGES.items():
            settings = getattr(active, stage)
            st.text(f"{label} · {PROVIDER_LABELS[settings.provider]} · {settings.name}")
    st.caption("Operator preferences are saved locally." if session.preferences_path else
               "Preferences are browser-session only. Local persistence requires the desktop opt-in.")


def _stage_overrides(session: BrowserChat, defaults: ChatSettings, shared: GenerationSettings,
                     available: list[str]) -> dict[str, GenerationSettings] | None:
    """Each stage uses the shared model unless its override is ticked. None when an override is invalid."""
    st.markdown("**Stage overrides** (optional: a different model for one stage)")
    stages = {}
    for column, (stage, label) in zip(st.columns(3), STAGES.items()):
        with column:
            default = getattr(defaults, stage)
            enabled = st.checkbox(f"Override {label.lower()}", value=default != defaults.answer,
                                  key=f"chat_override_{stage}")
            if not enabled:
                stages[stage] = shared
                continue
            try:
                stages[stage] = _model_fields(stage, default, available)
            except ValidationError:
                session.tests.clear()
                st.info(f"Enter a model identifier and valid limits for {label.lower()}.")
                return None
    return stages


def _validated_chat(mode: str, stages: dict[str, GenerationSettings]
                    ) -> tuple[ChatSettings, dict[str, list[str]]] | None:
    """The chat settings and, for each hosted endpoint, the stages that use it. None after an error."""
    try:
        chat = ChatSettings(mode=mode, **stages)
        destinations: dict[str, list[str]] = {}
        for stage, settings in stages.items():
            if settings.provider == "ollama":
                continue
            endpoint = hosted_endpoint(settings)
            if settings.provider == "openai_compatible" and endpoint in OFFICIAL_ENDPOINTS.values():
                st.error("Choose the named provider for its official API endpoint.")
                return None
            destinations.setdefault(endpoint, []).append(STAGES[stage])
    except (GenerationError, ValidationError) as error:
        st.error(str(error) if isinstance(error, GenerationError) else "Check the mode and model settings.")
        return None
    return chat, destinations


def _render_stage_summary(stages: dict[str, GenerationSettings]) -> None:
    for column, (stage, label) in zip(st.columns(3), STAGES.items()):
        model = stages[stage]
        column.text(label)
        column.text(f"{PROVIDER_LABELS[model.provider]} · {model.name}")


def _render_test_and_apply(session: BrowserChat, workspace: str, chat: ChatSettings,
                           stages: dict[str, GenerationSettings], credentials: dict[str, SecretStr], consent: bool,
                           destinations: dict[str, list[str]], build_services: Callable[..., ApplicationServices]) -> None:
    """Test Connection, Save & Apply and Restore Defaults. Only these buttons can contact a model."""
    st.subheader("Test and apply")
    # Earlier test results are only valid for the same workspace, models and keys.
    key_fingerprints = []
    for settings in stages.values():
        if settings.provider == "ollama":
            continue
        try:
            key = credentials_for(settings, credentials)
            key_fingerprints.append(sha256(key.get_secret_value().encode()).digest())
        except GenerationError:
            key_fingerprints.append(None)
    test_scope = (workspace, chat, tuple(key_fingerprints))
    if session.tested_scope != test_scope:
        session.tests.clear()
    st.caption("Test Connection sends up to three synthetic requests. Hosted providers may charge for them. "
               "Save & Apply keeps your conversation; only New conversation clears it.")
    apply_column, test_column, restore_column = st.columns(3)
    needs_consent = bool(destinations) and not consent
    apply = apply_column.button("Save & Apply", type="primary", disabled=needs_consent)
    test = test_column.button("Test Connection", disabled=needs_consent)
    if restore_column.button("Restore Defaults"):
        _restore_defaults(session)
    try:
        if test:
            session.tests = _test_connection(chat, credentials, consent)
            session.tested_scope = test_scope
        for result in session.tests:
            st.text(result)
        if apply:
            _apply(session, workspace, chat, credentials, consent, build_services)
    except GenerationError as error:
        st.error(str(error))
    except ValidationError:
        st.error("A provider returned data that failed the application schema.")


def _restore_defaults(session: BrowserChat) -> None:
    """Back to config.yaml models; the conversation is kept."""
    try:
        session.save(Preferences(page="Settings"))
    except OSError:
        st.error("Could not restore the local preferences file.")
        return
    session.forget()
    for key in ("retrieval_mode", "show_diagnostics"):
        st.session_state.pop(key, None)
    st.session_state["reset_chat_settings"] = True
    st.rerun()


def _render_credentials(session: BrowserChat, workspace: str, chat: ChatSettings,
                        stages: dict[str, GenerationSettings],
                        destinations: dict[str, list[str]]) -> tuple[dict[str, SecretStr], bool]:
    """Key fields, key source and consent for each hosted endpoint; returns the keys and the consent."""
    st.subheader("API key")
    credentials = dict(session.credentials)
    st.caption("Use an environment key across refreshes. Keys entered here are kept for this browser session only "
               "and are never saved.")
    if st.button("Forget Saved Credentials", help="Clear browser keys. Environment keys are managed outside the app."):
        session.forget()  # the browser returns to the default models; the conversation is kept
        st.session_state["reset_chat_settings"] = True
        st.rerun()
    if not destinations:
        st.text("Not needed: every stage uses the local Ollama service.")
        return credentials, False
    st.info(HOSTED_DATA_NOTICE)
    for endpoint, labels in destinations.items():
        st.text(f"{', '.join(labels)} · {endpoint}")
        model = next(settings for settings in stages.values()
                     if settings.provider != "ollama" and hosted_endpoint(settings) == endpoint)
        try:
            credentials_for(model, session.credentials)
            st.caption("Key source: this browser session" if endpoint in session.credentials
                       else "Key source: environment variable")
        except GenerationError:
            st.caption("Key source: not configured")
        suffix = sha256(endpoint.encode()).hexdigest()
        key = st.text_input(f"API key for {endpoint}", type="password", key=f"chat_api_key_{suffix}",
                            help="Leave blank to use the configured environment credential.").strip()
        if key:
            credentials[endpoint] = SecretStr(key)
    scope = json.dumps([workspace, chat.model_dump(mode="json")], sort_keys=True)
    consent = st.checkbox(CONSENT_LABEL, key=f"chat_consent_{sha256(scope.encode()).hexdigest()}")
    st.caption("Consent: given for this configuration" if consent
               else "Consent: required before Test Connection or Save & Apply")
    return credentials, consent


def _apply(session: BrowserChat, workspace: str, chat: ChatSettings, credentials: dict[str, SecretStr],
           consent: bool, build_services: Callable[..., ApplicationServices]) -> None:
    """Build and validate the new services first; the old ones stay active if anything fails.

    The new services share the workspace's conversation store, so the conversation, its pending
    clarification and the displayed answers all stay. Replacing closes the old clients only after
    any request in flight has finished.
    """
    services = build_services(workspace, chat=chat, credentials=credentials, consent=consent)
    try:
        current = session.preferences or Preferences()
        values = current.model_dump(exclude={"chat"})
        session.save(Preferences(chat=chat, **values))
    except OSError:
        services.close()
        st.error("Could not write operator preferences. Your active settings were kept.")
        return
    session.replace(services)
    session.credentials = credentials
    st.session_state["clear_chat_key_inputs"] = True
    st.rerun()
