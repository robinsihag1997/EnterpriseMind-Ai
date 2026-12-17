"""Native Streamlit navigation checks with isolated storage and no model calls."""

from pathlib import Path
import pytest
from streamlit.testing.v1 import AppTest

from enterprisemind.ui.screens.dashboard import PAGES
from enterprisemind.services.documents import DocumentWorkspace, validate_upload
from fakes import FakeEmbeddingProvider
from fakes import ROOT


@pytest.fixture
def dashboard(tmp_path):
    script = f'''
from pathlib import Path
from enterprisemind.ui.screens.dashboard import run_dashboard
from enterprisemind.services.factory import assemble_services, build_answering_pipeline
from enterprisemind.services.documents import mutable_settings
from enterprisemind.core.config import load_index_settings
from fakes import FakeEmbeddingProvider
import streamlit as st
root = Path({str(ROOT)!r})
settings = mutable_settings(load_index_settings(root / "config.yaml"), Path({str(tmp_path / "mutable")!r}))
st.session_state["test_settings"] = settings
def load(workspace):
    services = assemble_services(build_answering_pipeline(root / "config.yaml", index_settings=settings), root / "config.yaml")
    services.answering.retrieval.provider = FakeEmbeddingProvider()
    return services
run_dashboard(load, root)
'''
    return AppTest.from_string(script, default_timeout=30).run()


def test_all_navigation_pages(dashboard):
    assert not dashboard.exception
    assert PAGES[0] == "AI Assistant" and len(dashboard.chat_input) == 1  # the assistant opens first
    for page in PAGES:
        dashboard.sidebar.radio[0].set_value(page).run()
        assert not dashboard.exception
        assert not dashboard.error
        if page == "AI Assistant":
            assert len(dashboard.chat_input) == 1
        else:
            assert dashboard.title[0].value == page


def test_mutable_ingestion_empty_state(dashboard):
    dashboard.sidebar.selectbox[0].select("Mutable workspace").run()
    dashboard.sidebar.radio[0].set_value("Document Ingestion").run()
    assert not dashboard.error and not dashboard.exception
    analyze = [button for button in dashboard.button if button.label == "Analyze changes"][0]
    assert analyze.disabled
    assert not any(button.label == "Process and Publish" for button in dashboard.button)


def test_deletion_preview_survives_navigation_and_publish_is_consumed(dashboard):
    manager = DocumentWorkspace(dashboard.session_state["test_settings"])
    files = (validate_upload("policy.txt", b"Employees receive annual leave.", 10000),
             validate_upload("security.txt", b"Employees must use multifactor authentication.", 10000))
    manager.publish(manager.preview(files, set(), set()), FakeEmbeddingProvider())
    dashboard.sidebar.selectbox[0].select("Mutable workspace").run()
    dashboard.sidebar.radio[0].set_value("Knowledge Base").run()
    dashboard.checkbox[0].check().run()
    button = [button for button in dashboard.button if button.label == "Analyze document deletion"][0]
    button.click().run()
    dashboard.sidebar.radio[0].set_value("Document Ingestion").run()
    assert not dashboard.exception
    button = [button for button in dashboard.button if button.label == "Process and Publish"][0]
    button.click().run()
    assert not dashboard.exception and not dashboard.error
    assert dashboard.session_state["publication_report"]["document_count"] == 1
    generation = manager.active().record.generation_id
    dashboard.run()
    assert manager.active().record.generation_id == generation
    assert not any(button.label == "Process and Publish" for button in dashboard.button)


def test_overview_shortcut_opens_page_and_help_page_renders(dashboard):
    dashboard.sidebar.radio[0].set_value("Overview").run()
    dashboard.button(key="goto_AI Assistant").click().run()
    assert not dashboard.exception
    assert dashboard.sidebar.radio[0].value == "AI Assistant"
    assert len(dashboard.chat_input) == 1
    dashboard.sidebar.radio[0].set_value("Help and Glossary").run()
    assert not dashboard.exception and not dashboard.error
    assert dashboard.title[0].value == "Help and Glossary"
    assert any("Glossary" == header.value for header in dashboard.subheader)


def test_read_only_workspace_explains_how_to_upload(dashboard):
    dashboard.sidebar.radio[0].set_value("Document Ingestion").run()
    assert "Editable workspace" in dashboard.info[0].value


def test_fresh_dashboard_restores_saved_hybrid_without_sending_requests(dashboard, tmp_path, monkeypatch):
    from enterprisemind.core.config import ChatSettings, GenerationSettings, load_chat_settings
    from enterprisemind.ui.screens import dashboard as screen
    from enterprisemind.ui.screens.chat_settings import Preferences, load_preferences, save_preferences

    path = tmp_path / "operator.json"
    offline, _ = load_chat_settings(ROOT / "config.yaml")
    profile = ChatSettings(mode="hybrid", intent=offline.intent, understanding=offline.understanding,
                           answer=GenerationSettings(provider="google", name="gemini-fixture"))
    save_preferences(path, Preferences(chat=profile, page="AI Assistant", show_diagnostics=True))
    monkeypatch.setattr(screen, "operator_preferences_path", lambda _: path)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    fresh = AppTest.from_file(dashboard._script_path, default_timeout=30).run()
    assert any("waiting for consent" in warning.value for warning in fresh.warning)
    assert not fresh.chat_input
    next(button for button in fresh.button if button.label == "Open Settings").click().run()
    assert not fresh.exception
    assert any(widget.value == "gemini-fixture" for widget in fresh.text_input)
    assert any(caption.value == "Key source: not configured" for caption in fresh.caption)
    assert load_preferences(path).page == "Settings"
    assert not any(button.label == "Analyze changes" for button in dashboard.button)


def test_analytics_shows_recorded_development_results_not_held_out_accuracy(dashboard):
    dashboard.sidebar.radio[0].set_value("Analytics and Evaluation").run()
    assert not dashboard.exception and not dashboard.error
    metrics = {metric.label: metric.value for metric in dashboard.metric}
    assert metrics == {"Complete answers": "38 / 55", "Partial answers": "10 / 55", "Failed answers": "7 / 55"}
    assert any("not held-out accuracy" in item.value for item in dashboard.info)
    assert any("not the accuracy of the current application" in item.value for item in dashboard.warning)
