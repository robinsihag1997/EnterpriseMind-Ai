"""EnterpriseMind AI Streamlit entry point (local only).

Run: .\\.venv\\Scripts\\python.exe -m streamlit run app.py --server.address 127.0.0.1

One ApplicationServices per server process is cached with ``st.cache_resource`` (D33):
models, retrieval and the conversation pipeline are built once and reused by every browser
session; per-browser state lives in ``st.session_state``. Each workspace has one cached
conversation store, shared by these services and by any a browser builds in Settings, so
changing models keeps the conversation.
Cleanup: ``on_release`` closes the services if the cache entry is cleared, and an
``atexit`` hook closes them at interpreter shutdown. ``close`` waits for any in-flight
request first, so providers are never closed mid-request.
"""

import atexit
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import streamlit as st

from enterprisemind.services.factory import ApplicationServices, build_application_services
from enterprisemind.ui.screens.dashboard import run_dashboard
from enterprisemind.services.documents import mutable_settings
from enterprisemind.core.config import load_chat_settings, load_index_settings, load_log_level, load_memory_settings
from enterprisemind.memory.store import ConversationMemoryStore
from enterprisemind.generation.base import GenerationModelError
from enterprisemind.pipelines.support.request_log import configure_logging

CONFIG_PATH = ROOT / "config.yaml"


def _close_services(services: ApplicationServices) -> None:
    services.close()


@st.cache_resource
def load_memory(workspace: str) -> ConversationMemoryStore:
    """The workspace's conversations, kept apart from any one set of models."""
    return ConversationMemoryStore(load_memory_settings(CONFIG_PATH))


def build_workspace_services(workspace: str, **chat_options) -> ApplicationServices:
    configure_logging(load_log_level(CONFIG_PATH))
    settings = None
    if workspace == "Mutable workspace":
        settings = mutable_settings(load_index_settings(CONFIG_PATH), ROOT / "data/workspaces/mutable")
    return build_application_services(CONFIG_PATH, index_settings=settings, memory=load_memory(workspace),
                                      **chat_options)


@st.cache_resource(show_spinner="Loading EnterpriseMind services…", on_release=_close_services)
def load_services(workspace: str) -> ApplicationServices:
    chat, _ = load_chat_settings(CONFIG_PATH)
    if chat.mode != "offline":
        raise GenerationModelError("Apply the Hybrid configuration in Settings for this browser")
    services = build_workspace_services(workspace, chat=chat, consent=False)
    atexit.register(services.close)
    return services


run_dashboard(load_services, ROOT, build_services=build_workspace_services)
