"""EnterpriseMind AI Streamlit entry point (local only).

Run: .\\.venv\\Scripts\\python.exe -m streamlit run app.py --server.address 127.0.0.1

One ApplicationServices per server process is cached with ``st.cache_resource`` (D33):
models, retrieval, the conversation pipeline and the memory store are built once and
reused by every browser session; per-browser state lives in ``st.session_state``.
Cleanup: ``on_release`` closes the services if the cache entry is cleared, and an
``atexit`` hook closes them at interpreter shutdown. ``close`` waits for any in-flight
request first, so providers are never closed mid-request.
"""

import atexit
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import streamlit as st  # noqa: E402

from enterprisemind.services.factory import ApplicationServices, build_application_services  # noqa: E402
from enterprisemind.ui.dashboard import run_dashboard  # noqa: E402
from enterprisemind.services.factory import assemble_services, build_answering_pipeline  # noqa: E402
from enterprisemind.services.documents import mutable_settings  # noqa: E402
from enterprisemind.core.config import load_index_settings  # noqa: E402

CONFIG_PATH = ROOT / "config.yaml"


def _close_services(services: ApplicationServices) -> None:
    services.close()


@st.cache_resource(show_spinner="Loading EnterpriseMind services…", on_release=_close_services)
def load_services(workspace: str) -> ApplicationServices:
    if workspace == "Mutable workspace":
        settings = mutable_settings(load_index_settings(CONFIG_PATH), ROOT / "data/workspaces/mutable")
        services = assemble_services(build_answering_pipeline(CONFIG_PATH, index_settings=settings), CONFIG_PATH)
    else:
        services = build_application_services(CONFIG_PATH)
    atexit.register(services.close)
    return services


run_dashboard(load_services, ROOT)
