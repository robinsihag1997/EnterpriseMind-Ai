"""Offline application services for Streamlit AppTest runs (no Ollama, no cross-encoder).

The real ConversationPipeline, AnsweringPipeline, rewriter, validation and memory store are
used; only the generation provider and retriever are scripted. ``tests/ui_app_script.py``
reads ``CURRENT`` through a ``st.cache_resource`` loader, as app.py does with real services.
"""

from __future__ import annotations

import json
from pathlib import Path

from enterprisemind.core.config import AnsweringSettings, GenerationSettings, MemorySettings
from enterprisemind.memory.router import IntentRouter
from enterprisemind.memory.store import ConversationMemoryStore
from enterprisemind.pipelines.answering import AnsweringPipeline
from enterprisemind.pipelines.conversation import ConversationPipeline
from enterprisemind.services.factory import ApplicationServices
from fakes import intent_json, rewrite_json  # noqa: F401  (re-exported for UI tests)
from fakes import REWRITE_BUDGET, ROOT, RecordingRetriever, ScriptedGenerationProvider, index_settings

SCRIPT = Path(__file__).with_name("ui_app_script.py")
PASSWORD_TEXT = "Passwords must contain at least 14 characters."
CURRENT: ApplicationServices | None = None
LOAD_COUNT = 0


def answer_json(claim: str = "Passwords need at least 14 characters.", quote: str = PASSWORD_TEXT) -> str:
    return json.dumps({"status": "answered", "reason": "",
                       "claims": [{"text": claim, "evidence": [{"label": "E1", "quote": quote}]}]})


def insufficient_json(reason: str = "No evidence about salaries.") -> str:
    return json.dumps({"status": "insufficient_evidence", "claims": [], "reason": reason})


def generation_settings() -> GenerationSettings:
    return GenerationSettings(name="qwen2.5:7b", base_url="http://ollama.test:11434", retry_backoff_seconds=0,
                              expected_digest="a" * 64)


def make_services(tmp_path: Path, *, rewrites: list | None = None, answers: list | None = None,
                  hits: list | None = None, retriever=None, memory: MemorySettings | None = None,
                  intents: list | None = None, document_lister=None):
    """Return (services, provider, retriever). Index status reads tmp_path, so no real index is touched."""
    memory = memory if memory is not None else MemorySettings()
    provider = ScriptedGenerationProvider(rewrites, answers, intents=intents)
    if retriever is None:
        retriever = RecordingRetriever(hits)
        retriever.index_settings = index_settings(tmp_path, ROOT / "data/documents")
        retriever.provider = None
        retriever.scorer = None
    answering = AnsweringPipeline(retriever, provider, generation_settings(), AnsweringSettings())
    store = ConversationMemoryStore(memory)
    conversation = ConversationPipeline(answering, IntentRouter(provider, memory, REWRITE_BUDGET), store, memory,
                                        document_lister=document_lister)
    services = ApplicationServices(answering=answering, conversation=conversation, memory=store)
    return services, provider, retriever


def install(services: ApplicationServices) -> None:
    global CURRENT, LOAD_COUNT
    CURRENT = services
    LOAD_COUNT = 0
