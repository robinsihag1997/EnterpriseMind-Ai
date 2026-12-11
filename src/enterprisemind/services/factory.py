"""Build validated, reusable application services once per process and close them explicitly.

Lifecycle contract (M5-07): one ApplicationServices per application process. It owns one
embedding provider, one generation provider (shared by answering and intent routing), one lazy
cross-encoder and one memory store. Use it sequentially, or through ConversationPipeline,
which serializes requests. Call ``close()`` (or use ``with``) to release HTTP clients;
``close`` first waits for any in-flight conversation request, so it never closes a provider
mid-request; afterwards new or queued requests raise ``ServicesClosedError`` (M7-02). A
user's conversation reset never closes shared services.
"""

from dataclasses import dataclass
from pathlib import Path

from enterprisemind.core.config import (IndexSettings, load_answering_settings, load_index_settings, load_memory_settings,
                                       load_retrieval_settings)
from enterprisemind.embeddings.factory import create_embedding_provider
from enterprisemind.generation.context import prompt_token_budget
from enterprisemind.generation.factory import create_generation_provider
from enterprisemind.memory.router import IntentRouter
from enterprisemind.memory.store import ConversationMemoryStore
from enterprisemind.memory.semantic import ScopedQueryEmbeddings, SemanticMemory
from enterprisemind.pipelines.answering import AnsweringPipeline
from enterprisemind.pipelines.conversation import ConversationPipeline
from enterprisemind.pipelines.direct_responses import list_active_documents
from enterprisemind.retrieval.pipeline import RetrievalPipeline
from enterprisemind.retrieval.reranker import CrossEncoderScorer


def build_answering_pipeline(config_path: Path, *, index_settings: IndexSettings | None = None) -> AnsweringPipeline:
    """Validate all settings before providers/index work; models resolve lazily."""
    generation, answering = load_answering_settings(config_path)
    retrieval, reranker = load_retrieval_settings(config_path)
    index = index_settings or load_index_settings(config_path)
    retriever = RetrievalPipeline(index, retrieval, create_embedding_provider(index.embeddings),
                                  scorer=CrossEncoderScorer(reranker))
    return AnsweringPipeline(retriever, create_generation_provider(generation), generation, answering)


def _close_if_supported(resource: object) -> None:
    close = getattr(resource, "close", None)
    if callable(close):
        close()


@dataclass
class ApplicationServices:
    """Everything one application process reuses across requests and sessions."""

    answering: AnsweringPipeline
    conversation: ConversationPipeline
    memory: ConversationMemoryStore
    closed: bool = False

    def close(self) -> None:
        """Release provider HTTP clients after any in-flight request; safe to call more than once."""
        with self.conversation.request_lock:
            if self.closed:
                return
            self.closed = True
            # Mark first so a queued request fails cleanly instead of using closed clients.
            self.conversation.closed = True
            self.answering.closed = True
            _close_if_supported(self.answering.provider)
            _close_if_supported(self.answering.retrieval.provider)

    def __enter__(self) -> "ApplicationServices":
        return self

    def __exit__(self, *exception_info: object) -> None:
        self.close()


def assemble_services(answering: AnsweringPipeline, config_path: Path) -> ApplicationServices:
    """Add memory and intent routing around an existing answering pipeline (injectable for tests).

    Document discovery lists the same index this answering pipeline retrieves from, so each
    workspace lists only its own documents.
    """
    memory_settings = load_memory_settings(config_path)
    query_embeddings = ScopedQueryEmbeddings(answering.retrieval.provider,
                                              max_entries=2 * memory_settings.max_standalone_questions + 3)
    answering.retrieval.provider = query_embeddings
    semantic = SemanticMemory(query_embeddings)
    store = ConversationMemoryStore(memory_settings, semantic)
    budget = prompt_token_budget(answering.generation_settings, answering.settings)
    router = IntentRouter(answering.provider, memory_settings, budget, semantic=semantic)
    index_settings = answering.retrieval.index_settings

    def list_documents():
        return list_active_documents(index_settings)

    conversation = ConversationPipeline(answering, router, store, memory_settings, document_lister=list_documents,
                                        query_embeddings=query_embeddings)
    return ApplicationServices(answering=answering, conversation=conversation, memory=store)


def build_application_services(config_path: Path) -> ApplicationServices:
    """Validate every setting, including memory, before any model or index is contacted."""
    load_memory_settings(config_path)
    return assemble_services(build_answering_pipeline(config_path), config_path)
