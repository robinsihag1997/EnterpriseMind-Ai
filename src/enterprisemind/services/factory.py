"""Create the application's shared objects once per process, and close them at the end.

One ``ApplicationServices`` owns the embedding client, the chat-model client (shared by answering
and routing), the cross-encoder (loaded on first use) and the memory store. Requests run one at a
time through ``ConversationPipeline``. ``close()`` waits for a running request to finish, then
closes the HTTP clients; later requests raise ``ServicesClosedError``. Resetting one user's
conversation never closes these shared objects.
"""

from dataclasses import dataclass
from collections.abc import Mapping
import os
from pathlib import Path

from pydantic import SecretStr

from enterprisemind.core.config import (ChatSettings, GenerationSettings, IndexSettings, load_chat_settings,
                                       load_index_settings, load_memory_settings, load_retrieval_settings)
from enterprisemind.embeddings.ollama import create_embedding_provider
from enterprisemind.generation.base import GenerationModelError, GenerationProvider
from enterprisemind.generation.context import prompt_token_budget
from enterprisemind.generation.ollama import create_generation_provider as create_ollama_provider
from enterprisemind.memory.router import IntentRouter
from enterprisemind.memory.store import ConversationMemoryStore
from enterprisemind.pipelines.answering import AnsweringPipeline
from enterprisemind.pipelines.conversation import ConversationPipeline
from enterprisemind.pipelines.support.direct_responses import list_active_documents
from enterprisemind.retrieval.pipeline import RetrievalPipeline
from enterprisemind.retrieval.reranker import CrossEncoderScorer


def create_chat_provider(settings: GenerationSettings, credentials: Mapping[str, SecretStr] | None = None, *,
                         consent: bool | None = None) -> GenerationProvider:
    if settings.provider == "ollama":
        return create_ollama_provider(settings)
    from enterprisemind.generation.hosted import HostedGenerationProvider

    allowed = consent if consent is not None else os.getenv("ENTERPRISEMIND_HOSTED_CHAT_CONSENT") == "yes"
    return HostedGenerationProvider(settings, credentials or {}, consent=allowed)


def build_answering_pipeline(config_path: Path, *, index_settings: IndexSettings | None = None,
                             chat: ChatSettings | None = None, credentials: Mapping[str, SecretStr] | None = None,
                             consent: bool | None = None) -> AnsweringPipeline:
    """Validate all settings before providers/index work; models resolve lazily."""
    configured_chat, answering = load_chat_settings(config_path)
    generation = (chat or configured_chat).answer
    retrieval, reranker = load_retrieval_settings(config_path)
    index = index_settings or load_index_settings(config_path)
    provider = create_chat_provider(generation, credentials, consent=consent)
    try:
        retriever = RetrievalPipeline(index, retrieval, create_embedding_provider(index.embeddings),
                                      scorer=CrossEncoderScorer(reranker))
    except Exception:
        _close_if_supported(provider)
        raise
    return AnsweringPipeline(retriever, provider, generation, answering)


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
    chat: ChatSettings | None = None
    routing_providers: tuple[GenerationProvider, ...] = ()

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
            for provider in self.routing_providers:
                _close_if_supported(provider)
            _close_if_supported(self.answering.retrieval.provider)

    def __enter__(self) -> "ApplicationServices":
        return self

    def __exit__(self, *exception_info: object) -> None:
        self.close()


def assemble_services(answering: AnsweringPipeline, config_path: Path, *, chat: ChatSettings | None = None,
                      credentials: Mapping[str, SecretStr] | None = None, consent: bool | None = None,
                      memory: ConversationMemoryStore | None = None) -> ApplicationServices:
    """Add memory and intent routing around an existing answering pipeline (injectable for tests).

    Document discovery lists the same index this answering pipeline retrieves from, so each
    workspace lists only its own documents. Passing ``memory`` reuses an existing conversation
    store, so services rebuilt with other models keep every browser's conversation.
    """
    memory_settings = load_memory_settings(config_path)
    store = memory if memory is not None else ConversationMemoryStore(memory_settings)
    stage_settings = (chat.intent, chat.understanding) if chat is not None else (
        answering.generation_settings, answering.generation_settings,
    )
    providers = {answering.generation_settings: answering.provider}
    try:
        for settings in stage_settings:
            if settings not in providers:
                providers[settings] = create_chat_provider(settings, credentials, consent=consent)
    except Exception:
        for provider in providers.values():
            _close_if_supported(provider)
        _close_if_supported(answering.retrieval.provider)
        raise
    intent, understanding = stage_settings
    router = IntentRouter(providers[understanding], memory_settings, prompt_token_budget(understanding, answering.settings),
                          intent_provider=providers[intent], intent_budget=prompt_token_budget(intent, answering.settings))
    index_settings = answering.retrieval.index_settings

    def list_documents():
        return list_active_documents(index_settings)

    conversation = ConversationPipeline(answering, router, store, memory_settings, document_lister=list_documents)
    routing_providers = tuple(provider for provider in providers.values() if provider is not answering.provider)
    return ApplicationServices(answering=answering, conversation=conversation, memory=store, chat=chat,
                               routing_providers=routing_providers)


def build_application_services(config_path: Path, *, index_settings: IndexSettings | None = None,
                               chat: ChatSettings | None = None, credentials: Mapping[str, SecretStr] | None = None,
                               consent: bool | None = None,
                               memory: ConversationMemoryStore | None = None) -> ApplicationServices:
    """Validate every setting, including memory, before any model or index is contacted."""
    load_memory_settings(config_path)
    configured_chat, answer_settings = load_chat_settings(config_path)
    chat = chat or configured_chat
    for settings in (chat.intent, chat.understanding, chat.answer):
        if prompt_token_budget(settings, answer_settings) <= 0:
            raise GenerationModelError("Chat context must fit the output allowance and prompt reserve")
    answering = build_answering_pipeline(config_path, index_settings=index_settings, chat=chat,
                                         credentials=credentials, consent=consent)
    return assemble_services(answering, config_path, chat=chat, credentials=credentials, consent=consent,
                             memory=memory)
