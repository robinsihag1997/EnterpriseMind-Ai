"""Per-browser conversation state, kept apart from the shared ApplicationServices.

Streamlit gives every browser session its own ``session_state``. This module keeps one
``BrowserConversation`` there: the server-generated memory session ID, the displayed
transcript and a revision counter. It imports no Streamlit, so it is unit-testable.

The displayed transcript is presentation only. It is never sent back to the model: the
bounded memory store (Module 6) is the only conversation context the rewriter sees.
"""

from collections.abc import MutableMapping
from dataclasses import dataclass, field
import threading
import time
from typing import Protocol

from enterprisemind.memory.models import ConversationResult
from enterprisemind.memory.store import UnknownSessionError
from enterprisemind.pipelines.answering import ServicesClosedError
from enterprisemind.pipelines.conversation import StaleRequestError
from enterprisemind.retrieval.models import RetrievalMode

# Explicit retention limit for the displayed transcript (not the rewriting memory window).
MAX_DISPLAYED_EXCHANGES = 30
STATE_KEY = "enterprisemind_conversation"
EXPIRED_NOTICE = ("Your previous conversation expired because the server released idle conversations. "
                  "A new conversation has started and the assistant no longer remembers earlier questions. "
                  "Your last question was not sent; please ask it again as a complete question.")
SERVICES_CLOSED_NOTICE = ("The assistant service was restarted while your question was waiting. "
                          "Your question was not answered; please ask it again.")


class MemoryStore(Protocol):
    """The ConversationMemoryStore methods the UI uses."""

    def create_session(self) -> str: ...

    def reset(self, session_id: str) -> None: ...


class Asker(Protocol):
    """The ConversationPipeline method the UI uses; every question goes through it."""

    def ask(self, session_id: str, question: str, mode: RetrievalMode = "reranked", *,
            clarification_for: str | None = None) -> ConversationResult: ...


@dataclass(frozen=True)
class ChatExchange:
    """One displayed question and the complete validated result returned for it.

    ``result`` keeps its own citations and generation ID, so later reruns never resolve old
    citations against a newer index. ``ui_elapsed_seconds`` is measured around the
    ``ask`` call on the server, including any wait for the shared request lock.
    """

    question: str
    result: ConversationResult
    ui_elapsed_seconds: float


@dataclass
class BrowserConversation:
    """State for one browser session. ``revision`` changes on every reset or replacement."""

    session_id: str
    revision: int = 0
    exchanges: list[ChatExchange] = field(default_factory=list)
    notice: str | None = None
    lock: threading.Lock = field(default_factory=threading.Lock, repr=False, compare=False)


def get_browser_conversation(session_state: MutableMapping, memory: MemoryStore) -> BrowserConversation:
    """Return this browser's conversation, creating a fresh server-side session on first use."""
    conversation = session_state.get(STATE_KEY)
    if conversation is None:
        conversation = BrowserConversation(session_id=memory.create_session())
        session_state[STATE_KEY] = conversation
    return conversation


def reset_conversation(conversation: BrowserConversation, memory: MemoryStore) -> None:
    """Clear only this browser's transcript and memory; shared models and the index are untouched."""
    with conversation.lock:
        try:
            memory.reset(conversation.session_id)
        except UnknownSessionError:
            # Already released from the shared store: start a new session instead.
            conversation.session_id = memory.create_session()
        conversation.exchanges.clear()
        conversation.revision += 1
        conversation.notice = None


def _replace_expired_session(conversation: BrowserConversation, memory: MemoryStore, revision: int) -> None:
    """M6-11: never reuse the old ID or show the old transcript as remembered context."""
    with conversation.lock:
        if conversation.revision != revision:
            return  # a reset already replaced the session
        conversation.session_id = memory.create_session()
        conversation.exchanges.clear()
        conversation.revision += 1
        conversation.notice = EXPIRED_NOTICE


def _set_notice_if_current(conversation: BrowserConversation, revision: int, notice: str) -> None:
    with conversation.lock:
        if conversation.revision == revision:
            conversation.notice = notice


def ask_question(conversation: BrowserConversation, pipeline: Asker, memory: MemoryStore, question: str,
                 mode: RetrievalMode, *, clarification_for: str | None = None,
                 clock=time.perf_counter) -> ChatExchange | None:
    """Send one question through ConversationPipeline.ask and record the result once.

    Returns None when nothing should be displayed: invalid input (the reason is put in
    ``notice``), an expired session (M6-11), closed services (M7-02), a request that was
    still queued when this conversation was reset (M7-01, refused by the pipeline), or a
    result that finished after a reset or replacement (M6-10, revision check). Notices are
    written only if the revision is unchanged, so a stale error cannot reappear after reset.
    """
    with conversation.lock:
        session_id = conversation.session_id
        revision = conversation.revision
        conversation.notice = None
    started = clock()
    try:
        if clarification_for is None:
            result = pipeline.ask(session_id, question, mode)
        else:
            result = pipeline.ask(session_id, question, mode, clarification_for=clarification_for)
    except UnknownSessionError:
        _replace_expired_session(conversation, memory, revision)
        return None
    except StaleRequestError:
        return None  # reset while queued: the pipeline never ran or committed it
    except ServicesClosedError:
        _set_notice_if_current(conversation, revision, SERVICES_CLOSED_NOTICE)
        return None
    except ValueError as error:
        # Validation messages are fixed application text (empty or oversized question).
        _set_notice_if_current(conversation, revision, str(error))
        return None
    exchange = ChatExchange(question=question, result=result, ui_elapsed_seconds=clock() - started)
    with conversation.lock:
        if conversation.revision != revision or conversation.session_id != session_id:
            return None  # stale: the conversation was reset or replaced while this ran
        conversation.exchanges.append(exchange)
        while len(conversation.exchanges) > MAX_DISPLAYED_EXCHANGES:
            conversation.exchanges.pop(0)
    return exchange
