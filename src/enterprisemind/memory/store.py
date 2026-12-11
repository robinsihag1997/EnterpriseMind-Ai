"""Process-local, bounded, session-isolated conversation memory.

Memory is lost when the process restarts. Only completed turns (a validated answer or a
safe insufficient-evidence abstention) are stored. Callers receive immutable snapshots.
"""

from collections import OrderedDict
from dataclasses import dataclass, field
from datetime import datetime, timezone
import logging
import threading
import uuid

from enterprisemind.core.config import MemorySettings
from enterprisemind.embeddings.base import EmbeddingError
from enterprisemind.generation.models import AnswerResult
from .models import ConversationTurn, HistorySnapshot, PendingClarification, QuestionEmbedding, RewriteOutcome
from .semantic import SemanticMemory

logger = logging.getLogger(__name__)

# Stored instead of the abstention so it can never read as a policy fact.
INSUFFICIENT_HISTORY_NOTE = "No answer was given: the retrieved company evidence was insufficient."


class UnknownSessionError(LookupError):
    """The session does not exist (never created, deleted or released)."""


@dataclass
class _SessionState:
    epoch: int = 0
    next_turn_index: int = 1
    turns: list[ConversationTurn] = field(default_factory=list)
    pending: PendingClarification | None = None


def _answer_text_for_memory(answer: AnswerResult) -> str:
    """Claim texts without citation markers, so old markers cannot leak into later queries."""
    if answer.status == "insufficient_evidence":
        return INSUFFICIENT_HISTORY_NOTE
    claim_texts = [claim.text.strip() for claim in answer.claims]
    return " ".join(claim_texts)


class ConversationMemoryStore:
    """Holds several isolated sessions; the least recently used is released beyond ``max_sessions``."""

    def __init__(self, settings: MemorySettings, semantic: SemanticMemory | None = None) -> None:
        self.settings = settings
        self.semantic = semantic
        self._sessions: OrderedDict[str, _SessionState] = OrderedDict()
        # Guards only this store's dictionaries; it does not make pipelines thread-safe.
        self._lock = threading.Lock()

    def create_session(self) -> str:
        """Create an empty session and return its random identifier."""
        session_id = uuid.uuid4().hex
        with self._lock:
            while len(self._sessions) >= self.settings.max_sessions:
                released_id, _ = self._sessions.popitem(last=False)
                logger.info("Released least recently used conversation session %s", released_id[:8])
            self._sessions[session_id] = _SessionState()
        return session_id

    def snapshot(self, session_id: str) -> HistorySnapshot:
        """Immutable copy of the bounded history plus the epoch used to detect a later reset."""
        with self._lock:
            state = self._state(session_id)
            return HistorySnapshot(session_id=session_id, epoch=state.epoch, turns=tuple(state.turns),
                                   pending=state.pending)

    def history(self, session_id: str) -> tuple[ConversationTurn, ...]:
        """Frozen turns in a tuple: callers cannot change stored history."""
        return self.snapshot(session_id).turns

    def reset(self, session_id: str) -> None:
        """Clear only this session; an in-flight turn from before the reset is not committed."""
        with self._lock:
            state = self._state(session_id)
            state.turns = []
            state.pending = None
            state.epoch += 1

    def pending_clarification(self, session_id: str) -> PendingClarification | None:
        """The clarification this session is waiting for, if any."""
        with self._lock:
            return self._state(session_id).pending

    def set_pending(self, snapshot: HistorySnapshot, pending: PendingClarification | None) -> bool:
        """Store or clear the pending clarification; False if the session was reset or released meanwhile."""
        with self._lock:
            state = self._sessions.get(snapshot.session_id)
            if state is None or state.epoch != snapshot.epoch:
                return False
            state.pending = pending
            return True

    def clear_pending(self, session_id: str) -> None:
        """Cancel a pending clarification without touching the stored turns."""
        with self._lock:
            self._state(session_id).pending = None

    def delete_session(self, session_id: str) -> None:
        """Explicitly release a session's state."""
        with self._lock:
            self._state(session_id)
            del self._sessions[session_id]

    def session_count(self) -> int:
        with self._lock:
            return len(self._sessions)

    def commit_turn(self, snapshot: HistorySnapshot, *, original_question: str, standalone_question: str,
                    rewrite_outcome: RewriteOutcome, answer: AnswerResult) -> ConversationTurn | None:
        """Store a completed turn; return None if the session was reset or released meanwhile."""
        if answer.status not in ("answered", "insufficient_evidence"):
            raise ValueError(f"Only completed turns enter memory, not {answer.status}")
        with self._lock:
            state = self._sessions.get(snapshot.session_id)
            if state is None or state.epoch != snapshot.epoch:
                return None
        embedding = None
        if self.semantic is not None:
            try:
                embedding = self.semantic.question_embedding(standalone_question)
            except (EmbeddingError, OSError, ValueError) as error:
                logger.warning("Conversation embedding unavailable: %s", type(error).__name__)
        # Do not hold the memory lock during network work; reset remains responsive.
        with self._lock:
            state = self._sessions.get(snapshot.session_id)
            if state is None or state.epoch != snapshot.epoch:
                return None
            turn = self._make_turn(snapshot.session_id, state.next_turn_index, original_question,
                                   standalone_question, rewrite_outcome, answer, embedding)
            state.next_turn_index += 1
            state.turns.append(turn)
            state.turns = self._trim_to_budget(state.turns)
            self._sessions.move_to_end(snapshot.session_id)
            return turn

    def _state(self, session_id: str) -> _SessionState:
        state = self._sessions.get(session_id)
        if state is None:
            raise UnknownSessionError(f"Unknown conversation session: {session_id}")
        self._sessions.move_to_end(session_id)
        return state

    def _make_turn(self, session_id: str, turn_index: int, original_question: str, standalone_question: str,
                   rewrite_outcome: RewriteOutcome, answer: AnswerResult,
                   embedding: QuestionEmbedding | None = None) -> ConversationTurn:
        turn = ConversationTurn(session_id=session_id, turn_index=turn_index, original_question=original_question,
                                standalone_question=standalone_question, rewrite_outcome=rewrite_outcome,
                                answer_status=answer.status, answer_text=_answer_text_for_memory(answer),
                                retrieval_mode=answer.retrieval_mode, generation_id=answer.generation_id,
                                created_at=datetime.now(timezone.utc).isoformat(), semantic_embedding=embedding)
        if turn.memory_bytes() > self.settings.max_history_bytes:
            # Drop the whole answer rather than cutting it mid-sentence; questions keep the topic.
            turn = turn.model_copy(update={"answer_text": "", "answer_omitted": True})
        return turn

    def _trim_to_budget(self, turns: list[ConversationTurn]) -> list[ConversationTurn]:
        """Drop the oldest complete turns until both the turn and byte budgets hold."""
        kept = list(turns)
        total_bytes = 0
        for turn in kept:
            total_bytes += turn.memory_bytes()
        while kept and (len(kept) > self.settings.max_history_turns
                        or total_bytes > self.settings.max_history_bytes):
            removed = kept.pop(0)
            total_bytes -= removed.memory_bytes()
        return kept
