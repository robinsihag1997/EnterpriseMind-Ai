"""Optional request tracing, used by evaluation scripts and for debugging.

A ``RequestTrace`` is passed into ``ConversationPipeline.ask`` or ``AnsweringPipeline.answer``.
The pipelines fill it with what the request really used: the history given to the rewriter, the
full retrieval result and, only when enabled, the raw model replies. Nothing is retrieved again
to build it. Normal chat requests pass no trace, and raw replies are never shown in the UI.
"""

from dataclasses import dataclass, field

from enterprisemind.memory.models import ConversationTurn
from enterprisemind.retrieval.models import RetrievalResult


@dataclass
class RequestTrace:
    """Filled in place by the pipelines during exactly one request."""

    capture_raw_responses: bool = False
    history: tuple[ConversationTurn, ...] | None = None
    retrieval: RetrievalResult | None = None
    raw_responses: list[str] = field(default_factory=list)
    lock_wait_seconds: float | None = None

    def record_raw_response(self, content: str) -> None:
        """Keep raw model output only when the caller explicitly asked for it."""
        if self.capture_raw_responses:
            self.raw_responses.append(content)
