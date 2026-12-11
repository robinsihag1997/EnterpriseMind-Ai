"""Opt-in request tracing for evaluation and diagnosis (M6-13).

A ``RequestTrace`` is passed explicitly into ``ConversationPipeline.ask`` or
``AnsweringPipeline.answer``. The pipelines fill it with what the request actually used:
the bounded history given to the rewriter, the original ``RetrievalResult`` (every stage,
full passage text, pinned generation) and, only when enabled, raw model responses.

Nothing is re-retrieved to build a trace. Normal requests pass no trace, so the CLI and
Streamlit transcripts never carry these large records. Raw responses are untrusted model
text: they are for local fictional-data diagnosis and are never displayed in the UI.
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
