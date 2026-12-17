"""Execute evaluation cases through the real ConversationPipeline, one fresh session each.

The runner sees only ``CaseInput`` (questions and earlier user turns), never references.
A conversational case replays its earlier *user* turns through the same pipeline, so the
final question is rewritten against the assistant's actual history, not authored answers.
Every case and mode gets a new memory session that is deleted afterwards.
"""

from collections.abc import Callable
from dataclasses import dataclass
import time

from enterprisemind.memory.store import ConversationMemoryStore
from enterprisemind.pipelines.conversation import ConversationPipeline
from enterprisemind.pipelines.support.tracing import RequestTrace
from enterprisemind.retrieval.models import RetrievalMode
from enterprisemind.evaluation.execution.capture import capture_request
from enterprisemind.evaluation.models import CaseInput


class RunIntegrityError(RuntimeError):
    """Corpus, index generation or model identity changed during a run; results are invalid."""


def execution_order(case_ids: list[str], modes: list[RetrievalMode]) -> list[tuple[str, RetrievalMode]]:
    """Case-major order with modes rotated by one per case (a simple balanced order).

    Over len(modes) consecutive cases each mode runs first, second and third equally often,
    which reduces systematic warm-cache advantage for one mode.
    """
    order = []
    for case_index, case_id in enumerate(case_ids):
        shift = case_index % len(modes)
        rotated = modes[shift:] + modes[:shift]
        for mode in rotated:
            order.append((case_id, mode))
    return order


class IntegrityGuard:
    """Compare a cheap state snapshot (corpus hashes, active generation, model digest) to the start."""

    def __init__(self, snapshot: Callable[[], dict]) -> None:
        self._snapshot = snapshot
        self.initial = snapshot()

    def verify(self) -> None:
        current = self._snapshot()
        if current != self.initial:
            changed = []
            for key in sorted(set(current) | set(self.initial)):
                if current.get(key) != self.initial.get(key):
                    changed.append(key)
            raise RunIntegrityError(f"Evaluation state changed during the run: {', '.join(changed)}")


def verify_generation(execution: dict, expected_generation: str) -> None:
    """Every request in a run must have retrieved from the generation pinned at run start."""
    for request in execution["requests"]:
        retrieval = request.get("retrieval")
        if retrieval is not None and retrieval["generation_id"] != expected_generation:
            raise RunIntegrityError("A request used a different index generation than the run start")


# The stored record of one case in one retrieval mode: every request it sent and the total time.
@dataclass(frozen=True)
class CaseExecution:
    question_id: str
    mode: RetrievalMode
    order_index: int
    requests: list[dict]
    wall_seconds: float

    def final_request(self) -> dict:
        return self.requests[-1]

    def to_json(self) -> dict:
        return {"question_id": self.question_id, "mode": self.mode, "order_index": self.order_index,
                "wall_seconds": self.wall_seconds, "requests": self.requests}


# Runs evaluation cases through the real conversation pipeline, one fresh session per case.
class EvaluationRunner:
    def __init__(self, conversation: ConversationPipeline, memory: ConversationMemoryStore, *,
                 capture_raw_responses: bool = False, clock: Callable[[], float] = time.perf_counter) -> None:
        self.conversation = conversation
        self.memory = memory
        self.capture_raw_responses = capture_raw_responses
        self.clock = clock

    def run_case(self, case: CaseInput, mode: RetrievalMode, order_index: int) -> CaseExecution:
        """Fresh session; earlier user turns first, then the evaluated question."""
        session_id = self.memory.create_session()
        started = self.clock()
        questions = list(case.prior_user_turns) + [case.question]
        requests = []
        try:
            for turn_number, question in enumerate(questions, start=1):
                is_final = turn_number == len(questions)
                requests.append(self._ask_once(session_id, question, mode, turn_number, is_final))
        finally:
            self.memory.delete_session(session_id)
        return CaseExecution(question_id=case.question_id, mode=mode, order_index=order_index,
                             requests=requests, wall_seconds=self.clock() - started)

    def _ask_once(self, session_id: str, question: str, mode: RetrievalMode, turn_number: int,
                  is_final: bool) -> dict:
        trace = RequestTrace(capture_raw_responses=self.capture_raw_responses)
        started = self.clock()
        try:
            result = self.conversation.ask(session_id, question, mode, trace=trace)
        except ValueError as error:
            # Invalid input is an application refusal, recorded rather than hidden.
            return {"turn_number": turn_number, "is_final": is_final, "input_rejected": str(error),
                    "result": None, "elapsed_seconds": self.clock() - started}
        return capture_request(turn_number, is_final, result, trace, self.clock() - started)
