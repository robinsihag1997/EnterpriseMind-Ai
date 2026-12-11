"""Single-turn RAG: retrieve once, budget, generate, validate and resolve citations."""

import hashlib
import json
import time

from enterprisemind.core.config import AnsweringSettings, GenerationSettings
from enterprisemind.embeddings.base import EmbeddingError
from enterprisemind.generation.base import GenerationError, GenerationProvider
from enterprisemind.generation.citations import AnswerValidationError
from enterprisemind.generation.context import (ContextBudgetError, EvidenceProvenanceError,
                                              describe_retrieved_evidence, prepare_context)
from enterprisemind.generation.models import (AnswerDraft, AnswerResult, GenerationAttempt, GenerationIdentity, GenerationResponse,
                                            PreparedContext, RetrievedEvidence)
from enterprisemind.generation.prompts import build_messages
from enterprisemind.generation.validation import INSUFFICIENT_MESSAGE, render_answer, validate_answer
from enterprisemind.retrieval.models import RetrievalMode, RetrievalResult
from enterprisemind.retrieval.pipeline import RetrievalPipeline, validate_question
from enterprisemind.retrieval.reranker import RerankerError
from enterprisemind.storage.sqlite_utils import StorageError
from .tracing import RequestTrace
from .indexing import PinnedIndex, open_active_index


class ServicesClosedError(RuntimeError):
    """The shared providers were closed; no new request may use them (M7-02)."""


def _token_totals(attempts: list[GenerationAttempt]) -> dict[str, int]:
    totals: dict[str, int] = {}
    for attempt in attempts:
        for key, count in attempt.usage.items():
            totals[key] = totals.get(key, 0) + count
    return totals


class AnsweringPipeline:
    """Own reusable retrieval and generation providers; no conversation state or index writes.

    Sequential use only: the retrieval/provider stack is not verified thread-safe, so an
    application sharing one instance must serialize calls (ConversationPipeline does).
    """

    def __init__(self, retrieval: RetrievalPipeline, provider: GenerationProvider,
                 generation_settings: GenerationSettings, settings: AnsweringSettings) -> None:
        self.retrieval = retrieval
        self.provider = provider
        self.generation_settings = generation_settings
        self.settings = settings
        # Set by ApplicationServices.close; checked before any provider is used (M7-02).
        self.closed = False

    def pin_index(self) -> PinnedIndex:
        """Pin one existing published generation for a complete multi-question request."""
        return open_active_index(self.retrieval.index_settings)

    def answer(self, question: str, mode: RetrievalMode = "reranked", *,
               trace: RequestTrace | None = None, pinned: PinnedIndex | None = None) -> AnswerResult:
        """Invalid input raises ValueError; operational failures return a distinct error status.

        ``trace`` (optional, M6-13) receives this request's own retrieval result and, when
        enabled, raw model responses. Passing it never changes the answer.
        """
        question = validate_question(question)
        if mode not in ("baseline", "hybrid", "reranked"):
            raise ValueError(f"Unsupported retrieval mode: {mode}")
        if self.closed:
            raise ServicesClosedError("Application services are closed")
        started = time.perf_counter()
        try:
            if pinned is None:
                retrieval = self.retrieval.retrieve(question, mode)
            else:
                retrieval = self.retrieval.retrieve(question, mode, pinned=pinned)
        except (StorageError, EmbeddingError, RerankerError, OSError) as error:
            return AnswerResult(status="operational_error", answer="", question=question, retrieval_mode=mode,
                                prompt_version=self.settings.prompt_version,
                                error=f"{type(error).__name__}: {error}",
                                timings_seconds={"total": time.perf_counter() - started})
        if trace is not None:
            trace.retrieval = retrieval
        tick = time.perf_counter()
        timings = {"retrieval": tick - started}
        for stage, seconds in retrieval.timings_seconds.items():
            timings[f"retrieval_{stage}"] = seconds
        try:
            context = prepare_context(retrieval, self.generation_settings, self.settings)
        except ContextBudgetError as error:
            timings["total"] = time.perf_counter() - started
            # The budget check can fail before provenance is read, so the trace may still
            # find malformed metadata; that must stay a typed operational error (M6-12).
            try:
                retrieved = describe_retrieved_evidence(retrieval, None, [])
            except EvidenceProvenanceError as provenance_error:
                return self._result("operational_error", "", retrieval, timings,
                                    error=f"{error}; {type(provenance_error).__name__}: {provenance_error}")
            return self._result("operational_error", "", retrieval, timings, error=str(error), retrieved=retrieved)
        except EvidenceProvenanceError as error:
            # Invalid provenance cannot be traced safely, so no retrieved summary is attached.
            timings["total"] = time.perf_counter() - started
            return self._result("operational_error", "", retrieval, timings,
                                error=f"{type(error).__name__}: {error}")
        timings["context"] = time.perf_counter() - tick
        if not context.evidence:
            timings["total"] = time.perf_counter() - started
            return self._result("insufficient_evidence", INSUFFICIENT_MESSAGE, retrieval, timings, context=context,
                                retrieved=describe_retrieved_evidence(retrieval, context, []))
        return self._generate_validated(retrieval, context, timings, started, trace)

    def _generate_validated(self, retrieval: RetrievalResult, context: PreparedContext,
                            timings: dict[str, float], started: float,
                            trace: RequestTrace | None) -> AnswerResult:
        attempts = []
        prompt_sha = None
        model_identity = None
        for attempt_index in range(self.settings.repair_attempts + 1):
            messages = build_messages(retrieval.question, context.evidence, repair=attempt_index > 0,
                                      version=self.settings.prompt_version)
            prompt_sha = hashlib.sha256(json.dumps(messages, ensure_ascii=False).encode("utf-8")).hexdigest()
            tick = time.perf_counter()
            try:
                response = self.provider.generate(messages, AnswerDraft.model_json_schema())
            except GenerationError as error:
                timings["generation"] = timings.get("generation", 0.0) + time.perf_counter() - tick
                timings["total"] = time.perf_counter() - started
                result = self._result("operational_error", "", retrieval, timings, context=context,
                                      attempts=attempts, model_identity=model_identity, prompt_sha=prompt_sha,
                                      error=f"{type(error).__name__}: {error}",
                                      retrieved=describe_retrieved_evidence(retrieval, context, []))
                # The failed call returned no metadata, so its HTTP attempts are unknown (M7-06).
                return result.model_copy(update={"generation_call_failed": True})
            timings["generation"] = timings.get("generation", 0.0) + time.perf_counter() - tick
            model_identity = response.identity
            if trace is not None:
                trace.record_raw_response(response.content)
            tick = time.perf_counter()
            try:
                if response.done_reason != "stop":
                    raise AnswerValidationError("generation_did_not_finish")
                draft, citations = validate_answer(response.content, context)
            except AnswerValidationError as error:
                attempts.append(self._attempt(response, str(error)))
                timings["validation"] = timings.get("validation", 0.0) + time.perf_counter() - tick
                continue
            attempts.append(self._attempt(response))
            timings["validation"] = timings.get("validation", 0.0) + time.perf_counter() - tick
            timings["total"] = time.perf_counter() - started
            result = self._result(draft.status, render_answer(draft), retrieval, timings, context=context,
                                  attempts=attempts, model_identity=model_identity, prompt_sha=prompt_sha,
                                  retrieved=describe_retrieved_evidence(retrieval, context, citations))
            return result.model_copy(update={"claims": draft.claims, "citations": citations})
        timings["total"] = time.perf_counter() - started
        return self._result("validation_failed", "A grounded answer could not be validated.", retrieval, timings,
                            context=context, attempts=attempts, model_identity=model_identity, prompt_sha=prompt_sha,
                            error="Model output failed validation after the permitted attempts",
                            retrieved=describe_retrieved_evidence(retrieval, context, []))

    @staticmethod
    def _attempt(response: GenerationResponse, error: str | None = None) -> GenerationAttempt:
        return GenerationAttempt(usage=response.usage, timings_seconds=response.timings_seconds,
                                 http_attempts=response.http_attempts, done_reason=response.done_reason,
                                 validation_error=error)

    def _result(self, status: str, answer: str, retrieval: RetrievalResult, timings: dict[str, float], *,
                context: PreparedContext | None = None, attempts: list[GenerationAttempt] | None = None,
                model_identity: GenerationIdentity | None = None, prompt_sha: str | None = None,
                error: str | None = None, retrieved: list[RetrievedEvidence] | None = None) -> AnswerResult:
        attempts = attempts if attempts is not None else []
        retrieved = retrieved if retrieved is not None else []
        return AnswerResult(status=status, answer=answer, question=retrieval.question, retrieval_mode=retrieval.mode,
                            generation_id=retrieval.generation_id, generation_model=model_identity, context=context,
                            retrieved=retrieved, prompt_version=self.settings.prompt_version,
                            prompt_sha256=prompt_sha,
                            attempts=attempts,
                            token_usage=_token_totals(attempts), timings_seconds=timings, error=error)
