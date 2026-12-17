"""Single-turn RAG for one standalone question: retrieve -> prepare context -> generate -> verify.

``AnsweringPipeline.answer`` is called by ``ConversationPipeline`` once per search question.
It never sees the conversation: the question it receives is already standalone.
"""

import hashlib
import json
import logging
import time

from enterprisemind.core.config import AnsweringSettings, GenerationSettings
from enterprisemind.embeddings.base import EmbeddingError
from enterprisemind.generation.base import GenerationError, GenerationProvider, service_failure
from enterprisemind.generation.verification.citations import AnswerValidationError
from enterprisemind.generation.verification.drafts import inspect_failed_draft
from enterprisemind.generation.context import (ContextBudgetError, EvidenceProvenanceError,
                                              describe_retrieved_evidence, prepare_context)
from enterprisemind.generation.models import (AnswerResult, GenerationAttempt, GenerationIdentity, GenerationResponse,
                                            PreparedContext, RetrievedEvidence)
from enterprisemind.generation.prompts import answer_schema, build_messages
from enterprisemind.generation.verification.validation import (INSUFFICIENT_MESSAGE, render_answer,
                                                               validate_answer)
from enterprisemind.retrieval.models import RetrievalMode, RetrievalResult
from enterprisemind.retrieval.pipeline import RetrievalPipeline, validate_question
from enterprisemind.retrieval.reranker import RerankerError
from enterprisemind.storage.metadata.sqlite_utils import StorageError
from enterprisemind.pipelines.support.tracing import RequestTrace
from enterprisemind.storage.vector.index_reader import PinnedIndex, open_active_index

logger = logging.getLogger(__name__)


class ServicesClosedError(RuntimeError):
    """The shared model clients were closed; no new request may use them."""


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
        # Set by ApplicationServices.close; checked before any model client is used.
        self.closed = False

    def pin_index(self) -> PinnedIndex:
        """Pin one existing published generation for a complete multi-question request."""
        return open_active_index(self.retrieval.index_settings)

    def answer(self, question: str, mode: RetrievalMode = "reranked", *,
               trace: RequestTrace | None = None, pinned: PinnedIndex | None = None) -> AnswerResult:
        """Answer one standalone question from retrieved evidence only.

        Invalid input raises an error; a model or storage failure returns an answer with an error status.
        ``trace`` (optional) receives the retrieval result and, if enabled, the raw model replies.
        ``pinned`` is set when several questions of one message must use the same index generation.
        """
        question = validate_question(question)
        if mode not in ("baseline", "hybrid", "reranked"):
            raise ValueError(f"Unsupported retrieval mode: {mode}")
        if self.closed:
            raise ServicesClosedError("Application services are closed")
        started = time.perf_counter()

        # 1. Retrieve the best passages (semantic, hybrid or hybrid + reranking).
        try:
            retrieval = self.retrieval.retrieve_documents(question, mode, pinned=pinned)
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

        # 2. Prepare the context: merge duplicate passages, then admit whole passages that fit.
        try:
            context = prepare_context(retrieval, self.generation_settings, self.settings)
        except (ContextBudgetError, EvidenceProvenanceError) as error:
            timings["total"] = time.perf_counter() - started
            return self._context_failure(error, retrieval, timings)
        timings["context"] = time.perf_counter() - tick
        if not context.evidence:
            timings["total"] = time.perf_counter() - started
            return self._result("insufficient_evidence", INSUFFICIENT_MESSAGE, retrieval, timings, context=context,
                                retrieved=describe_retrieved_evidence(retrieval, context, []))

        # 3. Generate a JSON answer and verify every quote (one repair attempt is allowed).
        return self.generate_answer(retrieval, context, timings, started, trace)

    def _context_failure(self, error: Exception, retrieval: RetrievalResult,
                         timings: dict[str, float]) -> AnswerResult:
        """Context preparation failed: a typed operational error, with a retrieval summary when safe."""
        message = f"{type(error).__name__}: {error}"
        if isinstance(error, EvidenceProvenanceError):
            # Invalid provenance cannot be traced safely, so no retrieved summary is attached.
            return self._result("operational_error", "", retrieval, timings, error=message)
        # The budget check can fail before provenance is read, so the summary may still find
        # broken metadata; that must still be reported as an operational error.
        try:
            retrieved = describe_retrieved_evidence(retrieval, None, [])
        except EvidenceProvenanceError as provenance_error:
            return self._result("operational_error", "", retrieval, timings,
                                error=f"{type(provenance_error).__name__}: {provenance_error}; {message}")
        return self._result("operational_error", "", retrieval, timings, error=message, retrieved=retrieved)

    def generate_answer(self, retrieval: RetrievalResult, context: PreparedContext,
                         timings: dict[str, float], started: float, trace: RequestTrace | None) -> AnswerResult:
        """Generate, validate, optionally repair once, then assemble one result.

        Rejected claims never become supported claims. A safe, complete draft may be previewed
        separately as unverified; otherwise the UI offers the original evidence.
        """
        attempts = []
        model_identity = None
        prompt_sha = None
        previous_error = None
        draft = None
        citations = []
        generation_error = None
        failure = None
        last_response = None
        version = self.settings.prompt_version
        for attempt_index in range(self.settings.repair_attempts + 1):
            messages = build_messages(retrieval.question, context.evidence, repair=attempt_index > 0,
                                      version=version, repair_code=previous_error)
            prompt_sha = hashlib.sha256(json.dumps(messages, ensure_ascii=False).encode("utf-8")).hexdigest()
            tick = time.perf_counter()
            try:
                response = self.provider.generate(messages, answer_schema(version))
            except GenerationError as error:
                generation_error = f"{type(error).__name__}: {error}"
                failure = service_failure("answer_generation", error, provider=self.generation_settings.provider,
                                          model=self.generation_settings.name)
                break
            finally:
                timings["generation"] = timings.get("generation", 0.0) + time.perf_counter() - tick
            model_identity = response.identity
            last_response = response
            self._warn_if_underestimated(response, context)
            if trace is not None:
                trace.record_raw_response(response.content)
            tick = time.perf_counter()
            try:
                if response.done_reason != "stop":
                    raise AnswerValidationError("generation_did_not_finish")
                draft, citations = validate_answer(
                    response.content, context, question=retrieval.question, prompt_version=version,
                    consistency_checks=self.settings.consistency_checks)
            except AnswerValidationError as error:
                previous_error = str(error)
                attempts.append(self._attempt(response, previous_error))
            else:
                attempts.append(self._attempt(response))
                break
            finally:
                timings["validation"] = timings.get("validation", 0.0) + time.perf_counter() - tick

        if generation_error is not None:
            status, answer, error = "operational_error", "", generation_error
        elif draft is None:
            status, answer = "validation_failed", "A grounded answer could not be validated."
            error = "Model output failed validation after the permitted attempts"
        else:
            status, answer, error = draft.status, render_answer(draft), None
        preview = None
        if (status == "validation_failed" and last_response is not None
                and last_response.done_reason == "stop" and previous_error == "quotation_not_in_evidence"):
            tick = time.perf_counter()
            preview = inspect_failed_draft(last_response.content, context, question=retrieval.question,
                                           prompt_version=version)
            timings["validation"] = timings.get("validation", 0.0) + time.perf_counter() - tick
        timings["total"] = time.perf_counter() - started
        result = self._result(status, answer, retrieval, timings, context=context, attempts=attempts,
                              model_identity=model_identity, prompt_sha=prompt_sha, error=error,
                              retrieved=describe_retrieved_evidence(retrieval, context, citations))
        result = result.model_copy(update={"unverified_draft": preview})
        if generation_error is not None:
            # A failed call has no response metadata, so its HTTP attempts remain unknown.
            return result.model_copy(update={"generation_call_failed": True, "failure": failure})
        if draft is not None:
            return result.model_copy(update={"claims": draft.claims, "citations": citations,
                                             "unresolved": draft.unresolved,
                                             "unresolved_omitted": draft.unresolved_omitted,
                                             "consistency": draft.consistency,
                                             "rejected_claims": draft.rejected_claims,
                                             "recovered_from_response": None})
        return result

    @staticmethod
    def _warn_if_underestimated(response: GenerationResponse, context: PreparedContext) -> None:
        """The estimate is a byte proxy; a real count above it means the calibration is unsafe."""
        reported = response.usage.get("prompt_eval_count", 0)
        if reported > context.estimated_prompt_tokens:
            logger.warning("Prompt used %d tokens, above the estimate of %d; lower calibrated_letters_per_token",
                           reported, context.estimated_prompt_tokens)

    @staticmethod
    def _attempt(response: GenerationResponse, error: str | None = None) -> GenerationAttempt:
        return GenerationAttempt(usage=response.usage, timings_seconds=response.timings_seconds,
                                 http_attempts=response.http_attempts, done_reason=response.done_reason,
                                 validation_error=error)

    def _result(self, status: str, answer: str, retrieval: RetrievalResult, timings: dict[str, float], *,
                context: PreparedContext | None = None, attempts: list[GenerationAttempt] | None = None,
                model_identity: GenerationIdentity | None = None, prompt_sha: str | None = None,
                error: str | None = None, retrieved: list[RetrievedEvidence] | None = None) -> AnswerResult:
        """Assemble the final AnswerResult, including retrieval, model and timing diagnostics."""
        attempts = attempts if attempts is not None else []
        retrieved = retrieved if retrieved is not None else []
        return AnswerResult(status=status, answer=answer, question=retrieval.question, retrieval_mode=retrieval.mode,
                            effective_retrieval_mode=retrieval.effective_mode or retrieval.mode,
                            retrieval_degradation=retrieval.degradation,
                            generation_id=retrieval.generation_id, generation_model=model_identity, context=context,
                            retrieved=retrieved, prompt_version=self.settings.prompt_version,
                            prompt_sha256=prompt_sha,
                            attempts=attempts,
                            token_usage=_token_totals(attempts), timings_seconds=timings, error=error)
