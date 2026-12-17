"""Evaluation runner: fresh sessions, real conversation sequencing, isolation of references,
evidence capture from the original retrieval and run integrity (offline, scripted models)."""

from pathlib import Path

import pytest

from enterprisemind.evaluation.datasets.manifest import corpus_fingerprint
from enterprisemind.evaluation.models import CaseInput, CaseReference, ExpectedEvidence
from enterprisemind.evaluation.assessment.ragas_export import ragas_samples
from enterprisemind.evaluation.execution.runner import (EvaluationRunner, IntegrityGuard, RunIntegrityError, execution_order,
                                              verify_generation)
from enterprisemind.retrieval.models import RankedChunk, RetrievalResult
from fakes import ROOT, policy_hit
from ui_fakes import PASSWORD_TEXT, answer_json, make_services, rewrite_json

REFERENCE_SECRET = "REFERENCE ANSWER TEXT THAT MUST NEVER REACH THE ASSISTANT"
AUTHORED_HISTORY = "AUTHORED ASSISTANT HISTORY THAT MUST NOT BE REPLAYED"


class StageRetriever:
    """Returns full stage traces; each call creates new objects so capture identity is checkable."""

    def __init__(self, generation_id: str = "generation-1") -> None:
        self.generation_id = generation_id
        self.calls: list[tuple[str, str]] = []
        self.results: list[RetrievalResult] = []

    def retrieve_documents(self, question: str, mode: str, *, pinned=None) -> RetrievalResult:
        self.calls.append((question, mode))
        hit = policy_hit(content_hash="h" * 64)
        other = RankedChunk(chunk_id="occurrence-2", text="Unrelated travel text.",
                            metadata={"source_filename": "travel.pdf", "source_path": "policies/travel.pdf",
                                      "section_id": "S3"}, keyword_score=1.5, keyword_rank=1)
        stages = {"semantic": [hit], "keyword": [other, hit], "fused": [hit, other], "reranked": [hit, other]}
        result = RetrievalResult(question=question, mode=mode, generation_id=self.generation_id,
                                 embedding_fingerprint="fingerprint", hits=[hit, other], stages=stages,
                                 timings_seconds={"total": 0.01, "semantic": 0.005})
        self.results.append(result)
        return result


def single_case(question_id: str = "NC-Q006") -> CaseInput:
    return CaseInput(question_id=question_id, category="direct", question="What is the minimum password length?")


def runner_for(tmp_path: Path, answers: list, rewrites: list | None = None, retriever=None, capture_raw: bool = False):
    services, provider, retriever = make_services(tmp_path, answers=answers, rewrites=rewrites, retriever=retriever)
    return EvaluationRunner(services.conversation, services.memory, capture_raw_responses=capture_raw), services, \
        provider, retriever


def test_each_case_and_mode_uses_a_fresh_session_that_is_released(tmp_path: Path) -> None:
    runner, services, _, retriever = runner_for(tmp_path, [answer_json(), answer_json()])
    first = runner.run_case(single_case(), "baseline", 0)
    second = runner.run_case(single_case(), "hybrid", 1)
    first_session = first.requests[0]["result"]["session_id"]
    second_session = second.requests[0]["result"]["session_id"]
    assert first_session != second_session and services.memory.session_count() == 0
    assert [mode for _, mode in retriever.calls] == ["baseline", "hybrid"]  # mode propagation


def test_conversational_case_replays_user_turns_through_the_real_pipeline(tmp_path: Path) -> None:
    case = CaseInput(question_id="NC-Q036", category="conversational", question="What about the length rule?",
                     prior_user_turns=("Is MFA mandatory?",))
    rewrites = [rewrite_json(question="What is the minimum password length rule?")]
    runner, _, provider, retriever = runner_for(tmp_path, [answer_json(), answer_json()], rewrites=rewrites)
    execution = runner.run_case(case, "reranked", 0)
    assert [request["turn_number"] for request in execution.requests] == [1, 2]
    assert execution.requests[0]["is_final"] is False and execution.requests[1]["is_final"] is True
    assert retriever.calls[0][0] == "Is MFA mandatory?"
    assert retriever.calls[1][0] == "What is the minimum password length rule?"
    history = execution.requests[1]["history_supplied"]
    assert history[0]["original_question"] == "Is MFA mandatory?"
    assert history[0]["answer_text"] == "Passwords need at least 14 characters."  # the system's own answer
    # Every turn runs each routing stage once.
    assert len(provider.calls_for("IntentDraft")) == 2 and len(provider.calls_for("UnderstandingDraft")) == 2


def test_reference_answers_and_authored_history_never_reach_model_prompts(tmp_path: Path) -> None:
    case = CaseInput(question_id="NC-Q040", category="conversational", question="Is that the rule for my laptop?",
                     prior_user_turns=("What is the minimum password length?",))
    reference = CaseReference(question_id="NC-Q040", category="conversational", question=case.question,
                              prior_user_turns=case.prior_user_turns, reference_answer=REFERENCE_SECRET,
                              expected_sources=("security.pdf",),
                              expected_evidence=(ExpectedEvidence(source="security.pdf", section_id="S1",
                                                                  section_heading="H", passage="P"),),
                              is_answerable=True, expected_behavior="B",
                              reference_history_answers=(AUTHORED_HISTORY,))
    rewrites = [rewrite_json(question="Is the minimum password length rule the rule for my laptop?")]
    runner, _, provider, _ = runner_for(tmp_path, [answer_json(), answer_json()], rewrites=rewrites)
    runner.run_case(case, "reranked", 0)
    for _, messages in provider.calls:
        for message in messages:
            assert REFERENCE_SECRET not in message["content"]
            assert AUTHORED_HISTORY not in message["content"]
    assert reference.reference_answer == REFERENCE_SECRET  # available to scoring only


def test_trace_captures_the_original_retrieval_without_retrieving_again(tmp_path: Path) -> None:
    runner, _, _, retriever = runner_for(tmp_path, [answer_json()], retriever=StageRetriever(), capture_raw=True)
    execution = runner.run_case(single_case(), "reranked", 0)
    request = execution.requests[0]
    assert len(retriever.calls) == 1  # one retrieval for one request, none for the trace
    captured = request["retrieval"]
    original = retriever.results[0]
    assert captured["generation_id"] == original.generation_id
    assert [entry["chunk_id"] for entry in captured["stages"]["keyword"]] == ["occurrence-2", "occurrence-1"]
    assert captured["final"][0]["content_hash"] == "h" * 64
    assert captured["passages"]["occurrence-1"]["text"] == PASSWORD_TEXT
    assert request["raw_responses"] == [answer_json()]
    assert request["result"]["answer"]["citations"][0]["source"]["generation_id"] == "generation-1"


def test_raw_responses_are_not_kept_unless_requested(tmp_path: Path) -> None:
    runner, _, _, _ = runner_for(tmp_path, [answer_json()], retriever=StageRetriever())
    assert runner.run_case(single_case(), "reranked", 0).requests[0]["raw_responses"] is None


def test_ragas_export_uses_admitted_and_final_contexts(tmp_path: Path) -> None:
    runner, _, _, _ = runner_for(tmp_path, [answer_json()], retriever=StageRetriever())
    execution = runner.run_case(single_case(), "reranked", 0).to_json()
    reference = CaseReference(question_id="NC-Q006", category="direct", question=single_case().question,
                              reference_answer="Fourteen characters.", expected_sources=("security.pdf",),
                              expected_evidence=(ExpectedEvidence(source="security.pdf", section_id="S1",
                                                                  section_heading="H", passage="P"),),
                              is_answerable=True, expected_behavior="B")
    samples = {sample["metric"]: sample for sample in ragas_samples(execution, reference)}
    assert set(samples) == {"faithfulness", "answer_relevancy", "context_precision_with_reference", "context_recall"}
    assert samples["faithfulness"]["retrieved_contexts"] == [PASSWORD_TEXT, "Unrelated travel text."]
    assert samples["context_recall"]["retrieved_contexts"] == [PASSWORD_TEXT, "Unrelated travel text."]
    assert "[E1]" not in samples["faithfulness"]["response"]


def test_invalid_input_is_recorded_not_hidden(tmp_path: Path) -> None:
    runner, _, provider, _ = runner_for(tmp_path, [])
    execution = runner.run_case(CaseInput(question_id="NC-Q001", category="direct", question="   "), "reranked", 0)
    assert execution.requests[0]["result"] is None and "input_rejected" in execution.requests[0]
    assert provider.calls == []


def test_balanced_execution_order_rotates_modes() -> None:
    order = execution_order(["Q1", "Q2", "Q3"], ["baseline", "hybrid", "reranked"])
    assert order[:3] == [("Q1", "baseline"), ("Q1", "hybrid"), ("Q1", "reranked")]
    assert order[3:6] == [("Q2", "hybrid"), ("Q2", "reranked"), ("Q2", "baseline")]
    firsts = [order[index][1] for index in (0, 3, 6)]
    assert sorted(firsts) == ["baseline", "hybrid", "reranked"]


def test_generation_change_within_a_run_is_rejected() -> None:
    execution = {"requests": [{"retrieval": {"generation_id": "generation-1"}},
                              {"retrieval": {"generation_id": "generation-2"}}]}
    with pytest.raises(RunIntegrityError):
        verify_generation(execution, "generation-1")
    verify_generation({"requests": [{"retrieval": None}]}, "generation-1")


def test_integrity_guard_detects_state_changes() -> None:
    state = {"corpus": "a", "active_generation": "g1", "generation_model_digest": "d"}
    guard = IntegrityGuard(lambda: dict(state))
    guard.verify()
    state["active_generation"] = "g2"
    with pytest.raises(RunIntegrityError, match="active_generation"):
        guard.verify()


def test_running_cases_does_not_touch_the_canonical_corpus(tmp_path: Path) -> None:
    before = corpus_fingerprint(ROOT / "data/documents")
    runner, _, _, _ = runner_for(tmp_path, [answer_json()], retriever=StageRetriever())
    runner.run_case(single_case(), "reranked", 0)
    assert corpus_fingerprint(ROOT / "data/documents") == before
