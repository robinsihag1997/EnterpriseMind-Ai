"""Hand-calculated retrieval, answer, abstention and aggregation metrics."""

import pytest

from enterprisemind.evaluation.metrics.aggregate import distribution, mean_of, nearest_rank_percentile, rate
from enterprisemind.evaluation.metrics.answer_metrics import (abstention_confusion, classify_outcome, outcome_score,
                                                      recheck_citation_integrity, reference_number_recall)
from enterprisemind.evaluation.models import CaseReference, ExpectedEvidence
from enterprisemind.evaluation.metrics.retrieval_metrics import (case_retrieval_metrics, hit_rate_at_k, precision_at_k,
                                                         recall_at_k, reciprocal_rank_at_k, source_coverage)
from enterprisemind.evaluation.metrics.scoring import aggregate_mode, request_tokens, score_case

A = ("leave.pdf", "S1")
B = ("travel.pdf", "S3")
C = ("benefits.pdf", "S2")
X = ("leave.pdf", "S2")  # same document as A, different section: NOT relevant
Y = ("security.pdf", "S1")
RELEVANT = {A, B, C}


def test_hit_rate_hand_calculated() -> None:
    assert hit_rate_at_k([X, Y, B], RELEVANT, 3) == 1.0
    assert hit_rate_at_k([X, Y, B], RELEVANT, 2) == 0.0  # B is at rank 3
    assert hit_rate_at_k([], RELEVANT, 5) == 0.0


def test_mrr_hand_calculated() -> None:
    assert reciprocal_rank_at_k([A, X], RELEVANT, 5) == 1.0
    assert reciprocal_rank_at_k([X, Y, B], RELEVANT, 3) == pytest.approx(1 / 3)
    assert reciprocal_rank_at_k([X, Y, B], RELEVANT, 2) == 0.0


def test_precision_and_recall_hand_calculated() -> None:
    ranked = [A, X, B, A, None]
    # Relevant items in top 5: A, B, A -> 3 / 5. Distinct relevant units: {A, B} -> 2 / 3.
    assert precision_at_k(ranked, RELEVANT, 5) == pytest.approx(0.6)
    assert recall_at_k(ranked, RELEVANT, 5) == pytest.approx(2 / 3)
    # Top 2: A only -> precision 1/2, recall 1/3.
    assert precision_at_k(ranked, RELEVANT, 2) == pytest.approx(0.5)
    assert recall_at_k(ranked, RELEVANT, 2) == pytest.approx(1 / 3)


def test_duplicate_section_chunks_do_not_inflate_recall() -> None:
    ranked = [A, A, A]
    assert recall_at_k(ranked, {A, B}, 3) == pytest.approx(0.5)  # not 1.5
    assert precision_at_k(ranked, {A, B}, 3) == 1.0


def test_short_lists_use_the_fixed_k_denominator() -> None:
    assert precision_at_k([A], RELEVANT, 5) == pytest.approx(0.2)


def test_document_match_without_section_match_is_not_relevant() -> None:
    assert hit_rate_at_k([X], {A}, 1) == 0.0


def test_multi_source_document_coverage() -> None:
    assert source_coverage(["travel.pdf", "travel.pdf"], ["travel.pdf", "reimbursement.docx"]) == 0.5
    assert source_coverage(["travel.pdf", "reimbursement.docx"], ["travel.pdf", "reimbursement.docx"]) == 1.0


def entry(unit: tuple[str, str] | None, chunk_id: str) -> dict:
    source, section = unit if unit else ("unknown.pdf", None)
    return {"chunk_id": chunk_id, "source_filename": source, "section_id": section}


def evidence(source: str, section: str) -> ExpectedEvidence:
    return ExpectedEvidence(source=source, section_id=section, section_heading="Heading", passage="Passage.")


def request_with(final: list[dict], stages: dict, retrieved: list[dict], status: str = "answered",
                 answer: dict | None = None) -> dict:
    answer = answer if answer is not None else {"retrieved": retrieved}
    return {"retrieval": {"final": final, "stages": stages, "passages": {}}, "result": {"status": status,
            "answer": answer}}


def test_case_retrieval_metrics_by_stage_and_coverage() -> None:
    final = [entry(X, "x"), entry(A, "a"), entry(Y, "y")]
    stages = {"semantic": [entry(A, "a"), entry(X, "x")]}
    retrieved = [{"source_filename": "leave.pdf", "section_id": "S2", "context_status": "admitted", "cited": False},
                 {"source_filename": "leave.pdf", "section_id": "S1", "context_status": "admitted", "cited": True},
                 {"source_filename": "security.pdf", "section_id": "S1", "context_status": "omitted", "cited": False}]
    metrics = case_retrieval_metrics(request_with(final, stages, retrieved),
                                     [evidence("leave.pdf", "S1"), evidence("travel.pdf", "S3")],
                                     ["leave.pdf", "travel.pdf"], cutoffs=(5,))
    assert metrics["stages"]["final"]["mrr@5"] == 0.5 and metrics["stages"]["final"]["recall@5"] == 0.5
    assert metrics["stages"]["semantic"]["hit_rate@5"] == 1.0 and "keyword" not in metrics["stages"]
    assert metrics["admitted_coverage"] == 0.5 and metrics["cited_coverage"] == 0.5
    assert metrics["source_coverage"] == 0.5 and metrics["multi_source"] is True


def test_empty_retrieval_scores_zero_for_an_answerable_case() -> None:
    metrics = case_retrieval_metrics(request_with([], {"semantic": []}, []), [evidence("leave.pdf", "S1")],
                                     ["leave.pdf"], cutoffs=(5,))
    assert metrics["stages"]["final"] == {"hit_rate@5": 0.0, "mrr@5": 0.0, "precision@5": 0.0, "recall@5": 0.0}


def test_unanswerable_case_is_not_applicable_for_retrieval() -> None:
    assert case_retrieval_metrics(request_with([entry(A, "a")], {}, []), [], [], cutoffs=(5,)) == {"applicable": False}


def test_request_that_never_retrieved_is_missing_not_zero() -> None:
    metrics = case_retrieval_metrics({"retrieval": None, "result": {"status": "rewrite_failed", "answer": None}},
                                     [evidence("leave.pdf", "S1")], ["leave.pdf"])
    assert metrics == {"applicable": True, "retrieved": False, "stages": {}}


@pytest.mark.parametrize("status, answerable, judge, expected", [
    ("answered", True, "correct_complete", "correct_complete"),
    ("answered", True, "partially_correct", "partially_correct"),
    ("answered", True, None, "unjudged"),
    ("insufficient_evidence", True, None, "false_abstention"),
    ("insufficient_evidence", False, None, "correct_abstention"),
    ("answered", False, "correct_complete", "unsupported_answer"),
    ("operational_error", False, None, "operational_failure"),
    ("validation_failed", True, None, "validation_failure"),
    ("clarification_needed", False, None, "clarification_requested"),
    ("rewrite_failed", True, None, "rewrite_failure"),
])
def test_outcome_classification(status: str, answerable: bool, judge: str | None, expected: str) -> None:
    assert classify_outcome(status, answerable, judge) == expected


def test_operational_failure_is_never_a_correct_abstention() -> None:
    assert classify_outcome("operational_error", False, None) != "correct_abstention"
    assert outcome_score("operational_failure") == 0.0 and outcome_score("correct_abstention") == 1.0


def test_partial_answer_scores_half_and_unjudged_is_missing() -> None:
    assert outcome_score("partially_correct") == 0.5
    assert outcome_score("unjudged") is None


def test_abstention_confusion_matrix_and_zero_denominators() -> None:
    outcomes = [("correct_abstention", False), ("false_abstention", True), ("false_abstention", True),
                ("unsupported_answer", False), ("correct_complete", True), ("operational_failure", False)]
    matrix = abstention_confusion(outcomes)
    assert matrix["abstention_precision"] == pytest.approx(1 / 3)  # 1 TP / (1 TP + 2 FP)
    assert matrix["abstention_recall"] == pytest.approx(1 / 2)  # 1 TP / (1 TP + 1 FN)
    assert matrix["failures_excluded"] == {"answerable": 0, "unanswerable": 1}
    empty = abstention_confusion([("correct_complete", True)])
    assert empty["abstention_precision"] is None and empty["abstention_recall"] is None


def answered_answer(quote: str, evidence_text: str = "Passwords must contain at least 14 characters.") -> dict:
    return {"status": "answered", "generation_id": "g1",
            "claims": [{"text": "Employees accrue 3 days per month.", "evidence": [{"label": "E1", "quote": quote}]}],
            "context": {"evidence": [{"label": "E1", "text": evidence_text}]},
            "citations": [{"source": {"generation_id": "g1"}}]}


def test_citation_integrity_is_structural_not_semantic() -> None:
    # The quote is a real substring, yet the claim is false: integrity passes, correctness must not.
    answer = answered_answer("at least 14 characters")
    assert recheck_citation_integrity(answer) is True
    assert classify_outcome("answered", True, "incorrect") == "incorrect"
    assert recheck_citation_integrity(answered_answer("at least 12 characters")) is False


def test_reference_number_recall_is_lexical() -> None:
    assert reference_number_recall("Accrues 1.5 days.", "1.5 days per month, 18 per year") == 0.5
    assert reference_number_recall("No numbers", "No numbers either") is None


def test_rate_mean_and_percentiles_hand_calculated() -> None:
    assert rate([True, False, None, True]) == {"numerator": 2, "denominator": 3, "missing": 1, "value": 2 / 3}
    assert rate([None])["value"] is None
    assert mean_of([1.0, None, 3.0]) == {"count": 2, "missing": 1, "mean": 2.0}
    values = [float(value) for value in range(1, 21)]
    assert nearest_rank_percentile(values, 95) == 19.0  # rank ceil(0.95 * 20) = 19
    assert nearest_rank_percentile([5.0], 95) == 5.0
    summary = distribution([1.0, 2.0, 3.0, 4.0, None])
    assert summary["median"] == 2.5 and summary["p95"] == 4.0 and summary["missing"] == 1


def test_missing_token_metadata_is_missing_not_zero() -> None:
    request = {"result": {"rewrite": {"performed": True, "usage": {}}, "answer": None}}
    tokens = request_tokens(request)
    assert tokens == {"rewrite_prompt": None, "rewrite_output": None}
    assert distribution([tokens["rewrite_prompt"]]) == {"count": 0, "missing": 1, "mean": None, "median": None,
                                                         "p95": None}
    first_turn = {"result": {"rewrite": {"performed": False, "usage": {}}, "answer": None}}
    assert request_tokens(first_turn) == {}  # not applicable, so not counted as missing


def reference(question_id: str, answerable: bool) -> CaseReference:
    evidence_items = (evidence("leave.pdf", "S1"),) if answerable else ()
    sources = ("leave.pdf",) if answerable else ()
    return CaseReference(question_id=question_id, category="direct" if answerable else "unanswerable",
                         question="Q?", reference_answer="Reference 1.5.", expected_sources=sources,
                         expected_evidence=evidence_items, is_answerable=answerable, expected_behavior="B")


def execution(question_id: str, status: str) -> dict:
    answer = None
    if status in ("answered", "insufficient_evidence"):
        answer = {"status": status, "claims": [], "retrieved": [], "attempts": [], "token_usage": {},
                  "timings_seconds": {"total": 1.0}, "context": {"evidence": []}, "citations": []}
    result = {"status": status, "answer": answer, "rewrite": {"performed": False, "outcome": "not_needed",
              "timings_seconds": {}, "usage": {}, "validation_error": None}, "timings_seconds": {"total": 1.0}}
    return {"question_id": question_id, "mode": "reranked",
            "requests": [{"result": result, "retrieval": None, "elapsed_seconds": 1.0, "lock_wait_seconds": 0.0}]}


def test_aggregation_denominators_and_missing_judge_scores() -> None:
    judged = {"verdict": {"correctness": "correct_complete", "relevance": "relevant", "missing_points": [],
                          "incorrect_points": [], "claim_support": []}, "error": None}
    failed_judge = {"verdict": None, "error": "judge_output_invalid_schema"}
    cases = [
        score_case(execution("NC-Q001", "answered"), reference("NC-Q001", True), judged, None, {}, (5,)),
        score_case(execution("NC-Q005", "answered"), reference("NC-Q005", True), failed_judge, None, {}, (5,)),
        score_case(execution("NC-Q006", "insufficient_evidence"), reference("NC-Q006", True), None, None, {}, (5,)),
        score_case(execution("NC-Q041", "insufficient_evidence"), reference("NC-Q041", False), None, None, {}, (5,)),
        score_case(execution("NC-Q042", "operational_error"), reference("NC-Q042", False), None, None, {}, (5,)),
    ]
    summary = aggregate_mode(cases, (5,))
    assert summary["cases"] == 5
    assert summary["outcomes"] == {"correct_abstention": 1, "correct_complete": 1, "false_abstention": 1,
                                   "operational_failure": 1, "unjudged": 1}
    # Success: Q001 and Q041 succeed; Q005 is unjudged (missing); Q006 and Q042 fail -> 2 / 4.
    assert summary["end_to_end_success"] == {"numerator": 2, "denominator": 4, "missing": 1, "value": 0.5}
    assert summary["false_abstention_rate"] == {"numerator": 1, "denominator": 3, "missing": 0, "value": 1 / 3}
    assert summary["answered_correct_complete"]["denominator"] == 1
    assert summary["answered_correct_complete"]["missing"] == 1
    assert summary["judge"]["failures"] == 1
    assert summary["operational_failure_rate"]["numerator"] == 1
