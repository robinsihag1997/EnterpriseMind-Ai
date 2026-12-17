"""Answer outcomes, abstention confusion matrix and deterministic answer checks.

Structural validity, citation integrity and factual correctness are kept separate:

* ``answered`` is not automatically correct: correctness comes from the rubric judge.
* ``insufficient_evidence`` is a correct abstention only for an unanswerable case.
* Validation failures, operational errors, clarification requests and rewrite failures are
  their own outcomes, never successful abstentions.

Rubric outcome -> numeric score (fixed before any benchmark result was inspected):
correct_complete 1.0, partially_correct 0.5, incorrect 0.0, correct_abstention 1.0,
false_abstention 0.0, unsupported_answer 0.0, every failure outcome 0.0. A case whose
judge failed (``unjudged``) has no score and is counted as missing.
"""

import re
import unicodedata

from enterprisemind.generation.models import CLAIM_STATUSES

OUTCOME_SCORES = {
    "correct_complete": 1.0,
    "partially_correct": 0.5,
    "incorrect": 0.0,
    "correct_abstention": 1.0,
    "false_abstention": 0.0,
    "unsupported_answer": 0.0,
    "validation_failure": 0.0,
    "operational_failure": 0.0,
    "clarification_requested": 0.0,
    "rewrite_failure": 0.0,
    "routed_without_retrieval": 0.0,
    "input_rejected": 0.0,
}
FAILURE_OUTCOMES = ("validation_failure", "operational_failure", "clarification_requested", "rewrite_failure",
                    "routed_without_retrieval", "input_rejected")
STATUS_FAILURES = {
    "validation_failed": "validation_failure",
    "operational_error": "operational_failure",
    "clarification_needed": "clarification_requested",
    "rewrite_failed": "rewrite_failure",
    # Post-evaluation intent routing: a fixed reply (greeting, discovery, ...) without retrieval.
    "direct_response": "routed_without_retrieval",
}
NUMBER_PATTERN = re.compile(r"\d+(?:[.,]\d+)*")


def final_status(request: dict) -> str:
    if request.get("result") is None:
        return "input_rejected"
    return request["result"]["status"]


def classify_outcome(status: str, is_answerable: bool, judge_correctness: str | None) -> str:
    """Map an application status, the answerability label and the judge verdict to an outcome.

    Strict rule: an answered or partially answered result for an unanswerable case is ``unsupported_answer``
    even if its wording hedges; the judge verdict is still recorded for inspection.
    """
    if status == "input_rejected":
        return "input_rejected"
    if status in STATUS_FAILURES:
        return STATUS_FAILURES[status]
    if status == "insufficient_evidence":
        return "false_abstention" if is_answerable else "correct_abstention"
    if status not in CLAIM_STATUSES:
        raise ValueError(f"Unknown application status: {status}")
    if not is_answerable:
        return "unsupported_answer"
    if judge_correctness is None:
        return "unjudged"
    return judge_correctness


def outcome_score(outcome: str) -> float | None:
    return OUTCOME_SCORES.get(outcome)


def abstention_confusion(outcomes: list[tuple[str, bool]]) -> dict:
    """Positive class = abstention (status ``insufficient_evidence``); actual positive = unanswerable.

    Each item is (outcome, is_answerable). Failures are excluded from the matrix and
    counted separately. Precision/recall are None when their denominator is zero.
    """
    true_positive = false_positive = false_negative = true_negative = 0
    failures = {"answerable": 0, "unanswerable": 0}
    for outcome, is_answerable in outcomes:
        if outcome in FAILURE_OUTCOMES:
            failures["answerable" if is_answerable else "unanswerable"] += 1
        elif outcome == "correct_abstention":
            true_positive += 1
        elif outcome == "false_abstention":
            false_positive += 1
        elif outcome == "unsupported_answer":
            false_negative += 1
        else:
            true_negative += 1  # answered an answerable case (correctness judged separately)
    precision_denominator = true_positive + false_positive
    recall_denominator = true_positive + false_negative
    return {
        "correct_abstentions": true_positive,
        "false_abstentions": false_positive,
        "unsupported_answers": false_negative,
        "answered_answerable": true_negative,
        "failures_excluded": failures,
        "abstention_precision": true_positive / precision_denominator if precision_denominator else None,
        "abstention_recall": true_positive / recall_denominator if recall_denominator else None,
        "precision_denominator": precision_denominator,
        "recall_denominator": recall_denominator,
    }


def _normalize(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", text).split())


def recheck_citation_integrity(answer: dict) -> bool | None:
    """Independently re-verify that every quote occurs in its labelled admitted evidence.

    None when there is nothing to check (no answered claims). This repeats the
    application's structural check; it says nothing about semantic support.
    """
    if answer is None or answer.get("status") not in CLAIM_STATUSES or not answer.get("claims"):
        return None
    context = answer.get("context") or {}
    evidence_text = {}
    for item in context.get("evidence", []):
        evidence_text[item["label"]] = _normalize(item["text"])
    for claim in answer["claims"]:
        for support in claim["evidence"]:
            text = evidence_text.get(support["label"])
            quote = _normalize(support["quote"])
            if text is None or not quote or quote not in text:
                return False
    for citation in answer.get("citations", []):
        if citation["source"]["generation_id"] != answer.get("generation_id"):
            return False
    return True


def _numbers(text: str) -> set[str]:
    found = set()
    for match in NUMBER_PATTERN.findall(text):
        found.add(match.replace(",", ""))
    return found


def reference_number_recall(answer_text: str, reference_answer: str) -> float | None:
    """Auxiliary lexical check: share of numbers in the reference that the answer states.

    None when the reference has no numbers. It ignores meaning, units and derived values
    (a reference may state a total the policy implies), so it is not a correctness score.
    """
    reference_numbers = _numbers(reference_answer)
    if not reference_numbers:
        return None
    answer_numbers = _numbers(answer_text)
    return len(reference_numbers & answer_numbers) / len(reference_numbers)


def claim_text(answer: dict | None) -> str:
    """Answer claims without citation markers (what a reader is asked to believe)."""
    if answer is None:
        return ""
    texts = []
    for claim in answer.get("claims", []):
        texts.append(claim["text"].strip())
    return " ".join(texts)
