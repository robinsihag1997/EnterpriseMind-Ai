"""Per-case scores and per-mode aggregates from executions, judge verdicts and RAGAS scores.

Three evidence families stay separate in every record: deterministic metrics, local rubric
judge estimates and RAGAS estimates. Missing judge/RAGAS values stay missing.

Every evaluator result has an explicit state:

* ``not_applicable``: the evaluator does not apply (no answered claims, not conversational, ...).
* ``scored``: a valid verdict or finite score exists.
* ``evaluator_failed``: the evaluator ran and failed (invalid output, NaN, error).
* ``missing``: the evaluator applies but no record exists (not run yet, or lost).
* ``no_result`` (rewrite judge only): the request produced no pipeline result to judge.
* ``empty_retrieval`` (RAGAS context metrics only): an answerable case reached retrieval but the
  final context was empty. RAGAS cannot score an empty context list, so no sample is exported;
  the case is reported by this state and by the deterministic ``not_retrieved`` count, and it
  scores 0 on deterministic recall/hit rate, so it is never silently dropped.

Failed and missing expected scores stay in the denominators reported for each metric.
"""

from enterprisemind.generation.models import CLAIM_STATUSES
from enterprisemind.evaluation.metrics.aggregate import count_by, distribution, mean_of, planned_rate, rate
from enterprisemind.evaluation.metrics.answer_metrics import (abstention_confusion, claim_text, classify_outcome, final_status, outcome_score,
                             recheck_citation_integrity, reference_number_recall)
from enterprisemind.evaluation.assessment.judge import AnswerJudgement, semantic_citation_correctness
from enterprisemind.evaluation.models import CaseReference
from enterprisemind.evaluation.assessment.ragas_export import ragas_samples
from enterprisemind.evaluation.metrics.retrieval_metrics import case_retrieval_metrics

RAGAS_METRICS = ("faithfulness", "answer_relevancy", "context_precision_with_reference", "context_recall")
CONTEXT_METRICS = ("context_precision_with_reference", "context_recall")
EVALUATION_STATES = ("not_applicable", "scored", "evaluator_failed", "missing", "no_result", "empty_retrieval")

LATENCY_KEYS = ("lock_wait", "rewrite", "retrieval", "retrieval_semantic", "retrieval_keyword", "retrieval_fusion",
                "retrieval_rerank", "context", "generation", "validation", "pipeline_total", "request_elapsed")


def request_latency(request: dict) -> dict[str, float | None]:
    """Actual timings of one request.

    A stage that did not run (no rewrite on a first turn, no keyword stage in baseline) is
    absent, so it is not applicable rather than missing. A stage that ran but reported no
    time is present with None and counts as missing.
    """
    values: dict[str, float | None] = {"lock_wait": request.get("lock_wait_seconds"),
                                       "request_elapsed": request.get("elapsed_seconds")}
    result = request.get("result")
    if result is None:
        return values
    if result["rewrite"]["performed"]:
        values["rewrite"] = result["rewrite"]["timings_seconds"].get("rewrite")
    values["pipeline_total"] = result["timings_seconds"].get("total")
    answer = result.get("answer")
    if answer is None:
        return values
    timings = answer["timings_seconds"]
    for key in ("retrieval", "retrieval_semantic", "retrieval_keyword", "retrieval_fusion", "retrieval_rerank",
                "context", "generation", "validation"):
        if key in timings:
            values[key] = timings[key]
    return values


def request_tokens(request: dict) -> dict[str, int | None]:
    """Reported token counts; a call that ran without reporting usage is None, not 0."""
    tokens: dict[str, int | None] = {}
    result = request.get("result")
    if result is None:
        return tokens
    rewrite = result["rewrite"]
    if rewrite["performed"]:
        tokens["rewrite_prompt"] = rewrite["usage"].get("prompt_eval_count")
        tokens["rewrite_output"] = rewrite["usage"].get("eval_count")
    answer = result.get("answer")
    if answer is not None and answer["attempts"]:
        tokens["answer_prompt"] = answer["token_usage"].get("prompt_eval_count")
        tokens["answer_output"] = answer["token_usage"].get("eval_count")
    return tokens


def _generation_attempts(answer: dict | None) -> dict:
    if answer is None:
        return {"attempts": 0, "repaired": False, "transport_retries": None, "validation_codes": []}
    retries = 0
    codes = []
    for attempt in answer["attempts"]:
        retries += attempt["http_attempts"] - 1
        if attempt["validation_error"]:
            codes.append(attempt["validation_error"])
    return {"attempts": len(answer["attempts"]), "repaired": len(answer["attempts"]) > 1,
            "transport_retries": retries if answer["attempts"] else None, "validation_codes": codes,
            "generation_call_failed": answer.get("generation_call_failed", False)}


def _cited_annotation_precision(answer: dict | None, reference: CaseReference) -> float | None:
    """Share of cited occurrences whose (source, section) is annotated; None if nothing cited."""
    if answer is None or not reference.is_answerable:
        return None
    relevant = set()
    for evidence in reference.expected_evidence:
        relevant.add((evidence.source, evidence.section_id))
    cited = [item for item in answer.get("retrieved", []) if item["cited"]]
    if not cited:
        return None
    matching = 0
    for item in cited:
        if (item["source_filename"], item.get("section_id")) in relevant:
            matching += 1
    return matching / len(cited)


def answer_judge_state(status: str, judgement: dict | None) -> str:
    if status not in CLAIM_STATUSES:
        return "not_applicable"
    if judgement is None:
        return "missing"
    if judgement.get("verdict") is not None:
        return "scored"
    return "evaluator_failed"


def rewrite_judge_state(category: str, result: dict | None, rewrite_judgement: dict | None) -> str:
    if category != "conversational":
        return "not_applicable"
    if result is None:
        return "no_result"
    if rewrite_judgement is None:
        return "missing"
    if rewrite_judgement.get("verdict") is not None:
        return "scored"
    return "evaluator_failed"


def _empty_retrieval(final_request: dict, reference: CaseReference) -> bool:
    retrieval = final_request.get("retrieval")
    return reference.is_answerable and retrieval is not None and not retrieval["final"]


def ragas_states(execution: dict, reference: CaseReference, ragas_scores: dict[str, dict]) -> dict[str, str]:
    """State of each RAGAS metric; expected metrics are those ``ragas_samples`` would export."""
    expected = set()
    for sample in ragas_samples(execution, reference):
        expected.add(sample["metric"])
    states = {}
    for metric in RAGAS_METRICS:
        record = ragas_scores.get(metric)
        if metric in expected:
            if record is None:
                states[metric] = "missing"
            elif record.get("value") is not None and not record.get("error"):
                states[metric] = "scored"
            else:
                states[metric] = "evaluator_failed"
        elif metric in CONTEXT_METRICS and _empty_retrieval(execution["requests"][-1], reference):
            states[metric] = "empty_retrieval"
        else:
            states[metric] = "not_applicable"
    return states


def _ragas_values(states: dict[str, str], ragas_scores: dict[str, dict]) -> dict[str, float | None]:
    """Values of expected metrics only; a failed or missing expected score is None (counted missing)."""
    values = {}
    for metric, state in states.items():
        if state == "scored":
            values[metric] = ragas_scores[metric]["value"]
        elif state in ("evaluator_failed", "missing"):
            values[metric] = None
    return values


def score_case(execution: dict, reference: CaseReference, judgement: dict | None, rewrite_judgement: dict | None,
               ragas_scores: dict[str, dict], cutoffs: tuple[int, ...]) -> dict:
    """Score one executed case. ``ragas_scores`` maps metric -> stored RAGAS record (value, error)."""
    final = execution["requests"][-1]
    status = final_status(final)
    result = final.get("result")
    answer = result.get("answer") if result else None
    verdict = None
    if judgement is not None and judgement.get("verdict") is not None:
        verdict = AnswerJudgement.model_validate(judgement["verdict"])
    outcome = classify_outcome(status, reference.is_answerable, verdict.correctness if verdict else None)
    answered = status in CLAIM_STATUSES
    states = ragas_states(execution, reference, ragas_scores)
    record = {
        "question_id": reference.question_id, "category": reference.category, "mode": execution["mode"],
        "is_answerable": reference.is_answerable, "status": status, "outcome": outcome,
        "outcome_score": outcome_score(outcome), "requests": len(execution["requests"]),
        "deterministic": {
            "retrieval": case_retrieval_metrics(final, reference.expected_evidence, reference.expected_sources, cutoffs),
            "citation_integrity": recheck_citation_integrity(answer) if answered else None,
            "cited_annotation_precision": _cited_annotation_precision(answer, reference) if answered else None,
            "reference_number_recall": reference_number_recall(claim_text(answer), reference.reference_answer)
            if answered and reference.is_answerable else None,
            "generation": _generation_attempts(answer),
        },
        "evaluation_states": {"answer_judge": answer_judge_state(status, judgement),
                              "rewrite_judge": rewrite_judge_state(reference.category, result, rewrite_judgement),
                              "ragas": states},
        "judge": None,
        "ragas": _ragas_values(states, ragas_scores),
        "latency": [request_latency(request) for request in execution["requests"]],
        "tokens": [request_tokens(request) for request in execution["requests"]],
    }
    if judgement is not None:
        record["judge"] = {"error": judgement.get("error")}
        if verdict is not None:
            record["judge"].update({
                "correctness": verdict.correctness, "relevance": verdict.relevance,
                "complete": verdict.correctness == "correct_complete",
                "semantic_citation_correctness": semantic_citation_correctness(verdict),
                "missing_points": verdict.missing_points, "incorrect_points": verdict.incorrect_points})
    if reference.category == "conversational":
        record["rewrite"] = {"outcome": result["rewrite"]["outcome"] if result else None,
                             "effective_question": result.get("effective_question") if result else None,
                             "validation_error": result["rewrite"]["validation_error"] if result else None,
                             "judge": rewrite_judgement}
    return record


def _retrieval_stage_values(cases: list[dict], stage: str, metric: str) -> list[float | None]:
    values = []
    for case in cases:
        retrieval = case["deterministic"]["retrieval"]
        if not retrieval.get("applicable"):
            continue
        values.append(retrieval.get("stages", {}).get(stage, {}).get(metric))
    return values


def _retrieval_summary(cases: list[dict], cutoffs: tuple[int, ...]) -> dict:
    """Average hit rate, MRR, precision and recall at each cutoff for every retrieval stage, plus coverage."""
    summary = {}
    for stage in ("semantic", "keyword", "fused", "reranked", "final"):
        stage_summary = {}
        for k in cutoffs:
            for metric in ("hit_rate", "mrr", "precision", "recall"):
                values = _retrieval_stage_values(cases, stage, f"{metric}@{k}")
                if any(value is not None for value in values):
                    stage_summary[f"{metric}@{k}"] = mean_of(values)
        if stage_summary:
            summary[stage] = stage_summary
    applicable = [case for case in cases if case["deterministic"]["retrieval"].get("applicable")]
    for key in ("final_coverage", "admitted_coverage", "cited_coverage", "source_coverage"):
        summary[key] = mean_of([case["deterministic"]["retrieval"].get(key) for case in applicable])
    multi = [case for case in applicable if case["deterministic"]["retrieval"].get("multi_source")]
    summary["multi_source_coverage"] = mean_of([case["deterministic"]["retrieval"].get("source_coverage")
                                                for case in multi])
    summary["not_retrieved"] = sum(1 for case in applicable if not case["deterministic"]["retrieval"].get("retrieved"))
    summary["not_applicable"] = len(cases) - len(applicable)
    return summary


def _repair_flags(cases: list[dict]) -> list[bool]:
    """Repair use among cases where the model returned at least one response."""
    flags = []
    for case in cases:
        generation = case["deterministic"]["generation"]
        if generation["attempts"] > 0:
            flags.append(generation["repaired"])
    return flags


def _flatten(values_per_case: list[list[dict]], key: str) -> list:
    """Values of ``key`` over all requests where the stage applied (present, possibly None)."""
    flattened = []
    for case_values in values_per_case:
        for request_values in case_values:
            if key in request_values:
                flattened.append(request_values[key])
    return flattened


def _judge_in(cases: list[dict], key: str, accepted: tuple[str, ...]) -> list[bool | None]:
    """Per case: does the judge's ``key`` fall in ``accepted``? None when the judge gave no verdict."""
    values = []
    for case in cases:
        judge = case["judge"]
        if not judge or judge.get(key) is None:
            values.append(None)
        else:
            values.append(judge[key] in accepted)
    return values


def _success_flags(cases: list[dict]) -> list[bool | None]:
    """End-to-end success per case; an unjudged answer is missing, not a failure."""
    flags = []
    for case in cases:
        if case["outcome"] == "unjudged":
            flags.append(None)
        else:
            flags.append(case["outcome"] in ("correct_complete", "correct_abstention"))
    return flags


def _judge_numbers(cases: list[dict], key: str) -> list[float | None]:
    values = []
    for case in cases:
        judge = case["judge"]
        values.append(judge.get(key) if judge else None)
    return values


def _state_counts(states: list[str]) -> dict[str, int]:
    counts = {}
    for state in EVALUATION_STATES:
        counts[state] = 0
    for state in states:
        counts[state] += 1
    return counts


def _ragas_summary(cases: list[dict], not_executed: int) -> dict:
    """Distribution over expected samples; failed/missing expected samples stay as missing.

    Faithfulness and answer relevancy apply only to answered requests, so their denominators
    are conditional on answering and must be read beside the outcome counts.
    """
    summary = {}
    for metric in RAGAS_METRICS:
        states = []
        values = []
        for case in cases:
            state = case["evaluation_states"]["ragas"][metric]
            states.append(state)
            if state in ("scored", "evaluator_failed", "missing"):
                values.append(case["ragas"].get(metric))
        entry = distribution(values)
        entry["states"] = _state_counts(states)
        entry["not_executed_cases"] = not_executed
        summary[metric] = entry
    return summary


def _rewrite_flags(cases: list[dict]) -> dict[str, list[bool | None]]:
    """Per conversational case: each rewrite criterion, None when there is no valid verdict."""
    flags = {"resolved": [], "intent_preserved": [], "no_added_constraint": [], "no_perspective_change": [],
             "full_success": []}
    for case in cases:
        judge = case["rewrite"].get("judge") or {}
        verdict = judge.get("verdict")
        if verdict is None:
            for values in flags.values():
                values.append(None)
            continue
        resolved = verdict["resolution"] == "resolved"
        intent = bool(verdict["intent_preserved"])
        no_constraint = not verdict["added_unrelated_constraint"]
        no_perspective = not verdict["perspective_changed"]
        flags["resolved"].append(resolved)
        flags["intent_preserved"].append(intent)
        flags["no_added_constraint"].append(no_constraint)
        flags["no_perspective_change"].append(no_perspective)
        flags["full_success"].append(resolved and intent and no_constraint and no_perspective)
    return flags


def conversational_summary(cases: list[dict], planned_conversational: int) -> dict:
    """Rewrite criteria reported separately; planned conversational cases stay in every denominator."""
    conversational = [case for case in cases if case["category"] == "conversational"]
    states = [case["evaluation_states"]["rewrite_judge"] for case in conversational]
    state_counts = _state_counts(states)
    flags = _rewrite_flags(conversational)
    summary = {
        "planned": planned_conversational,
        "executed": len(conversational),
        "not_executed": planned_conversational - len(conversational),
        "judge_states": state_counts,
        "with_verdict": state_counts["scored"],
        "missing_verdict": planned_conversational - state_counts["scored"],
        "rewrite_outcomes": count_by([case["rewrite"]["outcome"] or "no_result" for case in conversational]),
        "rewrite_resolved": rate(flags["resolved"]),
        "end_to_end_success": rate([case["outcome"] == "correct_complete" for case in conversational]),
    }
    for name, values in flags.items():
        summary[name] = planned_rate(values, planned_conversational)
    return summary


def aggregate_mode(cases: list[dict], cutoffs: tuple[int, ...], planned: dict[str, str] | None = None) -> dict:
    """Aggregate one retrieval mode; every value carries its denominator and missing count.

    ``planned`` maps every planned case ID of this mode to its category. Planned cases that were
    not executed remain in the planned denominators; without it, the executed cases are
    taken as the plan.
    """
    if planned is None:
        planned = {case["question_id"]: case["category"] for case in cases}
    executed_ids = {case["question_id"] for case in cases}
    unexpected = executed_ids - set(planned)
    if unexpected or len(executed_ids) != len(cases):
        raise ValueError("Scored cases must be unique and belong to the planned cases")
    planned_conversational = sum(1 for category in planned.values() if category == "conversational")
    not_executed = len(planned) - len(cases)
    answerable = [case for case in cases if case["is_answerable"]]
    answered = [case for case in cases if case["status"] in CLAIM_STATUSES]
    answered_answerable = [case for case in answerable if case["status"] in CLAIM_STATUSES]
    outcomes = [case["outcome"] for case in cases]
    outcome_counts = count_by(outcomes)
    success_flags = _success_flags(cases)
    latency_lists = [case["latency"] for case in cases]
    token_lists = [case["tokens"] for case in cases]
    answer_judge_states = _state_counts([case["evaluation_states"]["answer_judge"] for case in cases])
    summary = {
        "cases": len(cases),
        "planned_cases": len(planned),
        "executed_cases": len(cases),
        "not_executed_cases": not_executed,
        "correct_complete": outcome_counts.get("correct_complete", 0),
        "correct_abstention": outcome_counts.get("correct_abstention", 0),
        "unjudged": outcome_counts.get("unjudged", 0),
        "missing_evaluations": outcome_counts.get("unjudged", 0) + not_executed,
        "requests": sum(case["requests"] for case in cases),
        "outcomes": outcome_counts,
        "end_to_end_score": mean_of([case["outcome_score"] for case in cases]),
        "end_to_end_success": rate(success_flags),
        "end_to_end_success_planned": planned_rate(success_flags, len(planned)),
        "answered_correct_complete": rate(_judge_in(answered_answerable, "correctness", ("correct_complete",))),
        "answered_at_least_partial": rate(_judge_in(answered_answerable, "correctness",
                                                    ("correct_complete", "partially_correct"))),
        "false_abstention_rate": rate([case["outcome"] == "false_abstention" for case in answerable]),
        "validation_failure_rate": rate([case["outcome"] == "validation_failure" for case in cases]),
        "operational_failure_rate": rate([case["outcome"] == "operational_failure" for case in cases]),
        "abstention": abstention_confusion([(case["outcome"], case["is_answerable"]) for case in cases]),
        "citation_integrity": rate([case["deterministic"]["citation_integrity"] for case in answered]),
        "cited_annotation_precision": mean_of([case["deterministic"]["cited_annotation_precision"]
                                               for case in answered_answerable]),
        "reference_number_recall": mean_of([case["deterministic"]["reference_number_recall"]
                                            for case in answered_answerable]),
        "repair_rate": rate(_repair_flags(cases)),
        "retrieval": _retrieval_summary(cases, cutoffs),
        "judge": {
            "relevance_relevant": rate(_judge_in(answered, "relevance", ("relevant",))),
            "semantic_citation_correctness": mean_of(_judge_numbers(answered, "semantic_citation_correctness")),
            "failures": answer_judge_states["evaluator_failed"],
            "states": answer_judge_states,
        },
        "ragas": _ragas_summary(cases, not_executed),
        "latency_seconds": {},
        "tokens": {},
        "conversational": {},
    }
    for key in LATENCY_KEYS:
        summary["latency_seconds"][key] = distribution(_flatten(latency_lists, key))
    for key in ("rewrite_prompt", "rewrite_output", "answer_prompt", "answer_output"):
        summary["tokens"][key] = distribution(_flatten(token_lists, key))
    if planned_conversational:
        summary["conversational"] = conversational_summary(cases, planned_conversational)
    return summary
