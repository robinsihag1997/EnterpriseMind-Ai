"""Evaluation safeguards: local-only endpoints, freeze fingerprint and held-out gate, planned-case
denominators, rewrite metrics and strict JSONL handling. Synthetic inputs only."""

from dataclasses import replace
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path

import pytest

from enterprisemind.evaluation.metrics.aggregate import planned_rate
from enterprisemind.evaluation.execution.endpoints import (NO_PROXY_VALUE, UnsafeEndpointError, installed_model_digest,
                                                 isolate_from_proxies, proxy_free_environment, require_loopback_url,
                                                 require_model_digest)
from enterprisemind.evaluation.datasets.freeze import (HeldOutAuthorization, HeldOutGateError, check_held_out_gate,
                                              freeze_fingerprint_v2, portable)
from enterprisemind.evaluation.models import CaseReference, ExpectedEvidence
from enterprisemind.evaluation.reporting import PartialRecordError, append_jsonl, read_jsonl_strict
from enterprisemind.evaluation.metrics.scoring import aggregate_mode, score_case
from freeze_fixtures import synthetic_runtime, write_freeze

# ----------------------------------------------------------------------------- endpoints


@pytest.mark.parametrize("url", ["http://127.0.0.1:11434", "http://localhost:11434/", "http://[::1]:11434"])
def test_loopback_origins_are_accepted(url: str) -> None:
    assert require_loopback_url(url, "test") == url


@pytest.mark.parametrize("url", [
    "http://127.0.0.1.attacker.test:11434",  # lookalike host
    "http://localhost.attacker:11434",
    "http://127.0.0.1@attacker.test:11434",  # credentials / userinfo trick
    "http://user:pass@127.0.0.1:11434",
    "https://127.0.0.1:11434",               # unexpected scheme
    "http://10.0.0.5:11434",                 # non-loopback
    "http://0.0.0.0:11434",
    "http://127.0.0.1",                       # no explicit port
    "http://127.0.0.1:11434/api",             # path
    "http://127.0.0.1:11434/?x=1",            # query
    "http://127.0.0.1:99999",                 # invalid port
    " http://127.0.0.1:11434",
    "",
])
def test_unsafe_endpoints_are_rejected(url: str) -> None:
    with pytest.raises(UnsafeEndpointError):
        require_loopback_url(url, "test")


def test_proxy_variables_are_removed() -> None:
    environment = {"HTTP_PROXY": "http://proxy:8080", "https_proxy": "http://proxy:8080", "PATH": "x"}
    cleaned = proxy_free_environment(environment)
    assert cleaned == {"PATH": "x", "NO_PROXY": NO_PROXY_VALUE, "no_proxy": NO_PROXY_VALUE}
    assert "HTTP_PROXY" in environment  # the copy does not change the original
    removed = isolate_from_proxies(environment)
    assert sorted(removed) == ["HTTP_PROXY", "https_proxy"] and environment["NO_PROXY"] == NO_PROXY_VALUE


class FakeOpener:
    """Stands in for a urllib opener; records the URL and returns a fixed /api/tags inventory."""

    def __init__(self, models: list[dict]) -> None:
        self.models = models
        self.urls: list[str] = []

    def open(self, url: str, timeout: float):
        self.urls.append(url)
        return io.BytesIO(json.dumps({"models": self.models}).encode())


def test_model_digest_is_verified_through_the_local_inventory() -> None:
    opener = FakeOpener([{"name": "nomic-embed-text:latest", "digest": "a" * 64}])
    assert installed_model_digest("http://127.0.0.1:11434", "nomic-embed-text", opener) == "a" * 64
    assert opener.urls == ["http://127.0.0.1:11434/api/tags"]
    require_model_digest("http://127.0.0.1:11434", "nomic-embed-text", "a" * 64, opener)
    with pytest.raises(UnsafeEndpointError, match="differs"):
        require_model_digest("http://127.0.0.1:11434", "nomic-embed-text", "b" * 64, opener)
    with pytest.raises(UnsafeEndpointError, match="not installed"):
        installed_model_digest("http://127.0.0.1:11434", "other-model", opener)
    with pytest.raises(UnsafeEndpointError):
        installed_model_digest("http://evil.test:11434", "nomic-embed-text", opener)
    assert len(opener.urls) == 4  # four valid lookups; the unsafe URL was refused before any request


# ----------------------------------------------------------------------------- freeze v2 gate

def gate_setup(tmp_path: Path, **freeze_options) -> tuple[HeldOutAuthorization, Path]:
    evaluation = tmp_path / "evaluation"
    evaluation.mkdir()
    (evaluation / "split_manifest.json").write_text(json.dumps({"development": ["NC-Q001"], "test": ["NC-Q002"]}),
                                                    encoding="utf-8")
    manifest = tmp_path / "freeze.json"
    digest = write_freeze(manifest, tmp_path / "repo", evaluation, **freeze_options)
    authorization = HeldOutAuthorization(freeze_manifest=manifest, confirmation=digest,
                                         current_runtime=synthetic_runtime(), repository_root=tmp_path / "repo",
                                         now=datetime(2026, 12, 9, tzinfo=timezone.utc))
    return authorization, evaluation


def test_valid_synthetic_freeze_is_accepted(tmp_path: Path) -> None:
    authorization, evaluation = gate_setup(tmp_path)
    approved = check_held_out_gate(authorization, evaluation)
    assert approved.approved_by == "reviewer" and len(approved.freeze_fingerprint) == 64


@pytest.mark.parametrize("approved_at", ["yesterday", "2026-12-01T10:00:00", "2027-01-01T00:00:00+00:00", None])
def test_invalid_approval_timestamps_are_rejected(tmp_path: Path, approved_at: str | None) -> None:
    authorization, evaluation = gate_setup(tmp_path, approved_at=approved_at)
    with pytest.raises(HeldOutGateError, match="approved_at"):
        check_held_out_gate(authorization, evaluation)


def test_missing_approver_and_invalid_schema_are_rejected(tmp_path: Path) -> None:
    authorization, evaluation = gate_setup(tmp_path, approved_by=None)
    with pytest.raises(HeldOutGateError, match="who approved"):
        check_held_out_gate(authorization, evaluation)
    authorization.freeze_manifest.write_text(json.dumps({"status": "approved"}), encoding="utf-8")
    digest = hashlib.sha256(authorization.freeze_manifest.read_bytes()).hexdigest()
    with pytest.raises(HeldOutGateError, match="schema"):
        check_held_out_gate(replace(authorization, confirmation=digest), evaluation)


@pytest.mark.parametrize("section, path, value", [
    ("assistant", ("dependencies", "requirements_txt_sha256"), "9" * 64),   # dependency fingerprint
    ("assistant", ("code_sha256",), "8" * 64),                               # executable source
    ("evaluator", ("entry_points", "scripts/evaluate.py"), "7" * 64),        # entry point
    ("evaluator", ("ragas", "embedding", "digest"), "6" * 64),               # evaluator configuration
    ("data", ("development_dataset", "file_sha256"), "5" * 64),              # dataset fingerprint
    ("data", ("index", "generation_id"), "g2"),                               # active index
])
def test_runtime_changes_are_rejected(tmp_path: Path, section: str, path: tuple[str, ...], value: str) -> None:
    authorization, evaluation = gate_setup(tmp_path)
    runtime = synthetic_runtime()
    target = runtime[section]
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    with pytest.raises(HeldOutGateError, match=f"{section}.{path[0]}"):
        check_held_out_gate(replace(authorization, current_runtime=runtime), evaluation)


def test_tampered_fields_and_identities_are_rejected(tmp_path: Path) -> None:
    authorization, evaluation = gate_setup(tmp_path, tamper={"code_sha256": "b" * 64})
    with pytest.raises(HeldOutGateError, match="tampered"):
        check_held_out_gate(authorization, evaluation)


def test_selected_manifest_and_split_changes_are_rejected(tmp_path: Path) -> None:
    authorization, evaluation = gate_setup(tmp_path)
    selected = tmp_path / "repo" / "selected" / "manifest.json"
    original = selected.read_bytes()
    selected.write_text('{"run_name": "changed"}', encoding="utf-8")
    with pytest.raises(HeldOutGateError, match="Selected development manifest"):
        check_held_out_gate(authorization, evaluation)
    selected.write_bytes(original)
    (evaluation / "split_manifest.json").write_text(json.dumps({"development": [], "test": ["NC-Q002"]}),
                                                    encoding="utf-8")
    with pytest.raises(HeldOutGateError, match="Split manifest"):
        check_held_out_gate(authorization, evaluation)


def test_manifest_changed_after_confirmation_is_rejected(tmp_path: Path) -> None:
    authorization, evaluation = gate_setup(tmp_path)
    data = json.loads(authorization.freeze_manifest.read_text(encoding="utf-8"))
    data["approved_by"] = "someone else"
    authorization.freeze_manifest.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(HeldOutGateError, match="SHA-256"):
        check_held_out_gate(authorization, evaluation)


def test_fingerprint_is_order_independent_and_paths_are_portable(tmp_path: Path) -> None:
    assert freeze_fingerprint_v2({"b": 1, "a": {"y": 2, "x": 3}}) == freeze_fingerprint_v2({"a": {"x": 3, "y": 2},
                                                                                           "b": 1})
    root = tmp_path / "repo"
    inside = str(root / "data" / "documents")
    converted = portable({"documents": inside, "python": "C:/Python311/python.exe", "name": "qwen2.5:7b"}, root)
    assert converted == {"documents": "repo:data/documents", "python": "external:python.exe", "name": "qwen2.5:7b"}


# ----------------------------------------------------------------------------- denominators

def reference(question_id: str, category: str = "direct", answerable: bool = True) -> CaseReference:
    evidence = (ExpectedEvidence(source="leave.pdf", section_id="S1", section_heading="H", passage="P"),) \
        if answerable else ()
    prior = ("Earlier question?",) if category == "conversational" else ()
    return CaseReference(question_id=question_id, category=category, question="Q?", reference_answer="R.",
                         expected_sources=("leave.pdf",) if answerable else (), expected_evidence=evidence,
                         is_answerable=answerable, expected_behavior="B", prior_user_turns=prior,
                         reference_history_answers=("A.",) if prior else ())


def execution(question_id: str, status: str, *, effective_question: str | None = "Standalone?",
              no_result: bool = False) -> dict:
    answer = None
    if status in ("answered", "insufficient_evidence"):
        claims = [{"text": "Claim.", "evidence": [{"label": "E1", "quote": "P"}]}] if status == "answered" else []
        answer = {"status": status, "claims": claims, "retrieved": [], "attempts": [], "token_usage": {},
                  "timings_seconds": {"total": 1.0}, "context": {"evidence": [{"label": "E1", "text": "P"}]}, "citations": []}
    result = {"status": status, "answer": answer, "effective_question": effective_question,
              "rewrite": {"performed": True, "outcome": "rewritten", "timings_seconds": {}, "usage": {},
                          "validation_error": None}, "timings_seconds": {"total": 1.0}}
    request = {"result": None if no_result else result, "retrieval": None, "elapsed_seconds": 1.0,
               "lock_wait_seconds": 0.0}
    return {"question_id": question_id, "mode": "reranked", "requests": [request]}


CORRECT = {"verdict": {"correctness": "correct_complete", "relevance": "relevant", "missing_points": [],
                       "incorrect_points": [], "claim_support": [{"claim_number": 1, "verdict": "supported"}]},
           "error": None}


def test_planned_rate_hand_calculated() -> None:
    # 2 successes, 1 failure, 1 unscored; 6 planned (2 never executed).
    assert planned_rate([True, True, False, None], 6) == {"numerator": 2, "planned": 6, "scored": 3, "missing": 3,
                                                          "value_planned": 2 / 6, "value_scored": 2 / 3}
    with pytest.raises(ValueError):
        planned_rate([True, True], 1)


def test_unjudged_and_unexecuted_cases_stay_in_the_planned_denominator() -> None:
    cases = [
        score_case(execution("NC-Q001", "answered"), reference("NC-Q001"), CORRECT, None, {}, (5,)),
        score_case(execution("NC-Q002", "answered"), reference("NC-Q002"), None, None, {}, (5,)),  # unjudged
        score_case(execution("NC-Q003", "insufficient_evidence"), reference("NC-Q003", "unanswerable", False),
                   None, None, {}, (5,)),
    ]
    planned = {"NC-Q001": "direct", "NC-Q002": "direct", "NC-Q003": "unanswerable", "NC-Q004": "direct"}
    summary = aggregate_mode(cases, (5,), planned)
    assert summary["planned_cases"] == 4 and summary["executed_cases"] == 3 and summary["not_executed_cases"] == 1
    assert summary["correct_complete"] == 1 and summary["correct_abstention"] == 1 and summary["unjudged"] == 1
    assert summary["missing_evaluations"] == 2  # one unjudged + one never executed
    planned_success = summary["end_to_end_success_planned"]
    assert planned_success["numerator"] == 2 and planned_success["value_planned"] == 0.5     # 2 / 4 planned
    assert planned_success["value_scored"] == 1.0 and planned_success["missing"] == 2        # 2 / 2 scored
    assert summary["end_to_end_success"] == {"numerator": 2, "denominator": 2, "missing": 1, "value": 1.0}
    assert summary["judge"]["states"]["missing"] == 1 and summary["judge"]["states"]["not_applicable"] == 1


def test_missing_and_failed_ragas_scores_stay_in_denominators() -> None:
    scores = {"faithfulness": {"value": 0.5, "error": None},
              "answer_relevancy": {"value": None, "error": "metric_returned_non_finite"}}
    case = score_case(execution("NC-Q001", "answered"), reference("NC-Q001"), CORRECT, None, scores, (5,))
    other = score_case(execution("NC-Q002", "answered"), reference("NC-Q002"), CORRECT, None, {}, (5,))
    assert case["evaluation_states"]["ragas"] == {"faithfulness": "scored", "answer_relevancy": "evaluator_failed",
                                                  "context_precision_with_reference": "not_applicable",
                                                  "context_recall": "not_applicable"}
    summary = aggregate_mode([case, other], (5,))
    faithfulness = summary["ragas"]["faithfulness"]
    assert faithfulness["count"] == 1 and faithfulness["missing"] == 1 and faithfulness["states"]["missing"] == 1
    relevancy = summary["ragas"]["answer_relevancy"]
    assert relevancy["count"] == 0 and relevancy["missing"] == 2 and relevancy["states"]["evaluator_failed"] == 1


def test_empty_retrieval_for_an_answerable_case_has_its_own_state() -> None:
    record = execution("NC-Q001", "insufficient_evidence")
    record["requests"][0]["retrieval"] = {"final": [], "passages": {}, "generation_id": "g1", "stages": {}}
    case = score_case(record, reference("NC-Q001"), None, None, {}, (5,))
    assert case["evaluation_states"]["ragas"]["context_recall"] == "empty_retrieval"
    assert case["evaluation_states"]["ragas"]["faithfulness"] == "not_applicable"


def rewrite_verdict(**updates) -> dict:
    verdict = {"resolution": "resolved", "intent_preserved": True, "added_unrelated_constraint": False,
               "perspective_changed": False}
    verdict.update(updates)
    return {"verdict": verdict, "error": None}


def test_rewrite_metrics_are_reported_separately_with_planned_denominators() -> None:
    conversational = reference
    cases = [
        score_case(execution("NC-Q001", "answered"), conversational("NC-Q001", "conversational"), CORRECT,
                   rewrite_verdict(), {}, (5,)),
        score_case(execution("NC-Q002", "answered"), conversational("NC-Q002", "conversational"), CORRECT,
                   rewrite_verdict(perspective_changed=True), {}, (5,)),
        score_case(execution("NC-Q003", "answered"), conversational("NC-Q003", "conversational"), CORRECT,
                   {"verdict": None, "error": "judge_output_invalid_schema"}, {}, (5,)),
        score_case(execution("NC-Q004", "answered", no_result=True), conversational("NC-Q004", "conversational"),
                   None, None, {}, (5,)),
    ]
    planned = {"NC-Q001": "conversational", "NC-Q002": "conversational", "NC-Q003": "conversational",
               "NC-Q004": "conversational", "NC-Q005": "conversational"}
    summary = aggregate_mode(cases, (5,), planned)["conversational"]
    assert summary["planned"] == 5 and summary["executed"] == 4 and summary["not_executed"] == 1
    assert summary["with_verdict"] == 2 and summary["missing_verdict"] == 3
    assert summary["judge_states"]["evaluator_failed"] == 1 and summary["judge_states"]["no_result"] == 1
    assert summary["resolved"]["numerator"] == 2 and summary["resolved"]["value_planned"] == 2 / 5
    assert summary["no_perspective_change"]["numerator"] == 1
    assert summary["full_success"] == {"numerator": 1, "planned": 5, "scored": 2, "missing": 3,
                                       "value_planned": 1 / 5, "value_scored": 1 / 2}


# ----------------------------------------------------------------------------- strict JSONL

def test_non_finite_and_corrupt_records_are_rejected(tmp_path: Path) -> None:
    path = tmp_path / "scores.jsonl"
    path.write_text('{"value": NaN}\n', encoding="utf-8")
    with pytest.raises(PartialRecordError):
        read_jsonl_strict(path)
    path.write_text('{"a": 1}\n{broken\n{"b": 2}\n', encoding="utf-8")
    with pytest.raises(PartialRecordError, match="line 2"):
        read_jsonl_strict(path, quarantine_trailing_partial=True)  # only a trailing line may be quarantined
    with pytest.raises(ValueError):
        append_jsonl(path, {"value": float("nan")})


def test_trailing_partial_record_is_quarantined_only_when_requested(tmp_path: Path) -> None:
    path = tmp_path / "judgements.jsonl"
    path.write_text('{"a": 1}\n{"b": ', encoding="utf-8")
    with pytest.raises(PartialRecordError):
        read_jsonl_strict(path)
    assert read_jsonl_strict(path, quarantine_trailing_partial=True) == [{"a": 1}]
    assert path.read_text(encoding="utf-8") == '{"a": 1}\n'
    assert (tmp_path / "judgements.jsonl.partial").read_text(encoding="utf-8") == '{"b": \n'


def test_append_restores_a_missing_final_newline(tmp_path: Path) -> None:
    path = tmp_path / "records.jsonl"
    path.write_text('{"a": 1}', encoding="utf-8")
    append_jsonl(path, {"b": 2})
    assert read_jsonl_strict(path) == [{"a": 1}, {"b": 2}]
