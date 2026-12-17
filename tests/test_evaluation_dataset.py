"""Dataset schema, split enforcement, fingerprints and the held-out gate.

Held-out behaviour is tested only with synthetic fictional fixtures in a temporary folder;
the protected held-out file is never opened by these tests.
"""

from dataclasses import replace
import hashlib
import json
from pathlib import Path

import pytest

from enterprisemind.evaluation.datasets.dataset import (DatasetError, load_development_dataset, load_held_out_dataset)
from enterprisemind.evaluation.datasets.freeze import HeldOutAuthorization, HeldOutGateError, check_held_out_gate
from enterprisemind.evaluation.models import CaseInput
from freeze_fixtures import synthetic_runtime, write_freeze

ROOT = Path(__file__).resolve().parents[1]


def record(question_id: str, split: str = "development", **updates) -> dict:
    base = {"category": "direct", "question": f"Synthetic question {question_id}?",
            "reference_answer": "Synthetic reference.", "expected_sources": ["policy.pdf"],
            "expected_evidence": [{"source": "policy.pdf", "section_id": "S1", "section_heading": "Heading",
                                   "passage": "Synthetic passage."}],
            "conversation_history": [], "is_answerable": True, "expected_behavior": "Answer from evidence.",
            "question_id": question_id, "split": split}
    base.update(updates)
    return base


def write_dataset(root: Path, development: list[dict], development_ids: list[str], test_ids: list[str],
                  held_out: list[dict] | None = None) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "development_dataset.json").write_text(json.dumps(development), encoding="utf-8")
    (root / "split_manifest.json").write_text(json.dumps({"algorithm": "synthetic", "development": development_ids,
                                                          "test": test_ids}), encoding="utf-8")
    if held_out is not None:
        (root / "held_out").mkdir()
        (root / "held_out/test_dataset.json").write_text(json.dumps(held_out), encoding="utf-8")
    return root


def test_real_development_dataset_validates_and_is_fingerprinted() -> None:
    bundle = load_development_dataset(ROOT / "data/evaluation")
    assert bundle.split == "development" and len(bundle.inputs) == 30 and len(bundle.references) == 30
    expected_sha = hashlib.sha256((ROOT / "data/evaluation/development_dataset.json").read_bytes()).hexdigest()
    assert bundle.fingerprint["file_sha256"] == expected_sha and bundle.fingerprint["case_count"] == 30


def test_fingerprint_is_stable_and_changes_with_content(tmp_path: Path) -> None:
    root = write_dataset(tmp_path / "a", [record("NC-Q001")], ["NC-Q001"], ["NC-Q002"])
    first = load_development_dataset(root).fingerprint
    assert load_development_dataset(root).fingerprint == first
    changed = write_dataset(tmp_path / "b", [record("NC-Q001", question="Different synthetic question?")],
                            ["NC-Q001"], ["NC-Q002"])
    assert load_development_dataset(changed).fingerprint["file_sha256"] != first["file_sha256"]


def test_case_input_carries_no_reference_fields() -> None:
    bundle = load_development_dataset(ROOT / "data/evaluation")
    assert set(CaseInput.model_fields) == {"question_id", "category", "question", "prior_user_turns"}
    conversational = [case for case in bundle.inputs if case.category == "conversational"]
    for case in conversational:
        reference = bundle.references[case.question_id]
        assert len(case.prior_user_turns) == 1 and reference.reference_history_answers
        for assistant_text in reference.reference_history_answers:
            assert assistant_text not in case.model_dump_json()


@pytest.mark.parametrize("bad_record, message", [
    (record("NC-Q001", unexpected="field"), "invalid"),
    (record("NC-Q001", category="unknown"), "invalid"),
    (record("NC-Q001", expected_sources=["other.pdf"]), "invalid"),
    (record("NC-Q001", is_answerable=False), "invalid"),
    (record("NC-Q001", category="conversational"), "invalid"),
])
def test_schema_violations_are_rejected(tmp_path: Path, bad_record: dict, message: str) -> None:
    root = write_dataset(tmp_path, [bad_record], ["NC-Q001"], [])
    with pytest.raises(DatasetError, match=message):
        load_development_dataset(root)


def test_duplicate_case_ids_are_rejected(tmp_path: Path) -> None:
    root = write_dataset(tmp_path, [record("NC-Q001"), record("NC-Q001")], ["NC-Q001"], [])
    with pytest.raises(DatasetError, match="Duplicate case ID"):
        load_development_dataset(root)


def test_held_out_ids_cannot_enter_development(tmp_path: Path) -> None:
    root = write_dataset(tmp_path, [record("NC-Q001"), record("NC-Q002")], ["NC-Q001"], ["NC-Q002"])
    with pytest.raises(DatasetError, match="held-out split"):
        load_development_dataset(root)


def test_development_records_must_match_the_manifest(tmp_path: Path) -> None:
    root = write_dataset(tmp_path, [record("NC-Q001")], ["NC-Q001", "NC-Q003"], [])
    with pytest.raises(DatasetError, match="do not match"):
        load_development_dataset(root)
    wrong_split = write_dataset(tmp_path / "x", [record("NC-Q001", split="test")], ["NC-Q001"], [])
    with pytest.raises(DatasetError, match="not marked as a development"):
        load_development_dataset(wrong_split)


def authorization(tmp_path: Path, root: Path, *, confirm_ok: bool = True, **freeze_options) -> HeldOutAuthorization:
    manifest = tmp_path / "freeze.json"
    digest = write_freeze(manifest, tmp_path / "repo", root, **freeze_options)
    return HeldOutAuthorization(freeze_manifest=manifest, confirmation=digest if confirm_ok else "0" * 64,
                                current_runtime=synthetic_runtime(), repository_root=tmp_path / "repo")


def test_held_out_gate_refuses_without_authorization(tmp_path: Path) -> None:
    with pytest.raises(HeldOutGateError):
        check_held_out_gate(None, tmp_path)


@pytest.mark.parametrize("status, approved_by, confirm_ok, tamper, reason", [
    ("proposed", "reviewer", True, None, "not approved"),
    ("approved", "", True, None, "who approved"),
    ("approved", "reviewer", False, None, "SHA-256"),
    ("approved", "reviewer", True, {"code_sha256": "b" * 64}, "tampered"),
])
def test_held_out_gate_rejects_invalid_freezes(tmp_path: Path, status: str, approved_by: str, confirm_ok: bool,
                                               tamper: dict | None, reason: str) -> None:
    root = write_dataset(tmp_path / "data", [record("NC-Q001")], ["NC-Q001"], ["NC-Q002"])
    request = authorization(tmp_path, root, confirm_ok=confirm_ok, status=status, approved_by=approved_by,
                            tamper=tamper)
    with pytest.raises(HeldOutGateError, match=reason):
        check_held_out_gate(request, root)


def test_held_out_gate_rejects_a_changed_runtime(tmp_path: Path) -> None:
    root = write_dataset(tmp_path / "data", [record("NC-Q001")], ["NC-Q001"], ["NC-Q002"])
    request = authorization(tmp_path, root)
    changed = synthetic_runtime()
    changed["assistant"]["settings"]["retrieval"]["final_context_chunks"] = 8
    with pytest.raises(HeldOutGateError, match="differs"):
        check_held_out_gate(replace(request, current_runtime=changed), root)


def test_gate_runs_before_the_held_out_file_is_read(tmp_path: Path) -> None:
    root = write_dataset(tmp_path / "data", [record("NC-Q001")], ["NC-Q001"], ["NC-Q002"])
    (root / "held_out").mkdir()
    (root / "held_out/test_dataset.json").write_text("not json: must never be parsed", encoding="utf-8")
    with pytest.raises(HeldOutGateError):
        load_held_out_dataset(root, None)


def test_synthetic_held_out_loads_only_with_a_matching_approved_freeze(tmp_path: Path) -> None:
    root = write_dataset(tmp_path / "data", [record("NC-Q001")], ["NC-Q001"], ["NC-Q002"],
                         held_out=[record("NC-Q002", split="test")])
    bundle = load_held_out_dataset(root, authorization(tmp_path, root))
    assert bundle.split == "held_out" and [case.question_id for case in bundle.inputs] == ["NC-Q002"]


def test_synthetic_held_out_rejects_development_records(tmp_path: Path) -> None:
    root = write_dataset(tmp_path / "data", [record("NC-Q001")], ["NC-Q001"], ["NC-Q002"],
                         held_out=[record("NC-Q001", split="test")])
    with pytest.raises(DatasetError):
        load_held_out_dataset(root, authorization(tmp_path, root))


def test_changed_protected_bytes_are_rejected_before_parsing(tmp_path: Path) -> None:
    root = write_dataset(tmp_path / "data", [record("NC-Q001")], ["NC-Q001"], ["NC-Q002"],
                         held_out=[record("NC-Q002", split="test")])
    request = authorization(tmp_path, root)
    (root / "held_out/test_dataset.json").write_text("changed after approval: not parsed", encoding="utf-8")
    with pytest.raises(HeldOutGateError, match="not parsed"):
        load_held_out_dataset(root, request)
