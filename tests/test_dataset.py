"""Offline corpus integrity, meaningful corruption checks and reproducibility."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import shutil

import pytest

from dataset.generate import generate
from dataset.policies import POLICIES, POLICY_BY_FILE
from dataset.questions import build_cases
from dataset.validate import extract_document, validate, validate_records
import dataset.validate as validation

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def extracted_texts() -> dict[str, str]:
    """Read the real committed corpus, not an in-memory rendering substitute."""
    return {p.filename: extract_document(ROOT / "data/documents" / p.filename) for p in POLICIES}


@pytest.fixture
def corpus_copy(tmp_path: Path) -> Path:
    """Provide an isolated copy so rejection tests never mutate deliverables."""
    destination = tmp_path / "data"
    shutil.copytree(ROOT / "data", destination)
    return destination


def test_real_dataset_validates() -> None:
    report = validate(ROOT / "data")
    assert report["status"] == "passed"
    assert len(report["documents"]) == 12
    assert report["evaluation_cases"] == 50


@pytest.mark.parametrize("filename", [p.filename for p in POLICIES])
def test_documents_have_readable_text_and_synthetic_notice(filename: str, extracted_texts: dict[str, str]) -> None:
    text = extracted_texts[filename]
    assert len(text) > 500
    assert "Synthetic demonstration data" in text
    assert POLICY_BY_FILE[filename].policy_id in text


def test_repeated_generation_is_byte_identical(tmp_path: Path) -> None:
    first, second = tmp_path / "first", tmp_path / "second"
    generate(first)
    generate(second)
    def hashes(folder: Path) -> dict[str, str]:
        return {p.relative_to(folder).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in folder.rglob("*") if p.is_file()}
    assert hashes(first) == hashes(second)
    assert len(hashes(first)) == 17  # 12 documents, four evaluation files, one manifest


@pytest.mark.parametrize("corruption", [
    "duplicate_id", "wrong_category", "missing_source", "invented_passage", "wrong_section",
    "split_drift", "missing_history", "false_unanswerable", "nonboolean_answerability",
    "extra_field", "empty_behavior", "unsupported_source", "single_source_multidocument",
])
def test_evaluation_corruption_is_rejected(corruption: str, extracted_texts: dict[str, str]) -> None:
    records = deepcopy(build_cases())
    if corruption == "duplicate_id":
        records[1]["question_id"] = records[0]["question_id"]
    elif corruption == "wrong_category":
        records[0]["category"] = "semantic"
    elif corruption == "missing_source":
        records[0]["expected_sources"] = ["missing.pdf"]
    elif corruption == "invented_passage":
        records[0]["expected_evidence"][0]["passage"] = "Employees get 120 earned days."
    elif corruption == "wrong_section":
        records[0]["expected_evidence"][0]["section_id"] = "S99"
    elif corruption == "split_drift":
        records[0]["split"] = "test" if records[0]["split"] == "development" else "development"
    elif corruption == "missing_history":
        records[35]["conversation_history"] = []
    elif corruption == "false_unanswerable":
        records[40]["is_answerable"] = True
    elif corruption == "nonboolean_answerability":
        records[0]["is_answerable"] = "true"
    elif corruption == "extra_field":
        records[0]["index_this_answer"] = True
    elif corruption == "empty_behavior":
        records[45]["expected_behavior"] = ""
    elif corruption == "unsupported_source":
        records[0]["expected_sources"].append("company_faqs.txt")
    elif corruption == "single_source_multidocument":
        records[30]["expected_sources"] = ["employee_benefits.pdf"]
        records[30]["expected_evidence"] = records[30]["expected_evidence"][:1]
    with pytest.raises(ValueError):
        validate_records(records, extracted_texts)


@pytest.mark.parametrize("failure", ["missing_file", "extra_evaluation_file", "corrupt_pdf", "corrupt_docx", "changed_text", "split_copy", "manifest"])
def test_artifact_failures_are_rejected(corpus_copy: Path, failure: str) -> None:
    if failure == "missing_file":
        (corpus_copy / "documents/leave_policy.pdf").unlink()
    elif failure == "extra_evaluation_file":
        (corpus_copy / "documents/answers.json").write_text("{}")
    elif failure == "corrupt_pdf":
        (corpus_copy / "documents/leave_policy.pdf").write_bytes(b"not a PDF")
    elif failure == "corrupt_docx":
        (corpus_copy / "documents/promotion_policy.docx").write_bytes(b"not OOXML")
    elif failure == "changed_text":
        file = corpus_copy / "documents/company_faqs.txt"
        file.write_text(file.read_text().replace("18 earned", "120 earned"))
    elif failure == "split_copy":
        file = corpus_copy / "evaluation/development_dataset.json"
        file.write_text("[]")
    elif failure == "manifest":
        file = corpus_copy / "manifest.json"
        manifest = json.loads(file.read_text())
        manifest["documents"][0]["sha256"] = "0" * 64
        file.write_text(json.dumps(manifest))
    with pytest.raises((ValueError, OSError)):
        validate(corpus_copy)


def test_cross_reference_registry_drift_is_rejected(corpus_copy: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    handbook = POLICIES[0]
    sections = list(handbook.sections)
    sections[2] = replace(sections[2], references=("leave_policy.pdf",))
    monkeypatch.setattr(validation, "POLICIES", (replace(handbook, sections=tuple(sections)), *POLICIES[1:]))
    with pytest.raises(ValueError, match="Unregistered cross-reference"):
        validate(corpus_copy)


def test_shared_policy_facts_and_exception_boundaries(extracted_texts: dict[str, str]) -> None:
    """Independent expected facts catch accidental drift across repeated summaries."""
    extracted_texts = {name: " ".join(text.split()) for name, text in extracted_texts.items()}
    for filename in ("employee_handbook.pdf", "leave_policy.pdf", "company_faqs.txt"):
        assert "18 earned leave days" in extracted_texts[filename]
    for filename in ("leave_policy.pdf", "company_faqs.txt"):
        assert "30 June" in extracted_texts[filename]
    for filename in ("work_from_home_policy.docx", "reimbursement_policy.docx", "company_faqs.txt"):
        assert "INR 1,000 per calendar month" in extracted_texts[filename]
    for filename in ("reimbursement_policy.docx", "employee_benefits.pdf", "company_faqs.txt"):
        assert "INR 12,000 per financial year" in extracted_texts[filename]
    assert "exactly INR 25,000 requires only manager approval" in extracted_texts["travel_policy.pdf"]
    assert "more than 2 consecutive working days" in extracted_texts["leave_policy.pdf"]
    assert "including for a probationer" in extracted_texts["work_from_home_policy.docx"]
    assert "including during probation" in extracted_texts["employee_benefits.pdf"]


def test_held_out_copy_has_no_development_ids() -> None:
    evaluation = ROOT / "data/evaluation"
    development = json.loads((evaluation / "development_dataset.json").read_text())
    held_out = json.loads((evaluation / "held_out/test_dataset.json").read_text())
    assert {r["question_id"] for r in development}.isdisjoint(r["question_id"] for r in held_out)
    assert all(r["split"] == "test" for r in held_out)
