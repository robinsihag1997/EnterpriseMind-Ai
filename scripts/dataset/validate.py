"""Validate authored corpus files and ground truth without building a RAG index."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
from typing import Any
from enterprisemind.ingestion.extraction import extract_plain_text

from .generate import REPOSITORY_ROOT, write_json
from .policies import COMPANY, EFFECTIVE_DATE, NOTICE, POLICIES, POLICY_BY_FILE, VERSION
from .questions import CATEGORY_COUNTS, DEVELOPMENT_COUNTS, build_cases

EXPECTED_FILENAMES = {
    "employee_handbook.pdf", "leave_policy.pdf", "work_from_home_policy.docx",
    "it_security_policy.pdf", "travel_policy.pdf", "reimbursement_policy.docx",
    "employee_benefits.pdf", "code_of_conduct.docx", "promotion_policy.docx",
    "onboarding_guide.docx", "it_support_guide.txt", "company_faqs.txt",
}


def normalized(text: str) -> str:
    """Normalize only whitespace introduced by document line wrapping."""
    return " ".join(text.split())


def extract_document(path: Path) -> str:
    """Reuse the shared byte extractor while retaining Module 1 text conventions."""
    return extract_plain_text(path.read_bytes(), path.suffix.lower().lstrip("."))


def require(condition: bool, message: str) -> None:
    """Raise a validation error that stays active under optimized Python execution."""
    if not condition:
        raise ValueError(message)


def validate_records(records: Any, texts: dict[str, str]) -> None:
    """Validate schema, supporting evidence and split counts against actual files."""
    require(isinstance(records, list) and len(records) == 50, "Expected exactly 50 evaluation records")
    required_fields = {"question_id", "category", "question", "reference_answer", "expected_sources",
                       "expected_evidence", "conversation_history", "is_answerable", "expected_behavior", "split"}
    identifiers = []
    for record in records:
        require(isinstance(record, dict) and set(record) == required_fields, "Invalid evaluation record fields")
        for name in ("question_id", "category", "question", "reference_answer", "expected_behavior", "split"):
            require(isinstance(record[name], str) and bool(record[name].strip()), f"Invalid field {name}")
        identifier = record["question_id"]
        require(bool(re.fullmatch(r"NC-Q\d{3}", identifier)), "Invalid question ID")
        identifiers.append(identifier)
        require(type(record["is_answerable"]) is bool, f"{identifier}: is_answerable must be boolean")
        require(record["category"] in CATEGORY_COUNTS, f"{identifier}: unknown category")
        require(record["split"] in {"development", "test"}, f"{identifier}: unknown split")
        require(isinstance(record["expected_sources"], list) and isinstance(record["expected_evidence"], list), f"{identifier}: invalid evidence lists")
        sources = record["expected_sources"]
        require(all(isinstance(s, str) and s in texts for s in sources), f"{identifier}: missing source")
        require(len(sources) == len(set(sources)), f"{identifier}: duplicate source")
        evidence_sources = set()
        for evidence in record["expected_evidence"]:
            require(isinstance(evidence, dict) and set(evidence) == {"source", "section_id", "section_heading", "passage"}, f"{identifier}: invalid evidence object")
            filename = evidence["source"]
            require(isinstance(filename, str) and filename in sources, f"{identifier}: evidence has undeclared source")
            section = next((s for s in POLICY_BY_FILE[filename].sections if s.section_id == evidence["section_id"]), None)
            require(section is not None, f"{identifier}: invalid section")
            require(evidence["section_heading"] == section.heading and evidence["passage"] == section.text, f"{identifier}: wrong section passage")
            require(normalized(evidence["passage"]) in normalized(texts[filename]), f"{identifier}: evidence absent from document")
            evidence_sources.add(filename)
        require(evidence_sources == set(sources), f"{identifier}: source/evidence mismatch")
        if record["category"] == "unanswerable":
            require(not record["is_answerable"] and not sources and not record["expected_evidence"], f"{identifier}: unsupported factual evidence")
        else:
            require(record["is_answerable"] and bool(sources), f"{identifier}: missing answer evidence")
        if record["category"] == "multi_document":
            require(len(sources) >= 2, f"{identifier}: multi-document case needs multiple sources")
        history = record["conversation_history"]
        require(isinstance(history, list), f"{identifier}: invalid history")
        for index, turn in enumerate(history):
            require(isinstance(turn, dict) and set(turn) == {"role", "content"}, f"{identifier}: invalid history turn")
            require(turn["role"] == ("user" if index % 2 == 0 else "assistant"), f"{identifier}: unordered conversation")
            require(isinstance(turn["content"], str) and bool(turn["content"].strip()), f"{identifier}: empty history")
        if record["category"] == "conversational":
            require(len(history) >= 2 and len(history) % 2 == 0, f"{identifier}: missing preceding conversation")
    require(len(set(identifiers)) == 50, "Duplicate evaluation question IDs")
    require(Counter(r["category"] for r in records) == Counter(CATEGORY_COUNTS), "Wrong category counts")
    require(Counter(r["category"] for r in records if r["split"] == "development") == Counter(DEVELOPMENT_COUNTS), "Wrong development category counts")
    development = {r["question_id"] for r in records if r["split"] == "development"}
    held_out = {r["question_id"] for r in records if r["split"] == "test"}
    require(len(development) == 30 and len(held_out) == 20 and development.isdisjoint(held_out), "Split overlap or incorrect size")


def validate(data_root: Path) -> dict[str, Any]:
    """Validate all artifact content, references, manifests and split copies."""
    documents = (data_root / "documents").resolve()
    evaluation = (data_root / "evaluation").resolve()
    require(not evaluation.is_relative_to(documents) and not documents.is_relative_to(evaluation), "Evaluation and document folders must be separate")
    actual_files = {p.name for p in documents.iterdir()}
    require(actual_files == EXPECTED_FILENAMES, "Document inventory differs from required 12 files")
    require(len({p.policy_id for p in POLICIES}) == 12, "Duplicate policy IDs")
    texts: dict[str, str] = {}
    inventory = []
    for policy in POLICIES:
        path = documents / policy.filename
        require(not path.is_symlink() and path.resolve().is_relative_to(documents), "Document must be an ordinary corpus file")
        text = extract_document(path)
        require(bool(text.strip()), f"Empty extracted text: {policy.filename}")
        texts[policy.filename] = text
        for expected in (policy.title, COMPANY, NOTICE, policy.policy_id, VERSION, EFFECTIVE_DATE):
            require(normalized(expected) in normalized(text), f"Missing identity: {policy.filename}: {expected}")
        for section in policy.sections:
            require(normalized(f"{section.section_id} {section.heading}") in normalized(text), f"Missing section: {policy.filename}")
            require(normalized(section.text) in normalized(text), f"Policy content drift: {policy.filename} {section.section_id}")
            discovered = set(re.findall(r"[a-z_]+\.(?:pdf|docx|txt)\b", section.text))
            require(discovered == set(section.references), f"Unregistered cross-reference: {policy.filename}")
            for reference in section.references:
                require(reference in EXPECTED_FILENAMES, f"Broken cross-reference: {reference}")
                require(f"{reference} ({POLICY_BY_FILE[reference].policy_id})" in section.text, f"Wrong referenced policy ID: {reference}")
        inventory.append({"filename": policy.filename, "policy_id": policy.policy_id,
                          "bytes": path.stat().st_size, "extracted_characters": len(text),
                          "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    records = json.loads((evaluation / "test_dataset.json").read_text(encoding="utf-8"))
    validate_records(records, texts)
    # Deterministic authoring drift is checked separately from schema/evidence validity.
    require(records == build_cases(), "Generated evaluation differs from versioned authoring definitions")
    for split, relative in (("development", "development_dataset.json"), ("test", "held_out/test_dataset.json")):
        require(json.loads((evaluation / relative).read_text(encoding="utf-8")) == [r for r in records if r["split"] == split], f"Split file mismatch: {split}")
    split_manifest = json.loads((evaluation / "split_manifest.json").read_text(encoding="utf-8"))
    for split in ("development", "test"):
        require(split_manifest[split] == [r["question_id"] for r in records if r["split"] == split], f"Split manifest mismatch: {split}")
    manifest = json.loads((data_root / "manifest.json").read_text(encoding="utf-8"))
    expected_manifest = [{k: v for k, v in item.items() if k != "extracted_characters"} for item in inventory]
    require(manifest["documents"] == expected_manifest, "Document manifest mismatch")
    return {"status": "passed", "documents": inventory, "evaluation_cases": len(records),
            "category_counts": dict(Counter(r["category"] for r in records)),
            "split_counts": dict(Counter(r["split"] for r in records)),
            "semantic_review": "See data/REVIEW.md; structural checks alone do not prove semantic correctness."}


def main() -> None:
    """Run offline validation and optionally save the actual inventory/report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=REPOSITORY_ROOT / "data")
    parser.add_argument("--report", type=Path)
    arguments = parser.parse_args()
    try:
        report = validate(arguments.data_root)
    except (ValueError, OSError, KeyError, TypeError) as error:
        parser.exit(1, f"Dataset validation failed: {error}\n")
    if arguments.report:
        write_json(arguments.report, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
