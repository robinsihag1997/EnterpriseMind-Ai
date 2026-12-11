"""Generate only synthetic documents, evaluation labels and their manifest."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from .policies import COMPANY, EFFECTIVE_DATE, POLICIES, VERSION
from .questions import build_cases, split_assignment
from .render import write_docx, write_pdf, write_txt

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]


def write_json(path: Path, value: Any) -> None:
    """Write stable readable UTF-8 JSON outside the ingestion document folder."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")


def generate(data_root: Path, *, include_held_out: bool = True) -> None:
    """Render the fixed corpus and category-stratified evaluation artifacts.

    ``include_held_out=False`` is the public mode: it needs no private held-out definitions and
    writes the documents, development records, split manifest and document manifest only.
    """
    documents = data_root / "documents"
    documents.mkdir(parents=True, exist_ok=True)
    writers = {".pdf": write_pdf, ".docx": write_docx, ".txt": write_txt}
    manifest = []
    for policy in POLICIES:
        target = documents / policy.filename
        writers[target.suffix](policy, target)
        manifest.append({"filename": policy.filename, "policy_id": policy.policy_id,
                         "bytes": target.stat().st_size,
                         "sha256": hashlib.sha256(target.read_bytes()).hexdigest()})
    records = build_cases(include_held_out=include_held_out)
    evaluation = data_root / "evaluation"
    if include_held_out:
        write_json(evaluation / "test_dataset.json", records)
        write_json(evaluation / "held_out" / "test_dataset.json", [r for r in records if r["split"] == "test"])
    write_json(evaluation / "development_dataset.json", [r for r in records if r["split"] == "development"])
    splits = split_assignment()
    development_ids = []
    test_ids = []
    for question_id in sorted(splits):
        if splits[question_id] == "development":
            development_ids.append(question_id)
        else:
            test_ids.append(question_id)
    write_json(evaluation / "split_manifest.json", {
        "algorithm": "SHA-256 of nexacore-split-v1:question_id; rank within category",
        "development": development_ids,
        "test": test_ids,
    })
    write_json(data_root / "manifest.json", {"dataset_version": VERSION, "company": COMPANY,
               "effective_date": EFFECTIVE_DATE, "synthetic": True, "documents": manifest})


def main() -> None:
    """CLI with a repository-relative default and an optional reproducibility target."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=REPOSITORY_ROOT / "data")
    parser.add_argument("--development-only", action="store_true",
                        help="Public mode: no private held-out definitions needed; held-out files are not written")
    arguments = parser.parse_args()
    generate(arguments.output_root, include_held_out=not arguments.development_only)
    scope = "30 development" if arguments.development_only else "50"
    print(f"Generated {len(POLICIES)} documents and {scope} evaluation cases in {arguments.output_root}")


if __name__ == "__main__":
    main()
