"""Audit candidate public files for disclosure of protected held-out evaluation content (M7-07).

Checks every file Git would currently offer for staging (tracked plus untracked files that
.gitignore does not exclude), plus any extra paths given. It never prints protected text:
output lists only file paths, held-out case IDs, check names and counts.

Checks per protected held-out case (question, reference answer, expected behaviour):
1. exact normalized containment of the whole text;
2. distinctive 8-word shingles shared with the file. Shingles that also occur in the public
   corpus or the development dataset are ignored, because reference answers legitimately
   reuse policy wording.

Exact and shingle matching can miss paraphrase, translation or summarised disclosure, so a
clean result is evidence, not proof, that nothing leaked.

Usage: .venv\\Scripts\\python.exe -m scripts.audit_leakage [--output report.json] [extra paths...]
"""

import argparse
import json
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from enterprisemind.ingestion.extraction import extract_plain_text  # noqa: E402

PROTECTED_FILES = (ROOT / "data/evaluation/held_out/test_dataset.json", ROOT / "data/evaluation/test_dataset.json")
SHINGLE_SIZE = 8
TEXT_SUFFIXES = {".py", ".md", ".json", ".jsonl", ".txt", ".toml", ".yaml", ".yml", ".ps1", ".csv", ".html", ".cfg"}


def normalize(text: str) -> str:
    lowered = text.lower()
    words = re.findall(r"[a-z0-9]+", lowered)
    return " ".join(words)


def shingles(text: str) -> set[str]:
    words = normalize(text).split()
    found = set()
    for start in range(len(words) - SHINGLE_SIZE + 1):
        found.add(" ".join(words[start:start + SHINGLE_SIZE]))
    return found


def held_out_cases() -> list[dict]:
    """Protected records, read for integrity audit only (see data/evaluation/held_out/AGENTS.md)."""
    records = json.loads(PROTECTED_FILES[0].read_text(encoding="utf-8"))
    cases = []
    for record in records:
        cases.append({"question_id": record["question_id"],
                      "texts": {"question": record["question"], "reference_answer": record["reference_answer"],
                                "expected_behavior": record["expected_behavior"]}})
    return cases


def public_texts() -> list[str]:
    """Wording that is legitimately public: every corpus document and the development dataset."""
    texts = []
    for path in sorted((ROOT / "data/documents").rglob("*")):
        if path.is_file():
            texts.append(extract_plain_text(path.read_bytes(), path.suffix.lstrip(".").lower()))
    for record in json.loads((ROOT / "data/evaluation/development_dataset.json").read_text(encoding="utf-8")):
        texts.extend([record["question"], record["reference_answer"], record["expected_behavior"]])
        for evidence in record["expected_evidence"]:
            texts.append(evidence["passage"])
        for message in record["conversation_history"]:
            texts.append(message["content"])
    return texts


def public_shingles_from(texts: list[str]) -> set[str]:
    found = set()
    for text in texts:
        found |= shingles(text)
    return found


def candidate_files(extra: list[Path]) -> list[Path]:
    listed = subprocess.run(["git", "ls-files", "--cached", "--others", "--exclude-standard"], cwd=ROOT,
                            capture_output=True, text=True, check=True).stdout.splitlines()
    files = []
    for name in listed:
        path = ROOT / name
        if path.suffix.lower() in TEXT_SUFFIXES and path.is_file():
            files.append(path)
    for path in extra:
        for item in ([path] if path.is_file() else path.rglob("*")):
            if item.is_file() and item.suffix.lower() in TEXT_SUFFIXES:
                files.append(item)
    protected = {path.resolve() for path in PROTECTED_FILES}
    return [path for path in files if path.resolve() not in protected]


def audit(files: list[Path], cases: list[dict], public: set[str], public_normalized: str) -> list[dict]:
    """Exact matches of text that is already public (e.g. a shared behaviour sentence) are skipped."""
    protected_shingles = {}
    for case in cases:
        for kind, text in case["texts"].items():
            whole = normalize(text)
            if whole in public_normalized:
                whole = ""
            protected_shingles[(case["question_id"], kind)] = (whole, shingles(text) - public)
    findings = []
    for path in files:
        try:
            content = path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        normalized = normalize(content)
        file_shingles = shingles(content)
        for (question_id, kind), (whole, distinctive) in protected_shingles.items():
            exact = bool(whole) and len(whole.split()) >= 4 and whole in normalized
            shared = len(distinctive & file_shingles)
            if exact or shared:
                findings.append({"file": path.relative_to(ROOT).as_posix(), "question_id": question_id,
                                 "field": kind, "exact_match": exact, "shared_distinctive_shingles": shared})
    return findings


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("extra", nargs="*", type=Path)
    parser.add_argument("--output", type=Path)
    arguments = parser.parse_args()
    files = candidate_files(arguments.extra)
    texts = public_texts()
    normalized_texts = [normalize(text) for text in texts]
    public_normalized = " | ".join(normalized_texts)
    findings = audit(files, held_out_cases(), public_shingles_from(texts), public_normalized)
    files_with_findings = sorted({finding["file"] for finding in findings})
    report = {"files_checked": len(files), "findings": len(findings), "files_with_findings": files_with_findings,
              "details": findings,
              "limitation": "Exact and 8-word shingle checks cannot detect paraphrased or summarised disclosure."}
    if arguments.output:
        arguments.output.parent.mkdir(parents=True, exist_ok=True)
        arguments.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: report[key] for key in ("files_checked", "findings", "files_with_findings")}, indent=2))
    return 1 if findings else 0


if __name__ == "__main__":
    sys.exit(main())
