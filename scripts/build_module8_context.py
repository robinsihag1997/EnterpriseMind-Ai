"""Build an explicit, dated, source-hashed Module 8 Phase A review snapshot.

Only allowlisted files are included; no directory is copied. Secrets, virtual environments,
held-out records and raw per-case evaluation outputs are excluded. Before the snapshot is
published to ``docs/learning/MODULE8_CODE_CONTEXT.md`` it is checked with the leakage audit
(exact normalized text and distinctive 8-word shingles of protected held-out content). The
audit reads protected records in-process only and never prints them. A clean audit is
evidence, not proof, that nothing was disclosed (paraphrase is not detected).

Usage: .venv\\Scripts\\python.exe -m scripts.build_module8_context
"""

from datetime import datetime, timezone
import hashlib
from pathlib import Path

from scripts.audit_leakage import audit, held_out_cases, normalize, public_shingles_from, public_texts

ROOT = Path(__file__).resolve().parents[1]
CANDIDATE = ROOT / "tmp/module8/MODULE8_CODE_CONTEXT.candidate.md"
OUTPUT = ROOT / "docs/learning/MODULE8_CODE_CONTEXT.md"
ALLOWLIST = (
    "config.yaml", "requirements-eval.txt", ".gitignore",
    "src/enterprisemind/evaluation/__init__.py", "src/enterprisemind/evaluation/models.py",
    "src/enterprisemind/evaluation/dataset.py", "src/enterprisemind/evaluation/retrieval_metrics.py",
    "src/enterprisemind/evaluation/answer_metrics.py", "src/enterprisemind/evaluation/aggregate.py",
    "src/enterprisemind/evaluation/scoring.py", "src/enterprisemind/evaluation/judge.py",
    "src/enterprisemind/evaluation/capture.py", "src/enterprisemind/evaluation/runner.py",
    "src/enterprisemind/evaluation/manifest.py", "src/enterprisemind/evaluation/ragas_export.py",
    "src/enterprisemind/evaluation/reporting.py", "src/enterprisemind/evaluation/endpoints.py",
    "src/enterprisemind/evaluation/freeze.py", "src/enterprisemind/evaluation/workflow.py",
    "src/enterprisemind/pipelines/tracing.py", "src/enterprisemind/generation/prompts.py",
    "src/enterprisemind/generation/context.py",
    "scripts/evaluate.py", "scripts/compare_evaluation.py", "scripts/ragas_score.py",
    "scripts/calibrate_judge.py", "scripts/audit_leakage.py", "scripts/build_module8_context.py",
    "scripts/propose_freeze.py", "scripts/rereport_evaluation.py",
    "tests/test_evaluation_metrics.py", "tests/test_evaluation_dataset.py", "tests/test_evaluation_runner.py",
    "tests/test_evaluation_reporting.py", "tests/test_evaluation_judge.py", "tests/test_compare_evaluation.py",
    "tests/test_prompt_versions.py", "tests/test_module7_corrections.py",
    "tests/test_evaluation_workflow.py", "tests/test_evaluation_corrections.py", "tests/test_dataset_separation.py",
    "tests/freeze_fixtures.py",
    "docs/evaluation/PROTOCOL.md", "docs/evaluation/METRIC_DEFINITIONS.md",
    "docs/evaluation/FAILURE_ANALYSIS.md", "docs/evaluation/EXPERIMENT_LOG.md",
    "docs/evaluation/FINAL_DEVELOPMENT_COMPARISON.md", "docs/evaluation/FREEZE_PROPOSAL_v2.json",
    "docs/evaluation/superseded/FREEZE_PROPOSAL_v1_a86e23b2.json",
    "docs/evaluation/judge_calibration_fixture.json", "docs/evaluation/PHASE_A_REVIEW_CORRECTIONS.md",
    "docs/evaluation/HELD_OUT_EXPOSURE_INCIDENT.md", "docs/evaluation/REVISED_DEVELOPMENT_COMPARISON.md",
    "docs/evaluation/GIT_INVENTORY.md",
)
FORBIDDEN_NAMES = (".env", "credentials", ".venv", "held_out", "test_dataset.json", "executions.jsonl",
                   "judgements.jsonl", "case_scores.jsonl", "scripts/dataset/")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_allowlist() -> None:
    for relative in ALLOWLIST:
        for forbidden in FORBIDDEN_NAMES:
            if forbidden in relative:
                raise ValueError(f"Allowlist entry {relative} is not shareable")
        if not (ROOT / relative).is_file():
            raise FileNotFoundError(f"Allowlisted file is missing: {relative}")


def header() -> list[str]:
    return ["# Module 8 Phase A code review context", "",
            f"Snapshot generated: {datetime.now(timezone.utc).isoformat()}; checkpoint 9 December 2026, "
            "Asia/Calcutta.", "",
            "Module 8 Phase A (evaluation infrastructure, original development benchmark, failure analysis, "
            "bounded development-only optimization, selected-configuration rerun) plus the Phase A review "
            "corrections (M8-11 to M8-18: phased protected workflow, freeze-v2 fingerprint and gate, planned "
            "denominators, rewrite criteria, endpoint safety, completeness states, dataset separation) are "
            "implemented for architectural review. The current freeze manifest is FREEZE_PROPOSAL_v2.json "
            "(status proposed). The protected held-out benchmark has NOT been executed; no held-out question "
            "or reference answer is included. Module 9 has not started.", "",
            "## Scope", "",
            "Explicit allowlist only. Excluded: credentials, .env, virtual environments, held-out records, "
            "raw per-case evaluation outputs (executions, judgements, case scores) and the dataset-authoring "
            "module. Aggregate results are summarised in the included docs/evaluation files. Unchanged earlier "
            "files are in the Module 4-7 contexts.", "",
            "## Tool and model inventory", "",
            "Python 3.11.9 (.venv, requirements.txt unchanged, torch CPU build unchanged); separate .venv-eval "
            "with ragas 0.4.4 (requirements-eval.txt, no torch). Ollama models: qwen2.5:7b (digest "
            "845dbda0ea48ed749caafd9e6037047aa19acfcfd82e704d7ca97d631a0b697e) used for generation, rewriting, "
            "the rubric judge and RAGAS; nomic-embed-text for embeddings and RAGAS answer relevancy; "
            "cross-encoder/ms-marco-MiniLM-L6-v2 revision 233902d25c440f23af6f7d6e94d2946bac0bee0a. "
            "No new model was downloaded. Judge and RAGAS scores are local-LLM estimates, not ground truth.", ""]


def build_content() -> str:
    parts = header()
    parts.extend(["## SHA-256 allowlist", "", "| File | SHA-256 |", "| --- | --- |"])
    for relative in ALLOWLIST:
        parts.append(f"| `{relative}` | `{sha256(ROOT / relative)}` |")
    for relative in ALLOWLIST:
        suffix = Path(relative).suffix.lstrip(".")
        language = "python" if suffix == "py" else suffix
        parts.extend(["", f"## {relative}", "", f"```{language}",
                      (ROOT / relative).read_text(encoding="utf-8").rstrip(), "```"])
    return "\n".join(parts) + "\n"


def leakage_findings(path: Path) -> list[dict]:
    texts = public_texts()
    normalized_texts = [normalize(text) for text in texts]
    return audit([path], held_out_cases(), public_shingles_from(texts), " | ".join(normalized_texts))


def main() -> None:
    check_allowlist()
    CANDIDATE.parent.mkdir(parents=True, exist_ok=True)
    CANDIDATE.write_text(build_content(), encoding="utf-8")
    findings = leakage_findings(CANDIDATE)
    if findings:
        raise ValueError(f"{len(findings)} leakage-audit findings; snapshot left at {CANDIDATE}, not published")
    CANDIDATE.replace(OUTPUT)
    print(f"Wrote {OUTPUT}; {len(ALLOWLIST)} allowlisted files; leakage audit found 0 matches "
          "(exact and 8-word shingle checks; paraphrase is not detectable)")


if __name__ == "__main__":
    main()
