"""Re-report existing development runs with the corrected metrics, without new inference (review item 10).

Reads the stored executions, judgements and RAGAS scores of each named development run, scores
them with the current scoring code (planned denominators, evaluation states, separate rewrite
criteria) and writes the results to a new review folder. Historical run files are read strictly
and never modified: their SHA-256 digests are checked before and after.

Usage:
  .venv\\Scripts\\python.exe -m scripts.rereport_evaluation --runs original selected
"""

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from enterprisemind.core.config import load_evaluation_settings, load_index_settings  # noqa: E402
from enterprisemind.evaluation.dataset import load_development_dataset  # noqa: E402
from enterprisemind.evaluation.reporting import (append_jsonl, read_json, read_jsonl_strict,  # noqa: E402
                                                 render_comparison, render_run_report, write_json)
from enterprisemind.evaluation.workflow import (ScoringContext, expected_keys, score_run,  # noqa: E402
                                                validate_execution_matrix)

OUTCOME_GROUPS = ("correct_complete", "correct_abstention", "partially_correct", "incorrect", "false_abstention",
                  "unsupported_answer", "validation_failure", "operational_failure", "clarification_requested",
                  "rewrite_failure", "input_rejected", "unjudged")


def file_digests(folder: Path) -> dict[str, str]:
    digests = {}
    for path in sorted(folder.iterdir()):
        if path.is_file():
            digests[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    return digests


def outcome_breakdown(aggregate: dict, answered_requests: int) -> dict:
    """Outcome counts beside the conditional RAGAS faithfulness denominator."""
    breakdown = {}
    for outcome in OUTCOME_GROUPS:
        breakdown[outcome] = aggregate["outcomes"].get(outcome, 0)
    faithfulness = aggregate["ragas"]["faithfulness"]
    breakdown["answered_requests"] = answered_requests
    breakdown["ragas_faithfulness_scored"] = faithfulness["count"]
    breakdown["ragas_faithfulness_missing"] = faithfulness["missing"]
    return breakdown


def rereport_run(name: str, development_root: Path, review_root: Path, evaluation_root: Path,
                 cutoffs: tuple[int, ...]) -> dict:
    source = development_root / name
    before = file_digests(source)
    manifest = read_json(source / "manifest.json")
    dataset = load_development_dataset(evaluation_root)
    if dataset.fingerprint["file_sha256"] != manifest["dataset"]["file_sha256"]:
        raise SystemExit(f"{name}: development dataset changed since execution")
    executions = read_jsonl_strict(source / "executions.jsonl")
    validate_execution_matrix(executions, expected_keys(manifest), require_complete=True)
    context = ScoringContext(run_dir=source, manifest=manifest, executions=executions,
                             references=dataset.references)
    cases, aggregates, usage = score_run(context, cutoffs, quarantine=False)
    if file_digests(source) != before:
        raise SystemExit(f"{name}: historical run files changed during re-reporting")
    target = review_root / name
    for case in cases:
        append_jsonl(target / "case_scores.jsonl", case)
    breakdown = {}
    for mode, aggregate in aggregates.items():
        answered = 0
        for case in cases:
            if case["mode"] == mode and case["status"] == "answered":
                answered += 1
        breakdown[mode] = outcome_breakdown(aggregate, answered)
    write_json(target / "aggregate.json", {"source_run": f"outputs/evaluation/development/{name}",
                                           "source_file_sha256": before, "modes": aggregates,
                                           "outcome_breakdown": breakdown, "evaluator_usage": usage})
    text = render_run_report(f"{name} (re-reported {len(cases)} stored executions, no new inference)",
                             aggregates, manifest)
    text += ("\nThis is a re-report of a legacy run: the judge and RAGAS records are the stored ones; "
             "the evaluator identity was not recorded in the legacy manifest.\n")
    text += "\nOutcome breakdown beside RAGAS faithfulness denominators:\n"
    for mode, mode_breakdown in breakdown.items():
        text += f"- {mode}: {json.dumps(mode_breakdown)}\n"
    (target / "report.md").write_text(text, encoding="utf-8")
    return aggregates


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=ROOT / "config.yaml")
    parser.add_argument("--runs", nargs="+", default=["original", "selected"])
    arguments = parser.parse_args()
    config_path = arguments.config.resolve()
    evaluation = load_evaluation_settings(config_path)
    evaluation_root = load_index_settings(config_path).ingestion.evaluation
    development_root = evaluation.output_dir / "development"
    review_root = development_root / "review"
    cutoffs = tuple(evaluation.retrieval_cutoffs)
    runs = {}
    for name in arguments.runs:
        runs[name] = rereport_run(name, development_root, review_root, evaluation_root, cutoffs)
    if len(arguments.runs) == 2:
        first, second = arguments.runs
        comparison = render_comparison(runs, first, second)
        (review_root / f"comparison_{first}_vs_{second}.md").write_text(comparison, encoding="utf-8")
    for name, aggregates in runs.items():
        for mode, aggregate in aggregates.items():
            success = aggregate["end_to_end_success_planned"]
            faithfulness = aggregate["ragas"]["faithfulness"]
            print(f"{name} {mode}: success {success['numerator']}/{success['planned']} planned; "
                  f"faithfulness n={faithfulness['count']} missing={faithfulness['missing']}; "
                  f"outcomes {json.dumps(aggregate['outcomes'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
