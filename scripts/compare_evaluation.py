"""Compare two completed development evaluation runs (Module 8).

Refuses to compare runs that used a different dataset, corpus, index generation or set of
cases, because their scores would not be comparable. Writes a Markdown comparison with
the aggregate table, the candidate-minus-baseline change, the settings and prompt
differences, and every case whose outcome changed. Never overwrites an existing file.

Example:
  .venv\\Scripts\\python.exe -m scripts.compare_evaluation ^
      --baseline outputs/evaluation/development/original ^
      --candidate outputs/evaluation/development/experiments/e1-prompt-v4 ^
      --output outputs/evaluation/development/comparisons/original_vs_e1.md
"""

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from enterprisemind.evaluation.reporting import (ensure_new_file, read_json, read_jsonl,  # noqa: E402
                                                 render_comparison)

# Manifest fields that must match for a fair comparison.
COMPARABILITY_FIELDS = (("dataset", "file_sha256"), ("dataset", "split_manifest_sha256"),
                        ("corpus", "corpus_sha256"), ("index", "generation_id"))


class IncomparableRunsError(ValueError):
    """The two runs did not evaluate the same thing."""


def check_comparable(baseline: dict, candidate: dict) -> None:
    for section, key in COMPARABILITY_FIELDS:
        if baseline[section][key] != candidate[section][key]:
            raise IncomparableRunsError(f"Runs differ in {section}.{key}; scores are not comparable")
    if baseline["dataset"]["split"] != "development" or candidate["dataset"]["split"] != "development":
        raise IncomparableRunsError("Only development runs may be compared in Phase A")


def flatten(value, prefix: str = "") -> dict[str, object]:
    """Nested dict -> {"a.b.c": leaf} so settings can be diffed line by line."""
    flat = {}
    if isinstance(value, dict):
        for key, item in value.items():
            flat.update(flatten(item, f"{prefix}{key}."))
    else:
        flat[prefix.rstrip(".")] = value
    return flat


def setting_differences(baseline: dict, candidate: dict) -> list[str]:
    lines = []
    for section in ("settings", "prompts", "models"):
        before = flatten(baseline.get(section, {}))
        after = flatten(candidate.get(section, {}))
        for key in sorted(set(before) | set(after)):
            if before.get(key) != after.get(key):
                lines.append(f"- `{section}.{key}`: `{before.get(key)}` -> `{after.get(key)}`")
    return lines


def outcome_changes(baseline_cases: list[dict], candidate_cases: list[dict]) -> list[str]:
    before = {}
    for case in baseline_cases:
        before[(case["question_id"], case["mode"])] = case["outcome"]
    lines = []
    for case in candidate_cases:
        key = (case["question_id"], case["mode"])
        previous = before.get(key)
        if previous is not None and previous != case["outcome"]:
            lines.append(f"- {case['question_id']} {case['mode']}: {previous} -> {case['outcome']}")
    return sorted(lines)


def case_keys(cases: list[dict]) -> set[tuple[str, str]]:
    keys = set()
    for case in cases:
        keys.add((case["question_id"], case["mode"]))
    return keys


def build_comparison(baseline_dir: Path, candidate_dir: Path) -> str:
    baseline_manifest = read_json(baseline_dir / "manifest.json")
    candidate_manifest = read_json(candidate_dir / "manifest.json")
    check_comparable(baseline_manifest, candidate_manifest)
    baseline_cases = read_jsonl(baseline_dir / "case_scores.jsonl")
    candidate_cases = read_jsonl(candidate_dir / "case_scores.jsonl")
    if case_keys(baseline_cases) != case_keys(candidate_cases):
        raise IncomparableRunsError("Runs scored different cases or modes")
    baseline_name = baseline_manifest["run_name"]
    candidate_name = candidate_manifest["run_name"]
    runs = {baseline_name: read_json(baseline_dir / "aggregate.json")["modes"],
            candidate_name: read_json(candidate_dir / "aggregate.json")["modes"]}
    differences = setting_differences(baseline_manifest, candidate_manifest)
    changes = outcome_changes(baseline_cases, candidate_cases)
    parts = [
        f"# Comparison: {baseline_name} -> {candidate_name}\n",
        f"Split: development; {len(baseline_manifest['case_ids'])} cases; index generation "
        f"{baseline_manifest['index']['generation_id']}. Judge and RAGAS values are local "
        "Qwen2.5:7b estimates, not ground truth. With 30 cases one case is 3.3 pp; small "
        "changes are not statistically established.\n",
        "## Configuration and prompt differences\n",
        "\n".join(differences) if differences else "- none",
        "\n## Aggregate metrics\n",
        render_comparison(runs, baseline_name, candidate_name),
        "## Cases whose outcome changed\n",
        "\n".join(changes) if changes else "- none",
        "",
    ]
    return "\n".join(parts)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    text = build_comparison(arguments.baseline, arguments.candidate)
    ensure_new_file(arguments.output)
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
