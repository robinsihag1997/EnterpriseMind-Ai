"""Aggregate the three predetermined Phase B views from stored scores; no inference.

Run only after all phases of the approved final run have completed. Protected references
stay inside the gated workflow. Only aggregate values are exported to documentation.
"""
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
from scripts.evaluate import build_dependencies
from enterprisemind.evaluation.endpoints import isolate_from_proxies
from enterprisemind.evaluation.freeze import differences, file_sha256, freeze_fingerprint_v2
from enterprisemind.evaluation.manifest import resource_snapshot
from enterprisemind.evaluation.scoring import aggregate_mode
from enterprisemind.evaluation.reporting import read_jsonl_strict
from enterprisemind.evaluation.workflow import RunRequest, scoring_context, score_run

EXCLUSIONS = {
    "primary_20": set(),
    "strict_16": {"NC-Q003", "NC-Q039", "NC-Q046", "NC-Q035"},
    "confirmed_exclusion_17": {"NC-Q003", "NC-Q039", "NC-Q046"},
}

def main():
    isolate_from_proxies(os.environ)
    freeze_path = ROOT / "docs/evaluation/FREEZE_PROPOSAL_v2.json"
    dependencies = build_dependencies(ROOT / "config.yaml")
    request = RunRequest(split="held_out", run_name="final", phase="report",
                         freeze_manifest=freeze_path, confirmation=file_sha256(freeze_path))
    context = scoring_context(request, dependencies)
    assert all(state["status"] == "complete" for state in context.manifest["phases"].values())
    cases, primary, usage = score_run(context, dependencies.retrieval_cutoffs, quarantine=False)
    assert len(cases) == 60
    assert len(read_jsonl_strict(context.run_dir / "judgements.jsonl")) == 60
    expected_samples = 0
    for values in primary.values():
        for metric in values["ragas"].values():
            states = metric["states"]
            assert states["missing"] == 0
            expected_samples += states["scored"] + states["evaluator_failed"]
    assert expected_samples == context.manifest["phases"]["ragas"]["expected"]
    assert len(read_jsonl_strict(context.run_dir / "ragas_scores.jsonl")) == expected_samples
    views = {}
    for name, excluded in EXCLUSIONS.items():
        modes = {}
        for mode in context.manifest["modes"]:
            selected = []
            planned = {}
            for case in cases:
                if case["mode"] == mode and case["question_id"] not in excluded:
                    selected.append(case)
                    planned[case["question_id"]] = case["category"]
            modes[mode] = aggregate_mode(selected, dependencies.retrieval_cutoffs, planned)
            assert len(selected) == int(name.rsplit("_", 1)[-1])
        views[name] = modes
    assert views["primary_20"] == primary
    usage["ragas"].pop("failure_examples", None)
    before = json.loads((ROOT / "tmp/module8_phase_b/preflight.json").read_text(encoding="utf-8"))
    current = json.loads(freeze_path.read_text(encoding="utf-8"))
    with dependencies.open_services() as services:
        runtime = dependencies.runtime_sections(services)
    assert not differences(before["runtime"], runtime), "Final runtime differs"
    assert current["frozen"] == before["manifest"]["frozen"]
    for relative, digest in before["development_artifacts"].items():
        assert file_sha256(ROOT / relative) == digest, "Development artifact changed"
    for line in (ROOT / "tmp/module8_review/baseline_dev_artifact_hashes.txt").read_text(encoding="utf-8-sig").splitlines():
        digest, relative = line.split(" *", 1)
        assert file_sha256(ROOT / relative) == digest, "Historical development artifact changed"
    identity = current["frozen"]["protected_dataset"]
    assert file_sha256(dependencies.evaluation_root / identity["file"]) == identity["file_sha256"]
    ledger = dependencies.output_root / "held_out/execution_ledger.jsonl"
    assert len(ledger.read_text(encoding="utf-8").splitlines()) == 1
    result = {"freeze_fingerprint": freeze_fingerprint_v2(current["frozen"]),
              "approved_manifest_sha256": file_sha256(freeze_path),
              "postprocessor_sha256": file_sha256(Path(__file__)),
              "phases": context.manifest["phases"], "views": views, "evaluator_usage": usage,
              "resources_start": context.manifest.get("resources_start"),
              "resources_post_scoring": resource_snapshot(dependencies.endpoints["judge"]),
              "warm_up": context.manifest.get("warm_up"),
              "integrity": {"runtime_unchanged": True, "frozen_fields_unchanged": True,
                            "protected_bytes_unchanged": True, "exact_execution_matrix": 60,
                            "development_files_unchanged": len(before["development_artifacts"]),
                            "execution_ledger_entries": 1}}
    path = ROOT / "docs/evaluation/FINAL_AGGREGATES.json"
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for name, modes in views.items():
        print(name, {mode: values["end_to_end_success_planned"] for mode, values in modes.items()})
    print("Final integrity verified; aggregate-only export:", path.relative_to(ROOT))

if __name__ == "__main__":
    main()
