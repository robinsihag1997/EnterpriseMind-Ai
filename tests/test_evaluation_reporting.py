"""Run outputs: overwrite protection, manifest/freeze reproducibility and report rendering."""

from pathlib import Path

import pytest

from enterprisemind.evaluation.datasets.manifest import SOURCE_ROOT, canonical_sha256, code_fingerprints, freeze_fingerprint
from enterprisemind.evaluation.reporting import (RunExistsError, append_jsonl, read_jsonl, render_comparison,
                                                 render_run_report, write_json)


def test_completed_outputs_are_never_overwritten(tmp_path: Path) -> None:
    path = tmp_path / "run" / "manifest.json"
    write_json(path, {"status": "executed"})
    with pytest.raises(RunExistsError):
        write_json(path, {"status": "replaced"})
    assert '"executed"' in path.read_text(encoding="utf-8")


def test_jsonl_round_trip(tmp_path: Path) -> None:
    path = tmp_path / "records.jsonl"
    append_jsonl(path, {"a": 1})
    append_jsonl(path, {"b": "é"})
    assert read_jsonl(path) == [{"a": 1}, {"b": "é"}]
    assert read_jsonl(tmp_path / "absent.jsonl") == []


def manifest(**updates) -> dict:
    value = {"code": {"assistant_code_sha256": "c1", "evaluation_code_sha256": "e1"},
             "prompts": {"generation": {"version": "grounded-single-turn-v3", "sha256": "p1"}},
             "settings": {"retrieval": {"final_context_chunks": 5}}, "models": {"generation": {"digest": "d"}},
             "index": {"generation_id": "g1"}, "corpus": {"corpus_sha256": "k"}, "created_at": "time one"}
    value.update(updates)
    return value


def test_freeze_fingerprint_is_reproducible_and_sensitive_to_frozen_parts() -> None:
    base = freeze_fingerprint(manifest())
    assert freeze_fingerprint(manifest(created_at="another time")) == base  # timestamps are not frozen
    assert freeze_fingerprint(manifest(settings={"retrieval": {"final_context_chunks": 6}})) != base
    assert freeze_fingerprint(manifest(index={"generation_id": "g2"})) != base
    assert canonical_sha256({"b": 1, "a": 2}) == canonical_sha256({"a": 2, "b": 1})


def test_code_fingerprints_are_deterministic() -> None:
    first = code_fingerprints()
    assert first == code_fingerprints()
    assert first["assistant_code_sha256"] != first["evaluation_code_sha256"]


def test_manifest_source_root_still_includes_runtime_after_folder_move() -> None:
    assert (SOURCE_ROOT / "memory/router.py").is_file()
    assert (SOURCE_ROOT / "evaluation/workflow.py").is_file()


def aggregate(success: tuple[int, int], latency_mean: float) -> dict:
    return {"end_to_end_success": {"numerator": success[0], "denominator": success[1], "missing": 0,
                                   "value": success[0] / success[1]},
            "latency_seconds": {"pipeline_total": {"count": 2, "missing": 0, "mean": latency_mean, "median": 1.0,
                                                   "p95": 2.0}},
            "outcomes": {"correct_complete": success[0]}}


def test_comparison_reports_percentage_points_and_absolute_changes() -> None:
    runs = {"original": {"reranked": aggregate((10, 30), 2.0)}, "selected": {"reranked": aggregate((15, 30), 1.5)}}
    table = render_comparison(runs, "original", "selected")
    assert "33.3% (10/30)" in table and "50.0% (15/30)" in table and "+16.7 pp" in table
    assert "-0.500" in table and "not run" in table  # rows absent from both aggregates


def test_run_report_is_deterministic() -> None:
    manifest_value = {"dataset": {"split": "development", "case_count": 30}, "case_ids": ["NC-Q001"],
                      "index": {"generation_id": "g1"}, "freeze_fingerprint": "f"}
    aggregates = {"reranked": aggregate((1, 1), 1.0)}
    first = render_run_report("original", aggregates, manifest_value)
    assert first == render_run_report("original", aggregates, manifest_value)
    assert "1 of 30 cases per mode" in first and "100.0% (1/1)" in first
    assert "same model as the generator" not in first
    assert "evaluator models recorded in the run manifest" in first
