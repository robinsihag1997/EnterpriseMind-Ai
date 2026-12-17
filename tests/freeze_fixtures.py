"""Synthetic freeze-v2 manifests for gate and workflow tests (no real protected data is ever read)."""

import copy
import hashlib
import json
from pathlib import Path

from enterprisemind.evaluation.datasets.freeze import freeze_fingerprint_v2

APPROVED_AT = "2026-12-01T10:00:00+00:00"


def synthetic_runtime() -> dict:
    """A small stand-in for the three runtime sections; only equality matters to the gate."""
    return {"assistant": {"code_sha256": "a" * 64, "prompts": {"generation": "v4", "rewrite": "v3"},
                          "settings": {"retrieval": {"final_context_chunks": 5}}, "python": "3.11.9",
                          "dependencies": {"requirements_txt_sha256": "d" * 64}},
            "evaluator": {"code_sha256": "e" * 64, "entry_points": {"scripts/evaluate.py": "1" * 64},
                          "settings": {"judge": {"name": "judge-model"}},
                          "ragas": {"installed_version": "0.4.4", "python": "3.11.9",
                                    "llm": {"model": "judge-model", "digest": "2" * 64, "temperature": 0.0,
                                            "context_window": 8192, "output_tokens": 1024},
                                    "embedding": {"model": "embed-model", "digest": "3" * 64},
                                    "metrics": ["faithfulness"]}},
            "data": {"corpus": {"corpus_sha256": "c" * 64}, "index": {"generation_id": "g1"},
                     "development_dataset": {"file_sha256": "4" * 64}}}


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def protected_identity(evaluation_root: Path) -> dict:
    split_bytes = (evaluation_root / "split_manifest.json").read_bytes()
    test_ids = sorted(json.loads(split_bytes)["test"])
    held_out = evaluation_root / "held_out" / "test_dataset.json"
    return {"file": "held_out/test_dataset.json",
            "file_sha256": _sha(held_out.read_bytes()) if held_out.exists() else "0" * 64,
            "split_manifest_sha256": _sha(split_bytes), "case_count": len(test_ids),
            "case_ids_sha256": _sha("\n".join(test_ids).encode("utf-8")),
            "provenance": "synthetic test fixture"}


def write_selected_manifest(repository_root: Path) -> dict:
    path = repository_root / "selected" / "manifest.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"run_name": "selected"}), encoding="utf-8")
    return {"manifest_path": "selected/manifest.json", "manifest_sha256": _sha(path.read_bytes())}


def write_freeze(path: Path, repository_root: Path, evaluation_root: Path, runtime: dict | None = None, *,
                 status: str = "approved", approved_by: str | None = "reviewer",
                 approved_at: str | None = APPROVED_AT, tamper: dict | None = None) -> str:
    """Write a manifest whose fingerprint matches its frozen fields, then optionally tamper with them."""
    frozen = {"fingerprint_version": "freeze-v2", "runtime": copy.deepcopy(runtime or synthetic_runtime()),
              "protected_dataset": protected_identity(evaluation_root),
              "selected_development_run": write_selected_manifest(repository_root)}
    manifest = {"status": status, "approved_by": approved_by, "approved_at": approved_at,
                "freeze_fingerprint": freeze_fingerprint_v2(frozen), "frozen": frozen}
    if tamper:
        frozen["runtime"]["assistant"].update(tamper)  # changed after fingerprinting
    path.write_text(json.dumps(manifest), encoding="utf-8")
    return _sha(path.read_bytes())
