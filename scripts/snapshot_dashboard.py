"""Record an explicit public source allowlist; never inspect protected records."""

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from enterprisemind.core.config import load_index_settings
from enterprisemind.evaluation.manifest import code_fingerprints
from enterprisemind.storage.registry import GenerationRegistry


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run() -> dict:
    source_paths = list((ROOT / "src/enterprisemind").rglob("*.py"))
    for name in ("app.py", "config.yaml", ".streamlit/config.toml", "requirements.txt", "requirements-eval.txt",
                 "scripts/demo_dashboard.py", "scripts/snapshot_dashboard.py", "tests/test_dashboard.py", "tests/test_document_workspace.py"):
        source_paths.append(ROOT / name)
    source_hashes = {}
    for path in sorted(source_paths):
        source_hashes[path.relative_to(ROOT).as_posix()] = digest(path)
    fingerprint = hashlib.sha256(json.dumps(source_hashes, sort_keys=True).encode()).hexdigest()
    corpus_manifest = json.loads((ROOT / "data/manifest.json").read_text(encoding="utf-8"))
    for document in corpus_manifest["documents"]:
        assert digest(ROOT / "data/documents" / document["filename"]) == document["sha256"]
    freeze_path = ROOT / "docs/evaluation/FREEZE_PROPOSAL_v2.json"
    assert digest(freeze_path) == "4f0a296baad62ec815fcc8c7285eccc9b5d7c546c24dc28d28ef1aebdaf60d6e"
    freeze = json.loads(freeze_path.read_text(encoding="utf-8"))
    settings = load_index_settings(ROOT / "config.yaml")
    registry = GenerationRegistry(settings.storage.metadata_db)
    try:
        active = registry.resolve_active(settings.ingestion.corpus_id)
    finally:
        registry.close()
    assert active.record.generation_id == "20261208t120827166847-b2b2129e"
    historical = {}
    for name in ("FINAL_AGGREGATES.json", "FINAL_EVALUATION_SUMMARY.md", "DEVELOPMENT_VS_HELD_OUT.md", "EVALUATION_LIMITATIONS.md"):
        historical[name] = digest(ROOT / "docs/evaluation" / name)
    result = {"recorded_at_utc": datetime.now(timezone.utc).isoformat(),
              "status": "post-evaluation revision; not an approved freeze", "fingerprint_algorithm": "SHA-256 of sorted JSON path-to-SHA-256 mapping",
              "revision_source_fingerprint": fingerprint, "source_hashes": source_hashes,
              "code_fingerprints": code_fingerprints(), "historical_freeze_fingerprint": freeze["freeze_fingerprint"],
              "historical_freeze_file_sha256": digest(freeze_path), "historical_aggregate_hashes": historical,
              "assessment_corpus_documents_verified": len(corpus_manifest["documents"]),
              "assessment_generation": active.record.generation_id, "assessment_chunks": active.record.occurrence_count,
              "protected_records_read": False}
    path = ROOT / "docs/artifacts/dashboard_revision.json"
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    result = run()
    print(json.dumps({key: value for key, value in result.items() if key != "source_hashes"}, indent=2))
