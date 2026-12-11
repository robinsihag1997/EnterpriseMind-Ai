"""Record the source fingerprint of the intent-routing revision; never inspect protected records.

Writes docs/artifacts/intent_routing_revision.json. It also re-verifies that the historical
freeze file, the original corpus, the historical aggregate reports and the active
assessment generation are unchanged. This revision is not an approved freeze.
"""

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from enterprisemind.core.config import load_index_settings  # noqa: E402
from enterprisemind.storage.registry import GenerationRegistry  # noqa: E402

FREEZE_FILE_SHA256 = "4f0a296baad62ec815fcc8c7285eccc9b5d7c546c24dc28d28ef1aebdaf60d6e"
ASSESSMENT_GENERATION = "20261208t120827166847-b2b2129e"
EXTRA_FILES = ("app.py", "config.yaml", ".streamlit/config.toml", "requirements.txt", "requirements-eval.txt",
               "scripts/chat.py", "scripts/demo_intent_routing.py", "scripts/snapshot_intent_routing.py",
               "tests/fakes.py", "tests/test_router.py", "tests/test_router_integration.py")


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_hashes() -> dict[str, str]:
    paths = list((ROOT / "src/enterprisemind").rglob("*.py"))
    for name in EXTRA_FILES:
        paths.append(ROOT / name)
    hashes = {}
    for path in sorted(paths):
        hashes[path.relative_to(ROOT).as_posix()] = digest(path)
    return hashes


def verify_historical_state() -> dict:
    """Raise if the preserved historical artifacts or the assessment index changed."""
    corpus_manifest = json.loads((ROOT / "data/manifest.json").read_text(encoding="utf-8"))
    for document in corpus_manifest["documents"]:
        assert digest(ROOT / "data/documents" / document["filename"]) == document["sha256"]
    freeze_path = ROOT / "docs/evaluation/FREEZE_PROPOSAL_v2.json"
    assert digest(freeze_path) == FREEZE_FILE_SHA256
    freeze = json.loads(freeze_path.read_text(encoding="utf-8"))
    settings = load_index_settings(ROOT / "config.yaml")
    registry = GenerationRegistry(settings.storage.metadata_db)
    try:
        active = registry.resolve_active(settings.ingestion.corpus_id)
    finally:
        registry.close()
    assert active.record.generation_id == ASSESSMENT_GENERATION
    aggregates = {}
    for name in ("FINAL_AGGREGATES.json", "FINAL_EVALUATION_SUMMARY.md", "DEVELOPMENT_VS_HELD_OUT.md",
                 "EVALUATION_LIMITATIONS.md"):
        aggregates[name] = digest(ROOT / "docs/evaluation" / name)
    return {"historical_freeze_fingerprint": freeze["freeze_fingerprint"],
            "historical_freeze_file_sha256": FREEZE_FILE_SHA256, "historical_aggregate_hashes": aggregates,
            "assessment_corpus_documents_verified": len(corpus_manifest["documents"]),
            "assessment_generation": active.record.generation_id,
            "assessment_chunks": active.record.occurrence_count}


def run() -> dict:
    hashes = source_hashes()
    fingerprint = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
    result = {"recorded_at_utc": datetime.now(timezone.utc).isoformat(),
              "status": "post-evaluation revision (intent routing and adaptive memory); not an approved freeze",
              "fingerprint_algorithm": "SHA-256 of sorted JSON path-to-SHA-256 mapping",
              "revision_source_fingerprint": fingerprint, "source_hashes": hashes,
              "historical_scores_apply_to_this_revision": False, "protected_records_read": False}
    result.update(verify_historical_state())
    path = ROOT / "docs/artifacts/intent_routing_revision.json"
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    summary = run()
    print(json.dumps({key: value for key, value in summary.items() if key != "source_hashes"}, indent=2))
