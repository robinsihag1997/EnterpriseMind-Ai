"""Write a *proposed* freeze-v2 manifest from the live system (review items 3 and 15).

The manifest has status ``proposed`` and no approval fields. Only an architectural reviewer
may approve it, by setting ``status``, ``approved_by`` and ``approved_at``; approval changes the
manifest bytes, so the confirmation SHA-256 is taken from the approved file.

Before writing, the script checks that the selected development run was produced by the
current assistant (code, generation and rewrite prompts, settings, models, index, corpus).
The protected held-out file is hashed as bytes only: it is never parsed or printed.

Usage:
  .venv\\Scripts\\python.exe -m scripts.propose_freeze --output docs/evaluation/FREEZE_PROPOSAL_v2.json
"""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from enterprisemind.core.config import load_evaluation_settings, load_index_settings  # noqa: E402
from enterprisemind.evaluation.freeze import differences, freeze_fingerprint_v2  # noqa: E402
from enterprisemind.evaluation.manifest import (code_fingerprints, corpus_fingerprint, effective_settings,  # noqa: E402
                                                index_state, model_identities, prompt_fingerprints)
from scripts.evaluate import build_dependencies  # noqa: E402

SELECTED_MANIFEST = "outputs/evaluation/development/selected/manifest.json"
SUPERSEDED = "docs/evaluation/superseded/FREEZE_PROPOSAL_v1_a86e23b2.json"
PROVENANCE = ("SHA-256 of the protected file bytes, first recorded on 2026-12-09 during the Phase A review. "
              "No pre-existing Module 1 hash exists, so this is not historical proof of the original bytes; "
              "the deterministic generator reproduces the file byte-identically from the private definitions "
              "(corroboration only).")
SCOPE = {
    "covered": ["assistant source (src/enterprisemind excluding evaluation)", "evaluation source package",
                "entry points scripts/evaluate.py and scripts/ragas_score.py", "generation and rewrite prompts",
                "answer and rewrite judge prompts", "effective application settings (retrieval, reranker incl. "
                "revision, embedding, generation, answering, memory)", "effective evaluation settings",
                "requirements.txt and requirements-eval.txt digests", "installed distribution digests and Python "
                "versions of .venv and .venv-eval", "installed RAGAS version", "generation and embedding model "
                "identities and digests", "RAGAS LLM and embedding identities, temperature, context window, "
                "output tokens and metrics", "corpus digest, active index generation and identity",
                "development dataset and split manifest digests", "selected development run manifest digest",
                "protected dataset digest and split identity (digests only)"],
    "excluded": ["tests, documentation and scripts other than the two entry points",
                 "Ollama server binary version (model digests are covered)",
                 "operating system, drivers and hardware", "machine-specific absolute paths (stored as repo: or "
                 "external: markers)", "timestamps and resource snapshots"],
    "meaning": "Integrity against accidental or unreviewed change, not authenticity: anyone able to edit the "
               "manifest and the code can recompute a fingerprint.",
}


def sha256_bytes(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def protected_identity(evaluation_root: Path) -> dict:
    """Digests only: the protected file is hashed as bytes and never parsed or printed."""
    split_bytes = (evaluation_root / "split_manifest.json").read_bytes()
    test_ids = sorted(json.loads(split_bytes.decode("utf-8"))["test"])
    return {"file": "held_out/test_dataset.json",
            "file_sha256": sha256_bytes(evaluation_root / "held_out" / "test_dataset.json"),
            "split_manifest_sha256": hashlib.sha256(split_bytes).hexdigest(), "case_count": len(test_ids),
            "case_ids_sha256": hashlib.sha256("\n".join(test_ids).encode("utf-8")).hexdigest(),
            "provenance": PROVENANCE}


def selected_run_differences(selected: dict, services, evaluation, index_settings) -> list[str]:
    """Assistant-relevant fields recorded by the selected run that differ from the live system."""
    live_settings = effective_settings(services, evaluation)
    recorded_settings = dict(selected["settings"])
    recorded_settings.pop("evaluation", None)
    live_settings.pop("evaluation", None)
    prompts = prompt_fingerprints(services.answering.settings.prompt_version)
    changed = []
    changed.extend(differences(selected["code"]["assistant_code_sha256"],
                               code_fingerprints()["assistant_code_sha256"], "code.assistant."))
    for name in ("generation", "rewrite"):
        changed.extend(differences(selected["prompts"][name], prompts[name], f"prompts.{name}."))
    changed.extend(differences(recorded_settings, live_settings, "settings."))
    changed.extend(differences(selected["models"], model_identities(services), "models."))
    changed.extend(differences(selected["index"]["generation_id"], index_state(index_settings)["generation_id"],
                               "index.generation_id."))
    changed.extend(differences(selected["corpus"], corpus_fingerprint(index_settings.ingestion.documents),
                               "corpus."))
    return changed


def development_results() -> dict:
    """End-to-end success over all planned cases from the re-reported development runs."""
    results = {}
    for run in ("original", "selected"):
        path = ROOT / "outputs/evaluation/development/review" / run / "aggregate.json"
        if not path.exists():
            continue
        aggregate = json.loads(path.read_text(encoding="utf-8"))
        per_mode = {}
        for mode, values in aggregate["modes"].items():
            success = values["end_to_end_success_planned"]
            per_mode[mode] = f"{success['numerator']}/{success['planned']}"
        results[run] = per_mode
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=ROOT / "config.yaml")
    parser.add_argument("--output", type=Path, default=ROOT / "docs/evaluation/FREEZE_PROPOSAL_v2.json")
    arguments = parser.parse_args()
    if arguments.output.exists():
        raise SystemExit(f"{arguments.output.name} exists; proposals are never overwritten")
    config_path = arguments.config.resolve()
    evaluation = load_evaluation_settings(config_path)
    index_settings = load_index_settings(config_path)
    dependencies = build_dependencies(config_path)
    selected_path = ROOT / SELECTED_MANIFEST
    selected = json.loads(selected_path.read_text(encoding="utf-8"))
    with dependencies.open_services() as services:
        changed = selected_run_differences(selected, services, evaluation, index_settings)
        if changed:
            raise SystemExit("Selected run does not match the live assistant: " + ", ".join(changed[:12]))
        runtime = dependencies.runtime_sections(services)
    frozen = {"fingerprint_version": "freeze-v2", "runtime": runtime,
              "protected_dataset": protected_identity(index_settings.ingestion.evaluation),
              "selected_development_run": {"manifest_path": SELECTED_MANIFEST,
                                           "manifest_sha256": sha256_bytes(selected_path)}}
    manifest = {
        "status": "proposed", "approved_by": None, "approved_at": None,
        "proposed_at": datetime.now(timezone.utc).isoformat(),
        "freeze_fingerprint": freeze_fingerprint_v2(frozen),
        "supersedes": {"path": SUPERSEDED, "sha256": sha256_bytes(ROOT / SUPERSEDED),
                       "freeze_fingerprint_v1": selected["freeze_fingerprint"]},
        "selected_configuration": {"generation_prompt": runtime["assistant"]["prompts"]["generation"]["version"],
                                   "rewrite_prompt": runtime["assistant"]["prompts"]["rewrite"]["version"],
                                   "final_context_chunks": runtime["assistant"]["settings"]["retrieval"]
                                   ["final_context_chunks"]},
        "development_results_success_over_planned": development_results(),
        "fingerprint_scope": SCOPE,
        "approval": "A reviewer sets status to approved, approved_by to a name and approved_at to an ISO 8601 "
                    "time with a time zone. The Phase B confirmation is the SHA-256 of the approved file.",
        "frozen": frozen,
    }
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8",
                                newline="\n")
    print(f"Wrote {arguments.output.relative_to(ROOT).as_posix()} (status proposed)")
    print(f"freeze_fingerprint {manifest['freeze_fingerprint']}")
    print(f"file sha256 {sha256_bytes(arguments.output)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
