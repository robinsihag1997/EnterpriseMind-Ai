"""Plan ingestion (dry run / candidate files) or build, publish, inspect and query local indexes.

Modes (mutually exclusive):
  --dry-run / --output-dir   Module 2 candidate-only planning; never embeds or publishes
  --publish                  Module 3: embed via cache, build a new generation, publish atomically
  --inspect                  Show the active generation pointer, all generations and the cache
  --query TEXT               Minimal semantic query against the pinned active generation
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
import sys
from typing import TYPE_CHECKING

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from enterprisemind.core.config import IngestionSettings, load_index_settings, load_ingestion_settings
from enterprisemind.ingestion.documents.discovery import capture_document_snapshot
from enterprisemind.ingestion.models import IngestionPlan, Manifest
from enterprisemind.ingestion.processing.planner import plan_ingestion

if TYPE_CHECKING:  # Chroma is imported only when an index command runs.
    from enterprisemind.storage.vector.vector_store import QueryHit


def write_candidate_files(plan: IngestionPlan, output_dir: Path, settings: IngestionSettings,
                          previous_path: Path | None) -> None:
    """Save plan.json and candidate_manifest.json outside the corpus and evaluation trees."""
    destination = output_dir.resolve()
    for protected in (settings.documents, settings.evaluation):
        if destination.is_relative_to(protected) or protected.is_relative_to(destination):
            raise ValueError("Candidate output directory overlaps protected input data")
    plan_path = destination / "plan.json"
    manifest_path = destination / "candidate_manifest.json"
    if previous_path and previous_path.resolve() in (plan_path, manifest_path):
        raise ValueError("Candidate output would overwrite previously published state")
    destination.mkdir(parents=True, exist_ok=True)
    plan_path.write_text(plan.model_dump_json(indent=2) + "\n", encoding="utf-8")
    manifest_path.write_text(plan.candidate_manifest.model_dump_json(indent=2) + "\n", encoding="utf-8")


def run_planning(arguments: argparse.Namespace) -> int:
    """Module 2 behaviour, unchanged: summary output plus optional candidate-only files."""
    settings = load_ingestion_settings(arguments.config)
    previous = None
    if arguments.previous:
        previous = Manifest.model_validate_json(arguments.previous.read_text(encoding="utf-8"))
    snapshot = capture_document_snapshot(settings.documents, corpus_id=settings.corpus_id,
                                         protected_roots=(settings.evaluation,))
    plan = plan_ingestion(snapshot, settings.processing, previous)
    print(json.dumps(plan.summary(), indent=2))
    if arguments.output_dir and plan.candidate_manifest:
        write_candidate_files(plan, arguments.output_dir, settings, arguments.previous)
    if plan.status == "ready_candidate":
        return 0
    return 1


def format_hit(rank: int, hit: QueryHit) -> dict[str, object]:
    """One query result with its provenance and a short text preview."""
    return {
        "rank": rank,
        "distance": round(hit.distance, 4),
        "similarity": round(hit.similarity, 4),
        "source": hit.metadata.get("source_filename"),
        "section_id": hit.metadata.get("section_id"),
        "page_number": hit.metadata.get("page_number"),
        "chunk_id": hit.chunk_id,
        "text_preview": hit.text[:200],
    }


def run_index_command(arguments: argparse.Namespace) -> int:
    """Module 3 commands. Imported lazily so planning never needs Chroma or Ollama."""
    from enterprisemind.embeddings.ollama import create_embedding_provider
    from enterprisemind.pipelines.indexing import build_index
    from enterprisemind.storage.vector.index_reader import inspect_index, query_active_index

    settings = load_index_settings(arguments.config)
    if arguments.inspect:
        print(json.dumps(inspect_index(settings), indent=2))
        return 0
    provider = create_embedding_provider(settings.embeddings)
    if arguments.publish:
        report = build_index(settings, provider)
        print(report.model_dump_json(indent=2))
        return 0 if report.status in ("published", "unchanged") else 1
    pinned, hits = query_active_index(settings, provider, arguments.query, top_k=arguments.top_k)
    formatted_hits = []
    for rank, hit in enumerate(hits, start=1):
        formatted_hits.append(format_hit(rank, hit))
    print(json.dumps({
        "generation_id": pinned.active.record.generation_id,
        "query": arguments.query,
        "distance": "cosine distance = 1 - cosine similarity (lower is closer)",
        "hits": formatted_hits,
    }, indent=2))
    return 0


def parse_arguments() -> argparse.Namespace:
    """Parse and cross-check command-line options; invalid combinations exit with status 2."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=ROOT / "config.yaml")
    parser.add_argument("--previous", type=Path, help="Explicit previously published ingestion manifest; never data/manifest.json")
    parser.add_argument("--dry-run", action="store_true", help="Print summary without writing files")
    parser.add_argument("--output-dir", type=Path, help="Save plan.json and candidate_manifest.json outside the corpus/evaluation trees")
    parser.add_argument("--publish", action="store_true", help="Embed, build and atomically publish a new index generation")
    parser.add_argument("--inspect", action="store_true", help="Show active generation, generation history and cache size")
    parser.add_argument("--query", help="Minimal semantic query against the active generation")
    parser.add_argument("--top-k", type=int, default=3, help="Results for --query (default 3)")
    arguments = parser.parse_args()
    if arguments.dry_run and arguments.output_dir:
        parser.error("--dry-run cannot be combined with --output-dir")
    index_modes = [arguments.publish, arguments.inspect, arguments.query is not None]
    if sum(index_modes) > 1:
        parser.error("--publish, --inspect and --query are mutually exclusive")
    if any(index_modes) and (arguments.dry_run or arguments.output_dir or arguments.previous):
        parser.error("Index commands read state from the registry; do not combine with --dry-run/--output-dir/--previous")
    if arguments.top_k <= 0:
        parser.error("--top-k must be positive")
    arguments.index_mode = any(index_modes)
    return arguments


def main() -> int:
    """Default output is a planning summary; index writes happen only with --publish."""
    arguments = parse_arguments()
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    if not arguments.index_mode:
        try:
            return run_planning(arguments)
        except (OSError, ValueError, KeyError, TypeError) as error:
            print(json.dumps({"status": "blocked", "error": str(error), "publication_state": "not_published"}),
                  file=sys.stderr)
            return 1
    try:
        return run_index_command(arguments)
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as error:
        print(json.dumps({"status": "failed", "error_type": type(error).__name__, "error": str(error),
                          "note": "previous active generation (if any) is unchanged"}), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
