"""Ask one grounded company question using a published index; no index updates or memory."""

import argparse
import json
import logging
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from enterprisemind.generation.models import COMPLETED_STATUSES
from enterprisemind.pipelines.answering import AnsweringPipeline
from enterprisemind.services.factory import build_answering_pipeline


def configured_pipeline(config_path: Path) -> AnsweringPipeline:
    """Compatibility wrapper: construction moved to the application-level factory in Module 6."""
    return build_answering_pipeline(config_path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question")
    parser.add_argument("--config", type=Path, default=ROOT / "config.yaml")
    parser.add_argument("--mode", choices=("baseline", "hybrid", "reranked"), default="reranked")
    parser.add_argument("--json", action="store_true", help="Emit the structured application result")
    arguments = parser.parse_args()
    logging.basicConfig(level=logging.WARNING)
    try:
        result = configured_pipeline(arguments.config).answer(arguments.question, arguments.mode)
        if arguments.json:
            print(result.model_dump_json(indent=2))
        else:
            print(f"Status: {result.status}\n{result.answer}")
            for citation in result.citations:
                source = citation.source
                location = f", page {source.page_number}" if source.page_number is not None else ""
                print(f"[{citation.label}] {source.source_path}, section {source.section_id or '(unavailable)'}{location}")
                for quote in citation.quotations:
                    print(f"  Evidence: {quote}")
            if result.error:
                print(f"Error: {result.error}", file=sys.stderr)
            print(f"Mode: {result.retrieval_mode}; generation: {result.generation_id}")
            print(f"Timing (s): {json.dumps(result.timings_seconds)}; tokens: {result.token_usage}")
        return 0 if result.status in COMPLETED_STATUSES else 1
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as error:
        print(json.dumps({"status": "operational_error", "error": str(error)}), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
