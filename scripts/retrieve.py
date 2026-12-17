"""Retrieve ranked evidence only; no answer generation or automatic index writes."""

import argparse
import json
import logging
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from enterprisemind.core.config import load_index_settings, load_retrieval_settings
from enterprisemind.embeddings.ollama import create_embedding_provider
from enterprisemind.retrieval.pipeline import RetrievalPipeline
from enterprisemind.retrieval.reranker import CrossEncoderScorer


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question")
    parser.add_argument("--config", type=Path, default=ROOT / "config.yaml")
    parser.add_argument("--mode", choices=("baseline", "hybrid", "reranked"), default="reranked")
    arguments = parser.parse_args()
    logging.basicConfig(level=logging.WARNING)
    try:
        retrieval, reranker = load_retrieval_settings(arguments.config)
        index = load_index_settings(arguments.config)
        provider = create_embedding_provider(index.embeddings)
        scorer = CrossEncoderScorer(reranker) if arguments.mode == "reranked" else None
        pipeline = RetrievalPipeline(index, retrieval, provider, scorer=scorer)
        result = pipeline.retrieve_documents(arguments.question, arguments.mode)
        print(result.model_dump_json(indent=2))
        return 0
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as error:
        print(json.dumps({"status": "failed", "error_type": type(error).__name__, "error": str(error)}),
              file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
