"""Evaluate the assistant on a fixed dataset split across retrieval modes (Module 8).

Phases (default ``all``): execute -> judge -> ragas -> report. Each phase records its state
in ``outputs/evaluation/<split>/<run-name>/manifest.json``; executions are never overwritten,
``judge`` and ``ragas`` resume where they stopped, and ``report`` is regenerated from the
stored files. The workflow itself lives in ``enterprisemind.evaluation.workflow``.

The protected held-out split needs ``--freeze-manifest`` and ``--confirm-held-out <SHA-256 of
that manifest>`` for every phase. It always runs all cases and all three modes, refuses
``--cases`` and ``--capture-raw``, and executes at most once per approved freeze; scoring
phases resume without re-running the assistant.

Examples:
  .venv\\Scripts\\python.exe -m scripts.evaluate --run-name original
  .venv\\Scripts\\python.exe -m scripts.evaluate --run-name experiments/smoke --cases NC-Q001 --modes reranked
"""

import argparse
from contextlib import contextmanager
import logging
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from enterprisemind.core.config import (load_chat_settings, load_evaluation_settings,  # noqa: E402
                                        load_index_settings)
from enterprisemind.evaluation.datasets.dataset import load_development_dataset  # noqa: E402
from enterprisemind.evaluation.execution.endpoints import (installed_model_digest, isolate_from_proxies,  # noqa: E402
                                                 proxy_free_environment)
from enterprisemind.evaluation.datasets.freeze import (assistant_section, data_section, evaluator_environment,  # noqa: E402
                                              evaluator_section, ragas_embedding_identity)
from enterprisemind.evaluation.datasets.manifest import (code_fingerprints, corpus_fingerprint, effective_settings,  # noqa: E402
                                                freeze_fingerprint, index_state, integrity_snapshot,
                                                model_identities, prompt_fingerprints, resource_snapshot)
from enterprisemind.evaluation.workflow import (ALL_MODES, RunRequest, WorkflowDependencies,  # noqa: E402
                                                WorkflowError, run_evaluation, validate_request)
from enterprisemind.generation.ollama import create_generation_provider  # noqa: E402
from enterprisemind.services.factory import build_application_services  # noqa: E402

# Generic warm-up question, not a dataset case; its result is recorded as cold start only.
WARM_UP_QUESTION = "What topics does the employee handbook cover?"


def warm_up(services, modes: list[str]) -> dict:
    """One request per mode before measurement; cold-start timings are reported separately."""
    timings = {}
    for mode in modes:
        session_id = services.memory.create_session()
        try:
            result = services.conversation.ask(session_id, WARM_UP_QUESTION, mode)
        finally:
            services.memory.delete_session(session_id)
        timings[mode] = {"status": result.status, "timings_seconds": result.timings_seconds}
    return timings


def describe_run(services, evaluation, index_settings) -> dict:
    """Descriptive manifest fields kept from the original format (v1 fingerprint included)."""
    description = {
        "code": code_fingerprints(),
        "prompts": prompt_fingerprints(services.answering.settings.prompt_version),
        "settings": effective_settings(services, evaluation), "models": model_identities(services),
        "index": index_state(index_settings), "corpus": corpus_fingerprint(index_settings.ingestion.documents),
        "resources_start": resource_snapshot(evaluation.judge.base_url),
    }
    description["freeze_fingerprint_v1"] = freeze_fingerprint(description)
    description["freeze_fingerprint"] = description["freeze_fingerprint_v1"]
    return description


def build_dependencies(config_path: Path) -> WorkflowDependencies:
    chat, _ = load_chat_settings(config_path)
    if chat.mode != "offline" or chat.intent != chat.answer or chat.understanding != chat.answer:
        raise WorkflowError("Evaluation requires the existing shared offline Ollama configuration")
    evaluation = load_evaluation_settings(config_path)
    index_settings = load_index_settings(config_path)
    evaluation_root = index_settings.ingestion.evaluation
    embedding_url = index_settings.embeddings.base_url
    environment_cache: dict = {}

    def ragas_environment() -> dict:
        if "value" not in environment_cache:
            environment_cache["value"] = evaluator_environment(evaluation.ragas.python)
        return environment_cache["value"]

    def live_ragas_embedding() -> dict:
        model = index_settings.embeddings.model
        return {"model": model, "digest": installed_model_digest(embedding_url, model)}

    def current_evaluator() -> dict:
        return evaluator_section(evaluation, ROOT, ragas_environment(), live_ragas_embedding())

    def runtime_sections(services) -> dict:
        assistant = assistant_section(services, ROOT)
        development = load_development_dataset(evaluation_root).fingerprint
        return {"assistant": assistant,
                "evaluator": evaluator_section(evaluation, ROOT, ragas_environment(),
                                               ragas_embedding_identity(assistant)),
                "data": data_section(index_settings, development, assistant["models"]["embedding_fingerprint"])}

    def run_ragas(input_path: Path, output_path: Path, identity: dict) -> None:
        if not evaluation.ragas.python.exists():
            raise WorkflowError("RAGAS environment not found; see requirements-eval.txt")
        llm = identity["llm"]
        command = [str(evaluation.ragas.python), "-I", str(ROOT / "scripts/ragas_score.py"), str(input_path),
                   str(output_path), "--base-url", evaluation.judge.base_url,
                   "--model", llm["model"], "--model-digest", llm["digest"],
                   "--embedding-model", identity["embedding"]["model"],
                   "--embedding-digest", identity["embedding"]["digest"],
                   "--context-window", str(llm["context_window"]), "--output-tokens", str(llm["output_tokens"]),
                   "--temperature", str(llm["temperature"])]
        environment = proxy_free_environment(os.environ)
        environment["RAGAS_DO_NOT_TRACK"] = "true"
        subprocess.run(command, check=True, env=environment)

    @contextmanager
    def open_services():
        with build_application_services(config_path) as services:
            yield services

    endpoints = {"generation": services_generation_url(config_path), "embeddings": embedding_url,
                 "judge": evaluation.judge.base_url, "ragas": evaluation.judge.base_url}
    return WorkflowDependencies(
        repository_root=ROOT, evaluation_root=evaluation_root, output_root=evaluation.output_dir,
        retrieval_cutoffs=tuple(evaluation.retrieval_cutoffs), endpoints=endpoints,
        open_services=open_services, runtime_sections=runtime_sections, evaluator_section=current_evaluator,
        describe_run=lambda services: describe_run(services, evaluation, index_settings),
        integrity_snapshot=lambda services: integrity_snapshot(index_settings, services),
        warm_up=warm_up, judge_provider=lambda: create_generation_provider(evaluation.judge), run_ragas=run_ragas)


def services_generation_url(config_path: Path) -> str:
    chat, _ = load_chat_settings(config_path)
    return chat.answer.base_url or ""


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=ROOT / "config.yaml")
    parser.add_argument("--split", choices=("development", "held_out"), default="development")
    parser.add_argument("--modes", nargs="+", choices=ALL_MODES, default=list(ALL_MODES))
    parser.add_argument("--run-name", required=True,
                        help="Run directory under outputs/evaluation/<split>/ (development: up to 2 segments)")
    parser.add_argument("--phase", choices=("all", "execute", "judge", "ragas", "report"), default="all")
    parser.add_argument("--cases", nargs="+", help="Optional subset of case IDs (development diagnostics only)")
    parser.add_argument("--capture-raw", action="store_true",
                        help="Store raw model responses locally (fictional development data only)")
    parser.add_argument("--freeze-manifest", type=Path, help="Approved freeze manifest (held-out only)")
    parser.add_argument("--confirm-held-out", help="SHA-256 of the approved freeze manifest (held-out only)")
    return parser.parse_args()


def main() -> int:
    arguments = parse_arguments()
    logging.basicConfig(level=logging.WARNING)
    isolate_from_proxies(os.environ)  # local model traffic must never pass through an environment proxy
    request = RunRequest(split=arguments.split, run_name=arguments.run_name, phase=arguments.phase,
                         modes=tuple(arguments.modes), case_ids=tuple(arguments.cases) if arguments.cases else None,
                         capture_raw=arguments.capture_raw, freeze_manifest=arguments.freeze_manifest,
                         confirmation=arguments.confirm_held_out, command=" ".join(sys.argv))
    try:
        validate_request(request)  # refuse unsafe requests before any configuration or model is loaded
        run_evaluation(request, build_dependencies(arguments.config.resolve()))
    except (WorkflowError, PermissionError) as error:
        print(f"Refused: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
