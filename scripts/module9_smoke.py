"""Run public-data reproducibility checks against a new ignored isolated index.

This is not a benchmark rerun. Existing source/config/index/evaluation artifacts are read
only; no protected dataset is copied or loaded. Run with the fresh verification interpreter.
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from enterprisemind.core.config import load_index_settings
from enterprisemind.evaluation.execution.endpoints import isolate_from_proxies
from enterprisemind.evaluation.datasets.manifest import index_state
from enterprisemind.services.factory import build_application_services

def write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

def prepare_configuration(work: Path, evaluator_python: Path) -> Path:
    """Copy public documents/development labels, changing storage paths only."""
    if work.exists():
        raise ValueError("Use a new isolated work directory; smoke artifacts are not overwritten")
    work.mkdir(parents=True)
    shutil.copytree(ROOT / "data/documents", work / "documents")
    evaluation = work / "evaluation"
    evaluation.mkdir()
    for filename in ("development_dataset.json", "split_manifest.json"):
        shutil.copyfile(ROOT / "data/evaluation" / filename, evaluation / filename)
    config = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    indexes = work / "indexes"
    config["paths"].update(documents=str(work / "documents"), processed=str(work / "processed"),
                           indexes=str(indexes), metadata=str(indexes / "metadata.sqlite3"),
                           evaluation=str(evaluation), outputs=str(work / "outputs"))
    config["storage"].update(embedding_cache=str(indexes / "embedding_cache.sqlite3"),
                             chroma_path=str(indexes / "chroma"), writer_lock=str(indexes / "writer.lock"))
    config["evaluation"]["output_dir"] = str(work / "outputs/evaluation")
    config["evaluation"]["ragas"]["python"] = str(evaluator_python.resolve())
    path = work / "config.yaml"
    path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    return path

def run_ingestion(config_path: Path, work: Path) -> dict:
    results = {}
    for name, flag in (("plan", "--dry-run"), ("build", "--publish"), ("unchanged", "--publish")):
        command = [sys.executable, "-X", "utf8", "-m", "scripts.ingest_documents", "--config", str(config_path), flag]
        result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, encoding="utf-8")
        (work / f"{name}.log").write_text(result.stdout + result.stderr, encoding="utf-8")
        if result.returncode:
            raise RuntimeError(f"Isolated ingestion {name} failed; inspect its local log")
        results[name] = json.loads(result.stdout)
    assert results["plan"]["document_count"] == 12 and results["plan"]["chunk_count"] == 72
    assert results["build"]["texts_embedded"] == 72
    assert results["unchanged"]["embedding_requests"] == 0
    return results

def run_questions(config_path: Path, work: Path) -> dict:
    outputs = {}
    question = "What is the minimum password length and is MFA mandatory?"
    with build_application_services(config_path) as services:
        for mode in ("baseline", "hybrid", "reranked"):
            retrieval = services.answering.retrieval.retrieve_documents(question, mode)
            assert retrieval.hits and len(retrieval.hits) <= 5
            outputs[f"retrieval_{mode}"] = retrieval.model_dump()
        answer = services.answering.answer(question, "baseline")
        outputs["cited_answer"] = answer.model_dump()
        assert answer.status == "answered" and answer.citations
        unsupported = services.answering.answer("What is the current salary of the head of engineering?", "hybrid")
        outputs["unanswerable"] = unsupported.model_dump()
        assert unsupported.status == "insufficient_evidence"
        session = services.memory.create_session()
        try:
            first = services.conversation.ask(session, "How much earned leave do regular full-time employees get?", "baseline")
            follow_up = services.conversation.ask(session, "What about carry-forward and its expiry?", "baseline")
            outputs["conversation"] = [first.model_dump(), follow_up.model_dump()]
            assert first.status == "answered"
            assert follow_up.rewrite.performed and follow_up.effective_question
            assert "leave" in follow_up.effective_question.lower()
        finally:
            services.memory.delete_session(session)
    write_json(work / "public_smoke_outputs.json", outputs)
    return {"retrieval_modes": 3, "cited_answer": answer.status, "citations": len(answer.citations),
            "unanswerable": unsupported.status, "follow_up": follow_up.status,
            "rewrite": follow_up.rewrite.outcome}

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=ROOT / "tmp/module9/smoke")
    parser.add_argument("--evaluator-python", type=Path, default=ROOT / "tmp/module9/env-eval/Scripts/python.exe")
    arguments = parser.parse_args()
    work = arguments.work.resolve()
    if not work.is_relative_to((ROOT / "tmp/module9").resolve()):
        parser.error("Work must remain under ignored tmp/module9")
    isolate_from_proxies(os.environ)
    original = index_state(load_index_settings(ROOT / "config.yaml"))
    assert original["generation_id"] == "20261208t120827166847-b2b2129e"
    config_path = prepare_configuration(work, arguments.evaluator_python)
    ingestion = run_ingestion(config_path, work)
    write_json(work / "ingestion_results.json", ingestion)
    questions = run_questions(config_path, work)
    command = [sys.executable, "-X", "utf8", "-m", "scripts.evaluate", "--config", str(config_path),
               "--split", "development", "--run-name", "module9-smoke", "--cases", "NC-Q001", "NC-Q040"]
    with (work / "evaluation.log").open("w", encoding="utf-8") as output:
        result = subprocess.run(command, cwd=ROOT, stdout=output, stderr=subprocess.STDOUT)
    assert result.returncode == 0, "Development smoke evaluation failed; inspect ignored local log"
    assert index_state(load_index_settings(ROOT / "config.yaml")) == original
    summary = {"status": "passed", "documents": 12, "chunks": 72, "isolated_generation": ingestion["build"]["generation_id"],
               "original_generation_unchanged": original["generation_id"], "questions": questions,
               "development_smoke_cases": 2, "development_case_modes": 6}
    write_json(work / "summary.json", summary)
    print(json.dumps(summary))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
