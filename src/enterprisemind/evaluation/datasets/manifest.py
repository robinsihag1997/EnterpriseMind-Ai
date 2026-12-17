"""Run manifests and fingerprints: configuration, prompts, code, models, corpus and index.

``freeze_fingerprint`` is the original (v1) fingerprint, kept so legacy run manifests can still
be compared. It covers assistant and evaluation code, prompts, effective settings, model
identities, corpus and index. The held-out gate uses the wider freeze-v2 fingerprint in
``freeze.py`` (entry points, dependencies, Python and RAGAS environments, evaluator identities,
datasets and the selected development run).
"""

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

import httpx

from enterprisemind.core.config import EvaluationSettings, IndexSettings
from enterprisemind.generation.prompts import system_text
from enterprisemind.memory.prompts import ROUTER_PROMPT_VERSION, ROUTER_SYSTEM_TEXT
from enterprisemind.services.factory import ApplicationServices
from enterprisemind.ui.components.diagnostics import read_knowledge_base_status
from enterprisemind.evaluation.assessment.judge import ANSWER_JUDGE_SYSTEM, ANSWER_JUDGE_VERSION, REWRITE_JUDGE_SYSTEM, REWRITE_JUDGE_VERSION

SOURCE_ROOT = Path(__file__).resolve().parents[2]


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def canonical_sha256(value: object) -> str:
    return sha256_text(json.dumps(value, sort_keys=True, ensure_ascii=False, default=str))


def _tree_sha256(paths: list[Path], root: Path) -> str:
    """Hash of sorted (relative path, file SHA-256) pairs."""
    entries = []
    for path in sorted(paths):
        file_hash = hashlib.sha256(path.read_bytes()).hexdigest()
        entries.append(f"{path.relative_to(root).as_posix()}:{file_hash}")
    return sha256_text("\n".join(entries))


def code_fingerprints() -> dict[str, str]:
    """Assistant code and evaluation code are hashed separately (compiled caches excluded)."""
    assistant = []
    evaluation = []
    for path in SOURCE_ROOT.rglob("*.py"):
        if "__pycache__" in path.parts:
            continue
        if "evaluation" in path.relative_to(SOURCE_ROOT).parts:
            evaluation.append(path)
        else:
            assistant.append(path)
    return {"assistant_code_sha256": _tree_sha256(assistant, SOURCE_ROOT),
            "evaluation_code_sha256": _tree_sha256(evaluation, SOURCE_ROOT)}


def corpus_fingerprint(documents_root: Path) -> dict:
    files = [path for path in documents_root.rglob("*") if path.is_file()]
    return {"documents": len(files), "corpus_sha256": _tree_sha256(files, documents_root)}


def prompt_fingerprints(generation_prompt_version: str) -> dict:
    generation_text = system_text(generation_prompt_version)
    return {"generation": {"version": generation_prompt_version, "sha256": sha256_text(generation_text)},
            "rewrite": {"version": ROUTER_PROMPT_VERSION, "sha256": sha256_text(ROUTER_SYSTEM_TEXT)},
            "answer_judge": {"version": ANSWER_JUDGE_VERSION, "sha256": sha256_text(ANSWER_JUDGE_SYSTEM)},
            "rewrite_judge": {"version": REWRITE_JUDGE_VERSION, "sha256": sha256_text(REWRITE_JUDGE_SYSTEM)}}


def index_state(index_settings: IndexSettings) -> dict:
    status = read_knowledge_base_status(index_settings)
    return {"available": status.available, "generation_id": status.generation_id,
            "documents": status.documents, "chunks": status.chunks, "published_at": status.published_at}


def integrity_snapshot(index_settings: IndexSettings, services: ApplicationServices) -> dict:
    """Cheap state compared after every case: corpus, active generation and model digest."""
    return {"corpus": corpus_fingerprint(index_settings.ingestion.documents)["corpus_sha256"],
            "active_generation": index_state(index_settings)["generation_id"],
            "generation_model_digest": services.answering.provider.identity.digest}


def effective_settings(services: ApplicationServices, evaluation: EvaluationSettings) -> dict:
    answering = services.answering
    retrieval = answering.retrieval
    reranker_settings = getattr(retrieval.scorer, "settings", None)
    return {"retrieval": retrieval.settings.model_dump(mode="json"),
            "reranker": reranker_settings.model_dump(mode="json") if reranker_settings is not None else None,
            "generation": answering.generation_settings.model_dump(mode="json"),
            "answering": answering.settings.model_dump(mode="json"),
            "memory": services.conversation.settings.model_dump(mode="json"),
            "evaluation": evaluation.model_dump(mode="json")}


def model_identities(services: ApplicationServices) -> dict:
    answering = services.answering
    embedding = answering.retrieval.provider.identity
    return {"generation": answering.provider.identity.model_dump(mode="json"),
            "embedding": embedding.model_dump(mode="json"),
            "embedding_fingerprint": embedding.fingerprint}


def freeze_fingerprint(manifest: dict) -> str:
    """Hash of the parts that must not change between an approved freeze and the held-out run."""
    frozen = {"code": manifest["code"], "prompts": manifest["prompts"], "settings": manifest["settings"],
              "models": manifest["models"], "index": manifest["index"], "corpus": manifest["corpus"]}
    return canonical_sha256(frozen)


def resource_snapshot(base_url: str) -> dict:
    """Model residency from Ollama and GPU memory from nvidia-smi, when available."""
    snapshot: dict[str, object] = {"captured_at": datetime.now(timezone.utc).isoformat()}
    try:
        response = httpx.get(base_url.rstrip("/") + "/api/ps", timeout=10)
        models = []
        for model in response.json().get("models", []):
            models.append({"name": model.get("name"), "size": model.get("size"), "size_vram": model.get("size_vram"),
                           "context_length": model.get("context_length")})
        snapshot["ollama_loaded_models"] = models
    except (httpx.HTTPError, ValueError) as error:
        snapshot["ollama_loaded_models"] = f"unavailable: {type(error).__name__}"
    executable = shutil.which("nvidia-smi")
    if executable is None:
        snapshot["gpu"] = "nvidia-smi not found"
        return snapshot
    query = [executable, "--query-gpu=name,memory.total,memory.used,utilization.gpu", "--format=csv,noheader,nounits"]
    try:
        completed = subprocess.run(query, capture_output=True, text=True, timeout=10, check=True)
        snapshot["gpu"] = completed.stdout.strip()
    except (OSError, subprocess.SubprocessError) as error:
        snapshot["gpu"] = f"unavailable: {type(error).__name__}"
    return snapshot
