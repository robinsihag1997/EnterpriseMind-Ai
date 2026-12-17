"""Freeze fingerprint and the held-out gate that protects the final test questions.

Tuning uses only the development split. The held-out split may run only after a reviewer
approves a frozen configuration; any later change to code, prompts, settings, models, index or
corpus changes the fingerprint and closes the gate again.

The frozen fields have three parts:

* ``runtime``: what is recomputed from the live system before a protected run.
  - ``assistant``: assistant source digest, generation and rewrite prompts, effective
    application settings, model identities (generation, embedding; reranker revision is in the
    settings), Python version and application dependency digests.
  - ``evaluator``: evaluation source digest, entry points (``scripts/evaluate.py``,
    ``scripts/ragas_score.py``), judge prompts, evaluation settings, and the RAGAS environment
    (Python and installed RAGAS versions, dependency digests, LLM and embedding identities).
  - ``data``: corpus fingerprint, active index generation and identity, development dataset
    and split manifest digests.
* ``protected_dataset``: expected digests of the protected held-out file and split identity.
  These are SHA-256 digests only; no protected plaintext is stored.
* ``selected_development_run``: repository-relative path and SHA-256 of the selected
  development run manifest.

Machine-specific absolute paths are rewritten as ``repo:<relative path>`` (inside the
repository) or ``external:<file name>`` so the fingerprint describes behaviour, not a machine.
A fingerprint is an integrity check against accidental or unreviewed change. It is not proof
of authenticity: anyone who can edit the manifest and the code can recompute it.
"""

from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import re
import subprocess
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from enterprisemind.evaluation.assessment.judge import ANSWER_JUDGE_SYSTEM, ANSWER_JUDGE_VERSION, REWRITE_JUDGE_SYSTEM, REWRITE_JUDGE_VERSION
from enterprisemind.evaluation.datasets.manifest import (canonical_sha256, code_fingerprints, corpus_fingerprint, index_state, prompt_fingerprints,
                       sha256_text)

ENTRY_POINTS = ("scripts/evaluate.py", "scripts/ragas_score.py")
DEPENDENCY_MANIFESTS = ("requirements.txt", "requirements-eval.txt")
HEX64 = r"^[0-9a-f]{64}$"
WINDOWS_ABSOLUTE = re.compile(r"^[A-Za-z]:[\\/]")
EVALUATOR_PROBE = (
    "import hashlib, importlib.metadata as m, json, platform\n"
    "names = sorted({(d.metadata['Name'] or '').lower() + '==' + d.version for d in m.distributions()})\n"
    "print(json.dumps({'python': platform.python_version(), 'ragas': m.version('ragas'),\n"
    "                  'distributions': len(names),\n"
    "                  'distributions_sha256': hashlib.sha256('\\n'.join(names).encode()).hexdigest()}))\n"
)


class FreezeError(RuntimeError):
    """The frozen configuration could not be computed."""


class HeldOutGateError(PermissionError):
    """Held-out evaluation was requested without a valid approved freeze and confirmation."""


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def portable(value: object, root: Path) -> object:
    """Replace absolute paths with repository-relative or file-name-only markers (recursively)."""
    if isinstance(value, dict):
        converted = {}
        for key, item in value.items():
            converted[key] = portable(item, root)
        return converted
    if isinstance(value, (list, tuple)):
        return [portable(item, root) for item in value]
    if isinstance(value, str) and (WINDOWS_ABSOLUTE.match(value) or (value.startswith("/") and
                                                                      not value.startswith("//"))):
        path = Path(value)
        try:
            return "repo:" + path.resolve().relative_to(root.resolve()).as_posix()
        except ValueError:
            return "external:" + path.name
    return value


def installed_distributions() -> dict:
    """Digest of ``name==version`` for every distribution installed in this interpreter."""
    names = set()
    for distribution in importlib.metadata.distributions():
        names.add((distribution.metadata["Name"] or "").lower() + "==" + distribution.version)
    ordered = sorted(names)
    return {"distributions": len(ordered),
            "distributions_sha256": hashlib.sha256("\n".join(ordered).encode()).hexdigest()}


def evaluator_environment(ragas_python: Path) -> dict:
    """Actual Python, RAGAS version and dependency digest of the separate RAGAS interpreter."""
    if not ragas_python.exists():
        raise FreezeError(f"RAGAS interpreter not found: {ragas_python.name}")
    try:
        completed = subprocess.run([str(ragas_python), "-I", "-c", EVALUATOR_PROBE], capture_output=True,
                                   text=True, timeout=120, check=True)
        return json.loads(completed.stdout)
    except (OSError, subprocess.SubprocessError, ValueError) as error:
        raise FreezeError(f"Cannot inspect the RAGAS environment: {type(error).__name__}") from error


def assistant_section(services, root: Path) -> dict:
    """Assistant behaviour: code, prompts, effective settings, model identities, Python, dependencies."""
    answering = services.answering
    retrieval = answering.retrieval
    reranker = getattr(retrieval.scorer, "settings", None)
    embedding = getattr(retrieval.provider, "settings", None)
    settings = {"retrieval": retrieval.settings.model_dump(mode="json"),
                "reranker": reranker.model_dump(mode="json") if reranker is not None else None,
                "embedding": embedding.model_dump(mode="json") if embedding is not None else None,
                "generation": answering.generation_settings.model_dump(mode="json"),
                "answering": answering.settings.model_dump(mode="json"),
                "memory": services.conversation.settings.model_dump(mode="json")}
    prompts = prompt_fingerprints(answering.settings.prompt_version)
    embedding_identity = retrieval.provider.identity
    return {"code_sha256": code_fingerprints()["assistant_code_sha256"],
            "prompts": {"generation": prompts["generation"], "rewrite": prompts["rewrite"]},
            "settings": portable(settings, root),
            "models": {"generation": answering.provider.identity.model_dump(mode="json"),
                       "embedding": embedding_identity.model_dump(mode="json"),
                       "embedding_fingerprint": embedding_identity.fingerprint},
            "python": platform.python_version(),
            "dependencies": {"requirements_txt_sha256": file_sha256(root / DEPENDENCY_MANIFESTS[0]),
                             "installed": installed_distributions()}}


def evaluator_section(evaluation, root: Path, environment: dict, ragas_embedding: dict) -> dict:
    """Evaluation method: code, entry points, judge prompts, settings and the RAGAS evaluator identity."""
    entry_points = {}
    for relative in ENTRY_POINTS:
        entry_points[relative] = file_sha256(root / relative)
    judge = evaluation.judge
    return {"code_sha256": code_fingerprints()["evaluation_code_sha256"],
            "entry_points": entry_points,
            "prompts": {"answer_judge": {"version": ANSWER_JUDGE_VERSION, "sha256": sha256_text(ANSWER_JUDGE_SYSTEM)},
                        "rewrite_judge": {"version": REWRITE_JUDGE_VERSION, "sha256": sha256_text(REWRITE_JUDGE_SYSTEM)}},
            "settings": portable(evaluation.model_dump(mode="json"), root),
            "ragas": {"configured_version": evaluation.ragas.version, "installed_version": environment["ragas"],
                      "python": environment["python"],
                      "requirements_eval_sha256": file_sha256(root / DEPENDENCY_MANIFESTS[1]),
                      "installed": {"distributions": environment["distributions"],
                                    "distributions_sha256": environment["distributions_sha256"]},
                      "llm": {"model": judge.name, "digest": judge.expected_digest, "temperature": judge.temperature,
                              "context_window": judge.context_window, "output_tokens": judge.output_tokens},
                      "embedding": dict(ragas_embedding),
                      "metrics": list(evaluation.ragas.metrics)}}


def data_section(index_settings, development_fingerprint: dict, embedding_fingerprint: str) -> dict:
    index = index_state(index_settings)
    return {"corpus": corpus_fingerprint(index_settings.ingestion.documents),
            "index": {"generation_id": index["generation_id"], "documents": index["documents"],
                      "chunks": index["chunks"], "published_at": index["published_at"],
                      "embedding_fingerprint": embedding_fingerprint},
            "development_dataset": {key: development_fingerprint[key] for key in
                                    ("file_sha256", "split_manifest_sha256", "case_count", "case_ids_sha256")}}


def ragas_embedding_identity(assistant: dict) -> dict:
    """RAGAS answer relevancy uses the assistant's embedding model; pass it explicitly (no default)."""
    embedding = assistant["models"]["embedding"]
    return {"model": embedding["model"], "digest": embedding["model_digest"]}


def freeze_fingerprint_v2(frozen: dict) -> str:
    return canonical_sha256(frozen)


def differences(expected: object, actual: object, prefix: str = "") -> list[str]:
    """Dotted keys whose values differ (for actionable gate errors without printing values)."""
    if isinstance(expected, dict) and isinstance(actual, dict):
        changed = []
        for key in sorted(set(expected) | set(actual)):
            changed.extend(differences(expected.get(key), actual.get(key), f"{prefix}{key}."))
        return changed
    return [] if expected == actual else [prefix.rstrip(".") or "(root)"]


class StrictModel(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class RuntimeSections(StrictModel):
    assistant: dict
    evaluator: dict
    data: dict


class ProtectedDatasetIdentity(StrictModel):
    file: Literal["held_out/test_dataset.json"]
    file_sha256: str = Field(pattern=HEX64)
    split_manifest_sha256: str = Field(pattern=HEX64)
    case_count: int = Field(gt=0)
    case_ids_sha256: str = Field(pattern=HEX64)
    provenance: str = Field(min_length=1)


class SelectedRunIdentity(StrictModel):
    manifest_path: str = Field(min_length=1)
    manifest_sha256: str = Field(pattern=HEX64)


class FrozenFields(StrictModel):
    fingerprint_version: Literal["freeze-v2"]
    runtime: RuntimeSections
    protected_dataset: ProtectedDatasetIdentity
    selected_development_run: SelectedRunIdentity


class FreezeManifest(BaseModel):
    """Required gate fields; descriptive fields (results, conditions) are allowed but not trusted."""

    model_config = ConfigDict(frozen=True, extra="allow")
    status: Literal["proposed", "approved", "superseded"]
    approved_by: str | None
    approved_at: str | None
    freeze_fingerprint: str = Field(pattern=HEX64)
    frozen: FrozenFields


@dataclass(frozen=True)
class HeldOutAuthorization:
    """Explicit operator request for a protected run, plus the live state to compare.

    ``sections`` names the runtime parts recomputed live: all three before executing the
    assistant; only ``evaluator`` (and ``data``) for scoring phases, which do not run it.
    """

    freeze_manifest: Path
    confirmation: str
    current_runtime: dict
    repository_root: Path
    sections: tuple[str, ...] = ("assistant", "evaluator", "data")
    now: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


@dataclass(frozen=True)
class ApprovedFreeze:
    manifest_sha256: str
    freeze_fingerprint: str
    frozen: dict
    approved_by: str
    approved_at: str


def _approved_at(value: str | None, now: datetime) -> datetime:
    if not isinstance(value, str):
        raise HeldOutGateError("approved_at is not a valid ISO 8601 timestamp")
    try:
        moment = datetime.fromisoformat(value)
    except ValueError as error:
        raise HeldOutGateError("approved_at is not a valid ISO 8601 timestamp") from error
    if moment.tzinfo is None:
        raise HeldOutGateError("approved_at is not a valid ISO 8601 timestamp with a time zone")
    if moment > now:
        raise HeldOutGateError("approved_at is in the future")
    return moment


def _selected_manifest_matches(identity: dict, root: Path) -> None:
    relative = Path(identity["manifest_path"])
    if relative.is_absolute() or ".." in relative.parts:
        raise HeldOutGateError("Selected development manifest path must be repository-relative")
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()) or not path.is_file():
        raise HeldOutGateError("Selected development manifest not found")
    if file_sha256(path) != identity["manifest_sha256"]:
        raise HeldOutGateError("Selected development manifest differs from its recorded hash")


def _split_matches(identity: dict, evaluation_root: Path) -> list[str]:
    split_path = evaluation_root / "split_manifest.json"
    data = split_path.read_bytes()
    if hashlib.sha256(data).hexdigest() != identity["split_manifest_sha256"]:
        raise HeldOutGateError("Split manifest differs from the frozen protected split identity")
    test_ids = sorted(json.loads(data.decode("utf-8"))["test"])
    ids_digest = hashlib.sha256("\n".join(test_ids).encode("utf-8")).hexdigest()
    if len(test_ids) != identity["case_count"] or ids_digest != identity["case_ids_sha256"]:
        raise HeldOutGateError("Held-out case IDs differ from the frozen protected split identity")
    return test_ids


def check_held_out_gate(authorization: HeldOutAuthorization | None, evaluation_root: Path) -> ApprovedFreeze:
    """Every check runs before any protected file is opened; nothing protected is read here."""
    if authorization is None:
        raise HeldOutGateError("Held-out evaluation requires an approved freeze manifest and explicit confirmation")
    try:
        manifest_bytes = authorization.freeze_manifest.read_bytes()  # one snapshot: hash and parse the same bytes
    except OSError as error:
        raise HeldOutGateError("Freeze manifest not found") from error
    manifest_sha = hashlib.sha256(manifest_bytes).hexdigest()
    if authorization.confirmation != manifest_sha:
        raise HeldOutGateError("Confirmation must equal the freeze manifest SHA-256")
    try:
        raw = json.loads(manifest_bytes.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as error:
        raise HeldOutGateError("Freeze manifest is not valid JSON") from error
    try:
        manifest = FreezeManifest.model_validate(raw)
    except ValidationError as error:
        raise HeldOutGateError(f"Freeze manifest schema is invalid: {error.errors()[0]['loc']}") from error
    if manifest.status != "approved":
        raise HeldOutGateError("Freeze manifest is not approved")
    if not isinstance(manifest.approved_by, str) or not manifest.approved_by.strip():
        raise HeldOutGateError("Freeze manifest does not record who approved it")
    _approved_at(manifest.approved_at, authorization.now)
    frozen = raw["frozen"]
    if freeze_fingerprint_v2(frozen) != manifest.freeze_fingerprint:
        raise HeldOutGateError("Frozen fields do not reproduce the recorded freeze fingerprint (tampered)")
    changed = []
    for section in authorization.sections:
        changed.extend(differences(frozen["runtime"][section], authorization.current_runtime.get(section),
                                   f"{section}."))
    if changed:
        raise HeldOutGateError("Current configuration differs from the approved frozen configuration: "
                               + ", ".join(changed[:12]))
    _selected_manifest_matches(frozen["selected_development_run"], authorization.repository_root)
    _split_matches(frozen["protected_dataset"], evaluation_root)
    return ApprovedFreeze(manifest_sha256=manifest_sha, freeze_fingerprint=manifest.freeze_fingerprint,
                          frozen=frozen, approved_by=manifest.approved_by, approved_at=manifest.approved_at)
