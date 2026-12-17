"""Evaluation workflow with explicit phase state: execute -> judge -> ragas -> report.

Every phase records its own state in the run manifest (``phases``). A run is reported as
COMPLETE only when execution, judging and RAGAS all completed; otherwise the report says
INCOMPLETE and keeps every planned case in its denominators.

Protected held-out rules:

* every phase runs the held-out gate (``freeze.check_held_out_gate``) before it opens the
  protected dataset or any stored protected output; execution recomputes the whole runtime,
  scoring phases recompute the evaluator section and check that the run was executed under the
  same approved freeze;
* execution needs all planned cases and all three modes; ``case_ids`` and raw capture are refused;
* an execution ledger (``held_out/execution_ledger.jsonl``) records every started protected
  execution before the dataset is opened, so the same approved freeze can never execute twice,
  even if scoring later fails; scoring resumes from stored executions without re-inference.

External effects (services, models, judge, RAGAS subprocess) come in through
``WorkflowDependencies`` so the whole workflow can be tested with synthetic data and fakes.
"""

from collections.abc import Callable
from contextlib import AbstractContextManager
from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
from pathlib import Path
import re

from enterprisemind.generation.models import CLAIM_STATUSES
from enterprisemind.evaluation.datasets.dataset import DatasetBundle, load_development_dataset, load_held_out_dataset
from enterprisemind.evaluation.execution.endpoints import require_loopback_url
from enterprisemind.evaluation.datasets.freeze import ApprovedFreeze, HeldOutAuthorization, check_held_out_gate, differences
from enterprisemind.evaluation.assessment.judge import JudgeFailure, judge_answer, judge_rewrite
from enterprisemind.evaluation.datasets.manifest import canonical_sha256
from enterprisemind.evaluation.assessment.ragas_export import ragas_samples
from enterprisemind.evaluation.reporting import append_jsonl, read_json, read_jsonl_strict, render_run_report, write_json
from enterprisemind.evaluation.execution.runner import EvaluationRunner, IntegrityGuard, RunIntegrityError, execution_order, verify_generation
from enterprisemind.evaluation.metrics.scoring import aggregate_mode, score_case

ALL_MODES = ("baseline", "hybrid", "reranked")
PHASES = ("execute", "judge", "ragas", "report")
RUN_NAME_SEGMENT = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
MAX_RUN_NAME_DEPTH = 2
LEDGER_FILE = "execution_ledger.jsonl"


class WorkflowError(RuntimeError):
    """The requested phase cannot run safely; nothing protected was opened or changed."""


def now_utc() -> datetime:
    return datetime.now(timezone.utc)


@dataclass(frozen=True)
class RunRequest:
    """What the operator asked for (parsed from the command line)."""

    split: str
    run_name: str
    phase: str = "all"
    modes: tuple[str, ...] = ALL_MODES
    case_ids: tuple[str, ...] | None = None
    capture_raw: bool = False
    freeze_manifest: Path | None = None
    confirmation: str | None = None
    command: str = ""


@dataclass(frozen=True)
class WorkflowDependencies:
    """Everything with an external effect; the CLI wires real objects, tests wire fakes."""

    repository_root: Path
    evaluation_root: Path
    output_root: Path
    retrieval_cutoffs: tuple[int, ...]
    endpoints: dict[str, str]
    open_services: Callable[[], AbstractContextManager]
    runtime_sections: Callable[[object], dict]
    evaluator_section: Callable[[], dict]
    describe_run: Callable[[object], dict]
    integrity_snapshot: Callable[[object], dict]
    warm_up: Callable[[object, list[str]], dict]
    judge_provider: Callable[[], object]
    run_ragas: Callable[[Path, Path, dict], None]
    clock: Callable[[], datetime] = field(default=now_utc)


# ----------------------------------------------------------------------------- request checks

def validate_run_name(run_name: str, split: str) -> Path:
    """Relative run path: safe segments only, no traversal; held-out runs use one segment."""
    if not isinstance(run_name, str) or not run_name or "\\" in run_name:
        raise WorkflowError("Run name must be a non-empty name using '/' between segments")
    segments = run_name.split("/")
    max_depth = 1 if split == "held_out" else MAX_RUN_NAME_DEPTH
    if len(segments) > max_depth:
        raise WorkflowError(f"Run name may have at most {max_depth} segment(s) for the {split} split")
    for segment in segments:
        if segment in (".", "..") or not RUN_NAME_SEGMENT.match(segment):
            raise WorkflowError("Run name segments must start with a letter or digit and use only "
                                "letters, digits, '.', '_' or '-'")
    return Path(*segments)


def run_directory(output_root: Path, split: str, run_name: str) -> Path:
    relative = validate_run_name(run_name, split)
    split_root = (output_root / split).resolve()
    run_dir = (split_root / relative).resolve()
    if not run_dir.is_relative_to(split_root) or run_dir == split_root:
        raise WorkflowError("Run directory must stay inside the split's output directory")
    return run_dir


def validate_request(request: RunRequest) -> None:
    """Refuse unsafe requests before any file, model or protected record is touched."""
    if request.split not in ("development", "held_out"):
        raise WorkflowError(f"Unknown split: {request.split}")
    if request.phase not in ("all",) + PHASES:
        raise WorkflowError(f"Unknown phase: {request.phase}")
    if not request.modes or len(set(request.modes)) != len(request.modes):
        raise WorkflowError("Modes must be a non-empty list without duplicates")
    for mode in request.modes:
        if mode not in ALL_MODES:
            raise WorkflowError(f"Unknown mode: {mode}")
    validate_run_name(request.run_name, request.split)
    if request.split != "held_out":
        return
    if request.case_ids:
        raise WorkflowError("The protected held-out run evaluates every planned case; --cases is not allowed")
    if request.capture_raw:
        raise WorkflowError("Raw response capture is not allowed for the held-out split")
    if tuple(request.modes) != ALL_MODES:
        raise WorkflowError("The protected held-out run needs all three modes: baseline, hybrid, reranked")
    if request.freeze_manifest is None or not request.confirmation:
        raise WorkflowError("Held-out phases need --freeze-manifest and --confirm-held-out")


def check_endpoints(endpoints: dict[str, str]) -> None:
    for purpose, url in endpoints.items():
        require_loopback_url(url, purpose)


# ----------------------------------------------------------------------------- matrix and manifest

def execution_key(question_id: str, mode: str) -> str:
    return f"{question_id}|{mode}"


def expected_keys(manifest: dict) -> list[str]:
    """Planned (case, mode) pairs in execution order."""
    if "expected_executions" in manifest:
        return list(manifest["expected_executions"])
    order = execution_order(list(manifest["case_ids"]), list(manifest["modes"]))
    return [execution_key(case_id, mode) for case_id, mode in order]


def validate_execution_matrix(executions: list[dict], expected: list[str], *, require_complete: bool) -> list[str]:
    """Reject duplicate or unplanned records; return the missing keys (an error when completeness is required)."""
    seen = set()
    planned = set(expected)
    for execution in executions:
        key = execution_key(execution["question_id"], execution["mode"])
        if key in seen:
            raise WorkflowError(f"Duplicate execution record: {key}")
        if key not in planned:
            raise WorkflowError(f"Unexpected execution record: {key}")
        seen.add(key)
    missing = [key for key in expected if key not in seen]
    if missing and require_complete:
        raise WorkflowError(f"Execution matrix is incomplete: {len(missing)} of {len(expected)} records missing")
    return missing


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _save(run_dir: Path, manifest: dict) -> None:
    write_json(run_dir / "manifest.json", manifest, overwrite=True)


def _authorization(request: RunRequest, dependencies: WorkflowDependencies, current_runtime: dict,
                   sections: tuple[str, ...]) -> HeldOutAuthorization:
    return HeldOutAuthorization(freeze_manifest=request.freeze_manifest, confirmation=request.confirmation or "",
                                current_runtime=current_runtime, repository_root=dependencies.repository_root,
                                sections=sections, now=dependencies.clock())


def _ledger_path(dependencies: WorkflowDependencies) -> Path:
    return dependencies.output_root / "held_out" / LEDGER_FILE


def _refuse_repeated_execution(dependencies: WorkflowDependencies, approved: ApprovedFreeze) -> None:
    for entry in read_jsonl_strict(_ledger_path(dependencies)):
        if entry.get("freeze_fingerprint") == approved.freeze_fingerprint:
            raise WorkflowError("A protected execution was already started for this approved freeze "
                                f"(run {entry.get('run_name')}); held-out inference is never repeated. "
                                "Resume scoring with --phase judge/ragas/report.")


# ----------------------------------------------------------------------------- execute

def execute(request: RunRequest, dependencies: WorkflowDependencies) -> Path:
    """Phase 1: run every planned case in every mode and store the results; returns the run folder.

    An existing run is never overwritten. A held-out run must first pass the freeze gate and
    may run only once.
    """
    run_dir = run_directory(dependencies.output_root, request.split, request.run_name)
    if (run_dir / "manifest.json").exists():
        raise WorkflowError(f"Run {request.run_name} already exists; executions are never overwritten")
    check_endpoints(dependencies.endpoints)
    with dependencies.open_services() as services:
        runtime = dependencies.runtime_sections(services)
        approved = None
        if request.split == "development":
            dataset = load_development_dataset(dependencies.evaluation_root)
        else:
            authorization = _authorization(request, dependencies, runtime, ("assistant", "evaluator", "data"))
            approved = check_held_out_gate(authorization, dependencies.evaluation_root)
            _refuse_repeated_execution(dependencies, approved)
            append_jsonl(_ledger_path(dependencies), {
                "freeze_fingerprint": approved.freeze_fingerprint, "manifest_sha256": approved.manifest_sha256,
                "run_name": request.run_name, "started_at": dependencies.clock().isoformat()})
            dataset = load_held_out_dataset(dependencies.evaluation_root, authorization)
        cases = _selected_cases(dataset, request.case_ids)
        manifest = _new_manifest(request, dependencies, services, runtime, dataset, cases, approved)
        write_json(run_dir / "manifest.json", manifest)
        manifest["warm_up"] = dependencies.warm_up(services, list(request.modes))
        _run_cases(request, dependencies, services, run_dir, manifest, cases)
    return run_dir


def _selected_cases(dataset: DatasetBundle, case_ids: tuple[str, ...] | None) -> list:
    if not case_ids:
        return list(dataset.inputs)
    chosen = []
    for case in dataset.inputs:
        if case.question_id in case_ids:
            chosen.append(case)
    found = {case.question_id for case in chosen}
    unknown = sorted(set(case_ids) - found)
    if unknown:
        raise WorkflowError(f"Unknown case IDs for this split: {unknown}")
    return chosen


def _new_manifest(request: RunRequest, dependencies: WorkflowDependencies, services, runtime: dict,
                  dataset: DatasetBundle, cases: list, approved: ApprovedFreeze | None) -> dict:
    """Create the run manifest: dataset fingerprint, runtime identities, case order and phase states."""
    case_ids = [case.question_id for case in cases]
    order = execution_order(case_ids, list(request.modes))
    manifest = {
        "workflow_version": "phased-v1", "run_name": request.run_name, "split": request.split,
        "created_at": dependencies.clock().isoformat(), "status": "running", "command": request.command,
        "modes": list(request.modes), "capture_raw_responses": request.capture_raw,
        "dataset": dataset.fingerprint, "case_ids": case_ids,
        "expected_executions": [execution_key(case_id, mode) for case_id, mode in order],
        "runtime": runtime, "runtime_sha256": canonical_sha256(runtime),
        "freeze": None,
        "phases": {"execute": {"status": "running"}, "judge": {"status": "not_started"},
                   "ragas": {"status": "not_started"}, "report": {"status": "not_started"}},
    }
    manifest.update(dependencies.describe_run(services))
    if approved is not None:
        manifest["freeze"] = {"freeze_fingerprint": approved.freeze_fingerprint,
                              "manifest_sha256": approved.manifest_sha256,
                              "approved_by": approved.approved_by, "approved_at": approved.approved_at}
        manifest["freeze_fingerprint"] = approved.freeze_fingerprint
    return manifest


def _run_cases(request: RunRequest, dependencies: WorkflowDependencies, services, run_dir: Path, manifest: dict,
               cases: list) -> None:
    """Sequential execution; the integrity guard runs after every case. Failure leaves the phase incomplete."""
    guard = IntegrityGuard(lambda: dependencies.integrity_snapshot(services))
    runner = EvaluationRunner(services.conversation, services.memory, capture_raw_responses=request.capture_raw)
    by_id = {case.question_id: case for case in cases}
    order = execution_order(list(by_id), list(request.modes))
    executions_path = run_dir / "executions.jsonl"
    try:
        for order_index, (case_id, mode) in enumerate(order):
            execution = runner.run_case(by_id[case_id], mode, order_index).to_json()
            verify_generation(execution, guard.initial["active_generation"])
            append_jsonl(executions_path, execution)
            guard.verify()
            print(f"[{order_index + 1}/{len(order)}] {case_id} {mode}: {_status(execution)}", flush=True)
    except RunIntegrityError as error:
        manifest["status"] = "invalid"
        manifest["phases"]["execute"] = {"status": "invalid", "reason": str(error)}
        _save(run_dir, manifest)
        raise
    except BaseException as error:
        manifest["status"] = "incomplete"
        manifest["phases"]["execute"] = {"status": "failed", "reason": type(error).__name__}
        _save(run_dir, manifest)
        raise
    executions = read_jsonl_strict(executions_path)
    validate_execution_matrix(executions, manifest["expected_executions"], require_complete=True)
    manifest["status"] = "executed"
    manifest["executed_at"] = dependencies.clock().isoformat()
    manifest["phases"]["execute"] = {"status": "complete", "records": len(executions),
                                     "executions_sha256": _file_sha256(executions_path)}
    _save(run_dir, manifest)


def _status(execution: dict) -> str:
    final_result = execution["requests"][-1]["result"]
    return final_result["status"] if final_result else "input_rejected"


# ----------------------------------------------------------------------------- scoring preconditions

@dataclass(frozen=True)
class ScoringContext:
    run_dir: Path
    manifest: dict
    executions: list[dict]
    references: dict


def scoring_context(request: RunRequest, dependencies: WorkflowDependencies) -> ScoringContext:
    """Checks shared by judge, ragas and report.

    For held-out runs the gate runs first, before the run manifest, stored executions or the
    protected references are read.
    """
    run_dir = run_directory(dependencies.output_root, request.split, request.run_name)
    evaluator = dependencies.evaluator_section()
    approved = None
    authorization = None
    if request.split == "held_out":
        authorization = _authorization(request, dependencies, {"evaluator": evaluator}, ("evaluator",))
        approved = check_held_out_gate(authorization, dependencies.evaluation_root)
    manifest_path = run_dir / "manifest.json"
    if not manifest_path.exists():
        raise WorkflowError(f"Run {request.run_name} has no manifest; execute must run first")
    manifest = read_json(manifest_path)
    _require_complete_execution(manifest, request.split)
    _require_same_evaluator(manifest, evaluator)
    if approved is not None:
        _require_executed_under(manifest, approved)
        dataset = load_held_out_dataset(dependencies.evaluation_root, authorization)
    else:
        if manifest.get("dataset", {}).get("split", "development") != "development":
            raise WorkflowError("Run is not a development run")
        dataset = load_development_dataset(dependencies.evaluation_root)
    if dataset.fingerprint["file_sha256"] != manifest["dataset"]["file_sha256"]:
        raise WorkflowError("Dataset changed since execution; refusing to score")
    executions_path = run_dir / "executions.jsonl"
    recorded_sha = manifest.get("phases", {}).get("execute", {}).get("executions_sha256")
    if recorded_sha is not None and _file_sha256(executions_path) != recorded_sha:
        raise WorkflowError("Stored executions differ from the recorded execution fingerprint")
    executions = read_jsonl_strict(executions_path)
    validate_execution_matrix(executions, expected_keys(manifest), require_complete=True)
    return ScoringContext(run_dir=run_dir, manifest=manifest, executions=executions, references=dataset.references)


def _require_complete_execution(manifest: dict, split: str) -> None:
    phases = manifest.get("phases")
    if phases is None:
        if split != "development" or manifest.get("status") not in ("executed", "complete"):
            raise WorkflowError("Run has no completed execution phase")
        return  # legacy development run (no phase records): accepted only for development
    if phases["execute"]["status"] != "complete":
        raise WorkflowError(f"Execution phase is {phases['execute']['status']}; scoring needs a complete execution")


def _require_same_evaluator(manifest: dict, evaluator: dict) -> None:
    recorded = manifest.get("runtime", {}).get("evaluator")
    if recorded is None:
        return  # legacy run: evaluator identity was not recorded, reported as a limitation
    changed = differences(recorded, evaluator, "evaluator.")
    if changed:
        raise WorkflowError("Evaluator configuration differs from the one recorded at execution: "
                            + ", ".join(changed[:12]))


def _require_executed_under(manifest: dict, approved: ApprovedFreeze) -> None:
    freeze = manifest.get("freeze") or {}
    if freeze.get("freeze_fingerprint") != approved.freeze_fingerprint:
        raise WorkflowError("Run was not executed under this approved freeze")
    if differences(approved.frozen["runtime"], manifest.get("runtime")):
        raise WorkflowError("Runtime recorded at execution differs from the approved frozen runtime")


# ----------------------------------------------------------------------------- judge

def judge_execution(provider, execution: dict, reference) -> dict:
    """Answer judge for answered finals; rewrite judge for conversational cases."""
    final = execution["requests"][-1]
    result = final.get("result")
    record: dict = {"answer": None, "rewrite": None}
    if result is not None and result["status"] in CLAIM_STATUSES:
        try:
            verdict, metadata = judge_answer(provider, question=reference.question,
                                             prior_user_turns=reference.prior_user_turns,
                                             reference_answer=reference.reference_answer,
                                             expected_behavior=reference.expected_behavior,
                                             claims=result["answer"]["claims"])
            record["answer"] = {"verdict": verdict.model_dump(), "metadata": metadata, "error": None}
        except JudgeFailure as error:
            record["answer"] = {"verdict": None, "metadata": None, "error": str(error)}
    if result is not None and reference.category == "conversational":
        try:
            verdict, metadata = judge_rewrite(provider, prior_user_turns=reference.prior_user_turns,
                                              follow_up=reference.question,
                                              standalone_question=result.get("effective_question"),
                                              reference_answer=reference.reference_answer)
            record["rewrite"] = {"verdict": verdict.model_dump(), "metadata": metadata, "error": None}
        except JudgeFailure as error:
            record["rewrite"] = {"verdict": None, "metadata": None, "error": str(error)}
    return record


def _stored_judgements(path: Path, expected: list[str], quarantine: bool = True) -> dict[str, dict]:
    stored = {}
    planned = set(expected)
    for record in read_jsonl_strict(path, quarantine_trailing_partial=quarantine):
        key = record.get("key")
        if key in stored:
            raise WorkflowError(f"Duplicate judgement record: {key}")
        if key not in planned:
            raise WorkflowError(f"Unexpected judgement record: {key}")
        stored[key] = record
    return stored


def judge(request: RunRequest, dependencies: WorkflowDependencies) -> dict:
    """Phase 2: score stored answers with the local rubric judge. Resumable: judged cases are skipped."""
    context = scoring_context(request, dependencies)
    check_endpoints({"judge": dependencies.endpoints["judge"]})
    path = context.run_dir / "judgements.jsonl"
    expected = expected_keys(context.manifest)
    stored = _stored_judgements(path, expected)
    provider = dependencies.judge_provider()
    try:
        for execution in context.executions:
            key = execution_key(execution["question_id"], execution["mode"])
            if key in stored:
                continue
            record = judge_execution(provider, execution, context.references[execution["question_id"]])
            record["key"] = key
            append_jsonl(path, record)
            stored[key] = record
            print(f"judged {key}", flush=True)
    finally:
        close = getattr(provider, "close", None)
        if callable(close):
            close()
    state = _judge_state(stored, expected)
    _record_phase(context, "judge", state)
    return state


def _judge_state(stored: dict[str, dict], expected: list[str]) -> dict:
    failed = 0
    for record in stored.values():
        for part in ("answer", "rewrite"):
            entry = record.get(part)
            if entry is not None and entry.get("error"):
                failed += 1
    missing = len(expected) - len(stored)
    return {"status": "complete" if missing == 0 else "incomplete", "expected": len(expected),
            "records": len(stored), "missing": missing, "evaluator_failed": failed}


def _record_phase(context: ScoringContext, phase: str, state: dict) -> None:
    manifest = context.manifest
    if "phases" not in manifest:
        return  # legacy manifest: phase states are written only to the derived aggregate
    manifest["phases"][phase] = state
    _save(context.run_dir, manifest)


# ----------------------------------------------------------------------------- RAGAS

def ragas_identity(manifest: dict, evaluator: dict) -> dict:
    """The evaluator identity RAGAS must use: frozen LLM and embedding, versions and metrics."""
    ragas = evaluator["ragas"]
    return {"installed_version": ragas["installed_version"], "python": ragas["python"], "llm": ragas["llm"],
            "embedding": ragas["embedding"], "metrics": ragas["metrics"],
            "run_runtime_sha256": manifest.get("runtime_sha256")}


def _ragas_input(context: ScoringContext) -> list[dict]:
    samples = []
    for execution in context.executions:
        samples.extend(ragas_samples(execution, context.references[execution["question_id"]]))
    return samples


def _prepare_ragas_input(context: ScoringContext) -> tuple[Path, list[str]]:
    """Write the sample file once; on resume it must equal the samples regenerated from executions."""
    samples = _ragas_input(context)
    input_path = context.run_dir / "ragas_input.jsonl"
    if input_path.exists():
        if read_jsonl_strict(input_path) != samples:
            raise WorkflowError("Stored RAGAS input differs from the samples derived from the executions")
    else:
        for sample in samples:
            append_jsonl(input_path, sample)
    return input_path, [sample["sample_id"] for sample in samples]


def _verify_ragas_sidecar(run_dir: Path, identity: dict) -> None:
    sidecar = run_dir / "ragas_evaluator.json"
    if sidecar.exists():
        if read_json(sidecar) != identity:
            raise WorkflowError("RAGAS evaluator identity differs from the one used for stored scores")
    else:
        write_json(sidecar, identity)


def stored_ragas_scores(path: Path, expected_ids: list[str], quarantine: bool = True) -> dict[str, dict]:
    stored = {}
    planned = set(expected_ids)
    for record in read_jsonl_strict(path, quarantine_trailing_partial=quarantine):
        sample_id = record.get("sample_id")
        if sample_id in stored:
            raise WorkflowError(f"Duplicate RAGAS record: {sample_id}")
        if sample_id not in planned:
            raise WorkflowError(f"Unexpected RAGAS record: {sample_id}")
        stored[sample_id] = record
    return stored


def ragas(request: RunRequest, dependencies: WorkflowDependencies) -> dict:
    """Phase 3: score stored answers with RAGAS in the separate evaluation environment."""
    context = scoring_context(request, dependencies)
    check_endpoints({"ragas": dependencies.endpoints["ragas"]})
    identity = ragas_identity(context.manifest, dependencies.evaluator_section())
    _verify_ragas_sidecar(context.run_dir, identity)
    input_path, expected_ids = _prepare_ragas_input(context)
    output_path = context.run_dir / "ragas_scores.jsonl"
    stored_ragas_scores(output_path, expected_ids)  # validates and quarantines a partial last line
    dependencies.run_ragas(input_path, output_path, identity)
    stored = stored_ragas_scores(output_path, expected_ids)
    failed = sum(1 for record in stored.values() if record.get("error") or record.get("value") is None)
    missing = len(expected_ids) - len(stored)
    state = {"status": "complete" if missing == 0 else "incomplete", "expected": len(expected_ids),
             "records": len(stored), "scored": len(stored) - failed, "evaluator_failed": failed, "missing": missing}
    _record_phase(context, "ragas", state)
    return state


# ----------------------------------------------------------------------------- report

def ragas_by_case(records: dict[str, dict]) -> dict[str, dict[str, dict]]:
    scores: dict[str, dict[str, dict]] = {}
    for sample_id, record in records.items():
        question_id, mode, metric = sample_id.split("|")
        scores.setdefault(execution_key(question_id, mode), {})[metric] = record
    return scores


def _usage_total(entries: list[dict | None], key: str) -> dict:
    """Sum of reported usage; entries without the value are counted as missing, not as zero."""
    total = 0
    reported = 0
    missing = 0
    for usage in entries:
        value = None if usage is None else usage.get(key)
        if value is None:
            missing += 1
        else:
            total += value
            reported += 1
    return {"total": total if reported else None, "reported": reported, "missing": missing}


def evaluator_usage(judgements: dict[str, dict], ragas_records: dict[str, dict]) -> dict:
    """Judge and RAGAS usage, kept apart from assistant tokens and latency."""
    judge_calls = 0
    judge_failures = 0
    usages = []
    for record in judgements.values():
        for part in ("answer", "rewrite"):
            entry = record.get(part)
            if entry is None:
                continue
            judge_calls += 1
            if entry.get("error"):
                judge_failures += 1
                continue
            usages.append((entry.get("metadata") or {}).get("usage"))
    failures = [record for record in ragas_records.values() if record.get("error")]
    ragas_usages = list(ragas_records.values())
    peaks = [record.get("max_prompt_tokens_per_call") for record in ragas_usages
             if record.get("max_prompt_tokens_per_call") is not None]
    return {"rubric_judge": {"calls": judge_calls, "failures": judge_failures,
                             "prompt_tokens": _usage_total(usages, "prompt_eval_count"),
                             "output_tokens": _usage_total(usages, "eval_count")},
            "ragas": {"samples": len(ragas_usages), "failures": len(failures),
                      "llm_calls": _usage_total(ragas_usages, "judge_calls"),
                      "prompt_tokens": _usage_total(ragas_usages, "judge_prompt_tokens"),
                      "output_tokens": _usage_total(ragas_usages, "judge_output_tokens"),
                      "max_prompt_tokens_per_call": max(peaks, default=None),
                      "failure_examples": [record["error"] for record in failures[:5]]}}


def planned_by_mode(manifest: dict, references: dict) -> dict[str, dict[str, str]]:
    planned: dict[str, dict[str, str]] = {}
    for key in expected_keys(manifest):
        question_id, mode = key.split("|")
        planned.setdefault(mode, {})[question_id] = references[question_id].category
    return planned


def score_run(context: ScoringContext, cutoffs: tuple[int, ...], *,
              quarantine: bool = True) -> tuple[list[dict], dict[str, dict], dict]:
    """Per-case scores and per-mode aggregates from stored files only (no model calls).

    ``quarantine=False`` reads historical outputs strictly and never modifies them.
    """
    expected = expected_keys(context.manifest)
    judgements = _stored_judgements(context.run_dir / "judgements.jsonl", expected, quarantine)
    expected_samples = [sample["sample_id"] for sample in _ragas_input(context)]
    ragas_records = stored_ragas_scores(context.run_dir / "ragas_scores.jsonl", expected_samples, quarantine)
    ragas_scores = ragas_by_case(ragas_records)
    cases = []
    by_mode: dict[str, list[dict]] = {}
    for execution in context.executions:
        key = execution_key(execution["question_id"], execution["mode"])
        judgement = judgements.get(key, {})
        case = score_case(execution, context.references[execution["question_id"]], judgement.get("answer"),
                          judgement.get("rewrite"), ragas_scores.get(key, {}), cutoffs)
        cases.append(case)
        by_mode.setdefault(execution["mode"], []).append(case)
    planned = planned_by_mode(context.manifest, context.references)
    aggregates = {}
    for mode in context.manifest["modes"]:
        aggregates[mode] = aggregate_mode(by_mode.get(mode, []), cutoffs, planned.get(mode, {}))
    return cases, aggregates, evaluator_usage(judgements, ragas_records)


def report(request: RunRequest, dependencies: WorkflowDependencies) -> str:
    """Phase 4: recompute per-case scores and aggregates from stored files and write the report."""
    context = scoring_context(request, dependencies)
    cases, aggregates, usage = score_run(context, dependencies.retrieval_cutoffs)
    case_scores_path = context.run_dir / "case_scores.jsonl"
    case_scores_path.unlink(missing_ok=True)  # derived file, regenerated from stored inputs
    for case in cases:
        append_jsonl(case_scores_path, case)
    manifest = context.manifest
    if "phases" in manifest:
        manifest["phases"]["report"] = {"status": "complete", "generated_at": dependencies.clock().isoformat()}
        _save(context.run_dir, manifest)
    text = render_run_report(manifest["run_name"], aggregates, manifest)
    text += "\nEvaluator usage (separate from assistant tokens/latency): " + str(usage) + "\n"
    write_json(context.run_dir / "aggregate.json",
               {"modes": aggregates, "evaluator_usage": usage, "phases": manifest.get("phases")}, overwrite=True)
    (context.run_dir / "report.md").write_text(text, encoding="utf-8")
    return text


# ----------------------------------------------------------------------------- orchestration

def run_evaluation(request: RunRequest, dependencies: WorkflowDependencies) -> None:
    """Run one phase, or all phases in order; a completed execution is reused, never repeated."""
    validate_request(request)
    phases = list(PHASES) if request.phase == "all" else [request.phase]
    for phase in phases:
        if phase == "execute":
            if request.phase == "all" and _execution_complete(request, dependencies):
                print("execute: already complete, reusing stored executions", flush=True)
                continue
            execute(request, dependencies)
        elif phase == "judge":
            judge(request, dependencies)
        elif phase == "ragas":
            ragas(request, dependencies)
        else:
            print(report(request, dependencies))


def _execution_complete(request: RunRequest, dependencies: WorkflowDependencies) -> bool:
    run_dir = run_directory(dependencies.output_root, request.split, request.run_name)
    manifest_path = run_dir / "manifest.json"
    if not manifest_path.exists():
        return False
    manifest = read_json(manifest_path)
    status = manifest.get("phases", {}).get("execute", {}).get("status")
    if status == "complete":
        return True
    raise WorkflowError(f"Run {request.run_name} exists with execution status {status}; it is never re-executed")
