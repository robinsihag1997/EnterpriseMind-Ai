"""Phased evaluation workflow with synthetic datasets and fake providers only.

No test here opens the real protected held-out file, contacts a model or touches the real
corpus or index: every dataset, freeze manifest and output lives in ``tmp_path``.
"""

from contextlib import contextmanager
from dataclasses import replace
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import pytest

from enterprisemind.evaluation.execution.endpoints import UnsafeEndpointError
from enterprisemind.evaluation.datasets.freeze import HeldOutGateError
from enterprisemind.evaluation.datasets.manifest import corpus_fingerprint
from enterprisemind.evaluation.reporting import read_json, read_jsonl
from enterprisemind.evaluation.workflow import (RunRequest, WorkflowDependencies, WorkflowError, run_evaluation,
                                                validate_execution_matrix, validate_request, validate_run_name)
from enterprisemind.generation.base import GenerationResponse
from enterprisemind.pipelines.conversation import UnexpectedRequestError
from fakes import ROOT, fake_generation_identity
from freeze_fixtures import synthetic_runtime, write_freeze
from ui_fakes import answer_json, make_services, rewrite_json

PASSWORD_QUESTION = "What is the minimum password length?"
# The router rejects a rewrite that drops the user's own subject word ("long").
FOLLOW_UP_REWRITE = "How long must a password be?"


def record(question_id: str, split: str, category: str = "direct", **updates) -> dict:
    base = {"question_id": question_id, "category": category, "question": PASSWORD_QUESTION,
            "reference_answer": "Synthetic reference: 14 characters.", "expected_sources": ["security.pdf"],
            "expected_evidence": [{"source": "security.pdf", "section_id": "S1", "section_heading": "Authentication",
                                   "passage": "Passwords must contain at least 14 characters."}],
            "conversation_history": [], "is_answerable": True, "expected_behavior": "Answer from evidence.",
            "split": split}
    base.update(updates)
    return base


def conversational(question_id: str, split: str) -> dict:
    return record(question_id, split, "conversational", question="And how long must it be?",
                  conversation_history=[{"role": "user", "content": "Tell me about passwords."},
                                        {"role": "assistant", "content": "Synthetic authored answer."}])


def write_data(root: Path) -> Path:
    """Synthetic split: two development and two held-out cases (one conversational each)."""
    evaluation = root / "evaluation"
    (evaluation / "held_out").mkdir(parents=True)
    development = [record("NC-Q001", "development"), conversational("NC-Q005", "development")]
    held_out = [record("NC-Q002", "test"), conversational("NC-Q004", "test")]
    (evaluation / "development_dataset.json").write_text(json.dumps(development), encoding="utf-8")
    (evaluation / "held_out/test_dataset.json").write_text(json.dumps(held_out), encoding="utf-8")
    split = {"algorithm": "synthetic", "development": ["NC-Q001", "NC-Q005"], "test": ["NC-Q002", "NC-Q004"]}
    (evaluation / "split_manifest.json").write_text(json.dumps(split), encoding="utf-8")
    return evaluation


class FakeJudge:
    """Valid verdicts for every call; ``fail_after`` raises an unexpected error to simulate a crash."""

    def __init__(self, fail_after: int | None = None) -> None:
        self.calls = 0
        self.fail_after = fail_after
        self.closed = False

    def generate(self, messages: list[dict[str, str]], schema: dict) -> GenerationResponse:
        if self.fail_after is not None and self.calls >= self.fail_after:
            raise RuntimeError("judge process crashed")
        self.calls += 1
        if schema["title"] == "AnswerJudgement":
            content = {"correctness": "correct_complete", "missing_points": [], "incorrect_points": [],
                       "relevance": "relevant", "claim_support": [{"claim_number": 1, "verdict": "supported"}]}
        else:
            content = {"resolution": "resolved", "intent_preserved": True, "added_unrelated_constraint": False,
                       "perspective_changed": False}
        return GenerationResponse(content=json.dumps(content), identity=fake_generation_identity(),
                                  done_reason="stop", usage={"prompt_eval_count": 10}, timings_seconds={"wall": 0.0})

    def close(self) -> None:
        self.closed = True


class FakeRagas:
    """Writes one finite score per sample not yet scored; ``skip`` leaves samples missing."""

    def __init__(self, skip: int = 0) -> None:
        self.skip = skip
        self.calls = 0

    def __call__(self, input_path: Path, output_path: Path, identity: dict) -> None:
        self.calls += 1
        done = {item["sample_id"] for item in read_jsonl(output_path)}
        pending = [sample for sample in read_jsonl(input_path) if sample["sample_id"] not in done]
        with output_path.open("a", encoding="utf-8") as output:
            for sample in pending[self.skip:]:
                output.write(json.dumps({"sample_id": sample["sample_id"], "metric": sample["metric"], "value": 0.9,
                                         "error": None, "judge_calls": 1, "judge_prompt_tokens": None,
                                         "judge_output_tokens": None, "max_prompt_tokens_per_call": None}) + "\n")


class Harness:
    """Synthetic repository, dataset, approved freeze and fake dependencies in tmp_path."""

    def __init__(self, tmp_path: Path) -> None:
        self.tmp_path = tmp_path
        self.repository = tmp_path / "repo"
        self.evaluation = write_data(tmp_path)
        self.outputs = tmp_path / "outputs"
        self.services, self.assistant, _ = make_services(
            tmp_path, answers=[answer_json()] * 40, rewrites=[rewrite_json(question=FOLLOW_UP_REWRITE)] * 20)
        self.services_opened = 0
        self.judge = FakeJudge()
        self.ragas = FakeRagas()
        self.runtime = synthetic_runtime()
        self.freeze = tmp_path / "freeze.json"
        self.confirmation = write_freeze(self.freeze, self.repository, self.evaluation)

    @contextmanager
    def open_services(self):
        self.services_opened += 1
        yield self.services

    def dependencies(self, **updates) -> WorkflowDependencies:
        dependencies = WorkflowDependencies(
            repository_root=self.repository, evaluation_root=self.evaluation, output_root=self.outputs,
            retrieval_cutoffs=(5,),
            endpoints={"generation": "http://127.0.0.1:11434", "embeddings": "http://127.0.0.1:11434",
                       "judge": "http://127.0.0.1:11434", "ragas": "http://127.0.0.1:11434"},
            open_services=self.open_services, runtime_sections=lambda services: self.runtime,
            evaluator_section=lambda: self.runtime["evaluator"],
            describe_run=lambda services: {"index": {"generation_id": "generation-1"}},
            integrity_snapshot=lambda services: {"active_generation": "generation-1", "corpus": "c"},
            warm_up=lambda services, modes: {}, judge_provider=lambda: self.judge, run_ragas=self.ragas,
            clock=lambda: datetime(2026, 12, 9, 12, 0, tzinfo=timezone.utc))
        return replace(dependencies, **updates)

    def held_out(self, phase: str = "all", run_name: str = "final", **updates) -> RunRequest:
        request = RunRequest(split="held_out", run_name=run_name, phase=phase, freeze_manifest=self.freeze,
                             confirmation=self.confirmation)
        return replace(request, **updates)

    def assistant_calls(self) -> int:
        return len(self.assistant.calls)


@pytest.fixture
def harness(tmp_path: Path) -> Harness:
    return Harness(tmp_path)


def run_dir(harness: Harness, name: str = "final", split: str = "held_out") -> Path:
    return harness.outputs / split / name


def test_full_synthetic_held_out_workflow_completes_every_phase(harness: Harness) -> None:
    run_evaluation(harness.held_out(), harness.dependencies())
    manifest = read_json(run_dir(harness) / "manifest.json")
    for phase in ("execute", "judge", "ragas", "report"):
        assert manifest["phases"][phase]["status"] == "complete"
    assert manifest["phases"]["execute"]["records"] == 6  # 2 cases x 3 modes
    assert manifest["capture_raw_responses"] is False and manifest["freeze"]["approved_by"] == "reviewer"
    report = (run_dir(harness) / "report.md").read_text(encoding="utf-8")
    assert "Run status: COMPLETE." in report
    aggregate = read_json(run_dir(harness) / "aggregate.json")
    reranked = aggregate["modes"]["reranked"]
    assert reranked["planned_cases"] == 2 and reranked["executed_cases"] == 2 and reranked["missing_evaluations"] == 0
    assert reranked["end_to_end_success_planned"]["numerator"] == 2
    assert reranked["conversational"]["full_success"]["planned"] == 1
    assert len(read_jsonl(harness.outputs / "held_out" / "execution_ledger.jsonl")) == 1
    assert harness.judge.closed


def test_held_out_inference_is_never_repeated_for_the_same_freeze(harness: Harness) -> None:
    run_evaluation(harness.held_out(), harness.dependencies())
    calls = harness.assistant_calls()
    with pytest.raises(WorkflowError, match="already exists"):
        run_evaluation(harness.held_out(phase="execute"), harness.dependencies())
    with pytest.raises(WorkflowError, match="already started"):
        run_evaluation(harness.held_out(phase="execute", run_name="second"), harness.dependencies())
    run_evaluation(harness.held_out(), harness.dependencies())  # "all" reuses the complete execution and rescoring is safe
    assert harness.assistant_calls() == calls


def test_scoring_failure_resumes_without_reinference(harness: Harness) -> None:
    run_evaluation(harness.held_out(phase="execute"), harness.dependencies())
    calls = harness.assistant_calls()
    executions_sha = hashlib.sha256((run_dir(harness) / "executions.jsonl").read_bytes()).hexdigest()
    harness.judge = FakeJudge(fail_after=3)
    with pytest.raises(RuntimeError, match="crashed"):
        run_evaluation(harness.held_out(phase="judge"), harness.dependencies())
    partial = read_jsonl(run_dir(harness) / "judgements.jsonl")
    assert 0 < len(partial) < 6
    already_judged = 0
    for stored in partial:
        already_judged += sum(1 for part in ("answer", "rewrite") if stored[part] is not None)
    run_evaluation(harness.held_out(phase="report"), harness.dependencies())
    assert "INCOMPLETE" in (run_dir(harness) / "report.md").read_text(encoding="utf-8")
    harness.judge = FakeJudge()
    run_evaluation(harness.held_out(phase="judge"), harness.dependencies())
    assert len(read_jsonl(run_dir(harness) / "judgements.jsonl")) == 6
    assert harness.judge.calls == 9 - already_judged  # 3 direct + 3x2 conversational calls in total
    assert harness.assistant_calls() == calls
    assert hashlib.sha256((run_dir(harness) / "executions.jsonl").read_bytes()).hexdigest() == executions_sha
    assert read_json(run_dir(harness) / "manifest.json")["phases"]["judge"]["status"] == "complete"


def test_incomplete_ragas_scoring_is_reported_and_kept_in_denominators(harness: Harness) -> None:
    harness.ragas = FakeRagas(skip=1)
    run_evaluation(harness.held_out(), harness.dependencies())
    manifest = read_json(run_dir(harness) / "manifest.json")
    assert manifest["phases"]["ragas"]["status"] == "incomplete" and manifest["phases"]["ragas"]["missing"] == 1
    assert "INCOMPLETE (ragas=incomplete)" in (run_dir(harness) / "report.md").read_text(encoding="utf-8")
    aggregate = read_json(run_dir(harness) / "aggregate.json")
    missing = 0
    for mode in aggregate["modes"].values():
        for entry in mode["ragas"].values():
            missing += entry["states"]["missing"]
            assert entry["count"] + entry["missing"] == (entry["states"]["scored"] + entry["states"]["missing"]
                                                         + entry["states"]["evaluator_failed"])
    assert missing == 1
    usage = aggregate["evaluator_usage"]["ragas"]["prompt_tokens"]
    assert usage["total"] is None and usage["missing"] > 0  # missing usage is not reported as zero


class ReadSpy:
    """Records every file read through Path.read_bytes / read_text."""

    def __init__(self, monkeypatch) -> None:
        self.paths: list[Path] = []
        original_bytes = Path.read_bytes
        original_text = Path.read_text

        def read_bytes(path: Path) -> bytes:
            self.paths.append(Path(path).resolve())
            return original_bytes(path)

        def read_text(path: Path, *args, **kwargs) -> str:
            self.paths.append(Path(path).resolve())
            return original_text(path, *args, **kwargs)

        monkeypatch.setattr(Path, "read_bytes", read_bytes)
        monkeypatch.setattr(Path, "read_text", read_text)


@pytest.mark.parametrize("confirmation", ["0" * 64, ""])
def test_unauthorized_held_out_access_is_rejected_before_protected_reads(harness: Harness, monkeypatch,
                                                                       confirmation: str) -> None:
    spy = ReadSpy(monkeypatch)
    with pytest.raises((WorkflowError, HeldOutGateError)):
        run_evaluation(harness.held_out(confirmation=confirmation), harness.dependencies())
    protected = (harness.evaluation / "held_out" / "test_dataset.json").resolve()
    assert protected not in spy.paths
    assert harness.assistant_calls() == 0 and not (harness.outputs / "held_out" / "execution_ledger.jsonl").exists()


def test_scoring_phase_gate_runs_before_stored_protected_outputs_are_read(harness: Harness, monkeypatch) -> None:
    run_evaluation(harness.held_out(phase="execute"), harness.dependencies())
    spy = ReadSpy(monkeypatch)
    with pytest.raises(HeldOutGateError):
        run_evaluation(harness.held_out(phase="judge", confirmation="1" * 64), harness.dependencies())
    assert (run_dir(harness) / "executions.jsonl").resolve() not in spy.paths
    assert (run_dir(harness) / "manifest.json").resolve() not in spy.paths


def test_proposed_manifest_is_rejected(harness: Harness) -> None:
    confirmation = write_freeze(harness.freeze, harness.repository, harness.evaluation, status="proposed",
                                approved_by=None, approved_at=None)
    with pytest.raises(HeldOutGateError, match="not approved"):
        run_evaluation(harness.held_out(confirmation=confirmation), harness.dependencies())


def test_changed_runtime_blocks_execution_and_changed_evaluator_blocks_scoring(harness: Harness) -> None:
    harness.runtime = synthetic_runtime()
    harness.runtime["assistant"]["dependencies"]["requirements_txt_sha256"] = "9" * 64
    with pytest.raises(HeldOutGateError, match="assistant.dependencies"):
        run_evaluation(harness.held_out(phase="execute"), harness.dependencies())
    harness.runtime = synthetic_runtime()
    run_evaluation(harness.held_out(phase="execute"), harness.dependencies())
    harness.runtime = synthetic_runtime()
    harness.runtime["evaluator"]["ragas"]["llm"]["temperature"] = 0.7
    with pytest.raises(HeldOutGateError, match="evaluator.ragas.llm.temperature"):
        run_evaluation(harness.held_out(phase="judge"), harness.dependencies())


def test_development_scoring_refuses_a_changed_evaluator(harness: Harness) -> None:
    request = RunRequest(split="development", run_name="experiments/smoke", phase="execute")
    run_evaluation(request, harness.dependencies())
    harness.runtime = synthetic_runtime()
    harness.runtime["evaluator"]["settings"]["judge"]["name"] = "another-judge"
    with pytest.raises(WorkflowError, match="Evaluator configuration differs"):
        run_evaluation(replace(request, phase="judge"), harness.dependencies())


def test_tampered_or_duplicated_executions_are_rejected(harness: Harness) -> None:
    request = RunRequest(split="development", run_name="dev", phase="execute")
    run_evaluation(request, harness.dependencies())
    executions = run_dir(harness, "dev", "development") / "executions.jsonl"
    first_line = executions.read_text(encoding="utf-8").splitlines()[0]
    with executions.open("a", encoding="utf-8") as output:
        output.write(first_line + "\n")
    with pytest.raises(WorkflowError, match="differ from the recorded execution fingerprint"):
        run_evaluation(replace(request, phase="judge"), harness.dependencies())


def test_execution_matrix_validation() -> None:
    expected = ["NC-Q001|baseline", "NC-Q001|hybrid"]
    one = {"question_id": "NC-Q001", "mode": "baseline"}
    two = {"question_id": "NC-Q001", "mode": "hybrid"}
    assert validate_execution_matrix([one, two], expected, require_complete=True) == []
    assert validate_execution_matrix([one], expected, require_complete=False) == ["NC-Q001|hybrid"]
    with pytest.raises(WorkflowError, match="incomplete"):
        validate_execution_matrix([one], expected, require_complete=True)
    with pytest.raises(WorkflowError, match="Duplicate"):
        validate_execution_matrix([one, one, two], expected, require_complete=False)
    with pytest.raises(WorkflowError, match="Unexpected"):
        validate_execution_matrix([one, two, {"question_id": "NC-Q009", "mode": "baseline"}], expected,
                                  require_complete=False)


def test_failed_execution_is_never_reported_complete(harness: Harness) -> None:
    harness.services, harness.assistant, _ = make_services(
        harness.tmp_path, answers=[answer_json()] * 2, rewrites=[rewrite_json(question=FOLLOW_UP_REWRITE)] * 20)
    request = RunRequest(split="development", run_name="dev", phase="all")
    with pytest.raises(UnexpectedRequestError):  # the scripted assistant runs out of answers mid-run
        run_evaluation(request, harness.dependencies())
    manifest = read_json(run_dir(harness, "dev", "development") / "manifest.json")
    assert manifest["status"] == "incomplete" and manifest["phases"]["execute"]["status"] == "failed"
    with pytest.raises(WorkflowError, match="never re-executed"):
        run_evaluation(request, harness.dependencies())
    with pytest.raises(WorkflowError, match="complete execution"):
        run_evaluation(replace(request, phase="report"), harness.dependencies())


def test_partial_trailing_judgement_is_quarantined_and_redone(harness: Harness) -> None:
    request = RunRequest(split="development", run_name="dev", phase="execute")
    run_evaluation(request, harness.dependencies())
    judgements = run_dir(harness, "dev", "development") / "judgements.jsonl"
    judgements.write_text('{"key": "NC-Q001|baseline", "answer": {"verd', encoding="utf-8")  # interrupted write
    run_evaluation(replace(request, phase="judge"), harness.dependencies())
    assert len(read_jsonl(judgements)) == 6
    assert (judgements.parent / "judgements.jsonl.partial").exists()


@pytest.mark.parametrize("name, split", [
    ("../escape", "development"), ("a/../b", "development"), ("a/b/c", "development"), ("", "development"),
    ("a\\b", "development"), (".hidden", "development"), ("C:", "development"), ("/absolute", "development"),
    ("experiments/final", "held_out"),
])
def test_unsafe_run_names_are_rejected(name: str, split: str) -> None:
    with pytest.raises(WorkflowError):
        validate_run_name(name, split)


def test_safe_run_names_keep_experiment_subdirectories() -> None:
    assert validate_run_name("experiments/e4_context", "development") == Path("experiments", "e4_context")
    assert validate_run_name("final-2026.12", "held_out") == Path("final-2026.12")


@pytest.mark.parametrize("updates, message", [
    ({"capture_raw": True}, "Raw response capture"),
    ({"case_ids": ("NC-Q002",)}, "--cases"),
    ({"modes": ("reranked",)}, "all three modes"),
    ({"freeze_manifest": None}, "--freeze-manifest"),
])
def test_held_out_request_restrictions(harness: Harness, updates: dict, message: str) -> None:
    with pytest.raises(WorkflowError, match=message):
        validate_request(harness.held_out(**updates))


def test_non_loopback_endpoint_blocks_execution(harness: Harness) -> None:
    dependencies = harness.dependencies(endpoints={"generation": "http://127.0.0.1.attacker.test:11434",
                                                   "embeddings": "http://127.0.0.1:11434",
                                                   "judge": "http://127.0.0.1:11434",
                                                   "ragas": "http://127.0.0.1:11434"})
    with pytest.raises(UnsafeEndpointError):
        run_evaluation(RunRequest(split="development", run_name="dev", phase="execute"), dependencies)
    assert harness.services_opened == 0


def test_development_subset_keeps_planned_denominators(harness: Harness) -> None:
    request = RunRequest(split="development", run_name="experiments/subset", case_ids=("NC-Q001",),
                         modes=("reranked",))
    run_evaluation(request, harness.dependencies())
    aggregate = read_json(run_dir(harness, "experiments/subset", "development") / "aggregate.json")
    assert aggregate["modes"]["reranked"]["planned_cases"] == 1


def _tree_digest(root: Path) -> str:
    """Digest of public evaluation files; the protected held_out folder is deliberately not read."""
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*")):
        if path.is_file() and "held_out" not in path.relative_to(root).parts:
            digest.update(path.relative_to(root).as_posix().encode())
            digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def test_workflow_never_mutates_the_real_corpus_or_index(harness: Harness) -> None:
    documents_before = corpus_fingerprint(ROOT / "data/documents")
    metadata = ROOT / "data/indexes/metadata.sqlite3"
    metadata_before = hashlib.sha256(metadata.read_bytes()).hexdigest() if metadata.exists() else None
    evaluation_before = _tree_digest(ROOT / "data/evaluation")
    run_evaluation(harness.held_out(), harness.dependencies())
    assert corpus_fingerprint(ROOT / "data/documents") == documents_before
    assert (hashlib.sha256(metadata.read_bytes()).hexdigest() if metadata.exists() else None) == metadata_before
    assert _tree_digest(ROOT / "data/evaluation") == evaluation_before
