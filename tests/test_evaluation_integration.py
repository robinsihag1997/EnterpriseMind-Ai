"""Opt-in real-model evaluation test: one development case through the real stack and judge.

Requires Ollama with the pinned models, the local cross-encoder and a published index.
"""

from pathlib import Path

import pytest

from enterprisemind.core.config import load_evaluation_settings, load_index_settings
from enterprisemind.evaluation.datasets.dataset import load_development_dataset
from enterprisemind.evaluation.assessment.judge import judge_answer
from enterprisemind.evaluation.datasets.manifest import integrity_snapshot
from enterprisemind.evaluation.execution.runner import EvaluationRunner, verify_generation
from enterprisemind.generation.ollama import create_generation_provider
from enterprisemind.services.factory import build_application_services

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config.yaml"


@pytest.mark.requires_models
def test_real_conversational_case_is_evaluated_without_mutating_state() -> None:
    dataset = load_development_dataset(ROOT / "data/evaluation")
    case = next(item for item in dataset.inputs if item.question_id == "NC-Q036")
    reference = dataset.references["NC-Q036"]
    index_settings = load_index_settings(CONFIG)
    with build_application_services(CONFIG) as services:
        before = integrity_snapshot(index_settings, services)
        execution = EvaluationRunner(services.conversation, services.memory).run_case(case, "reranked", 0)
        after = integrity_snapshot(index_settings, services)
    assert before == after
    assert len(execution.requests) == 2  # the earlier user turn ran through the real pipeline
    verify_generation(execution.to_json(), before["active_generation"])
    final = execution.final_request()
    assert final["history_supplied"] and final["retrieval"]["stages"]
    assert final["result"]["status"] in ("answered", "insufficient_evidence", "validation_failed",
                                         "clarification_needed", "rewrite_failed")
    if final["result"]["status"] == "answered":
        judge_provider = create_generation_provider(load_evaluation_settings(CONFIG).judge)
        try:
            verdict, metadata = judge_answer(judge_provider, question=reference.question,
                                             prior_user_turns=reference.prior_user_turns,
                                             reference_answer=reference.reference_answer,
                                             expected_behavior=reference.expected_behavior,
                                             claims=final["result"]["answer"]["claims"])
        finally:
            judge_provider.close()
        assert verdict.correctness in ("correct_complete", "partially_correct", "incorrect")
        assert metadata["digest"] == services.answering.provider.identity.digest
