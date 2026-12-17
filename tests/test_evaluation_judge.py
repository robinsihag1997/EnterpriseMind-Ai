"""Rubric judge: schema validation, failures as missing scores, and prompt separation."""

import json

import pytest

from enterprisemind.evaluation.assessment.judge import (AnswerJudgement, JudgeFailure, judge_answer, judge_rewrite,
                                             semantic_citation_correctness)
from enterprisemind.generation.base import GenerationUnavailableError
from enterprisemind.generation.models import GenerationResponse
from fakes import fake_generation_identity

CLAIMS = [{"text": "Passwords need 14 characters.", "evidence": [{"label": "E1", "quote": "at least 14 characters"}]},
          {"text": "MFA is mandatory.", "evidence": [{"label": "E1", "quote": "multi-factor authentication"}]}]


# Scripted judge model: returns the given outputs in order and records every prompt.
class JudgeProvider:
    def __init__(self, outputs: list) -> None:
        self.outputs = list(outputs)
        self.calls: list[list[dict]] = []

    @property
    def identity(self):
        return fake_generation_identity()

    def generate(self, messages, schema):
        self.calls.append(messages)
        output = self.outputs.pop(0)
        if isinstance(output, Exception):
            raise output
        if isinstance(output, GenerationResponse):
            return output
        return GenerationResponse(content=output, identity=fake_generation_identity(), done_reason="stop",
                                  usage={"prompt_eval_count": 300, "eval_count": 60})


def verdict(**updates) -> str:
    value = {"correctness": "partially_correct", "missing_points": ["Finance approval"], "incorrect_points": [],
             "relevance": "relevant", "claim_support": [{"claim_number": 1, "verdict": "supported"},
                                                         {"claim_number": 2, "verdict": "partially_supported"}]}
    value.update(updates)
    return json.dumps(value)


def ask_judge(provider) -> tuple[AnswerJudgement, dict]:
    return judge_answer(provider, question="Password rule?", prior_user_turns=(), reference_answer="REFERENCE TEXT",
                        expected_behavior="Answer from evidence.", claims=CLAIMS)


def test_valid_judgement_and_semantic_citation_correctness() -> None:
    provider = JudgeProvider([verdict()])
    judgement, metadata = ask_judge(provider)
    assert judgement.correctness == "partially_correct" and metadata["usage"]["prompt_eval_count"] == 300
    assert semantic_citation_correctness(judgement) == 0.5  # partial support does not count
    payload = provider.calls[0][1]["content"]
    assert "REFERENCE TEXT" in payload and "at least 14 characters" in payload


@pytest.mark.parametrize("output, code", [
    ("not json", "judge_output_invalid_schema"),
    (json.dumps({"correctness": "excellent"}), "judge_output_invalid_schema"),
    (verdict(claim_support=[{"claim_number": 1, "verdict": "supported"}]), "judge_claim_support_mismatch"),
    (GenerationUnavailableError("down"), "judge_call_failed"),
])
def test_judge_failures_raise_typed_errors(output, code: str) -> None:
    with pytest.raises(JudgeFailure, match=code):
        ask_judge(JudgeProvider([output]))


def test_unfinished_judge_output_is_a_failure() -> None:
    unfinished = GenerationResponse(content=verdict(), identity=fake_generation_identity(), done_reason="length")
    with pytest.raises(JudgeFailure, match="unfinished"):
        ask_judge(JudgeProvider([unfinished]))


def test_rewrite_judge_handles_a_missing_rewrite() -> None:
    provider = JudgeProvider([json.dumps({"resolution": "unresolved", "intent_preserved": False,
                                          "added_unrelated_constraint": False, "perspective_changed": False})])
    judgement, _ = judge_rewrite(provider, prior_user_turns=("Earlier?",), follow_up="And that?",
                                 standalone_question=None, reference_answer="Reference.")
    assert judgement.resolution == "unresolved"
    assert "no standalone question" in provider.calls[0][1]["content"]
