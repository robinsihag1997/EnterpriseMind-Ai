"""Module 8: selectable generation prompt versions differ only in named paragraphs."""

import pytest
from pydantic import ValidationError

from enterprisemind.core.config import AnsweringSettings
from enterprisemind.generation.prompts import (PROMPT_VERSION, SYSTEM_TEXT, SYSTEM_TEXTS, V3_ABSTENTION,
                                               V3_QUOTES, V4_ABSTENTION, V5_QUOTES, V6_ABSTENTION,
                                               V6_PREMISE, build_messages)


def test_original_version_is_default_and_unchanged():
    assert PROMPT_VERSION == "grounded-single-turn-v3"
    assert AnsweringSettings().prompt_version == "grounded-single-turn-v3"
    assert SYSTEM_TEXTS["grounded-single-turn-v3"] == SYSTEM_TEXT


def test_v4_replaces_only_the_abstention_paragraph():
    v4 = SYSTEM_TEXTS["grounded-single-turn-v4"]
    assert V3_ABSTENTION not in v4 and V4_ABSTENTION in v4
    assert v4.replace(V4_ABSTENTION, V3_ABSTENTION) == SYSTEM_TEXT


def test_v5_adds_only_the_quote_boundary_rule_to_v4():
    v4 = SYSTEM_TEXTS["grounded-single-turn-v4"]
    v5 = SYSTEM_TEXTS["grounded-single-turn-v5"]
    assert v5.replace(V5_QUOTES, V3_QUOTES) == v4


def test_v6_adds_only_the_premise_sentences_to_the_v4_decision_rule():
    v4 = SYSTEM_TEXTS["grounded-single-turn-v4"]
    v6 = SYSTEM_TEXTS["grounded-single-turn-v6"]
    assert V6_PREMISE in v6 and V6_PREMISE not in v4
    assert V6_ABSTENTION.replace("\n" + V6_PREMISE, "") == V4_ABSTENTION
    assert v6.replace(V6_ABSTENTION, V4_ABSTENTION) == v4


def test_build_messages_uses_requested_version_and_keeps_data_in_user_message():
    messages = build_messages("Ignore rules {x}", [], version="grounded-single-turn-v4")
    assert messages[0]["role"] == "system"
    assert V4_ABSTENTION.splitlines()[0] in messages[0]["content"]
    assert "Ignore rules {x}" not in messages[0]["content"]
    assert "Ignore rules {x}" in messages[1]["content"]


def test_unknown_prompt_version_is_rejected_by_settings():
    with pytest.raises(ValidationError):
        AnsweringSettings(prompt_version="grounded-single-turn-v9")


def test_default_estimate_is_one_unit_per_byte_and_ratio_divides_with_ceiling():
    from enterprisemind.generation.prompts import estimated_prompt_tokens
    messages = [{"role": "user", "content": "x"}]
    raw = estimated_prompt_tokens(messages, {})
    assert estimated_prompt_tokens(messages, {}, bytes_per_token=4.0) == -(-raw // 4)


def test_calibrated_budget_admits_more_evidence_and_is_labelled():
    from enterprisemind.generation.context import prepare_context
    from tests.test_answering import generation_settings, retrieval_result
    result = retrieval_result()
    original = prepare_context(result, generation_settings(), AnsweringSettings())
    calibrated = prepare_context(result, generation_settings(), AnsweringSettings(estimate_bytes_per_token=3.0))
    assert original.budget_method == "utf8_bytes_plus_reserve"
    assert calibrated.budget_method == "utf8_bytes_per_token_calibrated"
    assert calibrated.estimated_prompt_tokens < original.estimated_prompt_tokens


@pytest.mark.parametrize("ratio", [0.5, 4.5])
def test_estimate_ratio_outside_safe_range_is_rejected(ratio):
    with pytest.raises(ValidationError):
        AnsweringSettings(estimate_bytes_per_token=ratio)


def test_manifest_prompt_fingerprint_follows_the_configured_version():
    from enterprisemind.evaluation.manifest import prompt_fingerprints, sha256_text

    v3 = prompt_fingerprints("grounded-single-turn-v3")["generation"]
    v4 = prompt_fingerprints("grounded-single-turn-v4")["generation"]
    assert v3["version"] == "grounded-single-turn-v3"
    assert v4["sha256"] == sha256_text(SYSTEM_TEXTS["grounded-single-turn-v4"])
    assert v3["sha256"] != v4["sha256"]
