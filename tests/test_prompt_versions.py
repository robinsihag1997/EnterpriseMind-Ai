"""Selectable generation prompt versions differ only in named paragraphs."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from enterprisemind.core.config import AnsweringSettings, load_answering_settings
from enterprisemind.generation.prompts import build_messages
from enterprisemind.generation.legacy import (PROMPT_VERSION, SYSTEM_TEXT, SYSTEM_TEXTS, V3_ABSTENTION, V3_QUOTES,
                                              V4_ABSTENTION, V5_QUOTES, V6_ABSTENTION, V6_PREMISE)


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
        AnsweringSettings(prompt_version="grounded-single-turn-v999")


def test_default_estimate_is_one_unit_per_byte():
    import json
    from enterprisemind.generation.prompts import estimated_prompt_tokens
    messages = [{"role": "user", "content": "x"}]
    expected = len(json.dumps({"messages": messages, "format": {}}).encode("utf-8"))
    assert estimated_prompt_tokens(messages, {}) == expected


def test_calibrated_payload_budget_estimates_fewer_tokens_and_is_labelled():
    from enterprisemind.generation.context import prepare_context
    from tests.test_answering import generation_settings, retrieval_result
    result = retrieval_result()
    original = prepare_context(result, generation_settings(), AnsweringSettings())
    calibrated = prepare_context(result, generation_settings(), AnsweringSettings(context_budget_mode="calibrated_payload"))
    assert original.budget_method == "utf8_bytes_plus_reserve"
    assert calibrated.budget_method == "model_payload_calibrated"
    assert calibrated.estimated_prompt_tokens < original.estimated_prompt_tokens
    assert [item.label for item in calibrated.evidence][:len(original.evidence)] == [
        item.label for item in original.evidence]


def test_removed_bytes_per_token_setting_is_rejected():
    with pytest.raises(ValidationError):
        AnsweringSettings(estimate_bytes_per_token=3.0)


def test_manifest_prompt_fingerprint_follows_the_configured_version():
    from enterprisemind.evaluation.datasets.manifest import prompt_fingerprints, sha256_text

    v3 = prompt_fingerprints("grounded-single-turn-v3")["generation"]
    v4 = prompt_fingerprints("grounded-single-turn-v4")["generation"]
    assert v3["version"] == "grounded-single-turn-v3"
    assert v4["sha256"] == sha256_text(SYSTEM_TEXTS["grounded-single-turn-v4"])
    assert v3["sha256"] != v4["sha256"]


def test_candidate_keeps_the_needs_schema_and_does_not_reduce_prompt_space():
    from enterprisemind.generation.prompts import LATEST_ANSWER_PROMPT_VERSION, REPAIR_HINTS, answer_schema, estimated_prompt_tokens

    config_path = Path(__file__).resolve().parents[1] / "config.yaml"
    _, settings = load_answering_settings(config_path)
    assert settings.prompt_version == LATEST_ANSWER_PROMPT_VERSION

    previous_version = "grounded-single-turn-v8"
    assert answer_schema(LATEST_ANSWER_PROMPT_VERSION) == answer_schema(previous_version)
    for code in [None, *REPAIR_HINTS]:
        before = build_messages("Fixture question?", [], version=previous_version,
                                repair=code is not None, repair_code=code)
        after = build_messages("Fixture question?", [], version=LATEST_ANSWER_PROMPT_VERSION,
                               repair=code is not None, repair_code=code)
        assert estimated_prompt_tokens(after, answer_schema(LATEST_ANSWER_PROMPT_VERSION)) <= estimated_prompt_tokens(
            before, answer_schema(previous_version))


def test_v8_and_v9_answer_prompts_are_preserved_exactly():
    """Earlier prompts stay selectable byte for byte, including v9's file-name repair hint."""
    from hashlib import sha256
    from enterprisemind.generation.prompts import system_text

    assert sha256(system_text("grounded-single-turn-v8").encode()).hexdigest() == (
        "278932380738b1708acec2068ce006ebf44d7e9a9833f0853c43d1f0d8f24e09")
    assert sha256(system_text("grounded-single-turn-v9").encode()).hexdigest() == (
        "874f61105f9886cce9ffaf5078dd55d757d90f7824673bf5f6ffd4f4cbad35c4")
    for version in ("grounded-single-turn-v9", "grounded-single-turn-v10"):
        repair = build_messages("Q?", [], version=version, repair=True, repair_code="model_generated_source_filename")
        assert "remove it, keep quotes and labels" in repair[0]["content"]
    v8_repair = build_messages("Q?", [], version="grounded-single-turn-v8", repair=True,
                               repair_code="model_generated_source_filename")
    assert "remove it" not in v8_repair[0]["content"]
