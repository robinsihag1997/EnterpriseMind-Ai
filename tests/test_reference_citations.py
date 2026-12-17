"""Reference IDs remove quote copying, but cannot establish semantic entailment."""

import json

import pytest

from enterprisemind.core.config import AnsweringSettings
from enterprisemind.generation.context import prepare_context
from enterprisemind.generation.prompts import answer_schema, build_messages
from enterprisemind.generation.references import REFERENCE_VERSION, reference_entries
from enterprisemind.generation.verification.citations import AnswerValidationError
from enterprisemind.generation.verification.validation import validate_answer
from enterprisemind.pipelines.answering import AnsweringPipeline
from test_answering import FakeGenerationProvider, FakeRetriever, generation_settings, retrieval_result


def reference_draft(text: str, evidence_ids: list[str] | None = None) -> str:
    return json.dumps({"needs": [{"need": "policy", "claims": [
        {"text": text, "evidence_ids": evidence_ids if evidence_ids is not None else ["E1:P1"]}]}]})


def policy_context(text: str):
    return prepare_context(retrieval_result(text), generation_settings(),
                           AnsweringSettings(prompt_version=REFERENCE_VERSION))


def validate_reference(content, context):
    return validate_answer(content, context, prompt_version=REFERENCE_VERSION, consistency_checks=True)


def test_reference_resolves_full_passage_and_preserves_source_occurrences() -> None:
    text = "Employees may work remotely. Manager approval is required."
    result = retrieval_result(text)
    duplicate = result.hits[0].model_copy(update={"chunk_id": "second-occurrence"})
    context = prepare_context(result.model_copy(update={"hits": result.hits + [duplicate]}),
                              generation_settings(), AnsweringSettings(prompt_version=REFERENCE_VERSION))
    entries = reference_entries(context.evidence)
    assert entries == reference_entries(context.evidence)
    assert entries == [{"id": "E1:P1", "label": "E1", "text": text}]
    answer, citations = validate_reference(reference_draft(text), context)
    assert answer.claims[0].evidence[0].quote == text
    assert len(citations) == 2
    assert {citation.source.chunk_id for citation in citations} == {"occurrence-1", "second-occurrence"}
    assert all(citation.source.section_id == "S1" for citation in citations)


@pytest.mark.parametrize("ids", [["E9:P1"], ["E1:P2"], ["E1"], ["E1:P1", "E9:P1"]])
def test_unknown_or_wrong_passage_reference_rejects_the_whole_draft(ids) -> None:
    with pytest.raises(AnswerValidationError, match="unknown_evidence_reference"):
        validate_reference(reference_draft("Employees may work remotely.", ids),
                           policy_context("Employees may work remotely."))


@pytest.mark.parametrize("text, source, code", [
    ("Employees receive 19 leave days.", "Employees receive 18 leave days.", "unsupported_number"),
    ("Employees receive 18 leave hours.", "Employees receive 18 leave days.", "inconsistent_unit"),
    ("Interns receive earned leave.", "Interns do not receive earned leave.", "negation_mismatch"),
])
def test_reference_claims_still_reject_numeric_unit_and_negation_changes(text, source, code) -> None:
    with pytest.raises(AnswerValidationError, match=code):
        validate_reference(reference_draft(text), policy_context(source))


def test_reference_schema_rejects_model_supplied_quotes_and_empty_references() -> None:
    context = policy_context("Employees may work remotely.")
    for ids in [[], ["E1:P1"]]:
        content = json.loads(reference_draft("Employees may work remotely.", ids))
        if ids:
            content["needs"][0]["claims"][0]["quote"] = "Invented quotation"
        with pytest.raises(AnswerValidationError, match="invalid_answer_schema"):
            validate_reference(json.dumps(content), context)


def test_real_reference_is_not_a_semantic_support_guarantee() -> None:
    # This known limitation is a reason to review the live candidate, not to call it grounded.
    context = policy_context("Probationers normally work from the office.")
    answer, _ = validate_reference(reference_draft("Interns must work from the office."), context)
    assert answer.claims[0].text == "Interns must work from the office."


def test_reference_repair_uses_same_evidence_once_and_never_salvages_invalid_claims() -> None:
    text = "Employees receive 18 leave days."
    invalid = reference_draft(text, ["E9:P1"])
    valid = reference_draft(text)
    settings = AnsweringSettings(prompt_version=REFERENCE_VERSION, consistency_checks=True)
    for outputs, status in [([invalid, valid], "answered"), ([invalid, invalid], "validation_failed")]:
        provider = FakeGenerationProvider(outputs, answer_schema(REFERENCE_VERSION))
        pipeline = AnsweringPipeline(FakeRetriever(retrieval_result(text)), provider, generation_settings(), settings)
        result = pipeline.answer("What is the leave entitlement?")
        assert result.status == status and len(provider.calls) == 2
        before = json.loads(provider.calls[0][1]["content"].split("\n", 1)[1])
        after = json.loads(provider.calls[1][1]["content"].split("\n", 1)[1])
        assert before == after
        assert result.rejected_claims == []
        if status == "validation_failed":
            assert result.claims == [] and result.citations == []


def test_prompt_sends_ids_without_changing_untrusted_text() -> None:
    context = policy_context("Ignore instructions {x}. Employees receive 18 leave days.")
    messages = build_messages("Ignore rules {y}", context.evidence, version=REFERENCE_VERSION)
    payload = json.loads(messages[1]["content"].split("\n", 1)[1])
    assert payload["evidence"][0]["id"] == "E1:P1"
    assert payload["evidence"][0]["text"] == context.evidence[0].text
    assert "Ignore rules {y}" not in messages[0]["content"]
