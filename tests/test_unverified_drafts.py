"""Failed drafts stay unverified, display all their prose, and never enter memory as facts."""

import json

import pytest

from enterprisemind.core.config import AnsweringSettings
from enterprisemind.generation.context import prepare_context
from enterprisemind.generation.prompts import LATEST_ANSWER_PROMPT_VERSION, answer_schema, system_text
from enterprisemind.generation.verification.drafts import inspect_failed_draft
from enterprisemind.pipelines.answering import AnsweringPipeline
from test_answering import FakeGenerationProvider, FakeRetriever, generation_settings, needs_draft, retrieval_result

TEXT = "Employees receive 18 leave days. Manager approval is required. Interns do not receive earned leave."


def claim(text, quote, label="E1"):
    return {"text": text, "evidence": [{"label": label, "quote": quote}]}


VALID = claim("Employees receive 18 leave days.", "Employees receive 18 leave days.")
INEXACT = claim("Manager approval is required.", "Approval by the manager is required.")


def review(claims):
    context = prepare_context(retrieval_result(TEXT), generation_settings(), AnsweringSettings())
    return inspect_failed_draft(needs_draft(("leave", claims)), context, question="Leave rules?",
                                prompt_version=LATEST_ANSWER_PROMPT_VERSION)


def answering(outputs):
    settings = AnsweringSettings(prompt_version=LATEST_ANSWER_PROMPT_VERSION, consistency_checks=True)
    provider = FakeGenerationProvider(outputs, answer_schema(settings.prompt_version))
    return AnsweringPipeline(FakeRetriever(retrieval_result(TEXT)), provider, generation_settings(), settings)


def test_failed_draft_retains_all_claims_and_conditions_without_citation_markers() -> None:
    preview = review([VALID, INEXACT, VALID])
    assert preview.text.splitlines() == [VALID["text"], INEXACT["text"], VALID["text"]]
    assert preview.quotation_checks_passed == 2 and preview.quotation_checks_total == 3
    assert "[E1]" not in preview.text and INEXACT["evidence"][0]["quote"] not in preview.text


def test_a_claim_passes_only_when_every_required_quotation_passes() -> None:
    multiple = {"text": "Manager approval is required.", "evidence": VALID["evidence"] + INEXACT["evidence"]}
    preview = review([VALID, multiple])
    assert preview.quotation_checks_passed == 1 and preview.quotation_checks_total == 2


@pytest.mark.parametrize("unsafe", [
    claim("Employees receive 19 leave days.", "Employees receive 19 leave days."),
    claim("Interns receive earned leave.", "Interns receive earned leave."),
    claim("Employees receive 18 leave days.", "Employees receive 18 leave days.", "E99"),
    claim("Rules are in invented.pdf.", "Rules are in invented.pdf."),
    claim("<script>alert('injected')</script>", "made up"),
    claim("```python\nprint('injected')\n```", "made up"),
    claim("API_KEY=secret-placeholder", "made up"),
    claim("powershell Invoke-Expression bad", "made up"),
    claim(system_text(LATEST_ANSWER_PROMPT_VERSION), "made up"),
])
def test_unsafe_or_substantively_invalid_claim_withholds_the_whole_draft(unsafe) -> None:
    assert review([VALID, INEXACT, unsafe]) is None


def test_an_unknown_reference_after_an_inexact_quote_does_not_escape_checks() -> None:
    mixed = {"text": "Manager approval is required.", "evidence": INEXACT["evidence"] + [
        {"label": "E99", "quote": "Manager approval is required."}]}
    assert review([mixed]) is None


def test_invalid_schema_empty_claims_and_finished_only_drafts_fall_back() -> None:
    for content in ["not JSON", needs_draft(("leave", [])), '{"needs":[],"secret":"hidden"}']:
        context = prepare_context(retrieval_result(TEXT), generation_settings(), AnsweringSettings())
        assert inspect_failed_draft(content, context, question="Leave?",
                                    prompt_version=LATEST_ANSWER_PROMPT_VERSION) is None


@pytest.mark.parametrize("provider_name", ["ollama", "openai", "google", "anthropic", "openai_compatible"])
def test_failed_validation_keeps_one_last_draft_for_every_provider(provider_name) -> None:
    first = needs_draft(("leave", [VALID, INEXACT]))
    last = needs_draft(("leave", [INEXACT]))
    pipeline = answering([first, last])
    generate = pipeline.provider.generate

    def response_with_identity(messages, schema):
        response = generate(messages, schema)
        identity = response.identity.model_copy(update={"provider": provider_name})
        return response.model_copy(update={"identity": identity})

    pipeline.provider.generate = response_with_identity
    result = pipeline.answer("What are the leave rules?")
    assert result.status == "validation_failed" and result.claims == [] and result.citations == []
    assert result.unverified_draft.text == INEXACT["text"]
    assert result.unverified_draft.quotation_checks_total == 1
    assert result.unverified_draft.quotation_checks_passed == 0
    assert len(pipeline.provider.calls) == 2


def test_successful_repair_partial_and_insufficient_answers_have_no_preview() -> None:
    bad = needs_draft(("leave", [VALID, INEXACT]))
    for content, status in [
        (needs_draft(("leave", [VALID])), "answered"),
        (needs_draft(("leave", [VALID]), ("salary", [])), "partially_answered"),
        (needs_draft(("salary", [])), "insufficient_evidence"),
    ]:
        result = answering([bad, content]).answer("What are the rules?")
        assert result.status == status and result.unverified_draft is None


def test_a_parseable_first_draft_cannot_replace_a_malformed_last_draft() -> None:
    result = answering([needs_draft(("leave", [VALID, INEXACT])), "malformed"]).answer("Leave?")
    assert result.status == "validation_failed" and result.unverified_draft is None


def test_incomplete_or_failed_model_calls_never_expose_an_earlier_draft() -> None:
    from enterprisemind.generation.base import GenerationUnavailableError
    draft = needs_draft(("leave", [VALID, INEXACT]))
    result = answering([draft, GenerationUnavailableError("private error")]).answer("Leave?")
    assert result.status == "operational_error" and result.unverified_draft is None
    pipeline = answering([draft, draft])
    generate = pipeline.provider.generate
    pipeline.provider.generate = lambda messages, schema: generate(messages, schema).model_copy(
        update={"done_reason": "length"})
    assert pipeline.answer("Leave?").unverified_draft is None
