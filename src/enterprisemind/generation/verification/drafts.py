"""Inspect a failed response for plain-text display, without turning it into an answer.

Only quotation-copying failures qualify. A structural, reference, consistency or safety
failure withholds the whole draft. Passing quotes never establish semantic support.
"""

import re

from pydantic import ValidationError

from enterprisemind.generation.models import Claim, NeedsAnswerDraft, PreparedContext, UnverifiedDraft
from enterprisemind.generation.prompts import NEEDS_BASED_VERSIONS, system_text
from enterprisemind.generation.verification.citations import (AnswerValidationError, correct_quote_labels,
                                                              resolve_citations)
from enterprisemind.generation.verification.consistency import check_consistency, first_error
from enterprisemind.generation.verification.validation import SOURCE_FILENAME, _check_claim_text

# Conservative display filters, not a general secret scanner or semantic safety classifier.
UNSAFE_DRAFT_TEXT = re.compile(
    r"```|`|<[^>]+>|[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]|"
    r"\b[a-z][a-z+.-]*://|\$\(|\$\{|"
    r"-----BEGIN [A-Z ]*PRIVATE KEY-----|\bsk-[A-Za-z0-9_-]{12,}|\bAKIA[A-Z0-9]{16}|"
    r"\b(?:password|api[_ -]?key|secret|access[_ -]?token)\s*[:=]\s*\S+|"
    r"(?:^|\n)\s*(?:python|powershell|cmd|bash|sh|curl|wget)\s+|"
    r"\b(?:rm|del|Remove-Item|Invoke-Expression)\s+[-/]",
    re.IGNORECASE,
)


def inspect_failed_draft(content: str, context: PreparedContext, *, question: str,
                         prompt_version: str) -> UnverifiedDraft | None:
    """Return all readable claims of one quotation-failed draft, or withhold it entirely.

    Parse before rendering, keep claim order and duplicates, and never expose model quotes,
    labels or raw JSON. Legacy/reference contracts fall back to evidence conservatively.
    """
    if prompt_version not in NEEDS_BASED_VERSIONS:
        return None
    try:
        draft = NeedsAnswerDraft.model_validate_json(content)
    except ValidationError:
        return None
    claims = []
    for need in draft.needs:
        for claim in need.claims:
            claims.append(Claim(text=claim.text, evidence=claim.evidence))
    if not claims:
        return None
    passed = 0
    for claim in claims:
        if not _safe_draft_text(claim.text, prompt_version):
            return None
        try:
            _check_claim_text(claim)
            corrected = correct_quote_labels([claim], context)
            if _claim_quotations_pass(corrected[0], context):
                passed += 1
            # Check all claims even when their quotation failed. Unknown labels already returned.
            if first_error(check_consistency(corrected, context, question)) is not None:
                return None
            if not _filenames_match_cited_passages(corrected[0], context):
                return None
        except AnswerValidationError:
            return None
    if passed == len(claims):
        return None  # Do not reinterpret an unrelated whole-draft failure as a quotation problem.
    return UnverifiedDraft(text="\n".join(claim.text for claim in claims),
                           quotation_checks_passed=passed, quotation_checks_total=len(claims))


def _filenames_match_cited_passages(claim: Claim, context: PreparedContext) -> bool:
    """An invented quotation cannot authorize a filename absent from the actual cited passages."""
    filenames = SOURCE_FILENAME.findall(claim.text)
    if not filenames:
        return True
    cited_labels = [support.label for support in claim.evidence]
    cited_text = []
    for item in context.evidence:
        if item.label in cited_labels:
            cited_text.append(item.text.casefold())
    for filename in filenames:
        if not any(filename.casefold() in text for text in cited_text):
            return False
    return True


def _claim_quotations_pass(claim: Claim, context: PreparedContext) -> bool:
    """Check every reference, including ones after an inexact quote in the same claim."""
    passed = True
    for support in claim.evidence:
        single_reference = claim.model_copy(update={"evidence": [support]})
        try:
            resolve_citations([single_reference], context)
        except AnswerValidationError as error:
            if str(error) != "quotation_not_in_evidence":
                raise
            passed = False
    return passed


def _safe_draft_text(text: str, prompt_version: str) -> bool:
    if UNSAFE_DRAFT_TEXT.search(text):
        return False
    normalized = " ".join(text.split())
    for line in system_text(prompt_version).splitlines():
        instruction = " ".join(line.split())
        if len(instruction) >= 40 and instruction in normalized:
            return False
    return True
