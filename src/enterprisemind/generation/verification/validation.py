"""Check the model's answer before it is shown: structure, exact quotes and number errors.

``validate_answer`` is the hallucination guard of the answering pipeline:

1. Parse the JSON draft and derive the status from it (``_parse_needs``).
2. Reject claim text that contains its own citation markers, or file names its own quotes do not contain.
3. Resolve every quote against the evidence item it cites (``citations.resolve_citations``),
   after moving an exact quote with the wrong E-label to the one item that contains it.
4. Optionally reject reliably detected number, date, unit and negation errors (``consistency.py``).

A rejected draft is withheld in full. Partial answers represent unanswered needs, never
claims salvaged from an invalid draft.

An exact quote proves that the text exists in the evidence, not that it supports the claim.
"""

import re

from pydantic import ValidationError
from enterprisemind.generation.verification.citations import (AnswerValidationError, correct_quote_labels,
                                                              normalize_quote, resolve_citations)
from enterprisemind.generation.verification.consistency import check_consistency, first_error, has_unseen_number
from enterprisemind.generation.models import (MAX_UNRESOLVED_CHARACTERS, Claim, NeedsAnswerDraft,
                                             PreparedContext, SourceCitation, ValidatedAnswer)
from enterprisemind.generation.prompts import NEEDS_BASED_VERSIONS
from enterprisemind.generation.references import REFERENCE_VERSION, resolve_reference_draft

INSUFFICIENT_MESSAGE = "The supplied company evidence is insufficient to answer this question."
# Describes this answer only. The documents may still cover a topic the model listed here.
UNCOVERED_HEADING = "Topics not covered in this answer:"
# Refers to the passages retrieved for this question, never to the whole document collection.
NOT_FOUND_HEADING = "Not found in the passages used for this question:"
# Replaces listed topics that could read as statements about company policy.
UNCOVERED_QUALIFICATION = ("This answer may not cover everything you asked. "
                           "Check the cited documents or ask a more specific question.")
# Shown when claims of a rejected draft were withheld; the withheld text is never shown.
UNVERIFIED_NOTICE = "Some additional details could not be verified against the available evidence."
CITATION_MARKER = re.compile(r"\[E[^\]]*\]", flags=re.IGNORECASE)
SOURCE_FILENAME = re.compile(r"\b[\w.-]+\.(?:pdf|docx|txt)\b", flags=re.IGNORECASE)
# General English words that turn a topic into a statement ("interns are ...", "no steps ...").
NEGATION_WORDS = {"not", "no", "none", "never", "cannot", "nothing", "neither", "nor", "without"}
FINITE_VERBS = {"is", "are", "was", "were", "has", "have", "had", "do", "does", "did", "can", "could", "may",
                "might", "must", "shall", "should", "will", "would"}
# An information request may contain a verb: "Whether contractors need approval".
REQUEST_OPENERS = {"whether", "what", "which", "who", "how"}


def validate_answer(content: str, context: PreparedContext, *, question: str = "",
                    prompt_version: str | None = None,
                    consistency_checks: bool = False) -> tuple[ValidatedAnswer, list[SourceCitation]]:
    """Validate structure, quote integrity and reliable numeric errors, not truth or completeness."""
    if prompt_version == REFERENCE_VERSION:
        content = resolve_reference_draft(content, context)
    if prompt_version in NEEDS_BASED_VERSIONS or prompt_version == REFERENCE_VERSION:
        answer = _parse_needs(content, context, question)
    else:
        from enterprisemind.generation import legacy
        answer = legacy.parse_answer(content, context, question, prompt_version or legacy.PROMPT_VERSION)
    for claim in answer.claims:
        _check_claim_text(claim)
    answer = answer.model_copy(update={"claims": correct_quote_labels(answer.claims, context)})
    citations = resolve_citations(answer.claims, context)
    if not consistency_checks or not answer.claims:
        return answer, citations
    findings = check_consistency(answer.claims, context, question)
    error = first_error(findings)
    if error is not None:
        raise AnswerValidationError(error)
    return answer.model_copy(update={"consistency": findings}), citations


def _parse_needs(content: str, context: PreparedContext, question: str) -> ValidatedAnswer:
    """The status follows from which needs have claims, so it cannot contradict them."""
    try:
        draft = NeedsAnswerDraft.model_validate_json(content)
    except ValidationError as error:
        raise AnswerValidationError("invalid_answer_schema") from error
    claims = []
    seen_texts = set()
    unsupported_needs = []
    for item in draft.needs:
        if not item.claims:
            unsupported_needs.append(item.need)
        for claim in item.claims:
            if claim.text not in seen_texts:  # one rule can answer two needs; show it once
                seen_texts.add(claim.text)
                claims.append(Claim(text=claim.text, evidence=claim.evidence))
    status = "answered"
    if not claims:
        status = "insufficient_evidence"
    elif unsupported_needs:
        status = "partially_answered"
    topics = displayable_topics(unsupported_needs, context, question)
    return ValidatedAnswer(status=status, claims=claims, unresolved=topics,
                           unresolved_omitted=len(unsupported_needs) - len(topics))


def displayable_topics(entries: list[str], context: PreparedContext, question: str) -> list[str]:
    known_texts = [question] + [item.text for item in context.evidence]
    topics = []
    for entry in entries:
        topic = " ".join(entry.split())
        if _is_displayable_topic(topic, known_texts):
            topics.append(topic)
    return topics


def _is_displayable_topic(topic: str, known_texts: list[str]) -> bool:
    """Accept a short topic or information request, not a statement about company policy.

    This checks wording only. It cannot tell whether the documents cover the topic, and a
    statement without one of the listed words can pass.
    """
    if not topic or len(topic) > MAX_UNRESOLVED_CHARACTERS:
        return False
    if CITATION_MARKER.search(topic) or SOURCE_FILENAME.search(topic):
        return False
    if re.search(r"[.;:!?]\s", topic) or has_unseen_number(topic, known_texts):
        return False
    words = re.findall(r"[^\W\d_]+", re.sub(r"n['’]t\b", " not", topic.lower()))
    if not words or NEGATION_WORDS.intersection(words):
        return False
    return words[0] in REQUEST_OPENERS or not FINITE_VERBS.intersection(words)


def _check_claim_text(claim: Claim) -> None:
    """Reject claim text that is empty or contains citation markers or file names the model invented.

    Citations are added by the application from validated evidence, never written by the model.
    """
    # A claim must state something: text without any letter or digit ("[]", "-", "...") is
    # an empty answer dressed up with citations, never a grounded answer.
    if not re.search(r"[^\W_]", claim.text):
        raise AnswerValidationError("empty_claim")
    if CITATION_MARKER.search(claim.text):
        raise AnswerValidationError("model_generated_citation_marker")
    # A file name is allowed only where the claim's own quote names it ("rules are in leave_policy.pdf");
    # the quote itself is then verified against its evidence. Any other file name is the model's own.
    quoted = " ".join(normalize_quote(support.quote).casefold() for support in claim.evidence)
    for file_name in SOURCE_FILENAME.findall(claim.text):
        if file_name.casefold() not in quoted:
            raise AnswerValidationError("model_generated_source_filename")


def render_answer(draft: ValidatedAnswer) -> str:
    """Add citation markers and fixed wording in code; listed topics are uncited and not verified."""
    if draft.status == "insufficient_evidence":
        lines = [INSUFFICIENT_MESSAGE]
        if draft.unresolved:
            lines.append(NOT_FOUND_HEADING)
            lines.extend(f"- {topic}" for topic in draft.unresolved)
        return "\n".join(lines)
    lines = []
    for claim in draft.claims:
        labels = []
        for support in claim.evidence:
            if support.label not in labels:
                labels.append(support.label)
        markers = " ".join(f"[{label}]" for label in labels)
        lines.append(f"{claim.text.strip()} {markers}")
    if draft.unresolved:
        lines.append(UNCOVERED_HEADING)
        for topic in draft.unresolved:
            lines.append(f"- {topic}")
    if draft.unresolved_omitted:
        lines.append(UNCOVERED_QUALIFICATION)
    if draft.rejected_claims:
        lines.append(UNVERIFIED_NOTICE)
    return "\n".join(lines)
