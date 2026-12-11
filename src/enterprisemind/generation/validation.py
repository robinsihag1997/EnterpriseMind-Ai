"""Parse model content and enforce answer/citation structure before display."""

import re

from pydantic import ValidationError
from .citations import AnswerValidationError, resolve_citations
from .models import AnswerDraft, PreparedContext, SourceCitation

INSUFFICIENT_MESSAGE = "The supplied company evidence is insufficient to answer this question."


def validate_answer(content: str, context: PreparedContext) -> tuple[AnswerDraft, list[SourceCitation]]:
    """Validate structure and quote integrity, not truth or complete factual entailment."""
    try:
        draft = AnswerDraft.model_validate_json(content)
    except ValidationError as error:
        raise AnswerValidationError("invalid_answer_schema") from error
    if draft.status == "insufficient_evidence":
        if draft.claims or not draft.reason.strip():
            raise AnswerValidationError("invalid_abstention_structure")
        return draft, []
    if not draft.claims or draft.reason.strip():
        raise AnswerValidationError("invalid_answered_structure")
    for claim in draft.claims:
        if not claim.text.strip():
            raise AnswerValidationError("empty_claim")
        if re.search(r"\[E[^\]]*\]", claim.text, flags=re.IGNORECASE):
            raise AnswerValidationError("model_generated_citation_marker")
        if re.search(r"\b[\w.-]+\.(?:pdf|docx|txt)\b", claim.text, flags=re.IGNORECASE):
            raise AnswerValidationError("model_generated_source_filename")
    return draft, resolve_citations(draft, context)


def render_answer(draft: AnswerDraft) -> str:
    """Add citation markers in code; no unvalidated independent answer text is displayed."""
    if draft.status == "insufficient_evidence":
        return INSUFFICIENT_MESSAGE
    lines = []
    for claim in draft.claims:
        labels = []
        for support in claim.evidence:
            if support.label not in labels:
                labels.append(support.label)
        markers = " ".join(f"[{label}]" for label in labels)
        lines.append(f"{claim.text.strip()} {markers}")
    return "\n".join(lines)
