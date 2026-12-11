"""Citation integrity checks; these do not establish semantic entailment."""

import unicodedata

from .models import AnswerDraft, PreparedContext, SourceCitation


class AnswerValidationError(ValueError):
    """Untrusted answer content failed structure/citation checks."""


def normalize_quote(text: str) -> str:
    """Normalize only Unicode composition and whitespace, preserving case/punctuation."""
    return " ".join(unicodedata.normalize("NFC", text).split())


def resolve_citations(draft: AnswerDraft, context: PreparedContext) -> list[SourceCitation]:
    """Resolve only cited evidence, retaining distinct source occurrences."""
    evidence = {item.label: item for item in context.evidence}
    citations: dict[tuple[str, str], SourceCitation] = {}
    for claim in draft.claims:
        for support in claim.evidence:
            item = evidence.get(support.label)
            if item is None:
                raise AnswerValidationError("unknown_evidence_label")
            normalized = normalize_quote(support.quote)
            if not normalized or normalized not in normalize_quote(item.text):
                raise AnswerValidationError("quotation_not_in_evidence")
            for source in item.sources:
                if source.generation_id != context.generation_id:
                    raise AnswerValidationError("citation_generation_mismatch")
                key = (item.label, source.chunk_id)
                previous = citations.get(key)
                if previous is None:
                    citations[key] = SourceCitation(label=item.label, source=source, quotations=[support.quote])
                elif support.quote not in previous.quotations:
                    citations[key] = previous.model_copy(update={"quotations": previous.quotations + [support.quote]})
    return list(citations.values())
