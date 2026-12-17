"""Build citations from the model's quotes, and refuse quotes that are not in the evidence.

Each claim cites an evidence label (E1, E2, ...) and copies a quote. The quote must appear in that
evidence item word for word (only spaces may differ). A quote copied exactly but labelled with
the wrong E-label is moved to the one item that contains it (``correct_quote_labels``). The file
name, section and page shown to the user come from the application's own records, never from text
the model wrote. An exact quote
proves the text exists in the source, not that it answers the question.
"""

import logging
import unicodedata

from enterprisemind.generation.models import Claim, PreparedContext, SourceCitation, Support

logger = logging.getLogger(__name__)


class AnswerValidationError(ValueError):
    """Untrusted answer content failed structure/citation checks."""


def normalize_quote(text: str) -> str:
    """Normalize only Unicode composition and whitespace, preserving case/punctuation."""
    return " ".join(unicodedata.normalize("NFC", text).split())


def correct_quote_labels(claims: list[Claim], context: PreparedContext) -> list[Claim]:
    """Give each exact quote the label of the one evidence item that contains it.

    The model sometimes copies a quote word for word but writes a neighbouring E-label. The quote
    is never changed: only a label that names a real item which lacks the quote is replaced, and
    only when exactly one other item contains it. A quote found nowhere, or in several items,
    keeps its label and still fails in ``resolve_citations``.
    """
    corrected_claims = []
    for claim in claims:
        supports = []
        for support in claim.evidence:
            supports.append(_support_with_matching_label(support, context))
        corrected_claims.append(claim.model_copy(update={"evidence": supports}))
    return corrected_claims


def _support_with_matching_label(support: Support, context: PreparedContext) -> Support:
    """Fix a quote cited under the wrong evidence label when exactly one item contains it.

    The quote text itself is not changed, and it is still verified afterwards; any other
    case is returned unchanged so normal validation decides.
    """
    labels = [item.label for item in context.evidence]
    quote = normalize_quote(support.quote)
    if support.label not in labels or not quote:
        return support
    containing_labels = []
    for item in context.evidence:
        if quote in normalize_quote(item.text):
            containing_labels.append(item.label)
    if support.label in containing_labels or len(containing_labels) != 1:
        return support
    logger.info("quote moved from %s to %s, the only evidence item that contains it",
                support.label, containing_labels[0])
    return support.model_copy(update={"label": containing_labels[0]})


def resolve_citations(claims: list[Claim], context: PreparedContext) -> list[SourceCitation]:
    """Resolve only cited evidence, retaining distinct source occurrences."""
    evidence = {item.label: item for item in context.evidence}
    citations: dict[tuple[str, str], SourceCitation] = {}
    for claim in claims:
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
