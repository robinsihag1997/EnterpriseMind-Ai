"""Request-local references to whole policy passages, with quotes supplied by Python.

Keep each admitted passage together: splitting off a sentence can detach its conditions.
References establish source identity, never semantic support for a model-written claim.
"""

from pydantic import Field, ValidationError

from enterprisemind.generation.models import (MAX_UNRESOLVED_ITEMS, AnsweredNeed, EvidenceItem,
                                             FrozenModel, NeedsAnswerDraft, PreparedContext, QuotedClaim, Support)
from enterprisemind.generation.verification.citations import AnswerValidationError

# Experimental and unselected: the paired development check found condition omissions.
REFERENCE_VERSION = "grounded-reference-v1"


class ReferenceClaim(FrozenModel):
    evidence_ids: list[str] = Field(min_length=1)
    text: str = Field(min_length=1)


class ReferenceNeed(FrozenModel):
    need: str = Field(min_length=1)
    claims: list[ReferenceClaim]


class ReferenceAnswerDraft(FrozenModel):
    needs: list[ReferenceNeed] = Field(min_length=1, max_length=MAX_UNRESOLVED_ITEMS)


def reference_entries(evidence: list[EvidenceItem]) -> list[dict[str, str]]:
    """One stable ID per complete admitted passage (a paragraph group), in retrieval order.

    IDs are meaningful only inside this request. Never resolve them against another context.
    Passage boundaries remain those of the existing chunker; this does not repair truncated text.
    """
    entries = []
    for item in evidence:
        entries.append({"id": f"{item.label}:P1", "label": item.label, "text": item.text})
    return entries


def resolve_reference_draft(content: str, context: PreparedContext) -> str:
    """Convert reference claims to the existing quote contract, rejecting the entire invalid draft."""
    try:
        draft = ReferenceAnswerDraft.model_validate_json(content)
    except ValidationError as error:
        raise AnswerValidationError("invalid_answer_schema") from error
    references = {}
    for entry in reference_entries(context.evidence):
        if entry["id"] in references:
            raise AnswerValidationError("ambiguous_evidence_reference")
        references[entry["id"]] = entry
    needs = []
    for need in draft.needs:
        claims = []
        for claim in need.claims:
            supports = []
            for reference_id in dict.fromkeys(claim.evidence_ids):
                entry = references.get(reference_id)
                if entry is None or not entry["text"].strip():
                    raise AnswerValidationError("unknown_evidence_reference")
                supports.append(Support(label=entry["label"], quote=entry["text"]))
            claims.append(QuotedClaim(text=claim.text, evidence=supports))
        needs.append(AnsweredNeed(need=need.need, claims=claims))
    return NeedsAnswerDraft(needs=needs).model_dump_json()
