"""Deduplicate text, preserve every occurrence and admit whole ranked evidence groups."""

import json

from pydantic import ValidationError

from enterprisemind.core.config import AnsweringSettings, GenerationSettings
from enterprisemind.retrieval.models import RankedChunk, RetrievalResult
from .models import (AnswerDraft, EvidenceItem, EvidenceSource, PreparedContext, RetrievedEvidence,
                     SourceCitation)
from .prompts import build_messages, estimated_prompt_tokens


class ContextBudgetError(ValueError):
    """The question/instructions/output allowance cannot fit safely."""


class EvidenceProvenanceError(ValueError):
    """Retrieved evidence has missing, invalid or conflicting provenance (a data-integrity failure)."""


def _evidence_source(hit: RankedChunk, generation_id: str) -> EvidenceSource:
    """Copy trusted provenance; missing or wrongly typed metadata is a typed integrity error."""
    metadata = hit.metadata
    try:
        return EvidenceSource(chunk_id=hit.chunk_id, generation_id=generation_id,
                              source_filename=metadata["source_filename"], source_path=metadata["source_path"],
                              section_id=metadata.get("section_id"), section_heading=metadata.get("section_heading"),
                              page_number=metadata.get("page_number"), policy_id=metadata.get("policy_id"),
                              document_version=metadata.get("document_version"))
    except KeyError as error:
        raise EvidenceProvenanceError(f"Retrieved evidence lacks required provenance field {error}") from error
    except ValidationError as error:
        raise EvidenceProvenanceError("Retrieved evidence has invalid provenance metadata types") from error


def _group_evidence(result: RetrievalResult) -> list[EvidenceItem]:
    groups: dict[str, EvidenceItem] = {}
    occurrences: dict[str, tuple[str, dict]] = {}
    for hit in result.hits:
        previous = occurrences.get(hit.chunk_id)
        if previous is not None:
            if previous != (hit.text, hit.metadata):
                raise EvidenceProvenanceError("Conflicting retrieved occurrence identity")
            continue
        occurrences[hit.chunk_id] = (hit.text, hit.metadata)
        source = _evidence_source(hit, result.generation_id)
        group = groups.get(hit.text)
        if group is None:
            groups[hit.text] = EvidenceItem(label=f"E{len(groups) + 1}", text=hit.text, sources=[source])
        else:
            groups[hit.text] = group.model_copy(update={"sources": group.sources + [source]})
    return list(groups.values())


def prompt_token_budget(generation: GenerationSettings, settings: AnsweringSettings) -> int:
    """Estimated prompt units left after the output allowance and the framing reserve.

    Shared by answering and standalone rewriting so both use one conservative rule.
    """
    return generation.context_window - generation.output_tokens - settings.prompt_reserve_tokens


def _budget_method(bytes_per_token: float) -> str:
    if bytes_per_token == 1.0:
        return "utf8_bytes_plus_reserve"
    return "utf8_bytes_per_token_calibrated"


def prepare_context(result: RetrievalResult, generation: GenerationSettings,
                    settings: AnsweringSettings) -> PreparedContext:
    """Budget the larger repair prompt up front; never truncate a question or chunk."""
    schema = AnswerDraft.model_json_schema()
    available = prompt_token_budget(generation, settings)
    version = settings.prompt_version
    ratio = settings.estimate_bytes_per_token
    base_messages = build_messages(result.question, [], repair=True, version=version)
    base = estimated_prompt_tokens(base_messages, schema, bytes_per_token=ratio)
    if base > available:
        raise ContextBudgetError("Question and fixed prompt exceed context budget; shorten the question")
    selected: list[EvidenceItem] = []
    omitted = []
    estimated = base
    exhausted = False
    for group in _group_evidence(result):
        candidate = selected + [group]
        evidence_bytes = len(json.dumps([item.model_dump(mode="json") for item in candidate],
                                       ensure_ascii=False).encode("utf-8"))
        messages = build_messages(result.question, candidate, repair=True, version=version)
        prompt_tokens = estimated_prompt_tokens(messages, schema, bytes_per_token=ratio)
        if exhausted or evidence_bytes > settings.max_evidence_bytes or prompt_tokens > available:
            exhausted = True
            omitted.extend(source.chunk_id for source in group.sources)
        else:
            selected.append(group)
            estimated = prompt_tokens
    if result.hits and not selected:
        raise ContextBudgetError("No complete retrieved evidence group fits the context budget")
    return PreparedContext(generation_id=result.generation_id, evidence=selected,
                           omitted_chunk_ids=omitted, estimated_prompt_tokens=estimated,
                           budget_method=_budget_method(ratio))


def describe_retrieved_evidence(result: RetrievalResult, context: PreparedContext | None,
                                citations: list[SourceCitation]) -> list[RetrievedEvidence]:
    """One entry per distinct final retrieved occurrence, in retrieval order (M5-06).

    ``context`` is None when budgeting failed: every entry is then ``not_prepared``.
    Ranking is not changed; earlier stage scores are copied from the hit.
    """
    labels: dict[str, str] = {}
    if context is not None:
        for item in context.evidence:
            for source in item.sources:
                labels[source.chunk_id] = item.label
    cited_ids = set()
    for citation in citations:
        cited_ids.add(citation.source.chunk_id)
    described: list[RetrievedEvidence] = []
    seen: set[str] = set()
    for hit in result.hits:
        if hit.chunk_id in seen:
            continue
        seen.add(hit.chunk_id)
        source = _evidence_source(hit, result.generation_id)
        label = labels.get(hit.chunk_id)
        if context is None:
            status = "not_prepared"
        elif label is not None:
            status = "admitted"
        else:
            status = "omitted"
        described.append(RetrievedEvidence(
            rank=len(described) + 1, chunk_id=hit.chunk_id, generation_id=result.generation_id,
            source_filename=source.source_filename, source_path=source.source_path,
            section_id=source.section_id, page_number=source.page_number,
            context_status=status, evidence_label=label, cited=hit.chunk_id in cited_ids,
            semantic_rank=hit.semantic_rank, semantic_similarity=hit.semantic_similarity,
            keyword_rank=hit.keyword_rank, keyword_score=hit.keyword_score,
            rrf_score=hit.rrf_score, reranker_score=hit.reranker_score))
    return described
