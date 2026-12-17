"""Choose which retrieved passages go into the answer prompt.

1. Passages with identical text are merged into one evidence item (E1, E2, ...) that keeps every
   source, so each source can still be cited.
2. Items are added in rank order while the prompt stays within the model's context budget and
   the evidence size limit. A passage is added whole or not at all, never cut in the middle.
3. After the first item that does not fit, no later item is added, so the best passages win.
"""

import json

from pydantic import ValidationError

from enterprisemind.core.config import AnsweringSettings, GenerationSettings
from enterprisemind.retrieval.models import RankedChunk, RetrievalResult
from enterprisemind.generation.models import EvidenceItem, EvidenceSource, PreparedContext, RetrievedEvidence, SourceCitation
from enterprisemind.generation.prompts import (answer_schema, build_messages, calibrated_payload_tokens, estimated_prompt_tokens,
                      longest_repair_code, prompt_evidence)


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
    """Turn retrieved hits into labelled evidence items E1, E2, ... in ranking order.

    Identical text found in several files becomes one item listing every source, so the model
    reads it once but each citation keeps its full provenance. A chunk id that appears twice
    with different text or metadata means corrupted provenance and raises EvidenceProvenanceError.
    """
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


def _budget_method(settings: AnsweringSettings) -> str:
    if settings.context_budget_mode == "calibrated_payload":
        return "model_payload_calibrated"
    return "utf8_bytes_plus_reserve"


def _evidence_bytes(evidence: list[EvidenceItem], settings: AnsweringSettings) -> int:
    """Evidence size for the independent safety limit ``max_evidence_bytes``.

    Calibrated mode measures the evidence as sent to the model. The original mode also
    counts provenance that stays in the application.
    """
    if settings.context_budget_mode == "calibrated_payload":
        counted = prompt_evidence(evidence)
    else:
        counted = [item.model_dump(mode="json") for item in evidence]
    return len(json.dumps(counted, ensure_ascii=False).encode("utf-8"))


def _estimate_prompt(question: str, evidence: list[EvidenceItem], settings: AnsweringSettings) -> int:
    """Estimate the larger repair prompt, so a repair never needs a smaller context."""
    version = settings.prompt_version
    messages = build_messages(question, evidence, repair=True, version=version, repair_code=longest_repair_code())
    if settings.context_budget_mode == "calibrated_payload":
        return calibrated_payload_tokens(messages, letters_per_token=settings.calibrated_letters_per_token)
    return estimated_prompt_tokens(messages, answer_schema(version))


def prepare_context(result: RetrievalResult, generation: GenerationSettings,
                    settings: AnsweringSettings) -> PreparedContext:
    """Budget the larger repair prompt up front; never truncate a question or chunk."""
    available = prompt_token_budget(generation, settings)
    base = _estimate_prompt(result.question, [], settings)
    if base > available:
        raise ContextBudgetError("Question and fixed prompt exceed context budget; shorten the question")
    selected: list[EvidenceItem] = []
    omitted = []
    estimated = base
    budget_reached = False
    # Admit passages in rank order; after the first one that does not fit, admit nothing more.
    for evidence_item in _group_evidence(result):
        proposed = selected + [evidence_item]
        evidence_bytes = _evidence_bytes(proposed, settings)
        prompt_tokens = _estimate_prompt(result.question, proposed, settings)
        if budget_reached or evidence_bytes > settings.max_evidence_bytes or prompt_tokens > available:
            budget_reached = True
            for source in evidence_item.sources:
                omitted.append(source.chunk_id)
        else:
            selected.append(evidence_item)
            estimated = prompt_tokens
    if result.hits and not selected:
        raise ContextBudgetError("No complete retrieved evidence group fits the context budget")
    return PreparedContext(generation_id=result.generation_id, evidence=selected,
                           omitted_chunk_ids=omitted, estimated_prompt_tokens=estimated,
                           budget_method=_budget_method(settings),
                           evidence_bytes=_evidence_bytes(selected, settings))


def describe_retrieved_evidence(result: RetrievalResult, context: PreparedContext | None,
                                citations: list[SourceCitation]) -> list[RetrievedEvidence]:
    """One entry per retrieved passage, in retrieval order, for diagnostics and evaluation.

    ``context`` is None when preparing the context failed; every entry is then ``not_prepared``.
    The ranking is not changed; each passage's scores from earlier steps are copied as they are.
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
