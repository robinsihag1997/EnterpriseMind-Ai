"""Deterministic retrieval metrics over annotated relevance units.

Relevance unit: (source filename, section ID), taken from each case's
``expected_evidence``. A retrieved chunk is relevant when its own source and section match
an annotated unit. A document-level match alone is not relevant, and several chunks from
one annotated section count once for recall (distinct units), so recall cannot exceed 1.

The annotation lists the evidence an author judged necessary; it is not an exhaustive
passage-level relevance judgment. Metrics measure annotated evidence coverage.

Definitions (k = cut-off, ranked = units of the first results in order):
* Hit Rate@k: 1 if any of the first k items is relevant, else 0.
* MRR@k: 1 / rank of the first relevant item within the first k, else 0.
* Precision@k: relevant items among the first k divided by k (fixed denominator, so a
  list shorter than k is penalized; an empty list scores 0).
* Recall@k: distinct relevant units among the first k divided by all annotated units.
Cases without annotated units (unanswerable) are not applicable, never 0 or 1.
"""

from collections.abc import Iterable

RelevanceUnit = tuple[str, str]
# Stage name in the capture -> label used in reports. "final" is the answering context.
STAGES = ("semantic", "keyword", "fused", "reranked", "final")


def relevant_units(expected_evidence: Iterable) -> set[RelevanceUnit]:
    units = set()
    for evidence in expected_evidence:
        units.add((evidence.source, evidence.section_id))
    return units


def unit_of(entry: dict) -> RelevanceUnit | None:
    """The unit of one captured stage entry; None when provenance lacks a section."""
    source = entry.get("source_filename")
    section = entry.get("section_id")
    if source is None or section is None:
        return None
    return (source, section)


def hit_rate_at_k(ranked: list[RelevanceUnit | None], relevant: set[RelevanceUnit], k: int) -> float:
    for unit in ranked[:k]:
        if unit in relevant:
            return 1.0
    return 0.0


def reciprocal_rank_at_k(ranked: list[RelevanceUnit | None], relevant: set[RelevanceUnit], k: int) -> float:
    for position, unit in enumerate(ranked[:k], start=1):
        if unit in relevant:
            return 1.0 / position
    return 0.0


def precision_at_k(ranked: list[RelevanceUnit | None], relevant: set[RelevanceUnit], k: int) -> float:
    relevant_count = 0
    for unit in ranked[:k]:
        if unit in relevant:
            relevant_count += 1
    return relevant_count / k


def recall_at_k(ranked: list[RelevanceUnit | None], relevant: set[RelevanceUnit], k: int) -> float:
    """Share of annotated source sections found in the first k results, counting each once."""
    return unit_coverage(ranked[:k], relevant)


def unit_coverage(units: Iterable[RelevanceUnit | None], relevant: set[RelevanceUnit]) -> float:
    """Distinct annotated units present in ``units`` divided by all annotated units."""
    found = set()
    for unit in units:
        if unit in relevant:
            found.add(unit)
    return len(found) / len(relevant)


def source_coverage(sources: Iterable[str], expected_sources: Iterable[str]) -> float:
    """Expected documents present (any section) divided by expected documents (multi-source)."""
    expected = set(expected_sources)
    found = set(sources) & expected
    return len(found) / len(expected)


def stage_metrics(ranked: list[RelevanceUnit | None], relevant: set[RelevanceUnit], cutoffs: tuple[int, ...]) -> dict:
    scores = {}
    for k in cutoffs:
        scores[f"hit_rate@{k}"] = hit_rate_at_k(ranked, relevant, k)
        scores[f"mrr@{k}"] = reciprocal_rank_at_k(ranked, relevant, k)
        scores[f"precision@{k}"] = precision_at_k(ranked, relevant, k)
        scores[f"recall@{k}"] = recall_at_k(ranked, relevant, k)
    return scores


def case_retrieval_metrics(request: dict, expected_evidence: Iterable, expected_sources: Iterable[str],
                           cutoffs: tuple[int, ...] = (5, 10)) -> dict:
    """Metrics for one final request. Returns {"applicable": False} for unanswerable cases.

    Stages that the mode did not run (keyword in baseline) are absent, not zero. A request
    that never reached retrieval (rewrite failure, clarification) has ``retrieved: False``
    and no scores; reports count it separately instead of averaging an invented value.
    """
    relevant = relevant_units(expected_evidence)
    if not relevant:
        return {"applicable": False}
    retrieval = request.get("retrieval")
    if retrieval is None:
        return {"applicable": True, "retrieved": False, "stages": {}}
    stages = {}
    for stage_name in STAGES:
        entries = retrieval["final"] if stage_name == "final" else retrieval["stages"].get(stage_name)
        if entries is None:
            continue
        ranked = [unit_of(entry) for entry in entries]
        stages[stage_name] = stage_metrics(ranked, relevant, cutoffs)
    final_units = [unit_of(entry) for entry in retrieval["final"]]
    final_sources = [entry["source_filename"] for entry in retrieval["final"]]
    answer = request["result"].get("answer") or {}
    admitted_units = []
    cited_units = []
    for item in answer.get("retrieved", []):
        unit = (item["source_filename"], item["section_id"]) if item.get("section_id") else None
        if item["context_status"] == "admitted":
            admitted_units.append(unit)
        if item["cited"]:
            cited_units.append(unit)
    return {"applicable": True, "retrieved": True, "stages": stages,
            "final_coverage": unit_coverage(final_units, relevant),
            "admitted_coverage": unit_coverage(admitted_units, relevant),
            "cited_coverage": unit_coverage(cited_units, relevant),
            "source_coverage": source_coverage(final_sources, expected_sources),
            "multi_source": len(set(expected_sources)) > 1}
