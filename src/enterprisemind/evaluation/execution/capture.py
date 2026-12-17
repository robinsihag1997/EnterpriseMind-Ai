"""Serialize one evaluated request: the application result plus its opt-in trace.

Stage lists keep chunk IDs, provenance units and scores; passage text is stored once per
chunk in ``passages``. Everything comes from the request's own ``RetrievalResult``; nothing
is fetched again, so the record cannot mix in a newer index generation.
"""

from enterprisemind.memory.models import ConversationResult
from enterprisemind.pipelines.support.tracing import RequestTrace
from enterprisemind.retrieval.models import RankedChunk


def _stage_entry(rank: int, chunk: RankedChunk) -> dict:
    return {
        "rank": rank,
        "chunk_id": chunk.chunk_id,
        "source_filename": chunk.metadata.get("source_filename"),
        "section_id": chunk.metadata.get("section_id"),
        "content_hash": chunk.metadata.get("content_hash"),
        "semantic_similarity": chunk.semantic_similarity,
        "keyword_score": chunk.keyword_score,
        "rrf_score": chunk.rrf_score,
        "reranker_score": chunk.reranker_score,
    }


def _ranked_list(chunks: list[RankedChunk], passages: dict[str, dict]) -> list[dict]:
    entries = []
    for position, chunk in enumerate(chunks, start=1):
        entries.append(_stage_entry(position, chunk))
        if chunk.chunk_id not in passages:
            passages[chunk.chunk_id] = {"text": chunk.text, "metadata": dict(chunk.metadata)}
    return entries


def _retrieval_record(trace: RequestTrace) -> dict | None:
    """Record every retrieval stage's ranking, storing each passage's text only once."""
    retrieval = trace.retrieval
    if retrieval is None:
        return None
    passages: dict[str, dict] = {}
    stages = {}
    for stage_name, chunks in retrieval.stages.items():
        stages[stage_name] = _ranked_list(chunks, passages)
    final = _ranked_list(retrieval.hits, passages)
    return {"question": retrieval.question, "mode": retrieval.mode, "generation_id": retrieval.generation_id,
            "embedding_fingerprint": retrieval.embedding_fingerprint, "stages": stages, "final": final,
            "passages": passages, "timings_seconds": dict(retrieval.timings_seconds),
            "reranker": retrieval.reranker}


def _history_record(trace: RequestTrace) -> list[dict] | None:
    if trace.history is None:
        return None
    entries = []
    for turn in trace.history:
        entries.append({"turn_index": turn.turn_index, "original_question": turn.original_question,
                        "standalone_question": turn.standalone_question, "answer_status": turn.answer_status,
                        "answer_text": turn.answer_text, "answer_omitted": turn.answer_omitted})
    return entries


def capture_request(turn_number: int, is_final: bool, result: ConversationResult, trace: RequestTrace,
                    elapsed_seconds: float) -> dict:
    """JSON-ready record of one request. ``elapsed_seconds`` is measured around ``ask``."""
    return {
        "turn_number": turn_number,
        "is_final": is_final,
        "result": result.model_dump(mode="json"),
        "history_supplied": _history_record(trace),
        "retrieval": _retrieval_record(trace),
        "raw_responses": list(trace.raw_responses) if trace.capture_raw_responses else None,
        "lock_wait_seconds": trace.lock_wait_seconds,
        "elapsed_seconds": elapsed_seconds,
    }
