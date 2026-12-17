"""Deterministic offline embedding provider and index-settings helpers for tests.

The fake uses feature hashing of lowercase words, so cosine similarity reflects word
overlap. It proves plumbing (caching, storage, publication), NOT model quality.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import shutil

from enterprisemind.core.config import IndexSettings, StorageSettings, load_index_settings
from enterprisemind.embeddings.base import EmbeddingIdentity, EmbeddingUnavailableError

ROOT = Path(__file__).resolve().parents[1]


class FakeEmbeddingProvider:
    """Counts calls like the real provider; can fail on a chosen embedding call."""

    def __init__(self, *, digest: str = "f" * 64, dimensions: int = 64, fail_on_call: int | None = None) -> None:
        self.identity = EmbeddingIdentity(
            provider="fake", model="fake-embed", model_digest=digest, dimensions=dimensions,
            document_prefix="search_document: ", query_prefix="search_query: ", input_preprocessing_version="fake-v1")
        self.fail_on_call = fail_on_call
        self.request_count = 0
        self.embedded_texts: list[str] = []

    def vector(self, text: str) -> list[float]:
        values = [0.0] * self.identity.dimensions
        tokens = re.findall(r"[a-z0-9]+", text.lower()) or ["empty"]
        for token in tokens:
            token_hash = int(hashlib.sha256(token.encode()).hexdigest()[:8], 16)
            bucket = token_hash % self.identity.dimensions
            values[bucket] += 1.0
        return values

    def _call(self) -> None:
        self.request_count += 1
        if self.fail_on_call is not None and self.request_count >= self.fail_on_call:
            raise EmbeddingUnavailableError("fake provider: simulated Ollama outage")

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self._call()
        self.embedded_texts.extend(texts)
        return [self.vector(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        self._call()
        return self.vector(text)


def corpus_copy(tmp_path: Path) -> Path:
    """Temporary copy of the canonical corpus; the original is never mutated."""
    destination = tmp_path / "documents"
    shutil.copytree(ROOT / "data/documents", destination)
    return destination


def index_settings(tmp_path: Path, documents: Path) -> IndexSettings:
    """Real config.yaml values with documents and all index storage redirected to tmp_path."""
    base = load_index_settings(ROOT / "config.yaml")
    ingestion = base.ingestion.model_copy(update={
        "documents": documents, "evaluation": tmp_path / "evaluation", "processed": tmp_path / "processed"})
    indexes = tmp_path / "indexes"
    storage = StorageSettings(indexes=indexes, metadata_db=indexes / "metadata.sqlite3",
                              embedding_cache_db=indexes / "embedding_cache.sqlite3",
                              chroma_path=indexes / "chroma", writer_lock=indexes / "writer.lock")
    return base.model_copy(update={"ingestion": ingestion, "storage": storage})


# --- generation/retrieval fakes for conversation tests -------------------------

from enterprisemind.generation.models import GenerationIdentity, GenerationResponse  # noqa: E402
from enterprisemind.retrieval.models import RankedChunk, RetrievalResult  # noqa: E402

FAKE_DIGEST = "a" * 64


def fake_generation_identity() -> GenerationIdentity:
    return GenerationIdentity(model="qwen2.5:7b", digest=FAKE_DIGEST, quantization="Q4_K_M", parameter_size="7.6B",
                              model_context_length=32768, configured_context_window=8192, temperature=0)


def intent_json(intent: str = "knowledge_search") -> str:
    """Stage 1 output (``IntentDraft``)."""
    return json.dumps({"intent": intent})


def understanding_json(follow_up: bool = False, questions: tuple[str, ...] = (), topic: str | None = None) -> str:
    """Stage 2 output (``UnderstandingDraft``). No questions means the model asks for clarification."""
    return json.dumps({"follow_up": follow_up, "topic": topic, "standalone_questions": list(questions)})


def earlier_questions(messages: list[dict[str, str]]) -> list[str]:
    """User messages between the system prompt and the latest message of a stage 2 prompt."""
    return [message["content"] for message in messages[1:-1] if message["role"] == "user"]


def rewrite_json(outcome: str = "rewritten", question: str = "") -> str | None:
    """Stage 2 output for a follow-up: rewritten / unchanged / clarification_needed."""
    if outcome == "rewritten":
        return understanding_json(True, (question,))
    if outcome == "unchanged":
        return None  # the provider then returns the user's own question as independent
    if outcome == "clarification_needed":
        return understanding_json(True)
    raise ValueError(f"Unknown outcome {outcome}")


class ScriptedGenerationProvider:
    """Returns scripted outputs per JSON schema title and records every call.

    * ``IntentDraft`` (stage 1) consumes ``intents``; the default is ``knowledge_search``.
    * ``UnderstandingDraft`` (stage 2) consumes ``rewrites``, but only when the prompt contains
      history, so a first question needs no script. A prompt without history (a first question,
      or the history-free second rewrite of a self-contained message) consumes ``alone_rewrites``.
      The default is an independent question with the user's own words.
    * ``AnswerDraft`` and ``NeedsAnswerDraft`` consume ``answers`` and have no default.

    An output may be a string (completed response), None (the default), an Exception (raised)
    or a full GenerationResponse (for example an unfinished ``done_reason``).
    """

    def __init__(self, rewrites: list | None = None, answers: list | None = None, *,
                 intents: list | None = None, alone_rewrites: list | None = None) -> None:
        self.outputs = {"IntentDraft": list(intents or []), "UnderstandingDraft": list(rewrites or []),
                        "AnswerDraft": list(answers or [])}
        self.alone_rewrites = list(alone_rewrites or [])
        self.calls: list[tuple[str, list[dict[str, str]]]] = []

    @property
    def identity(self) -> GenerationIdentity:
        return fake_generation_identity()

    def calls_for(self, title: str) -> list[list[dict[str, str]]]:
        return [messages for call_title, messages in self.calls if call_title == title]

    def _next_output(self, title: str, messages: list[dict[str, str]]):
        """Pick the next scripted reply for this schema; unscripted router calls get a neutral default."""
        if title == "NeedsAnswerDraft":  # the v8+ answer contract shares the answer script
            title = "AnswerDraft"
        remaining = self.outputs[title]
        if title == "AnswerDraft":
            if not remaining:
                raise AssertionError("Unexpected extra AnswerDraft generation call")
            return remaining.pop(0)
        output = None
        if remaining and (title == "IntentDraft" or earlier_questions(messages)):
            output = remaining.pop(0)
        elif title == "UnderstandingDraft" and self.alone_rewrites and not earlier_questions(messages):
            output = self.alone_rewrites.pop(0)
        if output is not None:
            return output
        if title == "IntentDraft":
            return intent_json()
        return understanding_json(questions=(messages[-1]["content"].split("\n", 1)[1],))

    def generate(self, messages: list[dict[str, str]], schema: dict) -> GenerationResponse:
        """Record the call and return the scripted reply (or raise the scripted exception)."""
        title = schema["title"]
        self.calls.append((title, messages))
        output = self._next_output(title, messages)
        if isinstance(output, Exception):
            raise output
        if isinstance(output, GenerationResponse):
            return output
        usage = {"prompt_eval_count": 50, "eval_count": 10}  # one routing call
        if title in ("AnswerDraft", "NeedsAnswerDraft"):
            usage = {"prompt_eval_count": 100, "eval_count": 40}
        return GenerationResponse(content=output, identity=fake_generation_identity(), done_reason="stop",
                                  usage=usage, timings_seconds={"wall": 0.01})


def policy_hit(chunk_id: str = "occurrence-1", text: str = "Passwords must contain at least 14 characters.",
               source: str = "security.pdf", **metadata_updates) -> RankedChunk:
    metadata = {"source_filename": source, "source_path": f"policies/{source}", "section_id": "S1",
                "section_heading": "Authentication", "page_number": 2}
    metadata.update(metadata_updates)
    return RankedChunk(chunk_id=chunk_id, text=text, metadata=metadata, semantic_rank=1, semantic_similarity=0.8)


class RecordingRetriever:
    """Returns fixed hits for every question and records (question, mode) per call."""

    def __init__(self, hits: list[RankedChunk] | None = None, generation_id: str = "generation-1") -> None:
        self.hits = hits if hits is not None else [policy_hit()]
        self.generation_id = generation_id
        self.calls: list[tuple[str, str]] = []

    def retrieve_documents(self, question: str, mode: str, *, pinned=None) -> RetrievalResult:
        self.calls.append((question, mode))
        return RetrievalResult(question=question, mode=mode, generation_id=self.generation_id,
                               embedding_fingerprint="fingerprint", hits=self.hits, stages={},
                               timings_seconds={"total": 0.01})


# Production rewrite prompt budget for the configured defaults: 8192 - 1024 output - 512 reserve.
REWRITE_BUDGET = 8192 - 1024 - 512
