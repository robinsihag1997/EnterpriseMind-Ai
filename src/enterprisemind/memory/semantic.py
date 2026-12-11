"""RAM-only semantic memory using the existing query embedding convention."""

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
import math

from enterprisemind.embeddings.base import EmbeddingError, EmbeddingIdentity, EmbeddingProvider, validate_vectors
from .models import ConversationTurn, QuestionEmbedding


class ScopedQueryEmbeddings:
    """Reuse exact compatible query vectors within one serialized request, never across sessions."""

    def __init__(self, provider: EmbeddingProvider, max_entries: int) -> None:
        self.provider = provider
        self.max_entries = max_entries
        self._cache: dict[tuple[str, str], tuple[float, ...]] | None = None

    @property
    def identity(self) -> EmbeddingIdentity:
        return self.provider.identity

    @property
    def request_count(self) -> int:
        return self.provider.request_count

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self.provider.embed_documents(texts)

    def embed_query(self, text: str) -> list[float]:
        identity = self.identity
        key = (identity.fingerprint, text)
        if self._cache is not None and key in self._cache:
            return list(self._cache[key])
        vector = self.provider.embed_query(text)
        vector = validate_vectors([vector], expected_count=1, dimensions=identity.dimensions)[0]
        if self._cache is not None and len(self._cache) < self.max_entries:
            self._cache[key] = tuple(vector)
        return vector

    def remember(self, text: str, embedding: QuestionEmbedding) -> None:
        """Seed only this request from an exact, compatible question in this session's history."""
        identity = self.identity
        if self._cache is None or embedding.fingerprint != identity.fingerprint:
            return
        if len(self._cache) >= self.max_entries:
            return
        vector = validate_vectors([list(embedding.vector)], expected_count=1, dimensions=identity.dimensions)[0]
        self._cache[(identity.fingerprint, text)] = tuple(vector)

    @contextmanager
    def request_scope(self) -> Iterator[None]:
        if self._cache is not None:
            raise RuntimeError("Query embedding requests must be serialized")
        self._cache = {}
        try:
            yield
        finally:
            self._cache.clear()
            self._cache = None

    def close(self) -> None:
        close = getattr(self.provider, "close", None)
        if callable(close):
            close()


def cosine(first: tuple[float, ...], second: tuple[float, ...]) -> float | None:
    """Return a relevance signal only; invalid/incompatible vectors are ignored."""
    if not first or len(first) != len(second):
        return None
    dot = 0.0
    first_squared = 0.0
    second_squared = 0.0
    for first_value, second_value in zip(first, second):
        if not math.isfinite(first_value) or not math.isfinite(second_value):
            return None
        dot += first_value * second_value
        first_squared += first_value * first_value
        second_squared += second_value * second_value
    if first_squared == 0 or second_squared == 0:
        return None
    score = dot / math.sqrt(first_squared * second_squared)
    if not math.isfinite(score):
        return None
    return max(-1.0, min(1.0, score))


@dataclass
class SemanticSelection:
    initial: tuple[ConversationTurn, ...]
    priority: tuple[ConversationTurn, ...]
    recent_ids: list[int]
    semantic_ids: list[int] = field(default_factory=list)
    similarities: dict[int, float] = field(default_factory=dict)
    error: str | None = None


class SemanticMemory:
    """Embeds only new questions; old vectors live and expire with their turns."""

    def __init__(self, provider: EmbeddingProvider) -> None:
        self.provider = provider

    def question_embedding(self, question: str) -> QuestionEmbedding:
        identity = self.provider.identity
        vector = self.provider.embed_query(question)
        validated = validate_vectors([vector], expected_count=1, dimensions=identity.dimensions)[0]
        return QuestionEmbedding(fingerprint=identity.fingerprint, vector=tuple(validated))

    def select(self, question: str, turns: tuple[ConversationTurn, ...], recent_count: int,
               semantic_top_k: int) -> SemanticSelection:
        recent = list(reversed(turns[-recent_count:]))
        recent_ids = [turn.turn_index for turn in recent]
        scores = {}
        error = None
        try:
            if isinstance(self.provider, ScopedQueryEmbeddings):
                for turn in reversed(turns):
                    if turn.standalone_question == question and turn.semantic_embedding is not None:
                        self.provider.remember(question, turn.semantic_embedding)
                        break
            current = self.question_embedding(question)
            for turn in turns:
                stored = turn.semantic_embedding
                if stored is None or stored.fingerprint != current.fingerprint:
                    continue
                score = cosine(current.vector, stored.vector)
                if score is not None:
                    scores[turn.turn_index] = score
        except (EmbeddingError, OSError, ValueError) as exception:
            error = type(exception).__name__
        older = []
        for turn in turns:
            if turn.turn_index not in recent_ids and turn.turn_index in scores:
                older.append(turn)
        older.sort(key=lambda turn: (scores[turn.turn_index], turn.turn_index), reverse=True)
        selected = older[:semantic_top_k]
        # Keep the newest reference context first when prompt trimming is necessary.
        priority = recent[:1] + selected + recent[1:] + older[semantic_top_k:] + list(reversed(turns))
        unique = []
        seen = set()
        initial_ids = set(recent_ids)
        initial_ids.update(turn.turn_index for turn in selected)
        initial = []
        for turn in priority:
            if turn.turn_index in seen:
                continue
            seen.add(turn.turn_index)
            unique.append(turn)
            if turn.turn_index in initial_ids:
                initial.append(turn)
        return SemanticSelection(tuple(initial), tuple(unique), recent_ids,
                                 [turn.turn_index for turn in selected], scores, error)

    def compare(self, original: str, questions: list[str],
                turns: tuple[ConversationTurn, ...]) -> tuple[dict[str, float], str | None]:
        scores = {}
        try:
            current = self.question_embedding(original)
            for number, question in enumerate(questions, start=1):
                rewritten = self.question_embedding(question)
                if current.fingerprint != rewritten.fingerprint:
                    continue
                score = cosine(current.vector, rewritten.vector)
                if score is not None:
                    scores[f"question_{number}.original"] = score
                for turn in turns:
                    stored = turn.semantic_embedding
                    if stored is None or stored.fingerprint != rewritten.fingerprint:
                        continue
                    score = cosine(stored.vector, rewritten.vector)
                    if score is not None:
                        scores[f"question_{number}.turn_{turn.turn_index}"] = score
        except (EmbeddingError, OSError, ValueError) as exception:
            return scores, type(exception).__name__
        return scores, None
