"""Generation-scoped in-memory BM25 over published chunk occurrences."""

import math
import re

from rank_bm25 import BM25Okapi

from enterprisemind.ingestion.models import Manifest
from enterprisemind.storage.registry import ActiveGeneration
from enterprisemind.storage.vector_store import chunk_metadata
from .models import RankedChunk

# Keep full identifiers, decimals and technical compounds (NC-IT-001, 1.5, MFA).
TOKEN_PATTERN = re.compile(r"\w+(?:[-./+]\w+)*(?:\+\+|#)?", re.UNICODE)


def tokenize(text: str) -> list[str]:
    """Use identical case-insensitive tokenization for documents and queries."""
    return TOKEN_PATTERN.findall(text.casefold())


class KeywordIndex:
    """Built once for one published generation; empty/tokenless indexes are valid."""

    def __init__(self, manifest: Manifest) -> None:
        if manifest.publication_state != "published":
            raise ValueError("BM25 requires a published manifest")
        self.chunks = manifest.all_chunks()
        self.tokens = [tokenize(chunk.text) for chunk in self.chunks]
        self.vocabulary: set[str] = set()
        for tokens in self.tokens:
            self.vocabulary.update(tokens)
        self.model = BM25Okapi(self.tokens) if self.vocabulary else None

    def search(self, question: str, top_k: int) -> list[RankedChunk]:
        """Ignore unmatched queries and documents without an actual token overlap."""
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
            raise ValueError("top_k must be a positive integer")
        query_tokens = tokenize(question)
        matching_tokens = set(query_tokens) & self.vocabulary
        if not matching_tokens or self.model is None:
            return []
        scores = self.model.get_scores(query_tokens)
        candidates = []
        for position, tokens in enumerate(self.tokens):
            if not matching_tokens.intersection(tokens):
                continue
            score = float(scores[position])
            if not math.isfinite(score):
                raise ValueError("BM25 returned a non-finite score")
            candidates.append((position, score))
        candidates.sort(key=lambda item: (-item[1], self.chunks[item[0]].chunk_id))
        hits = []
        for rank, (position, score) in enumerate(candidates[:top_k], start=1):
            chunk = self.chunks[position]
            hits.append(RankedChunk(chunk_id=chunk.chunk_id, text=chunk.text, metadata=chunk_metadata(chunk),
                                    keyword_score=score, keyword_rank=rank))
        return hits


class KeywordIndexCache:
    """Keep only the most recently requested generation; requests hold their own reference."""

    def __init__(self) -> None:
        self.key: tuple[str, str | None] | None = None
        self.index: KeywordIndex | None = None

    def get(self, active: ActiveGeneration) -> KeywordIndex:
        key = (active.record.generation_id, active.record.manifest_sha256)
        if key == self.key and self.index is not None:
            return self.index
        index = KeywordIndex(active.manifest)
        self.key = key
        self.index = index
        return index
