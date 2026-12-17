"""BM25 keyword search over the chunks of one published index generation.

BM25 scores a passage higher when it contains the question's words, especially rare words, and
lower when the passage is very long. It finds exact terms ("NC-IT-001", "MFA") that embedding
search can miss. With the configured ``english_snowball_v1`` normalization, words are lower-cased
and stemmed ("approvals" -> "approv"), so different word forms still match.
The index is built in memory once per published generation and reused for later questions.
"""

import math
import re

from rank_bm25 import BM25Okapi
import snowballstemmer

from enterprisemind.core.config import LexicalSettings
from enterprisemind.ingestion.models import Manifest
from enterprisemind.storage.metadata.registry import ActiveGeneration
from enterprisemind.storage.vector.vector_store import chunk_metadata
from enterprisemind.retrieval.models import RankedChunk

# Keep full identifiers, decimals and technical compounds (NC-IT-001, 1.5, MFA).
TOKEN_PATTERN = re.compile(r"\w+(?:[-./+]\w+)*(?:\+\+|#)?", re.UNICODE)
# A conservative closed-class English list, not topic words or semantic aliases.
# Negations, quantities, directions and technical terms are deliberately retained.
ENGLISH_STOPWORDS = frozenset("""
a an the and or but if then else as at by for from in into of on onto to with
about me my myself we our ours ourselves you your yours yourself yourselves
he him his himself she her hers herself it its itself they them their theirs
themselves this that these those am is are was were be been being do does did
doing have has had having what which who whom whose when where why how
""".split())
NEGATIONS = frozenset("no not nor never neither without cannot don't doesn't didn't isn't aren't wasn't weren't won't wouldn't shouldn't couldn't mustn't".split())
NORMALIZED_TOKEN_PATTERN = re.compile(r"\w+(?:[-./+'’]\w+)*(?:\+\+|#)?", re.UNICODE)


def normalized_tokens(text: str) -> list[str]:
    """Stem ordinary English words; retain negations, compounds, codes and acronyms."""
    stemmer = snowballstemmer.stemmer("english")
    tokens = []
    for original in NORMALIZED_TOKEN_PATTERN.findall(text):
        token = original.casefold()
        if token in ENGLISH_STOPWORDS and not original.isupper():
            continue
        ordinary_word = original.isascii() and original.isalpha() and original.islower()
        # Title case is ordinary prose; mixed-case and uppercase tokens are technical.
        if original.istitle() and original[1:].islower():
            ordinary_word = original.isascii() and original.isalpha()
        if ordinary_word and token not in NEGATIONS:
            token = stemmer.stemWord(token)
        tokens.append(token)
    return tokens


def tokenize(text: str) -> list[str]:
    """Use identical case-insensitive tokenization for documents and queries."""
    return TOKEN_PATTERN.findall(text.casefold())


class KeywordIndex:
    """BM25 index for one published generation (built once, then only read)."""

    def __init__(self, manifest: Manifest, settings: LexicalSettings | None = None) -> None:
        if manifest.publication_state != "published":
            raise ValueError("BM25 requires a published manifest")
        self.chunks = manifest.all_chunks()
        self.settings = settings or LexicalSettings()
        self.tokens = []
        for chunk in self.chunks:
            self.tokens.append(self._tokenize(chunk.text))
        self.vocabulary: set[str] = set()
        for tokens in self.tokens:
            self.vocabulary.update(tokens)
        self.model = BM25Okapi(self.tokens) if self.vocabulary else None

    def _tokenize(self, text: str) -> list[str]:
        if self.settings.normalization == "english_snowball_v1":
            return normalized_tokens(text)
        return tokenize(text)

    def search(self, question: str, top_k: int) -> list[RankedChunk]:
        """Return up to ``top_k`` passages that share at least one word with the question."""
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
            raise ValueError("top_k must be a positive integer")
        query_tokens = self._tokenize(question)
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
    """Keep the BM25 index of the most recently used generation, so it is not rebuilt per question."""

    def __init__(self) -> None:
        self.key: tuple[str, str | None, str] | None = None
        self.index: KeywordIndex | None = None

    def get(self, active: ActiveGeneration, settings: LexicalSettings | None = None) -> KeywordIndex:
        settings = settings or LexicalSettings()
        key = (active.record.generation_id, active.record.manifest_sha256, settings.model_dump_json())
        if key == self.key and self.index is not None:
            return self.index
        index = KeywordIndex(active.manifest, settings)
        self.key = key
        self.index = index
        return index
