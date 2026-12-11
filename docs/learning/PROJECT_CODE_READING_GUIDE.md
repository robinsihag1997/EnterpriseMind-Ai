# Project code reading guide: Python for a JavaScript/TypeScript developer

Checkpoint: 9 December 2026. Read this beside the current source. The Phase B results live in
`../MODULE8_PHASE_B_REPORT.md`; this guide uses only development data and synthetic tests.
EnterpriseMind is a local academic RAG assistant, with known correctness limits.

## 1. Recommended reading order

| Order | Actual file | Why it exists / important entry point |
| --- | --- | --- |
| 1 | `config.yaml`, `src/enterprisemind/core/config.py` | Validate settings before opening models or storage; `load_index_settings`, `load_answering_settings`, `load_evaluation_settings` |
| 2 | `scripts/ingest_documents.py` | Real ingestion CLI; separates planning from explicit `--publish` |
| 3 | `src/enterprisemind/ingestion/discovery.py`, `loading.py`, `extraction.py`, `chunking.py` | Capture source bytes, parse supported formats, preserve sections and locations |
| 4 | `src/enterprisemind/ingestion/hashing.py`, `models.py`, `planner.py` | Distinguish document, file, content and occurrence identities; calculate a candidate |
| 5 | `src/enterprisemind/embeddings/base.py`, `factory.py`, `ollama.py` | Provider contract, selection and HTTP implementation respectively |
| 6 | `src/enterprisemind/storage/embedding_cache.py`, `registry.py`, `vector_store.py` | Compatible-vector reuse, publication pointer and Chroma details |
| 7 | `src/enterprisemind/pipelines/indexing.py` | `build_index(settings, provider, ...)` builds and validates; `open_active_index(settings)` pins published state |
| 8 | `src/enterprisemind/retrieval/keyword.py`, `fusion.py`, `reranker.py`, `pipeline.py` | `RetrievalPipeline.retrieve(question, mode='reranked') -> RetrievalResult` |
| 9 | `src/enterprisemind/generation/context.py`, `prompts.py`, `validation.py`, `ollama.py` | Budget evidence, construct the prompt, validate claims and isolate generation transport |
| 10 | `src/enterprisemind/pipelines/answering.py` | `AnsweringPipeline.answer(question, mode='reranked', *, trace=None) -> AnswerResult` |
| 11 | `src/enterprisemind/memory/store.py`, `rewriter.py`, `src/enterprisemind/pipelines/conversation.py` | Session history and standalone rewriting before fresh retrieval |
| 12 | `src/enterprisemind/services/factory.py`, `scripts/ask.py`, `scripts/chat.py`, `src/enterprisemind/ui/app.py` | Assemble reusable resources, expose CLI and Streamlit flows |
| 13 | `scripts/evaluate.py`, `src/enterprisemind/evaluation/workflow.py`, `freeze.py`, `scoring.py` | Fixed benchmark execution, continuation, integrity checks and denominators |
| 14 | `scripts/ragas_score.py`, `scripts/summarize_final_evaluation.py` | Separate RAGAS environment, then aggregate-only predetermined subset analysis |

Read the corresponding tests immediately after each component. They explain failures more
precisely than happy-path examples alone. Paths in table rows with several filenames share
the first filename's directory unless explicitly qualified.

## 2. Python concepts through this project

Indentation defines a block, like braces in TypeScript. `def` declares a function; `self` is
the explicit instance argument corresponding to `this`. `None` represents absence. A type
hint such as `str | None` resembles `string | null`; Python does not enforce ordinary hints
at runtime. Pydantic does enforce model validation at input boundaries.

`list[RankedChunk]`, `dict[str, float]` and `tuple[ConversationTurn, ...]` mean an array, a
string-keyed map, and an immutable sequence. A `set` removes duplicate identities. `Path`
handles filesystem paths. `raise` throws; `try/finally` guarantees resource/session cleanup.
The `*` in a signature makes later arguments keyword-only, so callers must name `trace=`.

Classes keep state that survives calls: the keyword cache and conversation store are
examples. A `Protocol` describes the methods a collaborator needs, similar to a TypeScript
interface; a fake can satisfy it without inheriting from a concrete HTTP client. Dependency
injection means supplying that collaborator in a constructor rather than creating it inside
business logic. `WorkflowDependencies` holds external effects, enabling a complete synthetic
workflow without real inference. Factory functions select and assemble validated providers;
they are ordinary functions, not a framework or hidden service container.

Pydantic `BaseModel` supplies validation and `model_dump()`/`model_validate()` for structured
data. A dataclass generates ordinary record boilerplate; `frozen=True` prevents rebinding its
fields, but does not recursively freeze mutable contents. `field(default_factory=dict)`
creates a fresh dictionary per instance, avoiding shared mutable defaults. From the cache:

```python
@dataclass
class CacheLookup:
    """Result of one lookup: validated hits, misses and rejected corrupt entries."""

    hits: dict[str, list[float]] = field(default_factory=dict)
    misses: list[str] = field(default_factory=list)
    corrupt: list[str] = field(default_factory=list)
```

`with build_application_services(config_path) as services:` closes owned clients on exit.
This is a context manager, comparable to `try/finally` around an acquired resource.
`async def`/`await` in RAGAS resemble JavaScript async functions; the benchmark still scores
samples sequentially. `python -m scripts.evaluate` executes the module using package imports;
the CLI explicitly adds `src` to its import search path. An editable installation is not required.

## 3. Document ingestion: complete safe dry run

Actually run in Phase B:

```powershell
.\.venv\Scripts\python.exe -m scripts.ingest_documents --dry-run
```

The CLI loads configuration, captures `data/documents` only, computes file hashes, extracts
PDF/DOCX/TXT text, cleans it, forms section-aware chunks, hashes each content and occurrence,
and compares against a previous preparation manifest if one is supplied. It returns a plan.
Actual result: `ready_candidate`, `not_published`, 12 documents, 72 chunks, 12 new documents,
72 new unique contents requiring embeddings, zero errors and **zero embeddings generated**.
The local log is `tmp/module8_phase_b/ingestion_dry_run.json`.

No `--previous` was supplied, so this plan sees every document as new. That does not mean
the live index was missing or rebuilt. Planning's potential content reuse is different from
verified compatible embedding-cache reuse. The active generation was unchanged.

For publication (historical explanation, **not executed in Phase B**), `--publish` obtains
the writer lock, resolves compatible cached vectors, embeds misses, writes a new Chroma
collection and manifest, validates them, checks sources again, then atomically switches the
SQLite active pointer. Readers keep the previous generation until that switch. SQLite and
Chroma have no shared transaction; ordering and the single publication pointer provide safety.
Old and failed staging collections are retained under D22.

## 4. Question answering: development trace walkthrough

Use the historical selected development run at
`outputs/evaluation/development/selected/executions.jsonl`. It contains all 30 development
cases in each of three modes; Phase B did not execute it again. The accompanying
`docs/evaluation/REVISED_DEVELOPMENT_COMPARISON.md` records its actual outcomes.

To reproduce a single development question outside the frozen benchmark, the real entry point is:

```powershell
.\.venv\Scripts\python.exe -m scripts.ask "What is the minimum password length and is MFA mandatory?" --mode baseline
```

This command is a runnable example, not a claim of a new Phase B model run. The exact stored
development examples and actual results are recorded in the appendix below. Follow one request:
CLI validates arguments → service factory loads settings/providers → `AnsweringPipeline.answer`
→ retrieval pins the active generation and embeds the query with `search_query: ` → final five
ranked occurrences → whole-group context admission under the 5,000-byte limit → LangChain prompt
plus JSON schema → Qwen response → Pydantic draft parsing → citation/quote checks → rendered
claims and provenance. At most one repair uses the same evidence. A transport error is an
operational failure; it must not masquerade as an evidence abstention.

An actual excerpt from `ingestion/hashing.py` explains why a repeated policy passage can reuse
one embedding while retaining two source occurrences:

```python
def content_identity(text: str) -> str:
    """Hash canonical UTF-8 chunk text, retaining case, punctuation and headings."""
    return sha256_bytes(text.encode("utf-8"))
```

`chunk_identity(document_id, section_index, piece_index, content_hash)` additionally identifies
where that text occurred. Cache keys also include model digest, dimension, prefixes and
preprocessing fingerprint. Cache vectors are float64 blobs with byte checksums; corrupt,
zero or non-finite vectors are rejected. Content equality alone is insufficient.

## 5. Conversation: complete follow-up flow

The historical selected development case NC-Q040 is the worked trace in the appendix.
The runner creates one session, sends its prior user question through the real pipeline,
then sends the follow-up, records both requests and deletes the session in `finally`.
The second request snapshots completed history and rewrites the follow-up before answering
against fresh document retrieval. Prior assistant text is not factual evidence and is not
supplied as answer text to the rewriter. The known development `my` → `your` drift illustrates
why deterministic checks and a lenient local judge cannot guarantee intent preservation.

Real entry point for an interactive reproduction (not rerun during the final benchmark):

```powershell
.\.venv\Scripts\python.exe -m scripts.chat --mode baseline --diagnostics
```

`ConversationPipeline.ask(session_id, question, mode='reranked', *, trace=None)` validates the
session/question, acquires a shared request lock, checks the reset epoch, rewrites, calls
answering once and commits only an answered/insufficient-evidence completed exchange. History
has five completed turns and a 4,000-byte limit. Reset increments an epoch, preventing an older
request from committing after reset. Browser sessions have distinct server session IDs;
the service stack is shared and serializes inference. Memory is process-local and lost at restart.

Actual call inside `pipelines/conversation.py`:

```python
answer = self.answering.answer(rewrite.standalone_question, mode, trace=trace)
```

This line is the boundary: only the standalone question enters retrieval/answering, not a
concatenated conversation transcript.

## 6. Evaluation dry run and the protected workflow

Actually run in Phase B using synthetic fixtures, with no protected real records:

```powershell
.\.venv\Scripts\python.exe -m pytest -q tests/test_evaluation_workflow.py::test_full_synthetic_held_out_workflow_completes_every_phase tests/test_evaluation_workflow.py::test_scoring_failure_resumes_without_reinference
```

The first test creates a temporary synthetic corpus/freeze and fake service dependencies,
executes every planned mode, judges, scores RAGAS and checks phase completion. The second
interrupts scoring and resumes it while asserting assistant inference was not repeated.
The actual test result is recorded in the Phase B walkthrough update.

For the real benchmark, `scripts.evaluate.main()` builds dependencies and passes a `RunRequest`
to `workflow.run`. Execute → judge → RAGAS → report are explicit phases. Before protected
data is loaded, the gate checks the approved manifest's exact byte hash, approval timestamp,
frozen-field fingerprint, runtime identities, selected development manifest and split identity.
The protected file is hashed before parsing. A ledger is written before execution and blocks
a second execution under that freeze, including after interruption. Scoring continues from
stored executions; it never calls the assistant to fix an evaluator error.

Deterministic retrieval labels are `(source filename, section_id)`, not whole-document matches.
Hit@5 asks whether any annotated unit appears; MRR@5 rewards its first rank; Precision@5 uses
five as a fixed denominator; Recall@5 counts distinct annotated units. Multiple chunks from
one section cannot inflate recall. Unanswerable retrieval is not applicable. Planned success
keeps missing/unjudged cases in its denominator; success among scored cases is also reported.

The local rubric judge assesses answer completeness and claim support. Citation integrity
checks resolvable labels, actual quotations and generation provenance; it does not prove
entailment. RAGAS runs its library metrics in `.venv-eval`, using native loopback Ollama,
the pinned LLM and evaluator embeddings. Faithfulness/relevancy are conditional on answering;
context precision/recall require answerable references. Missing and failed scores are not zero.
Mean, median and nearest-rank p95 carry actual counts; small-sample p95 is not an SLA.

## 7. Algorithms and real costs

Let B be input bytes, T extracted tokens, N chunk occurrences, U unique content hashes,
d embedding dimensions, q query tokens, M fused candidates and R reranker candidates.

| Work | Time / memory and implementation cost |
| --- | --- |
| Scan/hash | O(B) I/O, plus captured bytes/text/chunks in memory; incremental file hashing uses 1 MiB blocks, but preparation also captures bytes for consistent parsing |
| Extraction/chunking | Approximately O(T) ordinary text work; parser and recursive splitter overhead is input-dependent; current chunks target 800 characters and 100 overlap |
| Cache | SQLite indexed lookups batched at 500 keys; O(Ud) vector validation and storage; cache vectors use 8d bytes plus database overhead |
| Semantic search | Query embedding plus Chroma approximate HNSW search; no guaranteed logarithmic worst-case bound. Retrieval also builds/verifies an O(N) occurrence map and reads published metadata |
| BM25 | Build O(T) with token lists retained; `rank_bm25` scores across N documents per query token, roughly O(qN), plus token overlap filtering and O(N log N) candidate sorting |
| RRF | O(M) accumulation plus O(M log M) sorting, O(M) memory; add `1/(60 + one_based_rank)` by occurrence ID |
| Cross-encoder | R question/chunk pairs, transformer cost dependent on pair length (capped 512) and batching (16); sort O(R log R). Frozen R=15, CPU execution |
| Context/citations | Group/rank traversal and repeated prompt-budget estimation; bounded whole-group admission. Quote normalization/search scales with admitted text and claims; not a semantic theorem prover |
| Conversation | Bounded history processing; one rewrite call for follow-ups, fresh retrieval and generation. Global request lock limits throughput |
| Evaluation | Three modes per case; conversation prior turns add requests; judge/RAGAS may make multiple additional LLM calls and dominate total wall time |

Alternative choices (not implemented): an inverted BM25 index could avoid full-array scoring;
a heap could reduce full-sort costs; exact tokenization could improve budgeting; another judge
or human annotation could reduce self-evaluation bias. Each adds dependencies or work and
would require a new evaluation decision. No post-held-out tuning was authorized.

## 8. Errors, tests and architectural limits

`tests/test_memory.py::test_reset_or_release_during_request_discards_the_commit` verifies reset
safety; `test_sessions_are_isolated_and_reset_clears_only_one` verifies isolation;
`test_rewrite_must_preserve_numbers_identifiers_and_negation` checks partial rewrite guards.
Workflow tests verify gate-before-read, exact execution matrices and score-only continuation.
`tests/test_indexing.py`, `test_retrieval.py`, `test_answering.py` cover publication, provenance,
malformed drafts, quote checks and provider failures using mocks. Real-model smoke tests are
explicitly opt-in. Passing tests show their asserted behavior, not general semantic correctness.

Known limits: small fictional corpus/sample; non-exhaustive section relevance annotations;
protected exposure and AI-assisted authorship; same-model judging with observed leniency;
weak relevancy calibration; temperature-zero nondeterminism; heuristic headings and native
DOCX visual QA; unresolved historical Chroma reader failure; retained generations; serialized
requests; no production authentication/deployment claim. Fresh dependency installation remains
Module 9 work. The final protected dataset's historical byte identity was first anchored on
9 December 2026. A hash detects change against an anchor, not authorship or prior secrecy.

## 9. Thirty high-priority viva questions

1. **What problem does RAG solve here?** It retrieves local policy evidence before generating an answer with traceable sources.
2. **What is the real ingestion entry point?** `python -m scripts.ingest_documents`; planning and publication are separate branches.
3. **Does dry-run update the index?** No; the actual Phase B plan generated zero embeddings and published nothing.
4. **Why four identities?** A path, original bytes, canonical text and source occurrence answer different change/provenance questions.
5. **Why SHA-256?** Stable content fingerprints detect byte/text changes; they do not prove authenticity.
6. **Can identical text share an embedding?** Yes, with a compatible fingerprint, while each occurrence retains its own provenance.
7. **What invalidates reuse?** Model digest, dimensions, task prefixes or preprocessing incompatibility, or corrupt vector data.
8. **Why task prefixes?** The embedding model distinguishes query and document tasks; both conventions are fingerprinted.
9. **How is publication consistent?** Validate a separate generation before switching one transactional SQLite active pointer.
10. **Why retain generations?** Existing readers can be pinned to old state; deletion safety/root cause is unresolved.
11. **What is BM25 good at?** Lexical and identifier matches; it complements semantic embedding retrieval.
12. **How does RRF combine scores?** It sums reciprocal rank contributions, avoiding incompatible raw score scales.
13. **What does reranking do?** A cross-encoder scores question/chunk pairs and reorders fused candidates.
14. **Must reranking be better?** No; assess the same fixed cases and retain worse results when observed.
15. **Why are reranker logits not confidence?** They are uncalibrated ordering signals, not probabilities of correctness.
16. **How is evidence budgeted?** Whole ranked groups fit a conservative byte/token proxy with schema/output reserves.
17. **What is citation integrity?** Deterministic provenance/quote checks against admitted evidence, separate from semantic support.
18. **What happens after malformed output?** At most one same-evidence repair; unresolved validation failure is explicit.
19. **Why separate operational errors and abstention?** A broken provider is different from insufficient documentary evidence.
20. **Why rewrite follow-ups?** Retrieval needs a standalone question; history resolves references without becoming evidence.
21. **How are sessions isolated?** Distinct memory session IDs, immutable snapshots and per-session history/reset epochs.
22. **What protects reset during inference?** Epoch checks reject stale commits and requests queued before reset.
23. **Why serialize requests?** The shared provider/retrieval stack is not established as safe for concurrent inference.
24. **Why Pydantic rather than hints alone?** Hints aid readers/tools; Pydantic validates runtime data at boundaries.
25. **Why dataclasses and dependency injection?** They represent simple records and let tests supply fake external effects.
26. **How do retrieval and answer metrics differ?** Finding annotated sections does not establish correct, complete answers.
27. **Why report false abstentions?** High conditional faithfulness can coexist with refusal to answer supported questions.
28. **What prevents benchmark reruns?** A frozen identity, approval gate and append-only execution ledger; scoring resumes separately.
29. **Are secondary subsets pristine?** No; confirmed/possible exposure exclusions do not remove authorship uncertainty.
30. **What remains after Phase B?** Architectural review, then authorized Module 9 packaging/reproducibility/final demonstration work; no further tuning here.


## 10. Actual historical development examples

Source: selected Phase A stored executions, not new Phase B inference. These are development records, not protected held-out records.

### NC-Q001: baseline, 1 request(s)

Turn 1: "How many earned leave days does a regular full-time employee accrue per completed month?". Actual status: `answered`. Standalone question: "How many earned leave days does a regular full-time employee accrue per completed month?". Citations: 1. Index generation: `20261208t120827166847-b2b2129e`.

Stored rendered answer: Regular full-time employees accrue 1.5 days of earned leave per completed month of service. [E1]

### NC-Q040: baseline, 2 request(s)

Turn 1: "What is the family health cover amount for regular full-time employees?". Actual status: `answered`. Standalone question: "What is the family health cover amount for regular full-time employees?". Citations: 1. Index generation: `20261208t120827166847-b2b2129e`.

Stored rendered answer: The family health cover amount for regular full-time employees is INR 500,000 annually. [E1]

Turn 2: "Are my parents included in that amount?". Actual status: `answered`. Standalone question: "Are your parents included in the family health cover amount for regular full-time employees?". Citations: 1. Index generation: `20261208t120827166847-b2b2129e`.

Stored rendered answer: Parents are not included in the company-paid family health cover for regular full-time employees. [E1]

