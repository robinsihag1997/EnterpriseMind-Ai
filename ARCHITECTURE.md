# Architecture and decision record

## Confirmed decisions

Owner-authorized manual-testing fixes, 10 December 2026: request one canonical standalone-question list, retain legacy parsing compatibility, and repair schema failures using sanitized field/error codes within the shared two-call limit. Only replies actually using pending context retain its original question. Meaningless input clears pending context. Generic coordination cues request model decomposition verification; they neither rank history nor split topics in Python. Discovery remains the existing metadata-listing route. Semantic memory and grounded answering architecture are unchanged. Runtime behavior awaits owner manual testing; verification is syntax-only.

Owner-authorized semantic-memory revision, 10 December 2026: store query-prefixed Nomic vectors inside bounded RAM turns; remove them through existing turn/session eviction and reset. Share exact compatible query vectors only within a serialized request. Cosine ranks older candidates and informs diagnostics, never a correctness cutoff. Language verification shares the two-call routing bound. Multi-question answers pass one existing pinned generation through optional answering/retrieval arguments; ranking and publication algorithms are unchanged. Syntax-only verification was requested.

10 December 2026, owner-authorized routing correction: rank existing stored turns lexically; retain chronological IDs and bounded expansion; validate latest-message meaning; orchestrate at most three configured standalone questions through the existing answer pipeline with separate citation scopes. One user request remains one memory turn. Multi-answer results use `sub_answers`; legacy `answer` remains the single-answer field. Only syntax verification is authorized for this correction.

Post-evaluation checkpoint, 10 December 2026: the owner's dashboard request authorizes native Streamlit document management in a separate mutable workspace. Historical evaluation/freeze records remain unchanged, but the live source/configuration revision is outside that freeze. See `docs/DASHBOARD_AND_INGESTION_REPORT.md` for verification and open browser/Chroma limitations.

- D45: Keep the assessment workspace read-only in the dashboard. Cache separate `ApplicationServices` by the two fixed workspace choices; retain session isolation and request serialization within each service set. No arbitrary path or endpoint editing.
- D46: Mutable source revisions are immutable directories named by candidate manifest SHA-256. The existing SQLite active-generation pointer selects both manifest/index and source revision, avoiding a second active-source pointer. Stage bytes before the existing publisher; retain failed revisions/generations. No filesystem/database joint transaction or fsync guarantee is claimed. Empty-index deletion remains blocked by the existing backend.
- D47: Explicit Process and Publish consumes the session candidate before execution; service writer lock and stale-parent checks prevent duplicate/stale publication. Preview matches are potential embedding reuse; only backend cache hits establish compatible reuse. Historical aggregate analytics is not a live quality claim for uploads.

| ID | Decision | Source |
| --- | --- | --- |
| D01 | Python, local-first; Project 2 only | User and assessment |
| D02 | LangChain for applicable RAG components | User; assessment expects applicable techniques |
| D03 | Ollama local LLM inference | User |
| D04 | Persistent ChromaDB plus SQLite ingestion metadata | User |
| D05 | BM25 and semantic retrieval, fused by RRF; cross-encoder reranking | User |
| D06 | Pydantic validation and centralized configurable settings | User |
| D07 | Streamlit chat; session history, reset, sources and errors | User and assessment |
| D08 | RAGAS plus deterministic metrics; Pytest | User |
| D09 | File/chunk SHA-256, compatible embedding reuse, consistent index availability | User |
| D10 | Modules 0-2 approved; Module 3 conditionally approved; Modules 4-7 approved for progression; Module 8 Phase A accepted for progression and exact v2 freeze conditionally authorized after preflight; Phase B approved for progression; Module 9 submission/reproducibility preparation authorized and completed for owner review | Owner request, 9 December 2026 |
| D11 | Corpus is `data/documents`; definitions live in `scripts/dataset`; labels stay in `data/evaluation` | Module 1 user request and implementation |
| D12 | 50-case audit artifact plus distinct development (30) and held-out (20) copies; deterministic category-stratified hash split | Module 1 implementation choice |
| D13 | Modules 1/2 installed dependency closure pinned; Pydantic, langchain-core and langchain-text-splitters now used | Module 2 minimal-dependency constraint |
| D14 | Section-aware chunks; recursive fallback; 800 characters and 100-character overlap by default | Module 2 user assignment |
| D15 | Pure candidate planner over captured bytes; fail closed on incomplete scans/reads or processing errors | Module 2 implementation |
| D16 | Embeddings: Ollama `nomic-embed-text` (installed digest `0a109f42…`, 768-d, F16), `search_document: `/`search_query: ` prefixes, `truncate=false` | Module 3 user-approved candidate; verified API |
| D17 | Persistent SQLite embedding cache keyed by (content_hash, embedding fingerprint); fingerprint = SHA-256 of model, digest, dimensions, prefixes, preprocessing version | Module 3 assignment |
| D18 | One ChromaDB collection per generation, cosine space, explicit embeddings only (`embedding_function=None`) | Module 3 assignment |
| D19 | Publication: SQLite `active_generation` pointer switched in one `BEGIN IMMEDIATE` transaction after full validation; previous generations retained | Module 3 assignment (versioned generation) |
| D20 | Single writer via a non-blocking OS file lock taken through the pinned `filelock` package (`fallback_to_soft=False`; originally hand-written `msvcrt`/`flock`); readers resolve and pin one generation | Module 3 implementation choice |
| D21 | Readability is a strict requirement (AGENTS.md). The provider-independent embedding contract (`embeddings/base.py`) is separate from provider code (`embeddings/ollama.py`); storage and indexing depend only on the contract | User requirement, 8 December 2026 |
| D22 | Retain failed/abandoned staging collections; no collection deletion in publication or failure handling. Inspect reports retained failed collections separately. Controlled cleanup remains pending | User-suggested safer boundary, Module 4 implementation |
| D23 | One active generation pinned per retrieval; BM25 built in memory from that published manifest and cached by generation ID plus manifest digest. Keep one most recent cached index per sequential pipeline instance | Module 4 authorized approach |
| D24 | RRF uses occurrence IDs, one-based ranks, constant 60 and occurrence-ID tie-breaking; preserve distinct content duplicates and separate stage scores | Module 4 assignment |
| D25 | Initial reranker: Sentence Transformers CrossEncoder, canonical ms-marco-MiniLM-L6-v2, revision 233902d25c440f23af6f7d6e94d2946bac0bee0a, CPU, local-only, raw logits, batch 16, max pair length 512 | Cached model inspected and real integration passed, Module 4 |
| D26 | Initial generation: Ollama qwen2.5:7b, digest 845dbda0ea48ed749caafd9e6037047aa19acfcfd82e704d7ca97d631a0b697e, Q4_K_M 7.6B, temperature 0, num_ctx 8192, num_predict 1024, keep_alive 10m; no model substitution | Module 5 assignment and actual local structured-output probe |
| D27 | One single-turn answering pipeline over unchanged retrieval modes. Shared LangChain prompt/Pydantic schema, request-local E labels, duplicate-text grouping with every source occurrence retained | Module 5 implementation |
| D28 | Whole ranked evidence groups admitted using conservative UTF-8 byte proxy, schema/chat/output allowance and 512-token reserve. No question/chunk slicing; report omitted IDs. Exact tokenizer unavailable | Module 5 implementation choice |
| D29 | Render answer solely from cited claim texts; resolve labels/quotes and source metadata in code. Operational errors and validation failure are distinct from insufficient evidence. At most one repair; no expensive judge or arbitrary retrieval threshold | Module 5 assignment |
| D30 | Process-local `ConversationMemoryStore`: isolated sessions, turn = completed answered/insufficient exchange, 5 turns / 4,000 bytes per session with whole-turn eviction, oversized-turn answer compaction, reset epochs, frozen snapshots, 100-session LRU bound. Not LangChain message history (no metadata/epoch/budget; avoids chat-role replay). Lost on restart | Module 6 implementation |
| D31 | One standalone-rewrite call through the existing Qwen provider: LangChain prompt v3, Pydantic `RewriteDraft`, user-side history only, deterministic partial checks; one logical call and no repair loop, but the provider may make bounded transport retries inside it (corrected in Module 7, M6-09). History is trimmed to the rewrite prompt budget (M6-08); clarification and failure stop before retrieval | Module 6 implementation; v1/v2 real-run evidence; Module 7 correction |
| D32 | `ConversationPipeline` wraps the unchanged `AnsweringPipeline` once per question with the standalone question only; history never enters answering or evidence; each turn retrieves the latest active generation | Module 6 assignment |
| D33 | `ApplicationServices` factory owns one provider set per process and closes owned clients; `ConversationPipeline.ask` serializes requests; store reset may interleave and discards stale commits. `close()` waits for the request lock (Module 7). Retrieval/provider stack not claimed thread-safe | Module 6 / M5-07 |
| D34 | M5-05 typed errors (model metadata, `EvidenceProvenanceError`, reader-path `StorageError`); M5-06 `AnswerResult.retrieved` trace of retrieved/admitted/omitted/cited evidence; ranking unchanged | Module 6 follow-up corrections |
| D35 | Streamlit 1.68.0 UI with native components and `.streamlit/config.toml` theme; thin `app.py`; `ui/` package split into Streamlit-free `state.py`/`diagnostics.py` and rendering `components.py`/`app.py`; no custom CSS/HTML, remote assets or telemetry | Module 7 assignment |
| D36 | One `ApplicationServices` per process via `st.cache_resource` (`on_release` + `atexit` close; close waits for in-flight request). Reset never closes shared services | Module 7 / D33 |
| D37 | Per-browser `BrowserConversation` in `st.session_state` (server-generated memory session ID, 30-exchange displayed transcript, revision). Inference only on the submission run, then `st.rerun()`; revision discards stale results (M6-10); `UnknownSessionError` starts a fresh session with a notice (M6-11) | Module 7 assignment |
| D38 | Untrusted text rendered with `st.text`/dataframe cells, Markdown-escaped labels, no `unsafe_allow_html`; diagnostics show exception type names only; loopback server, `showErrorDetails=none`, viewer toolbar, no usage statistics | Module 7 assignment |
| D39 | Shared `prompt_token_budget` for answering and rewriting (M6-08); `RewriteResult.http_attempts` (M6-09); combined budget/provenance failure stays operational (M6-12); malformed embedding metadata raises `EmbeddingResponseError` | Module 7 reliability corrections |
| D40 | Evaluation harness reuses `ApplicationServices` and `ConversationPipeline.ask` unchanged; opt-in `RequestTrace` (M6-13) captures stages, admitted evidence, attempts and raw drafts only on request; fresh session per case and mode, rotated mode order, `IntegrityGuard` per case; evaluator-only references | Module 8 Phase A |
| D41 | Freeze-v2 gate in protected execution/scoring phases; exact approved manifest SHA, approver/time, runtime and split identities; one-execution ledger, score-only continuation; no protected raw capture | Phase A corrections, Phase B verified |
| D42 | Metrics: `(source, section)` relevance units; fixed rubric (unanswerable answered = unsupported); citation integrity separate from judge semantics and correctness; nearest-rank p95; missing never zero. Local qwen2.5:7b rubric judge (self-evaluation bias recorded, calibrated 8 cases) | Module 8 Phase A |
| D43 | RAGAS 0.4.4 library metrics in a separate `.venv-eval` (no torch), local Ollama via native `/api/chat` (`num_ctx` 8192; OpenAI endpoint truncated at 4096), tracking disabled | Module 8 Phase A |
| D44 | Generation prompt grounded-single-turn-v4, rewrite v3 and K=5 selected on development; v2 fingerprint 404d9400… approved by owner after preflight; final protected execution preserved without tuning | Phase A selection / Phase B authorization |

Chunking is approved at 800 characters with 100-character within-section overlap. Module 3 is conditionally approved; Module 4 is approved for progression. Retrieval and generation settings in D25-D26 are initial values, not measured optima. Temperature zero is not a deterministic-output guarantee. Final evaluation is recorded in docs/MODULE8_PHASE_B_REPORT.md; Module 9 remains pending.

## Logical flow (approved components; interfaces proposed)

```mermaid
flowchart TD
    Files[Local PDF / DOCX / TXT] --> Load[Load and clean with provenance]
    Load --> Chunk[Chunk and SHA-256]
    Chunk --> Manifest[SQLite ingestion metadata]
    Chunk --> Embed[Compatible embedding reuse or embedding model]
    Embed --> Vector[Persistent ChromaDB]
    Chunk --> BM25[BM25 index]
    History[Session conversation history] --> Rewrite[Intent-preserving query rewriting]
    Query[User query] --> Rewrite
    Rewrite -->|standalone question| Semantic[Vector search]
    Vector --> Semantic
    Rewrite --> Keyword[Keyword search]
    BM25 --> Keyword
    Semantic --> RRF[Reciprocal Rank Fusion]
    Keyword --> RRF
    RRF --> Rerank[Cross-encoder reranking]
    Rerank --> Evidence[Selected context with source references]
    Evidence --> Answer[Ollama grounded generation]
    Answer --> Check[Citation checks and evidence sufficiency / abstention]
    Evidence --> Check
    Check --> UI[Streamlit answer and sources]
    UI --> History
```

Evaluation must offer semantic baseline, hybrid without reranking, and hybrid with reranking. Use the same corpus, questions and generation settings to isolate retrieval effects.

## Proposed directory structure

Modules 0-5 are implemented through single-turn answering, citation integrity and abstention handling. Memory, formal evaluation and UI remain proposals. Implemented data paths supersede the original raw-folder proposal.

```text
EnterpriseMind-AI/
  AGENTS.md, PROJECT_SPEC.md, ARCHITECTURE.md, KNOWLEDGE_BASE.md
  PROGRESS.md, README.md, config.yaml, .env.example
  requirements.txt, pyproject.toml, .gitignore
  docs/
    assessment.pdf
    ENVIRONMENT.md
    COMMANDS.md
  src/enterprisemind/
    core/          # implemented ingestion configuration validation
    ingestion/     # implemented models, extraction, discovery, loading, chunking, hashes, planner
    embeddings/    # implemented: provider contract, vector validation, Ollama /api/embed
    storage/       # implemented: SQLite cache + generation registry, Chroma collections, writer lock
    retrieval/     # semantic, BM25, RRF, reranking
    generation/    # implemented: prompts, context budget, Ollama adapter, answer/citation validation
    memory/        # session history and intent-preserving rewriting
    guardrails/    # evidence sufficiency, citation validation, untrusted context
    evaluation/    # deterministic metrics, RAGAS adapter, comparison reports
    pipelines/     # implemented: indexing and single-turn answering
    ui/            # Streamlit interface
  scripts/         # dataset tools, ingestion CLI and temporary-copy scenario demo
    dataset/       # policy/question source definitions and offline QA helpers
  data/
    documents/     # 12 generated fictional sample documents; ingestion allowlist
    evaluation/    # versioned questions, reference answers and evidence labels
    processed/     # generated local output, ignored
    indexes/       # generated local snapshots and SQLite, ignored
  tests/
    unit/
    integration/
    fixtures/
  outputs/         # generated runs, ignored; curate submission examples separately
```

## Proposed data contracts and consistency approach

The shared contracts are implemented through Module 5 where described below; memory/UI/evaluation interfaces remain proposals.

- A document record identifies a source path, file digest, status, processing version, and current source metadata. A content digest alone is not a source identity.
- A chunk occurrence links a source and location to cleaned text and a chunk digest. A compatible embedding cache key includes content digest, embedding model/revision, preprocessing version and any relevant embedding settings.
- Multiple occurrences may reference one cached embedding. Removing one document must not remove the other document's evidence. PDF pages and DOCX sections/paragraphs have different locators; do not fabricate page numbers for DOCX/TXT.
- Implemented publication strategy: build and validate a generation-scoped Chroma collection and metadata manifest, then publish the SQLite pointer. Readers bind to one generation per request. Module 4 reconstructs BM25 from that exact published manifest; it has no independent publication or persistence boundary. Old and failed collections are retained. SQLite and Chroma remain separate stores, not a shared transaction.
- SQLite and Chroma do not form one application transaction merely because they are both local. Define crash recovery, pointer durability, deletion handling and concurrent reader behavior before implementing publication.
- Source citation identifiers must map back to occurrences in the final context, including source path and available location. Do not accept invented document names as citations.

## Pending architectural decisions

1. Generation candidate/configuration implemented in D26; Module 8 Phase A measured false abstention (about 41% of answerable development cases after prompt v4) as the main loss; freeze approval (D44) pending.
2. Embedding model: implemented with `nomic-embed-text` (Module 3 conditionally approved). Ollama decides CPU/GPU placement; not tuned.
3. Cross-encoder candidate/library/device are implemented in D25; enterprise retrieval quality remains unevaluated.
4. Further chunking tuning only after measurement; current section/recursive strategy is 800/100 characters, conservative normalization v1. OCR is not implemented.
5. Retrieval counts are implemented initial defaults; tuning, evidence-sufficiency policy and thresholds remain pending.
6. Vector publication implemented (D19); generation-scoped in-memory BM25 joins the pinned manifest (D23). Reader-safe cleanup of old and failed collections is not implemented. Chroma's historical deletion/HNSW failure root cause remains unverified; retention removes that operation from the publication path.
7. Memory window, rewriting prompt/model, reset semantics and persistence implemented in D30-D33 (initial values, unevaluated); Module 8 rewrite judge: 3/3 conversational cases resolved; a my→your perspective change was observed in a manual chat check.
8. Claim-level schema and citation integrity implemented (D27-D29); factual entailment/completeness and calibrated sufficiency checks remain unverified.
9. RAGAS 0.4.4, local judge and scoring definitions implemented (D42-D43); numeric acceptance thresholds not approved; Phase B held-out execution awaits freeze approval.
10. Dependency lock now 134 exact pins including Streamlit (fresh install unverified); entry points are `app.py` (Streamlit) and the `scripts.*` CLIs; final demo/sample-output format pending Module 9.

Resolve decisions incrementally for each authorized module. No optional service or architecture has been introduced.

## Module 1 implementation boundary

ReportLab and python-docx render five PDFs and five DOCX documents; two documents are UTF-8 TXT. Module 2 shares the verified pypdf/python-docx/TXT byte extraction between QA and application preparation. Module 1 dataset manifests remain distinct from ingestion state. At the historical Module 1 checkpoint there was no embedding model, database, retriever or answer generator; Modules 3-4 now implement storage and retrieval.

All reference answers were authored separately from the policy paragraphs. Supporting section passages are resolved into the serialized JSON from stable section IDs, then checked against extracted artifact text. That catches evidence drift, not every semantic mistake. data/REVIEW.md records policy/answer review. The held-out files are isolated from future tuning by documented input paths; the combined 50-case audit file is not a tuning source.

Dependency pins have been installed and checked in a fresh CPython 3.11.9 Windows venv; byte-identical regeneration is verified under that environment. Broader platform support and full RAG dependency compatibility remain unverified. Native DOCX visual QA is blocked by local Office/rendering availability; text/structure checks and five PDF visual checks passed.

## Module 2 actual data flow

```mermaid
flowchart LR
    Config[YAML ingestion subset] --> Scan[Protected-root discovery]
    Scan --> Bytes[Complete byte snapshot + file hashes]
    Bytes --> Compare[Compare validated published manifest]
    Old[Previously published manifest] --> Compare
    Compare --> Reuse[Unchanged records: skip parsing]
    Compare --> Load[New / modified / processing-changed: shared extraction]
    Load --> Sections[Conservative normalization + sections + real PDF pages]
    Sections --> Split[Within-section recursive fallback]
    Split --> Hash[Chunk content and occurrence identities]
    Hash --> Plan[Candidate manifest + content/occurrence/metadata diff]
    Reuse --> Plan
    Plan --> CLI[CLI summary / explicit candidate-only JSON output]
```

Snapshot capture is the filesystem boundary. It reads bytes once per source, rejects detected in-flight file changes, and keeps bytes in memory. `plan_ingestion` and `detect_document_changes` transform immutable snapshots/configuration/previous state; they do not read or write files. The default loader is a deterministic byte transformer. A scan/read/load/chunk error blocks the entire candidate and exposes no actionable deletion/retirement plan. A successfully scanned genuinely empty directory can propose deletion of all sources.

`SnapshotDocumentLoader` implements LangChain BaseLoader and emits Documents with provenance, reusing the byte extractor instead of installing community loaders with different extraction behavior. QA retains its previous text joining convention. DOCX paragraphs are preserved for preparation; PDF pages are separate units. Sections use S-numbered headings, Markdown headings or DOCX Heading styles. PDF continuation retains the known section heading while chunks remain page-local. Preambles and heading-only sections are retained. Available source/policy/version/page/section metadata is copied onto chunks; unavailable fields are null or omitted in LangChain metadata.

Canonical cleaning normalizes CRLF/CR, horizontal whitespace and excess blank lines; it retains case, punctuation, negations and line/paragraph boundaries. PDF line wraps are retained conservatively. Each section is independent; chunks repeat its heading within the 800-character budget. Oversized bodies use RecursiveCharacterTextSplitter with paragraph/newline/sentence/space/character fallback. The 100-character overlap is a target/upper bound within a section body; recursive separator boundaries can yield less overlap. Repeated heading characters are separate context, not body overlap. Very long headings that leave no body/overlap budget fail clearly.

## Identity and incremental-state contract

- Source path: NFC Unicode, POSIX separators, normalized relative path, case preserved. A case-only rename or any relative-path rename is new plus deleted. Paths reject traversal/absolute identities; normalized collisions block scanning. Hidden/temp files, labelled evaluation/reference paths, symlinks and Windows reparse points are excluded. Evaluation-root overlap is rejected, including an overly broad data-root configuration.
- `document_id`: SHA-256 of normalized relative source path, stable across byte edits.
- `file_hash`: SHA-256 of original captured bytes, distinct from canonical text.
- `content_hash`: SHA-256 of exact canonical UTF-8 chunk text, including repeated section heading.
- `chunk_id`: SHA-256 of canonical JSON `[document_id, section_index, piece_index, content_hash]`. Repeated identical content has distinct occurrences. Position shifts can change occurrence IDs; unchanged content hashes can still match.
- Processing fingerprint: complete validated chunk settings, processor version and actual extraction/splitter dependency versions. Changed processing reparses all current documents; invalid/candidate/mismatched-corpus prior state is rejected rather than trusted for fast-path reuse.
- Candidate manifests include complete source records and text-bearing chunks. Pydantic verifies schema, source references, hashes, identity uniqueness, size bounds and the processing fingerprint on loading prior state. `corpus_id` is an explicit stable namespace, not a machine-specific path.
- Plans report source classifications, reused/loaded documents, matching/new unique content hashes, obsolete occurrences, candidate-unreferenced content and changed source metadata on retained occurrence IDs. `unreferenced_content_hashes` means absent from the candidate, not safe to delete from a still-served prior generation.
- Content reuse in the planner is only a potential embedding reuse opportunity. Module 3 keys actual cached embeddings by content hash plus the embedding fingerprint (model, installed digest, dimensions, task prefixes, preprocessing version) and integrity-checks each vector. A new embedding configuration requires vectors for unchanged text without reparsing it (measured: 0 hits, 66 misses after a preprocessing-version change).

## Module 3 actual storage and publication

```mermaid
flowchart TD
    Lock[WriterLock: OS byte-range lock] --> Resolve[Resolve active pointer -> generation -> manifest]
    Resolve --> Plan[Module 2 planner over fresh snapshot]
    Plan -->|blocked / empty| Stop[Report blocked; nothing created]
    Plan --> Same{Manifest SHA-256 and embedding fingerprint unchanged?}
    Same -->|yes, collection verified| Unchanged[Report unchanged; 0 embedding requests]
    Same -->|no| Row[Insert generation row: building]
    Row --> Cache[Cache lookup by content_hash + fingerprint]
    Cache -->|misses only| Ollama[Ollama /api/embed, batched, validated]
    Ollama --> Store[Store vectors in cache]
    Cache --> Build[Create NEW Chroma collection; add every occurrence]
    Store --> Build
    Build --> Validate[Validate count, IDs, text, provenance, vectors, cosine]
    Validate --> Recheck[Recapture sources; must equal build snapshot]
    Recheck --> Ready[Generation row: ready + manifest]
    Ready --> Publish[BEGIN IMMEDIATE: recheck pointer, switch, COMMIT]
    Row -. any failure .-> Failed[Row failed; staging retained; pointer untouched]
```

Storage files (all under ignored `data/indexes/`): `metadata.sqlite3` (generation registry and active pointer), `embedding_cache.sqlite3` (vectors), `chroma/` (one collection per generation), `writer.lock`.

- **Publication boundary.** Only `GenerationRegistry.publish` changes `active_generation`, inside one SQLite `BEGIN IMMEDIATE` transaction that rechecks that the pointer still names the generation the build started from and that the new generation is `ready`. A generation's manifest becomes "published" only by being the pointer target; the stored JSON stays a candidate manifest whose SHA-256 is verified on every read.
- **Ordering.** Chroma is written and validated before the pointer commits. SQLite and Chroma are not one transaction: a crash after Chroma writes but before the commit leaves an unreferenced staging collection and a `building` row, never a partially visible index.
- **Readers.** `open_active_index` resolves pointer + generation in one read transaction, verifies the manifest digest, then opens that collection by name and checks its metadata binding and count. Retained old collections stay readable, so a reader pinned before a switch keeps working.
- **Crash recovery.** The OS releases the writer lock on process death. The next writer marks leftover `building` rows `failed` ("abandoned") and retains their collections (D22). `--inspect` lists retained failed staging separately from unknown/crashed orphans.
- **Repair.** If the active collection is missing or the active manifest digest fails, readers raise a clear error. The writer then rebuilds into a new generation from the cache instead of trusting the broken one.
- **Unchanged runs.** If the candidate manifest digest and embedding fingerprint equal the active generation's, and its collection verifies, no generation is created and no embedding request is made. Resolving the model digest still needs Ollama `/api/tags` and `/api/show`.
- **Empty corpus.** Publication is refused (status `blocked`). That way a wrong path or an emptied folder cannot replace a working index with an empty one.
- **Durability.** SQLite uses WAL with `synchronous=FULL`. Chroma 1.5.9 persists records in its own SQLite log before `add` returns. Chroma file-level fsync guarantees were not independently verified.
- **Concurrency limits.** One writer per index directory, enforced by a local OS lock. This is not safe on network filesystems. Multiple readers are fine. Writers fail fast; they do not queue.
- **Retention.** Previous generations, failed staging collections and cache entries are kept indefinitely. Controlled cleanup and reader-safe garbage collection are pending. Cache entries written by a failed build are valid facts (keyed by content and fingerprint) and are reused later. The historical Chroma deletion/HNSW failure's root cause remains unverified.
- **Chroma constraints.** Metadata values cannot be `None`, so unavailable fields such as DOCX/TXT `page_number` are omitted, never invented. Collections are created with `get_or_create=False`, so an existing collection is never mutated. Without explicit embeddings, add, update and text queries raise errors.

## Module 6 actual conversation flow

```mermaid
flowchart TD
    CLI[scripts.chat / future UI] --> Ask[ConversationPipeline.ask]
    Ask --> Validate[Validate question, mode, session]
    Validate --> Snap[Snapshot bounded session history + epoch]
    Snap --> Has{History?}
    Has -->|no| Same[Use original question]
    Has -->|yes| RW[One Qwen rewrite call: user-side history as JSON data]
    RW --> Check{Validated outcome}
    Check -->|clarification / failed / provider error| Stop[Fixed message; no retrieval; no memory update]
    Check -->|unchanged / rewritten| Same
    Same --> Answer[AnsweringPipeline.answer standalone question: fresh retrieval, pinned generation, citations]
    Answer --> Commit{answered or insufficient?}
    Commit -->|yes, epoch unchanged| Store[Commit whole turn; trim oldest turns to budget]
    Commit -->|no| NoStore[Not stored]
```

The conversation layer adds no index access of its own. History is never passed to the answering prompt. A request lock serializes the shared retrieval/provider stack; the store's own lock lets reset run concurrently, and the epoch check discards a stale commit.

## Module 7 actual UI flow

```mermaid
flowchart TD
    Tab[Browser tab = one Streamlit session] -->|every interaction reruns| App[app.py]
    App --> Cache[st.cache_resource: one ApplicationServices per process]
    App --> Run[ui.app.run_app]
    Run --> SS[st.session_state: BrowserConversation]
    Run --> Draw[Redraw stored ChatExchange results: badge, plain-text message, citations, evidence tabs, diagnostics]
    Run --> Submit{Question submitted this run?}
    Submit -->|no| Done[End run: no inference]
    Submit -->|yes| Ask[ui.state.ask_question -> ConversationPipeline.ask]
    Ask --> Rev{Revision and session unchanged?}
    Rev -->|yes| Keep[Append; keep last 30] --> Rerun[st.rerun]
    Rev -->|no| Drop[Discard stale result]
    Ask -->|UnknownSessionError| New[Fresh session ID, clear transcript, expiry notice]
```

The UI adds no index access except a read of the generation registry for knowledge-base counts. The transcript is presentation only; the bounded memory store remains the only context the rewriter sees.


## Module 8 Phase A actual evaluation flow

`scripts.evaluate` → `load_development_dataset` (held-out only through `check_held_out_gate`) → `build_application_services` → manifest (`ensure_new_file`) → `EvaluationRunner.run_case` per (case, mode) in rotated order → `ConversationPipeline.ask(..., trace=RequestTrace)` → `capture_request` → `IntegrityGuard.verify` → judge (local qwen2.5:7b) → RAGAS in `.venv-eval` → `score_case` / `aggregate_mode` → `report.md`. `scripts.compare_evaluation` refuses runs with different dataset, split, corpus or index. The assistant never receives reference answers, evidence annotations or authored assistant history. See `docs/evaluation/PROTOCOL.md`.

## Module 8 Phase B: confirmed execution checkpoint

**Module 8 Phase B is complete for architectural review:** 60 protected case-mode executions, 66 pipeline requests plus three generic warm-ups, all four phases complete. Primary success: 12/11/12 of 20 (baseline/hybrid/reranked). Three confirmed exposures, one possible weak exposure and AI-assisted dataset authorship limit independence; the 16- and 17-case views are not proven untouched. No post-result tuning. Module 9 remains unauthorized. Nothing staged, committed, pushed or published.

No assistant architecture changed. The additional `scripts/summarize_final_evaluation.py` is outside the frozen execution/scoring implementation: it gates access, reuses stored scoring and the existing aggregator, and filters only the predetermined exposure IDs. Its source hash/method are recorded in the aggregate report. Documentation is excluded from the freeze.

See `docs/MODULE8_PHASE_B_REPORT.md`, `docs/evaluation/FINAL_EVALUATION_SUMMARY.md`, `docs/evaluation/DEVELOPMENT_VS_HELD_OUT.md`, `docs/evaluation/EVALUATION_LIMITATIONS.md`, and `docs/learning/PROJECT_CODE_READING_GUIDE.md`.

## Module 9: confirmed verification, no architecture change

Module 8 Phase B is approved for progression. Module 9 reproducibility and submission preparation are complete for owner review: fresh main/evaluation installs and pip checks passed; 496 offline and 11 real-model tests passed; isolated public-data smoke and development-only evaluation passed. Frozen source/configuration/models, historical active index and all original evaluation artifacts are unchanged. Required owner video/live demonstration and GitHub delivery remain pending separate authorization/action. No staging, commit, push, publication or deployment.

Separate fresh environments, an isolated-path verification helper (`scripts/module9_smoke.py`) and curated delivery/learning docs were added. The assistant/evaluator implementation and approved freeze were preserved. Fresh CPU torch bootstrap and public/private test commands are documented in `docs/REPRODUCIBILITY.md`. The approved original index remains unchanged; temporary smoke storage is ignored.
