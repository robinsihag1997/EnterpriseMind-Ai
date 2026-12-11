# EnterpriseMind AI project specification

## Authority and scope

Confirmed extension, 10 December 2026: the owner authorized a post-evaluation professional Streamlit dashboard and staged document management. It uses a fixed separate mutable workspace while preserving original evaluation artifacts and the approved freeze record. The changed live application no longer matches the historical freeze. Browser visual acceptance is pending because computer-use connectivity is unavailable; the new review report records implementation, real-model smoke and the unresolved intermittent Chroma reader finding. This extension does not authorize held-out reruns, deployment, commits or pushes.

Confirmed: IIT Patna GenAI Development Program final assessment, Project 2, Enterprise Knowledge Assistant with Advanced RAG. The source PDF has 16 pages. Project 2 appears on pages 5-9; common submission requirements and evaluation criteria appear on pages 1 and 13-16. `docs/assessment.pdf` is a byte-identical copy of the supplied root PDF. Requirements from Projects 1 and 3 do not apply.

Current authorized checkpoint: Module 8 Phase B is approved for progression. Module 9 reproducibility and submission preparation are complete for owner review: fresh main/evaluation installs and pip checks passed; 496 offline and 11 real-model tests passed; isolated public-data smoke and development-only evaluation passed. Frozen source/configuration/models, historical active index and all original evaluation artifacts are unchanged. Required owner video/live demonstration and GitHub delivery remain pending separate authorization/action. No staging, commit, push, publication or deployment. The authoritative current compliance status is `docs/ASSESSMENT_COMPLIANCE.md`; earlier module acceptance evidence remains historical.

## Assessment checklist and acceptance evidence

Core RAG/UI/evaluation features are implemented with actual evidence. Fresh installation and isolated public-data checks have passed. Memory/citation semantic reliability remain partial; the owner's demonstration and GitHub delivery remain pending. See the final compliance matrix for each requirement and limitation.

| ID | Assessment requirement | Acceptance evidence to produce | PDF |
| --- | --- | --- | --- |
| A01 | Primarily Python; local execution; no required paid infrastructure | Clean setup and local end-to-end run | 1 |
| A02 | Local document ingestion; at least two formats; chunking; embeddings; local vector database | Ingest mixed fixtures, preserve provenance, reopen persistent index | 6 |
| A03 | Basic semantic/vector retrieval feeding context to LLM | Baseline query trace with relevant retrieved chunks | 6 |
| A04 | Hybrid vector and keyword/BM25 search | Query traces showing both ranked lists and combined results | 6 |
| A05 | Reranking after initial retrieval and before generation | Candidate ordering before/after reranking | 6-7 |
| A06 | Relevant conversation memory | Follow-up about carry-forward resolves to previously discussed leave policy | 7 |
| A07 | Grounded answers identifying source documents | Each cited document exists in retrieved evidence; inspect source text | 7 |
| A08 | Streamlit chat, history, clear/reset, retrieved sources, basic errors | Demonstrate each UI action and error path | 7-8 |
| A09 | Avoid unsupported claims; clearly state information not found | Answerable and unsupported-question checks | 8 |
| A10 | Demonstrate applicable LangChain/RAG techniques with structured architecture | Modular source plus explanation of implementation | 8-9 |
| A11 | Complete clean modular source; no unnecessary hardcoding | Source review and automated checks | 13 |
| A12 | README title, problem, solution, architecture diagram, stack, structure, setup, env, run, samples, decisions, limitations | Fresh-machine walkthrough; real samples and outputs | 13-14 |
| A13 | Sufficient sample input data and sample output | Checked-in fictional corpus and actual captured answers | 1, 14 |
| A14 | Short video OR live demonstration of major features | Video artifact or documented live-demo plan | 14 |
| A15 | GitHub repository with source, README, sample data, requirements, example config/env, diagram; no secrets | Repository URL and tracked-file review | 14 |
| A16 | Functional completeness, correct GenAI use, architecture, depth, quality, errors, UX, docs, engineering practices, explainability | Working demo, meaningful tests, basic logging, design explanation | 14-16 |

## Additional confirmed user requirements

These extend the assessment; they are not attributed to the PDF.

| ID | Requirement | Acceptance criterion |
| --- | --- | --- |
| U01 | PDF, DOCX, TXT loading, cleaning, chunking, metadata preservation | Each format loads; filename and available page/section/chunk location survive transformation; malformed inputs fail gracefully |
| U02 | File and chunk SHA-256; new/modified/unchanged/deleted detection | Fixtures cover all four states, repeated scans, content edits, and deletions |
| U03 | Embedding reuse with separate provenance | Unchanged compatible chunks cause no embedding calls; duplicate content retains every source reference; model/preprocessing changes invalidate incompatible reuse |
| U04 | Consistent updates | Readers retain the previous complete index during rebuild; failed build leaves it queryable; successful update removes deleted references consistently |
| U05 | Semantic, BM25, RRF hybrid, cross-encoder reranking | Deterministic ranking checks plus real retrieval comparisons |
| U06 | Query rewriting and conversation isolation | Follow-up intent resolved without invented constraints; reset clears session memory; sessions do not leak history |
| U07 | Verifiable citations and abstention | Evidence references resolve to actual retrieved text; missing/invalid evidence triggers a supported limitation or abstention |
| U08 | Actual baseline/hybrid/reranked evaluation | Same fixed question set; report faithfulness, response relevancy, context precision/recall, citation accuracy, latency; raw outputs and run metadata retained |
| U09 | Reproducible configuration and tests | Isolated dependency installation, validated settings, meaningful Pytest coverage, documented commands and real results |
| U10 | Fictional enterprise dataset | Module 1 supplies 12 NexaCore PDF/DOCX/TXT documents and 50 cases with a 30/20 stratified split; offline validation passes; native DOCX visual review remains pending |

Metric definitions and the local judge/RAGAS provider are implemented; numeric quality acceptance thresholds remain unapproved. Reranking improvement must be measured, never assumed. No numeric quality target has been approved.

## Submission gate

All A/U items must have actual evidence or an explicitly accepted limitation before submission. Include a reproducible evaluation command, corpus/version information, a demo path, and limitations. Module 1 supplies sample input documents and authored evaluation references. Module 5 supplies generated answer samples, RAG feature tests and development demonstrations with recorded failures. UI and formal evaluation are implemented; the owner's final assessed demo and repository delivery remain pending. Module 1 QA tests are dataset tests, not RAG feature tests.

## Module 2 acceptance evidence

Implemented and tested: deterministic protected-root discovery, normalized source identities, three-format shared extraction, real PDF page/section/policy/version metadata, conservative cleaning, 800/100 configurable section/recursive chunking, independent SHA-256 identities, pure incremental planning, unchanged parsing skip, processing-fingerprint invalidation, duplicate occurrence handling, metadata updates, fail-closed errors and candidate-only CLI outputs.

Actual corpus run: 12 documents, 72 chunks/unique canonical contents, zero embeddings. Valid published-state fixture run: 12 unchanged, zero parsed, zero new content. Temporary mutation demonstrations cover modification, deletion, duplicate addition/removal, failures and configuration changes. Full suite: 86 tests passed; isolated dependency check clean. See docs/MODULE2_REPORT.md for actual outputs and three full representative chunks. At the historical Module 2 checkpoint, no real published ingestion state or index publisher existed; Modules 3-5 supersede that boundary. The original dataset manifest is preserved.

## Module 3 acceptance evidence

Implemented and tested: Ollama `nomic-embed-text` provider (digest-based identity, task prefixes, batching, bounded retries, `truncate=false`, response validation), SQLite embedding cache keyed by content hash plus embedding fingerprint with per-vector checksums, one cosine ChromaDB collection per generation with explicit embeddings and full provenance metadata, a SQLite generation registry whose active pointer is switched in one transaction after full validation and a source recheck, a single-writer OS lock, abandoned-build tracking (staging retained since D22), repair of a missing/corrupt active index, pinned readers and a minimal semantic query.

Actual real-model run on the canonical corpus: 12 documents, 72 occurrences, 72 unique contents, 72 cache misses embedded in 3 requests; unchanged rerun 0 requests and no new generation. Real temporary-copy scenarios measured U03/U04 behaviour (modified 71 hits/1 miss; deleted 66 occurrences/0 requests; duplicate 72 occurrences/66 unique/0 requests; shared deletion keeps 6 duplicate occurrences; injected failure leaves the previous generation active; preprocessing change 0 hits). Offline suite 129 passed; real-model tests 2 passed. See docs/MODULE3_REPORT.md. These are storage and plumbing checks; no retrieval-quality metric has been measured.

## Module 4 acceptance evidence

Implemented independently executable semantic baseline, generation-consistent BM25/RRF hybrid and local cross-encoder reranked retrieval. Initial settings 10/10/60/15/5 are validated, not evaluated optimal values. Real development-only traces, metadata/identity preservation, temporary successful/failed publication and cache refresh checks are recorded in docs/MODULE4_REPORT.md. Offline suite: 160 passed; real-model suite: three passed; ten consecutive offline repetitions passed. Provider factory added; failed staging retained to remove deletion from failure handling. Chroma root cause and controlled cleanup remain unresolved. No formal quality metrics or answer generation are claimed.

## Module 5 acceptance evidence

Single-turn baseline/hybrid/reranked retrieval now feeds the same LangChain prompt and Qwen2.5:7b JSON-schema generation provider. Whole-group context budgeting, claim-level label/quote validation, application metadata citations, no-evidence abstention and distinct operational/validation errors are implemented. One repair maximum; answering never publishes. Final tests: 202 offline and six actual-model smoke tests passed; pip check clean. Actual development answers, raw failed attempts, injection observations, usage/resources and cold/warm timing are in docs/MODULE5_REPORT.md. False abstention, incomplete approvals and cross-reference evidence limits remain explicit. This supports A03/A07/A09 demonstrations, not a semantic-correctness or hallucination-rate guarantee. Memory/UI/formal evaluation remain unauthorized next work.

## Module 6 acceptance evidence

Bounded process-local session memory, explicit session creation/history/reset/release, standalone rewriting through the existing Qwen provider with a Pydantic schema and deterministic partial checks, a conversational pipeline that answers once per question with fresh retrieval, and an interactive CLI. Module 5 follow-ups: typed operational errors for malformed metadata/provenance/reader storage failures, retrieved/admitted/omitted/cited evidence trace and explicit client lifecycle. Final tests: 264 offline (three runs) and nine real-model passed; pip check clean. Actual demonstrations, prompt v1-v3 evidence, latency/tokens and failures (rewrite drift, downstream false abstention) are in docs/MODULE6_REPORT.md. No rewrite-fidelity or injection-resistance metric is claimed.

## Module 7 acceptance evidence

Local Streamlit Employee Knowledge Assistant (A08): chat with multi-turn history, reset, per-browser session isolation, grounded answers with application citations, retrieved-source panel with separate stage scores, loading indicator, safe messages for all six statuses, mode selector (default reranked), real knowledge-base status and diagnostics. One cached service stack per process; every question calls `ConversationPipeline.ask` exactly once. Server bound to 127.0.0.1; no external fonts, images or analytics. Final tests: 314 offline and ten real-model passed; pip check clean. Browser QA with 12 screenshots and actual outcomes (including one retained validation failure) is in docs/MODULE7_REPORT.md. No authentication, upload, deployment or formal evaluation.

## Module 8 Phase A acceptance evidence

Baseline, hybrid and reranked modes evaluated on the same fixed 30-case development split with deterministic retrieval metrics (Hit/MRR/Precision/Recall@K, coverage), a fixed answer rubric, abstention confusion matrix, citation integrity, local rubric judge, RAGAS 0.4.4 (faithfulness, answer relevancy, context precision with reference, context recall), latency and tokens, conversational rewrite judgement, manifests and fingerprints. Original benchmark, failure analysis, four single-variable experiments and a selected-configuration rerun are recorded in `docs/evaluation/` and `docs/MODULE8_PHASE_A_REPORT.md`. Freeze proposal pending; the held-out benchmark (Phase B) has not been executed. No numeric acceptance thresholds have been approved; reported values are local-LLM estimates on a small sample.

## Out of immediate scope (optional extensions, unchanged)

LangGraph, agentic RAG, MCP, CrewAI, Graph RAG, multimodal processing, Docker, cloud hosting, caching beyond required embedding reuse, rate limiting, advanced retries and observability are optional extensions. They must not displace required features within the two-day target.

## Module 9 final verification checkpoint

Module 8 Phase B is approved for progression. Module 9 reproducibility and submission preparation are complete for owner review: fresh main/evaluation installs and pip checks passed; 496 offline and 11 real-model tests passed; isolated public-data smoke and development-only evaluation passed. Frozen source/configuration/models, historical active index and all original evaluation artifacts are unchanged. Required owner video/live demonstration and GitHub delivery remain pending separate authorization/action. No staging, commit, push, publication or deployment.

See `docs/ASSESSMENT_COMPLIANCE.md` and `docs/MODULE9_FINAL_SUBMISSION_REPORT.md` for actual statuses; no 100% assessment-completion claim is made.
