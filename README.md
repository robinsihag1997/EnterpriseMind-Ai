# EnterpriseMind AI

Current application: authorized dashboard/document-management revision, 10 December 2026. Use the six-page sidebar and choose Mutable workspace for uploads. See the post-evaluation dashboard section below and [review report](docs/DASHBOARD_AND_INGESTION_REPORT.md). The historical evaluation freeze does not certify the changed live source. Browser visual QA remains pending.

After the 10 December routing fixes, restart the running Streamlit process to refresh cached services. Routing diagnostics now include sanitized validation field/error codes. This patch received syntax verification only; follow-up resolution, discovery and multi-question behavior await manual acceptance.

A local-first Employee Knowledge Assistant for IIT Patna's **Project 2: Enterprise Knowledge
Assistant with Advanced RAG**. It answers questions about twelve fictional NexaCore company
documents with retrieved evidence, citations and conversational follow-ups. This is an
**academic prototype**, not a production deployment or a correctness guarantee.

## Motivation and features

Policies span several formats. Keyword search misses paraphrases; an LLM alone can invent
details. EnterpriseMind combines semantic search and BM25, optional cross-encoder reranking,
evidence-constrained generation and application-validated citations. Evaluation compares all
three modes rather than assuming advanced retrieval must outperform baseline.

- PDF/DOCX/TXT ingestion, section-aware chunks and incremental change detection.
- SHA-256 identities, compatible embedding reuse and versioned index publication.
- Semantic, RRF hybrid and hybrid-plus-reranking retrieval.
- Structured grounded generation, source quotations, abstention and explicit failure statuses.
- Bounded session memory, intent routing with adaptive history and standalone rewriting, and Streamlit
  chat/history/reset/sources/diagnostics.
- Deterministic metrics, a local rubric judge and RAGAS in a separate environment.

## Architecture and design

```mermaid
flowchart TD
    Docs[Local PDF / DOCX / TXT] --> Prepare[Capture, extract, clean, section chunks, SHA-256]
    Prepare --> Plan[Incremental candidate plan]
    Plan --> Cache[SQLite compatible embedding cache]
    Cache --> Embed[Ollama embeddings for misses]
    Embed --> Build[Validated new Chroma generation]
    Build --> Pointer[SQLite active-generation pointer]
    Pointer --> Pin[Reader pins one generation]
    Pin --> Vector[Semantic search]
    Pin --> Keyword[In-memory BM25 for this generation]
    Query[Question and isolated session] --> Rewrite[Intent router: intent, history, rewrite; max 2 calls]
    Rewrite -->|greeting, capability, out of scope| Fixed[Fixed reply, no retrieval]
    Rewrite -->|document discovery| Catalog[Active-index document metadata]
    Rewrite -->|policy question or summary| Vector
    Rewrite --> Keyword
    Vector --> Modes[Baseline / RRF hybrid / cross-encoder reranked]
    Keyword --> Modes
    Modes --> Context[Whole-group evidence budget]
    Context --> Generate[Local Qwen JSON-schema generation]
    Generate --> Validate[Draft, label, quote and provenance validation]
    Validate --> UI[Streamlit answer, citations or safe status]
    UI --> Memory[Completed-turn memory; never evidence]
    Memory --> Rewrite
```

**Ingestion and reuse:** only `data/documents` is ingested. Planning never embeds or publishes.
File, content and occurrence hashes distinguish changes and duplicate sources. Cache reuse also
requires compatible model digest, dimensions, prefixes and preprocessing. Corrupt vectors are
regenerated. Validate a separate Chroma generation before publishing one transactional SQLite
pointer; previous and failed generations remain retained. The stores have no shared transaction.

**Retrieval:** baseline uses semantic search; hybrid adds BM25 and RRF `Σ 1/(60 + rank)`;
reranked mode cross-encodes up to 15 fused candidates. All return up to five chunks from one
pinned generation. Scores rank evidence; they are not correctness probabilities.

**Grounding:** a shared LangChain prompt/Pydantic schema, duplicate-text grouping with all source
occurrences, whole-group evidence admission under a 5,000-byte budget, and application-resolved
labels/quotations. One repair is allowed. Abstention, validation failure and operational failure
are distinct. Citation integrity does not prove entailment or completeness.

**Memory/UI:** up to ten completed turns/8,000 history bytes (initial design values), distinct
session IDs, reset epochs and fresh retrieval for each question. One structured Qwen call
(`intent-router-v2`) returns intent, history needs, relevant turn IDs and a standalone question
from the latest three turns; Python validates it and may make one second call (history expansion
to ten turns, or a re-check of a missed reference). Routing sees prior user questions/status, never
prior assistant answer text. Post-evaluation revision: historical benchmark scores do not apply to
it (see `docs/learning/ADAPTIVE_MEMORY_AND_INTENT_ROUTING.md`). Streamlit caches services and performs inference only on submission.
Shared requests serialize; history is process-local and lost on restart.

Stack: Python 3.11.9, Pydantic, LangChain core/text splitters, Ollama `nomic-embed-text` (768-d),
`qwen2.5:7b` (Q4_K_M, temperature 0, context 8192/output 1024), ChromaDB, SQLite, rank-bm25,
Sentence Transformers cross-encoder on CPU, Streamlit, Pytest and RAGAS 0.4.4.

## Windows setup

Prerequisites: Windows x64, Python **3.11.9**, Ollama, sufficient disk/RAM and the local model
files. Measured runs used an RTX 5070; CPU PyTorch is for reranking, while Ollama independently
uses available GPU resources. No paid services or cloud keys are required.

```powershell
py -3.11 -m venv .venv
# Install CPU torch first, then the unchanged pins.
.\.venv\Scripts\python.exe -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -c "import torch; print(torch.__version__, torch.version.cuda)"
py -3.11 -m venv .venv-eval
.\.venv-eval\Scripts\python.exe -m pip install -r requirements-eval.txt
.\.venv-eval\Scripts\python.exe -m pip check
```

The [official CPU index](https://download.pytorch.org/whl/cpu/torch/) supplies the pinned Windows
CPython 3.11 wheel. [Reproducibility results](docs/REPRODUCIBILITY.md) distinguish clean installs
from existing-environment checks. Preserve existing environments during verification. If C has
little free space, set process `TEMP`/`TMP` to an existing directory on a drive with room.

For a **new machine only**, provision required models (Module 9 did not replace model files):

```powershell
ollama pull nomic-embed-text
ollama pull qwen2.5:7b
.\.venv\Scripts\python.exe -c "from huggingface_hub import snapshot_download; snapshot_download('cross-encoder/ms-marco-MiniLM-L6-v2', revision='233902d25c440f23af6f7d6e94d2946bac0bee0a')"
(Invoke-RestMethod http://127.0.0.1:11434/api/tags).models | Select-Object name,digest
```

Start Ollama locally if needed. The reranker loads local cached files only. A moving Ollama tag
does not establish historical identity: generation digest is pinned in `config.yaml` as
`845dbda0ea48ed749caafd9e6037047aa19acfcfd82e704d7ca97d631a0b697e`; historical embedding digest
is `0a109f422b47e3a30ba2b10eca18548e944e8a23073ee3f3e947efcf3c45e59f`.
Do not silently substitute different models if unavailable.

`config.yaml` centralizes settings. `.env.example` documents process overrides; `.env` is **not
automatically loaded**. Empty overrides are ignored. Changing embedding identity may invalidate
an existing index. CLI scripts resolve `src` without an editable installation.

## Index, launch and ask

For a new checkout without an index:

```powershell
.\.venv\Scripts\python.exe -m scripts.ingest_documents --dry-run
.\.venv\Scripts\python.exe -m scripts.ingest_documents --publish
.\.venv\Scripts\python.exe -m scripts.ingest_documents --inspect
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1
```

Open Streamlit's local URL. Ask a question, expand citations/evidence/diagnostics, select a mode
and reset the conversation. The assessment machine already has its historical index: **do not
rebuild it for the demo**. Use isolated paths for reproducibility verification.

```powershell
.\.venv\Scripts\python.exe -m scripts.ask "What is the minimum password length and is MFA mandatory?" --mode baseline
.\.venv\Scripts\python.exe -m scripts.retrieve "NC-IT-001 password requirements" --mode hybrid
.\.venv\Scripts\python.exe -m scripts.chat --mode reranked --diagnostics
```

Actual stored development example: “How many earned leave days does a regular full-time employee
accrue per completed month?” → “Regular full-time employees accrue 1.5 days of earned leave per
completed month of service. [E1]”. Fresh inference may differ. See actual citations, multi-document,
adversarial, conversation and failure examples in [sample inputs/outputs](docs/SAMPLE_INPUTS_OUTPUTS.md).

## Testing and evaluation

```powershell
.\.venv\Scripts\python.exe -m pytest -q --ignore=tests/test_dataset.py
.\.venv\Scripts\python.exe -m pytest -q -m requires_models
# Development only; use a new run name.
.\.venv\Scripts\python.exe -m scripts.evaluate --split development --run-name demo-dev --cases NC-Q001 NC-Q040
```

Default tests mock model calls; real-model checks are opt-in. The excluded owner-only dataset
integrity module requires private authoring/combined records; run the complete suite without
`--ignore` only in the retained private assessment workspace. Do not publish protected inputs.
Historical final verification:
493 offline/11 real-model tests passed. [Module 9 results](docs/MODULE9_FINAL_SUBMISSION_REPORT.md)
separately record fresh-install and final regression checks.

The fixed split is 30 development/20 protected cases. Section-level deterministic retrieval metrics,
rubric outcomes and RAGAS are separate evidence families. References are evaluator-only inputs.
Success counts complete answers and correct abstentions over planned cases; missing is not zero.
Correctness and RAGAS scores are **local-model estimates**, with same-model bias and weak calibration.

**Disclosure for all protected views below:** NC-Q003/Q039/Q046 were confirmed exposed; NC-Q035
has possible weak exposure. AI-assisted original authorship means prior knowledge of all records
cannot be excluded. Neither exclusion subset is independently authored or proven untouched.
All three views derive from the same preserved final run.

| Result | Baseline | Hybrid | Reranked |
| --- | --- | --- | --- |
| Selected development success | 16/30 | 15/30 | 14/30 |
| Primary final success | 12/20 | 11/20 | 12/20 |
| Strict subset (excludes all four IDs) | 10/16 | 9/16 | 10/16 |
| Confirmed-exclusion subset (three confirmed IDs) | 11/17 | 10/17 | 11/17 |
| Final deterministic Recall@5 (n=18) | 0.917 | 0.917 | 0.898 |
| Faithfulness, conditional on answering | 1.000, n=13 | 0.972, n=12 | 0.974, n=13 |
| False abstentions | 5/18 | 6/18 | 5/18 |
| Conversation full rewrite success | 0/2 | 0/2 | 0/2 |

Final execution: 60 case-mode records, 66 pipeline requests, three separate warm-ups, 184/184
RAGAS scores, no missing/evaluator-failed scores. Advanced retrieval did not establish overall
superiority. Higher conditional faithfulness does not imply complete answers.
[All metrics/denominators](docs/evaluation/FINAL_EVALUATION_SUMMARY.md),
[development comparison](docs/evaluation/DEVELOPMENT_VS_HELD_OUT.md),
[scientific limitations](docs/evaluation/EVALUATION_LIMITATIONS.md).

Protected inference/judging/RAGAS are complete and must not be repeated. Frozen artifacts remain
private locally. The `--phase all` continuation metadata-read caveat is documented; frozen code
was not changed to remove it.

## Repository and submission

```text
app.py, config.yaml           Streamlit entry point and settings
requirements*.txt             Separate pinned app/evaluation dependencies
src/enterprisemind/            Ingestion, embeddings, storage, retrieval, generation,
                              memory, pipelines, services, UI, evaluation
scripts/, tests/              CLIs, development tools, tests and reproducibility helpers
data/documents/               Twelve public fictional sample documents
data/evaluation/              Public development data/split; protected records stay private
docs/                         Architecture, samples, evaluation, demo and learning
tmp/, outputs/, data/indexes/  Ignored local state; never a source distribution
```

[Compliance matrix](docs/ASSESSMENT_COMPLIANCE.md), [submission checklist](docs/SUBMISSION_CHECKLIST.md),
[5–7 minute demo script](docs/DEMO_SCRIPT.md), [safe public inventory](docs/PUBLIC_STAGING_INVENTORY.md),
[architecture](ARCHITECTURE.md), [code reading guide](docs/learning/PROJECT_CODE_READING_GUIDE.md) and
[final viva guide](docs/learning/FINAL_VIVA_MASTER_GUIDE.md) support review and owner learning.
AI agents assisted implementation; independent understanding must be demonstrated. Publication
and recording/live demonstration remain owner actions. Nothing is staged, committed, pushed or deployed.

## Limitations and future improvements

Small fictional corpus/sample; exposure/authorship uncertainty; same-model bias; false abstention
and incomplete answers; unresolved follow-ups; non-exhaustive relevance labels; citation integrity
without entailment proof; temperature-zero nondeterminism; conservative budgeting; serialized
inference/process-local memory; no authentication/deployment; native DOCX visual QA limitation;
unresolved historical Chroma root cause and retained generations. Eligibility is the evaluator's decision.

Future possibilities, **not implemented or authorized tuning now**: independent human/second-model
evaluation, better relevance labels, abstention/rewrite improvements on new development data,
exact tokenizer budgeting, reader-safe cleanup and separately designed secure multi-user deployment.
Historical protected outcomes remain final.
# Post-evaluation dashboard revision

The application now provides Overview, AI Assistant, Knowledge Base, Document Ingestion, Analytics and Evaluation, and Settings. Choose **Mutable workspace** for staged PDF/DOCX/TXT uploads, explicit replacements, confirmed deletions and incremental publication. The assessment workspace is read-only in the dashboard. Uploaded documents become available to the assistant in that same mutable workspace after successful publication.

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1 --server.port 8503
```

Upload → Analyze changes → Process and Publish → AI Assistant. Upload limits live in `config.yaml` under `dashboard`. Mutable sources/index/cache are isolated under ignored `data/workspaces/mutable`; do not run the historical ingestion CLI against the parent source-revisions directory. The existing CLI and historical evaluation commands below retain their original scope.

This live revision has a different source fingerprint from the historical evaluated version. [Review report](docs/DASHBOARD_AND_INGESTION_REPORT.md), [learning walkthrough](docs/learning/DASHBOARD_AND_INGESTION_WALKTHROUGH.md), [actual synthetic smoke](docs/artifacts/dashboard_smoke.json), [revision hashes](docs/artifacts/dashboard_revision.json). Browser screenshots/desktop/narrow verification remain pending because the browser host is unavailable. An intermittent old-generation Chroma reader failure remains unresolved; the report records both the failure and later successful smoke/tests.

