# EnterpriseMind AI

A local Enterprise Knowledge Assistant built for the IIT Patna–USDC GenAI final assessment
(Project 2, Advanced RAG). Ask a question about company policy: the assistant finds the relevant
passages in twelve fictional NexaCore documents, answers with exact quotes, cites each source,
understands follow-up questions, and says so when the documents do not contain the answer.

Everything runs on your machine by default. An optional Hybrid mode can send the chat stages to a
hosted model while ingestion, embeddings, search and reranking stay local.

This is an academic prototype. The current revision was evaluated on 55 repeated **development**
questions only (one run, one reviewer); no held-out accuracy is claimed (see [Evaluation](#evaluation)).

## Features

- Loads PDF, DOCX and TXT files and keeps section and page provenance.
- Section-aware chunking (800 characters, 100 overlap); SHA-256 hashes for every file and chunk,
  so only new or changed text is re-embedded.
- Persistent ChromaDB index, published atomically through one SQLite pointer: a failed build never
  replaces the working index.
- Three retrieval modes: `baseline` (semantic), `hybrid` (semantic + BM25 merged with Reciprocal
  Rank Fusion) and `reranked` (hybrid + cross-encoder, the default).
- Per-session conversation memory; follow-up questions are rewritten into standalone questions.
- Structured answers in which every claim carries an exact quote. Python verifies each quote against
  its cited passage, builds the citations itself and reports insufficient evidence when the
  documents do not support an answer.
- Streamlit chat with history, reset, sources, the question actually searched, optional diagnostics
  and a document dashboard.
- Offline tests with fake models, and evaluation tools kept separate from the application.

## Architecture

Indexing and answering are separate flows that share one published index. Conversation history is
used only to understand the question; earlier answers are never used as evidence.

```mermaid
flowchart TD
    Files[PDF / DOCX / TXT in data/documents] --> Prepare[Sections, chunks, SHA-256]
    Prepare --> Embed[Reuse cached vectors; embed new chunks]
    Embed --> Publish[Validate new Chroma generation, switch SQLite pointer]
    Question[Question + session history] --> Route[Stage 1: action / Stage 2: standalone question]
    Route -->|search| Retrieve[Semantic 10 + BM25 10]
    Publish --> Retrieve
    Retrieve --> Rank[RRF k=60, cross-encoder on 15, keep 5]
    Rank --> Context[Admit whole passages within the budget]
    Context --> Answer[Qwen2.5:14b JSON: claims with exact quotes]
    Answer --> Check[Verify quotes, labels, numbers; build citations]
    Check --> Chat[Show answer and sources; remember the turn]
    Route -->|other| Direct[Fixed reply, document list or clarification]
```

One chat message, from the real entry point:

```text
app.py -> ui/screens/dashboard.py run_dashboard -> ui/screens/assistant.py -> ui/state.py ask_question
pipelines/conversation.py   ConversationPipeline.ask
    memory/store.py            snapshot of this session's history
    memory/router.py           stage 1 picks the action; stage 2 writes standalone question(s)
pipelines/answering.py      AnsweringPipeline.answer (once per standalone question)
    retrieval/pipeline.py      semantic -> BM25 -> RRF -> cross-encoder -> top 5
    generation/context.py      admit whole passages that fit the prompt budget
    generation/prompts.py      answer prompt grounded-single-turn-v10 (LangChain templates)
    generation/verification/   JSON, exact-quote, citation and number checks
```

### Folder structure

```text
app.py                     Streamlit entry point
config.yaml                All non-secret settings (validated by core/config.py)
requirements.txt           Pinned application dependencies (requirements-eval.txt: RAGAS only)
src/enterprisemind/
    core/                  Settings and the shared number reader
    ingestion/             documents/ (find, read, extract), processing/ (chunk, hash, plan changes)
    embeddings/            Embedding contract and Ollama client
    storage/               vector/ (Chroma generations), metadata/ (SQLite registry, embedding cache)
    retrieval/             Semantic search, BM25, RRF, cross-encoder reranking
    memory/                Session store, two-stage router, rewrite number/negation checks
    generation/            Prompts, Ollama and hosted chat clients, context budget
        verification/      Quote, citation and consistency checks; unverified-draft display
    pipelines/             Indexing, single-question answering, the conversation
    services/              Shared services, readiness checks, document workspace
    ui/                    screens/ (assistant, dashboard, settings), components/ (chat, diagnostics)
    evaluation/            Development evaluation: execution, metrics, judge, dataset gate
data/documents/            The twelve fictional source documents (5 PDF, 5 DOCX, 2 TXT)
data/evaluation/           Development dataset and split manifest
scripts/                   Command-line tools (readiness, ingest, ask, chat, retrieve, evaluate)
tests/                     Offline tests with fake models; real-model tests are opt-in
docs/                      EVALUATION.md, evaluation records, screenshots
```

### Data files

| File | Purpose |
| --- | --- |
| `data/documents/` | The twelve fictional policy documents; the only files that are ingested. |
| `data/manifest.json` | Corpus authoring record: file name, policy ID, size and SHA-256 of each source document. Tests use it to confirm ingestion never modifies the corpus; it is not the ingestion state. |
| `data/validation_report.json` | Corpus validation record: the same documents with extracted character counts and the overall status (`passed`). |
| `data/evaluation/development_dataset.json` | Public development dataset: 30 cases with questions, reference answers and expected sources, used by `scripts.evaluate`. |
| `data/evaluation/split_manifest.json` | Split manifest: the development and held-out case IDs, so the evaluation gate can check that the splits never overlap. |
| `data/evaluation/held_out/AGENTS.md` | Public boundary notice. The held-out records themselves are intentionally excluded from the repository. |

Both corpus records were produced by the private dataset generator and validator, which are not part
of this repository.

## Prerequisites

- Python 3.11 (developed on Windows x64 with Python 3.11.9).
- [Ollama](https://ollama.com) running locally.
- About 9 GB of disk for the local models (`qwen2.5:14b` ≈ 9 GB, `nomic-embed-text` ≈ 0.3 GB) and
  about 2 GB for the Python environment (PyTorch, CPU build). The 14B model is comfortable with a
  12 GB GPU; it also runs on CPU, slowly.
- No API key is needed for the default Offline mode.

## Offline setup

Commands are for Windows PowerShell from the repository root; on Linux/macOS use
`.venv/bin/python` instead of `.\.venv\Scripts\python.exe`.

1. Create the environment and install the pinned dependencies (CPU PyTorch first):

   ```powershell
   py -3.11 -m venv .venv
   .\.venv\Scripts\python.exe -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   .\.venv\Scripts\python.exe -m pip check
   ```

2. Download the models. The reranker is loaded from the local Hugging Face cache only, at the
   revision pinned in `config.yaml`, so fetch it once:

   ```powershell
   ollama pull qwen2.5:14b
   ollama pull nomic-embed-text
   .\.venv\Scripts\python.exe -c "from huggingface_hub import snapshot_download; snapshot_download('cross-encoder/ms-marco-MiniLM-L6-v2', revision='233902d25c440f23af6f7d6e94d2946bac0bee0a')"
   ```

   Model digests and embedding dimensions are checked against `config.yaml`. If `ollama pull`
   resolves a different digest, review the change deliberately rather than editing the digest to
   pass the check; a different embedding model requires rebuilding the index.

3. Check that everything is ready:

   ```powershell
   .\.venv\Scripts\python.exe -m scripts.check_readiness
   ```

[.env.example](.env.example) lists optional overrides (Ollama URL, reranker device, hosted keys).
They are read from the process environment, not from a file.

## Document ingestion

Plan the changes, publish a new index generation, then inspect it:

```powershell
.\.venv\Scripts\python.exe -m scripts.ingest_documents --dry-run
.\.venv\Scripts\python.exe -m scripts.ingest_documents --publish
.\.venv\Scripts\python.exe -m scripts.ingest_documents --inspect
```

Only `--publish` writes index state. Running it again after a document changes re-embeds only the
new or changed chunks. Keep only source documents in `data/documents`.

## Launching the application

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1
```

Open `http://127.0.0.1:8501`. The default page is the AI Assistant; **New conversation** clears the
chat and its memory. Command-line alternatives:

```powershell
.\.venv\Scripts\python.exe -m scripts.chat --mode reranked --diagnostics
.\.venv\Scripts\python.exe -m scripts.ask "What is the minimum password length and is MFA mandatory?"
.\.venv\Scripts\python.exe -m scripts.retrieve "How many earned leave days do I get?" --mode hybrid
```

Default Offline configuration (`chat.mode: offline` in `config.yaml`):

| Stage | Model and setting |
| --- | --- |
| Intent and query understanding | Ollama `qwen2.5:14b`, router `two-stage-router-v8` |
| Answer generation | Ollama `qwen2.5:14b`, prompt `grounded-single-turn-v10`, temperature 0, context 8192 |
| Retrieval | `reranked`: semantic 10 + BM25 10, RRF k=60, cross-encoder on 15, keep 5 |
| Embeddings | Ollama `nomic-embed-text` (768 dimensions) |
| Memory | RAM only, per browser session: 10 turns, 8,000 bytes, 100 sessions |

## Optional hosted chat (Hybrid mode)

Hybrid mode lets the chat stages (intent, understanding, answer) use OpenAI, Google Gemini,
Anthropic Claude or an approved OpenAI-compatible endpoint. All providers go through the same
LangChain-based client and the same validation; ingestion, embeddings, retrieval and reranking stay
local. Install only the integration you need:

```powershell
.\.venv\Scripts\python.exe -m pip install -c requirements.txt "langchain-openai==1.8.7"      # OpenAI or compatible
.\.venv\Scripts\python.exe -m pip install -c requirements.txt "langchain-google-genai==4.5.4" # Gemini
.\.venv\Scripts\python.exe -m pip install -c requirements.txt "langchain-anthropic==1.9.0"    # Claude
```

Then open **Settings**, choose **Hybrid**, enter the provider and model ID, and either enter a key
for the browser session or set `OPENAI_API_KEY`, `GOOGLE_API_KEY` or `ANTHROPIC_API_KEY` before
launch. Compatible endpoints must be listed exactly in `ENTERPRISEMIND_APPROVED_CHAT_ENDPOINTS`.
Review what each hosted stage will receive, give consent and choose **Save & Apply**; the
conversation is kept. **Test Connection** makes up to three real (possibly billed) calls.

Keys are never written to disk. With `ENTERPRISEMIND_LOCAL_PROFILE=yes`, **Save & Apply** stores
only the non-secret profile in the ignored `.operator/preferences.json`. For the terminal chat, set
`chat.mode: hybrid` in `config.yaml`, supply keys through the environment and set
`ENTERPRISEMIND_HOSTED_CHAT_CONSENT=yes`. The hosted adapters are tested with mocks; live
qualification of each provider is the user's responsibility.

## Example questions

Recorded Offline answers from a 16 December development run on an earlier revision (temperature 0;
fresh output can differ). An arrow marks a follow-up in the same conversation.

| Question | Recorded answer | Sources |
| --- | --- | --- |
| How many earned leave days does a regular full-time employee accrue per completed month? | Regular full-time employees accrue 1.5 earned leave days per completed month of service. | `leave_policy.pdf` S1 |
| → *What about carry-forward?* (searched: "What are the rules for carrying forward earned leave days for full-time employees?") | Regular full-time employees can carry forward up to 6 unused earned leave days into the next leave year, which must be used by 30 June of that year. | `company_faqs.txt` S1, `leave_policy.pdf` S2 |
| Forget travel. Tell me about health insurance. → *Does it cover parents?* | The health insurance provided by the company does not cover parents. | `employee_benefits.pdf` S1 |
| Claim kitne din ke andar submit karna hai? | Non-travel claims must be submitted within 30 calendar days of the expense date. Travel claims must be submitted within 15 calendar days after the trip ends. | `reimbursement_policy.docx` S2, `travel_policy.pdf` S5, `company_faqs.txt` S3 |
| What is the salary of the CEO? | The supplied company evidence is insufficient to answer this question. | – |

Other things to try: "What is the minimum password length and is MFA mandatory?", "Who approves a
domestic trip costing INR 26,000?", "Can interns work from home?", "What documents do you have?".

Screenshots of an earlier layout (11 December; the assistant is now the start page and Settings is
simpler): [welcome](docs/artifacts/module9_screenshots/01_welcome.png),
[grounded answer](docs/artifacts/module9_screenshots/02_grounded_answer_citation.png),
[multi-turn](docs/artifacts/module9_screenshots/03_multi_turn.png),
[evidence and diagnostics](docs/artifacts/module9_screenshots/04_evidence_and_diagnostics.png),
[insufficient evidence](docs/artifacts/module9_screenshots/05_insufficient_evidence.png).

## Tests

There are three kinds of checks. Passing tests show that the code behaves as specified with
scripted model replies; **they do not measure how many real questions are answered correctly.**

1. **Offline unit and regression tests** (default). Fake models, temporary indexes, no network and
   no Ollama needed:

   ```powershell
   .\.venv\Scripts\python.exe -m pytest -q
   ```

   Last runs (16 December 2026, a clean copy of only the published files, 17 real-model tests
   deselected): a fresh Python 3.11 environment installed from `requirements.txt` gave 698 passed,
   3 skipped (the optional Gemini cases below), 0 failed and 37 expected failures in 59 seconds;
   with the Gemini integration installed, 701 passed.
   - The 37 expected failures are strict `xfail` markers for accepted query-rewrite risks in
     `tests/test_router.py`, kept visible on purpose.
   - One test that publishes an index during retrieval has failed intermittently with a Chroma read
     error and passed on rerun; its cause is unverified.

2. **Optional provider integration tests.** Hosted-provider tests use mocks; three cases exercise
   the real Gemini error adapter and are skipped unless the optional integration is installed:

   ```powershell
   .\.venv\Scripts\python.exe -m pip install -c requirements.txt "langchain-google-genai==4.5.4"
   ```

   Real-model tests (`-m requires_models`) call local Ollama models and need the models above and an
   ingested index. No test calls a hosted model.

3. **Real-model development evaluation.** Answers real questions with the local models and is
   graded against references; see [Evaluation](#evaluation). It is not part of the test suite.

## Evaluation

All numbers are **development observations on 55 repeated development questions, one run per
question, graded by one unblinded reviewer**. They are not held-out accuracy and are **not
statistically conclusive**. Full details, per-case failures and the historical records are in
[docs/EVALUATION.md](docs/EVALUATION.md) and [docs/evaluation/](docs/evaluation/).

Final comparison on the current revision (16–17 December; router v8, answer v10, identical local
retrieval, index and settings; only the chat models differ):

| Configuration | Complete | Partial | Failed | Complete % | HTTP 503 outages |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Offline (default): Qwen2.5:14b for all three chat stages** | **38** | **10** | **7** | **69.1%** | **0** |
| Hybrid: Gemini 3.5 Flash Lite for query understanding only | 37 | 6 | 12 | 67.3% | 7 |
| All-Gemini: Gemini 3.5 Flash Lite for all three chat stages, local retrieval | 41 | 5 | 9 | 74.5% | 5 |
| *Historical offline baseline (16 December, earlier revision)* | *35* | *9* | *11* | *63.6%* | *0* |

On the 43 questions that all three processed without an outage: Offline 31/43 (72.1%), Hybrid
34/43 (79.1%), All-Gemini 36/43 (83.7%) complete.

| Measure (all 55) | Offline | Hybrid | All-Gemini |
| --- | ---: | ---: | ---: |
| At least partially correct | 87.3% | 78.2% | 83.6% |
| Intent / final routing correct | 52 / 52 | 52 / 47 | 54 / 49 |
| Follow-ups resolved / topic switches handled | 19/24 · 7/8 | 18/24 · 6/8 | 20/24 · 8/8 |
| Reranked Recall@5 / MRR | 0.790 / 0.683 | 0.711 / 0.604 | 0.762 / 0.652 |
| Exact quotation–source links | 118/118 | 110/110 | 98/98 |
| Questions with an unsupported inference | 4 | 4 | 1 |
| Median / P95 latency per question | 4.27 / 11.19 s | 7.64 / 17.19 s | 16.86 / 22.88 s |

**Offline Qwen remains the default:** zero outages, lowest latency, and documents never leave the
machine. Read the hosted results with these caveats:

- HTTP 503 outages were counted as failures. A failed turn is not stored in memory, so the next
  follow-up can resolve against an older turn.
- Hosted latency includes a deliberate pacing of at least 5.5 s between requests.
- Gemini ignores the requested temperature 0.0 for this model.
- "All-Gemini" means hosted chat with local retrieval.
- Exact quotes show that the cited text exists in the source, not that the answer is correct.
- No current verified RAGAS scores are available.

The 9 December held-out
benchmark used an older configuration (Qwen2.5:7b, prompt v4) and a held-out set with documented
exposure; see [docs/evaluation/FINAL_EVALUATION_SUMMARY.md](docs/evaluation/FINAL_EVALUATION_SUMMARY.md)
and [docs/evaluation/HELD_OUT_EXPOSURE_INCIDENT.md](docs/evaluation/HELD_OUT_EXPOSURE_INCIDENT.md).

To run a new development evaluation (makes many local model calls; RAGAS scoring needs the separate
`requirements-eval.txt` environment and the `qwen2.5:7b` judge):

```powershell
.\.venv\Scripts\python.exe -m scripts.evaluate --split development --run-name <new-name>
```

It uses only the public `data/evaluation/development_dataset.json` and `split_manifest.json`.
Held-out records and dataset-authoring tools are private and not part of this repository.

**Reproducibility note.** The final 55-question model comparison used private development question
packets and a private evaluation harness. The public `scripts.evaluate` workflow uses the separate
30-case public development dataset and does not directly reproduce the final 55-question comparison.

## Design decisions

- **Safe publication.** Each build writes a new Chroma collection; one SQLite transaction switches
  the active pointer only after validation. Failed staging collections are kept for inspection.
- **Hashing and reuse.** File hashes detect changes; chunk hashes let identical text share one
  embedding while every source occurrence stays citable.
- **Hybrid retrieval.** BM25 catches policy codes and numbers that embeddings miss; RRF merges by
  rank because the scores are not comparable; the cross-encoder rereads question and passage
  together. Ties are ordered by chunk ID, so rankings are deterministic.
- **Grounded answers.** Each claim must quote its passage exactly; citations come from the
  application's own records, never from file names the model writes; Python derives the status
  (answered, partially answered, insufficient evidence). One repair attempt is allowed.
- **Transparent failure.** If the repair also fails, a complete, safely parsed draft can be shown as
  **AI-generated draft — Verification incomplete**, without verified citations and never stored in
  memory as fact. Otherwise the original retrieved passages are shown.
- **Memory is not evidence.** History is per session and used only to rewrite the question. A
  conversation reset increments an epoch, so an in-flight answer cannot be written back.
- **The model handles language.** Intent, rewriting and answering are left to the language model;
  there is no hand-written intent or keyword router. A small set of deterministic checks remains:
  numbers, units and negation must survive a rewrite; answer claims are checked for number, date,
  unit and negation consistency with their quotes; and display-topic validation uses short word
  lists so that an unanswered part is shown by name only if it reads as a topic or request, not as
  a policy statement. BM25 also uses fixed stopword and negation lists.
- **LangChain where it simplifies:** prompt templates, `ChatOllama`, routing chains, text splitter.
  `ConversationalRetrievalChain` and `EnsembleRetriever` were not adopted: they merge passages by
  text rather than chunk ID, have no citation check and share memory across sessions.
- **Reproducibility.** Settings live in `config.yaml`; model digests and the reranker revision are
  pinned. Earlier answer prompts (v3–v9) remain selectable so documented evaluations can be rerun
  with the matching source; `grounded-reference-v1` is an unselected experiment.

## Known limitations

- **Quotes are not proof.** An exact quote shows the text exists in the source, not that it answers
  the question or that the answer is complete. Observed failures include applying a probation rule
  to interns and inferring a conflict of interest that the policy does not state.
- **Retrieval misses.** Broad questions ("leave policy") can rank a header above the substantive
  sections; onboarding sections that never use the word "onboarding" are rarely retrieved.
- **Follow-ups.** A rewrite can carry an earlier group or topic forward, or lose a pronoun's referent
  when the model labels the message self-contained. Hinglish follow-ups are less reliable.
- **Quote copying.** The model sometimes joins non-adjacent sentences into one quote and fails both
  attempts; the answer is then withheld or shown only as an unverified draft.
- **Context budget.** The conservative budget sometimes admits four of the five reranked passages.
- **Memory** lives in the server process only and is lost on restart; requests are handled one at a
  time.
- **Evaluation** covers 55 repeated development questions only, one run each, graded by one
  unblinded reviewer; it is not statistically conclusive, and no LLM judge or current RAGAS score
  was produced for it. Hosted modes had HTTP 503 outages (7 in Hybrid, 5 in All-Gemini).
- **Out of scope:** authentication, document upload, public hosting, OCR and scalable serving.

## Assessment requirements

| Requirement | Implementation |
| --- | --- |
| Load documents from a local folder; PDF, DOCX, TXT | `ingestion/documents/`; `data/documents/` |
| Chunking | `ingestion/processing/chunking.py` (800/100, section-aware) |
| Embeddings and local vector database | `embeddings/ollama.py` with SQLite cache; `storage/vector/` (ChromaDB) |
| Semantic, hybrid search and reranking | `retrieval/pipeline.py`, `keyword.py` (BM25), `fusion.py` (RRF), `reranker.py` |
| Conversation memory and follow-ups | `memory/store.py`, `memory/router.py` |
| Source identification, grounding, no unsupported claims | `generation/verification/`; sources in the UI; insufficient-evidence status |
| Streamlit chat with history, reset, sources and errors | `app.py`, `ui/screens/assistant.py`, `ui/components/chat.py` |
| Evaluation of retrieval modes | `scripts/evaluate.py`, `evaluation/`; [docs/EVALUATION.md](docs/EVALUATION.md) |
| No secrets committed | Only `.env.example`; `.gitignore` excludes `.env`, indexes, models and outputs |

## Attribution

- The NexaCore documents in `data/documents` are fictional and were written for this project.
- Qwen2.5 (Alibaba Cloud), `nomic-embed-text` (Nomic AI) and `cross-encoder/ms-marco-MiniLM-L6-v2`
  (sentence-transformers) are used under the Apache 2.0 license and downloaded separately.
- The pipeline (rewrite → retrieve → fuse → rerank → cite) follows the IIT Patna–USDC course
  practicals and [NirDiamant/RAG_Techniques](https://github.com/NirDiamant/RAG_Techniques).
