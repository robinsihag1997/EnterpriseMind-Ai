# Assessment compliance matrix

9 December 2026. Authority: original IIT Patna–USDC assessment PDF (16 pages), Project 2
pp. 5–9 and common requirements pp. 1, 13–16. `docs/assessment.pdf` is the identical local copy.
Rows quote or closely preserve the requirement wording; subclauses are grouped only when they
share one component. Status describes demonstrated scope, not certification eligibility.

| Exact requirement / page | Component and source path | Verification evidence | Status | Remaining limitation |
| --- | --- | --- | --- | --- |
| Select ONE project; primarily Python (p.1) | Project 2; `src/enterprisemind`, `app.py` | Python source inventory; no Project 1/3 feature expansion | satisfied | AI assistance disclosed; owner understanding assessed separately |
| Run locally; external paid services not required (p.1) | Ollama HTTP providers; `config.yaml`, `embeddings/ollama.py`, `generation/ollama.py` | Fresh isolated end-to-end run, local models, UI requested only loopback | satisfied | Model files/hardware still prerequisites |
| Clean, modular, understandable complete source; proper structure, no unnecessary hard-coded values; clear names (pp.1,13) | Config, providers, storage, pipelines, UI and evaluation packages | Source walkthroughs, regression tests and `PUBLIC_FILES.txt` | satisfied | Readability remains a reviewer judgment; historical helper scripts have some older styles |
| Load documents from a local folder (p.6) | `scripts/ingest_documents.py`, `ingestion/discovery.py` | Fresh plan reads copied `data/documents`; 12 inputs | satisfied | No upload UI/OCR requirement |
| Support at least two document formats (p.6) | `ingestion/extraction.py`, `loading.py` | Five PDF, five DOCX, two TXT; extraction tests and isolated ingestion | satisfied | Native DOCX visual QA remains accepted limitation |
| Split documents into appropriate chunks (p.6) | `ingestion/chunking.py` | Section-aware 800/100 preparation; 72 chunks; boundary/provenance tests | satisfied | Heuristic headings, character-based budget |
| Generate embeddings (p.6) | `embeddings/ollama.py`, `pipelines/indexing.py` | Isolated cold cache: 72 texts/3 requests, compatible 768-d identity | satisfied | Requires pinned local Ollama model |
| Store embeddings in a local vector database (p.6) | `storage/vector_store.py`, Chroma generations | Isolated persistent index built, reopened by service/evaluation subprocesses | satisfied | Chroma/SQLite use ordered publication, not shared transaction |
| Basic semantic/vector retrieval; relevant context before LLM (p.6) | `retrieval/semantic.py`, `pipeline.py`, `pipelines/answering.py` | Fresh baseline retrieval and cited password/MFA answer | satisfied | Similarity is not semantic correctness |
| Hybrid Search combining semantic and keyword search; combine results (p.6) | `retrieval/keyword.py`, `fusion.py` | Fresh hybrid retrieval; tests verify BM25/RRF stages and occurrence identities | satisfied | Full-array BM25 scoring; no superiority claim |
| Reranking after initial retrieval and before generation (pp.6–7) | `retrieval/reranker.py`, `pipeline.py` | Fresh reranked retrieval, UI modes, pinned CPU cross-encoder | satisfied | Final recall lower than baseline; raw logits uncalibrated |
| Remember relevant history; understand carry-forward follow-up (p.7) | `memory/store.py`, `rewriter.py`, `pipelines/conversation.py` | Fresh carry-forward rewrite/answer; isolation/reset tests and browser QA | partially satisfied | Functional memory works, but protected full rewrite success 0/2 per mode; general intent preservation not guaranteed |
| Identify source documents; answer grounded in retrieved documents (p.7) | `generation/citations.py`, `validation.py`, `ui/components.py` | Fresh actual E1 filename/section/page/quote screenshot; deterministic integrity checks | partially satisfied | Citation identification/integrity implemented; semantic support and completeness remain imperfect model estimates |
| Streamlit chat interaction, history, clear/reset, retrieved sources, basic errors (pp.7–8) | `app.py`, `ui/app.py`, `state.py`, `components.py` | UI regression tests; fresh 10-scenario browser QA, separate sessions and reset to zero messages; historical service-error demo | satisfied | No auth/public deployment; serialized requests |
| Instruct LLM to avoid unsupported claims; clearly communicate information not found (p.8) | `generation/prompts.py`, `pipelines/answering.py` | Fresh unsupported salary abstention; final zero unsupported answers; injection/failure tests | satisfied | False abstentions 5/18, 6/18, 5/18; no universal hallucination guarantee |
| Demonstrate Python, LangChain, RAG, loaders, chunking, embeddings, vector DB, hybrid/BM25, reranking, memory, prompting, structured architecture, Streamlit, citations, hallucination mitigation (pp.8–9) | Package paths above; LangChain templates/splitters and embedding interface | Working flow, source guide, tests and measured evaluation | satisfied | Demonstrates applicable techniques; no agents/LangGraph required for Project 2 |
| README title, problem, solution, architecture diagram, stack, structure, setup, environment requirements, how to run, sample inputs/outputs, decisions, limitations (pp.13–14) | `README.md` and linked curated docs | Rewritten README; documented commands, real samples and link audit | satisfied | Fresh model provisioning remains prerequisite; no automatic `.env` loading |
| Sufficient sample input data and sample output (pp.1,14) | `data/documents`, `docs/SAMPLE_INPUTS_OUTPUTS.md` | 12 fictional documents; eight actual development examples including failures | satisfied | Protected records are deliberately excluded from public package |
| Short demonstration video OR live demonstration showing major features (p.14) | `docs/DEMO_SCRIPT.md`, selected fresh screenshots | 6:30 sequence, exact commands/checklist; browser QA performed | pending | No video exists; owner's assessed live demo not yet performed |
| GitHub repository containing source, README, sample data, requirements, config/example environment, architecture diagram (p.14) | `docs/PUBLIC_FILES.txt`, `PUBLIC_STAGING_INVENTORY.md` | Explicit safe inventory prepared, no staging/commit/remote creation | pending | Owner authorization, repository URL and push remain required |
| API keys/secrets must never be committed (p.14) | `.gitignore`, `.env.example`, public inventory | Ignore probes, high-confidence credential scan, existing leakage audit; zero staged files | satisfied | Pattern scans cannot prove absence of every possible secret; owner reviews before publication |
| Functional completeness, GenAI use, architecture/depth, code quality, error handling, UX, docs, engineering practices and explainability (pp.14–16) | Whole project plus tests/demo/viva guides | Implementation evidence above; final evaluation and fresh verification | partially satisfied | Human assessment/demo/GitHub pending; quality limitations remain |

## Additional owner requirements, not attributed to the PDF

| Requirement | Source / actual evidence | Status / limitation |
| --- | --- | --- |
| File/chunk SHA-256 and incremental new/modified/unchanged/deleted detection | `ingestion/hashing.py`, `planner.py`; corruption/change tests, historical Module 3 scenarios | satisfied; complete scan required for deletion inference |
| Compatible embedding reuse with distinct provenance | `embedding_cache.py`, occurrence IDs; isolated unchanged run made zero requests; historical modified/duplicate scenarios | satisfied; unchanged publication short-circuits, so it does not claim measured cache hits on that run |
| Keep previous consistent index readable; safe update publication | `indexing.py`, `registry.py`, `locking.py`; failure-path tests and versioned pointer | satisfied; failed/old generations retained, cleanup/root cause unresolved |
| Evaluate three modes with actual deterministic/RAGAS metrics | Preserved development/final aggregate reports, fixed planned denominators and exposure disclosure | satisfied as measurement; correctness/RAGAS are same-model estimates, no numeric acceptance threshold approved |
| Session isolation, rewriting, verifiable citations and abstention | Fresh smoke/UI plus tests; protected rewrite/full-answer outcomes retained | partially satisfied for semantic reliability; structural isolation/validation demonstrated |
| Fresh installs and meaningful regression checks | `docs/REPRODUCIBILITY.md`, final report | satisfied for tested Windows/Python 3.11.9 setup; not every OS/machine |
| Learning/viva preparation and honest AI assistance disclosure | `PROJECT_CODE_READING_GUIDE.md`, `FINAL_VIVA_MASTER_GUIDE.md`, Module 9 walkthrough | materials satisfied; owner understanding still to demonstrate |

## Optional recommendations and scope

FAISS/Chroma are alternatives; Chroma is implemented. LangChain memory is an allowed choice,
not a requirement to use that specific class; bounded custom memory records the reasons in
`ARCHITECTURE.md`. Video and live demo are alternatives. Independent judging, exact tokenization,
auth, hosting, Docker, agents, LangGraph, multimodal/OCR and scalable concurrency are future
possibilities, not mandatory Project 2 features or implemented claims. “Production-oriented” is
an assessment objective; this prototype is not represented as production-ready.

The source PDF contains no detected redistribution/license wording and is unencrypted. That
does not grant redistribution permission; keep both copies private pending owner/institution review.
