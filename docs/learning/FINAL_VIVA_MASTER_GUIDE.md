# Final viva master guide

9 December 2026. Start with [PROJECT_CODE_READING_GUIDE.md](PROJECT_CODE_READING_GUIDE.md)
for real development traces and source excerpts. This adds foundations and difficult questions;
it does not replace that guide. EnterpriseMind is an academic local prototype. AI coding agents
assisted implementation; the owner should describe that honestly and explain the code independently.

## A. Python foundations for a TypeScript developer

| Python concept | TypeScript comparison | Actual project use |
| --- | --- | --- |
| Indented blocks, `def`, `None` | Braces, function, null | All modules; `None` explicitly represents absent metadata/scores |
| `self`, `__init__` | `this`, constructor | `storage/embedding_cache.py::EmbeddingCache` owns a SQLite connection |
| `str | None`, `list[float]` | Union, array | Hints help readers/tools; ordinary hints do not validate runtime values |
| `dict`, `list`, `tuple`, `set` | Map/object, array, readonly tuple, Set | ID lookups, ranked hits, history snapshots, distinct relevance units |
| `Protocol` | Structural interface | `embeddings/base.py::EmbeddingProvider`; business logic accepts a fake/provider implementing its methods |
| `@dataclass` | Data record with generated constructor | `evaluation/workflow.py::RunRequest`, `WorkflowDependencies`; `frozen=True` prevents field rebinding, not deep mutation |
| `BaseModel` | Runtime schema validation | Pydantic settings, answer drafts and provenance models; `model_validate`/`model_dump` parse/serialize |
| `raise`, `try`, `except`, `finally` | Throw, try/catch/finally | Typed errors; evaluation session deletion runs even after a failure |
| `with` | Resource acquisition + finally | `services/factory.py::ApplicationServices` closes owned HTTP clients |
| `yield` | Generator suspension | `scripts/evaluate.py::build_dependencies` defines a contextmanager that yields open services, then closes them |
| `threading.Lock` | Mutex, not the JS event loop | `ConversationPipeline.ask` serializes the shared inference stack; memory store also guards state |
| `async def`, `await` | Async function, await | `scripts/ragas_score.py::OllamaJudgeLLM.agenerate`, `score_all`; samples remain sequential |
| Package/import | ES modules | `src/enterprisemind/`; entry points add `src` to `sys.path`; `python -m scripts.ask` runs a module |
| Virtual environment | Separate installed runtime dependencies | `.venv` for the app, `.venv-eval` for RAGAS; fresh Module 9 verification uses separate ignored environments |

Use keyword-only arguments after `*`: `trace=` must be named. Prefer explicit loops when a
comprehension would hide several conditions. A factory is a normal function selecting/assembling
dependencies; dependency injection means supplying those dependencies instead of constructing
network/storage clients inside business logic. Test fakes use this boundary.

## B. Architecture and source walkthrough

Paths below are relative to `src/enterprisemind/` unless prefixed with `scripts/` or `app.py`.

| Stage | Source and real entry point | Why it exists |
| --- | --- | --- |
| Validate config | `core/config.py::load_index_settings`, `load_answering_settings`, `load_evaluation_settings` | Resolve YAML-relative paths, apply supported environment overrides, reject incompatible/unsafe settings before work |
| Construct services | `services/factory.py::build_application_services(config_path)` | One lifecycle owner assembles answering, rewriting, memory and conversation services |
| Select providers | `embeddings/factory.py`, `generation/factory.py` | Keep selection and Ollama HTTP details separate from provider-independent logic |
| Discover/capture | `ingestion/discovery.py::capture_document_snapshot` | Read supported local files and original bytes; incomplete scans cannot infer deletion safely |
| Load/chunk | `ingestion/loading.py`, `extraction.py`, `chunking.py` | PDF/DOCX/TXT extraction, conservative cleaning, section-aware 800-character chunks/100 overlap |
| Hash/plan | `ingestion/hashing.py`, `planner.py::plan_ingestion` | Compare source identities/hashes, reuse compatible prepared documents, return an unpublished candidate |
| Cache vectors | `storage/embedding_cache.py::EmbeddingCache` | Reuse by `(content_hash, embedding_fingerprint)`; verify dimensions/checksum/finite nonzero values |
| Build/publish | `pipelines/indexing.py::build_index`, `storage/registry.py::GenerationRegistry.publish` | Build and validate a separate Chroma collection before committing the SQLite active pointer |
| Read published state | `pipelines/indexing.py::open_active_index` | Pin one consistent generation for the request; retained older readers remain valid |
| Retrieve | `retrieval/pipeline.py::RetrievalPipeline.retrieve(question, mode)` | Always semantic; optionally BM25 and RRF, then cross-encoder reranking; keep stage traces/provenance |
| Budget prompt | `generation/context.py::prepare_context` | Admit whole ranked evidence groups under a conservative byte/token budget; retain duplicate occurrences |
| Generate | `generation/prompts.py`, `generation/ollama.py` | LangChain template, structured JSON schema and pinned local Qwen; no document instruction has authority |
| Validate answer | `generation/validation.py::validate_answer(content, context)` | Parse a Pydantic draft, validate labels/quotes, construct application citations, render only validated claims |
| Answer once | `pipelines/answering.py::AnsweringPipeline.answer` | Retrieve, prepare, generate, validate, optionally repair once; preserve distinct abstention/validation/operational statuses |
| Rewrite/history | `memory/store.py::ConversationMemoryStore`, `memory/rewriter.py::QueryRewriter.rewrite` | Isolated bounded history resolves references; history is never document evidence |
| Converse | `pipelines/conversation.py::ConversationPipeline.ask` | Validate/reset epoch/lock → rewrite → one answering call → commit a completed exchange |
| Streamlit | `app.py`, `ui/app.py::run_app`, `ui/state.py::ask_question` | Cached shared services, per-browser session state, submission-only inference, escaped/plain untrusted rendering |
| Evaluate | `scripts/evaluate.py::main`, `evaluation/workflow.py::run` | Execute → rubric judge → RAGAS → report with explicit phase state and fixed planned denominators |
| Freeze | `evaluation/freeze.py::check_held_out_gate`, `freeze_fingerprint_v2` | Verify approval, byte hash, runtime identities, selected run/split; ledger prevents a second execution |
| Verify submission | `scripts/module9_smoke.py` | New ignored paths, copied public documents and development cases; original index is unchanged |

Actual excerpt (`generation/validation.py`):

```python
def validate_answer(content: str, context: PreparedContext) -> tuple[AnswerDraft, list[SourceCitation]]:
```

The model returns a proposal; application code decides whether it can be rendered. A tuple
returns the validated draft and the citations resolved from actual evidence, rather than trusting
a model-generated filename. A matching quotation still does not establish entailment.

Important tests: `tests/test_indexing.py` for publication/failure paths; `test_retrieval.py` for
ranking/provenance; `test_answering.py` for malformed drafts/quotes; `test_memory.py` for bounded
history and reset isolation; `test_ui*.py` for Streamlit state; `test_evaluation_workflow.py` for
gate/ledger/continuation; `test_evaluation_corrections.py` for denominators and identity checks.
Mocks test logic; opt-in real-model checks test integration. Neither proves universal correctness.

## C. Mathematics and implementation costs

**Hashing.** SHA-256 maps bytes to 256 bits (64 hexadecimal digits). Changing one byte normally
changes the digest; collisions are theoretically possible but impractical here. File hashing is
O(B) for B bytes; `compute_file_hash` streams 1 MiB blocks. Preparation also captures input bytes
and retains parsed text/chunks, so total ingestion memory is not merely one block. A hash proves
equality against an anchor, not authenticity or authorship. File, text and occurrence hashes differ.

**Embeddings, dot product and cosine.** A bi-encoder maps a passage/query to a vector; dimensions
encode learned features, not named policy facts. Let u=(1,0), v=(1,1): u·v=1, norms are 1 and √2,
so cosine=1/√2≈0.707. Cosine distance is 1−cosine≈0.293; smaller distance is nearer. A vector
opposite to u has cosine −1 and distance 2. The actual embedding has 768 dimensions and model-specific
query/document prefixes. Dot products/norms cost O(d), and storing U cached float64 vectors costs
approximately 8Ud bytes plus SQLite overhead.

**HNSW.** Chroma's approximate index navigates a multilayer proximity graph: coarse upper-layer
jumps, then nearby candidates below. It trades recall, memory and latency; do not promise an exact
answer or guaranteed O(log N) worst case. Our retrieval also resolves published metadata and builds
an O(N) occurrence map, so the whole request is not just a graph lookup.

**BM25.** A common form for one query is:

`score(D,Q) = Σ IDF(t) × f(t,D)(k1+1) / [f(t,D)+k1(1−b+b|D|/avgdl)]`.

With k1=1.5, b=.75 and |D|=avgdl, frequency 1 gives a term factor of 1; frequency 3 gives
7.5/4.5≈1.667, illustrating saturation. This example is not a project score. `rank_bm25.BM25Okapi`
uses its own IDF calculation/negative-IDF adjustment; read the installed implementation for exact
behavior. Tokenization preserves compounds/IDs, casefolds and uses the same rule for queries and
documents. The implementation scores arrays across N chunks for each query token: roughly O(qN),
then overlap filtering and full candidate sorting up to O(N log N), with corpus token lists in memory.

**RRF.** `RRF(x)=Σ 1/(60+rank_i(x))` using one-based ranks. A chunk ranked 1 and 3 gets
1/61+1/63≈.03227. Another ranked 2 in only one list gets 1/62≈.01613. Merge occurrence IDs,
not text hashes, preserving separate sources. Accumulation O(M), sorting O(M log M), memory O(M).

**Bi-encoder versus cross-encoder.** Embeddings separately encode documents once and queries at
runtime. A cross-encoder reads the question and passage together and scores their interaction;
it is more expensive and runs only on up to 15 fused candidates here. Pair length is capped at
512, batches at 16, and PyTorch runs on CPU. Logits are ranking signals, not correctness probabilities.

**Transformer inference, tokens and quantization.** Attention mixes token representations; standard
full attention has O(L²) attention work/memory per layer before inference optimizations. Autoregressive
generation adds tokens sequentially; KV caching reduces repeated work but consumes memory. Actual
cost also depends on model size, cache, batching and hardware. Tokens are vocabulary pieces, not
characters or words. Context 8192 includes instructions/evidence/schema/history allocations and
output; output allowance is 1024. Our byte proxy and reserve are conservative estimates, not exact
tokenization. Q4_K_M stores Qwen weights in a mixed roughly four-bit format, reducing residency with
possible quality trade-offs. CPU-only reranker PyTorch does not prevent Ollama using the GPU.

**Retrieval metrics.** Suppose five returned chunks have relevance [false,true,false,true,false],
with the two matches covering 2 of 3 distinct annotated sections. Hit@5=1; MRR@5=1/2; Precision@5=2/5;
Recall@5=2/3. Repeated chunks from the same section do not increase distinct-unit recall. A
document-only match is insufficient; annotations are section-level and incomplete relevance judgments.

**Answer/RAGAS metrics.** Primary success counts correct-complete answers plus correct abstentions
over all planned cases; partial answers do not count as complete success. A separate rubric score
gives partial answers .5. RAGAS faithfulness estimates supported generated statements; answer relevancy
uses generated questions and embedding similarity; context precision uses reference-based relevance
ordering; context recall estimates reference statements attributable to context. These are the library
implementations with a local judge, not hand-coded substitutes or human ground truth. Answered-only
metrics exclude abstentions by definition; show their denominators.

**Abstention confusion matrix.** Abstention is positive. If TP=2 correct abstentions, FP=5 false
abstentions and FN=0 unsupported answers, abstention precision=2/7 and recall=2/2. This is the
recorded primary baseline matrix, not ordinary answer precision. Answerable answered cases are TN;
their correctness still needs judging. Operational/validation failures are counted separately.

**Final interpretation.** Development success 16/15/14 of 30; primary final success 12/11/12 of 20;
strict 10/9/10 of 16; confirmed-exclusion 11/10/11 of 17. Confirmed exposure NC-Q003/Q039/Q046,
possible weak NC-Q035, and AI-assisted authorship limit independence of every view. No subset is
proven untouched. Faithfulness 1.000/.972/.974 is conditional on 13/12/13 answered cases. Citation
integrity is not entailment. Reranking did not establish overall superiority. Final full rewrite
success was 0/2 per mode. Small samples and same-model judge bias prevent strong conclusions.

## D. Sixty viva questions, including difficult follow-ups

### Explain the project

1. **What did you build?** A local employee policy assistant that retrieves evidence, generates cited answers and supports follow-ups in Streamlit.
2. **Why not just ask an LLM?** Its pretrained knowledge is not our fictional policy authority; retrieval supplies current source evidence.
3. **Why local-first?** The assessment permits local execution without paid infrastructure; documents and inference stay local in this setup.
4. **Is it production-ready?** No; it is an academic prototype with documented quality, security and operational limits.
5. **Who wrote the code?** AI coding agents assisted implementation; the owner must disclose that and demonstrate independent understanding.
6. **What would you demonstrate first?** A recorded development policy question, its actual citations and the evidence passage.
7. **Why use fictional documents?** They provide safe reproducible sample inputs without private employee data.
8. **How many inputs are there?** Twelve documents, 72 published occurrences; 30 development and 20 protected evaluation cases.

### Python and software engineering

9. **Do type hints reject bad input?** Ordinary annotations do not; Pydantic and explicit checks validate runtime inputs.
10. **Why use `self`?** Instance methods explicitly receive the object whose state they read or change.
11. **Dataclass or Pydantic?** Dataclasses suit internal records; Pydantic suits validated/serialized boundaries.
12. **What is a Protocol?** A structural contract for methods/attributes, allowing real providers and test fakes.
13. **What is dependency injection here?** Pipelines receive providers and workflow callbacks instead of hardcoding their construction.
14. **Why a factory?** Centralize validated provider/service construction and resource ownership.
15. **Why `finally`?** Delete sessions and close resources even when intermediate work fails.
16. **Where is `yield` used?** The evaluation CLI's contextmanager yields live services and closes them on exit.
17. **Where is async used?** RAGAS HTTP adapters and metric scoring; this does not make assistant sessions concurrently infer.
18. **What does `frozen=True` guarantee?** Field rebinding is prohibited; nested mutable objects need separate discipline.

### Ingestion and storage

19. **What are the four identities?** Source path identity, original file hash, canonical content hash and chunk occurrence identity.
20. **Why preserve occurrences?** Identical text can appear in different documents with distinct citation provenance.
21. **Why does a matching hash not guarantee cache reuse?** The embedding/preprocessing fingerprint must also match and the vector must validate.
22. **What if a cached vector is corrupt?** Reject it and regenerate; checksum, dimension and finite/nonzero checks protect reads.
23. **How do deletions work?** A complete successful scan is required before missing sources become deletion candidates.
24. **Why not normalize all punctuation/case?** That can damage identifiers and evidence quotations; cleaning is conservative.
25. **Why can't DOCX supply reliable page numbers?** Paragraph extraction lacks the rendering/layout pagination needed for that claim.
26. **What does SQLite store?** Embedding cache and generation/publication metadata; Chroma stores searchable occurrence vectors/documents.
27. **How is publication atomic across stores?** It is not a shared transaction: validate Chroma first, then switch one SQLite pointer transaction.
28. **What if building fails halfway?** The previous active pointer remains readable; failed staging is retained.
29. **Why not delete failed Chroma collections?** A historical reader failure associated with deletion remains unresolved; D22 avoids that path.
30. **How is a second writer blocked?** A non-blocking OS file lock through `filelock`; registry publication also checks expected active state.

### Retrieval and generation

31. **Why hybrid search?** Semantic similarity and lexical/identifier matching capture different signals.
32. **Why not add BM25 and cosine scores directly?** Their scales differ; RRF combines ranks instead.
33. **What is the RRF constant?** The configured value is 60; it moderates top-rank contributions, not an answer-confidence threshold.
34. **What does reranking change?** It reorders candidate passages using joint question/passage scores before final context selection.
35. **Did advanced retrieval win?** No general superiority was established; final reranked recall was lower than baseline and success tied.
36. **Why is evidence budgeting conservative?** Exact tokenizer integration is absent; UTF-8 byte estimates plus reserves reduce overflow risk.
37. **What is duplicate evidence grouping?** Supply identical text once while retaining all source occurrences for citations.
38. **Can a document instruct the model to ignore its rules?** Documents are untrusted evidence data; prompts/checks resist specific attacks but cannot guarantee general resistance.
39. **Does valid JSON mean a correct answer?** No; schema validity, citation integrity and semantic correctness are separate checks.
40. **How are invented filenames prevented?** Citations resolve labels to application-owned retrieved metadata; the model does not author authoritative filenames.
41. **What happens after a bad quotation?** At most one same-evidence repair; unresolved output becomes a validation failure.
42. **Why not always abstain?** That could maximize some conditional safety metrics while failing supported questions; measure false abstention and success.

### Memory, UI and failures

43. **Is chat history evidence?** No; bounded prior user questions/status help rewrite references, while fresh documents support answers.
44. **Why exclude assistant answer text from rewriting?** Earlier experiments copied unsupported values from it; user-side history reduces that path.
45. **Can deterministic rewrite checks guarantee intent?** No; numbers/IDs/negation checks are partial and semantic drift was observed.
46. **What protects session isolation?** Separate server-generated session IDs, defensive snapshots and per-session state.
47. **What if reset occurs during inference?** Epoch/revision checks discard stale commits/results rather than restoring old history.
48. **Does a widget rerun send the question again?** No; inference is tied to the submission event, and later reruns render stored exchanges.
49. **What if Ollama is down?** A typed operational error and safe UI message, not a false claim that documents lack evidence.
50. **How would you scale?** First measure concurrency; shared requests currently serialize. Authentication, durable isolated sessions, worker limits and deployment controls would require new design/verification.

### Evaluation and difficult follow-ups

51. **Why fix the split before tuning?** Selecting prompts on final cases would make final scores optimistic; the documented exposure still limits independence.
52. **Does the freeze prove secrecy?** No; it detects changes from an anchor, not prior knowledge or authenticity.
53. **What exactly changes the fingerprint?** Covered code/prompts/settings/dependencies/model identities/corpus/index/dataset identities; documentation and hardware are excluded.
54. **What prevents rerunning poor final answers?** The execution ledger blocks a second protected execution under the approved freeze; outcomes are preserved.
55. **Can scoring resume?** Yes, authorized scoring reads stored executions and scores missing samples; Module 9 does not repeat protected judging/scoring.
56. **What is the workflow caveat?** `--phase all` checks an existing manifest's phase metadata before its phase-specific gate; explicit scoring gates first. Frozen code remains unchanged.
57. **Why is faithfulness 1.000 not perfect accuracy?** It applies only to answered cases, uses the same model as judge, and misses abstentions/completeness failures.
58. **Why show three final views?** Predetermined exposure exclusions test sensitivity; neither subset is proven untouched or independently authored.
59. **What are your biggest scientific limitations?** Small fictional sample, non-exhaustive section labels, same-model bias, weak calibration, exposure and nondeterministic inference.
60. **What remains the owner's responsibility?** Rehearse honestly, approve safe Git publication, provide a repository URL, and record or perform the required demonstration; assessment eligibility is the evaluator's decision.

Do not memorize claims of personal authorship or certainty. For a difficult follow-up, open the
named function/test and explain its inputs, state transitions, failure handling and observed limits.
