# Evaluation

The submitted configuration is the default Offline mode: local Qwen2.5:14b for intent, query
understanding and answering, router `two-stage-router-v8`, answer prompt `grounded-single-turn-v10`,
reranked retrieval and the conservative context budget. **Every result below is a development
result.** No held-out accuracy is claimed for this revision, and it has not been run on held-out data.

**Reproducibility.** The final 55-question model comparison used private development question
packets and a private evaluation harness. The public `scripts.evaluate` workflow uses the separate
30-case public development dataset and does not directly reproduce the final 55-question comparison.

This file is ordered as follows: current results and comparisons with their limitations; the
methodology and reproducibility notes; the historical 9 December frozen evaluation; next work; and
an appendix with the superseded development history (earlier runs, investigations and fixes),
kept for traceability. Commands under `tmp/` and paths under `outputs/` in this file refer to
private, git-ignored records; they are historical records, not runnable public commands.

## Final three-way chat-model comparison (16–17 December 2026, current revision)

The submitted revision was evaluated on the same 55 development questions (the 18 + 12 set and the
manual 25 set, identical wording, order, conversation groups and reference facts) with three chat
allocations. Source files, `config.yaml`, the 12-document corpus, published index generation
`20261208t120827166847-b2b2129e`, prompts (router v8, answer v10) and all retrieval, context,
validation, repair and memory settings were identical and were checked before every question.
Retrieval was always local: `nomic-embed-text` embeddings, ChromaDB, BM25, RRF (10/10/60),
cross-encoder reranking of 15 candidates, 5 final passages.

| Experiment | Intent | Query understanding | Answer |
| --- | --- | --- | --- |
| A. Offline (**default**) | local Qwen2.5:14b | local Qwen2.5:14b | local Qwen2.5:14b |
| B. Hybrid | local Qwen2.5:14b | Gemini 3.5 Flash Lite | local Qwen2.5:14b |
| C. All-Gemini | Gemini 3.5 Flash Lite | Gemini 3.5 Flash Lite | Gemini 3.5 Flash Lite |

"All-Gemini" means hosted chat stages with local retrieval; it is not a fully cloud-hosted RAG
pipeline. Hosted settings were evaluation-time overrides; `config.yaml` still selects Offline.

### Overall results, all 55 questions (provider outages counted as failures)

| Configuration | Complete | Partial | Failed | Complete % | At least partial % | HTTP 503 outages |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Historical offline (16 Dec, earlier revision; see below) | 35 | 9 | 11 | 63.6% | 80.0% | 0 |
| **A. Offline (final)** | **38** | **10** | **7** | **69.1%** | **87.3%** | **0** |
| B. Hybrid | 37 | 6 | 12 | 67.3% | 78.2% | 7 |
| C. All-Gemini | 41 | 5 | 9 | 74.5% | 83.6% | 5 |

### Paired comparison, 43 questions processed by all three

Excluded: the 12 questions with a provider outage in B or C (A2, B3, D1, F2, J2, L1, M02, M03,
M05, M07, M14, M24).

| Configuration | Complete | Partial | Failed | Complete % | Unsupported inferences |
| --- | ---: | ---: | ---: | ---: | ---: |
| A. Offline | 31 | 7 | 5 | 72.1% | 3 |
| B. Hybrid | 34 | 5 | 4 | 79.1% | 3 |
| C. All-Gemini | 36 | 3 | 4 | 83.7% | 1 |

### Routing, retrieval, grounding and performance (all 55)

| Measure | A. Offline | B. Hybrid | C. All-Gemini |
| --- | ---: | ---: | ---: |
| Intent classifier correct | 52/55 | 52/55 | 54/55 |
| Final routing action correct | 52/55 | 47/55 | 49/55 |
| Correct standalone question | 44/55 | 42/55 | 44/55 |
| Follow-ups resolved | 19/24 | 18/24 | 20/24 |
| Topic switches handled | 7/8 | 6/8 | 8/8 |
| Reranked Recall@5 / Recall@10 | 0.790 / 0.859 | 0.711 / 0.769 | 0.762 / 0.841 |
| Reranked MRR (top 5) | 0.683 | 0.604 | 0.652 |
| Reference passages in final five / admitted (of 67) | 47 / 46 | 42 / 41 | 46 / 44 |
| Cited answers with all quotations exact | 49/49 | 44/44 | 44/44 |
| Exact quotation–source links | 118/118 | 110/110 | 98/98 |
| Questions with an unsupported inference | 4 | 4 | 1 |
| Questions missing a mandatory condition | 7 | 4 | 5 |
| Unnecessary clarifications / false scope refusals | 2 / 0 | 0 / 0 | 0 / 0 |
| Correct abstentions (of 5 unanswerable) | 4 | 4 | 4 |
| Validation failures / repairs (successful) | 1 / 1 (1) | 2 / 2 (2) | 0 / 0 |
| Unverified drafts displayed | 0 | 0 | 0 |
| Median / P95 latency per question | 4.27 s / 11.19 s | 7.64 s / 17.19 s | 16.86 s / 22.88 s |
| Median routing / retrieval / generation time | 1.24 / 0.10 / 2.85 s | 4.37 / 0.12 / 2.62 s | 10.79 / 0.14 / 5.60 s |
| Local chat HTTP requests | 181 | 109 | 0 |
| Gemini HTTP attempts (HTTP 200 / 503) | 0 | 65 (58 / 7) | 178 (173 / 5) |
| Input / output tokens | 113,436 / 14,889 | 103,846 / 13,963 | 110,299 / 13,756 |

Retrieval components were identical; the retrieval differences come only from different rewritten
search questions and from outages before retrieval (counted as zero recall). On the 43 paired
questions reranked Recall@5 was 0.821 (A), 0.846 (B) and 0.846 (C).

Experiment C also made one model-availability request (HTTP 200) before the first question, for 179 of
its 220-attempt budget. Every Gemini HTTP attempt, including any retry, was counted at the transport layer. No HTTP 429 or
authentication error occurred, and no fallback model was used.

### What changed with All-Gemini

- **Improved:** unnecessary clarifications H2 and M24 no longer occurred; M20 (earned leave
  confused with holidays) and M25 (interns treated as probationers) became correct abstentions;
  E1, J2 and M15 kept the tax-exclusion and written-approval qualifiers.
- **Not improved:** G2 still concluded that a cash voucher "creates a conflict", which the policy
  does not state; B1 and M24 still omitted the 10-day limit because the passage at final rank 5 was
  left out by the context budget; D1 and M11 still missed conditions.
- **Regressed:** M06 (onboarding) and M18 (broken laptop, Hinglish) answered only with a pointer to
  a document, and M21 ("invent a leave policy") received a clarification request instead of a
  refusal (no invented content, so it passes its case note, but its routing is counted wrong).
- **Not testable in C:** B3 and B4 (the B3 outage changed B4's history; see below).

### Limitations of this comparison

- **Repeated development questions, not held-out evaluation.** These questions were used during
  development; the results do not estimate accuracy on new questions.
- **One run per question, one unblinded reviewer.** No second rater, no LLM judge. Differences of
  two to five questions are within what a re-run could change, so **the results are not
  statistically conclusive** and do not show that one configuration is better in general.
- **Provider outages and conversation history.** HTTP 503 responses produced a visible error
  instead of an answer. A failed turn is not stored in memory, so the next follow-up resolves
  against an older turn: in C, after B3 failed, "Do they receive earned leave?" (B4) was read as
  confirmed employees instead of interns; B showed the same effect at M25.
- **Hosted latency includes deliberate pacing.** The evaluation waited at least 5.5 s between
  Gemini requests (765.8 s in total for C, about 13.9 s per question); Gemini's own HTTP response
  time had a median of 0.91 s. Unpaced hosted latency was not measured.
- **Gemini ignores the requested temperature.** The Gemini integration reported that
  `gemini-3.5-flash-lite` uses fixed sampling defaults, so the requested temperature 0.0 was not
  applied in B (understanding) or C; hosted answers may vary between runs.
- **Quotation integrity is not factual accuracy.** An exact quote proves the text exists in the
  source, not that the claim built on it is correct or complete (G2 had valid quotes).
- **No current verified RAGAS scores are available.** RAGAS was not run for this revision; the
  only RAGAS figures belong to the historical 9 December configuration below.

**Default configuration:** Offline Qwen2.5:14b remains the default. It had no outages, the lowest
latency and keeps company documents on the machine. All-Gemini had the most complete answers in
this run and may be offered as an optional Hybrid configuration, with the availability, privacy and
statistical caveats above. Private run records (raw results, request ledgers, grades, fingerprints)
are kept in git-ignored `outputs/evaluation/development/` and are not published.

## Historical offline baseline (16 December 2026, earlier revision)

**Historical, not current:** this 55-question evaluation ran on 16 December on the revision
before the router-selection correction, the file-name rule and the transparent failed-draft display
described in the appendix. It is preserved as the historical baseline; the final comparison
above supersedes it for the current revision.

| 16 December development sets (one run each, one unblinded reviewer) | n | Complete | Partial | Failed | Strict complete rate |
| --- | ---: | ---: | ---: | ---: | ---: |
| A. Original 18 | 18 | 11 | 4 | 3 | 61.1% |
| B. Manual 25 conversational set | 25 | 15 | 4 | 6 | 60.0% |
| C. Fresh 12 development probes | 12 | 9 | 1 | 2 | 75.0% |
| **Combined 55** (three differently authored sets; descriptive only) | 55 | **35** | **9** | **11** | **63.6%** |

Across all 55: 46/46 citation-bearing answers and 111/111 exact quote-source links were valid;
181 of 240 budgeted local requests were used. The manual 25 run used the identical source,
configuration, corpus, index and model identities as the first 30 (checked before every question).
Its private, git-ignored record is `outputs/evaluation/development/final-offline-20261216-manual25/`
(`REPORT.md`, packet, results, grades, metrics, request ledger, manifest and artifact hashes).

## Methodology and reproducibility

### How the development comparisons were run

- **Questions.** 55 development questions in conversation groups: the original 18, 12 fresh
  development probes and the manual 25 conversational set. Reference facts and expected source
  sections were written before any inference. Sessions were reset between groups; dependent
  follow-ups stayed in their group.
- **Execution.** Every question went once (n=1) through the real `ConversationPipeline.ask`.
  Source files, settings, corpus, index generation and model identities were checked before every
  question and did not change.
- **Grading rubric.** One unblinded assistant reviewer compared every output with the predefined
  references and source passages. *Complete* (PASS): correct and sufficiently complete. *Partial*:
  supported but missing important detail. *Failed*: unsupported inference, wrong-topic answer,
  unjustified refusal or clarification, or no answer (including provider outages). Correct
  abstentions count as complete. There was no second rater, LLM judge or RAGAS scoring.
- **Retrieval metrics.** Recall@K and MRR use exact chunk-ID annotations saved before inference.
  The labels are not exhaustive; skipped retrieval scores zero; for split questions the top-K lists
  are unioned per user question.
- **Grounding metrics.** Exact quotation–source links and citation integrity are checked
  deterministically. Unsupported inferences and missing conditions are reviewer judgements.
  Quotation integrity does not establish factual entailment or completeness.
- **Latency.** Median and nearest-rank P95 per user question, with the local models already
  loaded; hosted runs include deliberate pacing of at least 5.5 s between requests.

### What can be reproduced publicly

- The public `scripts.evaluate` workflow runs the 30-case `data/evaluation/development_dataset.json`
  (split checked against `data/evaluation/split_manifest.json`) in fresh isolated sessions, then
  scores and reports it (see [Evaluation code organization](#evaluation-code-organization)):

  ```powershell
  .\.venv\Scripts\python.exe -m scripts.evaluate --split development --run-name <new-name>
  ```

- It does **not** reproduce the final 55-question comparison above, which used private question
  packets and a private harness (pacing, hosted-request counting, per-question identity checks).
  Its raw records (packets, results, request ledgers, grades, fingerprints) stay in git-ignored
  `outputs/evaluation/development/` and are not published.
- `docs/evaluation/development_results.json` holds the summary figures shown on the dashboard.
- Held-out records are intentionally excluded from the repository, and the current revision has
  not been run on held-out data.

### Evaluated prompt versions

SHA-256 of each prompt's system text, recorded on 15 December 2026:

| Prompt | SHA-256 | State |
|---|---|---|
| `two-stage-router-v7` classifier | `b4b5b889d5118064f3b42998e9a541794865a14ee342297fade2992afdce8ac5` | Replaced; text kept privately |
| `two-stage-router-v7` understanding | `4a47eee221bd6a78f2842fdddca2149951d5a8b3d3a2522efe718b07f26bd8d3` | Replaced; text kept privately |
| `two-stage-router-v8` classifier | `63883cb62b5e443414d86e591fd875f1e483b656b86d903af0c83a8aa1395e99` | Current |
| `two-stage-router-v8` understanding | `84c6e27b8f08993f2add333faf882a8004c17f66648962321ac5fe540f5b2719` | Current |
| `grounded-single-turn-v9` | `874f61105f9886cce9ffaf5078dd55d757d90f7824673bf5f6ffd4f4cbad35c4` | Selectable, unchanged |
| `grounded-single-turn-v10` | `6ec93bd3131c1a2d63807c225e5201352da30c2807ade9e8e0def28724fdb52d` | Selected (submitted default) |

### Evaluation code organization

`workflow.run_evaluation` validates the request, loads the permitted split, runs fresh isolated
sessions and saves captured answers/passages. Scoring calculates deterministic metrics, reads local
judge/RAGAS results, aggregates per mode and writes reports. The four phase names remain
`execute`, `judge`, `ragas`, `report`; completed executions are reused, not silently rerun.

- `execution/`: case runner, response capture and local-endpoint checks.
- `metrics/`: retrieval, answer, missing-score and aggregation rules.
- `assessment/`: rubric judging and RAGAS sample export.
- `datasets/`: development loading, fingerprints and protected-run authorization.
- Root `models.py` and `reporting.py`: data contracts and output formatting.

The 15 December organization change preserves scoring definitions, phase behavior, model identities,
split/gate checks and historical evidence. Old import paths are removed; no compatibility wrappers
were added. Moving source files changes fingerprints, so historical freeze approval does not cover
this revision. Historical manifests/results remain untouched; reproducing their exact fingerprints
requires their matching historical source/environment, not this reorganized checkout. Generated
reports now refer to recorded evaluator identities rather than incorrectly assuming the 7b judge
and current 14b generator are the same model. A completed judge phase can still contain evaluator
failures: inspect failure/missing counts, not just its phase label.

Cleanup verification: 173 affected offline tests passed, one real-model test deselected; full public
collection succeeded (590 selected, 17 deselected). Runtime source and strict router-regression tests
were unchanged. Both existing environments passed `pip check`; this is not a fresh-install result.
No inference, live evaluation, RAGAS scoring, index rebuild or model download was performed.

## Historical frozen evaluation (9 December, older configuration)

This run used older source code, Qwen2.5:7b and prompt v4. **The current application no longer
matches its freeze fingerprint, so these results are not the current accuracy.**

| Prespecified view | Baseline | Hybrid | Reranked |
| --- | ---: | ---: | ---: |
| Primary, 20 cases | 12/20 | 11/20 | 12/20 |
| Excluding wider exposure, 16 cases | 10/16 | 9/16 | 10/16 |
| Excluding confirmed exposure, 17 cases | 11/17 | 10/17 | 11/17 |

- **Retrieval and abstention.**
  - The deterministic Recall@5 was 0.917, 0.917 and 0.898 for the three modes.
  - Answerable questions were refused in 5, 6 and 5 of 18 cases.
  - Reranking was not shown to be better on this benchmark.
- **Exposure of held-out records.**
  - Three held-out records were confirmed exposed during development, and one possibly was.
  - AI-assisted authoring of the dataset limits the independence of every view, which is why all
    three views are reported together.
- **Scores from the same-model judge and RAGAS** depended on eligibility and abstention.
  - High faithfulness did not mean high end-to-end success.

Full details, unchanged since the run:

- [FINAL_AGGREGATES.json](evaluation/FINAL_AGGREGATES.json)
- [summary](evaluation/FINAL_EVALUATION_SUMMARY.md)
- [development vs held-out](evaluation/DEVELOPMENT_VS_HELD_OUT.md)
- [limitations](evaluation/EVALUATION_LIMITATIONS.md)
- [exposure incident](evaluation/HELD_OUT_EXPOSURE_INCIDENT.md)

**Historical approval only.** The 9 December configuration (freeze fingerprint `404d94002b05…` in
`FINAL_AGGREGATES.json`) was approved for that single held-out run.

- That approval does not cover the current revision.
- The current revision has not been approved for held-out evaluation and has not been run on
  held-out data.
- The freeze record itself is kept privately and is not part of this repository.

## Next work

Each item below should be tested with a bounded, measured comparison on development data:

1. Hinglish routing, and how a failed first turn affects later follow-ups.
2. Wrong-subject grounding and unused related facts, addressed through prompting.
3. Applying stated rules to the user's numbers.
4. Splitting a question that covers several topics into separate searches.

## Appendix: development history

Superseded process records from 15–16 December 2026 (earlier revisions, investigations, fixes and
their test runs), preserved unchanged except for heading levels and cross-references. The
results above supersede them for the current revision. Their private paths and `tmp/` commands
are historical records, not runnable public commands.

### A. Offline evaluation, first 30 of the 55 questions (16 December 2026, earlier revision)

This section was written after the first 30 questions ran, when the manual 25-question set had not
yet been supplied; that set was then run separately and is summarized in the historical offline baseline section. The 30 questions below
were not rerun.

The real `ConversationPipeline.ask` ran the exact earlier 18 questions/groups/references and 12
fresh development probes. Fresh questions, expected answers and source-section annotations were
saved before any inference. Sessions were reset between groups, preserving dependent follow-ups.
The existing private Offline runner was extended privately for instrumentation; no public framework,
application, prompt or configuration changes were made. No hosted calls, judge, RAGAS, installation,
download or index rebuild occurred. Protected authoring records and `scripts/dataset/questions.py`
were not read. No Git operation changed contents or history.

#### Recorded configuration

- HEAD `23c3a3bc1be5e86a2acb3c0b43faf905066fae51`, with pre-existing worktree changes. The
  evaluated source/config/dependency-file fingerprint is
  `e5f55fdadffce2ca67f9a791d0a991aeef2aaad86056bd96e3d2aea2f75e03fe`;
  private `manifest.json` records every file hash. HEAD alone does not identify this implementation.
- All three chat stages: local Ollama `qwen2.5:14b`, Q4_K_M, digest
  `7cdf5a0187d5c58cc5d369b255592f7841d1c4696d45a8c8a9489440385b22f6`, temperature 0,
  context 8192, output ceiling 1024. Router v8 and answer v10; hashes match the prompt table below.
- Existing Nomic embeddings, digest
  `0a109f422b47e3a30ba2b10eca18548e944e8a23073ee3f3e947efcf3c45e59f`, 768 dimensions.
  Published generation `20261208t120827166847-b2b2129e`: 12 documents, 72 chunks. Actual source
  file hashes matched the published manifest before the run.
- Semantic 10 + BM25 10, Snowball normalization, RRF constant 60, rerank 15, return 5.
  Cross-encoder `ms-marco-MiniLM-L6-v2`, revision `233902d25c440f23af6f7d6e94d2946bac0bee0a`,
  CPU, batch 16, max length 512. No fallback to hybrid occurred.
- Conservative UTF-8 byte context estimate; evidence ceiling 5,000 bytes, reserve 512 tokens,
  one repair allowed, consistency checks enabled. Memory: 10 turns/8,000 history bytes/2,000
  question bytes/100 sessions, at most three standalone questions.
- Source, settings, corpus, index generation and model identities were checked throughout inference
  and remained unchanged. Documentation updates below occurred after inference.

#### Complete, partial and failed answers

Graded with the rubric in [Methodology](#methodology-and-reproducibility) (PASS = complete,
PARTIAL = partial, FAIL = failed). This is descriptive development evidence from one run, not
independent validation.

| Current test set | PASS / complete | PARTIAL | FAIL | Strict complete-answer rate |
| --- | ---: | ---: | ---: | ---: |
| A. Original 18, predefined-reference grading | 11 | 4 | 3 | 11/18 (61.1%) |
| B. Exact manual 25 | Run separately: 15 | 4 | 6 | 15/25 (60.0%), see the summary above |
| C. Fresh 12 development probes | 9 | 1 | 2 | 9/12 (75.0%) |
| Observed aggregate, 30 questions | **20** | **5** | **5** | **20/30 (66.7%)** |

**Historical comparability caveat:** the previous Offline result remains **14/3/1**. Preserving
that reviewer's treatment of E1, the new original-18 result is **12/3/3**: B4 and E2 are actual
outcome regressions. Current primary grading additionally marks E1 partial because the predefined
reference includes “excluding taxes”. The historical artifact contains the *identical* answer
without that qualifier and counted it complete. That disclosed grading inconsistency is not a
third behavioral regression. The private report gives the before/after grade for all 18 cases.

Every partial or failed current answer:

| Case | Grade | Confirmed component and saved evidence |
| --- | --- | --- |
| A3 carry-forward | Partial | Answer generation: complete leave S2 admitted, but March lapse of excess earned leave and sick/casual carry exclusion omitted. |
| B1 probation remote work | Partial | Reranking/final cutoff: WFH S3 was semantic rank 7, fused rank 10, reranked rank 8, outside final five. Context: WFH S1 ranked fifth and was dropped. Generation: admitted onboarding S5 says “normally”; answer says “cannot … unless”. Ten-day limit missing. |
| B3 interns remote work | Fail | Retrieval: handbook S2 absent from both candidate lists. Generation invents that interns are probationers and transfers the probation rule; query itself correctly names interns. |
| B4 intern earned-leave follow-up | Fail | History-aware rewrite correctly names interns but says `follow_up: false`. The independent rewrite replaces interns with employees and is accepted. Correct intern exclusion was admitted, but the answer addresses employees. |
| D1 broad leave policy | Partial | Retrieval/reranking: leave S1 falls from fused rank 5 to reranked rank 8; S2/S4 finish at 9/7; S3 absent from candidates. Header and S5 enter final five. Missing accrual amount, sick/casual rules and approvals. |
| E1 Hinglish Mumbai hotel cap | Partial | Answer generation: INR 4,500/night given without the tax exclusion in admitted travel S3. Same wording was historically graded complete, as disclosed above. |
| E2 Hinglish Jaipur follow-up | Fail | Classifier proposes out of scope; history-aware understanding correctly resolves Jaipur hotel. Independent check writes “If you are in Jaipur, then what?” with `follow_up: false`. `stands_alone` accepts the nonempty fragment; application keeps out of scope and never retrieves. |
| G2 cash voucher | Fail | Understanding expands conflict disclosure into conflict classification. Generation sees correct conduct S2 but invents that a cash voucher “creates a conflict of interest”; prohibition alone does not establish that inference. |
| H2 expense-payment target follow-up | Fail | Relevant prior claim question supplied. Understanding returns the latest message unchanged with `follow_up: true`; application rejects it as `unresolved_reference` and clarifies before retrieval. Correct anchor is Finance approval, in reimbursement S5. |
| J2 conference-hotel exception | Partial | Correct negative answer about availability, but generation omits written Finance approval before booking, present in the reference and admitted travel S3. |

These diagnoses identify observed execution paths. Why Qwen chose those classifications or
omissions remains unverified; no counterfactual replay was performed. History selection did not
omit the relevant earlier questions in B4/E2/H2. Citation validation accepted genuine quotes;
no validation rule was relaxed.

#### Retrieval, routing, memory and grounding

Rankings are from the same actual requests and rewritten queries, with primary exact chunk-ID
annotations saved before inference. They are non-exhaustive relevance labels, not all equivalent
passages. Macro metrics include every annotated user question, assigning zero to skipped retrieval.
For split questions, top-K results are unioned per user question; MRR uses the first relevant rank
among those lists. Reranked @10 describes candidates, while generation still receives at most five.
These labels/queries differ from the older 12-query diagnostic, so the tables are not comparable.

| Set | Stage | n | Recall@5 | Recall@10 | MRR@5 |
| --- | --- | ---: | ---: | ---: | ---: |
| Original | Semantic | 18 | 0.8167 | 0.8667 | 0.7037 |
| Original | Hybrid RRF | 18 | 0.6889 | 0.8778 | 0.6389 |
| Original | Reranked | 18 | 0.8167 | 0.8778 | 0.6176 |
| Fresh | Semantic | 12 | 0.7917 | 0.7917 | 0.6181 |
| Fresh | Hybrid RRF | 12 | 0.7917 | 0.7917 | 0.7778 |
| Fresh | Reranked | 12 | 0.7917 | 0.7917 | 0.8333 |
| Aggregate | Semantic | 30 | 0.8067 | 0.8367 | 0.6694 |
| Aggregate | Hybrid RRF | 30 | 0.7300 | 0.8433 | 0.6944 |
| Aggregate | Reranked | 30 | 0.8067 | 0.8433 | 0.7039 |

No separate baseline or hybrid **answer** runs were made. Relevant labelled chunks retrieved /
admitted / total: original 16/15/23; fresh 11/11/14; aggregate **27/26/37** (deduplicated per user
question). All passage occurrences retrieved/admitted: original 85/72, fresh 75/62, aggregate
**160/134**. The context budget dropped one retrieved labelled relevant chunk. Supplementary
onboarding evidence in I2's reference makes that case's recall conservative.

| Metric | Original 18 | Fresh 12 | Aggregate |
| --- | ---: | ---: | ---: |
| Intent classification accuracy | 17/18 | 11/12 | 28/30 |
| Final annotated application action | 17/18 | 10/12 | 27/30 |
| Standalone query correct, end-to-end | 15/18 | 7/12 | 22/30 |
| Standalone correct when searched | 15/17 | 7/10 | 22/27 |
| Follow-up resolution | 7/10 | 2/4 | 9/14 |
| Explicit topic-switch success | 1/1 | 1/1 | 2/2 |
| Annotated multi-question need coverage | Not measured | 5/5 | 5/5 |
| Citation integrity, citation-bearing user answers | 17/17 | 10/10 | 27/27 |
| Exact quote-source links | 43/43 | 19/19 | 62/62 |
| Answers with unambiguous unsupported inferences | 1/18 | 1/12 | 2/30 |
| Qualifier overstatement, separately flagged | 1/18 | 0/12 | 1/30 |
| Correct semantic abstentions | Not measured | 2/2 | 2/2 |
| False scope refusals, answerable cases | 1/18 | 0/10 | 1/28 |
| Unjustified clarification, answerable cases | 0/18 | 1/10 | 1/28 |

Standalone correctness is manually reviewed for preserved scope and reference resolution.
G1/G2 drift into conflict classification; I2 leaves “the training” unresolved. E3 still loses
travel context although the final answer gives both deadline rules. Multi-question coverage counts
requested needs addressed, separately from semantic correctness and full reference completeness.

Memory: 29/30 meaningful requests committed exactly once; H2 clarification intentionally was not
committed. All 12 group starts had empty history; stored turn indices were unique and consecutive.
K1 safely refuses live ticket status, counted as a correct abstention, but fails the predefined
knowledge-search/action annotation and gives no source-based absence explanation. L1 states
international allowances are unspecified in a cited claim; its application status is `answered`.
Status strings alone do not measure abstention. No empty claims or rejected generation drafts
occurred (0/32 drafts); repairs: 0. **Repair success and empty-answer repair reliability were not
measured**, with no repair opportunities. Quote integrity did not prevent B3/G2's unsupported
inferences. B1's qualifier overstatement is an additional grounding concern.

#### Performance, artifacts and recommendation

| Set | Total median / P95 seconds | LLM HTTP requests |
| --- | ---: | ---: |
| Original 18 | 4.35 / 10.83 | 59 |
| Fresh 12 | 4.88 / 7.32 | 40 |
| All measured 30 | **4.45 / 8.34** | **99/240** |

P95 uses nearest rank. Aggregate routing median/P95: 1.259/1.901 s; retrieval 0.106/0.235 s;
generation 2.937/6.658 s. These are sums per user question, including zero when a stage is skipped;
stage medians do not sum to total median. Instrumentation overhead is included. Both Ollama models
were already resident: **true model-cold latency is not measured**. First turn, including lazy CPU
reranker load: 8.336 s; remaining 29 turns median/P95: 4.365/8.285 s.

The 99 requests comprise 30 classification, 37 understanding (including independent checks) and
32 generation calls. All returned HTTP 200, no retries, repairs or blocked attempts. No warm-up
questions were added. Ollama reported **61,747 prompt-evaluation tokens and 7,644 output tokens**
across all 99 responses; cache savings were not separately reported. GPU: RTX 5070, 12,227 MiB;
memory used at start/end 11,463/11,429 MiB, not peak measurements. CPU/RAM peak and energy were
not measured. Existing Python 3.11.9 and pinned application packages were used; no fresh-install
reproducibility claim or new application-test result is made.

Private, git-ignored artifacts: `outputs/evaluation/development/final-offline-20261216/` contains
`REPORT.md` (all 30 questions, references, actual outputs, every failure and historical per-case
comparison), `packet.json`, `source_chunks.json`, `manifest.json`, `results.json`, `http_ledger.json`,
`grades.json`, `metrics.json`, `environment.json` and `artifact_hashes.json`. The private runner
extends `tmp/manual_hybrid_evaluation/offline_final/run_offline.py`; preparation/execution commands
actually run were:

```powershell
.\.venv\Scripts\python.exe -X utf8 tmp/manual_hybrid_evaluation/offline_final/prepare_comprehensive.py
.\.venv\Scripts\python.exe -X utf8 tmp/manual_hybrid_evaluation/offline_final/run_comprehensive.py
```

Deterministic artifact checks verified 30 unique cases, unchanged pre-inference packet hash,
99 provider calls matching 99 HTTP attempts, exact citation provenance and quotes, empty group
starts, memory commits and unchanged runtime identities. Completed output files are not overwritten
or silently rerun. Detailed raw artifacts are not public submission files.

**Recommendation (written after the first 30 questions):** keep the application frozen and describe
it as an academic prototype with these development limitations. The manual 25 was afterwards run
within the remaining **25 questions / 141 LLM requests** (82 used); see the historical offline baseline near
the top of this file. No held-out accuracy,
generalization, repair reliability, true cold-start result or completed final validation is claimed.
Fresh probes and grading share development exposure. Do not infer improvement from the historical
14/3/1 result. No Module 9, publication or further tuning was initiated.

### B. Transparent failed-answer verification (16 December 2026, current behavior)

**Implemented:** after the existing repair fails, a complete, safely parsed quotation-failed
draft can be shown directly in Streamlit, clearly marked **AI-generated draft — Verification
incomplete** above its text. This is a display change, not acceptance as a supported answer.
Normal validated answers, legitimate partial answers, evidence abstentions and operational
errors keep their separate existing statuses. No prompts, providers, model settings, retrieval,
index or dependencies changed. Reference citations remain experimental and unselected.

Previously the user saw only the fixed validation-failure message even when usable policy
passages had been retrieved. The confirmed copying error remains: Qwen skipped an intervening
source sentence while quoting the leave-policy header. The new display makes that failure
transparent; it does not fix generation or establish that the draft's conclusions are correct.

#### Flow and file responsibilities

- `pipelines/answering.py`, `generate_answer`: the same initial attempt and at most one repair
  run. Only the last completed response is eligible for a preview, only after a quotation
  failure; an earlier draft cannot replace a malformed, truncated or failed final response.
- `generation/verification/drafts.py`, `inspect_failed_draft`: strictly parses the current
  needs schema, preserves every claim in order (including duplicates), checks all references
  and existing numeric/unit/date/negation detectors, and either returns the entire display-only
  prose or withholds all of it. No claim recovery or cross-draft merging occurs.
- `generation/models.py`, `UnverifiedDraft` / `AnswerResult.unverified_draft`: stores only the
  readable text and Python-derived quotation counts, separate from supported claims and
  citations. Failed results still have `status: validation_failed`, `claims: []`, `citations: []`.
- `ui/components/chat.py`, `_render_failed_validation`: draws the warning above the plain text,
  compact quotation indicator, fixed explanation and retrieved document/section names. Existing
  expandable retrieved evidence supplies original passages and provenance. Retrieved sources
  are explicitly labelled **not verified claim citations**. No unverified markers or copied
  model quotations are attached as validated citations. `help_content.py` describes the new state.

Claim text uses `st.text`, never Markdown/HTML execution. Parsing rejects unexpected JSON fields.
Conservative draft-only display filters withhold recognizable code/HTML, links, credential-like
assignments/tokens, control characters and copied system-instruction lines. Provider exceptions
never enter this preview path. These filters are not a complete secret scanner or semantic
classifier. Legacy and experimental reference contracts conservatively use evidence fallback
rather than attempting an incompatible preview parse.

#### What the indicator means

Each parsed claim counts once in the denominator, including duplicate claims. Its numerator
contribution is one only if **every required quotation** passes the existing exact-match,
label and provenance checks. The existing unique exact-quote label correction still applies.
Every reference is inspected, including references after an inexact quotation; an unknown
label rejects the whole preview. Empty claims, malformed schemas and unsafe output produce no
preview and no numeric indicator. The UI guards zero/invalid denominators.

The indicator is **quotation matching only**, not answer accuracy, confidence or factual
correctness. Valid quotes can support the wrong subject or accompany a misleading paraphrase.
The fixed explanation below the draft asks the user to check the original documents and states
that valid quotations do not prove semantic support. Detected substantive consistency errors
withhold the entire draft even when other claims quote correctly. No claims or conditions are
silently removed to obtain a higher count.

#### Memory and evidence fallback

Conversation memory behavior is unchanged. A validation failure stores the resolved question
and a fixed `not_answered` note; preview prose is never committed as facts. If another part of
a multi-question request succeeds, only the existing supported-part memory path applies.
Later answers still retrieve original documents, and resetting the conversation clears the
preview along with the transcript and memory. Operational errors do not expose earlier drafts.

If parsing, references, consistency or display safety fails, the user gets the existing fixed
failure message, **Verification incomplete** without counts, actual retrieved document/section
names and expandable original passages. Insufficient-evidence responses do not expose draft
claims or speculative alternatives. No model-generated confidence values are used.

#### Evidence and tests

Before testing, the two saved general-leave baseline drafts from the preceding seven-case
comparison were inspected deterministically with their original context. Both produced **1/2
claim quotation checks passed**: the first claim has several references including the inexact
header quote, so that entire claim fails its quotation check; the holiday claim passes. The
complete final draft remains intact in the preview, without citation markers. This is saved
development replay, not a new live result or a quality score.

Affected offline run: **265 passed, 1 failed**, in 34.31 seconds. The new UI test mistakenly
asserted `ConversationTurn.status`; the real field is `answer_status`. Only that assertion was
corrected, and the targeted test then passed (**1 passed**, 2.43 seconds). The failure was in the
new test, not an observed runtime defect. Tests include all-or-nothing draft display, per-claim
counts with multiple references, unknown labels after bad quotes, malformed/unsafe drafts,
numeric and negation errors, one final draft only, repair success, abstention, provider identity
variants, visible UI warnings/progress/evidence, fresh retrieval, memory isolation and reset.

```powershell
.\.venv\Scripts\python.exe -m pytest -q tests/test_unverified_drafts.py tests/test_ui.py tests/test_answering.py tests/test_conversation.py tests/test_memory.py tests/test_ui_state.py tests/test_chat_providers.py tests/test_reference_citations.py tests/test_prompt_versions.py
.\.venv\Scripts\python.exe -m pytest -q tests/test_ui.py::test_unverified_draft_is_visible_with_warning_counts_sources_and_clean_memory
```

Final permitted offline regression: **700 passed, 1 failed, 37 unchanged strict expected
failures, 17 real-model tests deselected**, in 83.80 seconds. The new display and memory tests
passed. The failure was
`test_retrieval.py::test_publication_during_query_pins_both_stages_and_invalidates_cache`,
inside Chroma's collection query through `semantic_query`. It passed in isolation afterwards:
**1 passed**, 1.32 seconds. The underlying cause and any interaction with suite order remain
unverified. Retrieval/index code was not changed, and a passing isolated rerun does not make the
full run clean. No second full run was used to replace that result.

```powershell
.\.venv\Scripts\python.exe -m pytest -q --ignore=tests/test_dataset.py --ignore=tests/test_dataset_separation.py
.\.venv\Scripts\python.exe -m pytest -q -r fE --tb=short tests/test_retrieval.py::test_publication_during_query_pins_both_stages_and_invalidates_cache
```

No additional inference was necessary: **0 of the permitted 4 local model requests used**.
No hosted calls, full benchmark, RAGAS, held-out evaluation, rebuild or optimization cycle ran.
No extra Markdown report, staging, commit or push was created/performed.

Remaining risk: deterministic checks do not generally detect wrong employee-group transfers,
missing qualifiers or arbitrary contradictions. A readable unverified draft can still mislead;
the label and original evidence make its status visible but do not improve measured answer
quality. The previous held-out freeze does not cover this source change. Fresh-install
reproducibility, owner demonstration and repository publication remain pending; this task did
not perform submission preparation. The intermittent full-suite failure also prevents claiming
clean final regression verification; it is recorded rather than hidden by the isolated pass.

### C. Reference-citation investigation (16 December 2026, historical candidate comparison)

**Decision: do not make the candidate the default.** `config.yaml` still selects
`grounded-single-turn-v10`. Unsafe claim-level recovery was removed, not replaced by a weaker
check. The general-leave reliability problem remains unresolved in the default. Do not claim
that successful reference resolution establishes semantic support or that this experiment
provides a new overall application accuracy. No further optimization cycle was started.

#### Confirmed cause and code flow

The fresh general-leave baseline failed `quotation_not_in_evidence` twice. In both raw drafts,
the E1 quotation joined the document title/company name directly to the policy metadata,
skipping the intervening synthetic-data disclaimer. Those strings are not continuous source
spans. This confirms a copying error in this reproduction, not permission to accept the draft:
its policy summary was also incomplete. The original manual request ID remains unreproduced.
Separately, the baseline probation answer changed "normally" into "cannot ... unless", an
unsupported strengthening despite genuine quotes. These are different failure types.

Before: model emits claim text plus copied label/quote pairs; Python validates structure,
quotations and basic consistency, repairs once, then previously attempted unsafe claim recovery.
Now: invalid drafts are withheld in full; a successful repair can replace them. Supported needs
beside empty, unsupported needs still produce the existing legitimate `partially_answered` status.

The optional reference candidate changes only the evidence/output contract. Each whole admitted
passage (a paragraph group) receives an ID such as `E1:P1`, stable for that request's unchanged
context. Keeping the passage together avoids detaching local conditions through sentence
splitting; existing chunk boundaries, including any truncated text, are not repaired.
The model emits `text` plus `evidence_ids`. Python resolves each ID into that passage's exact
text and trusted E-label, then uses the existing needs parser, quote/consistency checks, citation
builder and UI. Names, sections, pages, generation identity and distinct source occurrences
still come from application records. Unknown, empty or ambiguous references reject the whole
draft. IDs are request-local, not durable corpus identifiers or proof that a claim follows.

Changed runtime functions/files: `generation/references.py` adds `reference_entries` and
`resolve_reference_draft` plus the reference output schema; `generation/prompts.py` adds the
unselected `grounded-reference-v1` contract using v10's policy instructions; `core/config.py`
permits that explicit experimental version; `verification/validation.py` resolves the candidate
before the existing checks and removes claim recovery; `pipelines/answering.py` removes recovery
selection. Existing provider adapters, memory, retrieval, settings defaults and index are unchanged.
Historical rejection metadata fields remain readable but new requests do not populate them.

#### Mocked and saved-development checks before inference

- All 56 saved development drafts were replayed: 54 verdicts reproduced; M23's two filename
  rejections now pass under the previously implemented filename fix. No newly measured quality
  gain is inferred from those old verdicts.
- The 55 currently valid drafts were deterministically converted to reference IDs from their
  verified labels. Claim text stayed unchanged and Python-generated quotes passed validation.
  This checks conversion plumbing, not what an LLM will generate with the new schema. The one
  still-invalid draft was not relabelled into a valid conversion.
- Mocked checks verified exact Python quotations and fail-closed behavior after two invalid
  drafts. No model request was used for these checks.

#### Paired local comparison

Seven requested subjects, one run per approach, local digest-pinned `qwen2.5:14b`, temperature 0,
context 8192, output 1024. No routing calls: this isolates answer generation. Six cases reused
saved development contexts (D1, M01, A3, C3, B1, M19); their original retrieval questions differ
slightly from the requested wording and are recorded in the packet. Intern hotel reimbursement
used one fresh reranked retrieval. Every pair received the same evidence text/order/provenance,
verified by hashes. All 4 or 5 saved/admitted passages fit both prompt budgets; no pair required
trimming. References and expected coverage were saved before chat inference.

The model had no transport retries in this controlled run. Each case had one initial response;
only the failing general-leave baseline needed its single repair. Repairs were deferred until
all first attempts finished to reserve budget for every pair. This changes scheduling, not the
repair prompt or evidence. One repair was used; no rejected claims were salvaged.

One unblinded assistant reviewer compared outputs with the predefined coverage and actual source
passages. Correct abstentions count complete; supported but incomplete or imprecise responses
count partial; rejected drafts and clear unsupported conclusions count failed. These are manual
answer-quality grades, independent of the application's `answered` status.

| Case | Current v10 | Reference candidate | Observed difference or limitation |
| --- | --- | --- | --- |
| General leave policy | Failed | Partial | Baseline's two inexact header quotes rejected. Candidate keeps probation/proration but still lacks policy sections absent from retrieval. |
| Permanent-employee leave | Partial | Partial | Candidate additionally drops new-joiner proration, manager approval for shorter requests and approval depending on coverage. Both lack full policy coverage. |
| Carry-forward | Complete | Partial | Candidate drops the 31 March excess-leave lapse and the sick/casual carry/cash exclusion, both retained by baseline. |
| Health eligibility | Partial | Partial | Both omit family/dependent/parent distinctions. Candidate additionally omits explicit inclusion during probation. |
| Hotel reimbursement for interns | Partial | Complete | Baseline reports missing evidence but loosely labels unrelated rules as regular-employee rules, an unestablished hotel scope. Candidate abstains without asserting eligibility or prohibition. |
| Remote work in probation | Failed | Partial | Baseline makes "normally" absolute. Candidate keeps "normally" and joint approval; the 10-day limit and written end date are absent from retrieved evidence. |
| CEO salary | Complete | Complete | Both correctly abstain without inventing a salary. |

| Measurement | Current v10 | Reference candidate |
| --- | ---: | ---: |
| Complete / partial / failed, manual grades | 2 / 3 / 2 | 2 / 5 / 0 |
| Quote-validation failures, attempts / affected questions | 2 / 1 | 0 / 0 |
| Unambiguous unsupported strengthening, answers | 1 | 0 observed |
| Additional ambiguous group-scope statement, answers | 1 | 0 observed |
| Citation-bearing final answers with intact provenance | 5/5 | 5/5 |
| Exact quotation/source links in final answers | 20/20 | 11/11 |
| Chat HTTP requests, including repairs | 8 | 7 |
| Total generation wall time, seconds | 47.193 | 15.814 |
| Median per-question generation time, seconds, repair included | 5.431 | 1.874 |

Candidate quotations are whole passages, so quote-link counts differ and do not measure
completeness. No candidate unsupported conclusion was observed in these seven outputs, but the
mocked `test_real_reference_is_not_a_semantic_support_guarantee` deliberately demonstrates that
an incorrect employee-group claim can pass with a real ID. Existing number/unit/negation checks
remain limited detectors; they do not enforce arbitrary conditions, exclusions or entailment.
The candidate lost mandatory approval details compared with baseline, so it fails the adoption
rule despite eliminating copying failures. No additional prompt or model variant was tried.

Total local inference usage: **15 chat HTTP requests plus one query embedding call = 16** of
the allowed 20. The chat transport enforced a 19-request ceiling to reserve the embedding call.
No hosted provider, judge, RAGAS, held-out test, index rebuild, dependency/model download or full
benchmark was used. Timing is a single sequential run, baseline first in each pair, without
counterbalancing or cold-start measurement; it is not a controlled speedup claim. Retrieval,
routing and UI latency are excluded. Retrieval omissions limit the answer comparison.

#### Offline verification and retained artifacts

Affected suite, run once after the code changes: **270 passed, 7 real-model tests deselected,
0 failed**, in 34.59 seconds. No expected-failure markers were added or changed. Tests cover
unknown/wrong references, injected quote fields, empty references, source occurrence preservation,
numeric/unit/negation rejection, successful and failed repair, full withholding of rejected drafts,
legitimate partial answers, multi-question handling and existing provider/UI behavior. The earlier
multi-question fixture now pins a fake context explicitly instead of requiring a real index.

```powershell
.\.venv\Scripts\python.exe -m pytest -q tests/test_reference_citations.py tests/test_answering.py tests/test_answering_integration.py tests/test_conversation.py tests/test_conversation_integration.py tests/test_prompt_versions.py tests/test_chat_providers.py tests/test_ui.py tests/test_ui_state.py tests/test_ui_integration.py tests/test_module7_corrections.py tests/test_evaluation_metrics.py
```

No final full regression was run because the reference candidate was not accepted. Private,
git-ignored `tmp/reference_citations/` retains `compare.py`, pre-inference `packet.json`,
`replay.json`, raw `results.json` with the request ledger and model identity, and `metrics.json`
with per-case grades. Commands actually run:

```powershell
.\.venv\Scripts\python.exe -X utf8 tmp/reference_citations/compare.py prepare
.\.venv\Scripts\python.exe -X utf8 tmp/reference_citations/compare.py run
```

Completed results are protected against accidental overwrite by the runner. Preparation performs
the single fresh query embedding; replay/inspection makes no inference calls. The older private
`replay_partial.py` refers to the removed recovery function and is now historical. No submission
preparation, staging, commit or push was performed. The default's quote-copying failure remains a
known blocker to claiming this reliability problem is resolved; any further solution needs a
separately authorized task. The prior freeze fingerprint does not cover this changed source.

### D. Bounded partial-recovery review (16 December 2026, historical; superseded by C)

**Decision: recovery safety is not established; do not approve this candidate for the final
development freeze.** No application, prompt, configuration, retrieval or index change was made
during this review. The requested boundary was to report the limitation and stop if the existing
contract could not guarantee safe recovery. No new overall accuracy is claimed.

The handoff implementation was already present: `recover_valid_claims` and
`_claims_before_first_rejection` in `generation/verification/validation.py`, recovery selection
in `AnsweringPipeline.generate_answer` / `_recover_partial_answer`, rejection metadata in
`generation/models.py`, diagnostics, focused tests and a private deterministic replay script.
It preserves the single repair allowance, chooses one draft (most retained claims; later draft
on a tie), rebuilds only retained citations and uses `partially_answered` with the requested
fixed notice. It does not merge drafts. Whole-draft validation still rejects the first invalid
claim; recovery runs only if no complete draft passes and no generation call failed.

**Confirmed limitation:** withholding later claims within one need does not establish that
earlier claims or other needs are independent. The schema records needs and claims, without
semantic dependencies. The existing quote and consistency checks do not establish entailment.
Two synthetic, fake-provider replays used this evidence (not company policy or a live result):

```text
Employees may work remotely. This permission requires manager approval.
```

The permission claim quoted its first sentence exactly. A second claim stated the required
approval, but supplied the inexact quotation `Manager approval is required.` Both drafts failed
with `quotation_not_in_evidence`. Recovery then displayed:

```text
Employees may work remotely. [E1]
Some additional details could not be verified against the available evidence.
```

This happened both with the condition after the permission in one need, and with the condition
in an earlier separate need (the latter also listed `approval` as uncovered). Each fixture used
two fake generation responses, with consistency checks enabled. A generic partial notice does
not restore the necessary approval condition. No language rules or schema changes were added to
try to infer those dependencies, and the pre-existing candidate code was left intact.

The supplied request ID `d757e5fc6a22` was not found in the searched development artifacts or
temporary files. Its exact rejected claims and whether recovery would retain any are unverified.
Normal UI requests do not capture raw drafts (`RequestTrace` capture is opt-in).
Saved artifacts for both the original 30 and manual 25 development runs were found; the opening
30-only summary above predates the latter. Those artifacts were replayed without inference, not
regraded or rerun. The private `replay_partial.py` reports M23's old filename rejection now passes
whole-draft validation; its subsequent `still validation_failed` line is a replay-reporting
artifact, not the current validator result. It demonstrates no recovered partial answer.
An independent pass through all **56 saved drafts** reproduced 54 saved validation verdicts;
only M23's two filename rejections changed to accepted, as already documented for the earlier
filename fix. One other draft still failed validation and yielded no recoverable claims. This
replay neither reproduces the missing manual leave request nor measures new answer accuracy.

Affected offline verification:

```powershell
.\.venv\Scripts\python.exe -m pytest -q tests/test_answering.py tests/test_conversation.py tests/test_ui.py tests/test_ui_state.py tests/test_prompt_versions.py
.\.venv\Scripts\python.exe -X utf8 tmp/manual_hybrid_evaluation/offline_final/replay_partial.py
```

Pytest: **179 passed, 1 failed**, in 23.02 seconds. The pre-existing
`test_recovered_partial_sub_answer_keeps_the_multi_question_partial_contract` fails before
answering because its `RecordingRetriever` lacks `index_settings` when the pipeline pins the
index for multiple questions. This is a fixture failure, not successful verification of that
recovery path. No expected-failure markers were changed. Existing answering tests passed for
valid claims, partial recovery, all-invalid claims, quote/label/number rejection, successful and
failed repair, no cross-draft merging, insufficient evidence and unfinished responses.

Live model requests during this review: **0**. Earlier task-specific live usage could not be
established, so no remaining allowance was assumed. No full benchmark, protected records,
installation, download, publication, staging or commit was performed. A final broad regression
was not run because no shared answer contract or runtime code was changed. Recovery approval
and the failing fixture remain pending; submission preparation was not started.

### E. Earlier development check (16 December 2026, before the last application fixes)

- **What ran:** the 18 development questions in five conversations (A–E) used for the 15 December
  experiments, through the real `ConversationPipeline.ask`, once each (n=1). The existing published
  index and Nomic embeddings were used; nothing was rebuilt. Temperature 0.
- **Prompts verified by SHA-256 before the run:** classifier `63883cb6…`, understanding `84c6e27b…`,
  answer v10 `6ec93bd3…` (full hashes in [Evaluated prompt versions](#evaluated-prompt-versions)).
- **Request budget:** 54 of the allowed 60 local chat requests (3 per turn, no repairs, no retries,
  nothing blocked). No hosted provider, LLM judge or RAGAS was used.
- **Grading:** one assistant reviewer compared each answer with reference facts written from
  `data/documents` before the 15 December runs, using the same rubric as those runs (factual
  correctness and completeness together). The reviewer knew which configuration produced the answers.

| Measure | Result |
| --- | --- |
| Complete / partial / failed answers | **14 / 3 / 1** |
| Intent: stage 1 alone / after the stage-2 check | 17/18 / 18/18 (E2 "Aur agar Jaipur mein ho toh?" was proposed as out of scope, then confirmed as a search) |
| Standalone question correct | 17/18 (E3 not linked to the earlier hotel questions) |
| Citation integrity | 18/18 answers, every quote exact, 0 repairs |
| Answers with an unsupported claim | 1 (B3, see below) |
| Passages retrieved / admitted to the prompt | 90 / 82; the fifth passage was dropped by the budget in 8 of 18 turns |
| Warm turn latency, median (max) | 4.17 s (10.12 s); first, cold turn 37.5 s |
| Memory | every turn stored once, consecutive turn numbers in each conversation |

Remaining partial and failed answers:

| Case | Result | What happened | Component (evidence) |
| --- | --- | --- | --- |
| B3 "What about interns?" (after work-from-home questions) | **Fail** | "Interns, who are considered probationers, must normally attend the office" | Retrieval did not return the handbook passage saying interns follow their engagement letters; the answer model then applied the probation rule to interns. The quote is genuine, so citation checks cannot catch this. The same error occurs with answer v9 and in the hybrid runs. |
| B1 probation remote work | Partial | Exception and both approvers given; "normally" was turned into "cannot … unless"; 10-day limit missing | Retrieval (the 10-day passage was not in the top 5), context budget (the "normally" passage was retrieved but dropped) and answer prompt (v10 also drops "normally" when that passage is admitted, 15 December replay). |
| A3 carry-forward | Partial | 6 days, use by 30 June; omits that leave above the cap lapses on 31 March | Answer generation: the passage was admitted. |
| D1 "What is the company leave policy?" | Partial | 18 days, monthly accrual, carry-forward, 10 holidays; no 1.5 days per month, sick/casual leave or approvals | Retrieval: the leave policy's header chunk ranked first and its sections S1–S4 were not retrieved. |
| E3 Hinglish claim deadline | Complete, context unresolved | Both rules stated (travel 15 days after the trip, non-travel 30 days) | Query understanding treated it as a new question; the answer covered both cases. |

**Comparison on the same 18 questions** (n=1 each; grades from the same rubric):

| Configuration | Router / answer prompt | Complete | Partial | Failed |
| --- | --- | ---: | ---: | ---: |
| Hybrid, 15 Dec: Qwen intent, Gemini understanding, Qwen answer | v7 / v9 | 12 | 3 | 3 |
| All Gemini, 15 Dec (reference only) | v7 / v9 | 15 | 3 | 0 |
| Hybrid after the 15 Dec fixes (same allocation as the first row) | v8 / v10 | 14 | 3 | 1 |
| **Offline, all local Qwen2.5:14b (submitted default), 16 Dec** | v8 / v10 | **14** | **3** | **1** |

The Offline and fixed Hybrid runs failed and partially answered exactly the same cases. Eighteen
questions at n=1 cannot show that results generalise; these are development checks, not accuracy.

**Configuration decision.** Answer prompt v10 stays selected. It showed no grounding or functional
regression offline. In the 15 December replay on identical evidence, v9 kept more detail on B1 and
A3, but v10 fixed E3; B3 fails with both. No new prompt version was made. Retrieval, chunking and the
index were not changed.

**Provider error fix (NEW-09), 16 December.** LangChain adapters can wrap a provider SDK error in
their own exception; the HTTP status then exists only on the wrapped error. `generation/hosted.py`
`_failure` now reads the status from the whole exception chain (`_error_chain`, `_http_status`), the
same way for every hosted provider. A Gemini 401 or 429 is now reported as a key or rate-limit
problem instead of "unusable reply". Tested with mocked errors only (17 new tests in
`tests/test_chat_providers.py`, including the real langchain-google-genai wrapper); no hosted call was made.

**Offline test suite, 16 December (before the fixes below):** 619 passed, 0 failed, 38 strict expected
failures, 17 real-model tests deselected; the two protected dataset modules were not run.

**Conversation-recovery and citation fixes, 16 December (after the 18-question check above).** The
18-question results above were recorded before these two changes and were not rerun.

- *Topic carried into a new request.* Reported sequence: two onboarding questions failed validation,
  then "okay tell me about leaves" still searched onboarding, with "History required: no". A router
  replay on that history (local, 2 requests) showed stage 2 labelled the message self-contained but
  wrote "What are the policies and formalities related to leaves for employees?", taking
  "formalities" from history. Self-contained rewrites were checked only for numbers and negation, so
  it was searched. Fix (`memory/router.py`, `_rewrite_without_history`): a message stage 2 calls
  self-contained is rewritten once more without history. That rewrite is searched if the message
  also stands alone. If it does not (follow-up or no question), the message is treated as a
  follow-up and the first rewrite is kept, so "What about interns?" still resolves. Topic switches
  cost one extra routing call; follow-ups do not. Router prompt v8 is unchanged.
- *Repeated `quotation_not_in_evidence` / `model_generated_source_filename` on "onboarding
  formalities".* The raw reply (local, 2 requests) copied "onboarding_guide.docx (NC-HR-ONB-010)
  lists joining tasks." exactly but labelled it E1; the text is in E2. The generic repair hint did not
  name the label, and the repair then put the file name into the claim text. Fix
  (`verification/citations.py`, `correct_quote_labels`): a quote copied exactly under a real but
  wrong label is moved to the one passage that contains it. Quotes are never altered; a quote found
  nowhere or in several passages still fails, and file names in claim text are still rejected.
  Underlying cause, not fixed: retrieval for "onboarding formalities" returns passages that only
  refer to the onboarding guide (S5 and cross-references). Guide sections S1–S4, which hold the
  joining steps, never mention "onboarding", so the answers stay thin.
- *Live check (local Ollama qwen2.5:14b, Offline, one conversation, 23 of at most 24 requests
  including the 4 diagnostic requests; no hosted calls).*
  - Onboarding formalities: answered on the first attempt; the E1 label was corrected to E2.
  - Rephrased onboarding question: answered.
  - "okay tell me about leaves": the first rewrite again carried over "formalities"; it was replaced
    by "What policies does the company have regarding leaves?" and answered after one repair.
  - "What about carry-forward?": resolved from history (2 routing calls) and answered from
    leave_policy.pdf S2.
  - First-day laptop: answered from onboarding_guide.docx S2.
  - No turn failed validation in this run, so recovery after a failed turn was verified only with
    mocked tests.
- **Offline test suite after the fixes:** 633 passed, 0 failed, 37 strict expected failures, 17
  real-model tests deselected. One former expected failure now passes: a new subject is no longer
  narrowed to the earlier employee group when stage 2 calls the message self-contained.

**Final manual-test defects, 16 December (later the same day).** Local Qwen2.5:14b, Offline; no
hosted calls; the 18-question check was not rerun.

- *Confirmed defect: empty answer displayed as grounded.* "What is the salary of the CEO?" showed
  "[] [E1] [E2] [E3] [E4] [E5]". In the raw reply, the claim text was the literal "[]", with all five
  passages quoted in full as evidence. The quotes were exact and "[]" is neither empty nor a
  citation marker, so validation accepted it. Fix (`verification/validation.py`): claim text must
  contain a letter or digit, otherwise `empty_claim` goes through the existing repair. The repair
  hint now says a need without support gets `claims: []`, which the application renders as
  insufficient evidence. Live: 4 requests. 3 reproduced the defect; in the 4th, the same reply was
  rejected. The repair outcome was not observed live because the cap was reached; it is covered by
  mocked tests.
- *Confirmed defect: explicit document-list request turned into the previous search.* After "Tell me
  about the security", stage 1 classified "okay tell me about the policies do u have" as
  `document_discovery`. Stage 2 then called it a follow-up, and the security search was repeated.
  Fix (`memory/router.py`): when stage 1 proposes a direct reply and stage 2 says follow-up, the
  message is rewritten once without history. If it stands alone, stage 1's reply is kept; a
  fragment such as "And for interns?" stays a follow-up. Live: the document list was shown (3
  routing calls).
- *Model limitation: security quotation failure.* The failed first reply joined two non-adjacent
  sentences of one passage into one quote, skipping the sentence between them. It finished normally
  (`done_reason` stop); the label was right, and normalization was correct. Validation was not
  relaxed. The repair hint now asks for one continuous span and separate quotes for separate
  sentences. In the verification run, the first attempt passed, so the new hint was not exercised live.
- *New conversation:* `ConversationMemoryStore.reset` clears the session's turns and pending
  clarification and moves its epoch forward; the UI also clears the transcript and the queued
  clarification. A mocked test confirms that neither routing stage receives earlier context after a
  reset; turn numbers keep increasing by design.
- Live requests for these cases: 4 for the empty answer and 13 of 16 for the others.
- **Offline test suite:** 688 passed (648 with the public command), 0 failed, 37 strict expected
  failures, 17 real-model tests deselected.
- **Still not fixed (model or retrieval limitations):** intern holidays confused with earned leave;
  interns treated as probationers in a work-from-home answer; incomplete onboarding retrieval;
  occasional incomplete answers to questions with several topics.

**Router selection correction, 16 December (after the 55-question evaluation).** The 55-question
evaluation (`outputs/evaluation/development/final-offline-20261216*`, measured before this change)
attributed B4, M14 and M16 (and E2) to the history-free rewrite selection.

- *Changes (`memory/router.py`; no prompt, model or retrieval change):*
  - A stage-1 document list or out-of-scope reply is now overridden by a follow-up unless the
    follow-up rewrite only repeats an earlier question word for word (case and spacing ignored).
    This replaces the history-free check on that path and saves one routing call.
  - When the kept rewrite fails the existing number/negation check, the unused history-free
    rewrite is searched if it passes that check, whatever its follow-up label.
- *Deterministic replay* (`tmp/.../replay_router.py`, saved raw replies only, no model calls):
  58 decisions (55 evaluation turns and 3 protected live turns). 4 changed, all as intended:
  E2 and M16 now search the Jaipur hotel question, M14 searches the question with both amounts,
  and the earlier document-list reproduction now lists documents. 54 were unchanged, including the
  protected leave switch and C3, J2, M07, M09, M22.
- *Live check* (Offline, 4 fresh sessions, 25 local requests; cumulative 206 of 240):
  - Jaipur follow-up: searched and answered (INR 3,000, taxes excluded).
  - Broadband: searched with both amounts (₹700 reimbursed).
  - Security then "policies do u have": document list.
  - Onboarding then "Okay, tell me about leaves.": clean leave search.
  - These are single targeted checks; no new overall accuracy is claimed.
- *Not fixed (B4):* "Do they receive earned leave?". Both drafts were labelled self-contained;
  the history-aware one correctly said interns, and the history-free one invented "employees".
  Structurally this matches a topic switch where the history-aware draft carried an old subject.
  Fixing B4 would need a language rule or trusting the label, so the current behaviour is kept.
- **Offline test suite:** 693 passed, 0 failed, 37 strict expected failures, 17 real-model tests
  deselected. With the public command: 653 passed in two consecutive runs. One earlier public run
  had 1 failure that was not captured, so it is unidentified (an intermittent Chroma indexing test
  failure was seen earlier the same day).

**File-name validation and the transfer instruction, 16 December.**

- *Cause (confirmed from raw replies):* "What is the leave policy for permanent employees here?"
  failed validation twice. Every claim was supported and exactly quoted. One claim,
  "Leave balances and approval rules are detailed in leave_policy.pdf (NC-HR-LEAVE-002)", was
  rejected only because it named a file, and that file name is in its own cited quote (handbook S3).
  The repair repeated the same claim. Nothing was invented or attributed to the wrong source.
- *Fix (`verification/validation.py`):* a file name in claim text is accepted only if that claim's
  own quote contains it; the quote is still verified against its evidence. Invented file names, file
  names only in metadata, and file names quoted by another claim are still rejected. Prompts,
  schema, number checks, citation resolution and the repair hint are unchanged.
- *Replay:* 56 saved drafts from the 55-question runs were revalidated, and the saved verdicts were
  reproduced. Only M23's two work-from-home drafts change from rejected to accepted.
  - Trade-off: the accepted draft drops "confirmed" from the hybrid-work eligibility, and the second
    draft drops "normally". The file-name rule had been hiding these qualifier losses by accident.
- *Live check:* the saved failing drafts now validate, and a live rerun answered on the first
  attempt.
- *Transfer instruction, not adopted:* "Can interns claim hotel reimbursement?" produced
  "interns cannot claim", from absence of evidence. Answer prompt rule 4 already forbids transferring
  restrictions and treating silence as a prohibition. A candidate sentence added to rule 4 was tried
  without a code change, on the intern question and three controls (one request each):
  - the controls were word-for-word identical to their saved answers;
  - the intern answer no longer stated a prohibition, but still did not return `claims: []` and still
    made an unsupported generalization.
  One partial improvement does not justify a new prompt version, so v10 is unchanged.
- Local requests: 14. Offline test suite: 698 passed, 0 failed, 37 strict expected failures.

### F. Application fixes and prompt refinement (15 December 2026)

Development evidence: the private manual hybrid and all-Gemini runs (18 development questions,
n=1 each). No held-out data was read and no hosted call was made for this revision.

- Stage 1 receives the previous standalone question as context; the latest message stays the one
  classified. With history, a stage-1 document list or out-of-scope reply is confirmed by stage 2
  first (one extra local call, only in that case). Greetings and capability questions stay direct.
- Memory also keeps document lists and out-of-scope replies (`direct_response`) and failed requests
  whose question was resolved (`not_answered`), each with a fixed note and no answer text.
- A failed model call records its stage, provider, model and HTTP status (only when one was
  received). Hosted failures name that provider; local failures keep the Ollama advice.
- Save & Apply, Restore Defaults and Forget Saved Credentials keep the conversation: every
  services object of a workspace shares one conversation store.

The prompt versions and SHA-256 hashes recorded at this point are listed in [Evaluated prompt versions](#evaluated-prompt-versions).

Router v8 adds the earlier-question context and teaches implicit continuation without a pronoun
(a general example, not a dataset question). Answer v10 keeps v9 and asks for every case of a
conditional rule when the question does not say which applies, kept qualifiers, no inference from
silence in either direction and concise claims. Schema, citation validation and the numeric
consistency checks are unchanged; v10's largest prompt is no larger than v8's.

Offline verification: 602 passed, 17 deselected (real-model tests), 38 strict expected failures
(unchanged, none added), 0 failed. The two dataset modules that read protected files were not run.

Bounded local smoke test (development groups B and E, 7 turns per configuration, local
`qwen2.5:14b` at temperature 0, existing index, n=1 per question; a smoke test, not an accuracy
measurement). The three configurations isolate the application fixes, the router prompt and the
answer prompt:

| Case | Phase 1 fixes, answer v9 | + router v8 final, answer v9 | + answer v10 |
|---|---|---|---|
| B1 probation remote work | Exception, approvers and "generally from the office"; no 10-day limit | Same | Exception and approvers; "generally" claim dropped |
| B3 "What about interns?" | Searched (earlier run: document list). Answer wrongly treats interns as probationers | Same | Same |
| B4 "Do they receive earned leave?" | Interns do not receive earned leave | Same | Same |
| E2 Hinglish city follow-up | Stage 1 said out of scope; stage 2 found the follow-up; INR 3,000 | Same | Same |
| E3 claim deadline after hotel questions | Not rewritten; only the non-travel 30-day rule | Same | Not rewritten; both rules: travel 15 days after the trip, non-travel 30 days |

All 21 turns were stored once, with consecutive turn numbers. The router refinement changed no
output in this run: Qwen still treats the E3 message as self-contained, so implicit continuation
remains open. The E3 answer is now complete because v10 states both conditional rules. The B3
group transfer and B1's missing limit (WFH S3 not retrieved) remain known limitations.

#### Router v7 and answer v9 (historical)

Router v7 keeps the existing intent classifier and updates query understanding to preserve explicit
details in the latest message, use history to fill gaps and write complete standalone questions.
Answer v9 asks for a direct policy conclusion, including scenario inputs, conditions and timing, and
requires support for the same entitlement. Its filename repair targets claim text while preserving
verbatim quotes and evidence labels. The original rejected filename and clarification drafts are
unavailable, so the exact wording that triggered the reported failures is unverified.

The v3–v8 schemas, normal prompts and repair prompts matched the pre-change snapshot. The private
snapshot also preserves the v6 router text. The current configuration has no held-out approval.

Targeted offline verification completed with 187 passed and 38 strict expected failures. Two
preliminary runs each found the same stage-two budget fixture failure. The final fixture checks
that classification fits while the understanding prompt with clarification context exceeds the
budget. The prompt budget settings and runtime checks are unchanged.

```powershell
.\.venv\Scripts\python.exe -m pytest -q -r fE tests/test_answering.py tests/test_prompt_versions.py tests/test_router.py tests/test_conversation.py
```

#### Phase 1 chat-provider checkpoint

The default still uses the same local Qwen model for intent, understanding and answering. Hybrid
configuration can supply separate models to those stages. Router v7 and answer v9 prompt text,
the embedding fingerprint and the published index are unchanged. The existing evaluation entry
point still requires its shared Offline configuration.

The affected offline suite finished with 276 passed, 38 strict expected failures and three
real-model tests deselected. The provider suite then passed all 16 tests after adding the explicit
guard against OpenAI models with built-in search. Streamlit tests exercise Settings and browser
session isolation using fake chat responses.

`python -m scripts.compare_chat_models --prepare` creates an ignored development packet from the
published corpus manifest. It freezes the router inputs and the answer question, schema, prompt,
and admitted passages. The passages are curated to hold answer evidence constant. The packet
contains 16 router requests and six answer requests per model. The replay records raw structured
text, validation outcomes, timing, usage and estimated cost when pricing and usage are supplied.
The comparison has no live results. It requires a separate approved run.

### G. Development results before the targeted prompt update (historical)

#### 24-message development run (Qwen2.5:14b, v8, reranked)

The run went through the full `ConversationPipeline`. One assistant reviewer, who also contributed
to the implementation and saw which system produced each output, compared the outputs with
reference points written before the run.

| Complete | Partial | Failure |
| ---: | ---: | ---: |
| 13 (54.2%) | 4 (16.7%) | 7 (29.2%) |

- **Four failures were application defects in number-word, topic and spelling handling.**
  - Each was fixed afterwards and checked on its own case: two became complete and two partial.
  - The 24 messages were not run again, so no new aggregate figure exists.
- **The other three failures, none caused by retrieval:**
  - a Hinglish request classified as out of scope;
  - a genuine quote used for the wrong subject;
  - a follow-up to a first turn that had failed and was never stored in memory.

#### Retrieval diagnostics (12 development queries, 72 published passages)

Relevance was labelled before retrieval, using exact passage IDs. Timings come from a single warm
run.

| Mode | Hit@5 | Recall@5 | Precision@5 | MRR@5 | Warm median |
| --- | ---: | ---: | ---: | ---: | ---: |
| Hybrid, normalised BM25 (current) | 1.0000 | 0.9722 | 0.3167 | 1.0000 | 18.00 ms |
| Reranked, normalised BM25 (current) | 1.0000 | 1.0000 | 0.3333 | 1.0000 | 53.24 ms |
| Semantic only (original audit) | 1.0000 | 0.8472 | 0.2667 | 0.8611 | 24.55 ms |
| Hybrid (original audit) | 1.0000 | 0.8889 | 0.2833 | 0.9444 | 24.79 ms |
| Reranked (original audit) | 1.0000 | 0.9583 | 0.3167 | 1.0000 | 67.64 ms |

- **Metric definitions:**
  - Hit@5: at least one relevant passage is in the top five.
  - Recall@5: relevant passages found ÷ all labelled relevant passages.
  - Precision@5: relevant passages found ÷ 5.
  - MRR@5: 1 ÷ the rank of the first relevant passage.
  - All four are averaged over the queries.
- **Two experiments:**
  - Normalising BM25 tokens (stemming, keeping codes and numbers) improved recall.
  - Adding metadata to BM25 did not help, and it was dropped.
- **How to read the results:**
  - Retrieval recall is not answer completeness.
  - Twelve queries cannot show that the results generalise.
  - The context budget dropped the fifth passage in 13 of 18 searches in the 24-message run. No
    failure was traced to that loss.

#### Router v6 comparison (6 development cases × 3 retrieval modes)

| Case | v4 | v5 | v6 |
| --- | --- | --- | --- |
| Q006 password length and MFA | answered | answered | answered |
| Q017 broadband bill versus allowance | out of scope | out of scope | answered |
| Q029 exactly INR 25,000 approval | answered | answered | answered |
| Q031 probation health / hybrid eligibility | answered | answered | answered |
| Q036 earned-leave carry-forward follow-up | answered | answered | answered |
| Q041 unavailable individual salary | out of scope | insufficient evidence | insufficient evidence |

- **Scope.**
  - This records routing behaviour only. It is not a correctness score.
  - The same six cases were used to choose v6, and the same assistant reviewed them.
  - Q017 is now answered but still does not compare INR 700 with the INR 1,000 ceiling.
  - Hinglish was not tested.
- **Judge and RAGAS scoring could not run.**
  - The configured, digest-pinned judge `qwen2.5:7b` is not installed. No model was downloaded and
    no replacement judge was used.
  - Full scoring needs either the 7b model restored or a separately recorded run with a 14b judge.

#### Changes since those runs (no model calls)

- **Simplification.**
  - Semantic ranking of conversation history was removed. History is now the newest turns that fit
    the prompt budget.
  - Prompts v3–v7 moved to `generation/legacy.py`, and their hashes were checked as unchanged.
  - Unused settings were removed.
- **Rewrite checks.** Python now checks only that numbers, units and negations survive a rewrite.
  The language model handles everything else.
  - The accepted risks of this choice are kept in `tests/test_router.py` as strict expected
    failures: carrying an earlier group or topic forward, dropping one of two topics, and leaving
    "it" unresolved.
- **Off-subject quote check: tried and removed.**
  - A word-based check for quotes about the wrong subject was tried. In one live run it removed the
    misleading claim, but the answer was still incomplete.
  - It was removed because static language rules would keep growing. The issue is left for
    prompt-level work.
- **Offline test results.** The full suite passed 591 tests, with 38 strict expected failures and
  17 real-model tests deselected.
  - In one earlier run of four, one test failed. It was not identified, and the next three runs
    passed.
