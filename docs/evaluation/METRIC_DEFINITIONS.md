# Module 8 metric definitions

Source of truth: `src/enterprisemind/evaluation/` (`retrieval_metrics.py`, `answer_metrics.py`,
`scoring.py`, `aggregate.py`, `judge.py`) and `scripts/ragas_score.py`. Every reported value
carries its numerator and denominator (or count) and a missing count. `None` means missing or
not applicable; it is never averaged as zero.

## 1. Retrieval (deterministic)

**Relevance unit:** `(source filename, section_id)` from the case's `expected_evidence`.
- A chunk is relevant only when its own source *and* section match an annotated unit. A match
  on the document alone does not count.
- Several chunks from one annotated section count once for recall.
- Unanswerable cases have no units and are **not applicable**. They are never scored 0 or 1.

| Metric | Definition (k = cut-off; ranked = units of the first results) |
| --- | --- |
| Hit Rate@k | 1 if any of the first k items is relevant, else 0 |
| MRR@k | 1 / rank of the first relevant item within k, else 0 |
| Precision@k | relevant items in the first k ÷ k (fixed denominator: a short list is penalised) |
| Recall@k | distinct relevant units in the first k ÷ all annotated units |

**Stages:**
- semantic@10 (all modes), keyword@10 and fused@10 (hybrid and reranked), reranked@5
  (reranked).
- final@5 is the context passed to answering.
- A stage that a mode does not run is reported as `not run`, not zero.
- A request that never reached retrieval has `retrieved: False` and is counted separately.

**Coverage** (distinct annotated units ÷ all annotated units):
- *Final context coverage:* units present in the final ranked list.
- *Prompt-admitted evidence coverage:* units of chunks actually admitted into the prompt after
  the byte budget. This shows evidence lost to the budget.
- *Cited evidence coverage:* units of chunks the answer cited.
- *Multi-source document coverage:* expected documents present in the final list ÷ expected
  documents, for cases with more than one expected source.

**Hand-calculated tests** (`tests/test_evaluation_metrics.py`):
- `test_hit_rate_hand_calculated`, `test_mrr_hand_calculated`,
  `test_precision_and_recall_hand_calculated`
- `test_duplicate_section_chunks_do_not_inflate_recall`
- `test_short_lists_use_the_fixed_k_denominator`
- `test_document_match_without_section_match_is_not_relevant`
- `test_multi_source_document_coverage`
- `test_unanswerable_case_is_not_applicable_for_retrieval`
- `test_request_that_never_retrieved_is_missing_not_zero`

Annotations list the evidence an author judged necessary. They are not exhaustive passage-level
judgments, so Precision@5 (about 0.23) understates useful context.

## 2. Answer outcomes (rubric fixed before results)

`classify_outcome(status, is_answerable, judge_correctness)`:

| Application status | Answerable case | Unanswerable case |
| --- | --- | --- |
| `answered` | judge: `correct_complete` / `partially_correct` / `incorrect` (or `unjudged` if the judge failed) | `unsupported_answer` (strict, even when hedged) |
| `insufficient_evidence` | `false_abstention` | `correct_abstention` |
| `validation_failed` | `validation_failure` | `validation_failure` |
| `operational_error` | `operational_failure` | `operational_failure` |
| `clarification_needed` | `clarification_requested` | `clarification_requested` |
| `rewrite_failed` | `rewrite_failure` | `rewrite_failure` |
| no result (input rejected) | `input_rejected` | `input_rejected` |

**Outcome score:**
- 1.0: `correct_complete`, `correct_abstention`
- 0.5: `partially_correct`
- 0.0: `incorrect`, `false_abstention`, `unsupported_answer` and every failure outcome
- `unjudged` has no score and counts as missing.

**Reported answer metrics:**
- *End-to-end success over all planned cases (primary, M8-14):* confirmed successes
  (`correct_complete` + `correct_abstention`) ÷ every planned case of the mode. Cases that were
  never executed, and executed cases that were not judged (`unjudged`), stay in this
  denominator as "not confirmed successful", which is not the same as incorrect.
- *End-to-end success among scored cases:* the same numerator ÷ the scored cases. It is shown
  beside the primary value together with the missing count.
- Every aggregate also reports `planned_cases`, `executed_cases`, `not_executed_cases`,
  `correct_complete`, `correct_abstention`, `unjudged` and `missing_evaluations` (unjudged plus
  not executed). The rubric score mean is reported beside them.
- *Answered answerable, correct and complete:* among answered answerable cases, the judge's
  share of `correct_complete`. *At least partially correct* also includes `partially_correct`.
  This is the conditional quality of the answers that were given.
- *False abstention rate:* `false_abstention` ÷ answerable cases.
- *Validation and operational failure rate:* the share of all cases.
- *Repair rate:* cases with more than one generation attempt.

## 3. Abstention confusion matrix

`abstention_confusion` treats abstention (`insufficient_evidence`) as the positive class; the
actual positive is an unanswerable case.
- TP = correct abstention, FP = false abstention, FN = unsupported answer, TN = answered an
  answerable case.
- Correctness of the TN answers is judged separately.
- Failures are excluded from the matrix and counted separately by answerability.
- Precision is TP ÷ (TP+FP) and recall is TP ÷ (TP+FN). Each is `None` when its denominator
  is 0.

## 4. Citation integrity vs semantic correctness (kept separate)

- **Citation integrity recheck** (`recheck_citation_integrity`, deterministic):
  - every quote, after NFC and whitespace normalisation, must occur in the admitted evidence
    text with its label
  - every citation must point at the answer's own index generation
  - This is structural only. It does not show that the quote supports the claim.
- **Cited occurrences in annotated sections:** the share of cited chunks whose
  `(source, section)` is annotated.
- **Semantic citation correctness** (judge): the share of claims whose own quotes the judge
  marked `supported`. `partially_supported` counts as 0.
- **Response relevant** (judge): the judge's relevance is `relevant`. Calibration agreement was
  only 5/8, so this is a weak signal.
- **Reference number recall** (auxiliary, lexical): the share of numbers in the reference answer
  that also appear in the answer claims. It ignores meaning, units and derived values, so it is
  not a correctness score.

## 5. RAGAS 0.4.4 (library implementations, local LLM)

These values come from the RAGAS metric classes themselves, not from custom approximations:
- `Faithfulness`: answered cases.
- `AnswerRelevancy`: answered cases; uses `nomic-embed-text`.
- `ContextPrecisionWithReference` and `ContextRecall`: answerable cases, over the final
  retrieved contexts and the reference answer.

How they are run:
- The LLM is qwen2.5:7b through native `/api/chat` with `num_ctx` 8192.
- They are estimates by the generator model, not ground truth.
- Calibration agreement: faithfulness 7/8 in band, answer relevancy 3/8 in band.
- They are reported as mean, median and p95 with missing counts. A RAGAS failure counts as
  missing.
- Faithfulness and answer relevancy are **conditional on answering**: their denominator is
  the number of answered requests in that mode. Read them beside the outcome counts
  (validation failures, false abstentions, incorrect answers). A higher faithfulness value can
  come from a mode that answered fewer cases.

### 5.1 Evaluation states (M8-17)

Each evaluator result per case has one state:

| State | Meaning | In the denominator? |
| --- | --- | --- |
| `not_applicable` | the metric does not apply (for example, faithfulness for an abstention) | no |
| `scored` | a valid verdict or finite score exists | yes |
| `evaluator_failed` | the evaluator ran and failed (invalid output, non-finite value, error) | yes, as missing |
| `missing` | the metric applies but no record exists | yes, as missing |
| `no_result` | rewrite judge only: the request produced no pipeline result | yes (planned) |
| `empty_retrieval` | RAGAS context metrics only: answerable case, empty final context | reported separately |

**Empty retrieval for an answerable case.** RAGAS cannot score an empty context list, so no
context-precision or context-recall sample is exported. The case is counted under
`empty_retrieval` and under the deterministic `not_retrieved` count, and it scores 0 on
deterministic hit rate and recall, so it is never silently dropped. No development run had an
empty final context.

Missing usage metadata (judge or RAGAS token counts) is reported as missing, never as zero.

## 6. Conversational rewriting

`rewrite-judge-v1` grades the final standalone question of the conversational cases:
- `resolved`, `partially_resolved` or `unresolved`
- whether intent is preserved
- whether an unrelated constraint was added
- whether the perspective changed

The four criteria are reported **separately**, each over the planned conversational cases
(M8-15):
- *resolved*: `resolution == resolved`;
- *intent preserved*;
- *no added unrelated constraint*;
- *no perspective change*;
- *full success*: resolved **and** intent preserved **and** no added constraint **and** no
  perspective change.

Each value shows the numerator, the planned count, the scored count and the missing count.
Missing covers judge failures, missing records, requests with no result (`no_result`) and
planned cases that were not executed. *Conversational rewrite resolved* (the share judged
`resolved` among judged cases) is kept for comparison with the earlier reports.

Known judge leniency (development data, observed by the agent when reading the stored
rewrites; not an independent human review): NC-Q040 asks "Are **my** parents included…" and
the rewrite says "Are **your** parents included…" in all six runs (original and selected, three
modes). The judge marked `perspective_changed = false` every time. Rewrite full success
(3/3 per mode) is therefore an upper bound. The rewrite prompt was not changed.

## 7. Latency and tokens

- **Latency:** actual timings per request, in seconds.
  - Stages: `pipeline_total`, `generation` (all attempts), `retrieval`, `retrieval_rerank`,
    `rewrite`, `context`, `validation`.
  - A stage that did not run is absent (not applicable). A stage that ran without reporting a
    time counts as missing.
- **Tokens:** Ollama `prompt_eval_count` and `eval_count` for answering (summed over attempts)
  and rewriting. A call that ran without reporting usage is missing, never 0.
- **Distribution:** mean, median and nearest-rank p95 (`ceil(0.95·n)`-th sorted value). With
  n ≤ 33 per mode, p95 is the largest or second-largest observation: descriptive, not an SLA.
- **Separate usage:** evaluator usage (judge and RAGAS calls and tokens) is reported apart from
  assistant usage.

Hand-calculated tests: `test_rate_mean_and_percentiles_hand_calculated`,
`test_missing_token_metadata_is_missing_not_zero`,
`test_aggregation_denominators_and_missing_judge_scores`,
`test_abstention_confusion_matrix_and_zero_denominators`, `test_outcome_classification`,
`test_partial_answer_scores_half_and_unjudged_is_missing`,
`test_citation_integrity_is_structural_not_semantic`.
