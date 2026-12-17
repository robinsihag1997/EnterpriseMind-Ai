# Final evaluation summary — Module 8 Phase B

Completed on 9 December 2026. One protected assistant execution, three stored-data result views; no post-result optimization.

## Primary: all 20 cases per mode

Contamination risk: NC-Q003, NC-Q039 and NC-Q046 were confirmed exposed; NC-Q035 has possible exposure with weak evidence. AI-assisted original authorship means prior knowledge of all 20 records cannot be excluded. Neither secondary subset is a proven untouched or independently authored test set. The original dataset bytes and membership were preserved.

| Mode | Success / planned | Success / scored | Requests | False abstention / answerable | Repair / generated final cases |
| --- | --- | --- | --- | --- | --- |
| baseline | 12/20 (0.600), missing 0 | 0.600 | 22 | 5/18 (0.278), missing 0 | 0/20 (0.000), missing 0 |
| hybrid | 11/20 (0.550), missing 0 | 0.550 | 22 | 6/18 (0.333), missing 0 | 0/20 (0.000), missing 0 |
| reranked | 12/20 (0.600), missing 0 | 0.600 | 22 | 5/18 (0.278), missing 0 | 0/20 (0.000), missing 0 |

| Outcome (cases) | baseline | hybrid | reranked |
| --- | --- | --- | --- |
| correct_complete | 10 | 9 | 10 |
| partially_correct | 3 | 3 | 3 |
| incorrect | 0 | 0 | 0 |
| correct_abstention | 2 | 2 | 2 |
| false_abstention | 5 | 6 | 5 |
| unsupported_answer | 0 | 0 | 0 |
| validation_failure | 0 | 0 | 0 |
| operational_failure | 0 | 0 | 0 |
| rewrite_failure | 0 | 0 | 0 |
| clarification_requested | 0 | 0 | 0 |
| input_rejected | 0 | 0 | 0 |
| unjudged | 0 | 0 | 0 |
| not_executed_cases | 0 | 0 | 0 |
| missing_evaluations | 0 | 0 | 0 |

| Deterministic retrieval / coverage | baseline | hybrid | reranked |
| --- | --- | --- | --- |
| final hit_rate@5 | 0.944, n=18, missing=0 | 0.944, n=18, missing=0 | 0.944, n=18, missing=0 |
| final mrr@5 | 0.847, n=18, missing=0 | 0.796, n=18, missing=0 | 0.796, n=18, missing=0 |
| final precision@5 | 0.222, n=18, missing=0 | 0.222, n=18, missing=0 | 0.211, n=18, missing=0 |
| final recall@5 | 0.917, n=18, missing=0 | 0.917, n=18, missing=0 | 0.898, n=18, missing=0 |
| semantic recall@10 | 0.972, n=18, missing=0 | 0.972, n=18, missing=0 | 0.972, n=18, missing=0 |
| keyword recall@10 | not run | 0.944, n=18, missing=0 | 0.944, n=18, missing=0 |
| fused recall@10 | not run | 0.972, n=18, missing=0 | 0.972, n=18, missing=0 |
| final_coverage | 0.917, n=18, missing=0 | 0.917, n=18, missing=0 | 0.898, n=18, missing=0 |
| admitted_coverage | 0.898, n=18, missing=0 | 0.898, n=18, missing=0 | 0.898, n=18, missing=0 |
| cited_coverage | 0.648, n=18, missing=0 | 0.593, n=18, missing=0 | 0.593, n=18, missing=0 |
| multi_source_coverage | 0.750, n=2, missing=0 | 0.750, n=2, missing=0 | 0.750, n=2, missing=0 |

Means average applicable case-level section metrics; n is applicable scored cases. Unanswerable retrieval is N/A. Cited coverage uses all applicable answerable cases: an empty cited-unit set contributes zero, including an abstention. It is separate from citation integrity conditional on answering.

| Answer / citation signal | baseline | hybrid | reranked |
| --- | --- | --- | --- |
| citation_integrity | 13/13 (1.000), missing 0 | 12/12 (1.000), missing 0 | 13/13 (1.000), missing 0 |
| answered_correct_complete | 10/13 (0.769), missing 0 | 9/12 (0.750), missing 0 | 10/13 (0.769), missing 0 |
| answered_at_least_partial | 13/13 (1.000), missing 0 | 12/12 (1.000), missing 0 | 13/13 (1.000), missing 0 |
| semantic citation correctness (mean per answered case) | 0.962, n=13, missing=0 | 0.910, n=12, missing=0 | 0.936, n=13, missing=0 |

| Mode | RAGAS metric | Mean | Eligible | Scored | Missing scores | Evaluator failures | N/A | Empty retrieval |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| baseline | faithfulness | 1.000 | 13 | 13 | 0 | 0 | 7 | 0 |
| baseline | answer_relevancy | 0.802 | 13 | 13 | 0 | 0 | 7 | 0 |
| baseline | context_precision_with_reference | 0.755 | 18 | 18 | 0 | 0 | 2 | 0 |
| baseline | context_recall | 0.870 | 18 | 18 | 0 | 0 | 2 | 0 |
| hybrid | faithfulness | 0.972 | 12 | 12 | 0 | 0 | 8 | 0 |
| hybrid | answer_relevancy | 0.797 | 12 | 12 | 0 | 0 | 8 | 0 |
| hybrid | context_precision_with_reference | 0.755 | 18 | 18 | 0 | 0 | 2 | 0 |
| hybrid | context_recall | 0.972 | 18 | 18 | 0 | 0 | 2 | 0 |
| reranked | faithfulness | 0.974 | 13 | 13 | 0 | 0 | 7 | 0 |
| reranked | answer_relevancy | 0.802 | 13 | 13 | 0 | 0 | 7 | 0 |
| reranked | context_precision_with_reference | 0.710 | 18 | 18 | 0 | 0 | 2 | 0 |
| reranked | context_recall | 0.856 | 18 | 18 | 0 | 0 | 2 | 0 |

Faithfulness and answer relevancy are **conditional on answered final requests**. Context metrics use answerable cases with retrieved contexts and reference answers. Evaluator failures are included in missing scores, never imputed as zero.

| Conversation criterion | baseline | hybrid | reranked |
| --- | --- | --- | --- |
| resolved | 0/2 (0.000), missing 0 | 0/2 (0.000), missing 0 | 0/2 (0.000), missing 0 |
| intent_preserved | 2/2 (1.000), missing 0 | 2/2 (1.000), missing 0 | 2/2 (1.000), missing 0 |
| no_added_constraint | 2/2 (1.000), missing 0 | 2/2 (1.000), missing 0 | 2/2 (1.000), missing 0 |
| no_perspective_change | 2/2 (1.000), missing 0 | 2/2 (1.000), missing 0 | 2/2 (1.000), missing 0 |
| full_success | 0/2 (0.000), missing 0 | 0/2 (0.000), missing 0 | 0/2 (0.000), missing 0 |
| end_to_end_success | 0/2 (0.000), missing 0 | 0/2 (0.000), missing 0 | 0/2 (0.000), missing 0 |

Rewrite criteria are local-judge estimates over planned conversational cases. Known development judge leniency limits their reliability; full success is not independently verified.

## Secondary strict: 16 cases, excluding NC-Q003/Q039/Q046/Q035

Contamination risk: NC-Q003, NC-Q039 and NC-Q046 were confirmed exposed; NC-Q035 has possible exposure with weak evidence. AI-assisted original authorship means prior knowledge of all 20 records cannot be excluded. Neither secondary subset is a proven untouched or independently authored test set. The original dataset bytes and membership were preserved.

| Mode | Success / planned | Success / scored | Requests | False abstention / answerable | Repair / generated final cases |
| --- | --- | --- | --- | --- | --- |
| baseline | 10/16 (0.625), missing 0 | 0.625 | 17 | 4/14 (0.286), missing 0 | 0/16 (0.000), missing 0 |
| hybrid | 9/16 (0.562), missing 0 | 0.562 | 17 | 5/14 (0.357), missing 0 | 0/16 (0.000), missing 0 |
| reranked | 10/16 (0.625), missing 0 | 0.625 | 17 | 4/14 (0.286), missing 0 | 0/16 (0.000), missing 0 |

| Outcome (cases) | baseline | hybrid | reranked |
| --- | --- | --- | --- |
| correct_complete | 8 | 7 | 8 |
| partially_correct | 2 | 2 | 2 |
| incorrect | 0 | 0 | 0 |
| correct_abstention | 2 | 2 | 2 |
| false_abstention | 4 | 5 | 4 |
| unsupported_answer | 0 | 0 | 0 |
| validation_failure | 0 | 0 | 0 |
| operational_failure | 0 | 0 | 0 |
| rewrite_failure | 0 | 0 | 0 |
| clarification_requested | 0 | 0 | 0 |
| input_rejected | 0 | 0 | 0 |
| unjudged | 0 | 0 | 0 |
| not_executed_cases | 0 | 0 | 0 |
| missing_evaluations | 0 | 0 | 0 |

| Deterministic retrieval / coverage | baseline | hybrid | reranked |
| --- | --- | --- | --- |
| final hit_rate@5 | 0.929, n=14, missing=0 | 0.929, n=14, missing=0 | 1.000, n=14, missing=0 |
| final mrr@5 | 0.857, n=14, missing=0 | 0.774, n=14, missing=0 | 0.810, n=14, missing=0 |
| final precision@5 | 0.229, n=14, missing=0 | 0.229, n=14, missing=0 | 0.229, n=14, missing=0 |
| final recall@5 | 0.929, n=14, missing=0 | 0.929, n=14, missing=0 | 0.976, n=14, missing=0 |
| semantic recall@10 | 1.000, n=14, missing=0 | 1.000, n=14, missing=0 | 1.000, n=14, missing=0 |
| keyword recall@10 | not run | 0.929, n=14, missing=0 | 0.929, n=14, missing=0 |
| fused recall@10 | not run | 1.000, n=14, missing=0 | 1.000, n=14, missing=0 |
| final_coverage | 0.929, n=14, missing=0 | 0.929, n=14, missing=0 | 0.976, n=14, missing=0 |
| admitted_coverage | 0.905, n=14, missing=0 | 0.905, n=14, missing=0 | 0.976, n=14, missing=0 |
| cited_coverage | 0.655, n=14, missing=0 | 0.583, n=14, missing=0 | 0.655, n=14, missing=0 |
| multi_source_coverage | 1.000, n=1, missing=0 | 1.000, n=1, missing=0 | 1.000, n=1, missing=0 |

Means average applicable case-level section metrics; n is applicable scored cases. Unanswerable retrieval is N/A. Cited coverage uses all applicable answerable cases: an empty cited-unit set contributes zero, including an abstention. It is separate from citation integrity conditional on answering.

| Answer / citation signal | baseline | hybrid | reranked |
| --- | --- | --- | --- |
| citation_integrity | 10/10 (1.000), missing 0 | 9/9 (1.000), missing 0 | 10/10 (1.000), missing 0 |
| answered_correct_complete | 8/10 (0.800), missing 0 | 7/9 (0.778), missing 0 | 8/10 (0.800), missing 0 |
| answered_at_least_partial | 10/10 (1.000), missing 0 | 9/9 (1.000), missing 0 | 10/10 (1.000), missing 0 |
| semantic citation correctness (mean per answered case) | 1.000, n=10, missing=0 | 0.935, n=9, missing=0 | 0.967, n=10, missing=0 |

| Mode | RAGAS metric | Mean | Eligible | Scored | Missing scores | Evaluator failures | N/A | Empty retrieval |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| baseline | faithfulness | 1.000 | 10 | 10 | 0 | 0 | 6 | 0 |
| baseline | answer_relevancy | 0.839 | 10 | 10 | 0 | 0 | 6 | 0 |
| baseline | context_precision_with_reference | 0.738 | 14 | 14 | 0 | 0 | 2 | 0 |
| baseline | context_recall | 0.929 | 14 | 14 | 0 | 0 | 2 | 0 |
| hybrid | faithfulness | 0.963 | 9 | 9 | 0 | 0 | 7 | 0 |
| hybrid | answer_relevancy | 0.836 | 9 | 9 | 0 | 0 | 7 | 0 |
| hybrid | context_precision_with_reference | 0.732 | 14 | 14 | 0 | 0 | 2 | 0 |
| hybrid | context_recall | 0.964 | 14 | 14 | 0 | 0 | 2 | 0 |
| reranked | faithfulness | 0.967 | 10 | 10 | 0 | 0 | 6 | 0 |
| reranked | answer_relevancy | 0.838 | 10 | 10 | 0 | 0 | 6 | 0 |
| reranked | context_precision_with_reference | 0.699 | 14 | 14 | 0 | 0 | 2 | 0 |
| reranked | context_recall | 0.958 | 14 | 14 | 0 | 0 | 2 | 0 |

Faithfulness and answer relevancy are **conditional on answered final requests**. Context metrics use answerable cases with retrieved contexts and reference answers. Evaluator failures are included in missing scores, never imputed as zero.

| Conversation criterion | baseline | hybrid | reranked |
| --- | --- | --- | --- |
| resolved | 0/1 (0.000), missing 0 | 0/1 (0.000), missing 0 | 0/1 (0.000), missing 0 |
| intent_preserved | 1/1 (1.000), missing 0 | 1/1 (1.000), missing 0 | 1/1 (1.000), missing 0 |
| no_added_constraint | 1/1 (1.000), missing 0 | 1/1 (1.000), missing 0 | 1/1 (1.000), missing 0 |
| no_perspective_change | 1/1 (1.000), missing 0 | 1/1 (1.000), missing 0 | 1/1 (1.000), missing 0 |
| full_success | 0/1 (0.000), missing 0 | 0/1 (0.000), missing 0 | 0/1 (0.000), missing 0 |
| end_to_end_success | 0/1 (0.000), missing 0 | 0/1 (0.000), missing 0 | 0/1 (0.000), missing 0 |

Rewrite criteria are local-judge estimates over planned conversational cases. Known development judge leniency limits their reliability; full success is not independently verified.

## Secondary confirmed-exposure exclusion: 17 cases, excluding NC-Q003/Q039/Q046

Contamination risk: NC-Q003, NC-Q039 and NC-Q046 were confirmed exposed; NC-Q035 has possible exposure with weak evidence. AI-assisted original authorship means prior knowledge of all 20 records cannot be excluded. Neither secondary subset is a proven untouched or independently authored test set. The original dataset bytes and membership were preserved.

| Mode | Success / planned | Success / scored | Requests | False abstention / answerable | Repair / generated final cases |
| --- | --- | --- | --- | --- | --- |
| baseline | 11/17 (0.647), missing 0 | 0.647 | 18 | 4/15 (0.267), missing 0 | 0/17 (0.000), missing 0 |
| hybrid | 10/17 (0.588), missing 0 | 0.588 | 18 | 5/15 (0.333), missing 0 | 0/17 (0.000), missing 0 |
| reranked | 11/17 (0.647), missing 0 | 0.647 | 18 | 4/15 (0.267), missing 0 | 0/17 (0.000), missing 0 |

| Outcome (cases) | baseline | hybrid | reranked |
| --- | --- | --- | --- |
| correct_complete | 9 | 8 | 9 |
| partially_correct | 2 | 2 | 2 |
| incorrect | 0 | 0 | 0 |
| correct_abstention | 2 | 2 | 2 |
| false_abstention | 4 | 5 | 4 |
| unsupported_answer | 0 | 0 | 0 |
| validation_failure | 0 | 0 | 0 |
| operational_failure | 0 | 0 | 0 |
| rewrite_failure | 0 | 0 | 0 |
| clarification_requested | 0 | 0 | 0 |
| input_rejected | 0 | 0 | 0 |
| unjudged | 0 | 0 | 0 |
| not_executed_cases | 0 | 0 | 0 |
| missing_evaluations | 0 | 0 | 0 |

| Deterministic retrieval / coverage | baseline | hybrid | reranked |
| --- | --- | --- | --- |
| final hit_rate@5 | 0.933, n=15, missing=0 | 0.933, n=15, missing=0 | 1.000, n=15, missing=0 |
| final mrr@5 | 0.867, n=15, missing=0 | 0.789, n=15, missing=0 | 0.822, n=15, missing=0 |
| final precision@5 | 0.227, n=15, missing=0 | 0.227, n=15, missing=0 | 0.227, n=15, missing=0 |
| final recall@5 | 0.900, n=15, missing=0 | 0.900, n=15, missing=0 | 0.944, n=15, missing=0 |
| semantic recall@10 | 0.967, n=15, missing=0 | 0.967, n=15, missing=0 | 0.967, n=15, missing=0 |
| keyword recall@10 | not run | 0.933, n=15, missing=0 | 0.933, n=15, missing=0 |
| fused recall@10 | not run | 0.967, n=15, missing=0 | 0.967, n=15, missing=0 |
| final_coverage | 0.900, n=15, missing=0 | 0.900, n=15, missing=0 | 0.944, n=15, missing=0 |
| admitted_coverage | 0.878, n=15, missing=0 | 0.878, n=15, missing=0 | 0.944, n=15, missing=0 |
| cited_coverage | 0.644, n=15, missing=0 | 0.578, n=15, missing=0 | 0.644, n=15, missing=0 |
| multi_source_coverage | 0.750, n=2, missing=0 | 0.750, n=2, missing=0 | 0.750, n=2, missing=0 |

Means average applicable case-level section metrics; n is applicable scored cases. Unanswerable retrieval is N/A. Cited coverage uses all applicable answerable cases: an empty cited-unit set contributes zero, including an abstention. It is separate from citation integrity conditional on answering.

| Answer / citation signal | baseline | hybrid | reranked |
| --- | --- | --- | --- |
| citation_integrity | 11/11 (1.000), missing 0 | 10/10 (1.000), missing 0 | 11/11 (1.000), missing 0 |
| answered_correct_complete | 9/11 (0.818), missing 0 | 8/10 (0.800), missing 0 | 9/11 (0.818), missing 0 |
| answered_at_least_partial | 11/11 (1.000), missing 0 | 10/10 (1.000), missing 0 | 11/11 (1.000), missing 0 |
| semantic citation correctness (mean per answered case) | 1.000, n=11, missing=0 | 0.942, n=10, missing=0 | 0.970, n=11, missing=0 |

| Mode | RAGAS metric | Mean | Eligible | Scored | Missing scores | Evaluator failures | N/A | Empty retrieval |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| baseline | faithfulness | 1.000 | 11 | 11 | 0 | 0 | 6 | 0 |
| baseline | answer_relevancy | 0.827 | 11 | 11 | 0 | 0 | 6 | 0 |
| baseline | context_precision_with_reference | 0.756 | 15 | 15 | 0 | 0 | 2 | 0 |
| baseline | context_recall | 0.911 | 15 | 15 | 0 | 0 | 2 | 0 |
| hybrid | faithfulness | 0.967 | 10 | 10 | 0 | 0 | 7 | 0 |
| hybrid | answer_relevancy | 0.824 | 10 | 10 | 0 | 0 | 7 | 0 |
| hybrid | context_precision_with_reference | 0.739 | 15 | 15 | 0 | 0 | 2 | 0 |
| hybrid | context_recall | 0.967 | 15 | 15 | 0 | 0 | 2 | 0 |
| reranked | faithfulness | 0.970 | 11 | 11 | 0 | 0 | 6 | 0 |
| reranked | answer_relevancy | 0.826 | 11 | 11 | 0 | 0 | 6 | 0 |
| reranked | context_precision_with_reference | 0.719 | 15 | 15 | 0 | 0 | 2 | 0 |
| reranked | context_recall | 0.961 | 15 | 15 | 0 | 0 | 2 | 0 |

Faithfulness and answer relevancy are **conditional on answered final requests**. Context metrics use answerable cases with retrieved contexts and reference answers. Evaluator failures are included in missing scores, never imputed as zero.

| Conversation criterion | baseline | hybrid | reranked |
| --- | --- | --- | --- |
| resolved | 0/1 (0.000), missing 0 | 0/1 (0.000), missing 0 | 0/1 (0.000), missing 0 |
| intent_preserved | 1/1 (1.000), missing 0 | 1/1 (1.000), missing 0 | 1/1 (1.000), missing 0 |
| no_added_constraint | 1/1 (1.000), missing 0 | 1/1 (1.000), missing 0 | 1/1 (1.000), missing 0 |
| no_perspective_change | 1/1 (1.000), missing 0 | 1/1 (1.000), missing 0 | 1/1 (1.000), missing 0 |
| full_success | 0/1 (0.000), missing 0 | 0/1 (0.000), missing 0 | 0/1 (0.000), missing 0 |
| end_to_end_success | 0/1 (0.000), missing 0 | 0/1 (0.000), missing 0 | 0/1 (0.000), missing 0 |

Rewrite criteria are local-judge estimates over planned conversational cases. Known development judge leniency limits their reliability; full success is not independently verified.

## Method and audit files

Exact denominators/distributions/states are in [FINAL_AGGREGATES.json](FINAL_AGGREGATES.json). Subset method (historical record of the 9 December run; the postprocessor script is private and not a runnable public command in this repository): gated `scripts/summarize_final_evaluation.py` calls frozen `score_run` on stored files, filters only predetermined IDs, and calls the same `aggregate_mode` with the remaining planned cases. It asserts the primary aggregate matches the workflow aggregate and each mode has exactly 20/16/17 cases. Postprocessor source SHA-256: `23efefce53263d82113e4f393a6388150473ebda0860963efdf3901d5ce95d89`. No model scoring or inference is repeated.
