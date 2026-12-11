# Final evaluation limitations

- Twelve fictional enterprise documents and 20 protected cases do not establish real-world generalization. One primary case changes a mode's rate by five percentage points; subset rates move by roughly six points. No statistical superiority claim is justified.
- Three confirmed exposures, one possible weak exposure and AI-assisted dataset authorship limit test independence. Neither exclusion subset is proven untouched. Keep all three predetermined views together.
- Historical protected byte identity was first anchored on December 9, 2026. Current hash equality cannot establish earlier secrecy or authenticity.
- The generator, rubric judge and RAGAS LLM use the same qwen2.5:7b model. Self-evaluation bias and known judge leniency remain. Prior calibration used only eight fixtures: relevance agreement 5/8 and answer-relevancy band agreement 3/8; correctness agreement 8/8 does not establish general accuracy.
- Citation integrity establishes matching quotes and provenance, not claim entailment, completeness or correctness. Semantic citation correctness is also a model estimate.
- Section-level retrieval annotations are not exhaustive relevance judgments. Low Precision@5 can include useful unannotated text. High recall does not guarantee that all answer conditions fit the prompt or are used correctly.
- Faithfulness and answer relevancy are conditional on answered requests. Abstentions and validation failures change their denominator; always compare end-to-end success and outcome counts.
- Temperature zero does not guarantee repeatable inference. The final run was preserved; no result-driven repeat or tuning occurred.
- Latencies and nearest-rank p95 are descriptive for this machine and this small sequential run, not throughput or service-level guarantees. Point resource/residency snapshots are not continuous peaks. Warm-up requests are separate from benchmark requests.
- The application serializes shared model requests; concurrent sessions queue. Memory is process-local. Production authentication, deployment and scaling are not demonstrated.
- The historical ChromaDB reader failure root cause remains unresolved. Failed staging and old generations remain retained under D22; reader-safe cleanup remains deferred.
- Native DOCX visual QA remains a non-blocking limitation. Fresh dependency installation remains Module 9 work. Clean pip checks validate these installed environments, not a fresh installation.
- Orchestration caveat: `workflow._execution_complete` checks an existing run manifest's phase metadata before the phase-specific gate when `--phase all` reuses a run. Explicit scoring phases gate before stored reads. This final run had no existing protected directory; no protected records were read by that preliminary check. The frozen code was preserved; a broader gate-before-any-manifest-read claim is not established for that continuation path.

EnterpriseMind AI is an academic local prototype and is not described as production-ready.
