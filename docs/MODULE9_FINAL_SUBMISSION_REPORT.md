# Module 9 final submission report

9 December 2026. Module 8 Phase B was approved for progression. Module 9 preparation and
verification are complete for owner review, subject to the pending delivery actions below.
No benchmark optimization, protected inference/judging/RAGAS rerun, frozen-code change, model
replacement, historical index rebuild or retained-collection deletion occurred.

## Assessment compliance

[ASSESSMENT_COMPLIANCE.md](ASSESSMENT_COMPLIANCE.md) maps every Project 2/common submission
requirement to components, source paths, actual evidence, satisfied/partial/pending status and
limitations. Core features are implemented/demonstrated. Memory/citation semantic reliability
remain partial; required GitHub delivery and an owner video/live demonstration remain pending.
The original assessment PDF was read; permission to redistribute it was not established.

## Reproducibility and actual verification

- Separate clean Python 3.11.9 environments: `tmp/module9/env-main` and `env-eval`; original
  `.venv`/`.venv-eval` preserved. D had about 183.1 GiB free before installation; temporary files
  used D because C had about 2.38 GiB free.
- Both unchanged pinned manifests installed successfully. CPU PyTorch came from the official
  CPU index: runtime `2.15.0+cpu`, CUDA build `None`. Both pip checks clean; application imports passed.
- Fresh RAGAS 0.4.4 imported and scored all four synthetic metrics successfully, with no failures.
- Fresh original offline regression: **493 passed**, 11 deselected (33.64 s).
- Final fresh offline regression: **496 passed**, 11 deselected (33.69 s), including three new
  tests for smoke path isolation, refusal to overwrite and refusal of out-of-bound paths.
- Final fresh real-model regression: **11 passed**, 496 deselected (33.44 s); development/synthetic checks only.
- Isolated smoke: copied twelve public documents, planned 72 chunks, embedded 72 texts in three
  requests, published a new isolated generation, then verified unchanged status/zero new requests.
  All three retrieval modes worked, password/MFA answered with a citation, unsupported salary
  abstained, earned-leave/carry-forward conversation rewrote and answered.
- Development-only smoke (NC-Q001/NC-Q040): six case-mode executions, nine pipeline requests,
  three warm-ups; all four phases complete and **24/24 RAGAS scores**, no evaluator failures.

Exact commands, logs and limits: [REPRODUCIBILITY.md](REPRODUCIBILITY.md). These smoke results do
not replace historical evaluation and are not guaranteed deterministic. The owner-only corpus
authoring integrity module requires private inputs; the documented public test command excludes
`tests/test_dataset.py`. Public-checkout results and audit counts are appended below after checks.

## Frozen benchmark preserved

Assistant source SHA-256:
`c2d3bc90822535375807ead307b06bdddef0e76a9d74bcfe1ca7bde173426994`.

Approved freeze fingerprint:
`404d94002b05b4e43fc08c0385aca7b1cd67aaa99b45607bd343f8f950a02c52`.

Approved manifest SHA-256:
`4f0a296baad62ec815fcc8c7285eccc9b5d7c546c24dc28d28ef1aebdaf60d6e`.

All 169 anchored source/config/dependency/corpus/dataset/historical-artifact hashes remain
unchanged; existing environment inventories unchanged; live original runtime comparison zero
differences. Historical active generation remains `20261208t120827166847-b2b2129e`, 12 documents,
72 occurrences. New smoke generation is `20261209t115721880502-6290c562` in ignored separate paths.
The protected ledger and raw results retain their original hashes; no protected execution or
scoring was repeated. The existing workflow metadata-read caveat remains documented and unfixed.

Actual final results remain [FINAL_EVALUATION_SUMMARY.md](evaluation/FINAL_EVALUATION_SUMMARY.md),
with all three exposure views and explicit denominators. They are model-based estimates, not
independent human correctness labels; citation integrity does not establish entailment. No
advanced-retrieval superiority or production-readiness claim is made.

## Documentation and demonstration

- Professional [README](../README.md), compliance, reproducibility and
  [sample inputs/outputs](SAMPLE_INPUTS_OUTPUTS.md) with eight actual development examples/failures.
- [DEMO_SCRIPT.md](DEMO_SCRIPT.md): 6:30 sequence, exact commands, recording checklist and fallback
  labeling. **No real video exists**. Required owner video or assessed live demo remains pending.
- Fresh UI QA: eleven screenshots/ten safe public scenarios. Separate-session and reset checks
  passed; only local app host requested. Five selected screenshots retained in
  `docs/artifacts/module9_screenshots`; full raw QA remains ignored.
- Browser/Windows tools failed kernel initialization. Existing headless Chrome DevTools helper
  succeeded after the authorized launch retry with a new throwaway profile. Representative answer
  and diagnostics screenshots were visually inspected; screenshots show the isolated generation.
- Learning: [PROJECT_CODE_READING_GUIDE.md](learning/PROJECT_CODE_READING_GUIDE.md) preserved as the
  foundation; [FINAL_VIVA_MASTER_GUIDE.md](learning/FINAL_VIVA_MASTER_GUIDE.md) adds Python/architecture,
  mathematical examples and **60 short viva answers**; [Module 9 walkthrough](learning/MODULE_9_WALKTHROUGH.md).

## Safe inventory, security and owner actions

The explicit [PUBLIC_FILES.txt](PUBLIC_FILES.txt) list and
[PUBLIC_STAGING_INVENTORY.md](PUBLIC_STAGING_INVENTORY.md) recommend complete source and curated
public artifacts without staging. The existing whole-candidate leakage audit found only the
previously documented weak, non-exact NC-Q035 overlap in historical `docs/MODULE7_REPORT.md`;
that report is excluded from the public recommendation and remains unchanged locally.

Credentials, environments, weights, indexes, raw outputs, temporary files, combined/protected
records, private definitions/backups, transcripts, generated code contexts and both assessment
PDF copies are excluded. All learning history remains locally available. Pattern and shingle
audits cannot detect every secret/paraphrase; owner review remains required.

Outstanding actions:

1. Owner reviews partial/pending compliance items and limitations, rehearses and explains the
   AI-assisted implementation independently.
2. Record the required video or arrange/perform the live assessment demonstration.
3. Review/approve the public inventory and assessment PDF redistribution decision.
4. Separately authorize staging, commit, repository/remote creation and push, then provide URL.
5. Submit through the evaluator's required channel; no eligibility/completion decision is inferred.

No staging, commit, push, publication, deployment, large ZIP or automatic cleanup occurred.
Stop after Module 9 and await the owner's final approval.

## Completed public-export and security checks

An ignored public-only copy was constructed from the exact allowlist, without a Git directory,
protected records, combined dataset or private authoring definitions. The documented command
`python -m pytest -q --ignore=tests/test_dataset.py` passed **459 tests**, 11 deselected, in
**33.85 s**, using the fresh application interpreter. The 37 excluded tests are the owner-only
corpus-authoring/integrity module; no assertions were weakened. Final documentation-only edits
were subsequently synchronized to the verification copy without changing tested source.

The allowlist contains **187 files**, approximately **2.3 MiB** including five safe screenshots.
The inventory audit scanned 172 text files, passed 12 ignore probes, found **zero protected
leakage matches** and **zero unreviewed credential-pattern findings**, and confirmed zero staged
files. One credential-URL pattern match was reviewed as a synthetic rejected-endpoint test fixture
in `tests/test_evaluation_corrections.py:36`; the source was left unchanged. This is a documented
false positive, not an undisclosed scan failure. Full-tree existing leakage audit retains the
single historical weak Module 7 overlap; that file is outside the public recommendation.

Audit evidence remains locally ignored in `tmp/module9/{public_security.json,leakage_initial.json}`.
Counts can change only with explicitly reviewed inventory edits; file sizes are descriptive,
not a reproducible archive hash. All learning materials and historical reports remain locally
available, even when excluded from the public package.

Final delivery check: all **39 local Markdown links** in the recommended public documentation
resolve inside the exported copy; the master guide contains exactly **60 numbered viva questions**.
Inventory source breakdown: 70 application source files, 34 Python scripts and 32 test/helper
files. Both assessment PDF copies were verified byte-identical; neither is in the public list.
