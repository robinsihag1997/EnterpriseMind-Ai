# Module 8 evaluation protocol

Status: Module 8 Phase A (development-only). Written 9 December 2026. The protected
held-out benchmark (Phase B) has **not** been executed and requires architectural approval of
the frozen configuration first.

## 1. Datasets and splits

| Split | File | Cases | Use |
| --- | --- | --- | --- |
| Development | `data/evaluation/development_dataset.json` | 30 (27 answerable, 3 unanswerable) | Benchmarking, failure analysis, optimization |
| Held-out (test) | `data/evaluation/held_out/test_dataset.json` | per `split_manifest.json` | Phase B final evaluation only, behind the gate |

Development categories: direct 9, semantic 6, exact_identifier 3, multi_document 3,
conversational 3, unanswerable 3, adversarial 3.

Rules:

- Optimization, failure analysis and selection use only the development split.
- Questions and reference answers are never regenerated, edited or moved between splits.
- Reference answers, expected evidence, relevance annotations and expected rewrites are
  evaluator inputs only; they never enter the assistant's answering or rewriting prompts.
- Conversational cases replay only the *user* turns of `conversation_history` through
  `ConversationPipeline.ask`. Prior assistant turns are the assistant's own live answers; an
  ideal reference answer is never injected as simulated assistant history.
- `.gitignore` protects `data/evaluation/held_out/`, `data/evaluation/test_dataset.json`,
  raw evaluation outputs and per-case held-out records.

## 2. Held-out execution gate (freeze v2; review corrections M8-11 to M8-13)

Every held-out phase (execute, judge, ragas, report) calls `check_held_out_gate`
(`src/enterprisemind/evaluation/freeze.py`) **before** it opens the protected dataset, the run
manifest or any stored protected output. In order, the gate refuses unless:

1. `--freeze-manifest` exists; its bytes are read **once**, and the same bytes are hashed and
   parsed;
2. `--confirm-held-out` equals the SHA-256 of those bytes;
3. the manifest matches the freeze-v2 schema;
4. `status` is `approved`, `approved_by` is non-empty, and `approved_at` is an ISO 8601 time
   with a time zone that is not in the future;
5. the recorded `freeze_fingerprint` equals the SHA-256 of the canonical `frozen` fields
   (otherwise "tampered");
6. the live runtime equals the frozen runtime: all three sections (assistant, evaluator, data)
   before execution, and the evaluator section for scoring phases;
7. the selected development run manifest still has its recorded SHA-256;
8. the split manifest SHA-256, the held-out case count and the case-ID digest match the frozen
   protected identity.

After the gate accepts, the protected file is read once and its bytes are compared with the
frozen `file_sha256` **before** they are parsed. The protected-file digest was first recorded on
2026-12-09; no pre-existing Module 1 hash exists, so this is identity from that date onward,
not historical proof (the deterministic generator reproduces the file byte-identically, which
corroborates it).

A proposed manifest cannot unlock Phase B. The current proposal is
`docs/evaluation/FREEZE_PROPOSAL_v2.json` (now approved after Phase B preflight; exact timestamp and approved-file SHA in the Phase B report). The v1
proposal is kept unchanged as `docs/evaluation/superseded/FREEZE_PROPOSAL_v1_a86e23b2.json`.

### 2.1 Freeze-v2 fingerprint scope

Covered: assistant source digest; evaluation source digest; the entry points
`scripts/evaluate.py` and `scripts/ragas_score.py`; generation, rewrite and both judge prompts;
effective application settings (retrieval, reranker including its pinned revision, embedding,
generation, answering, memory) and evaluation settings; `requirements.txt` and
`requirements-eval.txt` digests; installed-distribution digests and Python versions of `.venv`
and `.venv-eval`; the installed RAGAS version; generation and embedding model identities and
digests; the RAGAS LLM and embedding identities with temperature, context window, output tokens
and metrics; the corpus digest, active index generation and identity; development dataset and
split digests; the selected development manifest digest; and the protected dataset identity
(digests only, never plaintext).

Excluded: tests, documentation and other scripts; the Ollama server binary version (model
digests are covered); operating system, drivers and hardware; timestamps and resource
snapshots. Absolute paths are stored as `repo:<relative path>` or `external:<file name>`, so the
fingerprint describes behaviour rather than a machine.

A fingerprint is an integrity check against accidental or unreviewed change. It does not prove
authenticity: anyone able to edit both the code and the manifest can recompute it.

### 2.2 Protected workflow and phase state

- `scripts/evaluate.py` is a thin CLI over `src/enterprisemind/evaluation/workflow.py`.
- The run manifest records a state for every phase (`execute`, `judge`, `ragas`, `report`). A
  report says `Run status: COMPLETE` only when execute, judge and RAGAS are all complete;
  otherwise it says `INCOMPLETE (...)`.
- Held-out runs need all cases and all three modes; `--cases` and `--capture-raw` are refused.
  The run name is a single safe segment.
- Before the protected dataset is opened, an entry is appended to
  `outputs/evaluation/held_out/execution_ledger.jsonl`. A second execution for the same approved
  freeze is refused, even if scoring later fails.
- Scoring phases resume from stored executions without re-running the assistant. Before
  scoring they check:
  - the execution file against its recorded SHA-256;
  - the exact (case, mode) matrix: no duplicates, no unexpected or missing records;
  - the evaluator section against the one recorded at execution;
  - for held-out runs, that the run was executed under the same approved freeze.
- A truncated final line in `judgements.jsonl` or `ragas_scores.jsonl` (left by an interrupted
  write) is moved to `<file>.partial` and redone. Corrupt lines elsewhere, NaN or Infinity are
  errors. Execution records are never repaired.
- RAGAS identity: `ragas_evaluator.json` records the frozen LLM and embedding identities. On
  resume it must match; `ragas_score.py` verifies both model digests through `/api/tags`
  before scoring.
- Endpoints (generation, embeddings, judge, RAGAS) must pass a parsed-URL loopback check:
  - `http` scheme;
  - host exactly `127.0.0.1`, `localhost` or `::1`;
  - no credentials, an explicit port, and no path, query or fragment.

  Environment proxy variables are removed, and the HTTP clients do not read proxy settings.
  RAGAS telemetry stays disabled.
- Run names under `development` may have at most two safe segments (for example
  `experiments/e1`). Traversal (`..`), absolute paths and backslashes are refused.

## 3. Execution

Entry point: `python -m scripts.evaluate --run-name NAME [--config FILE] [--phase ...]`.

Phases:

- `execute`: runs every case in each mode.
- `judge`: the local rubric judge.
- `ragas`: exports samples, runs `.venv-eval` RAGAS and imports the scores.
- `report`: aggregates the results and writes `report.md`.
- `all`: runs every phase in order.

Every phase except `execute` reads the stored artifacts of the run.

- **Fixed inputs per run.** Both are pinned at run start:
  - the corpus SHA-256 and the active index generation (`20261208t120827166847-b2b2129e`)
  - the generation model digest (qwen2.5:7b `845dbda0…`)
- **Integrity guard.** After every case, `IntegrityGuard.verify` re-snapshots corpus hashes,
  the active generation and the model digest. Any change aborts the run (`RunIntegrityError`).
  Every captured retrieval must report the pinned generation.
- **Order.** Cases run case-major, with the mode order rotated by one per case
  (`execution_order`), so each mode runs first, second and third equally often.
- **Isolation.** Each case and mode uses a fresh conversation session. One shared
  `ApplicationServices` instance is used, as in the UI.
- **Capture (M6-13).** `RequestTrace` records the ranked lists of each retrieval stage, the
  admitted prompt evidence, the generation attempts, timings and token usage. Raw drafts are
  captured only with `--capture-raw`, and only into the evaluation artifact, never the UI.
  `--capture-raw` is refused for the held-out split.
- **Overwrite protection.** `ensure_new_file` refuses an existing `manifest.json` or a
  completed phase output (`RunExistsError`), so a finished run cannot be overwritten.
  `compare_evaluation --output` refuses an existing file.
- **Manifest.** `manifest.json` records the following, and the freeze fingerprint is the
  SHA-256 of the canonical configuration subset:
  - effective settings
  - model identities and digests
  - prompt versions and hashes
  - code fingerprints
  - corpus and index state
  - dataset and split hashes
  - evaluator versions
  - resource snapshot

## 4. Evaluators

- **Deterministic metrics.** Retrieval Hit, MRR, Precision and Recall@K, coverage, citation
  integrity, the abstention matrix, latency and tokens. See `METRIC_DEFINITIONS.md`.
- **Rubric judge.** Local qwen2.5:7b at temperature 0 (`answer-judge-v1`,
  `rewrite-judge-v1`).
  - It is the same model as the generator, so self-evaluation bias is possible.
  - Its outcomes are estimates, not ground truth.
  - It sees the reference answer; the assistant never does.
- **RAGAS 0.4.4.** The library's own metric implementations (faithfulness, answer relevancy,
  context precision with reference, context recall) run in `.venv-eval`. Local Ollama
  adapters use the native `/api/chat` with `num_ctx` 8192, and tracking is disabled. No data
  leaves the machine.
- **Calibration.** `scripts.calibrate_judge` scores 8 hand-written fixture cases
  (`docs/evaluation/judge_calibration_fixture.json`), whose expected labels were authored
  before scoring. Run `calibration-v1` agreement:

  | Check | Agreement |
  | --- | --- |
  | Correctness | 8/8 |
  | Relevance | 5/8 |
  | Claim support | 7/8 |
  | RAGAS faithfulness band | 7/8 |
  | RAGAS answer-relevancy band | 3/8 |

  Relevance labels and RAGAS answer relevancy are therefore treated as weak signals.
  Correctness is the primary judge signal. No independent human review was performed.

## 5. Comparison and selection protocol

1. Run the original configuration first (`development/original`); its artifacts are immutable.
2. Each experiment changes one major variable through a generated config in
   `tmp/module8/configs/` and runs under `development/experiments/<name>`.
3. `python -m scripts.compare_evaluation` refuses runs with different dataset, split, corpus
   or index hashes. It also prints the settings and prompt diff and lists every case whose
   outcome changed.
4. Selection priority:
   1. safety, citation integrity and isolation (no regression allowed)
   2. correctness and completeness
   3. faithfulness
   4. abstention behaviour (false abstentions; no new unsupported answers)
   5. retrieval and intent
   6. latency
5. With 30 cases, one case is 3.3 percentage points, and generation varies from run to run
   even at temperature 0. Differences of one or two cases are reported as observations, not
   established improvements.
6. Experiments skip RAGAS to save time. The original and selected runs include RAGAS.

## 6. Reproduction commands

```powershell
.venv\Scripts\python.exe -m scripts.evaluate --run-name original --capture-raw
.venv\Scripts\python.exe -m scripts.evaluate --config tmp\module8\configs\e1-prompt-v4.yaml --run-name experiments/e1-prompt-v4 --capture-raw --phase execute
.venv\Scripts\python.exe -m scripts.evaluate --config tmp\module8\configs\e1-prompt-v4.yaml --run-name experiments/e1-prompt-v4 --phase judge
.venv\Scripts\python.exe -m scripts.evaluate --config tmp\module8\configs\e1-prompt-v4.yaml --run-name experiments/e1-prompt-v4 --phase report
.venv\Scripts\python.exe -m scripts.compare_evaluation --baseline outputs\evaluation\development\original --candidate outputs\evaluation\development\experiments\e1-prompt-v4 --output outputs\evaluation\development\comparisons\original_vs_e1-prompt-v4.md
```

### 6.1 Phase B (executed once on 9 December 2026; commands retained for audit, do not repeat inference)

```powershell
# Confirmation = SHA-256 of the APPROVED manifest file (approval changes its bytes)
$confirm = (Get-FileHash docs\evaluation\FREEZE_PROPOSAL_v2.json -Algorithm SHA256).Hash.ToLower()
.venv\Scripts\python.exe -m scripts.evaluate --split held_out --run-name final --freeze-manifest docs\evaluation\FREEZE_PROPOSAL_v2.json --confirm-held-out $confirm
# Resume scoring after an interruption (never re-executes the assistant):
.venv\Scripts\python.exe -m scripts.evaluate --split held_out --run-name final --phase judge --freeze-manifest docs\evaluation\FREEZE_PROPOSAL_v2.json --confirm-held-out $confirm
.venv\Scripts\python.exe -m scripts.evaluate --split held_out --run-name final --phase ragas --freeze-manifest docs\evaluation\FREEZE_PROPOSAL_v2.json --confirm-held-out $confirm
.venv\Scripts\python.exe -m scripts.evaluate --split held_out --run-name final --phase report --freeze-manifest docs\evaluation\FREEZE_PROPOSAL_v2.json --confirm-held-out $confirm
```

Re-reporting the existing development runs (no inference):
`.venv\Scripts\python.exe -m scripts.rereport_evaluation --runs original selected`.

## 7. Limitations

- 30 development cases, with 3 per category for several categories: low statistical power.
- The judge and RAGAS use the generator model, and their scores are estimates.
- Relevance annotations list the necessary evidence; they are not exhaustive passage judgments.
- Exact-string and 8-word shingle leakage scans cannot prove the absence of paraphrased
  disclosure.
- Three held-out cases were exposed to the coding agent's context on 2026-12-09 (see
  `HELD_OUT_EXPOSURE_INCIDENT.md`). Final reporting discloses this.

## Phase B completion

All four phases completed. The original 20 cases and both predetermined 16-/17-case views come from one stored execution. See `FINAL_EVALUATION_SUMMARY.md`. No further assistant optimization or Module 9 work is authorized.

Audit qualification: phase functions gate before protected record reads. For `--phase all` with an existing run, `_execution_complete` reads run-manifest phase metadata before that gate. The final execution began without an existing protected directory. See `EVALUATION_LIMITATIONS.md`; the frozen implementation was not changed after results.
