# Held-out exposure incident (Module 8 Phase A)

Status: recorded on 2026-12-09 during the Phase A review corrections. This file contains case
IDs and metadata only. No protected question, reference answer or expected behaviour is
reproduced here.

## 1. What happened

| Item | Finding |
| --- | --- |
| Date and time | 2026-12-09, 09:30:09.920 UTC (15:00:09 IST) |
| Session | Coding-agent transcript `bdc7cedc…`, entry 4281 |
| Operation | A recursive text search for import statements (`grep -rn "import\|from "`) over `scripts/dataset/*.py`. The pattern `from ` also matched lines of `scripts/dataset/questions.py` that contained the word "from" inside case definitions, so those lines were returned into the agent's context as a tool result. |
| Benchmark run? | No. The protected held-out benchmark has never been run. No held-out record was executed, judged or scored. |
| Confirmed held-out IDs (exact matches) | NC-Q003 (question and reference answer), NC-Q039 (question and reference answer), NC-Q046 (question, reference answer and expected behaviour) |
| Development IDs in the same output | NC-Q011, NC-Q022, NC-Q030, NC-Q041, NC-Q047 (development data; no protection rule applies) |
| Potential, low-evidence ID | NC-Q035: one shared non-exact 8-word shingle with its reference answer, at entries 1965 and 2165 (08:26–08:30 UTC). This is the coincidental policy-wording overlap already recorded in `docs/MODULE7_REPORT.md`, not a copy of the record. |

## 2. How the IDs were identified

- `tmp/module8_review/exposure_audit.py` mapped the returned line numbers (38, 46, 57, 65, 74,
  76, 81, 82) to case IDs through the syntax tree of the then-unchanged `questions.py`. The file
  was last modified on 2026-12-08 at 16:30, before the incident.
- It then scanned both available Module 8 transcripts (`aa9e038d…` from 2026-12-08 and
  `bdc7cedc…` from 2026-12-09) with the project's own exact-match and shingle leakage checks.
- Only IDs and metadata were written to `tmp/module8_review/exposure_audit.json`; no protected
  text was printed or stored.
- The 2026-12-08 transcript had no matches.

## 3. Scope uncertainty

- **Earlier sessions.** The Module 1 sessions that authored the dataset are not available. The
  held-out records were written by an agent in an earlier session, so authorship-level
  knowledge of all 20 held-out cases cannot be excluded. "Not exposed" below means "not
  exposed in the available Module 8 transcripts". It does not mean "never seen by any agent".
- **Detection limits.** Exact-string and shingle scanning cannot detect paraphrase or indirect
  disclosure. The absence of other matches is not proof that no other information was
  disclosed.
- **Influence.** Proven absence of influence is not claimed.

## 4. Influence on tuning (evidence, not proof)

| Time (UTC) | Event |
| --- | --- |
| 09:19–09:21 | E1 (prompt v4) executed and later selected |
| 09:23–09:30 | E2 (v5) and E3 (v6) executed |
| 09:27:50 | last edit of `src/enterprisemind/generation/prompts.py` (the v6 text for E3) |
| **09:30:09** | **exposure** |
| 09:31–09:33 | E4 (combined context expansion) executed; it had been planned in `FAILURE_ANALYSIS.md` beforehand, and it was rejected |
| 09:34–09:36 | the selected run: a repeat of the E1 configuration (v4, rewrite v3, K=5) |

- The selected configuration's prompt text and settings were all fixed before the exposure.
  No prompt or setting was written after it except restoring the E1 configuration for the
  selected run.
- All tuning used only development cases.
- A leakage audit of `outputs/evaluation/development`, the experiment configs, the prompts and
  the documentation found no protected record. The only findings were `questions.py` itself
  and the known NC-Q035 shingle.
- Evidence: `tmp/module8_review/leakage_optimization_artifacts.json` and
  `leakage_after_separation.json`.

## 5. Containment

- The protected definitions were moved out of the public generator into a git-ignored file,
  `data/evaluation/held_out/authoring/held_out_case_definitions.json`. The move was
  deterministic, ran in-process and printed nothing.
- The original module is kept as a git-ignored backup
  (`questions_original_2026-12-08.py.bak`).
- Hashes, from `tmp/module8_review/separation_verification.json`:

  | Item | SHA-256 |
  | --- | --- |
  | original `questions.py` (and identical backup) | `658d3880…` |
  | new public `questions.py` | `4bdce0d4…` |
  | private definitions file (20 cases) | `933f1805…` |

  Regenerated `development_dataset.json`, `split_manifest.json`, `held_out/test_dataset.json`
  and combined `test_dataset.json` are byte-identical before and after the move
  (`971bc455…`, `fba83a13…`, `201593c0…`, `7c380f49…`).
- The public development-only generation
  (`.venv\Scripts\python.exe scripts\generate_dataset.py --development-only`) works without the
  private file and reproduces `development_dataset.json` byte-identically. Full generation fails
  clearly when the
  file is absent.
- The held-out gate now runs in every phase, before any protected content or stored protected
  output is read.
- No replacement questions were written and split membership was not changed.

## 6. Plan for final reporting (after an approved Phase B only)

1. **Primary result:** all 20 held-out cases, with this contamination disclosure next to the
   numbers.
2. **Secondary, clearly labelled result:** the subset not exposed in the available Module 8
   transcripts, reported only beside the primary result:
   - 16 cases if NC-Q003, NC-Q039, NC-Q046 and the low-evidence NC-Q035 are all excluded
     (strict);
   - 17 cases if NC-Q035 is kept.

   The subset is computed from stored per-case scores, without a separate run. Its
   reliability is limited by the authorship caveat in section 3, and with 16–17 cases its
   statistical power is very low.
3. No held-out case is replaced or moved, and no score is adjusted.
