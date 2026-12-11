# Module 9 walkthrough: reproducibility and submission

9 December 2026. Module 8 Phase B approved for progression; Module 9 performs verification and
submission preparation only. It changes no frozen assistant/evaluator source, settings, dependency
manifest, model identity or historical index/results. GitHub publication and the owner's required
video/live assessment demonstration are pending owner actions.

## Problem and flow

An installed local app is not evidence of a clean installation, a safe public package or owner
understanding. This checkpoint installs the unchanged requirements into separate environments,
executes public-data smoke checks in separate paths, prepares evidence-based docs and verifies
the historical benchmark is intact.

Actual entry points and responsibilities:

| File / signature | Inputs → outputs / purpose |
| --- | --- |
| `scripts/module9_smoke.py::main() -> int` | `--work`, `--evaluator-python` → ignored isolated artifacts and summary; validates work root before writing |
| `prepare_configuration(work: Path, evaluator_python: Path) -> Path` | Copies only public corpus and development/split files; returns separate YAML with isolated index/output paths |
| `run_ingestion(config_path: Path, work: Path) -> dict` | Runs existing plan/build/unchanged CLIs; records actual JSON/logs, no original publication |
| `run_questions(config_path: Path, work: Path) -> dict` | Existing service factory → three retrieval modes, cited answer, unsupported query, follow-up; stores public smoke traces |
| `tests/test_module9_smoke.py` | Synthetic filesystem fixtures → path isolation/no-overwrite/no-protected-copy assertions |
| `tmp/module9/integrity.py`, `runtime_check.py` | Local read-only hash/runtime checks; ignored implementation evidence, not application architecture |
| `tmp/module9/public_inventory.py` | Explicit public categories → `docs/PUBLIC_FILES.txt`, ignore/credential/leakage audit metadata; no staging |
| `README.md`, `docs/ASSESSMENT_COMPLIANCE.md`, `REPRODUCIBILITY.md` | Evaluator setup/requirements evidence, actual install/smoke outcomes |
| `SAMPLE_INPUTS_OUTPUTS.md`, `DEMO_SCRIPT.md`, `SUBMISSION_CHECKLIST.md` | Stored development examples, timed demo and pending delivery actions |
| `FINAL_VIVA_MASTER_GUIDE.md` | Python → source → maths → 60 short viva answers; builds on existing reading guide |

`main` refuses a work path outside ignored Module 9 storage:

```python
if not work.is_relative_to((ROOT / "tmp/module9").resolve()):
    parser.error("Work must remain under ignored tmp/module9")
```

The original pointer is checked before and after the smoke. Separate configuration changes
paths only; it does not tune prompts/models/retrieval. `prepare_configuration` refuses an
existing work directory, avoiding silent replacement of evidence.

## Actual commands and results

Full install commands are in `../REPRODUCIBILITY.md`; CPU PyTorch is installed from the official
CPU index before main requirements. Fresh Python 3.11.9 environments under `tmp/module9` both
installed and passed pip check; imports succeeded. PyTorch runtime reports `2.15.0+cpu` and no
CUDA build. Fresh RAGAS 0.4.4 scored four synthetic BLUE-code metrics successfully.

```powershell
.\tmp\module9\env-main\Scripts\python.exe -X utf8 -m scripts.module9_smoke
.\tmp\module9\env-main\Scripts\python.exe -m pytest -q --basetemp=tmp/module9/pytest-final
.\tmp\module9\env-main\Scripts\python.exe -m pytest -q -m requires_models
```

Measured: original fresh offline suite 493 passed; after the three new isolation tests, 496
passed/11 deselected (33.69 s); real-model suite 11 passed/496 deselected (33.44 s). The new
tests are `test_isolated_config_preserves_inputs_and_excludes_protected_data`,
`test_existing_smoke_directory_is_not_overwritten` and
`test_main_refuses_work_outside_module9_before_writing`.

Fresh public-data smoke: 12 documents/72 chunks; 72 texts embedded in three requests; isolated
generation `20261209t115721880502-6290c562`. The unchanged run made zero embedding requests,
which is an unchanged fast path, not measured cache-hit reuse. Three retrieval modes worked;
password/MFA answered with a citation; unsupported salary abstained; carry-forward follow-up
rewrote and answered. Development NC-Q001/NC-Q040 across all modes: six case-mode records,
nine requests plus three warm-ups, all four phases complete, 24/24 RAGAS scores. This small smoke
is not a replacement benchmark and is not expected to reproduce outputs deterministically.

Eleven fresh screenshots/ten browser scenarios verified local UI operation, separate sessions,
reset and mode/source/diagnostic display. Five safe screenshots were selected for public docs.
Browser/Windows tools failed to initialize; the existing Chrome helper succeeded after an
authorized launch retry. No video was produced. Actual public-checkout counts are in the final
report: 459 passed/11 deselected in 33.85 s. The owner-only dataset-authoring integrity module is excluded there because its inputs
are private. Synthetic authorization/ledger tests remain public.

## Algorithms, alternatives and limitations

The assistant algorithms/complexities are unchanged. Verification hashes B bytes in O(B) work;
the local helper currently reads each file into memory before hashing, so peak hashing memory
includes the largest file. The baseline stores O(F) path/digest metadata for F files. Public copy
and installation costs depend on artifact size and filesystem/network throughput. Smoke costs
reuse the actual embedding, BM25/RRF, cross-encoder, generation and evaluation implementations
explained in the reading/master guides; model inference dominates, not new submission algorithms.

Alternative: lock artifacts with wheel hashes or build a portable container. Neither was added;
the user requested unchanged pinned dependencies and no new framework/architecture. Fresh installs
validate this Windows/Python setup, not every platform. Model tags may move, and pinned model files
are still prerequisites. Protected outcome independence, same-model bias/leniency, weak calibration,
non-exhaustive relevance annotations, semantic citation limits, conversation failures, serialized
requests, DOCX visual QA and historical Chroma root cause remain. Frozen metadata-read caveat was
documented, not repaired after results.

Installation lookup failed in the sandbox and succeeded with authorized network access. Both
original environments stayed unchanged. Browser tool initialization failed; fallback capture is
explicitly recorded. No failed step is represented as a successful fresh installation/video.
All 169 anchored inputs/historical files remain identical; original runtime comparison zero
differences and historical generation `20261208t120827166847-b2b2129e` unchanged. No protected
inference/judging/RAGAS was repeated, and nothing staged/committed/pushed/deployed.

## Ten probable checkpoint questions

1. **Why use new environments?** Existing successful imports do not prove clean dependency installation.
2. **Why CPU torch first?** Preserve the approved reranker runtime and avoid accidental CUDA substitution.
3. **Why D for temporary files?** Measured C had about 2.38 GiB free; D about 183.1 GiB.
4. **Was the historical index rebuilt?** No; smoke published only into new ignored paths and checked the original pointer unchanged.
5. **Did the smoke touch protected questions?** No; it copied development/split files only and evaluated NC-Q001/NC-Q040.
6. **Why 496 tests now versus 493 historically?** Three submission-helper isolation tests were added; frozen behavior was unchanged.
7. **Can public users run every corpus integrity test?** The owner-only dataset-authoring module needs private inputs; the public test command excludes it.
8. **Does no detected secret mean publication is automatically safe?** No; pattern/shingle checks have limits and owner review/approval remains required.
9. **Is the assessment PDF public?** Permission was not established, so both copies stay private despite no detected restriction wording.
10. **Is submission complete?** Preparation is complete for review; repository URL/publication and owner video/live assessment remain pending.
