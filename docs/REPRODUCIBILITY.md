# Module 9 reproducibility verification

Date: 9 December 2026. Windows x64, Python 3.11.9. These are actual clean-install checks,
not claims based only on pre-existing `.venv`/`.venv-eval`. No replacement model was downloaded.
Original source/configuration, environments, active index and historical evaluation artifacts
were preserved. Temporary environments/logs/indexes remain under ignored `tmp/module9`.

## Fresh installation

Before installing, measured free space: C 2,553,618,432 bytes (about 2.38 GiB); D 196,597,620,736
bytes (about 183.1 GiB). Verification environments and `TEMP`/`TMP` used D. Existing virtual
environments were not replaced. Sandbox package lookup returned no candidates; the authorized
network retry succeeded. That initial failure is not described as package unavailability.

The [official CPU wheel index](https://download.pytorch.org/whl/cpu/torch/) lists
`torch-2.15.0+cpu-cp311-cp311-win_amd64.whl`. Install CPU torch first, then the original pins:

```powershell
.\.venv\Scripts\python.exe -m venv tmp/module9/env-main
.\.venv\Scripts\python.exe -m venv tmp/module9/env-eval
New-Item -ItemType Directory -Force tmp/module9/install-temp | Out-Null
$env:TEMP=(Resolve-Path tmp/module9/install-temp).Path
$env:TMP=$env:TEMP
.\tmp\module9\env-main\Scripts\python.exe -m pip install --no-cache-dir torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
.\tmp\module9\env-main\Scripts\python.exe -m pip install --no-cache-dir -r requirements.txt
.\tmp\module9\env-eval\Scripts\python.exe -m pip install --no-cache-dir -r requirements-eval.txt
.\tmp\module9\env-main\Scripts\python.exe -m pip check
.\tmp\module9\env-eval\Scripts\python.exe -m pip check
```

| Check | Actual result |
| --- | --- |
| Main dependency installation | succeeded from unchanged `requirements.txt`, after CPU torch bootstrap |
| Main pip check | no broken requirements |
| Main imports | torch, Chroma, Streamlit, application factory and evaluation workflow imported |
| CPU compatibility | `torch.__version__ = 2.15.0+cpu`; `torch.version.cuda = None` |
| Evaluation dependency installation | succeeded from unchanged `requirements-eval.txt` |
| Evaluation pip check | no broken requirements |
| RAGAS imports and synthetic scoring | version 0.4.4; four actual library metrics scored, zero failures |
| Fresh original offline suite | 493 passed, 11 deselected, 33.64 s |
| Fresh final offline suite, including three Module 9 safety tests | 496 passed, 11 deselected, 33.69 s |
| Fresh opt-in real-model suite | 11 passed, 496 deselected, 33.44 s |

The public torch pin `2.15.0` accepts the CPU local-version build `2.15.0+cpu`; this does not
mean the fresh distribution metadata is byte-identical to the historical environment. Runtime
CPU compatibility, pinned requirements and behavior were checked. No dependency manifest was
edited or upgraded to force installation. Main/evaluation environments intentionally differ.

Synthetic RAGAS used the prompt/context “The access code is BLUE”, not any dataset record.
Actual scores: faithfulness 1.0, answer relevancy 0.9999999999999994, reference context precision
0.9999999999, recall 1.0. These are plumbing checks, not benchmark quality evidence. Inputs,
scores and logs are local ignored files `tmp/module9/synthetic_ragas_*`.

## Isolated end-to-end smoke

```powershell
.\tmp\module9\env-main\Scripts\python.exe -X utf8 -m scripts.module9_smoke
```

The helper copies only public documents and the development/split files, writes a separate
configuration, asserts that work stays under `tmp/module9`, refuses overwriting an existing
work directory and uses isolated metadata/cache/Chroma/output paths. Model/retrieval/generation
settings remain the selected settings. It does not read/copy protected question definitions.

| Stage | Actual result |
| --- | --- |
| Read public corpus and plan | 12 documents, 72 chunks, ready unpublished candidate |
| Cold isolated build | published 72 occurrences, 72 embedded texts, 72 cache misses, 3 embedding requests |
| Repeat unchanged isolated publication command | status unchanged, zero embedded texts/requests, no new generation |
| Semantic / hybrid / reranked retrieval | all three returned evidence from the isolated generation |
| Password/MFA answer | answered with one citation |
| Unsupported salary | insufficient evidence |
| Earned-leave then carry-forward/expiry | first answered; follow-up rewritten and answered |
| Development evaluation NC-Q001/NC-Q040, all modes | 6 case-mode executions, all four phases complete, 24/24 RAGAS scores, zero evaluator failures |

Isolated generation: `20261209t115721880502-6290c562`.
Original generation: `20261208t120827166847-b2b2129e`, unchanged.
The development smoke contains nine pipeline requests plus three generic warm-ups. It is not a
statistically meaningful benchmark, does not replace the historical results and need not produce
identical outputs on another run. The unchanged fast path does not prove measured vector-cache
hits on that run; historical modified/duplicate cache scenarios provide separate evidence.

Local evidence: `tmp/module9/smoke/{summary.json,ingestion_results.json,public_smoke_outputs.json}`
and `outputs/evaluation/development/module9-smoke/` beneath that isolated work folder.
Never overwrite those paths to disguise a failed attempt; use a new `--work` for a new smoke run.

## Streamlit and public checkout

Fresh Streamlit ran against the isolated configuration at `127.0.0.1:8504`. Both browser/Windows
tools failed kernel initialization. The pre-existing `scripts/demo_ui.py` headless Chrome helper
then captured eleven screenshots in a new throwaway profile: ten public scenarios, separate
sessions verified, reset to zero chat messages, requested hosts only `127.0.0.1:8504`. Five selected
screenshots are in `docs/artifacts/module9_screenshots`; full traces remain ignored. No video exists.

The owner's full dataset-authoring integrity tests in `tests/test_dataset.py` need private
definitions/combined records. They are not suitable for an exported public checkout. Public
regression command (retains synthetic gate/ledger tests without protected real records):

```powershell
.\.venv\Scripts\python.exe -m pytest -q --ignore=tests/test_dataset.py
```

Actual public-only verification: **459 passed**, 11 deselected, **33.85 s**, with the fresh
application interpreter and no protected files/private definitions present. Final exact audit
counts are recorded in [MODULE9_FINAL_SUBMISSION_REPORT.md](MODULE9_FINAL_SUBMISSION_REPORT.md). Complete source, including
the private-data-dependent test module, remains available; do not publish protected inputs to make
that optional integrity test runnable. No frozen test assertions were weakened.

## Integrity and limits

The 169-file baseline covers frozen source/configuration/dependencies, corpus/labels and historical
development/held-out artifacts; all hashes remain unchanged. Existing environment distribution
inventories remain unchanged. Live original runtime comparison has zero differences from the
approved freeze; approved manifest SHA-256 remains
`4f0a296baad62ec815fcc8c7285eccc9b5d7c546c24dc28d28ef1aebdaf60d6e`.

The verification establishes this tested Windows/Python setup with existing pinned model files;
it is not a proof across operating systems, fresh hardware or moving model tags. No protected
inference, judging or RAGAS scoring was repeated. Historical workflow caveats and quality limits
remain. No Git staging, commits, pushes, deployment or ZIP creation occurred.
