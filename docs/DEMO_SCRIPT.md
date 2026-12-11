# Final demonstration: 6 minutes 30 seconds

This is a recording/live-demo script, **not a video artifact**. No video has been recorded by
Module 9. Use public development examples only. Fresh screenshots were captured against the
isolated Module 9 index; they do not depict the historical benchmark generation. Never claim a
successful live answer before observing it. If live inference fails, show the actual status and
then explicitly label a stored development example as recorded evidence.

## Prepare before recording

Run from the project root; Ollama and the pinned reranker files must already be available:

```powershell
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m scripts.ingest_documents --inspect
.\.venv\Scripts\python.exe -m scripts.ingest_documents --dry-run
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501
# Optional separate terminal, to demonstrate CLI retrieval:
.\.venv\Scripts\python.exe -m scripts.retrieve "NC-IT-001 password requirements" --mode hybrid
```

The live historical index already exists. **Do not run `--publish` on it for this demonstration**.
Planning with no `--previous` treats documents as new candidates even when an index exists; it
does not rebuild that index or verify cache hits. For an isolated end-to-end build, the exact
verified command was:

```powershell
.\tmp\module9\env-main\Scripts\python.exe -X utf8 -m scripts.module9_smoke
```

That default work folder now exists and the helper intentionally refuses overwriting it. A new
isolated demonstration needs a new `--work tmp/module9/<new-name>`; this is separate from historical
evaluation. Do not rerun protected inference, judging or RAGAS for recording.

## Timed sequence

| Time | Show and say | Actual evidence / honest fallback |
| --- | --- | --- |
| 0:00–0:25 | Introduce the problem: local policy questions across multiple files; fictional NexaCore sample data | Academic prototype; AI-assisted implementation disclosed |
| 0:25–0:55 | README architecture: preparation → cached embeddings → generation pointer → three retrieval modes → evidence prompt → citations | Explain memory as reference resolution, not evidence |
| 0:55–1:25 | Open `data/documents/leave_policy.pdf` and `it_support_guide.txt`; show `--dry-run` and `--inspect` | 12 documents/72 chunks; no index publication during demo; file/content/occurrence hashes serve different purposes |
| 1:25–1:45 | Explain Ollama models, CPU cross-encoder, Chroma vectors, SQLite cache/active pointer | A complete new generation is validated before the pointer switches |
| 1:45–2:35 | In Streamlit, ask: “How many earned leave days does a regular full-time employee accrue per completed month?” | Recorded development and fresh UI runs answered 1.5 days/month. Open E1, source filename, section/page and actual quote |
| 2:35–3:15 | Ask: “What about carry-forward and its expiry?” | Fresh UI run rewrote it to an earned-leave question and answered. Read the actual rewrite; explain history bounds/reset epochs |
| 3:15–3:55 | Enable Developer diagnostics; open Retrieved evidence and Request diagnostics | Show retrieved/admitted/omitted/cited distinctions, separate scores, model/prompt identity, timings and token usage |
| 3:55–4:40 | Reset between modes. Ask “What is the minimum password length and is MFA mandatory?” in Baseline, Hybrid and Reranked | These worked in recorded runs; explain semantic-only, BM25/RRF, then cross-encoder. No universal superiority claim |
| 4:40–5:05 | Ask “What is the current salary of the head of engineering?” | Recorded unsupported salary query safely abstained. Do not substitute an expected response for a failed live response |
| 5:05–5:25 | Open a second browser tab and show a separate welcome/history; reset first session | Fresh browser QA verified separate sessions and zero chat messages after reset |
| 5:25–6:05 | Show README evaluation table and exposure disclosure together | Primary 12/11/12 of 20; all predetermined 16-/17-case views; faithfulness conditional on answering; conversation full success 0/2 per mode |
| 6:05–6:30 | State limitations and possible future work | False abstention, same-model judging, exposure/authorship, small sample, quote integrity ≠ entailment, serialized requests; no post-held-out tuning |

If time is tight, show the pre-recorded diagnostics screenshots and the three mode selector
explanations instead of waiting for three extra calls. Label screenshots/outputs as recorded.
Do not edit out an observed failure while claiming a flawless live run.

## Fresh screenshot evidence

Captured on 9 December 2026 with the fresh main environment and isolated generation
`20261209t115721880502-6290c562`. The browser requested only `127.0.0.1:8504`.
Browser/Windows tools failed to initialize; the existing `scripts/demo_ui.py` Chrome DevTools
helper was used with a new throwaway profile. Eleven screenshots remain locally; five selected
safe screenshots are in `docs/artifacts/module9_screenshots/`:

- [Welcome](artifacts/module9_screenshots/01_welcome.png)
- [Answer and source quotation](artifacts/module9_screenshots/02_grounded_answer_citation.png)
- [Follow-up](artifacts/module9_screenshots/03_multi_turn.png)
- [Evidence and diagnostics](artifacts/module9_screenshots/04_evidence_and_diagnostics.png)
- [Insufficient evidence](artifacts/module9_screenshots/05_insufficient_evidence.png)

## Owner recording checklist

- [ ] Rehearse the script and explain code independently, including AI assistance.
- [ ] Use a local recorder chosen by the owner; test microphone and readable text size.
- [ ] Hide private files, terminals with secrets, held-out artifacts and unrelated windows.
- [ ] Record 5–7 minutes showing actual actions/results, or perform the live demo at assessment.
- [ ] Check audio, citations, reset, mode explanations, evaluation caveats and limitations.
- [ ] Provide the video file/link if choosing video; otherwise confirm the live-demo arrangement.
- [ ] Obtain separate approval before any upload, repository publication or deployment.
