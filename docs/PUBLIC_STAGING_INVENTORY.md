# Recommended public inventory — no staging performed

Date: 9 December 2026. The exact allowlist is [PUBLIC_FILES.txt](PUBLIC_FILES.txt), generated from
explicit categories. It contains complete application/evaluation Python source, CLI/dataset
development tools, tests, pinned dependencies, settings/example environment, twelve fictional
documents, development data/split, curated final docs and five safe fresh screenshots.

The current inventory has **187 files**, approximately **2.3 MiB**. Its 172 text files passed
the existing leakage audit with zero findings; 12 ignore probes passed. Credential scanning
found no unreviewed matches: one synthetic rejected-endpoint URL fixture was reviewed and
left unchanged. Public-only regression passed 459 tests (11 deselected); see the final report.

This is a recommendation for owner review, not permission to publish. Nothing is staged,
committed or pushed; there is no repository URL to claim. The final report records audit counts.

## Keep private / exclude

- `.env`, credentials and secret material; only `.env.example` is public.
- `.venv`, `.venv-eval`, both fresh verification environments, model weights/caches.
- `data/indexes`, `data/processed`, `outputs`, `tmp` and raw logs/browser profiles.
- Combined `data/evaluation/test_dataset.json`; protected held-out records, private definitions,
  original authoring backup and all raw protected outputs/ledger.
- Both assessment PDF copies: text inspection found no explicit license/restriction wording,
  but permission to redistribute was not established. Retain privately for assessment review.
- Chat/session transcripts, generated `*CODE_CONTEXT*` snapshots and unnecessary internal reports.
- Historical `docs/MODULE7_REPORT.md`: existing audit flags one known non-exact NC-Q035 shingle;
  do not include it in the recommended public package. Preserve it locally unchanged.
- Other learning/history files remain locally available; only curated guides are in the allowlist.

Public development references are intentionally included; protected references are excluded.
The author's full `tests/test_dataset.py` needs private audit inputs; public users run the documented
test command excluding that module. Synthetic held-out gate/ledger tests remain public and runnable.
Some historical/postprocessing helpers require retained local audit artifacts; they are not public
benchmark reproduction instructions. Use the documented development-only workflow.

## Checks and limitations

`.gitignore` protects environment files, weights, processed/index state, raw outputs/temporary
files, combined/protected records and backups. `.env.example` is intentionally trackable, contains
no keys and documents that `.env` is not loaded automatically. The existing whole-candidate leakage
audit reports the one historical weak overlap above. The allowlist audit uses the same exact and
distinctive 8-word-shingle checks; matching text is never printed. Credential scanning checks
common key/token/private-key/credential-URL patterns, not every conceivable secret. Owner review
remains necessary; hashes/scanners do not prove authenticity or prior secrecy.

## Proposed Git commands — owner authorization required, NOT executed

Review the allowlist, exclusions, diff and repository visibility first. Do not run `git add .`.

```powershell
git status --short
git check-ignore .env .venv/pyvenv.cfg .venv-eval/pyvenv.cfg data/indexes/metadata.sqlite3
# After separate approval only; exact file allowlist, no directory-wide staging:
git add --pathspec-from-file=docs/PUBLIC_FILES.txt
git diff --cached --stat
git diff --cached --check
# Review every staged file before committing:
git commit -m "Prepare EnterpriseMind AI academic submission"
# Owner supplies a reviewed URL and separately authorizes remote/push:
git remote add origin <OWNER_APPROVED_REPOSITORY_URL>
git branch -M main
git push -u origin main
```

These commands are instructions for a later authorized action. No remote URL, staging, commit,
push, upload or deployment was performed by Module 9. Do not include private PDF/learning history
merely because Git currently offers it as untracked; the allowlist is deliberately narrower.
