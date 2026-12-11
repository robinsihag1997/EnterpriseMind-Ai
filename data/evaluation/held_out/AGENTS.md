# Held-out evaluation boundary

Use this directory only for integrity validation, final evaluation and audit. Do not use its questions or answers for prompt selection, retrieval tuning or threshold selection. Tuning inputs must come from `../development_dataset.json` only. The parent `test_dataset.json` contains all 50 records for audit and must not be used as a tuning input. Report held-out failures without moving cases into development.
