# Held-out evaluation boundary

In the public repository this directory contains only this notice. The held-out records (questions, reference answers and authoring definitions) are intentionally excluded from the repository; `../split_manifest.json` lists only their case IDs. Held-out data is for integrity validation, final evaluation and audit only. Do not use held-out questions or answers for prompt selection, retrieval tuning or threshold selection: tuning inputs must come from `../development_dataset.json` only. Report held-out failures without moving cases into development.
