"""Build an explicit, dated, source-hashed Module 6 review snapshot; exclude secrets and labels.

Held-out records are read only to verify that none of their questions or reference answers
appear in the snapshot; their text is never written or printed.
"""

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ALLOWLIST = (
    "config.yaml", "requirements.txt", "pyproject.toml",
    "src/enterprisemind/core/config.py",
    "src/enterprisemind/memory/__init__.py", "src/enterprisemind/memory/models.py",
    "src/enterprisemind/memory/store.py", "src/enterprisemind/memory/prompts.py",
    "src/enterprisemind/memory/rewriter.py",
    "src/enterprisemind/pipelines/conversation.py", "src/enterprisemind/pipelines/answering.py",
    "src/enterprisemind/services/__init__.py", "src/enterprisemind/services/factory.py",
    "src/enterprisemind/generation/models.py", "src/enterprisemind/generation/context.py",
    "src/enterprisemind/generation/base.py", "src/enterprisemind/generation/ollama.py",
    "src/enterprisemind/embeddings/ollama.py", "src/enterprisemind/storage/vector_store.py",
    "src/enterprisemind/pipelines/indexing.py",
    "src/enterprisemind/retrieval/models.py", "src/enterprisemind/retrieval/pipeline.py",
    "scripts/ask.py", "scripts/chat.py", "scripts/demo_conversation.py", "scripts/build_module6_context.py",
    "tests/test_memory.py", "tests/test_conversation.py", "tests/test_conversation_integration.py",
    "tests/test_answering.py", "tests/fakes.py",
    "docs/artifacts/module6_conversation_examples.json", "docs/artifacts/module6_rewrite_prompt_history.json",
)
FORBIDDEN_NAMES = (".env", "credentials", ".venv", "held_out", "test_dataset.json")


def protected_texts() -> list[str]:
    """Held-out questions and reference answers, used only for the absence check."""
    records = json.loads((ROOT / "data/evaluation/held_out/test_dataset.json").read_text(encoding="utf-8"))
    texts = []
    for record in records:
        for key in ("question", "reference_answer"):
            value = record.get(key)
            if isinstance(value, str) and len(value) > 20:
                texts.append(value)
    return texts


def main() -> None:
    for relative in ALLOWLIST:
        for forbidden in FORBIDDEN_NAMES:
            if forbidden in relative:
                raise ValueError(f"Allowlist entry {relative} is not shareable")
    parts = ["# Module 6 code review context", "",
             f"Snapshot generated: {datetime.now(timezone.utc).isoformat()}; checkpoint 9 December 2026, Asia/Calcutta.",
             "", "Modules 0-2 approved; Module 3 conditionally approved; Module 4 approved for progression; "
             "Module 5 approved for progression; Module 6 (conversation memory and standalone query rewriting) "
             "implemented for review. Stop before Module 7. D21 readability and D22 staging retention remain. "
             "Chroma upstream root cause, fresh-install verification and semantic quality remain unresolved.", "",
             "## Scope and safe allowlist", "",
             "Complete important code and representative complete tests follow, selected by an explicit allowlist. "
             "No directory copying, credentials, .env, virtual-environment contents, held-out records or reference "
             "answers. Curated artifacts contain development-style questions, two explicitly labelled synthetic "
             "history fixtures, fictional evidence quotations, raw rewrite outputs, actual timings and token usage. "
             "Raw model outputs are untrusted demonstration material. Unchanged Module 5 files not listed here are "
             "in MODULE5_CODE_CONTEXT.md.", "",
             "## Actual tool/model inventory", "",
             "Python 3.11.9 on Windows; Ollama 0.40.21. Installed models: qwen2.5:7b (digest "
             "845dbda0ea48ed749caafd9e6037047aa19acfcfd82e704d7ca97d631a0b697e, Q4_K_M, 7.6B; used for both "
             "rewriting and answering), nomic-embed-text:latest (0a109f422b47..., 768d) and the unused "
             "pre-existing dolphin3. Reranker: cached MiniLM-L6-v2 revision 233902d25c440f23af6f7d6e94d2946bac0bee0a, "
             "CPU. No package installed or model downloaded for Module 6; 125 pins unchanged. Fresh dependency "
             "installation remains pending. Final: 264 offline tests passed (three consecutive runs); nine "
             "real-model tests passed; pip check clean. See docs/MODULE6_REPORT.md.", "",
             "Rewrite validation is structural and partial; it cannot prove semantic preservation. Citation checks "
             "prove label/quote binding, not entailment. No hallucination-rate or injection-resistance claim.", "",
             "## SHA-256 allowlist", "", "| File | SHA-256 |", "| --- | --- |"]
    for relative in ALLOWLIST:
        digest = hashlib.sha256((ROOT / relative).read_bytes()).hexdigest()
        parts.append(f"| `{relative}` | `{digest}` |")
    for relative in ALLOWLIST:
        language = "python" if relative.endswith(".py") else Path(relative).suffix.lstrip(".")
        parts.extend(["", f"## {relative}", "", f"```{language}",
                      (ROOT / relative).read_text(encoding="utf-8").rstrip(), "```"])
    content = "\n".join(parts) + "\n"
    leaked = 0
    for text in protected_texts():
        if text in content:
            leaked += 1
    if leaked:
        raise ValueError(f"{leaked} held-out question/reference-answer texts found; snapshot not written")
    output = ROOT / "docs/learning/MODULE6_CODE_CONTEXT.md"
    output.write_text(content, encoding="utf-8")
    print(f"Wrote {output}; {len(ALLOWLIST)} allowlisted files; held-out absence check passed")


if __name__ == "__main__":
    main()
