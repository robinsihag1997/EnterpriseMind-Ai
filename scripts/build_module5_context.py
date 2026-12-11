"""Build an explicit, dated source-hashed Module 5 review snapshot; exclude secrets/labels."""

from datetime import datetime, timezone
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ALLOWLIST = (
    "config.yaml", "requirements.txt", "pyproject.toml",
    "src/enterprisemind/core/config.py",
    "src/enterprisemind/generation/models.py", "src/enterprisemind/generation/base.py",
    "src/enterprisemind/generation/ollama.py", "src/enterprisemind/generation/factory.py",
    "src/enterprisemind/generation/prompts.py", "src/enterprisemind/generation/context.py",
    "src/enterprisemind/generation/citations.py", "src/enterprisemind/generation/validation.py",
    "src/enterprisemind/pipelines/answering.py", "src/enterprisemind/pipelines/indexing.py",
    "src/enterprisemind/retrieval/models.py", "src/enterprisemind/retrieval/pipeline.py",
    "src/enterprisemind/retrieval/semantic.py", "src/enterprisemind/retrieval/reranker.py",
    "src/enterprisemind/storage/vector_store.py",
    "src/enterprisemind/embeddings/base.py", "src/enterprisemind/embeddings/factory.py",
    "scripts/ask.py", "scripts/demo_answering.py", "scripts/build_module5_context.py",
    "tests/test_answering.py", "tests/test_answering_integration.py", "tests/fakes.py",
    "docs/artifacts/module5_answering_examples.json", "docs/artifacts/module5_model_inventory.json",
    "docs/artifacts/module5_prompt_history.json",
)


def main() -> None:
    parts = ["# Module 5 code review context", "",
             f"Snapshot generated: {datetime.now(timezone.utc).isoformat()}; checkpoint 9 December 2026, Asia/Calcutta.",
             "", "Modules 0-2 approved; Module 3 conditionally approved; Module 4 approved for progression; "
             "Module 5 implemented for review. Stop before Module 6. D21 readability and D22 staging retention remain. "
             "Chroma upstream root cause, fresh-install verification and semantic quality remain unresolved.", "",
             "## Scope and safe allowlist", "",
             "Complete important code and representative complete tests follow. No directory copying, credentials, "
             ".env, virtual-environment contents, held-out records or reference answers. Curated artifacts contain "
             "only development questions, fictional evidence, raw model outputs, actual timings/usage and model metadata. "
             "Raw drafts are untrusted demonstration material, not validated answers. "
             "Module 4 source snapshots are historical; this snapshot contains the current changed config and answering code.",
             "", "## Actual tool/model inventory", "",
             "Python 3.11.9 on Windows; Ollama CLI/API 0.40.21; HTTPX, LangChain core and Pydantic already pinned. "
             "125 dependency pins unchanged. No package installation for Module 5. Fresh dependency installation is pending. "
             "Installed nomic-embed-text:latest (digest 0a109f422b47..., 768d), qwen2.5:7b "
             "(digest 845dbda0ea48ed749caafd9e6037047aa19acfcfd82e704d7ca97d631a0b697e, Q4_K_M, 7.6B) "
             "and pre-existing dolphin3 (not used for generation). Reranker is cached MiniLM-L6-v2 revision "
             "233902d25c440f23af6f7d6e94d2946bac0bee0a, CPU-only torch. "
             "Qwen was the only downloaded model (4,683,087,332 bytes). Structured JSON-schema output was verified locally. "
             "Ollama reports Qwen/nomic 100% GPU on RTX 5070; CPU reranker remains separate. "
             "202 offline tests passed; six real-model tests passed; pip check clean. "
             "See MODULE5_REPORT.md for actual cold/warm timings, repair outcomes and known answer failures.", "",
             "Citation checks prove occurrence/label binding and quoted substring integrity, not factual entailment "
             "or completeness. Development examples retain false abstention and omitted-approval observations; "
             "no hallucination-rate metric or production-security claim is made.", "",
             "## SHA-256 allowlist", "", "| File | SHA-256 |", "| --- | --- |"]
    for relative in ALLOWLIST:
        digest = hashlib.sha256((ROOT / relative).read_bytes()).hexdigest()
        parts.append(f"| `{relative}` | `{digest}` |")
    for relative in ALLOWLIST:
        language = "python" if relative.endswith(".py") else Path(relative).suffix.lstrip(".")
        parts.extend(["", f"## {relative}", "", f"```{language}",
                      (ROOT / relative).read_text(encoding="utf-8").rstrip(), "```"])
    output = ROOT / "docs/learning/MODULE5_CODE_CONTEXT.md"
    output.write_text("\n".join(parts) + "\n", encoding="utf-8")
    print(f"Wrote {output}; {len(ALLOWLIST)} explicit allowlisted files")


if __name__ == "__main__":
    main()
