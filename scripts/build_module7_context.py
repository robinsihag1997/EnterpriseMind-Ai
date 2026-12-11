"""Build an explicit, dated, source-hashed Module 7 review snapshot; exclude secrets and labels.

Held-out records are read only to verify that none of their questions or reference answers
appear in the snapshot; their text is never written or printed. Screenshots are listed with
hashes (binary files are not embedded).
"""

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ALLOWLIST = (
    "app.py", ".streamlit/config.toml", "config.yaml", "requirements.txt", "pyproject.toml",
    "src/enterprisemind/ui/__init__.py", "src/enterprisemind/ui/app.py", "src/enterprisemind/ui/state.py",
    "src/enterprisemind/ui/components.py", "src/enterprisemind/ui/diagnostics.py",
    "src/enterprisemind/services/factory.py", "src/enterprisemind/pipelines/conversation.py",
    "src/enterprisemind/pipelines/answering.py", "src/enterprisemind/memory/models.py",
    "src/enterprisemind/memory/store.py", "src/enterprisemind/memory/prompts.py",
    "src/enterprisemind/memory/rewriter.py", "src/enterprisemind/generation/context.py",
    "src/enterprisemind/generation/models.py", "src/enterprisemind/generation/prompts.py",
    "src/enterprisemind/embeddings/ollama.py",
    "scripts/demo_ui.py", "scripts/build_module7_context.py", "scripts/chat.py",
    "tests/test_ui.py", "tests/test_ui_state.py", "tests/test_ui_integration.py", "tests/ui_fakes.py",
    "tests/ui_app_script.py", "tests/fakes.py", "tests/test_memory.py", "tests/test_conversation.py",
    "tests/test_answering.py", "tests/test_embeddings.py",
    "docs/artifacts/module7_ui_qa.json",
)
SCREENSHOT_DIR = "docs/artifacts/module7_screenshots"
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


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def header() -> list[str]:
    return ["# Module 7 code review context", "",
            f"Snapshot generated: {datetime.now(timezone.utc).isoformat()}; checkpoint 9 December 2026, "
            "Asia/Calcutta.", "",
            "Modules 0-2 approved; Module 3 conditionally approved; Modules 4-6 approved for progression; "
            "Module 7 (Streamlit Employee Knowledge Assistant) implemented for review. Stop before Module 8. "
            "D21 readability and D22 staging retention remain. Chroma upstream root cause, fresh-install "
            "verification and semantic quality remain unresolved.", "",
            "## Scope and safe allowlist", "",
            "Complete important code and representative complete tests follow, selected by an explicit "
            "allowlist. No directory copying, credentials, .env, virtual-environment contents, held-out records "
            "or reference answers. The UI QA artifact contains development-set questions, fictional policy text "
            "and actual browser-observed outcomes. Unchanged earlier files are in the Module 4-6 contexts.", "",
            "## Actual tool/model inventory", "",
            "Python 3.11.9 on Windows; Ollama 0.40.21; Streamlit 1.68.0 (new in Module 7 with altair 6.4.0, "
            "itsdangerous 2.2.0, pandas 3.1.2, pyarrow 26.0.1, pydeck 0.9.3, python-multipart 0.0.34, "
            "starlette 1.10.0, watchdog 7.1.1; no existing pin changed; torch 2.15.0+cpu unchanged). Models: "
            "qwen2.5:7b (digest 845dbda0ea48ed749caafd9e6037047aa19acfcfd82e704d7ca97d631a0b697e), "
            "nomic-embed-text:latest, cross-encoder/ms-marco-MiniLM-L6-v2 revision "
            "233902d25c440f23af6f7d6e94d2946bac0bee0a; unused dolphin3 present. Final: 314 offline tests "
            "passed; 10 real-model tests passed; pip check clean. Fresh dependency installation not verified. "
            "See docs/MODULE7_REPORT.md.", "",
            "Citation checks prove label/quote binding, not entailment. UI tests simulate sessions with AppTest; "
            "real multi-browser behaviour was checked only with two local headless-Chrome tabs.", ""]


def main() -> None:
    for relative in ALLOWLIST:
        for forbidden in FORBIDDEN_NAMES:
            if forbidden in relative:
                raise ValueError(f"Allowlist entry {relative} is not shareable")
    parts = header()
    parts.extend(["## SHA-256 allowlist", "", "| File | SHA-256 |", "| --- | --- |"])
    for relative in ALLOWLIST:
        parts.append(f"| `{relative}` | `{sha256(ROOT / relative)}` |")
    parts.extend(["", "## Screenshots (actual, not embedded)", "", "| File | SHA-256 |", "| --- | --- |"])
    for screenshot in sorted((ROOT / SCREENSHOT_DIR).glob("*.png")):
        parts.append(f"| `{SCREENSHOT_DIR}/{screenshot.name}` | `{sha256(screenshot)}` |")
    for relative in ALLOWLIST:
        suffix = Path(relative).suffix.lstrip(".")
        language = "python" if suffix == "py" else suffix
        parts.extend(["", f"## {relative}", "", f"```{language}",
                      (ROOT / relative).read_text(encoding="utf-8").rstrip(), "```"])
    content = "\n".join(parts) + "\n"
    leaked = 0
    for text in protected_texts():
        if text in content:
            leaked += 1
    if leaked:
        raise ValueError(f"{leaked} held-out question/reference-answer texts found; snapshot not written")
    output = ROOT / "docs/learning/MODULE7_CODE_CONTEXT.md"
    output.write_text(content, encoding="utf-8")
    print(f"Wrote {output}; {len(ALLOWLIST)} allowlisted files; held-out absence check passed")


if __name__ == "__main__":
    main()
