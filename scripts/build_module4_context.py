"""Build a dated, explicitly allowlisted Module 4 review snapshot without secrets/labels."""

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ALLOWLIST = (
    "config.yaml", "requirements.txt", "pyproject.toml",
    "scripts/retrieve.py", "scripts/demo_retrieval.py",
    "src/enterprisemind/core/config.py",
    "src/enterprisemind/embeddings/base.py", "src/enterprisemind/embeddings/factory.py",
    "src/enterprisemind/embeddings/ollama.py",
    "src/enterprisemind/pipelines/indexing.py",
    "src/enterprisemind/storage/registry.py", "src/enterprisemind/storage/vector_store.py",
    "src/enterprisemind/retrieval/models.py", "src/enterprisemind/retrieval/semantic.py",
    "src/enterprisemind/retrieval/keyword.py", "src/enterprisemind/retrieval/fusion.py",
    "src/enterprisemind/retrieval/reranker.py", "src/enterprisemind/retrieval/pipeline.py",
    "tests/test_retrieval.py", "tests/test_indexing.py", "tests/test_ollama_integration.py",
    "tests/fakes.py", "docs/artifacts/module4_retrieval_sample.json",
    "docs/artifacts/module4_retrieval_summary.json",
)


def main() -> None:
    parts = ["# Module 4 code review context", "",
             f"Snapshot: {datetime.now(timezone.utc).isoformat()} (9 December 2026, Asia/Calcutta).", "",
             "Scope: Modules 0-2 approved, Module 3 conditionally approved, Module 4 implemented for review. "
             "Stop before answer generation, citations, memory and UI. D21 readability applies. "
             "D22 retains failed staging instead of deleting it. Chroma's historical failure root cause remains unverified.", "",
             "This snapshot includes complete important source and representative complete tests below. "
             "The allowlist is explicit; no directory copying, credentials, .env, venv contents or held-out records. "
             "Development questions and fictional source evidence are included intentionally. "
             "Rebuild with `.\\.venv\\Scripts\\python.exe -m scripts.build_module4_context` after source changes.", "",
             "## Observed tool/model inventory", "",
             "Windows; Python 3.11.9; Ollama CLI available (Module 3 inventory 0.40.21). "
             "Installed models confirmed 9 December: nomic-embed-text:latest (274 MB, digest 0a109f422b47...), "
             "huihui_ai/dolphin3-abliterated:latest (4.9 GB, not selected for generation). "
             "ChromaDB 1.5.9; rank-bm25 0.2.2; sentence-transformers 6.3.0; transformers 5.27.0; "
             "torch metadata 2.15.0, build 2.15.0+cpu, CUDA unavailable in torch. "
             "Reranker snapshot 233902d25c440f23af6f7d6e94d2946bac0bee0a is cached, local-only. "
             "RTX 5070 12227 MiB (10343 MiB free at inventory), approximately 32 GiB system RAM. "
             "125 installed dependency pins; pip check passed. No downloads or package installations in Module 4. "
             "Offline tests 160 passed; real-model tests 3 passed. See MODULE4_REPORT.md for reliability repetitions and timing limits.", "",
             "## Explicit source/artifact allowlist and SHA-256", "", "| Path | SHA-256 |", "| --- | --- |"]
    for relative in ALLOWLIST:
        digest = hashlib.sha256((ROOT / relative).read_bytes()).hexdigest()
        parts.append(f"| `{relative}` | `{digest}` |")
    for relative in ALLOWLIST:
        if relative == "docs/artifacts/module4_retrieval_summary.json":
            summary = json.loads((ROOT / relative).read_text(encoding="utf-8"))
            excerpt = {"created_at": summary["created_at"], "memory_before": summary["memory_before"],
                       "memory_after": summary["memory_after"], "examples": {}}
            for question_id, modes in summary["examples"].items():
                excerpt["examples"][question_id] = {}
                for mode, trace in modes.items():
                    hits = []
                    for hit in trace["hits"][:3]:
                        compact = {"chunk_id": hit["chunk_id"], "source": hit["metadata"]["source_path"],
                                   "section_id": hit["metadata"].get("section_id")}
                        for field in ("semantic_distance", "keyword_score", "rrf_score", "reranker_score"):
                            compact[field] = hit[field]
                        hits.append(compact)
                    excerpt["examples"][question_id][mode] = {"generation_id": trace["generation_id"],
                                                              "timings_seconds": trace["timings_seconds"],
                                                              "hits": hits}
            parts.extend(["", f"## {relative} (representative excerpt)", "",
                          "Top three per development query/mode. Full artifact: "
                          "[measured summary](../artifacts/module4_retrieval_summary.json). "
                          "The hash above covers the complete artifact, not this excerpt.", "", "```json",
                          json.dumps(excerpt, indent=2), "```"])
            continue
        language = Path(relative).suffix.lstrip(".")
        if language == "py":
            language = "python"
        parts.extend(["", f"## {relative}", "", f"```{language}",
                      (ROOT / relative).read_text(encoding="utf-8").rstrip(), "```"])
    output = ROOT / "docs/learning/MODULE4_CODE_CONTEXT.md"
    output.write_text("\n".join(parts) + "\n", encoding="utf-8")
    print(f"Wrote {output}, {len(ALLOWLIST)} allowlisted files")


if __name__ == "__main__":
    main()
