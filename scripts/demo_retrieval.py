"""Real Module 4 traces using development cases and a temporary corpus update.

Only data/documents is ingested. Development questions are selected by ID; answers,
evidence labels and held-out cases are never passed to any retriever or model.
"""

import ctypes
from ctypes import wintypes
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import sqlite3
import sys
import tempfile
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from enterprisemind.core.config import IndexSettings, StorageSettings, load_index_settings, load_retrieval_settings
from enterprisemind.embeddings.factory import create_embedding_provider
from enterprisemind.ingestion.discovery import capture_document_snapshot
from enterprisemind.pipelines.indexing import build_index, inspect_index, open_active_index
from enterprisemind.retrieval.pipeline import RetrievalPipeline
from enterprisemind.retrieval.reranker import CrossEncoderScorer
from enterprisemind.storage.registry import GenerationRegistry

MODES = ("baseline", "hybrid", "reranked")
DEVELOPMENT_IDS = ("NC-Q019", "NC-Q027", "NC-Q006", "NC-Q031", "NC-Q041")


def memory_snapshot() -> dict[str, int]:
    """Actual Windows process working set; includes Python, Chroma and loaded model."""
    class Counters(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]
    if sys.platform != "win32":
        return {}
    counters = Counters()
    counters.cb = ctypes.sizeof(counters)
    get_current_process = ctypes.windll.kernel32.GetCurrentProcess
    get_current_process.restype = wintypes.HANDLE
    get_memory = ctypes.windll.psapi.GetProcessMemoryInfo
    get_memory.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
    if not get_memory(get_current_process(), ctypes.byref(counters), counters.cb):
        raise OSError("Cannot read process memory counters")
    return {"working_set_bytes": counters.WorkingSetSize, "peak_working_set_bytes": counters.PeakWorkingSetSize}


def source_state(settings: IndexSettings) -> list[tuple[str, str]]:
    snapshot = capture_document_snapshot(settings.ingestion.documents,
                                         corpus_id=settings.ingestion.corpus_id)
    if not snapshot.complete:
        raise RuntimeError("Cannot verify canonical source snapshot")
    return [(file.source_path, file.file_hash) for file in snapshot.files]


def trace_modes(pipeline: RetrievalPipeline, question: str) -> dict:
    traces = {}
    for mode in MODES:
        result = pipeline.retrieve(question, mode)
        traces[mode] = result.model_dump(mode="json")
        first = result.hits[0] if result.hits else None
        source = first.metadata["source_filename"] if first else "empty"
        print(f"{mode}: {source}, {result.timings_seconds['total']:.4f}s", flush=True)
    return traces


def main() -> None:
    index = load_index_settings(ROOT / "config.yaml")
    retrieval, reranker = load_retrieval_settings(ROOT / "config.yaml")
    before = source_state(index)
    scorer = CrossEncoderScorer(reranker)
    pipeline = RetrievalPipeline(index, retrieval, create_embedding_provider(index.embeddings), scorer=scorer)
    output = ROOT / "tmp/module4"
    output.mkdir(parents=True, exist_ok=True)
    cases = json.loads((ROOT / "data/evaluation/development_dataset.json").read_text(encoding="utf-8"))
    questions = {}
    for case in cases:
        if case["question_id"] in DEVELOPMENT_IDS:
            questions[case["question_id"]] = case["question"]
    if len(questions) != len(DEVELOPMENT_IDS):
        raise ValueError("Development case selection incomplete")
    report = {"created_at": datetime.now(timezone.utc).isoformat(), "examples": {},
              "retrieval_settings": retrieval.model_dump(), "reranker": scorer.details,
              "memory_before": memory_snapshot()}
    for question_id in DEVELOPMENT_IDS:
        print(question_id, flush=True)
        report["examples"][question_id] = trace_modes(pipeline, questions[question_id])
    # A synthetic no-overlap probe is labelled separately from authored development cases.
    report["no_overlap_probe"] = trace_modes(pipeline, "zxqv987654321")
    report["reranker_load_seconds"] = scorer.load_seconds
    with tempfile.TemporaryDirectory(prefix="retrieval-", dir=output, ignore_cleanup_errors=True) as temporary:
        work = Path(temporary)
        documents = work / "documents"
        shutil.copytree(index.ingestion.documents, documents)
        indexes = work / "indexes"
        storage = StorageSettings(indexes=indexes, metadata_db=indexes / "metadata.sqlite3",
                                  embedding_cache_db=indexes / "cache.sqlite3", chroma_path=indexes / "chroma",
                                  writer_lock=indexes / "writer.lock")
        ingestion = index.ingestion.model_copy(update={"documents": documents, "evaluation": work / "evaluation"})
        temporary_settings = index.model_copy(update={"storage": storage, "ingestion": ingestion})
        provider = create_embedding_provider(index.embeddings)
        temporary_pipeline = RetrievalPipeline(temporary_settings, retrieval, provider, scorer=scorer)
        first = build_index(temporary_settings, provider)
        question = questions["NC-Q019"]
        report["temporary_before"] = trace_modes(temporary_pipeline, question)
        pinned = open_active_index(temporary_settings)
        path = documents / "it_support_guide.txt"
        text = path.read_text(encoding="utf-8")
        if "within 4 desk working hours" not in text:
            raise ValueError("Temporary mutation target missing")
        path.write_text(text.replace("within 4 desk working hours", "within 9 desk working hours"), encoding="utf-8")
        updated = build_index(temporary_settings, provider)
        assert updated.status == "published" and updated.generation_id != first.generation_id
        report["temporary_after"] = trace_modes(temporary_pipeline, question)
        assert pinned.collection.count() == first.occurrence_count
        assert any("4 desk working hours" in text for text in pinned.collection.get(include=["documents"])["documents"])
        keyword = temporary_pipeline.keyword_cache.index
        assert any("9 desk working hours" in chunk.text for chunk in keyword.chunks)
        path.write_text(text.replace("within 4 desk working hours", "within 8 desk working hours"), encoding="utf-8")
        with patch.object(GenerationRegistry, "_write_pointer", side_effect=sqlite3.OperationalError("INJECTED pointer failure")):
            try:
                build_index(temporary_settings, provider)
            except sqlite3.OperationalError:
                pass
            else:
                raise AssertionError("Injected publication failure did not propagate")
        state = inspect_index(temporary_settings)
        assert state["active_generation_id"] == updated.generation_id
        assert len(state["retained_failed_collections"]) == 1
        report["temporary_after_failed_publication"] = trace_modes(temporary_pipeline, question)
        for trace in report["temporary_after_failed_publication"].values():
            assert trace["generation_id"] == updated.generation_id
        report["temporary_publication"] = {"first": first.model_dump(mode="json"),
                                           "updated": updated.model_dump(mode="json"), "after_failure": state,
                                           "old_pinned_readable": True, "keyword_update_verified": True}
    assert source_state(index) == before
    report["canonical_corpus_unchanged"] = True
    report["memory_after"] = memory_snapshot()
    (output / "retrieval_demo.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {output / 'retrieval_demo.json'}", flush=True)


if __name__ == "__main__":
    main()
