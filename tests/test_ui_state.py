"""Offline Module 7 per-browser state and presentation-data tests (no Streamlit runtime)."""

from pathlib import Path
import threading

import pytest

from enterprisemind.core.config import MemorySettings
from enterprisemind.generation.models import EvidenceSource, SourceCitation
from enterprisemind.memory.store import UnknownSessionError
from enterprisemind.pipelines.indexing import build_index
from enterprisemind.ui.diagnostics import (NOT_REPORTED, citation_details, citation_title, diagnostic_rows,
                                          error_category, escape_markdown, format_seconds,
                                          read_knowledge_base_status,
                                          retrieved_rows)
from enterprisemind.ui.state import (EXPIRED_NOTICE, MAX_DISPLAYED_EXCHANGES, STATE_KEY, BrowserConversation,
                                    ask_question, get_browser_conversation, reset_conversation)
from fakes import FakeEmbeddingProvider, corpus_copy, index_settings, policy_hit
from ui_fakes import answer_json, make_services, rewrite_json


def new_conversation(services) -> BrowserConversation:
    return get_browser_conversation({}, services.memory)


def ask(services, conversation: BrowserConversation, question: str, mode: str = "reranked"):
    return ask_question(conversation, services.conversation, services.memory, question, mode)


def test_each_browser_state_gets_its_own_server_generated_session(tmp_path: Path) -> None:
    services, _, _ = make_services(tmp_path)
    first_state: dict = {}
    second_state: dict = {}
    first = get_browser_conversation(first_state, services.memory)
    second = get_browser_conversation(second_state, services.memory)
    assert first.session_id != second.session_id and len(first.session_id) == 32
    assert get_browser_conversation(first_state, services.memory) is first  # reruns reuse it
    assert first_state[STATE_KEY] is first and services.memory.session_count() == 2


def test_question_runs_once_and_result_keeps_its_own_citations(tmp_path: Path) -> None:
    services, provider, retriever = make_services(tmp_path, answers=[answer_json()])
    conversation = new_conversation(services)
    exchange = ask(services, conversation, "What is the minimum password length?", "hybrid")
    assert exchange is not None and conversation.exchanges == [exchange]
    assert retriever.calls == [("What is the minimum password length?", "hybrid")]
    assert len(provider.calls_for("RouterDraft")) == 1 and len(provider.calls_for("AnswerDraft")) == 1
    assert exchange.ui_elapsed_seconds >= 0
    citation = exchange.result.answer.citations[0]
    assert citation.source.generation_id == "generation-1" and citation.label == "E1"


def test_reset_clears_only_this_browser_conversation_and_memory(tmp_path: Path) -> None:
    services, _, _ = make_services(tmp_path, answers=[answer_json(), answer_json()])
    mine, other = new_conversation(services), new_conversation(services)
    ask(services, mine, "What is the minimum password length?")
    ask(services, other, "What is the minimum password length?")
    session_id = mine.session_id
    reset_conversation(mine, services.memory)
    assert mine.exchanges == [] and mine.revision == 1 and mine.session_id == session_id
    assert services.memory.history(session_id) == ()
    assert len(other.exchanges) == 1 and len(services.memory.history(other.session_id)) == 1
    assert services.closed is False  # reset never closes shared providers


def test_stale_result_after_reset_is_not_appended(tmp_path: Path) -> None:
    """M6-10: a request that finishes after its conversation was reset is discarded."""
    services, _, _ = make_services(tmp_path, answers=[answer_json()])
    conversation = new_conversation(services)
    real_ask = services.conversation.ask

    class ResetDuringRequest:
        def ask(self, session_id: str, question: str, mode: str):
            result = real_ask(session_id, question, mode)
            reset_conversation(conversation, services.memory)  # user pressed reset meanwhile
            return result

    exchange = ask_question(conversation, ResetDuringRequest(), services.memory, "Password length?", "reranked")
    assert exchange is None and conversation.exchanges == [] and conversation.revision == 1
    assert services.memory.history(conversation.session_id) == ()  # the epoch also blocked the commit


def test_stale_result_from_another_thread_after_replacement_is_not_appended(tmp_path: Path) -> None:
    services, _, _ = make_services(tmp_path, answers=[answer_json()])
    conversation = new_conversation(services)
    started, release = threading.Event(), threading.Event()
    real_ask = services.conversation.ask

    class SlowAsker:
        def ask(self, session_id: str, question: str, mode: str):
            started.set()
            release.wait(timeout=2)
            return real_ask(session_id, question, mode)

    outcome: list = []
    worker = threading.Thread(target=lambda: outcome.append(
        ask_question(conversation, SlowAsker(), services.memory, "Password length?", "reranked")))
    worker.start()
    started.wait(timeout=2)
    reset_conversation(conversation, services.memory)
    release.set()
    worker.join(timeout=2)
    assert outcome == [None] and conversation.exchanges == []


def test_evicted_session_starts_fresh_with_notice_and_never_reuses_id(tmp_path: Path) -> None:
    """M6-11: an idle session released by the LRU store is replaced, not silently continued."""
    services, provider, _ = make_services(tmp_path, answers=[answer_json()])
    conversation = new_conversation(services)
    ask(services, conversation, "What is the minimum password length?")
    old_id = conversation.session_id
    services.memory.delete_session(old_id)
    exchange = ask(services, conversation, "Is it mandatory for contractors?")
    assert exchange is None and conversation.notice == EXPIRED_NOTICE
    assert conversation.exchanges == [] and conversation.session_id != old_id and conversation.revision == 1
    assert services.memory.history(conversation.session_id) == ()
    assert len(provider.calls) == 2  # first question's routing + answer; the expired one made no call
    with pytest.raises(UnknownSessionError):
        services.memory.history(old_id)


def test_lru_eviction_by_other_browsers_is_detected(tmp_path: Path) -> None:
    services, _, _ = make_services(tmp_path, answers=[answer_json()], memory=MemorySettings(max_sessions=2))
    idle = new_conversation(services)
    new_conversation(services)
    new_conversation(services)  # releases the least recently used (idle) session
    assert ask(services, idle, "What is the minimum password length?") is None
    assert idle.notice == EXPIRED_NOTICE


def test_reset_after_eviction_creates_a_new_session(tmp_path: Path) -> None:
    services, _, _ = make_services(tmp_path)
    conversation = new_conversation(services)
    old_id = conversation.session_id
    services.memory.delete_session(old_id)
    reset_conversation(conversation, services.memory)
    assert conversation.session_id != old_id and services.memory.history(conversation.session_id) == ()


@pytest.mark.parametrize("question", ["   ", "x" * 2001])
def test_invalid_or_oversized_question_sets_notice_without_any_model_call(tmp_path: Path, question: str) -> None:
    services, provider, retriever = make_services(tmp_path)
    conversation = new_conversation(services)
    assert ask(services, conversation, question) is None
    assert conversation.notice and conversation.exchanges == []
    assert provider.calls == [] and retriever.calls == []


def test_displayed_transcript_is_bounded_but_memory_window_is_separate(tmp_path: Path) -> None:
    total = MAX_DISPLAYED_EXCHANGES + 2
    rewrites = [rewrite_json("unchanged", "q", "")] * (total - 1)
    services, _, _ = make_services(tmp_path, rewrites=rewrites, answers=[answer_json()] * total)
    conversation = new_conversation(services)
    for index in range(total):
        ask(services, conversation, f"What is the minimum password length, version {index}?")
    assert len(conversation.exchanges) == MAX_DISPLAYED_EXCHANGES
    assert conversation.exchanges[0].question.endswith("version 2?")
    assert len(services.memory.history(conversation.session_id)) == services.memory.settings.max_history_turns


def test_missing_optional_metadata_is_left_out_not_invented() -> None:
    source = EvidenceSource(chunk_id="c1", generation_id="generation-1", source_filename="handbook.docx",
                            source_path="policies/handbook.docx")
    citation = SourceCitation(label="E2", source=source, quotations=["Quote."])
    names = [name for name, _ in citation_details(citation)]
    assert names == ["Source file", "Index generation"]
    assert citation_title(citation) == "E2 · handbook.docx"


def test_markdown_escaping_neutralizes_links_images_and_html() -> None:
    hostile = "![x](http://evil.test/a.png) [docs](http://evil.test) <b>bold</b> *em*"
    escaped = escape_markdown(hostile)
    assert "](" not in escaped and "![" not in escaped and "<b>" not in escaped
    assert escaped.replace("\\", "") == hostile


def test_error_category_never_exposes_raw_messages() -> None:
    assert error_category("GenerationUnavailableError: Ollama at http://host:11434 unreachable") == \
        "GenerationUnavailableError"
    assert "11434" not in error_category("connect failed at http://host:11434")
    assert error_category(None) == "none"


def test_diagnostics_report_actual_values_and_not_reported_for_absent_ones(tmp_path: Path) -> None:
    services, _, _ = make_services(tmp_path, rewrites=[rewrite_json(question="What is the minimum password length "
                                                                               "for contractors?")],
                                   answers=[answer_json(), answer_json()])
    conversation = new_conversation(services)
    ask(services, conversation, "What is the minimum password length?")
    exchange = ask(services, conversation, "Is it the same for contractors?")
    rows = {row["Item"]: row["Value"] for row in diagnostic_rows(exchange)}
    assert rows["Original question"] == "Is it the same for contractors?"
    assert rows["Effective standalone question"] == "What is the minimum password length for contractors?"
    assert rows["Outcome"] == "rewritten" and rows["Model call performed"] == "yes (1 logical call)"
    assert rows["History turns used"] == "1" and rows["Pinned index generation"] == "generation-1"
    assert rows["Routing prompt / output (all calls)"] == "50 / 10"
    assert rows["Answer prompt / output (all attempts)"] == "100 / 40"
    assert rows["HTTP attempts"] == "1" and "after request lock acquired" in " ".join(rows)
    assert rows["Detected intent"] == "policy_question" and rows["History required"] == "yes"
    assert rows["Confidence"] == "0.90 (model-reported, uncalibrated)" and rows["Relevant turn IDs"] == "1"
    assert rows["Logical routing calls"] == "1" and rows["More history requested"] == "no"
    assert rows["Turns supplied initially"] == "1" and rows["Turns supplied after expansion"] == "none"
    assert rows["Selected route"] == "grounded answering (retrieval)"
    first_rows = {row["Item"]: row["Value"] for row in diagnostic_rows(conversation.exchanges[0])}
    # The first question is routed too (intent detection) but needs no history.
    assert first_rows["History required"] == "no" and first_rows["Turns supplied initially"] == "0"
    assert first_rows["Routing prompt / output (all calls)"] == "50 / 10"


def test_retrieved_rows_keep_score_types_separate_and_rank_order(tmp_path: Path) -> None:
    hits = [policy_hit("occurrence-1"), policy_hit("occurrence-2", text="MFA is mandatory.", page_number=3)]
    services, _, _ = make_services(tmp_path, answers=[answer_json()], hits=hits)
    exchange = ask(services, new_conversation(services), "What is the minimum password length?")
    rows = retrieved_rows(exchange.result.answer)
    assert [row["Rank"] for row in rows] == [1, 2]
    assert rows[0]["Cited"] == "yes" and rows[1]["Cited"] == "no"
    assert rows[0]["Semantic"] == 0.8 and rows[0]["RRF"] is None and rows[0]["Location"] == "S1 · p. 2"
    assert "confidence" not in " ".join(rows[0])


def test_knowledge_base_status_reads_real_metadata_without_creating_files(tmp_path: Path) -> None:
    settings = index_settings(tmp_path, corpus_copy(tmp_path))
    missing = read_knowledge_base_status(settings)
    assert missing.available is False and not settings.storage.metadata_db.exists()
    report = build_index(settings, FakeEmbeddingProvider())
    status = read_knowledge_base_status(settings)
    assert status.available and status.generation_id == report.generation_id
    assert status.documents == report.document_count and status.chunks == report.occurrence_count


def test_knowledge_base_status_reports_unreadable_metadata(tmp_path: Path) -> None:
    settings = index_settings(tmp_path, corpus_copy(tmp_path))
    settings.storage.metadata_db.parent.mkdir(parents=True)
    settings.storage.metadata_db.write_bytes(b"not a sqlite database")
    status = read_knowledge_base_status(settings)
    assert status.available is False and status.message == "Index metadata could not be read."


def test_missing_timings_are_not_reported_rather_than_zero() -> None:
    assert format_seconds(None) == NOT_REPORTED and format_seconds(1.234) == "1.23 s"
