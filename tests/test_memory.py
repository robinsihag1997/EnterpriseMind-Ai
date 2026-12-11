"""Offline memory store and memory settings contracts (routing tests live in test_router.py)."""

import json

import pydantic
import pytest

from enterprisemind.core.config import MemorySettings, load_memory_settings
from enterprisemind.generation.models import AnswerResult, Claim, Support
from enterprisemind.memory.models import ConversationTurn
from enterprisemind.memory.store import INSUFFICIENT_HISTORY_NOTE, ConversationMemoryStore, UnknownSessionError
from fakes import ROOT


def answered(text: str = "Earned leave accrues at 1.5 days per month.", question: str = "q") -> AnswerResult:
    claim = Claim(text=text, evidence=[Support(label="E1", quote="1.5 days")])
    return AnswerResult(status="answered", answer=f"{text} [E1]", claims=[claim], question=question,
                        retrieval_mode="hybrid", generation_id="generation-1", prompt_version="v")


def abstained() -> AnswerResult:
    return AnswerResult(status="insufficient_evidence", answer="The supplied company evidence is insufficient.",
                        question="q", retrieval_mode="hybrid", generation_id="generation-1", prompt_version="v")


def commit(store: ConversationMemoryStore, session_id: str, question: str = "What is earned leave?",
           answer: AnswerResult | None = None, standalone: str | None = None) -> ConversationTurn | None:
    return store.commit_turn(store.snapshot(session_id), original_question=question,
                             standalone_question=standalone or question, rewrite_outcome="not_needed",
                             answer=answer if answer is not None else answered())


def test_memory_settings_from_config_and_validation() -> None:
    settings = load_memory_settings(ROOT / "config.yaml")
    assert settings == MemorySettings(initial_history_turns=3, max_history_turns=10, max_history_expansions=1,
                                      max_history_bytes=8000, max_question_bytes=2000, rewrite_enabled=True,
                                      persistence="in_memory", max_sessions=100)
    for invalid in ({"max_history_turns": 0}, {"max_history_bytes": 3000}, {"persistence": "redis"},
                    {"rewrite_enabled": "yes"}, {"max_sessions": 0}, {"unknown": 1},
                    {"max_history_expansions": 2}, {"initial_history_turns": 11},
                    {"history_window_turns": 5, "max_history_turns": 5}):
        with pytest.raises(ValueError):
            MemorySettings(**invalid)


def test_legacy_history_window_setting_still_loads_as_max_history_turns() -> None:
    settings = MemorySettings(history_window_turns=5, max_history_bytes=4000)
    assert settings.max_history_turns == 5 and settings.initial_history_turns == 3


def test_sessions_are_isolated_and_reset_clears_only_one() -> None:
    store = ConversationMemoryStore(MemorySettings())
    first, second = store.create_session(), store.create_session()
    commit(store, first, "What is earned leave?")
    commit(store, second, "What is the password length?")
    assert [turn.original_question for turn in store.history(first)] == ["What is earned leave?"]
    assert [turn.original_question for turn in store.history(second)] == ["What is the password length?"]
    assert store.history(first)[0].session_id == first
    store.reset(first)
    assert store.history(first) == ()
    assert [turn.original_question for turn in store.history(second)] == ["What is the password length?"]


def test_history_snapshots_are_defensive_copies() -> None:
    store = ConversationMemoryStore(MemorySettings())
    session_id = store.create_session()
    commit(store, session_id)
    history = store.history(session_id)
    assert isinstance(history, tuple)
    with pytest.raises(pydantic.ValidationError):
        history[0].answer_text = "tampered"
    copied = list(history)
    copied.clear()
    snapshot = store.snapshot(session_id)
    with pytest.raises(pydantic.ValidationError):
        snapshot.turns = ()
    assert len(store.history(session_id)) == 1
    assert store.history(session_id)[0].answer_text == "Earned leave accrues at 1.5 days per month."


def test_turn_window_keeps_most_recent_complete_turns() -> None:
    store = ConversationMemoryStore(MemorySettings(initial_history_turns=2, max_history_turns=2))
    session_id = store.create_session()
    for number in range(1, 5):
        commit(store, session_id, f"Question {number}?")
    history = store.history(session_id)
    assert [turn.original_question for turn in history] == ["Question 3?", "Question 4?"]
    assert [turn.turn_index for turn in history] == [3, 4]


def test_byte_budget_drops_oldest_whole_turns_without_truncating_answers() -> None:
    settings = MemorySettings(max_history_bytes=600, max_question_bytes=300)
    store = ConversationMemoryStore(settings)
    session_id = store.create_session()
    long_answer = "A" * 200 + " end of answer."
    for number in range(1, 4):
        commit(store, session_id, f"Question {number}?", answered(long_answer))
    history = store.history(session_id)
    total = sum(turn.memory_bytes() for turn in history)
    assert total <= 600 and [turn.original_question for turn in history] == ["Question 2?", "Question 3?"]
    assert all(turn.answer_text == long_answer for turn in history)


def test_oversized_turn_is_compacted_whole_and_history_stays_bounded() -> None:
    settings = MemorySettings(max_history_bytes=400, max_question_bytes=200)
    store = ConversationMemoryStore(settings)
    session_id = store.create_session()
    commit(store, session_id, "Small question?")
    turn = commit(store, session_id, "Big question?", answered("B" * 1000))
    assert turn.answer_omitted is True and turn.answer_text == ""
    history = store.history(session_id)
    assert sum(item.memory_bytes() for item in history) <= 400
    assert history[-1].original_question == "Big question?"


def test_only_completed_turns_enter_memory_and_abstention_is_a_note() -> None:
    store = ConversationMemoryStore(MemorySettings())
    session_id = store.create_session()
    for status in ("validation_failed", "operational_error"):
        failed = AnswerResult(status=status, answer="", question="q", retrieval_mode="hybrid", prompt_version="v")
        with pytest.raises(ValueError):
            commit(store, session_id, answer=failed)
    assert store.history(session_id) == ()
    turn = commit(store, session_id, "What is the CEO salary?", abstained())
    assert turn.answer_status == "insufficient_evidence" and turn.answer_text == INSUFFICIENT_HISTORY_NOTE


def test_stored_answer_text_has_no_citation_markers() -> None:
    store = ConversationMemoryStore(MemorySettings())
    session_id = store.create_session()
    turn = commit(store, session_id)
    assert "[E1]" not in turn.answer_text and turn.answer_text.endswith("per month.")


def test_reset_or_release_during_request_discards_the_commit() -> None:
    store = ConversationMemoryStore(MemorySettings())
    session_id = store.create_session()
    before_reset = store.snapshot(session_id)
    store.reset(session_id)
    assert store.commit_turn(before_reset, original_question="q", standalone_question="q",
                             rewrite_outcome="not_needed", answer=answered()) is None
    assert store.history(session_id) == ()
    before_delete = store.snapshot(session_id)
    store.delete_session(session_id)
    assert store.commit_turn(before_delete, original_question="q", standalone_question="q",
                             rewrite_outcome="not_needed", answer=answered()) is None
    with pytest.raises(UnknownSessionError):
        store.history(session_id)


def test_session_count_is_bounded_by_releasing_least_recently_used() -> None:
    store = ConversationMemoryStore(MemorySettings(max_sessions=2))
    oldest, recent = store.create_session(), store.create_session()
    store.history(oldest)  # touching makes ``recent`` the least recently used
    newest = store.create_session()
    assert store.session_count() == 2
    store.history(oldest)
    store.history(newest)
    with pytest.raises(UnknownSessionError):
        store.history(recent)
