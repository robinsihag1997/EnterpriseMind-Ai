"""Evaluation dataset contracts, matching the authored dataset schema exactly.

A stored record is split into two parts on loading:

* ``CaseInput``: what the assistant may see (question and earlier user turns).
* ``CaseReference``: what only the scoring layer may see (reference answer, expected
  evidence, answerability and expected behaviour).

Earlier assistant messages in a conversational record are authored reference answers. They
are kept in ``CaseReference`` and never replayed as assistant history in the primary run.
"""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

Category = Literal["direct", "semantic", "exact_identifier", "multi_document", "conversational",
                   "unanswerable", "adversarial"]


class StrictModel(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class ExpectedEvidence(StrictModel):
    source: str = Field(min_length=1)
    section_id: str = Field(min_length=1)
    section_heading: str = Field(min_length=1)
    passage: str = Field(min_length=1)


class HistoryMessage(StrictModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1)


class EvaluationRecord(StrictModel):
    """One stored dataset record; unknown or missing fields are rejected."""

    question_id: str = Field(pattern=r"^NC-Q\d{3}$")
    category: Category
    question: str = Field(min_length=1)
    reference_answer: str = Field(min_length=1)
    expected_sources: list[str]
    expected_evidence: list[ExpectedEvidence]
    conversation_history: list[HistoryMessage]
    is_answerable: bool
    expected_behavior: str = Field(min_length=1)
    split: Literal["development", "test"]

    @model_validator(mode="after")
    def consistent_labels(self) -> "EvaluationRecord":
        """Check that a record's labels agree with each other; raises ValueError otherwise."""
        evidence_sources = []
        for evidence in self.expected_evidence:
            if evidence.source not in evidence_sources:
                evidence_sources.append(evidence.source)
        if sorted(evidence_sources) != sorted(self.expected_sources):
            raise ValueError(f"{self.question_id}: expected_sources do not match expected_evidence")
        if self.is_answerable and not self.expected_evidence:
            raise ValueError(f"{self.question_id}: an answerable case needs expected evidence")
        if not self.is_answerable and self.expected_evidence:
            raise ValueError(f"{self.question_id}: an unanswerable case must not list expected evidence")
        if self.category == "conversational" and not self.conversation_history:
            raise ValueError(f"{self.question_id}: a conversational case needs conversation history")
        return self


class CaseInput(StrictModel):
    """Assistant-facing part of a case: no reference answer, evidence or labels."""

    question_id: str
    category: Category
    question: str
    prior_user_turns: tuple[str, ...] = ()


class CaseReference(StrictModel):
    """Scoring-only part of a case."""

    question_id: str
    category: Category
    question: str
    prior_user_turns: tuple[str, ...] = ()
    reference_answer: str
    expected_sources: tuple[str, ...]
    expected_evidence: tuple[ExpectedEvidence, ...]
    is_answerable: bool
    expected_behavior: str
    # Authored assistant replies from the record; used only for a labelled oracle diagnostic.
    reference_history_answers: tuple[str, ...] = ()


def split_record(record: EvaluationRecord) -> tuple[CaseInput, CaseReference]:
    """Separate assistant input from scoring references."""
    user_turns = []
    assistant_turns = []
    for message in record.conversation_history:
        if message.role == "user":
            user_turns.append(message.content)
        else:
            assistant_turns.append(message.content)
    case_input = CaseInput(question_id=record.question_id, category=record.category, question=record.question,
                           prior_user_turns=tuple(user_turns))
    reference = CaseReference(question_id=record.question_id, category=record.category, question=record.question,
                              prior_user_turns=tuple(user_turns), reference_answer=record.reference_answer,
                              expected_sources=tuple(record.expected_sources),
                              expected_evidence=tuple(record.expected_evidence),
                              is_answerable=record.is_answerable, expected_behavior=record.expected_behavior,
                              reference_history_answers=tuple(assistant_turns))
    return case_input, reference
