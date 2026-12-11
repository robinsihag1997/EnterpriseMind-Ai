"""Deterministic checks applied to the router's model output before Python acts on it.

The checks are partial: they catch dropped numbers, identifiers or negation, numbers the
user never wrote, citation markers, invented file names and employee groups the user did
not ask about. They cannot prove that a rewritten question means exactly what the user meant.
"""

import re

from .models import ConversationTurn
from .query_understanding import independent_question, meaningful_input, topic_words

NUMBER_PATTERN = re.compile(r"\d+(?:[.,]\d+)*")
IDENTIFIER_PATTERN = re.compile(r"\b[A-Z]{2,}(?:-[A-Z0-9]+)+\b")
CITATION_MARKER_PATTERN = re.compile(r"\[E[^\]]*\]", re.IGNORECASE)
FILENAME_PATTERN = re.compile(r"\b[\w.-]+\.(?:pdf|docx|txt)\b", re.IGNORECASE)
NEGATION_PATTERN = re.compile(r"\b(?:not|no|never|without|cannot|neither|nor)\b|n't", re.IGNORECASE)
# Employee groups that change which rule applies. A rewrite may only name groups the user named.
EMPLOYEE_GROUP_PATTERN = re.compile(
    r"\b(interns?|trainees?|apprentices?|contractors?|consultants?|freelancers?|full[- ]time|part[- ]time|"
    r"permanent|temporary|probation(?:ary|ers?)?|managers?|executives?|new (?:joiners?|hires?))\b",
    re.IGNORECASE)
# Words that point back into the conversation. A question containing one is never treated as
# self-contained for the original-question fallback, because its meaning depends on history.
REFERENCE_PATTERN = re.compile(
    r"\b(?:it|its|this|that|these|those|they|them|their|theirs|he|she|him|her|same|such|above|previous|"
    r"earlier|mentioned|former|latter|also|too|else|one)\b|^\s*(?:what|how)\s+about\b|^\s*(?:and|but|so|or)\b",
    re.IGNORECASE)
# Explicit back-references that must not survive in a rewritten question: if they remain, the
# model copied the reference instead of resolving it.
UNRESOLVED_REWRITE_PATTERN = re.compile(
    r"\b(?:earlier|previous(?:ly)?|mentioned|discussed|above|aforementioned|former|latter)\b", re.IGNORECASE)
# A leading "What about" is unresolved only if the rewrite adds no subject the latest message
# lacked: "What about carry forward of earned leave?" is resolved, "What about interns?" is not.
ELLIPSIS_REWRITE_PATTERN = re.compile(r"^\s*(?:what|how)\s+about\b", re.IGNORECASE)
UNRESOLVED_REFERENCE = "unresolved_reference_in_rewrite"
UNSAFE_CLARIFICATION_PATTERN = re.compile(r"https?://|www\.|[<>\[\]`]", re.IGNORECASE)
MAX_CLARIFICATION_CHARACTERS = 300
MAX_OPTION_CHARACTERS = 80
MAX_CLARIFICATION_OPTIONS = 4
CONTENT_WORD_PATTERN = re.compile(r"[a-z]{4,}")


class RewriteValidationError(ValueError):
    """The model's draft parsed correctly but is unsafe to act on; the message is a reason code."""


def _numbers(text: str) -> set[str]:
    """Numbers with thousands separators removed, so 1,000 and 1000 compare equal."""
    found = set()
    for match in NUMBER_PATTERN.findall(text):
        found.add(match.replace(",", ""))
    return found


def employee_groups(text: str) -> set[str]:
    """Normalized group names: 'Interns' -> 'intern', 'full time' -> 'full-time', 'probationary' -> 'probation'."""
    groups = set()
    for match in EMPLOYEE_GROUP_PATTERN.findall(text):
        name = match.lower().replace(" ", "-")
        if name.startswith("probation"):
            name = "probation"
        elif name.endswith("s") and not name.endswith("-time"):
            name = name[:-1]
        groups.add(name)
    return groups


def _user_text(question: str, history: tuple[ConversationTurn, ...]) -> str:
    """Text the user actually supplied (earlier resolved questions were validated the same way)."""
    parts = [question]
    for turn in history:
        parts.append(turn.original_question)
        parts.append(turn.standalone_question)
    return "\n".join(parts)


def _check_employee_groups(rewritten: str, question: str, relevant: tuple[ConversationTurn, ...]) -> None:
    """If the latest message names a group, it replaces earlier groups; otherwise groups come from relevant turns."""
    rewrite_groups = employee_groups(rewritten)
    latest_groups = employee_groups(question)
    if latest_groups:
        allowed = latest_groups
    else:
        allowed = employee_groups(_user_text("", relevant))
    if not rewrite_groups.issubset(allowed):
        raise RewriteValidationError("unsupported_employee_group")


def validate_rewritten_question(rewritten: str, question: str, history: tuple[ConversationTurn, ...],
                                max_question_bytes: int, *, relevant: tuple[ConversationTurn, ...] = (),
                                preserve_request: bool = True, latest_question: str | None = None) -> str:
    """Return the cleaned rewrite or raise RewriteValidationError with a short reason code.

    ``history`` is every turn shown to the model; ``relevant`` is the subset the model said
    the question depends on.
    """
    text = rewritten.strip()
    if not text:
        raise RewriteValidationError("empty_rewritten_question")
    if len(text.encode("utf-8")) > max_question_bytes:
        raise RewriteValidationError("rewritten_question_too_long")
    if CITATION_MARKER_PATTERN.search(text):
        raise RewriteValidationError("citation_marker_in_rewrite")
    user_text = _user_text(question, relevant)
    for filename in FILENAME_PATTERN.findall(text):
        if filename.casefold() not in user_text.casefold():
            raise RewriteValidationError("unsupported_filename_in_rewrite")
    if preserve_request and not _numbers(question).issubset(_numbers(text)):
        raise RewriteValidationError("dropped_number")
    if not _numbers(text).issubset(_numbers(user_text)):
        # Values stated only by the assistant must not become search constraints.
        raise RewriteValidationError("number_not_from_user")
    for identifier in IDENTIFIER_PATTERN.findall(question):
        if preserve_request and identifier not in text:
            raise RewriteValidationError("dropped_identifier")
    for identifier in IDENTIFIER_PATTERN.findall(text):
        if identifier not in user_text:
            raise RewriteValidationError("unsupported_identifier")
    if preserve_request and NEGATION_PATTERN.search(question) and not NEGATION_PATTERN.search(text):
        raise RewriteValidationError("dropped_negation")
    if UNRESOLVED_REWRITE_PATTERN.search(text):
        raise RewriteValidationError(UNRESOLVED_REFERENCE)
    reference_question = question if latest_question is None else latest_question
    if ELLIPSIS_REWRITE_PATTERN.search(text) and topic_words(text) <= topic_words(reference_question):
        raise RewriteValidationError(UNRESOLVED_REFERENCE)
    group_question = question if latest_question is None else latest_question
    _check_employee_groups(text, group_question, relevant)
    if preserve_request and not employee_groups(group_question).issubset(employee_groups(text)):
        raise RewriteValidationError("dropped_employee_group")
    return text


def is_self_contained(question: str) -> bool:
    """Allow named topics, including 'what about insurance', while retaining reference guards."""
    return meaningful_input(question) and independent_question(question)


def safe_clarification(text: str | None, question: str, history: tuple[ConversationTurn, ...]) -> str | None:
    """Return model clarification text that is safe to show, or None to use a fixed message.

    The router sees only this session's own questions, so its clarification cannot carry
    another user's data. It is still model text: links, markup, citation markers and file
    names the user never typed are refused, and the UI shows it as plain text.
    """
    if text is None:
        return None
    cleaned = " ".join(text.split())
    if not cleaned or len(cleaned) > MAX_CLARIFICATION_CHARACTERS:
        return None
    if UNSAFE_CLARIFICATION_PATTERN.search(cleaned) or CITATION_MARKER_PATTERN.search(cleaned):
        return None
    user_text = _user_text(question, history).casefold()
    for filename in FILENAME_PATTERN.findall(cleaned):
        if filename.casefold() not in user_text:
            return None
    return cleaned


def _content_words(text: str) -> set[str]:
    """Lower-case words of four or more letters; short words carry too little topic meaning."""
    return set(CONTENT_WORD_PATTERN.findall(text.casefold()))


def supported_options(options: list[str], question: str, history: tuple[ConversationTurn, ...],
                      context_text: str = "") -> list[str]:
    """Keep only safe, short, distinct options that share a topic word with the user's own text.

    ``context_text`` adds text the user wrote outside the supplied turns, such as the original
    question of a pending clarification. An option with no word from that text is treated as
    an invented topic and dropped, so the choices never suggest something the conversation
    does not support.
    """
    context_words = _content_words(_user_text(question, history) + "\n" + context_text)
    kept: list[str] = []
    seen: set[str] = set()
    for option in options:
        cleaned = safe_clarification(option, question, history)
        if cleaned is None or len(cleaned) > MAX_OPTION_CHARACTERS:
            continue
        key = cleaned.casefold()
        if key in seen or not (_content_words(cleaned) & context_words):
            continue
        seen.add(key)
        kept.append(cleaned)
        if len(kept) == MAX_CLARIFICATION_OPTIONS:
            break
    return kept
