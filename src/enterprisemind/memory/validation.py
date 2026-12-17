"""Generic checks on the LLM's rewritten search question(s).

The LLM decides what the user means. Python only checks facts that a rewrite must never change:
the numbers (with their units) and a negation such as "not". It does not judge wording or topics.
"""

from decimal import Decimal
import re

from enterprisemind.core.numbers import UNITS, quantities

NEGATION = re.compile(r"\b(?:not|no|never|without|cannot|neither|nor)\b|n't", re.IGNORECASE)


class RewriteValidationError(ValueError):
    """The rewrite changed a number or a negation; the message is a reason code."""


def has_words(message: str) -> bool:
    """Reject input made only of symbols; the LLM decides whether the words make sense."""
    return any(character.isalnum() for character in message)


def numbers_in(text: str, *, count_word_one: bool = False) -> set[Decimal]:
    """Numbers in one form: "1,000", "1000" and "one thousand" are equal.

    The word "one" is usually not a number ("one of the policies"), so it counts only when asked.
    """
    values = set()
    for quantity in quantities(text):
        if count_word_one or not quantity.is_word_one:
            values.add(quantity.value)
    return values


def numbers_with_units(text: str) -> set[tuple[Decimal, str]]:
    """Pairs such as (700, "INR") or (3, "day"), so "3 days" cannot become "3 months"."""
    pairs = set()
    for quantity in quantities(text):
        if quantity.unit is not None:
            pairs.add((quantity.value, UNITS[quantity.unit]))
    return pairs


def check_rewrite(question: str, search_questions: list[str], earlier_questions: list[str]) -> None:
    """Raise RewriteValidationError if the search questions changed a number, a unit or a negation.

    Numbers may come from the user's question or, for a follow-up, from earlier questions.
    """
    rewrite = "\n".join(search_questions)
    allowed_text = "\n".join([question, *earlier_questions])

    if not numbers_in(rewrite) <= numbers_in(allowed_text, count_word_one=True):
        raise RewriteValidationError("number_not_from_user")
    if not numbers_in(question) <= numbers_in(rewrite, count_word_one=True):
        raise RewriteValidationError("dropped_number")
    if not numbers_with_units(question) <= numbers_with_units(rewrite):
        raise RewriteValidationError("changed_number_unit")
    if NEGATION.search(question) and not NEGATION.search(rewrite):
        raise RewriteValidationError("dropped_negation")
