"""Shared English quantity reader; formatting normalization, not language understanding."""

from dataclasses import dataclass
from decimal import Decimal
import re

NUMBER_WORDS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
    "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16,
    "seventeen": 17, "eighteen": 18, "nineteen": 19, "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
    "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
}
MULTIPLIERS = {"hundred": 100, "thousand": 1_000, "lakh": 100_000, "million": 1_000_000, "crore": 10_000_000}
# Unit word -> (dimension, size in the dimension's base unit).
UNITS = {
    "minute": ("clock", 1), "hour": ("clock", 60), "day": ("clock", 1_440), "week": ("clock", 10_080),
    "month": ("calendar", 1), "year": ("calendar", 12),
    "percent": ("share", 1), "%": ("share", 1),
    "inr": ("inr", 1), "rupee": ("inr", 1), "₹": ("inr", 1),
    "usd": ("usd", 1), "dollar": ("usd", 1), "$": ("usd", 1),
}
CURRENCY_PREFIXES = ("inr", "usd", "₹", "$")
# A unit beyond one of these words belongs to another quantity ("10 holidays per year").
UNIT_SEARCH_STOPS = {"per", "a", "an", "each", "every", "of", "in", "within", "before", "after", "by", "from",
                     "for", "and", "or", "to", "until", "with", "if", "when", "than", "as", "on"}
MAX_WORDS_BEFORE_UNIT = 4
TOKEN = re.compile(r"\d+(?:,\d{2,3})*(?:\.\d+)?|[^\W\d_]+(?:['’][^\W\d_]+)?|[%₹$]|[.;:!?]")


@dataclass(frozen=True)
class Quantity:
    value: Decimal
    unit: str | None
    # "one" is often a pronoun or article, so an unmatched "one" is never an error.
    is_word_one: bool = False


def _unit_name(token: str) -> str | None:
    if token in UNITS:
        return token
    if token.endswith("s") and token[:-1] in UNITS:
        return token[:-1]
    return None


def _following_unit(tokens: list[str], start: int) -> str | None:
    """First unit within a few words, e.g. "10 consecutive working days" -> day."""
    for token in tokens[start:start + MAX_WORDS_BEFORE_UNIT]:
        unit = _unit_name(token)
        if unit is not None:
            return unit
        if token in UNIT_SEARCH_STOPS or not token.isalpha() or token in NUMBER_WORDS:
            return None
    return None


def quantities(text: str) -> list[Quantity]:
    """Numbers as digits or words, with lakh/thousand-style multipliers and a nearby unit."""
    tokens = TOKEN.findall(text.lower())
    quantities = []
    position = 0
    while position < len(tokens):
        token = tokens[position]
        start = position
        position += 1
        if token[0].isdecimal():
            value = Decimal(token.replace(",", ""))
        elif token in NUMBER_WORDS:
            value = Decimal(NUMBER_WORDS[token])
            next_value = NUMBER_WORDS.get(tokens[position], 10) if position < len(tokens) else 10
            if value >= 20 and next_value < 10:  # "twenty five"
                value += next_value
                position += 1
        else:
            continue
        is_word_one = token == "one"
        while position < len(tokens) and tokens[position] in MULTIPLIERS:
            value *= MULTIPLIERS[tokens[position]]
            is_word_one = False
            position += 1
        unit = _following_unit(tokens, position)
        if start > 0 and tokens[start - 1] in CURRENCY_PREFIXES:
            unit = tokens[start - 1]
        quantities.append(Quantity(value, unit, is_word_one))
    return quantities


