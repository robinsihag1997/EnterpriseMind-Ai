"""Deterministic comparison of claims with their cited passages; no model call.

Two kinds of finding:

* Errors are specific enough to reject a draft: a number or date found neither in the cited
  passages nor in the question, a value whose time/currency/percent unit changed, and a
  claim that repeats a cited sentence word for word except for its negation.
* Observations are only recorded: derived numbers, and numbers or dates that are
  in a quotation but not in the answer. Omitting them is often correct.

A claim without findings can still be wrong or incomplete. These checks know nothing about
policies, employee roles or the meaning of a sentence.
"""

from decimal import Decimal
import re

from enterprisemind.core.numbers import Quantity, UNITS, quantities

from enterprisemind.generation.models import Claim, ConsistencyFinding, EvidenceItem, PreparedContext

ERROR_CODES = ("unsupported_number", "unsupported_date", "inconsistent_unit", "negation_mismatch")

MONTHS = ("january", "february", "march", "april", "may", "june", "july", "august", "september",
          "october", "november", "december")
NEGATIONS = {"not", "never", "cannot"}
# Words that only carry the negation ("do not receive" / "receive").
NEGATION_AUXILIARIES = {"do", "does", "did"}
MIN_WORDS_FOR_NEGATION_MATCH = 4

# Month names must be capitalized: "2 may apply" is not a date.
_MONTH_PATTERN = "|".join(month.capitalize() for month in MONTHS)
DAY_MONTH = re.compile(rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+({_MONTH_PATTERN})\b")
MONTH_DAY = re.compile(rf"\b({_MONTH_PATTERN})\s+(\d{{1,2}})(?:st|nd|rd|th)?\b")
# Section and policy identifiers ("S5", "NC-HR-LEAVE-002") are names, not amounts.
IDENTIFIER = re.compile(r"\b[A-Z]\d+\b|\b[A-Z]+(?:-[A-Z0-9]+)+\b")
LIST_MARKER = re.compile(r"^\s*\(?\d{1,2}[.)]\s+")


def _dates(text: str) -> tuple[set[tuple[int, str]], str]:
    """Day-month pairs, plus the text without dates and identifiers, whose digits are not amounts."""
    text = IDENTIFIER.sub(" ", text)
    found = set()
    for day, month in DAY_MONTH.findall(text):
        found.add((int(day), month.lower()))
    remaining = DAY_MONTH.sub(" ", text)
    for month, day in MONTH_DAY.findall(remaining):
        found.add((int(day), month.lower()))
    return found, MONTH_DAY.sub(" ", remaining)


def _same_amount(claimed: Quantity, source: Quantity) -> bool:
    """Equal values in the same dimension: 60 minutes = 1 hour, 12 months = 1 year."""
    if claimed.unit is None or source.unit is None:
        return False
    claimed_dimension, claimed_size = UNITS[claimed.unit]
    source_dimension, source_size = UNITS[source.unit]
    return claimed_dimension == source_dimension and claimed.value * claimed_size == source.value * source_size


def _is_derived(value: Decimal, sources: list[Quantity]) -> bool:
    """True when one elementary operation on two source numbers gives the (nonzero) value."""
    if value == 0:
        return False
    for first_index, first in enumerate(sources):
        for second_index, second in enumerate(sources):
            if first_index == second_index:
                continue
            if value in (first.value + second.value, first.value - second.value, first.value * second.value):
                return True
            if second.value and value * second.value == first.value:
                return True
    return False


def _check_quantity(claimed: Quantity, sources: list[Quantity]) -> str | None:
    """Return a finding code for a number in a claim, or None when the sources state it.

    A number computable from source numbers is reported as derived rather than unsupported.
    """
    if any(_same_amount(claimed, source) for source in sources):
        return None
    same_value = [source for source in sources if source.value == claimed.value]
    if same_value:
        if claimed.unit is None or any(source.unit is None for source in same_value):
            return None
        return "inconsistent_unit"
    if claimed.is_word_one:
        return None
    if _is_derived(claimed.value, sources):
        return "derived_number"
    return "unsupported_number"


def _words(text: str) -> list[str]:
    expanded = re.sub(r"can['’]t\b", "can not", text.lower())
    expanded = re.sub(r"n['’]t\b", " not", expanded).replace("cannot", "can not")
    return re.findall(r"[^\W_]+", expanded)


def _without_negation(words: list[str]) -> tuple[list[str], list[int]]:
    """Content words and, for each negation, the index of the content word it precedes."""
    content = []
    negation_positions = []
    for word in words:
        if word in NEGATIONS:
            negation_positions.append(len(content))
        elif word not in NEGATION_AUXILIARIES:
            content.append(word)
    return content, negation_positions


def _sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.;!?])\s+", " ".join(text.split()))
    return [part for part in parts if part]


def _negation_changed(claim_text: str, passages: list[str]) -> bool:
    """Only word-for-word repetitions are compared; any agreeing sentence clears the claim."""
    claim_words, claim_negations = _without_negation(_words(claim_text))
    length = len(claim_words)
    if length < MIN_WORDS_FOR_NEGATION_MATCH:
        return False
    changed = False
    for passage in passages:
        for sentence in _sentences(passage):
            source_words, source_negations = _without_negation(_words(sentence))
            for start in range(len(source_words) - length + 1):
                if source_words[start:start + length] != claim_words:
                    continue
                inside = [place - start for place in source_negations if start <= place < start + length]
                if bool(inside) == bool(claim_negations):
                    return False
                changed = True
    return changed


def _number_text(value: Decimal) -> str:
    return format(value.normalize(), "f")


def _claim_findings(number: int, claim: Claim, evidence: dict[str, EvidenceItem],
                    question: str) -> list[ConsistencyFinding]:
    """Compare the dates, numbers and negation in one claim with its cited evidence.

    Numbers that appear in the question also count as sources, because the user supplied them.
    """
    items = []
    for label in dict.fromkeys(support.label for support in claim.evidence):
        items.append(evidence[label])
    claim_dates, claim_rest = _dates(LIST_MARKER.sub("", claim.text))
    source_dates: set[tuple[int, str]] = set()
    source_quantities: list[Quantity] = []
    for text in [item.text for item in items] + [question]:
        dates, remaining = _dates(text)
        source_dates |= dates
        source_quantities.extend(quantities(remaining))
    question_has_date = bool(_dates(question)[0])

    findings = []
    for day, month in sorted(claim_dates - source_dates):
        # A date in the question may legitimately be moved by a rule ("within 15 days").
        code = "derived_date" if question_has_date else "unsupported_date"
        findings.append(ConsistencyFinding(code=code, claim_number=number, detail=f"{day} {month}"))
    for quantity in quantities(claim_rest):
        code = _check_quantity(quantity, source_quantities)
        if code is not None:
            findings.append(ConsistencyFinding(code=code, claim_number=number, detail=_number_text(quantity.value)))
    if _negation_changed(claim.text, [item.text for item in items]):
        findings.append(ConsistencyFinding(code="negation_mismatch", claim_number=number, detail="cited sentence"))
    return findings


def _omission_findings(claims: list[Claim]) -> list[ConsistencyFinding]:
    """Quoted numbers and dates that no claim communicates (observation only)."""
    answer_text = " . ".join(claim.text for claim in claims)
    answer_dates, answer_rest = _dates(answer_text)
    answer_values = {quantity.value for quantity in quantities(answer_rest)}
    findings = []
    seen = set()
    for number, claim in enumerate(claims, start=1):
        for support in claim.evidence:
            quote_dates, quote_rest = _dates(support.quote)
            details = []
            for day, month in sorted(quote_dates - answer_dates):
                details.append(("quoted_date_not_stated", f"{day} {month}"))
            for quantity in quantities(quote_rest):
                if quantity.value not in answer_values and not quantity.is_word_one:
                    details.append(("quoted_number_not_stated", _number_text(quantity.value)))
            for code, detail in details:
                if (code, detail) not in seen:
                    seen.add((code, detail))
                    findings.append(ConsistencyFinding(code=code, claim_number=number, detail=detail))
    return findings


def check_consistency(claims: list[Claim], context: PreparedContext, question: str) -> list[ConsistencyFinding]:
    """All findings for claims whose labels were already resolved against ``context``."""
    evidence = {item.label: item for item in context.evidence}
    findings = []
    for number, claim in enumerate(claims, start=1):
        findings.extend(_claim_findings(number, claim, evidence, question))
    return findings + _omission_findings(claims)


def first_error(findings: list[ConsistencyFinding]) -> str | None:
    for finding in findings:
        if finding.code in ERROR_CODES:
            return finding.code
    return None


def has_unseen_number(text: str, allowed_texts: list[str]) -> bool:
    """True when ``text`` contains a number or date found in none of the allowed texts."""
    dates, remaining = _dates(text)
    allowed_dates: set[tuple[int, str]] = set()
    allowed_values = set()
    for allowed in allowed_texts:
        more_dates, rest = _dates(allowed)
        allowed_dates |= more_dates
        for quantity in quantities(rest):
            allowed_values.add(quantity.value)
    if dates - allowed_dates:
        return True
    for quantity in quantities(remaining):
        if quantity.value not in allowed_values and not quantity.is_word_one:
            return True
    return False
