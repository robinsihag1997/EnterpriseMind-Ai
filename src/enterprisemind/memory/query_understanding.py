"""Language-only fallbacks; topic understanding belongs to the router LLM."""

import re

WORDS = re.compile(r"[^\W\d_]+", re.UNICODE)
HARD_REFERENCE = re.compile(r"\b(it|its|they|them|their|theirs|this|those|these|that|same|earlier|previous|former|latter|above|mentioned|he|she|him|her)\b", re.I)
ELLIPSIS = re.compile(r"^\s*(?:(?:what|how)\s+about|and|but|so|or)\b", re.I)
AVAILABILITY = re.compile(r"\b(?:available|accessible)\b|\b(?:you|we)\s+(?:have|offer|hold|provide)\b", re.I)
INVENTORY_QUESTION = re.compile(
    r"\b(?:what|which)\s+(?:(?:kinds?|types?)\s+of\s+)?(?:documents|policies|files|topics|resources)\b", re.I)
COMBINED_REQUEST = re.compile(r"\b(?:and|also|but)\b|[;?].*\w", re.I)
COLLECTION_COMMAND = re.compile(
    r"\b(?:list|browse|show|view)\s+(?:(?:me|us|the|all|your|available|published)\s+)*"
    r"(?:documents|policies|files|topics|resources)\s*[?.!]*\s*$", re.I)


def meaningful_input(question: str) -> bool:
    """Reject empty symbol input only; the LLM decides whether words or acronyms make sense."""
    return any(character.isalnum() for character in question)


def independent_question(question: str) -> bool:
    if HARD_REFERENCE.search(question):
        return False
    if ELLIPSIS.search(question):
        return False  # The LLM can identify a self-contained named topic; fallback must not guess.
    return bool(WORDS.search(question))


def requests_available_documents(question: str) -> bool:
    """Recognize explicit collection-availability grammar, never company subjects or facts.

    Other discovery wording remains the LLM's responsibility. Specific content questions
    do not become inventory requests merely because they contain a document noun.
    """
    if COMBINED_REQUEST.search(question):
        return False  # Let the router preserve mixed requests instead of swallowing a content question.
    availability_request = bool(INVENTORY_QUESTION.search(question) and AVAILABILITY.search(question))
    collection_command = bool(COLLECTION_COMMAND.search(question))
    return (availability_request or collection_command) and independent_question(question)


# Generic English function and question words only: no company subjects or synonyms.
FUNCTION_WORDS = frozenset("""
a about above after again all also am an and any are as at be been being both but by can could did do
does doing done for from get gets getting give got had has have having he her here hers him his how i
if in into is it its just know let like many may me might more most much must my need no nor not now of off
on one only or other our out over per please same say says shall she should so some such tell than that
the their them then there these they this those through to too under up us very want was way we were
what when where which while who whom whose why will with within would yes you your yours
hi hello hey thanks thank ok okay kindly
""".split())
WORD_PATTERN = re.compile(r"[^\W\d_]{2,}", re.UNICODE)
# Places where a user separates independently requested subjects. Over-splitting is harmless:
# the count is only an upper bound on how many questions a request may become.
SEGMENT_SEPARATOR = re.compile(r"[,;?!\n&/+]|\b(?:and|also|plus|or|as well as|along with)\b", re.I)


def _normalized_word(word: str) -> str:
    """Lower case without a simple plural ending, so 'Holidays' and 'holiday' compare equal."""
    lowered = word.casefold()
    if len(lowered) > 4 and lowered.endswith("ies"):
        return lowered[:-3] + "y"
    if len(lowered) > 3 and lowered.endswith("s") and not lowered.endswith("ss"):
        return lowered[:-1]
    return lowered


def topic_words(text: str) -> set[str]:
    """Normalized words that can carry a subject; function words and references are ignored."""
    words = set()
    for match in WORD_PATTERN.findall(text):
        normalized = _normalized_word(match)
        if normalized not in FUNCTION_WORDS and match.casefold() not in FUNCTION_WORDS:
            words.add(normalized)
    return words


def requested_segments(text: str) -> list[set[str]]:
    """Topic words of each part the user separated with a list or coordination marker."""
    segments = []
    for part in SEGMENT_SEPARATOR.split(text):
        words = topic_words(part)
        if words:
            segments.append(words)
    return segments
