"""Request IDs and sanitized request logging with the Python standard library.

Log lines hold IDs, fixed codes, counts and timings. They never hold question, answer or
document text, or raw exception messages, because those can contain private content.
"""

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
import logging
from pathlib import Path
import traceback
import uuid

from enterprisemind.generation.models import AnswerResult
from enterprisemind.memory.models import ConversationResult
from enterprisemind.pipelines.support.failures import error_type_name

APPLICATION_LOGGER = "enterprisemind"
NO_REQUEST = "-"
LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s request=%(request_id)s %(message)s"

logger = logging.getLogger(__name__)
_current_request_id: ContextVar[str] = ContextVar("enterprisemind_request_id", default=NO_REQUEST)


class RequestIdFilter(logging.Filter):
    """Adds the current request ID, so engine warnings can be matched to their request."""

    def filter(self, record: logging.LogRecord) -> bool:
        record.request_id = _current_request_id.get()
        return True


def configure_logging(level: str) -> None:
    """Send application logs to the server console once; repeated calls only update the level."""
    application_logger = logging.getLogger(APPLICATION_LOGGER)
    application_logger.setLevel(level)
    if application_logger.handlers:
        return
    handler = logging.StreamHandler()
    handler.addFilter(RequestIdFilter())
    handler.setFormatter(logging.Formatter(LOG_FORMAT))
    application_logger.addHandler(handler)


@contextmanager
def request_context() -> Iterator[str]:
    """Create one request ID and attach it to every log line written inside the block."""
    request_id = uuid.uuid4().hex[:12]
    token = _current_request_id.set(request_id)
    try:
        yield request_id
    finally:
        _current_request_id.reset(token)


def describe_exception(error: BaseException) -> str:
    """Exception type and the last application source line; the message is left out on purpose."""
    location = "unknown location"
    for frame in traceback.extract_tb(error.__traceback__):
        path = Path(frame.filename)
        if APPLICATION_LOGGER in path.parts:
            location = f"{path.name}:{frame.lineno}"
    return f"{type(error).__name__} at {location}"


def _answers(result: ConversationResult) -> list[AnswerResult]:
    if result.sub_answers:
        return result.sub_answers
    if result.answer is not None:
        return [result.answer]
    return []


def _error_types(result: ConversationResult) -> str:
    """Distinct failure types of this request, for example ``GenerationUnavailableError``."""
    names = []
    for error in [result.rewrite.error] + [answer.error for answer in _answers(result)]:
        if error:
            names.append(error_type_name(error) or "unclassified")
    return ",".join(dict.fromkeys(names)) or "none"


def log_request(result: ConversationResult) -> None:
    """One summary line per completed request, built from the existing diagnostics."""
    retrieval_seconds = 0.0
    generation_seconds = 0.0
    effective_modes = []
    for answer in _answers(result):
        retrieval_seconds += answer.timings_seconds.get("retrieval", 0.0)
        generation_seconds += answer.timings_seconds.get("generation", 0.0)
        effective_modes.append(answer.effective_retrieval_mode or "not_reached")
    tokens = result.token_usage.get("total", {})
    level = logging.WARNING if result.status in ("operational_error", "validation_failed") else logging.INFO
    logger.log(level, "status=%s route=%s mode=%s effective=%s questions=%d lock_wait=%.2fs "
                      "routing=%.2fs retrieval=%.2fs generation=%.2fs total=%.2fs prompt_tokens=%s "
                      "output_tokens=%s errors=%s",
               result.status, result.rewrite.route, result.retrieval_mode,
               ",".join(dict.fromkeys(effective_modes)) or "none", len(result.rewrite.standalone_questions),
               result.lock_wait_seconds or 0.0, result.timings_seconds.get("rewrite", 0.0),
               retrieval_seconds, generation_seconds, result.timings_seconds.get("total", 0.0),
               tokens.get("prompt_eval_count"), tokens.get("eval_count"), _error_types(result))
