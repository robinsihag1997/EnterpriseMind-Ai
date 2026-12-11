"""Local-only evaluator endpoints (M8-16): parsed URL validation and proxy isolation.

Protected evaluation may contact only explicitly approved loopback origins. A URL is accepted
only when, after ``urllib.parse.urlsplit``:

* the scheme is ``http`` (local Ollama does not use TLS),
* the host is exactly one of ``APPROVED_LOOPBACK_HOSTS`` (so ``127.0.0.1.example.com`` or
  ``localhost.attacker`` fail),
* there are no credentials (``user@host`` is rejected, which also blocks ``127.0.0.1@evil``),
* an explicit port is given, and there is no path, query or fragment beyond an optional ``/``.

Environment proxy variables could redirect even loopback requests; ``isolate_from_proxies``
removes them from the current process and sets ``NO_PROXY`` for loopback hosts, and
``proxy_free_environment`` builds the same environment for a subprocess. This module uses the
standard library only so the separate RAGAS interpreter can load it by file path.
"""

from collections.abc import Mapping, MutableMapping
import json
import re
from urllib.parse import urlsplit
import urllib.request

APPROVED_LOOPBACK_HOSTS = ("127.0.0.1", "localhost", "::1")
PROXY_VARIABLES = ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy")
NO_PROXY_VALUE = "127.0.0.1,localhost,::1"


class UnsafeEndpointError(ValueError):
    """An evaluator or assistant endpoint is not an approved loopback origin."""


def require_loopback_url(url: str, purpose: str) -> str:
    """Return the URL unchanged when it is an approved loopback origin, otherwise raise."""
    if not isinstance(url, str) or not url or url != url.strip():
        raise UnsafeEndpointError(f"{purpose}: endpoint must be a non-empty URL without surrounding spaces")
    try:
        parts = urlsplit(url)
        port = parts.port
    except ValueError as error:
        raise UnsafeEndpointError(f"{purpose}: endpoint URL cannot be parsed") from error
    if parts.scheme != "http":
        raise UnsafeEndpointError(f"{purpose}: only http to a local loopback endpoint is allowed")
    if parts.username is not None or parts.password is not None or "@" in parts.netloc:
        raise UnsafeEndpointError(f"{purpose}: endpoint must not contain credentials")
    if parts.hostname not in APPROVED_LOOPBACK_HOSTS:
        raise UnsafeEndpointError(f"{purpose}: host is not an approved loopback host")
    if port is None:
        raise UnsafeEndpointError(f"{purpose}: endpoint must name an explicit port")
    if parts.path not in ("", "/") or parts.query or parts.fragment:
        raise UnsafeEndpointError(f"{purpose}: endpoint must be an origin without path, query or fragment")
    return url


def proxy_free_environment(environment: Mapping[str, str]) -> dict[str, str]:
    """A copy of ``environment`` without proxy variables and with loopback in NO_PROXY."""
    cleaned = {}
    for name, value in environment.items():
        if name not in PROXY_VARIABLES:
            cleaned[name] = value
    cleaned["NO_PROXY"] = NO_PROXY_VALUE
    cleaned["no_proxy"] = NO_PROXY_VALUE
    return cleaned


def isolate_from_proxies(environment: MutableMapping[str, str]) -> list[str]:
    """Remove proxy variables in place (normally ``os.environ``); return the removed names."""
    removed = []
    for name in PROXY_VARIABLES:
        if name in environment:
            del environment[name]
            removed.append(name)
    environment["NO_PROXY"] = NO_PROXY_VALUE
    environment["no_proxy"] = NO_PROXY_VALUE
    return removed


def _with_default_tag(name: str) -> str:
    return name if ":" in name else name + ":latest"


def direct_opener() -> urllib.request.OpenerDirector:
    """A urllib opener that ignores every environment proxy (requests go straight to loopback)."""
    return urllib.request.build_opener(urllib.request.ProxyHandler({}))


def installed_model_digest(base_url: str, model: str, opener: urllib.request.OpenerDirector | None = None,
                           timeout: float = 30.0) -> str:
    """SHA-256 digest Ollama reports for ``model`` in ``/api/tags`` (loopback only, no proxy)."""
    require_loopback_url(base_url, "model inventory")
    active_opener = opener if opener is not None else direct_opener()
    with active_opener.open(base_url.rstrip("/") + "/api/tags", timeout=timeout) as response:
        inventory = json.loads(response.read().decode("utf-8"))
    entries = inventory.get("models", []) if isinstance(inventory, dict) else []
    for entry in entries:
        if isinstance(entry, dict) and _with_default_tag(str(entry.get("name", ""))) == _with_default_tag(model):
            digest = entry.get("digest", "")
            if isinstance(digest, str) and re.fullmatch(r"[0-9a-f]{64}", digest):
                return digest
            raise UnsafeEndpointError(f"Ollama returned no verifiable digest for {model}")
    raise UnsafeEndpointError(f"Model {model} is not installed in the local Ollama inventory")


def require_model_digest(base_url: str, model: str, expected_digest: str,
                         opener: urllib.request.OpenerDirector | None = None) -> None:
    """Refuse to evaluate with a model whose installed digest differs from the frozen one."""
    actual = installed_model_digest(base_url, model, opener)
    if actual != expected_digest:
        raise UnsafeEndpointError(f"Installed digest of {model} differs from the frozen evaluator identity")
