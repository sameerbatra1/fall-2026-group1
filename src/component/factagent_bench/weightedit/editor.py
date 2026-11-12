"""The T6 editor: Claude on Amazon Bedrock, one streamed call per turn (D-200, D-201).

Credentials come from the standard AWS chain (environment variables, then ``~/.aws/credentials``),
as for the ground-truth labeler (D-172). The university account issues temporary keys that are
replaced by hand every few hours, while a run lasts much longer, so the chain is resolved afresh
for every call (D-201): keys pasted into the file mid-run are used from the next turn on. When
Bedrock rejects the keys as expired or invalid, the call waits and is retried once new keys
appear; the conversation, the kernel and the budgets are kept meanwhile. A call that breaks off on
a server error or a dropped connection, which the SDK's own retries do not cover once a stream has
opened, is sent again unchanged a few times before the run fails (D-204). Key values are never
logged, recorded or sent anywhere but the request signature, and the kernel's sandbox runs with a
cleared environment, no network and no ``/home``, so the editor's code cannot reach them.
"""

from __future__ import annotations

import copy
import hashlib
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from ..config import WeightEditConfig
from ..logging_utils import get_logger

__all__ = [
    "EditorClient",
    "EditorReply",
    "USAGE_KEYS",
    "credentials_rejected",
    "server_side_failure",
    "usage_usd",
]

logger = get_logger(__name__)

#: Token counts recorded for every turn; together they are the editor's cost.
USAGE_KEYS = (
    "input_tokens",
    "cache_creation_input_tokens",
    "cache_read_input_tokens",
    "output_tokens",
)
#: Tokens per unit of the prices in ``weightedit.usd_per_mtok``.
_TOKENS_PER_PRICE_UNIT = 1_000_000
#: Characters of a broken-off call's error message written to the log.
_ERROR_CHARS_LOGGED = 300

#: Bedrock's error types and messages for keys that are expired or not valid. Any other error,
#: such as a model the account may not call, still fails the run.
_REJECTED_TYPES = ("ExpiredToken", "UnrecognizedClient", "InvalidSignature")
_REJECTED_MESSAGES = (
    "security token included in the request is expired",
    "security token included in the request is invalid",
    "request signature we calculated does not match",
)
#: Error types in a Messages API error body that mean the server failed, not the request (D-204).
#: A stream that has opened reports these as an ``error`` event, which the SDK raises without
#: retrying.
_SERVER_ERROR_TYPES = ("api_error", "overloaded_error")
#: Lowest HTTP status of a server-side failure.
_SERVER_ERROR_STATUS = 500


@dataclass(frozen=True, slots=True)
class EditorReply:
    """One turn's reply.

    Attributes:
        content: The reply's content blocks as plain dicts, thinking blocks included; sent back
            unchanged in the next request.
        stop_reason: Why the reply ended: ``tool_use``, ``end_turn``, ``max_tokens``,
            ``refusal``.
        usage: The four ``USAGE_KEYS`` token counts.
        latency_s: Wall-clock seconds of the successful call, waiting excluded.
        credential_wait_s: Seconds spent waiting for valid credentials before the call; not
            cost.
        stream_retries: Times the call broke off on a server error or a dropped connection and
            was sent again (D-204). Those attempts report no token usage, so any cost they
            carried is not in ``usage``.
    """

    content: list[dict[str, Any]]
    stop_reason: str
    usage: dict[str, int]
    latency_s: float
    credential_wait_s: float = 0.0
    stream_retries: int = 0


def usage_usd(usage: Mapping[str, int], usd_per_mtok: Mapping[str, float]) -> float | None:
    """What a set of editor token counts cost, in US dollars (D-202).

    Args:
        usage: Token counts keyed by ``USAGE_KEYS``.
        usd_per_mtok: Dollars per million tokens for each of ``USAGE_KEYS``; empty when no
            prices are configured.

    Returns:
        The cost, or None when no prices are configured.
    """
    if not usd_per_mtok:
        return None
    return sum(usage[key] * usd_per_mtok[key] for key in USAGE_KEYS) / _TOKENS_PER_PRICE_UNIT


def credentials_rejected(exc: BaseException) -> bool:
    """Whether a Bedrock error means the keys are expired or not valid.

    Args:
        exc: An exception raised by the Anthropic client.

    Returns:
        True for an HTTP 403 whose error type or message says the keys are expired or invalid.
    """
    if getattr(exc, "status_code", None) != 403:
        return False
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None) or {}
    error_type = str(headers.get("x-amzn-errortype", ""))
    message = str(getattr(exc, "message", exc)).lower()
    return error_type.startswith(_REJECTED_TYPES) or any(m in message for m in _REJECTED_MESSAGES)


def server_side_failure(exc: BaseException) -> bool:
    """Whether a Bedrock error means the server failed rather than the request (D-204).

    Args:
        exc: An exception raised by the Anthropic client.

    Returns:
        True for an HTTP 5xx, or for an error body of type ``api_error`` or
        ``overloaded_error``: what an open stream reports, under the stream's own HTTP 200.
    """
    status = getattr(exc, "status_code", None)
    if isinstance(status, int) and status >= _SERVER_ERROR_STATUS:
        return True
    body = getattr(exc, "body", None)
    error = body.get("error") if isinstance(body, dict) else None
    return isinstance(error, dict) and error.get("type") in _SERVER_ERROR_TYPES


class EditorClient:
    """Sends the conversation to the editor model and returns its reply.

    Every request carries adaptive thinking and ``weightedit.effort``; no sampling setting is
    sent. Two cache breakpoints, the system prompt and the newest message, keep a long
    conversation's repeated prefix cached. Resolving the credentials reads a local file and
    sends nothing to the model, so it costs no tokens. A call that breaks off on a server error
    or a dropped connection is sent again unchanged, up to ``weightedit.stream_retries`` times
    per turn (D-204); nothing from the broken attempt is kept.

    Args:
        cfg: The T6 config: model, region, effort, output cap, retries, credential checks.
        sleep: How the client waits between credential checks and between resends. Injectable
            for tests.
    """

    def __init__(self, cfg: WeightEditConfig, sleep: Callable[[float], None] = time.sleep) -> None:
        self._cfg = cfg
        self._sleep = sleep
        self._rejected: str | None = None

    def respond(
        self, system: str, messages: Sequence[dict[str, Any]], tools: Sequence[dict[str, Any]]
    ) -> EditorReply:
        """One turn, waiting for valid credentials first if Bedrock rejects the current ones.

        Args:
            system: The system prompt.
            messages: The conversation so far, ending with a user message.
            tools: Tool definitions.

        Returns:
            The reply.

        Raises:
            anthropic.APIError: If the call fails for any reason other than expired or invalid
                credentials or a server-side failure, or still fails after
                ``weightedit.stream_retries`` resends.
            httpx2.TransportError: If the connection still drops after those resends.
        """
        import anthropic
        import httpx2

        request = {
            "model": self._cfg.editor_model,
            "max_tokens": self._cfg.max_tokens,
            "system": [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
            "messages": _with_cache_breakpoint(messages),
            "tools": list(tools),
            "thinking": {"type": "adaptive"},
            "output_config": {"effort": self._cfg.effort},
        }
        waiting_since: float | None = None
        retries = 0
        while True:
            credentials = self._resolve_credentials()
            if credentials is None or _fingerprint(credentials) == self._rejected:
                waiting_since = self._wait(waiting_since)
                continue
            try:
                message, latency = self._call(credentials, request)
            except anthropic.APIStatusError as exc:
                if credentials_rejected(exc):
                    self._rejected = _fingerprint(credentials)
                    waiting_since = self._wait(waiting_since)
                    continue
                if not server_side_failure(exc) or retries >= self._cfg.stream_retries:
                    raise
                retries = self._resend(retries, exc)
                continue
            except (anthropic.APIConnectionError, httpx2.TransportError) as exc:
                if retries >= self._cfg.stream_retries:
                    raise
                retries = self._resend(retries, exc)
                continue
            break
        waited = 0.0 if waiting_since is None else time.monotonic() - waiting_since
        if waiting_since is not None:
            logger.warning("Bedrock accepted the new credentials after %.0f s of waiting", waited)
        usage = {key: int(getattr(message.usage, key, 0) or 0) for key in USAGE_KEYS}
        content = [block.model_dump(mode="json", exclude_none=True) for block in message.content]
        return EditorReply(content, str(message.stop_reason), usage, latency, waited, retries)

    def _resend(self, retries: int, exc: BaseException) -> int:
        """Wait before sending a broken-off call again; returns the retries used so far."""
        waits = self._cfg.stream_retry_wait_s
        wait = waits[min(retries, len(waits) - 1)]
        logger.warning(
            "the editor call broke off (%s: %s); sending it again in %s s, retry %d of %d",
            type(exc).__name__,
            str(exc)[:_ERROR_CHARS_LOGGED],
            wait,
            retries + 1,
            self._cfg.stream_retries,
        )
        self._sleep(wait)
        return retries + 1

    def _wait(self, waiting_since: float | None) -> float:
        """Sleep one check interval; warn once, when a wait starts."""
        if waiting_since is None:
            logger.warning(
                "Bedrock credentials are missing, expired or invalid. Paste new access keys into "
                "~/.aws/credentials; the run waits and checks again every %s s",
                self._cfg.credential_check_s,
            )
            waiting_since = time.monotonic()
        self._sleep(self._cfg.credential_check_s)
        return waiting_since

    def _resolve_credentials(self) -> Any:
        """The AWS chain's current credentials, read afresh; None when there are none."""
        import botocore.session

        found = botocore.session.Session().get_credentials()
        return None if found is None else found.get_frozen_credentials()

    def _call(self, credentials: Any, request: dict[str, Any]) -> tuple[Any, float]:
        """One streamed call with a client signed by ``credentials``."""
        from anthropic import AnthropicBedrock

        client = AnthropicBedrock(
            aws_region=self._cfg.aws_region,
            aws_access_key=credentials.access_key,
            aws_secret_key=credentials.secret_key,
            aws_session_token=credentials.token,
            max_retries=self._cfg.max_retries,
        )
        started = time.perf_counter()
        try:
            with client.messages.stream(**request) as stream:
                message = stream.get_final_message()
        finally:
            client.close()
        return message, time.perf_counter() - started


def _fingerprint(credentials: Any) -> str:
    """A digest identifying a set of keys without keeping them, to tell new keys from old."""
    joined = "\0".join(
        str(part or "")
        for part in (credentials.access_key, credentials.secret_key, credentials.token)
    )
    return hashlib.sha256(joined.encode()).hexdigest()


def _with_cache_breakpoint(messages: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """A copy of the conversation with a cache breakpoint on the newest message's last block.

    The stored conversation never carries breakpoints, so at most two are ever sent.
    """
    copied = copy.deepcopy(list(messages))
    last = copied[-1]
    if isinstance(last["content"], str):
        last["content"] = [{"type": "text", "text": last["content"]}]
    last["content"][-1]["cache_control"] = {"type": "ephemeral"}
    return copied
