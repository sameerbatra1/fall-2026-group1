"""The T6 editor: Claude on Amazon Bedrock, one streamed call per turn (D-200).

Credentials come from the standard AWS chain, as for the ground-truth labeler (D-172); they are
never read, logged or passed here, and the kernel's sandbox runs with a cleared environment and
no network, so the editor's code cannot reach them either.
"""

from __future__ import annotations

import copy
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from ..config import WeightEditConfig

__all__ = ["EditorClient", "EditorReply", "USAGE_KEYS"]

#: Token counts recorded for every turn; together they are the editor's cost.
USAGE_KEYS = (
    "input_tokens",
    "cache_creation_input_tokens",
    "cache_read_input_tokens",
    "output_tokens",
)


@dataclass(frozen=True, slots=True)
class EditorReply:
    """One turn's reply.

    Attributes:
        content: The reply's content blocks as plain dicts, thinking blocks included; sent back
            unchanged in the next request.
        stop_reason: Why the reply ended: ``tool_use``, ``end_turn``, ``max_tokens``,
            ``refusal``.
        usage: The four ``USAGE_KEYS`` token counts.
        latency_s: Wall-clock seconds of the call.
    """

    content: list[dict[str, Any]]
    stop_reason: str
    usage: dict[str, int]
    latency_s: float


class EditorClient:
    """Sends the conversation to the editor model and returns its reply.

    Every request carries adaptive thinking and ``weightedit.effort``; no sampling setting is
    sent. Two cache breakpoints, the system prompt and the newest message, keep a long
    conversation's repeated prefix cached.

    Args:
        cfg: The T6 config: model, region, effort, output cap and retries.
        client: An Anthropic client; built for Bedrock when omitted. Injectable for tests.
    """

    def __init__(self, cfg: WeightEditConfig, client: Any = None) -> None:
        self._cfg = cfg
        if client is None:
            from anthropic import AnthropicBedrock

            client = AnthropicBedrock(aws_region=cfg.aws_region, max_retries=cfg.max_retries)
        self._client = client

    def respond(
        self, system: str, messages: Sequence[dict[str, Any]], tools: Sequence[dict[str, Any]]
    ) -> EditorReply:
        """One turn.

        Args:
            system: The system prompt.
            messages: The conversation so far, ending with a user message.
            tools: Tool definitions.

        Returns:
            The reply.

        Raises:
            anthropic.APIError: If the call fails after the client's retries.
        """
        started = time.perf_counter()
        with self._client.messages.stream(
            model=self._cfg.editor_model,
            max_tokens=self._cfg.max_tokens,
            system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
            messages=_with_cache_breakpoint(messages),
            tools=list(tools),
            thinking={"type": "adaptive"},
            output_config={"effort": self._cfg.effort},
        ) as stream:
            message = stream.get_final_message()
        latency = time.perf_counter() - started
        usage = {key: int(getattr(message.usage, key, 0) or 0) for key in USAGE_KEYS}
        content = [block.model_dump(mode="json", exclude_none=True) for block in message.content]
        return EditorReply(content, str(message.stop_reason), usage, latency)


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
