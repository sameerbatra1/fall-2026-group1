"""The T6 leak check: nothing the harness sends the editor may name another technique (D-200)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

__all__ = ["LeakCheck", "LeakHit"]

#: Characters kept on each side of a hit, so a reviewer can judge it without opening the trace.
_CONTEXT_CHARS = 60


@dataclass(frozen=True, slots=True)
class LeakHit:
    """One pattern found in one piece of text sent to the editor.

    Attributes:
        source: What the text was, e.g. ``task_prompt`` or ``python_output``.
        turn: The turn whose reply carried it; 0 for the opening prompt.
        pattern: The pattern that matched.
        context: The match with some surrounding text.
    """

    source: str
    turn: int
    pattern: str
    context: str

    def as_dict(self) -> dict[str, Any]:
        """The hit as ``summary.json`` records it."""
        return {
            "source": self.source,
            "turn": self.turn,
            "pattern": self.pattern,
            "context": self.context,
        }


class LeakCheck:
    """Scans harness-authored text for ``weightedit.leak_patterns``.

    Article texts and the backbone's summaries are data, not project information, and are not
    scanned: news articles can say "adapter" or "reinforcement" with no relation to the project.
    Everything else the editor receives is: prompts, the kernel's output and every tool reply's
    own text.

    Args:
        patterns: Regular expressions; each is searched case-sensitively as written.
    """

    def __init__(self, patterns: tuple[str, ...]) -> None:
        self._patterns = [(p, re.compile(p)) for p in patterns]
        self.hits: list[LeakHit] = []

    def scan(self, source: str, turn: int, text: str) -> list[LeakHit]:
        """Record and return every match in ``text``.

        Args:
            source: What the text is.
            turn: The turn it is sent with; 0 for the opening prompt.
            text: The text.

        Returns:
            The hits found in this text.
        """
        found = []
        for raw, pattern in self._patterns:
            for match in pattern.finditer(text):
                start = max(0, match.start() - _CONTEXT_CHARS)
                context = text[start : match.end() + _CONTEXT_CHARS]
                found.append(LeakHit(source, turn, raw, context))
        self.hits.extend(found)
        return found

    @property
    def passed(self) -> bool:
        """Whether nothing has matched so far."""
        return not self.hits
