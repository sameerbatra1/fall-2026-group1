"""The SelfFeedback role: the feedback step of T1 Self-Refine (D-101).

In Self-Refine the same model writes feedback on its own latest output, seeing only that output
and the input (Madaan et al. 2023, §2, Eq. 2), and the loop stops when the feedback signals that
nothing is left to fix. Here the feedback covers factual consistency with the article only, not
length or style (D-104). The role is a prompt with no tools; T2's Critic is the counterpart that
has an NLI tool.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from ..config import AgentConfig
from ..registry import AGENTS
from ..serving.base import ChatClient
from ..types import AgentState, Example, Message
from .base import Agent, AgentError, VersionedTemplate
from .generator import Generator
from .self_refine_examples import EXAMPLE_SEPARATOR, XSUM_SELF_REFINE_EXAMPLES, FewShotExample

__all__ = [
    "FEEDBACK_TEMPLATES",
    "STOP_WORD",
    "XSUM_SELF_FEEDBACK",
    "SelfFeedback",
    "SelfFeedbackPromptTemplate",
]

#: The whole feedback reply that means the summary needs no change (D-101). Interpreted only by
#: :meth:`SelfFeedback.is_stop`.
STOP_WORD = "NONE"

#: The feedback prompt's worked examples come in exactly this many (D-103).
_N_EXAMPLES = 3


@dataclass(frozen=True, slots=True)
class SelfFeedbackPromptTemplate(VersionedTemplate):
    """A versioned few-shot instruction for the feedback step.

    The three worked examples are sent in a fixed pattern: the first as its draft with its
    feedback, the second as its revised summary with the stop word, the third as its draft with
    its feedback. The stop-word case keeps the model from learning that every summary has an
    error, and sits in the middle so that it is not the most recent example (D-103).

    Attributes:
        instruction: The task, sent once above the worked examples.
        examples: Exactly three worked examples, in the order above.

    Raises:
        ValueError: If there are not exactly three examples.
    """

    instruction: str
    examples: tuple[FewShotExample, ...]

    def __post_init__(self) -> None:
        if len(self.examples) != _N_EXAMPLES:
            raise ValueError(
                f"the feedback prompt needs exactly {_N_EXAMPLES} examples, "
                f"got {len(self.examples)}"
            )

    def render(self, example: Example, summary: str) -> str:
        """The full user message for one feedback call.

        Args:
            example: The item under work; its ``source`` is the article to check against.
            summary: The latest summary of that article, and only that one (Eq. 2).

        Returns:
            The instruction, the worked examples, then the article and summary with the
            ``Feedback:`` label left open for the reply.
        """
        first, second, third = self.examples
        shown = (
            (first.article, first.draft, first.feedback),
            (second.article, second.revised, STOP_WORD),
            (third.article, third.draft, third.feedback),
        )
        demos = [f"Article:\n{a}\n\nSummary:\n{s}\n\nFeedback:\n{f}" for a, s, f in shown]
        query = f"Article:\n{example.source}\n\nSummary:\n{summary}\n\nFeedback:"
        return f"{self.instruction}\n\n" + EXAMPLE_SEPARATOR.join([*demos, query])


#: D-104: factual consistency only; one quoted line per unsupported part, or the stop word.
XSUM_SELF_FEEDBACK = SelfFeedbackPromptTemplate(
    name="xsum_self_feedback",
    version="v2",
    instruction=(
        "Check whether every part of the summary is supported by the article. For each part "
        'that the article does not support, write one line starting with "- " that quotes the '
        "unsupported words from the summary and says what the article states instead, or that "
        "the article does not mention it. If every part of the summary is supported by the "
        f"article, reply with only the word {STOP_WORD}."
    ),
    examples=XSUM_SELF_REFINE_EXAMPLES,
)

#: Dataset name -> the feedback template. XSum only (D-105): T1 on another dataset fails at
#: construction until that dataset has worked examples from its own train split.
FEEDBACK_TEMPLATES: dict[str, SelfFeedbackPromptTemplate] = {"tier1_xsum": XSUM_SELF_FEEDBACK}


@AGENTS.register("self_feedback")
class SelfFeedback(Agent):
    """Writes feedback on the latest summary's factual consistency, or the stop word.

    Args:
        cfg: Selects the prompt template by dataset and supplies the request seed.
        client: The serving client; in Self-Refine, the same model that wrote the summary.

    Raises:
        AgentError: If no feedback template exists for the dataset.
    """

    ROLE = "self_feedback"

    def __init__(self, cfg: AgentConfig, client: ChatClient) -> None:
        super().__init__(cfg, client)
        try:
            self._template = FEEDBACK_TEMPLATES[cfg.dataset]
        except KeyError:
            raise AgentError(
                f"no SelfFeedback prompt template for dataset {cfg.dataset!r}; available: "
                f"{', '.join(sorted(FEEDBACK_TEMPLATES))}"
            ) from None

    @property
    def prompt_templates(self) -> Mapping[str, str]:
        """The one template this role sends."""
        return {self._template.name: self._template.label}

    def act(self, state: AgentState) -> Message:
        """Write feedback on the summary that ends ``state.history``.

        Args:
            state: The example, the history ending in the Generator's latest summary, and the
                round, which the feedback message carries.

        Returns:
            The feedback as a message, its text unmodified, with cost, latency and finish
            reason.

        Raises:
            AgentError: If the history is empty or does not end in a Generator message.
            ServingError: If the model call fails.
        """
        if not state.history or state.history[-1].role != Generator.ROLE:
            raise AgentError("self-feedback needs a history ending in the Generator's summary")
        prompt = self._template.render(state.example, state.history[-1].content)
        return self._message(state, self._client.complete(prompt, seed=self._seed))

    def is_stop(self, message: Message) -> bool:
        """Whether a feedback message is the stop signal.

        True only when the text, stripped, with one trailing full stop removed and stripped
        again, equals the stop word in any letter case. A blank reply, the stop word followed by
        anything else, and every bulleted reply are feedback, not a stop.

        Args:
            message: A message this role produced.

        Returns:
            True if the loop should stop.
        """
        text = message.content.strip()
        if text.endswith("."):
            text = text[:-1].strip()
        return text.casefold() == STOP_WORD.casefold()
