"""The Generator role: writes the output from the source text, with a versioned prompt (D-016),
and in T1 Self-Refine rewrites it from the feedback on it (D-101)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from ..config import AgentConfig
from ..registry import AGENTS
from ..serving.base import ChatClient
from ..types import AgentState, Example, Message
from .base import Agent, AgentError, VersionedTemplate
from .self_refine_examples import EXAMPLE_SEPARATOR, XSUM_SELF_REFINE_EXAMPLES, FewShotExample

__all__ = [
    "CNNDM_THREE_SENTENCES",
    "REFINE_TEMPLATES",
    "SAMSUM_DIALOGUE_SNIPPET",
    "TEMPLATES",
    "XSUM_ONE_SENTENCE",
    "XSUM_SELF_REFINE",
    "Generator",
    "PromptTemplate",
    "SelfRefinePromptTemplate",
]

#: Role whose message the refine step answers (D-101). T2's Critic will add its own role here.
_SELF_FEEDBACK_ROLE = "self_feedback"


@dataclass(frozen=True, slots=True)
class PromptTemplate(VersionedTemplate):
    """A versioned instruction placed above the source text.

    Attributes:
        instruction: The line sent before a blank line and the source text.
    """

    instruction: str

    def render(self, example: Example) -> str:
        """The full user message for one example.

        Args:
            example: The item to generate for; its ``source`` is the text the model reads.

        Returns:
            The instruction, a blank line, then the source text, with nothing else added.
        """
        return f"{self.instruction}\n\n{example.source}"


@dataclass(frozen=True, slots=True)
class SelfRefinePromptTemplate(VersionedTemplate):
    """A versioned few-shot instruction for Self-Refine's refine step.

    The item under work is shown with every earlier summary and the feedback on each, oldest
    first: the refine step sees its whole history (Madaan et al. 2023, §2, Eq. 4). Each worked
    example is shown the same way, as its draft, its feedback, then its revision as the next
    summary.

    Attributes:
        instruction: The task, sent once above the worked examples.
        examples: Worked examples, all sent, in this order.
    """

    instruction: str
    examples: tuple[FewShotExample, ...]

    def render(self, example: Example, history: Sequence[Message]) -> str:
        """The full user message for one refine call.

        Args:
            example: The item under work; its ``source`` is the article.
            history: Summaries and feedback alternating, oldest first, ending in feedback.

        Returns:
            The instruction, each worked example, then the article and numbered summaries and
            feedback, with the next ``Summary <k+1>:`` label left open for the reply.
        """
        demos = [
            f"{self._numbered(e.article, [(e.draft, e.feedback)])}\n\nSummary 2:\n{e.revised}"
            for e in self.examples
        ]
        pairs = [(s.content, f.content) for s, f in zip(history[0::2], history[1::2], strict=True)]
        query = f"{self._numbered(example.source, pairs)}\n\nSummary {len(pairs) + 1}:"
        return f"{self.instruction}\n\n" + EXAMPLE_SEPARATOR.join([*demos, query])

    def _numbered(self, article: str, pairs: Sequence[tuple[str, str]]) -> str:
        blocks = [f"Article:\n{article}"]
        for number, (summary, feedback) in enumerate(pairs, start=1):
            blocks += [f"Summary {number}:\n{summary}", f"Feedback {number}:\n{feedback}"]
        return "\n\n".join(blocks)


#: D-016: one user message, no system message and no examples.
XSUM_ONE_SENTENCE = PromptTemplate(
    name="xsum_one_sentence",
    version="v1",
    instruction="Summarize the following article in one sentence:",
)

#: D-037: the same layout as D-016, with the three-sentence count of the cited CNN/DM prompts.
CNNDM_THREE_SENTENCES = PromptTemplate(
    name="cnndm_three_sentences",
    version="v1",
    instruction="Summarize the following article in three sentences:",
)

#: D-043: the zero-shot SAMSum wording of Ramprasad et al. 2024, in D-016's layout.
SAMSUM_DIALOGUE_SNIPPET = PromptTemplate(
    name="samsum_dialogue_snippet",
    version="v1",
    instruction="Generate a summary of the following dialogue snippet:",
)

#: D-104: rewrite the latest summary from its feedback, using only the article. "One sentence"
#: restates D-016's task format; it is not length feedback.
XSUM_SELF_REFINE = SelfRefinePromptTemplate(
    name="xsum_self_refine",
    version="v1",
    instruction=(
        "Rewrite the latest summary so that it fixes every problem listed in its feedback. Use "
        "only information stated in the article. Keep it to one sentence. Reply with only the "
        "rewritten summary."
    ),
    examples=XSUM_SELF_REFINE_EXAMPLES,
)

#: Dataset name -> the Generator's template. A dataset without an entry cannot be generated for;
#: its wording is decided when its loader arrives (D-016).
TEMPLATES: dict[str, PromptTemplate] = {
    "tier1_xsum": XSUM_ONE_SENTENCE,
    "tier1_cnndm": CNNDM_THREE_SENTENCES,
    "tier1_samsum": SAMSUM_DIALOGUE_SNIPPET,
}

#: Dataset name -> the refine template. XSum only (D-105): another dataset gets one with worked
#: examples from its own train split.
REFINE_TEMPLATES: dict[str, SelfRefinePromptTemplate] = {"tier1_xsum": XSUM_SELF_REFINE}


@AGENTS.register("generator")
class Generator(Agent):
    """Writes the output for an example with one model call, or rewrites it from feedback.

    Args:
        cfg: Selects the prompt templates by dataset and supplies the request seed.
        client: The serving client.

    Raises:
        AgentError: If no template exists for the dataset.
    """

    ROLE = "generator"

    def __init__(self, cfg: AgentConfig, client: ChatClient) -> None:
        super().__init__(cfg, client)
        try:
            self._template = TEMPLATES[cfg.dataset]
        except KeyError:
            raise AgentError(
                f"no Generator prompt template for dataset {cfg.dataset!r}; available: "
                f"{', '.join(sorted(TEMPLATES))}"
            ) from None
        self._dataset = cfg.dataset
        self._refine_template = REFINE_TEMPLATES.get(cfg.dataset)

    @property
    def prompt_templates(self) -> Mapping[str, str]:
        """The initial template, and the refine template when the dataset has one."""
        templates = {self._template.name: self._template.label}
        if self._refine_template is not None:
            templates[self._refine_template.name] = self._refine_template.label
        return templates

    def act(self, state: AgentState) -> Message:
        """Write the first summary, or rewrite the latest one from its feedback.

        Which prompt is sent is decided by the history alone, never by ``round_index``: an
        empty history gets the initial template, unchanged from T0; a history ending in
        self-feedback gets the refine template.

        Args:
            state: The example, the history so far and the round.

        Returns:
            The generated text as a message, with cost, latency and finish reason.

        Raises:
            AgentError: If the history ends in a message this role does not answer, or is not
                summaries and feedback alternating from the first summary.
            ServingError: If the model call fails.
        """
        if not state.history:
            prompt = self._template.render(state.example)
        elif state.history[-1].role == _SELF_FEEDBACK_ROLE:
            prompt = self._refine_prompt(state)
        else:
            raise AgentError(
                f"the Generator does not answer a history ending in {state.history[-1].role!r}"
            )
        return self._message(state, self._client.complete(prompt, seed=self._seed))

    def _refine_prompt(self, state: AgentState) -> str:
        if self._refine_template is None:
            raise AgentError(
                f"no refine prompt template for dataset {self._dataset!r}; available: "
                f"{', '.join(sorted(REFINE_TEMPLATES))}"
            )
        roles = [message.role for message in state.history]
        expected = [_SELF_FEEDBACK_ROLE if i % 2 else self.ROLE for i in range(len(roles))]
        if roles != expected:
            raise AgentError(
                "refine needs summaries and self-feedback alternating from the first summary, "
                f"got roles {roles}"
            )
        return self._refine_template.render(state.example, state.history)
