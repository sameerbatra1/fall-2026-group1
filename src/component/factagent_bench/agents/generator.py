"""The Generator role: writes the output from the source text, with a versioned prompt (D-016)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from ..config import AgentConfig
from ..registry import AGENTS
from ..serving.base import ChatClient
from ..types import AgentState, Example, Message
from .base import Agent, AgentError

__all__ = [
    "CNNDM_THREE_SENTENCES",
    "SAMSUM_DIALOGUE_SNIPPET",
    "TEMPLATES",
    "XSUM_ONE_SENTENCE",
    "Generator",
    "PromptTemplate",
]


@dataclass(frozen=True, slots=True)
class PromptTemplate:
    """A versioned instruction placed above the source text.

    Changing ``instruction`` changes results, so it always comes with a new ``version``.

    Attributes:
        name: Stable template name.
        version: Version string recorded in the run manifest.
        instruction: The line sent before a blank line and the source text.
    """

    name: str
    version: str
    instruction: str

    def render(self, example: Example) -> str:
        """The full user message for one example.

        Args:
            example: The item to generate for; its ``source`` is the text the model reads.

        Returns:
            The instruction, a blank line, then the source text, with nothing else added.
        """
        return f"{self.instruction}\n\n{example.source}"

    @property
    def label(self) -> str:
        """``name@version``, as recorded in the manifest."""
        return f"{self.name}@{self.version}"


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

#: Dataset name -> the Generator's template. A dataset without an entry cannot be generated for;
#: its wording is decided when its loader arrives (D-016).
TEMPLATES: dict[str, PromptTemplate] = {
    "tier1_xsum": XSUM_ONE_SENTENCE,
    "tier1_cnndm": CNNDM_THREE_SENTENCES,
    "tier1_samsum": SAMSUM_DIALOGUE_SNIPPET,
}


@AGENTS.register("generator")
class Generator(Agent):
    """Writes the output for an example with one model call.

    Args:
        cfg: Selects the prompt template by dataset and supplies the request seed.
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

    @property
    def prompt_templates(self) -> Mapping[str, str]:
        """The one template this role sends."""
        return {self._template.name: self._template.label}

    def act(self, state: AgentState) -> Message:
        """Generate the output for ``state.example``.

        Args:
            state: The example and round; the Generator ignores the history.

        Returns:
            The generated text as a message, with cost, latency and finish reason.

        Raises:
            ServingError: If the model call fails.
        """
        completion = self._client.complete(self._template.render(state.example), seed=self._seed)
        return Message(
            role=self.ROLE,
            content=completion.text,
            round_index=state.round_index,
            token_cost=completion.token_cost,
            latency_s=completion.latency_s,
            finish_reason=completion.finish_reason,
        )
