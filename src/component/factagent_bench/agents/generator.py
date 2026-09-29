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
    "CNNDM_SELF_CHECK_REVISE",
    "CNNDM_THREE_SENTENCES",
    "REFINE_TEMPLATES",
    "TEMPLATES",
    "XSUM_ONE_SENTENCE",
    "XSUM_SELF_CHECK_REVISE",
    "Generator",
    "PromptTemplate",
    "RefinePromptTemplate",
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

#: Dataset name -> the Generator's template. A dataset without an entry cannot be generated for;
#: its wording is decided when its loader arrives (D-016).
TEMPLATES: dict[str, PromptTemplate] = {
    "tier1_xsum": XSUM_ONE_SENTENCE,
    "tier1_cnndm": CNNDM_THREE_SENTENCES,
}


@dataclass(frozen=True, slots=True)
class RefinePromptTemplate:
    """A versioned instruction for the T1 self-check-and-revise turn (D-042).

    Unlike :class:`PromptTemplate`, this renders both the article and the Generator's own
    previous-round output, so the model can check what it wrote against the source.

    Attributes:
        name: Stable template name.
        version: Version string recorded in the run manifest.
        instruction: The line sent before the article and the previous output.
    """

    name: str
    version: str
    instruction: str

    def render(self, example: Example, previous_output: str) -> str:
        """The full user message for one self-check-and-revise call.

        Args:
            example: The item under work; its ``source`` is the text to check against.
            previous_output: The Generator's own output from the prior round.

        Returns:
            The instruction, the article, and the previous output, with nothing else added.
        """
        return (
            f"{self.instruction}\n\n"
            f"Article:\n{example.source}\n\n"
            f"Summary:\n{previous_output}"
        )

    @property
    def label(self) -> str:
        """``name@version``, as recorded in the manifest."""
        return f"{self.name}@{self.version}"


#: D-042: same one-sentence length as D-016's initial XSum prompt, zero-shot, task-only wording
#: sized for small 7-8B models.
XSUM_SELF_CHECK_REVISE = RefinePromptTemplate(
    name="xsum_self_check_revise",
    version="v1",
    instruction=(
        "Check the summary below against the article for factual errors, then give a corrected "
        "one-sentence summary. Reply with only the corrected summary."
    ),
)

#: D-042: same layout as XSUM_SELF_CHECK_REVISE, with the three-sentence count of D-037's
#: CNN/DM prompt.
CNNDM_SELF_CHECK_REVISE = RefinePromptTemplate(
    name="cnndm_self_check_revise",
    version="v1",
    instruction=(
        "Check the summary below against the article for factual errors, then give a corrected "
        "three-sentence summary. Reply with only the corrected summary."
    ),
)

#: Dataset name -> the Generator's T1 refine template. Mirrors TEMPLATES' per-dataset sentence
#: counts (D-016, D-037); a dataset without an entry cannot be self-refined for.
REFINE_TEMPLATES: dict[str, RefinePromptTemplate] = {
    "tier1_xsum": XSUM_SELF_CHECK_REVISE,
    "tier1_cnndm": CNNDM_SELF_CHECK_REVISE,
}


@AGENTS.register("generator")
class Generator(Agent):
    """Writes the output for an example, and can self-check and revise it for T1.

    Round 0 is the plain T0 generation call. Any later round sends the article again together
    with the Generator's own previous-round output and asks it to check and correct itself
    (D-042) -- the only difference from T0, per topology, not per role.

    Args:
        cfg: Selects the prompt templates by dataset and supplies the request seed.
        client: The serving client.

    Raises:
        AgentError: If no initial-generation template exists for the dataset.
    """

    ROLE = "generator"

    def __init__(self, cfg: AgentConfig, client: ChatClient) -> None:
        super().__init__(cfg, client)
        self._dataset = cfg.dataset
        try:
            self._template = TEMPLATES[cfg.dataset]
        except KeyError:
            raise AgentError(
                f"no Generator prompt template for dataset {cfg.dataset!r}; available: "
                f"{', '.join(sorted(TEMPLATES))}"
            ) from None
        self._refine_template = REFINE_TEMPLATES.get(cfg.dataset)

    @property
    def prompt_templates(self) -> Mapping[str, str]:
        """Every template this role may send: the initial one, and the refine one if it exists."""
        templates = {self._template.name: self._template.label}
        if self._refine_template is not None:
            templates[self._refine_template.name] = self._refine_template.label
        return templates

    def act(self, state: AgentState) -> Message:
        """Generate, or self-check-and-revise, the output for ``state.example``.

        Args:
            state: The example and round. Round 0 ignores history. A later round reads the
                Generator's own previous message from ``state.history``.

        Returns:
            The generated (or revised) text as a message, with cost, latency and finish reason.

        Raises:
            AgentError: If a later round is requested but no refine template exists for the
                dataset, or history is empty.
            ServingError: If the model call fails.
        """
        if state.round_index == 0:
            prompt = self._template.render(state.example)
        else:
            if self._refine_template is None:
                raise AgentError(f"no Generator refine template for dataset {self._dataset!r}")
            if not state.history:
                raise AgentError("a refine round needs the Generator's previous message")
            prompt = self._refine_template.render(state.example, state.history[-1].content)
        completion = self._client.complete(prompt, seed=self._seed)
        return Message(
            role=self.ROLE,
            content=completion.text,
            round_index=state.round_index,
            token_cost=completion.token_cost,
            latency_s=completion.latency_s,
            finish_reason=completion.finish_reason,
        )
