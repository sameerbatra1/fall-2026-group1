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
    "CRITIQUE_REVISE_TEMPLATES",
    "TEMPLATES",
    "XSUM_ONE_SENTENCE",
    "XSUM_CRITIQUE_REVISE",
    "CNNDM_CRITIQUE_REVISE",
    "Generator",
    "PromptTemplate",
    "CritiqueRevisePromptTemplate",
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


@dataclass(frozen=True, slots=True)
class CritiqueRevisePromptTemplate:
    """A versioned instruction for T2's critique-informed revision turn (D-043).

    Unlike :class:`PromptTemplate`, this also renders the article, the Generator's own prior
    summary, and the Critic's critique text, so the Generator revises against external feedback.

    Attributes:
        name: Stable template name.
        version: Version string recorded in the run manifest.
        instruction: The line sent before the article, the prior summary, and the critique.
    """

    name: str
    version: str
    instruction: str

    def render(self, example: Example, previous_output: str, critique: str) -> str:
        """The full user message for one critique-revise call.

        Args:
            example: The item under work; its ``source`` is the text to check against.
            previous_output: The Generator's own most recent summary, before this critique.
            critique: The Critic's message about ``previous_output``.

        Returns:
            The instruction, the article, the prior summary, and the critique.
        """
        return (
            f"{self.instruction}\n\n"
            f"Article:\n{example.source}\n\n"
            f"Summary:\n{previous_output}\n\n"
            f"Critique:\n{critique}"
        )

    @property
    def label(self) -> str:
        """``name@version``, as recorded in the manifest."""
        return f"{self.name}@{self.version}"


#: D-043: same one-sentence length as D-016/D-042, zero-shot, task-only wording.
XSUM_CRITIQUE_REVISE = CritiqueRevisePromptTemplate(
    name="xsum_critique_revise",
    version="v1",
    instruction=(
        "Rewrite the summary below to fix the problems raised in the critique, using only the "
        "article as evidence. If the critique found no problems, repeat the summary unchanged. "
        "Reply with only the corrected one-sentence summary."
    ),
)

#: D-043: same layout as XSUM_CRITIQUE_REVISE, with D-037's three-sentence count.
CNNDM_CRITIQUE_REVISE = CritiqueRevisePromptTemplate(
    name="cnndm_critique_revise",
    version="v1",
    instruction=(
        "Rewrite the summary below to fix the problems raised in the critique, using only the "
        "article as evidence. If the critique found no problems, repeat the summary unchanged. "
        "Reply with only the corrected three-sentence summary."
    ),
)

#: Dataset name -> the Generator's T2 critique-revise template. Mirrors TEMPLATES' per-dataset
#: sentence counts; a dataset without an entry cannot be critique-revised for.
CRITIQUE_REVISE_TEMPLATES: dict[str, CritiqueRevisePromptTemplate] = {
    "tier1_xsum": XSUM_CRITIQUE_REVISE,
    "tier1_cnndm": CNNDM_CRITIQUE_REVISE,
}


@AGENTS.register("generator")
class Generator(Agent):
    """Writes the output for an example, and can revise it using a Critic's critique for T2.

    Round 0 is the plain T0 generation call. A later round requires the last message in
    ``state.history`` to be the Critic's (T2's critique-revise turn, D-043), reading the
    Generator's own prior summary from the message before it. The Generator itself never
    branches on which topology is running it -- only on who spoke last.

    Args:
        cfg: Selects the prompt templates by dataset and supplies the request seed.
        client: The serving client.

    Raises:
        AgentError: If no initial-generation template exists for the dataset.
    """

    ROLE = "generator"

    #: D-044/D-048: persona line folded into the user prompt for every call that asks for it
    #: (T2; T0 sets ``state.include_role_preface=False`` and keeps D-016's original zero-shot
    #: baseline). No call ever sends this as a separate system message -- that's D-048,
    #: superseding D-045's system-message delivery. Short and task-only, sized for small 7-8B
    #: models; task-specific instructions still come from the per-call templates above.
    SYSTEM_PROMPT = (
        "You are a summarization assistant. Follow the instruction exactly and reply with only "
        "the requested summary."
    )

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
        self._critique_revise_template = CRITIQUE_REVISE_TEMPLATES.get(cfg.dataset)

    @property
    def prompt_templates(self) -> Mapping[str, str]:
        """Every template this role may send: the initial one, and the critique-revise one."""
        templates = {self._template.name: self._template.label}
        if self._critique_revise_template is not None:
            templates[self._critique_revise_template.name] = self._critique_revise_template.label
        return templates

    def act(self, state: AgentState) -> Message:
        """Generate, or critique-revise (T2), the output for ``state.example``.

        Args:
            state: The example and round. Round 0 ignores history. A later round requires the
                Critic's message in ``state.history``. ``state.include_role_preface`` decides
                whether ``SYSTEM_PROMPT`` is prepended to this call's user prompt (D-048); T0
                sets it False to keep D-016's original zero-shot baseline exact.

        Returns:
            The generated (or revised) text as a message, with cost, latency and finish reason.

        Raises:
            AgentError: If a later round is requested but no critique-revise template exists for
                the dataset, or the Critic's message is missing.
            ServingError: If the model call fails.
        """
        if state.round_index == 0:
            prompt = self._template.render(state.example)
        else:
            if self._critique_revise_template is None:
                raise AgentError(
                    f"no Generator critique-revise template for dataset {self._dataset!r}"
                )
            if len(state.history) < 2 or state.history[-1].role != "critic":
                raise AgentError(
                    "a critique-revise round needs the Generator's prior summary followed by "
                    "the Critic's critique in history"
                )
            prompt = self._critique_revise_template.render(
                state.example, state.history[-2].content, state.history[-1].content
            )
        if state.include_role_preface:
            prompt = f"{self.SYSTEM_PROMPT}\n\n{prompt}"
        completion = self._client.complete(prompt, seed=self._seed)
        return Message(
            role=self.ROLE,
            content=completion.text,
            round_index=state.round_index,
            token_cost=completion.token_cost,
            latency_s=completion.latency_s,
            finish_reason=completion.finish_reason,
        )
