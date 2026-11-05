"""The Planner role of T4: answers SumCoT's guiding questions about the article -- its entities,
dates, events and their result -- as the plan the Executor writes from (Wang et al. 2023, §4.1)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from ..config import AgentConfig
from ..registry import AGENTS
from ..serving.base import ChatClient
from ..types import AgentState, Example, Message
from .base import Agent, AgentError, VersionedTemplate

__all__ = [
    "CNNDM_SUMCOT_PLAN",
    "PLAN_TEMPLATES",
    "XSUM_SUMCOT_PLAN",
    "PlanPromptTemplate",
    "Planner",
]


@dataclass(frozen=True, slots=True)
class PlanPromptTemplate(VersionedTemplate):
    """A versioned element-extraction request: the article, then guiding questions.

    Attributes:
        questions: The guiding questions, as one line.
        answer_cue: The line after the questions that asks for the answers.
    """

    questions: str
    answer_cue: str

    def render(self, example: Example) -> str:
        """The full user message for one plan: SumCoT's Stage 1 input ``[S; Q]``.

        Args:
            example: The item under work; its ``source`` is the article.

        Returns:
            The article, a blank line, the questions, then the answer cue on its own line.
        """
        return f"{example.source}\n\n{self.questions}\n{self.answer_cue}"


#: Wang et al. 2023 (arXiv 2305.13412), §4.1 Stage 1 and App. D: the four guiding questions for
#: Entity, Date, Event and Result, and the answer cue, verbatim. The paper's examples put the
#: article first; the blank line after it is ours, the paper does not state its separators.
XSUM_SUMCOT_PLAN = PlanPromptTemplate(
    name="xsum_sumcot_plan",
    version="v1",
    questions=(
        "What are the important entities in this document? What are the important dates in "
        "this document? What events are happening in this document? What is the result of "
        "these events?"
    ),
    answer_cue="Please answer the above questions:",
)

#: The same questions and cue: SumCoT asks them of CNN/DM and XSum articles alike (§4.1); only
#: Stage 2's request differs by dataset. A separate name keeps each manifest's label honest.
CNNDM_SUMCOT_PLAN = PlanPromptTemplate(
    name="cnndm_sumcot_plan",
    version="v1",
    questions=XSUM_SUMCOT_PLAN.questions,
    answer_cue=XSUM_SUMCOT_PLAN.answer_cue,
)

#: Dataset name -> the Planner's template. A dataset without an entry cannot be planned for.
PLAN_TEMPLATES: dict[str, PlanPromptTemplate] = {
    "tier1_xsum": XSUM_SUMCOT_PLAN,
    "tier1_cnndm": CNNDM_SUMCOT_PLAN,
}


@AGENTS.register("planner")
class Planner(Agent):
    """Writes the plan for one example with one model call: SumCoT's element extraction.

    The prompt is sent as SumCoT gives it, with no persona line, so the role is the paper's
    Stage 1 and nothing else; ``state.include_role_preface`` is not read.

    Args:
        cfg: Selects the template by dataset and supplies the request seed.
        client: The serving client.

    Raises:
        AgentError: If the dataset has no plan template.
    """

    ROLE = "planner"

    def __init__(self, cfg: AgentConfig, client: ChatClient) -> None:
        super().__init__(cfg, client)
        try:
            self._template = PLAN_TEMPLATES[cfg.dataset]
        except KeyError:
            raise AgentError(
                f"no Planner prompt template for dataset {cfg.dataset!r}; available: "
                f"{', '.join(sorted(PLAN_TEMPLATES))}"
            ) from None

    @property
    def prompt_templates(self) -> Mapping[str, str]:
        """The one template this role sends."""
        return {self._template.name: self._template.label}

    def act(self, state: AgentState) -> Message:
        """Answer the guiding questions about ``state.example``'s article.

        Args:
            state: The example and round; the history is not read.

        Returns:
            The plan as a message, with cost, latency and finish reason.

        Raises:
            ServingError: If the model call fails.
        """
        completion = self._client.complete(self._template.render(state.example), seed=self._seed)
        return self._message(state, completion)
