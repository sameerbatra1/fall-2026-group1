"""The Planner role of T4: answers SumCoT's guiding questions about the article -- its entities,
dates, events and their result -- as the plan the Executor writes from (Wang et al. 2023, §4.1).
On ASQA it answers questions about the question's interpretations and the search results that
answer each, in SumCoT's layout (D-220). On SAMSum it asks SumCoT's questions of the dialogue
(D-221). On RAGTruth it is shown the released request in place of the article (D-230)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from ..config import AgentConfig
from ..registry import AGENTS
from ..serving.base import ChatClient
from ..types import AgentState, Example, Message
from .base import Agent, AgentError, VersionedTemplate
from .self_refine_prompts import released_request

__all__ = [
    "ASQA_PLAN",
    "CNNDM_SUMCOT_PLAN",
    "PLAN_TEMPLATES",
    "XSUM_SUMCOT_PLAN",
    "PlanPromptTemplate",
    "Planner",
    "SAMSUM_SUMCOT_PLAN",
    "QAPlanPromptTemplate",
    "RAGTRUTH_QA_PLAN",
    "RAGTRUTH_SUMMARY_PLAN",
    "ReleasedRequestPlanPromptTemplate",
    "qa_source",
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


def qa_source(example: Example, label: str) -> str:
    """A grounded-QA source as T0 shows it: the question, a blank line, then the passages.

    The layout of ``asqa_alce_vanilla``'s user message (D-118) without its instruction, so T4's
    roles read the question and the five passages in ALCE's format exactly as T0 and T1 do.

    Args:
        example: The item under work; ``question`` is asked and ``source`` holds the passages.
        label: The template's label, for the error message.

    Raises:
        AgentError: If the example has no question.
    """
    if example.question is None:
        raise AgentError(f"{label} needs a question; example {example.id!r} has none")
    return f"Question: {example.question}\n\n{example.source}"


@dataclass(frozen=True, slots=True)
class QAPlanPromptTemplate(PlanPromptTemplate):
    """The plan request for grounded QA: the question and its passages replace the article."""

    def render(self, example: Example) -> str:
        """The question, a blank line, the passages, a blank line, the questions, the cue.

        Raises:
            AgentError: If the example has no question.
        """
        return f"{qa_source(example, self.label)}\n\n{self.questions}\n{self.answer_cue}"


@dataclass(frozen=True, slots=True)
class ReleasedRequestPlanPromptTemplate(PlanPromptTemplate):
    """The plan request for RAGTruth: the released request, without its ``output:`` cue, replaces
    the article (D-230), as T1 and T3 show it (D-191, D-197). The request holds the task, the word
    limit or question, the news or passages, and for QA the fallback sentence."""

    def render(self, example: Example) -> str:
        """The released request, a blank line, the questions, then the cue on its own line.

        Raises:
            AgentError: If the source is not a released prompt ending with the cue.
        """
        return f"{released_request(example.source)}\n\n{self.questions}\n{self.answer_cue}"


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

#: D-221: the same questions and cue again, asked of a SAMSum dialogue in place of an article, as
#: T0 sends the dialogue on its own (D-043). SumCoT did not evaluate dialogue; its questions are
#: kept word for word ("this document") so T4's plan step is the same on every summarization set.
SAMSUM_SUMCOT_PLAN = PlanPromptTemplate(
    name="samsum_sumcot_plan",
    version="v1",
    questions=XSUM_SUMCOT_PLAN.questions,
    answer_cue=XSUM_SUMCOT_PLAN.answer_cue,
)

#: D-220: SumCoT's layout and answer cue, with questions written for ASQA: its questions are
#: ambiguous, and a good answer gives the answer to each interpretation (Stelmakh et al. 2022), so
#: the plan lists the interpretations and the search results that answer each, as SumCoT's plan
#: lists an article's elements. The questions are ours; SumCoT has no QA variant.
ASQA_PLAN = QAPlanPromptTemplate(
    name="asqa_plan",
    version="v1",
    questions=(
        "What are the different interpretations of this question? Which search results answer "
        "each interpretation, and what answer does each give?"
    ),
    answer_cue=XSUM_SUMCOT_PLAN.answer_cue,
)

#: D-230: SumCoT's questions and cue word for word, asked of the news in the released request.
RAGTRUTH_SUMMARY_PLAN = ReleasedRequestPlanPromptTemplate(
    name="ragtruth_summary_sumcot_plan",
    version="v1",
    questions=XSUM_SUMCOT_PLAN.questions,
    answer_cue=XSUM_SUMCOT_PLAN.answer_cue,
)

#: D-230: ASQA's second question (D-220) with "passages" for "search results", and SumCoT's cue.
#: Its question about interpretations is left out: MS MARCO's questions are not built to be
#: ambiguous. The question is ours; SumCoT has no QA variant.
RAGTRUTH_QA_PLAN = ReleasedRequestPlanPromptTemplate(
    name="ragtruth_qa_plan",
    version="v1",
    questions="Which passages answer this question, and what answer does each give?",
    answer_cue=XSUM_SUMCOT_PLAN.answer_cue,
)

#: Dataset name -> the Planner's template. A dataset without an entry cannot be planned for.
PLAN_TEMPLATES: dict[str, PlanPromptTemplate] = {
    "tier1_xsum": XSUM_SUMCOT_PLAN,
    "tier1_cnndm": CNNDM_SUMCOT_PLAN,
    "tier1_samsum": SAMSUM_SUMCOT_PLAN,
    "tier2_asqa": ASQA_PLAN,
    "tier3_ragtruth_qa": RAGTRUTH_QA_PLAN,
    "tier3_ragtruth_summary": RAGTRUTH_SUMMARY_PLAN,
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
