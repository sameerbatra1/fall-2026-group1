"""The Executor role of T4: writes the summary from the Planner's element extraction with SumCoT's
integration prompt (Wang et al. 2023, §4.1), and rewrites it from the Verifier's report in the
layout of CoVe's final verified response (Dhuliawala et al. 2023, App. A). On ASQA it answers
the question from the plan under ALCE's citation rules (D-220), and on SAMSum it summarizes the
dialogue with no length set, as T0 does (D-221). On RAGTruth it follows the released request,
shown in place of the article (D-230)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import ClassVar

from ..config import AgentConfig
from ..registry import AGENTS
from ..serving.base import ChatClient
from ..types import AgentState, Example, Message
from .base import Agent, AgentError, VersionedTemplate
from .planner import (
    ASQA_PLAN,
    CNNDM_SUMCOT_PLAN,
    RAGTRUTH_QA_PLAN,
    RAGTRUTH_SUMMARY_PLAN,
    SAMSUM_SUMCOT_PLAN,
    XSUM_SUMCOT_PLAN,
    PlanPromptTemplate,
    qa_source,
)
from .self_refine_prompts import released_request

__all__ = [
    "ASQA_EXECUTE",
    "CNNDM_SUMCOT_EXECUTE",
    "EXECUTE_TEMPLATES",
    "XSUM_SUMCOT_EXECUTE",
    "ExecutePromptTemplate",
    "Executor",
    "QAExecutePromptTemplate",
    "RAGTRUTH_QA_EXECUTE",
    "RAGTRUTH_SUMMARY_EXECUTE",
    "ReleasedRequestExecutePromptTemplate",
    "SAMSUM_SUMCOT_EXECUTE",
]


@dataclass(frozen=True, slots=True)
class ExecutePromptTemplate(VersionedTemplate):
    """A versioned summary request from a plan, and its revision from a verification report.

    Attributes:
        plan: The Planner's template, whose questions the plan answers.
        integrate: SumCoT's Stage 2 request, on the last line of every Executor call.
        revise: The line before ``integrate`` in a revision, asking for the report's facts to
            be fixed.
        reply: Appended after ``integrate`` on the same line, asking for the summary alone,
            since the reply is checked and scored as it stands (D-217).
    """

    plan: PlanPromptTemplate
    integrate: str
    revise: str
    reply: str

    def render_draft(self, example: Example, plan_text: str) -> str:
        """SumCoT's Stage 2 input ``[S; Q; A; p']``: article, questions, plan, request.

        Args:
            example: The item under work; its ``source`` is the article.
            plan_text: The Planner's answers to the questions.

        Returns:
            The full user message for the first draft.
        """
        return f"{self._planned(example, plan_text)}\n\n{self._request}"

    def render_revision(self, example: Example, plan_text: str, draft: str, report: str) -> str:
        """Stage 2's input with the latest draft and its report, in CoVe's final-step layout.

        CoVe gives the model its draft as ``Context:`` and its verification results as coming
        "From another source"; the Verifier's failed report opens with those words.

        Args:
            example: The item under work.
            plan_text: The Planner's answers.
            draft: The latest summary.
            report: The Verifier's report on ``draft``, verbatim.

        Returns:
            The full user message for a revision.
        """
        return (
            f"{self._planned(example, plan_text)}\n\n"
            f"Context: {draft}\n{report}\n\n{self.revise} {self._request}"
        )

    @property
    def _request(self) -> str:
        return f"{self.integrate} {self.reply}"

    def _planned(self, example: Example, plan_text: str) -> str:
        return f"{example.source}\n\n{self.plan.questions}\n{plan_text}"


@dataclass(frozen=True, slots=True)
class QAExecutePromptTemplate(ExecutePromptTemplate):
    """The answer request for grounded QA: the question and its passages replace the article.

    Raises:
        AgentError: On render, if the example has no question.
    """

    def _planned(self, example: Example, plan_text: str) -> str:
        return f"{qa_source(example, self.label)}\n\n{self.plan.questions}\n{plan_text}"


@dataclass(frozen=True, slots=True)
class ReleasedRequestExecutePromptTemplate(ExecutePromptTemplate):
    """The request for RAGTruth: the released request, without its ``output:`` cue, replaces the
    article (D-230), as the Planner shows it.

    Raises:
        AgentError: On render, if the source is not a released prompt ending with the cue.
    """

    def _planned(self, example: Example, plan_text: str) -> str:
        return f"{released_request(example.source)}\n\n{self.plan.questions}\n{plan_text}"


#: Wang et al. 2023 (arXiv 2305.13412), §4.1 Stage 2, footnote 5: the XSum request, verbatim,
#: after the article, the questions and their answers. ``revise`` is ours: CoVe's final step is
#: few-shot and its demonstrations are not published, so a zero-shot revision needs the request.
#: ``reply`` is ours too (D-217, v2): without it Llama-3.1-8B sent back the plan's lists or a note
#: on its edits in 53 of 98 smoke-run calls; T1 and T3 end their requests the same way.
XSUM_SUMCOT_EXECUTE = ExecutePromptTemplate(
    name="xsum_sumcot_execute",
    version="v2",
    plan=XSUM_SUMCOT_PLAN,
    integrate="Let's integrate the above information and summarize the article in one sentence:",
    revise="Correct the summary so that every fact in it is supported by the article.",
    reply="Reply with only the summary.",
)

#: SumCoT's Stage 2 request with D-037's three-sentence count in place of XSum's "one sentence",
#: so T4's CNN/DM outputs match the length every other topology asks for. ``revise`` and
#: ``reply`` as for XSum.
CNNDM_SUMCOT_EXECUTE = ExecutePromptTemplate(
    name="cnndm_sumcot_execute",
    version="v2",
    plan=CNNDM_SUMCOT_PLAN,
    integrate="Let's integrate the above information and summarize the article in three sentences:",
    revise=XSUM_SUMCOT_EXECUTE.revise,
    reply=XSUM_SUMCOT_EXECUTE.reply,
)

#: D-221: SumCoT's Stage 2 request with T0's object, "the dialogue snippet" (D-043), and, like
#: T0, no length: SAMSum is the one summarization set where no topology asks for one. ``revise``
#: says "dialogue" for "article"; ``reply`` as for XSum.
SAMSUM_SUMCOT_EXECUTE = ExecutePromptTemplate(
    name="samsum_sumcot_execute",
    version="v1",
    plan=SAMSUM_SUMCOT_PLAN,
    integrate="Let's integrate the above information and summarize the dialogue snippet:",
    revise="Correct the summary so that every fact in it is supported by the dialogue.",
    reply=XSUM_SUMCOT_EXECUTE.reply,
)

#: D-220: SumCoT's "Let's integrate the above information and", then T1's restatement of T0's ALCE
#: instruction (D-150, item 3): its shortened first sentence, turned into the request, and ALCE's
#: four citation sentences word for word (D-118), so T4's answers are held to T0's task and
#: citation rules. ``revise`` and ``reply`` as for XSum, with "answer" and "search results" for
#: "summary" and "article". Zero-shot: ALCE's worked examples answer without a plan, so they are
#: not sent.
ASQA_EXECUTE = QAExecutePromptTemplate(
    name="asqa_execute",
    version="v1",
    plan=ASQA_PLAN,
    integrate=(
        "Let's integrate the above information and write an accurate, engaging, and concise "
        "answer to the question in an unbiased and journalistic tone, using only the search "
        "results. Always cite for any factual claim. When citing several search results, use "
        "[1][2][3]. Cite at least one document and at most three documents in each sentence. If "
        "multiple documents support the sentence, only cite a minimum sufficient subset of the "
        "documents."
    ),
    revise="Correct the answer so that every fact in it is supported by the search results.",
    reply="Reply with only the answer.",
)

#: D-230: SumCoT's "Let's integrate the above information and", then the released request's task
#: by reference, its word limit named as T1's and T3's RAGTruth prompts name it (D-191, D-197).
#: ``revise`` says "news" for "article"; ``reply`` as for XSum.
RAGTRUTH_SUMMARY_EXECUTE = ReleasedRequestExecutePromptTemplate(
    name="ragtruth_summary_sumcot_execute",
    version="v1",
    plan=RAGTRUTH_SUMMARY_PLAN,
    integrate=(
        "Let's integrate the above information and summarize the news, following the request "
        "above, including its word limit:"
    ),
    revise="Correct the summary so that every fact in it is supported by the news.",
    reply=XSUM_SUMCOT_EXECUTE.reply,
)

#: D-230: as for Summary, answering the question; "following the request above" keeps its
#: passages-only rule and its fallback sentence for unanswerable questions. ``revise`` and ``reply``
#: as for ASQA, with "passages" for "search results".
RAGTRUTH_QA_EXECUTE = ReleasedRequestExecutePromptTemplate(
    name="ragtruth_qa_execute",
    version="v1",
    plan=RAGTRUTH_QA_PLAN,
    integrate=(
        "Let's integrate the above information and answer the question, following the request "
        "above:"
    ),
    revise="Correct the answer so that every fact in it is supported by the passages.",
    reply=ASQA_EXECUTE.reply,
)

#: Dataset name -> the Executor's template. A dataset without an entry cannot be executed for.
EXECUTE_TEMPLATES: dict[str, ExecutePromptTemplate] = {
    "tier1_xsum": XSUM_SUMCOT_EXECUTE,
    "tier1_cnndm": CNNDM_SUMCOT_EXECUTE,
    "tier1_samsum": SAMSUM_SUMCOT_EXECUTE,
    "tier2_asqa": ASQA_EXECUTE,
    "tier3_ragtruth_qa": RAGTRUTH_QA_EXECUTE,
    "tier3_ragtruth_summary": RAGTRUTH_SUMMARY_EXECUTE,
}


@AGENTS.register("executor")
class Executor(Agent):
    """Writes the summary from the plan, or rewrites the latest one from its report.

    With no earlier draft in the history this is the first draft; otherwise the history must end
    with the Verifier's report on the latest draft. Each call is one user message, with no
    persona line; ``state.include_role_preface`` is not read.

    Args:
        cfg: Selects the template by dataset and supplies the request seed.
        client: The serving client.

    Raises:
        AgentError: If the dataset has no Executor template.
    """

    ROLE = "executor"
    #: The roles whose messages the Executor reads.
    PLANNER: ClassVar[str] = "planner"
    VERIFIER: ClassVar[str] = "verifier"

    def __init__(self, cfg: AgentConfig, client: ChatClient) -> None:
        super().__init__(cfg, client)
        try:
            self._template = EXECUTE_TEMPLATES[cfg.dataset]
        except KeyError:
            raise AgentError(
                f"no Executor prompt template for dataset {cfg.dataset!r}; available: "
                f"{', '.join(sorted(EXECUTE_TEMPLATES))}"
            ) from None

    @property
    def prompt_templates(self) -> Mapping[str, str]:
        """The plan template the Executor's prompts repeat, and its own."""
        plan = self._template.plan
        return {plan.name: plan.label, self._template.name: self._template.label}

    def act(self, state: AgentState) -> Message:
        """Write the first draft, or revise the latest draft from the report on it.

        Args:
            state: The example, the trace so far and the round.

        Returns:
            The summary as a message, with cost, latency and finish reason.

        Raises:
            AgentError: If the history holds no plan, or a revision is asked for without a
                report ending the history.
            ServingError: If the model call fails.
        """
        plans = [m.content for m in state.history if m.role == self.PLANNER]
        if not plans:
            raise AgentError("the Executor needs the Planner's plan in the history")
        drafts = [m.content for m in state.history if m.role == self.ROLE]
        if not drafts:
            prompt = self._template.render_draft(state.example, plans[-1])
        elif state.history[-1].role == self.VERIFIER:
            report = state.history[-1].content
            prompt = self._template.render_revision(state.example, plans[-1], drafts[-1], report)
        else:
            raise AgentError("a revision needs the Verifier's report as the last message")
        completion = self._client.complete(prompt, seed=self._seed)
        return self._message(state, completion)
