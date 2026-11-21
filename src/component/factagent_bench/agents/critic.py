"""The Critic role: scrutinizes a draft against its article using the shared NLI tool (D-043).
``CriticNoNLI`` is the same role with no tool access, critiquing from context alone (D-049)."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import ClassVar

from ..config import AgentConfig
from ..datasets.asqa import parse_passages
from ..metrics.citation_markers import remove_citations
from ..registry import AGENTS
from ..serving.base import ChatClient
from ..types import AgentState, Example, Message
from .base import Agent, AgentError
from .self_refine_prompts import released_request
from .tools import NLIFactCheckTool, WeakClaim

__all__ = [
    "ASQA_CRITIQUE",
    "CRITIQUE_TEMPLATES",
    "NO_PROBLEMS_PHRASE",
    "RAGTRUTH_QA_CRITIQUE",
    "RAGTRUTH_QA_FALLBACK",
    "RAGTRUTH_SUMMARY_CRITIQUE",
    "XSUM_CRITIQUE",
    "CNNDM_CRITIQUE",
    "SAMSUM_CRITIQUE",
    "Critic",
    "CriticNoNLI",
    "CritiquePromptTemplate",
    "QACritiquePromptTemplate",
    "ReleasedPromptCritiquePromptTemplate",
    "ReleasedPromptQACritiquePromptTemplate",
]

#: The reply the critique prompt asks for when the draft has no factual problems. T2 stops on it
#: (``Critic.is_stop``), so the prompt and the stop check read this one constant.
NO_PROBLEMS_PHRASE = "No factual problems found"

#: Characters ``Critic.is_stop`` skips before looking for the phrase: whitespace and the markdown
#: marks a model may open a reply with ("- ", "* ", "**", "# ", "> ", backticks).
_STOP_LEADING_MARKS = " \t\r\n-*+#>_`"

#: The reply every RAGTruth QA request asks for when its passages cannot answer the question,
#: word for word from the released prompts (all 989 QA sources, checked 2026-11-17). An answer
#: that opens with it, ended by any punctuation ("..., as the passages ..."), gets no NLI
#: findings (D-239).
RAGTRUTH_QA_FALLBACK = "Unable to answer based on given passages."

#: Characters skipped before looking for ``RAGTRUTH_QA_FALLBACK``: whitespace and the quotes the
#: request puts around it, which a model may copy.
_FALLBACK_LEADING_MARKS = " \t\r\n\"'\u201c\u201d"

#: The label opening each passage in a RAGTruth QA ``evidence``: "passage 1:" to "passage 3:",
#: each after a blank line but the first (all 989 QA sources, checked 2026-11-17).
_RAGTRUTH_PASSAGE_LABEL = re.compile(r"(?:^|\n)passage \d+:")


@dataclass(frozen=True, slots=True)
class CritiquePromptTemplate:
    """A versioned instruction for the Critic's turn (D-043).

    Attributes:
        name: Stable template name.
        version: Version string recorded in the run manifest.
        instruction: The line sent before the article, the draft, and any flagged sentences.
        source_noun: What the source text is called in the prompt: its block label and the
            fact-checker's line. Taken word for word from the dataset's T0 prompt (D-227).
    """

    name: str
    version: str
    instruction: str
    source_noun: str = "article"

    def render(self, example: Example, draft: str, flagged: str) -> str:
        """The full user message for one critique call.

        Args:
            example: The item under work; its ``source`` is the text to check against.
            draft: The Generator's output being critiqued.
            flagged: Lines describing sentences the NLI tool found weakly supported, or empty.

        Returns:
            The instruction, the article, the draft, and the tool's findings if any.
        """
        body = (
            f"{self.instruction}\n\n{self.source_noun.capitalize()}:\n{example.source}\n\n"
            f"Summary:\n{draft}"
        )
        if flagged:
            body += (
                "\n\nAn automatic fact-checker flagged these summary sentences as not clearly "
                f"supported by the {self.source_noun}:\n{flagged}"
            )
        return body

    def weak_claims(self, tool: NLIFactCheckTool, example: Example, draft: str) -> list[WeakClaim]:
        """The NLI tool's findings on ``draft``: every draft sentence against the source's."""
        return tool.find_weak_claims(example.source, draft)

    @property
    def label(self) -> str:
        """``name@version``, as recorded in the manifest."""
        return f"{self.name}@{self.version}"


@dataclass(frozen=True, slots=True)
class QACritiquePromptTemplate(CritiquePromptTemplate):
    """The Critic's turn for grounded QA (D-238), in T1's ASQA layout (D-150).

    ``Question:`` and the passages in ALCE's format take the place of the article block, and the
    draft is labelled ``Answer``. The NLI tool scores each answer sentence, citation markers
    removed, against the sentences of each passage's text, without its ``Document [n](Title: …)``
    header.
    """

    def render(self, example: Example, draft: str, flagged: str) -> str:
        """The full user message for one critique call.

        Args:
            example: The item under work: its ``question``, and its passages as ``source``.
            draft: The Generator's answer being critiqued.
            flagged: Lines describing sentences the NLI tool found weakly supported, or empty.

        Returns:
            The instruction, the question and passages, the answer, and the tool's findings.

        Raises:
            AgentError: If the example has no question.
        """
        if example.question is None:
            raise AgentError(f"{self.label} needs a question; example {example.id!r} has none")
        body = (
            f"{self.instruction}\n\nQuestion: {example.question}\n\n{example.source}\n\n"
            f"Answer:\n{draft}"
        )
        if flagged:
            body += (
                "\n\nAn automatic fact-checker flagged these answer sentences as not clearly "
                f"supported by the {self.source_noun}:\n{flagged}"
            )
        return body

    def weak_claims(self, tool: NLIFactCheckTool, example: Example, draft: str) -> list[WeakClaim]:
        """The NLI tool's findings: answer sentences, uncited, against each passage's sentences."""
        import nltk

        premises = [
            sentence
            for passage in parse_passages(example.source)
            for sentence in nltk.tokenize.sent_tokenize(passage["text"])
        ]
        return tool.check_sentences(premises, remove_citations(draft))


@dataclass(frozen=True, slots=True)
class ReleasedPromptCritiquePromptTemplate(CritiquePromptTemplate):
    """The Critic's turn on RAGTruth Summary (D-239), around the item's released request (D-191).

    RAGTruth's ``source`` is the whole released prompt (D-159). The Critic sees it, without its
    closing ``output:`` cue, under a ``Request:`` label, so its own instruction stays apart from
    the request's. The NLI tool scores the draft against the sentences of ``evidence``, the news
    alone (D-160), never against the request's instruction lines.
    """

    #: The draft's block label, and the noun of the fact-checker's line.
    DRAFT_LABEL: ClassVar[str] = "Summary"

    def render(self, example: Example, draft: str, flagged: str) -> str:
        """The full user message for one critique call.

        Args:
            example: The item under work; its ``source`` is the released prompt.
            draft: The Generator's output being critiqued.
            flagged: Lines describing sentences the NLI tool found weakly supported, or empty.

        Returns:
            The instruction, the request, the draft, and the tool's findings if any.
        """
        body = (
            f"{self.instruction}\n\nRequest:\n{released_request(example.source)}\n\n"
            f"{self.DRAFT_LABEL}:\n{draft}"
        )
        if flagged:
            body += (
                f"\n\nAn automatic fact-checker flagged these {self.DRAFT_LABEL.lower()} sentences "
                f"as not clearly supported by the {self.source_noun}:\n{flagged}"
            )
        return body

    def weak_claims(self, tool: NLIFactCheckTool, example: Example, draft: str) -> list[WeakClaim]:
        """The NLI tool's findings: draft sentences against the sentences of the evidence."""
        return tool.find_weak_claims(example.evidence, draft)


@dataclass(frozen=True, slots=True)
class ReleasedPromptQACritiquePromptTemplate(ReleasedPromptCritiquePromptTemplate):
    """The Critic's turn on RAGTruth QA (D-239): the draft is an ``Answer``.

    The NLI tool scores each answer sentence against the sentences of each passage, its
    ``passage n:`` label removed, so no premise spans two passages (as D-238 does for ASQA). An
    answer that opens with ``RAGTRUTH_QA_FALLBACK`` gets no findings: it declines, as the request
    allows, and the reason a model may add ("The passages do not mention ...") is about the
    passages, which no passage sentence can entail. The Critic still judges it from the request.
    """

    DRAFT_LABEL: ClassVar[str] = "Answer"

    def weak_claims(self, tool: NLIFactCheckTool, example: Example, draft: str) -> list[WeakClaim]:
        """The NLI tool's findings: answer sentences against each passage's sentences."""
        import nltk

        if (
            draft.lstrip(_FALLBACK_LEADING_MARKS)
            .casefold()
            .startswith(RAGTRUTH_QA_FALLBACK.rstrip(".").casefold())
        ):
            return []
        premises = [
            sentence
            for passage in _RAGTRUTH_PASSAGE_LABEL.split(example.evidence)
            for sentence in nltk.tokenize.sent_tokenize(passage)
        ]
        return tool.check_sentences(premises, draft)


#: D-043: zero-shot, task-only wording sized for small 7-8B models, same spirit as D-016/D-042.
XSUM_CRITIQUE = CritiquePromptTemplate(
    name="xsum_critique",
    version="v1",
    instruction=(
        "List the factual problems in the summary below, using only the article as evidence. "
        f"Be brief and specific. If there are none, reply with exactly: {NO_PROBLEMS_PHRASE}."
    ),
)

#: D-043: identical wording to XSUM_CRITIQUE; the instruction does not depend on sentence count.
CNNDM_CRITIQUE = CritiquePromptTemplate(
    name="cnndm_critique",
    version="v1",
    instruction=(
        "List the factual problems in the summary below, using only the article as evidence. "
        f"Be brief and specific. If there are none, reply with exactly: {NO_PROBLEMS_PHRASE}."
    ),
)

#: D-227: XSUM_CRITIQUE's wording with D-043's source noun, "dialogue snippet", in every place
#: the article is named.
SAMSUM_CRITIQUE = CritiquePromptTemplate(
    name="samsum_critique",
    version="v1",
    instruction=(
        "List the factual problems in the summary below, using only the dialogue snippet as "
        "evidence. Be brief and specific. If there are none, reply with exactly: "
        f"{NO_PROBLEMS_PHRASE}."
    ),
    source_noun="dialogue snippet",
)

#: D-238: XSUM_CRITIQUE's frame with T0's ALCE nouns ("search results", "answer") and T1's ASQA
#: scope (D-150): a sentence that cites no search result, or cites ones that do not support it.
ASQA_CRITIQUE = QACritiquePromptTemplate(
    name="asqa_critique",
    version="v1",
    instruction=(
        "List the factual problems in the answer below, using only the search results as "
        "evidence, including any sentence that cites no search result or cites search results "
        "that do not support it. Be brief and specific. If there are none, reply with exactly: "
        f"{NO_PROBLEMS_PHRASE}."
    ),
    source_noun="search results",
)

#: D-239: XSUM_CRITIQUE's wording with T0's noun for RAGTruth QA's context, "passages", and
#: "answer" for "summary"; T1's RAGTruth QA feedback changes only the same nouns (D-191).
RAGTRUTH_QA_CRITIQUE = ReleasedPromptQACritiquePromptTemplate(
    name="ragtruth_qa_critique",
    version="v1",
    instruction=(
        "List the factual problems in the answer below, using only the passages as evidence. "
        f"Be brief and specific. If there are none, reply with exactly: {NO_PROBLEMS_PHRASE}."
    ),
    source_noun="passages",
)

#: D-239: XSUM_CRITIQUE's wording with T0's noun for RAGTruth Summary's source, "news" (the
#: request reads "Summarize the following news"), as D-227 takes SAMSum's.
RAGTRUTH_SUMMARY_CRITIQUE = ReleasedPromptCritiquePromptTemplate(
    name="ragtruth_summary_critique",
    version="v1",
    instruction=(
        "List the factual problems in the summary below, using only the news as evidence. "
        f"Be brief and specific. If there are none, reply with exactly: {NO_PROBLEMS_PHRASE}."
    ),
    source_noun="news",
)

#: Dataset name -> the Critic's template. A dataset without an entry cannot be critiqued for.
CRITIQUE_TEMPLATES: dict[str, CritiquePromptTemplate] = {
    "tier1_xsum": XSUM_CRITIQUE,
    "tier1_cnndm": CNNDM_CRITIQUE,
    "tier1_samsum": SAMSUM_CRITIQUE,
    "tier2_asqa": ASQA_CRITIQUE,
    "tier3_ragtruth_qa": RAGTRUTH_QA_CRITIQUE,
    "tier3_ragtruth_summary": RAGTRUTH_SUMMARY_CRITIQUE,
}


@AGENTS.register("critic")
class Critic(Agent):
    """Scrutinizes a Generator draft against its article, using a shared NLI tool plus one call.

    The tool runs first (code-driven, not the model invoking a function): it scores every draft
    sentence against every article sentence and flags the ones not clearly entailed. Those
    findings are spliced into the single LLM call that phrases the critique -- this is the
    "access to tools" T2 design decision (2026-09-29): a small model consulting a deterministic
    checker's output, not the model driving tool calls itself.

    Args:
        cfg: Selects the prompt template by dataset and supplies the request seed.
        client: The serving client.
        tool: The NLI fact-check tool. Built by ``_build_tool`` when not given -- the
            resident-model pattern every ``Metric`` already follows. Tests inject a fake to
            avoid loading the real DeBERTa checkpoint.

    Raises:
        AgentError: If no critique template exists for the dataset.
    """

    ROLE = "critic"

    #: D-044/D-048: persona line folded into the user prompt of every Critic call -- never sent
    #: as a separate system message (D-048 supersedes D-045's approach). Short and task-only,
    #: matching Generator's.
    SYSTEM_PROMPT = (
        "You are a fact-checking assistant. Follow the instruction exactly and reply with only "
        "the requested critique."
    )

    def __init__(
        self, cfg: AgentConfig, client: ChatClient, tool: NLIFactCheckTool | None = None
    ) -> None:
        super().__init__(cfg, client)
        try:
            self._template = CRITIQUE_TEMPLATES[cfg.dataset]
        except KeyError:
            raise AgentError(
                f"no Critic prompt template for dataset {cfg.dataset!r}; available: "
                f"{', '.join(sorted(CRITIQUE_TEMPLATES))}"
            ) from None
        self._tool = tool if tool is not None else self._build_tool()

    def _build_tool(self) -> NLIFactCheckTool | None:
        """The NLI tool this Critic consults before writing its critique.

        A subclass overrides this to return ``None`` and critique from the article and draft
        alone, with no deterministic checker's findings spliced in (D-049).
        """
        # D-228: on the GPU beside vLLM, batched. It was forced to CPU after vLLM refused to start
        # with this model on the GPU (A10G, 2026-10-05: 20.03/22.06 GiB left, under vLLM's 0.92
        # target); on CPU, NLI was 75-95% of a run's time. t2_critique_revise.yaml now lowers
        # vLLM's memory share to 0.75 so both fit.
        return NLIFactCheckTool()

    @property
    def prompt_templates(self) -> Mapping[str, str]:
        """The one template this role sends."""
        return {self._template.name: self._template.label}

    def is_stop(self, message: Message) -> bool:
        """Whether a critique says the draft has no factual problems, ending T2's loop.

        True when the text, after leading whitespace and markdown list or emphasis marks, starts
        with ``NO_PROBLEMS_PHRASE`` in any letter case; whatever follows the phrase is ignored.
        Mistral-7B-Instruct-v0.3 often opens with the phrase and then explains why, which an
        exact-match check counted as a critique. Any other opening -- a blank reply, a listed
        problem, or the phrase inside a sentence ("There are no factual problems found") -- is
        a critique to revise from, not a stop. No model output is post-processed beyond this.

        Args:
            message: A message this role produced.

        Returns:
            True if the critiqued draft is final.
        """
        text = message.content.lstrip(_STOP_LEADING_MARKS)
        return text.casefold().startswith(NO_PROBLEMS_PHRASE.casefold())

    def act(self, state: AgentState) -> Message:
        """Critique the most recent Generator draft in ``state.history``.

        Args:
            state: The example and round. The last message in history must be the draft to
                critique.

        Returns:
            The critique text as a message, with cost, latency and finish reason.

        Raises:
            AgentError: If history is empty.
            ServingError: If the model call fails.
        """
        if not state.history:
            raise AgentError("the Critic needs a prior Generator message to critique")
        draft = state.history[-1].content
        if self._tool is None:
            flagged = ""
        else:
            weak_claims = self._template.weak_claims(self._tool, state.example, draft)
            flagged = "\n".join(
                f'- "{claim.sentence}" ({claim.label.lower()})' for claim in weak_claims
            )
        prompt = f"{self.SYSTEM_PROMPT}\n\n{self._template.render(state.example, draft, flagged)}"
        completion = self._client.complete(prompt, seed=self._seed)
        return Message(
            role=self.ROLE,
            content=completion.text,
            round_index=state.round_index,
            token_cost=completion.token_cost,
            latency_s=completion.latency_s,
            finish_reason=completion.finish_reason,
        )


@AGENTS.register("critic_no_nli")
class CriticNoNLI(Critic):
    """Critiques the Generator's draft from the article and draft alone (D-049).

    No NLI tool is ever built or consulted -- the model judges factual consistency entirely
    from context, with no deterministic checker's findings spliced into its prompt. Everything
    else (the critique wording, the persona, the one-call contract) is identical to ``Critic``.
    """

    def _build_tool(self) -> None:
        return None
