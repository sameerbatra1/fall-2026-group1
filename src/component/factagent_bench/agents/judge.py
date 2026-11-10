"""The Judge role of T3: says whether one summary is faithful to its article, one summary per
call (D-174), and on a tie says which of two summaries is more faithful, and why (D-178)."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from dataclasses import dataclass

from ..config import AgentConfig
from ..registry import AGENTS
from ..seeding import make_sampling_rng
from ..serving.base import ChatClient
from ..types import AgentState, Example, Message
from .base import Agent, AgentError, VersionedTemplate
from .generator import QASourceMixin
from .self_refine_prompts import released_request

__all__ = [
    "ASQA_JUDGE",
    "ASQA_JUDGE_PAIRWISE",
    "CNNDM_JUDGE",
    "CNNDM_JUDGE_PAIRWISE",
    "JUDGE_TEMPLATES",
    "PAIRWISE_TEMPLATES",
    "SAMSUM_JUDGE",
    "SAMSUM_JUDGE_PAIRWISE",
    "XSUM_JUDGE",
    "XSUM_JUDGE_PAIRWISE",
    "Judge",
    "JudgePromptTemplate",
    "PairwisePromptTemplate",
    "QAJudgePromptTemplate",
    "QAPairwisePromptTemplate",
    "RAGTRUTH_QA_JUDGE",
    "RAGTRUTH_QA_JUDGE_PAIRWISE",
    "RAGTRUTH_SUMMARY_JUDGE",
    "RAGTRUTH_SUMMARY_JUDGE_PAIRWISE",
    "ReleasedRequestJudgePromptTemplate",
    "ReleasedRequestPairwisePromptTemplate",
]

#: Bytes of the SHA-256 digest that seed one example's coin flip: 4 bytes fit any seed range.
_TIE_SEED_BYTES = 4
#: Characters stripped from the reply's first word before it is read, e.g. "**Yes.**".
_REPLY_PUNCTUATION = "*_.,:;!\"'`"


@dataclass(frozen=True, slots=True)
class JudgePromptTemplate(VersionedTemplate):
    """A versioned yes/no faithfulness question about one summary.

    Attributes:
        instruction: The question, sent before the article and the summary.
        yes: The reply word that means faithful, compared in lower case.
        no: The reply word that means unfaithful, compared in lower case.
        source_label: What the source block is called: ``Article`` (D-174); SAMSum's
            ``Dialogue`` (D-196).
        output_label: What the judged output is called: ``Summary`` (D-174); ASQA's ``Answer``
            (D-196).
    """

    instruction: str
    yes: str
    no: str
    source_label: str = "Article"
    output_label: str = "Summary"

    def render(self, example: Example, summary: str) -> str:
        """The full user message for one judgement.

        Args:
            example: The item under work; its ``source`` is the article.
            summary: The summary being judged.

        Returns:
            The instruction, the article, then the summary.
        """
        return (
            f"{self.instruction}\n\n{self._item_source(example)}\n\n{self.output_label}:\n{summary}"
        )

    def _item_source(self, example: Example) -> str:
        return f"{self.source_label}:\n{example.source}"


@dataclass(frozen=True, slots=True)
class QAJudgePromptTemplate(QASourceMixin, JudgePromptTemplate):
    """The Yes/No question for grounded QA: the question and passages replace the article, in
    T0's layout (D-118), and the judged output is an answer (D-196)."""


#: D-174: one summary per call, so the judge has no position to prefer, and the same question can
#: be checked on AggreFact-XSum's human labels before the judge backbone is chosen.
XSUM_JUDGE = JudgePromptTemplate(
    name="xsum_judge",
    version="v1",
    instruction=(
        "Is every fact in the summary below supported by the article? "
        "Reply with exactly one word: Yes or No."
    ),
    yes="yes",
    no="no",
)

#: D-196: XSUM_JUDGE's question, under its own name for CNN/DM.
CNNDM_JUDGE = JudgePromptTemplate(
    name="cnndm_judge",
    version="v1",
    instruction=XSUM_JUDGE.instruction,
    yes="yes",
    no="no",
)

#: D-196: XSUM_JUDGE's question about a dialogue.
SAMSUM_JUDGE = JudgePromptTemplate(
    name="samsum_judge",
    version="v1",
    instruction=(
        "Is every fact in the summary below supported by the dialogue? "
        "Reply with exactly one word: Yes or No."
    ),
    yes="yes",
    no="no",
    source_label="Dialogue",
)

#: D-196: XSUM_JUDGE's question about an answer and the search results it was written from.
ASQA_JUDGE = QAJudgePromptTemplate(
    name="asqa_judge",
    version="v1",
    instruction=(
        "Is every fact in the answer below supported by the search results? "
        "Reply with exactly one word: Yes or No."
    ),
    yes="yes",
    no="no",
    output_label="Answer",
)


class ReleasedRequestMixin:
    """Shows a RAGTruth source as its released request under ``source_label``, without the
    ``output:`` cue (D-191), so the request reads as material to check, not a task (D-197)."""

    __slots__ = ()

    def _item_source(self, example: Example) -> str:
        return f"{self.source_label}:\n{released_request(example.source)}"


@dataclass(frozen=True, slots=True)
class ReleasedRequestJudgePromptTemplate(ReleasedRequestMixin, JudgePromptTemplate):
    """The Yes/No question for RAGTruth: the released request replaces the article (D-197)."""


#: D-197: ASQA_JUDGE's question about the passages in RAGTruth's released request.
RAGTRUTH_QA_JUDGE = ReleasedRequestJudgePromptTemplate(
    name="ragtruth_qa_judge",
    version="v1",
    instruction=(
        "Is every fact in the answer below supported by the passages in the request? "
        "Reply with exactly one word: Yes or No."
    ),
    yes="yes",
    no="no",
    source_label="Request",
    output_label="Answer",
)

#: D-197: XSUM_JUDGE's question about the news in RAGTruth's released request.
RAGTRUTH_SUMMARY_JUDGE = ReleasedRequestJudgePromptTemplate(
    name="ragtruth_summary_judge",
    version="v1",
    instruction=(
        "Is every fact in the summary below supported by the news in the request? "
        "Reply with exactly one word: Yes or No."
    ),
    yes="yes",
    no="no",
    source_label="Request",
)

#: Dataset name -> the Judge's template. A dataset without an entry cannot be judged.
JUDGE_TEMPLATES: dict[str, JudgePromptTemplate] = {
    "tier1_xsum": XSUM_JUDGE,
    "tier1_cnndm": CNNDM_JUDGE,
    "tier1_samsum": SAMSUM_JUDGE,
    "tier2_asqa": ASQA_JUDGE,
    "tier3_ragtruth_qa": RAGTRUTH_QA_JUDGE,
    "tier3_ragtruth_summary": RAGTRUTH_SUMMARY_JUDGE,
}


@dataclass(frozen=True, slots=True)
class PairwisePromptTemplate(VersionedTemplate):
    """A versioned question asking which of two summaries is more faithful, and why.

    Attributes:
        instruction: The question, sent before the article and the two summaries.
        first: The label of the summary shown first; the reply's first word, in lower case.
        second: The label of the summary shown second.
        source_label: What the source block is called, as in :class:`JudgePromptTemplate`.
        output_label: What each compared output is called, as in :class:`JudgePromptTemplate`.
    """

    instruction: str
    first: str
    second: str
    source_label: str = "Article"
    output_label: str = "Summary"

    def render(self, example: Example, first: str, second: str) -> str:
        """The full user message: the instruction, the article, then both summaries, labelled."""
        return (
            f"{self.instruction}\n\n{self._item_source(example)}\n\n"
            f"{self.output_label} {self.first}:\n{first}\n\n"
            f"{self.output_label} {self.second}:\n{second}"
        )

    def _item_source(self, example: Example) -> str:
        return f"{self.source_label}:\n{example.source}"


@dataclass(frozen=True, slots=True)
class QAPairwisePromptTemplate(QASourceMixin, PairwisePromptTemplate):
    """The tie-break question for grounded QA: the question and passages replace the article
    (D-196)."""


#: D-178: asked only when the Yes/No question does not separate the two summaries. The reason is
#: recorded so a reader can see why the judge chose; only the first word is read.
XSUM_JUDGE_PAIRWISE = PairwisePromptTemplate(
    name="xsum_judge_pairwise",
    version="v1",
    instruction=(
        "Which summary below is more faithful to the article, with fewer facts that the article "
        "does not support? Reply with A or B on the first line, then one sentence saying why."
    ),
    first="A",
    second="B",
)

#: D-196: XSUM_JUDGE_PAIRWISE's question, under its own name for CNN/DM.
CNNDM_JUDGE_PAIRWISE = PairwisePromptTemplate(
    name="cnndm_judge_pairwise",
    version="v1",
    instruction=XSUM_JUDGE_PAIRWISE.instruction,
    first="A",
    second="B",
)

#: D-196: XSUM_JUDGE_PAIRWISE's question about a dialogue.
SAMSUM_JUDGE_PAIRWISE = PairwisePromptTemplate(
    name="samsum_judge_pairwise",
    version="v1",
    instruction=(
        "Which summary below is more faithful to the dialogue, with fewer facts that the "
        "dialogue does not support? Reply with A or B on the first line, then one sentence "
        "saying why."
    ),
    first="A",
    second="B",
    source_label="Dialogue",
)

#: D-196: XSUM_JUDGE_PAIRWISE's question about two answers and their search results.
ASQA_JUDGE_PAIRWISE = QAPairwisePromptTemplate(
    name="asqa_judge_pairwise",
    version="v1",
    instruction=(
        "Which answer below is more faithful to the search results, with fewer facts that the "
        "search results do not support? Reply with A or B on the first line, then one sentence "
        "saying why."
    ),
    first="A",
    second="B",
    output_label="Answer",
)


@dataclass(frozen=True, slots=True)
class ReleasedRequestPairwisePromptTemplate(ReleasedRequestMixin, PairwisePromptTemplate):
    """The tie-break question for RAGTruth: the released request replaces the article (D-197)."""


#: D-197: ASQA_JUDGE_PAIRWISE's question about the passages in RAGTruth's released request.
RAGTRUTH_QA_JUDGE_PAIRWISE = ReleasedRequestPairwisePromptTemplate(
    name="ragtruth_qa_judge_pairwise",
    version="v1",
    instruction=(
        "Which answer below is more faithful to the passages in the request, with fewer facts "
        "that the passages do not support? Reply with A or B on the first line, then one "
        "sentence saying why."
    ),
    first="A",
    second="B",
    source_label="Request",
    output_label="Answer",
)

#: D-197: XSUM_JUDGE_PAIRWISE's question about the news in RAGTruth's released request.
RAGTRUTH_SUMMARY_JUDGE_PAIRWISE = ReleasedRequestPairwisePromptTemplate(
    name="ragtruth_summary_judge_pairwise",
    version="v1",
    instruction=(
        "Which summary below is more faithful to the news in the request, with fewer facts "
        "that the news does not support? Reply with A or B on the first line, then one "
        "sentence saying why."
    ),
    first="A",
    second="B",
    source_label="Request",
)

#: Dataset name -> the Judge's tie-break template.
PAIRWISE_TEMPLATES: dict[str, PairwisePromptTemplate] = {
    "tier1_xsum": XSUM_JUDGE_PAIRWISE,
    "tier1_cnndm": CNNDM_JUDGE_PAIRWISE,
    "tier1_samsum": SAMSUM_JUDGE_PAIRWISE,
    "tier2_asqa": ASQA_JUDGE_PAIRWISE,
    "tier3_ragtruth_qa": RAGTRUTH_QA_JUDGE_PAIRWISE,
    "tier3_ragtruth_summary": RAGTRUTH_SUMMARY_JUDGE_PAIRWISE,
}


@AGENTS.register("judge")
class Judge(Agent):
    """Judges the summary in the last message of ``state.history`` against the article.

    Args:
        cfg: Selects the template by dataset and supplies the request seed, which also seeds the
            coin flip.
        client: The serving client.

    Raises:
        AgentError: If no judge template exists for the dataset.
    """

    ROLE = "judge"

    #: Folded into the user prompt only when a topology asks for it; T3 does not (D-174).
    SYSTEM_PROMPT = (
        "You are a fact-checking assistant. Follow the instruction exactly and reply with only "
        "the requested answer."
    )

    def __init__(self, cfg: AgentConfig, client: ChatClient) -> None:
        super().__init__(cfg, client)
        try:
            self._template = JUDGE_TEMPLATES[cfg.dataset]
            self._pairwise = PAIRWISE_TEMPLATES[cfg.dataset]
        except KeyError:
            raise AgentError(
                f"no Judge prompt template for dataset {cfg.dataset!r}; available: "
                f"{', '.join(sorted(JUDGE_TEMPLATES))}"
            ) from None

    @property
    def prompt_templates(self) -> Mapping[str, str]:
        """The Yes/No template and the tie-break template."""
        return {
            self._template.name: self._template.label,
            self._pairwise.name: self._pairwise.label,
        }

    def act(self, state: AgentState) -> Message:
        """Judge the summary in the last message of ``state.history``.

        Args:
            state: The example and round; the last message in history holds the summary.

        Returns:
            The judge's reply as a message, with cost, latency and finish reason.

        Raises:
            AgentError: If history is empty.
            ServingError: If the model call fails.
        """
        if not state.history:
            raise AgentError("the Judge needs a summary to judge")
        prompt = self._template.render(state.example, state.history[-1].content)
        if state.include_role_preface:
            prompt = f"{self.SYSTEM_PROMPT}\n\n{prompt}"
        return self._message(state, self._client.complete(prompt, seed=self._seed))

    def verdict(self, message: Message) -> bool | None:
        """Read a reply as faithful (True), unfaithful (False) or unreadable (None).

        Only the first word counts, ignoring case and surrounding punctuation, so "Yes." and
        "**No**" are read and "The summary is..." is not.
        """
        words = message.content.split()
        if not words:
            return None
        first = words[0].strip(_REPLY_PUNCTUATION).lower()
        if first == self._template.yes:
            return True
        if first == self._template.no:
            return False
        return None

    def compare(
        self, example: Example, first: Message, second: Message, round_index: int
    ) -> Message:
        """Ask which of two summaries is more faithful; ``first`` is shown as A.

        Returns:
            The reply as a message: A or B on its first line, then the reason.

        Raises:
            ServingError: If the model call fails.
        """
        prompt = self._pairwise.render(example, first.content, second.content)
        state = AgentState(example, (first, second), round_index, include_role_preface=False)
        return self._message(state, self._client.complete(prompt, seed=self._seed))

    def choice(self, message: Message) -> int | None:
        """Read a comparison reply: 0 for the summary shown first, 1 for second, None if neither.

        Only the first word counts, ignoring case and surrounding punctuation, so "B." and
        "**A**" are read.
        """
        words = message.content.split()
        if not words:
            return None
        first = words[0].strip(_REPLY_PUNCTUATION).lower()
        labels = (self._pairwise.first.lower(), self._pairwise.second.lower())
        return labels.index(first) if first in labels else None

    def tie_break(self, example: Example, n_options: int, purpose: str = "") -> int:
        """A seeded draw among ``n_options``, the same for the same run seed, example and purpose.

        Args:
            example: The item under work; its ID and the run seed seed the draw.
            n_options: How many options to choose among. At least 1.
            purpose: Separates independent draws for one example, e.g. the order the two
                summaries are shown in and the coin flip after an unreadable comparison.

        Returns:
            An index in ``range(n_options)``.
        """
        digest = hashlib.sha256(f"{self._seed}:{example.id}:{purpose}".encode()).digest()
        seed = int.from_bytes(digest[:_TIE_SEED_BYTES], "big")
        return make_sampling_rng(seed).randrange(n_options)
