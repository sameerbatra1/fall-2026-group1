"""T1 Self-Refine's refine prompts: the Generator's rewrite step (D-101), one template per dataset.

The Generator role sends these templates. They live here, not in ``generator.py``, so that T1's
prompts and T1's per-dataset registry sit in T1's own modules, next to its feedback prompts
(``self_feedback.py``) and worked examples (``self_refine_examples.py``). A new T1 dataset then
does not edit the module that T0's and T2's prompts share (D-190). ``generator.py`` re-exports
every name below, so existing imports keep working.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import ClassVar

from ..datasets.asqa import format_passages
from ..types import Example, Message
from .base import AgentError, VersionedTemplate
from .self_refine_examples import (
    ASQA_SELF_REFINE_EXAMPLES,
    CNNDM_SELF_REFINE_EXAMPLES,
    RAGTRUTH_QA_SELF_REFINE_EXAMPLES,
    RAGTRUTH_SUMMARY_SELF_REFINE_EXAMPLES,
    SAMSUM_SELF_REFINE_EXAMPLES,
    XSUM_SELF_REFINE_EXAMPLES,
    FewShotExample,
    QASelfRefineExample,
)

__all__ = [
    "ASQA_SELF_REFINE",
    "CNNDM_SELF_REFINE",
    "RAGTRUTH_QA_SELF_REFINE",
    "RAGTRUTH_SUMMARY_SELF_REFINE",
    "REFINE_TEMPLATES",
    "SAMSUM_SELF_REFINE",
    "XSUM_SELF_REFINE",
    "QASelfRefinePromptTemplate",
    "QASourceMixin",
    "ReleasedPromptQASelfRefinePromptTemplate",
    "ReleasedPromptSelfRefinePromptTemplate",
    "ReleasedPromptSourceMixin",
    "SelfRefinePromptTemplate",
    "released_request",
]

#: The line that ends every RAGTruth released prompt, cueing the model's reply (D-159). T1's
#: feedback and refine prompts show the request without it, as their own labels follow (D-191).
RAGTRUTH_OUTPUT_CUE = "\noutput:"


def released_request(prompt: str) -> str:
    """A RAGTruth released prompt without its closing ``output:`` cue (D-191).

    Args:
        prompt: The released prompt, verbatim (D-159).

    Returns:
        The prompt up to the cue, trailing whitespace removed.

    Raises:
        AgentError: If the prompt does not end with the cue.
    """
    if not prompt.endswith(RAGTRUTH_OUTPUT_CUE):
        raise AgentError(f"a RAGTruth released prompt must end with {RAGTRUTH_OUTPUT_CUE!r}")
    return prompt[: -len(RAGTRUTH_OUTPUT_CUE)].rstrip()


@dataclass(frozen=True, slots=True)
class SelfRefinePromptTemplate(VersionedTemplate):
    """A versioned few-shot instruction for Self-Refine's refine step, sent as chat turns (D-110).

    The item under work is shown with every earlier summary and the feedback on each, oldest
    first: the refine step sees its whole history (Madaan et al. 2023, §2, Eq. 4). Each worked
    example is one earlier user message (the instruction, its article, its draft as summary 1 and
    that draft's feedback) answered by one assistant message (its revision). The item under work
    is the final user message, opened by ``target_label`` so that it is not mistaken for another
    example.

    Attributes:
        instruction: The task, repeated at the top of every user message.
        target_label: The line that opens the final user message, naming it as the item to
            rewrite.
        examples: Worked examples, all sent, in this order.
        source_label: What the source block is called (D-104: ``Article``; SAMSum's dialogue,
            D-191).
    """

    #: What each output in the history is called (D-104).
    OUTPUT_LABEL: ClassVar[str] = "Summary"

    instruction: str
    target_label: str
    examples: tuple[FewShotExample, ...] | tuple[QASelfRefineExample, ...]
    source_label: str = "Article"

    def turns(self) -> tuple[tuple[str, str], ...]:
        """The worked examples as (user, assistant) message pairs, oldest first.

        Returns:
            One pair per example: the instruction with its source, draft and feedback, then its
            revision.
        """
        return tuple(
            (self._body(self._example_source(e), [(e.draft, e.feedback)]), e.revised)
            for e in self.examples
        )

    def render(self, example: Example, history: Sequence[Message]) -> str:
        """The final user message for one refine call.

        Args:
            example: The item under work; its ``source`` is the article.
            history: Outputs and feedback alternating, oldest first, ending in feedback.

        Returns:
            The instruction, ``target_label``, then the source and the numbered outputs and
            feedback.
        """
        pairs = [(s.content, f.content) for s, f in zip(history[0::2], history[1::2], strict=True)]
        return self._body(self._item_source(example), pairs, self.target_label)

    def _example_source(self, example: FewShotExample) -> str:
        return f"{self.source_label}:\n{example.article}"

    def _item_source(self, example: Example) -> str:
        return f"{self.source_label}:\n{example.source}"

    def _body(self, source: str, pairs: Sequence[tuple[str, str]], label: str | None = None) -> str:
        blocks = [self.instruction, *([label] if label else []), source]
        for number, (output, feedback) in enumerate(pairs, start=1):
            blocks += [
                f"{self.OUTPUT_LABEL} {number}:\n{output}",
                f"Feedback {number}:\n{feedback}",
            ]
        return "\n\n".join(blocks)


class QASourceMixin:
    """Shows a grounded-QA source as the question, then its passages in ALCE's format (D-150).

    The same layout as :class:`~.generator.FewShotQAPromptTemplate`'s user messages (D-118),
    shared by T1's ASQA feedback and refine templates in place of their ``Article:`` block.
    """

    __slots__ = ()

    def _example_source(self, example: QASelfRefineExample) -> str:
        passages = format_passages(example.qa.passage_records())
        return f"Question: {example.qa.question}\n\n{passages}"

    def _item_source(self, example: Example) -> str:
        if example.question is None:
            raise AgentError(f"{self.label} needs a question; example {example.id!r} has none")
        return f"Question: {example.question}\n\n{example.source}"


@dataclass(frozen=True, slots=True)
class QASelfRefinePromptTemplate(QASourceMixin, SelfRefinePromptTemplate):
    """Self-Refine's refine step for grounded QA: the question and passages replace the article,
    and the history numbers answers instead of summaries (D-150)."""

    OUTPUT_LABEL: ClassVar[str] = "Answer"


class ReleasedPromptSourceMixin:
    """Shows a RAGTruth source as its released request, without the ``output:`` cue (D-191).

    RAGTruth's ``source`` is the whole released prompt (D-159), which already holds the task, the
    question or word limit, and the passages or news. T1's feedback and refine prompts show that
    request unchanged in place of their ``Article:`` block, for the worked examples (their
    ``article`` is a train prompt) and for the item under work alike.
    """

    __slots__ = ()

    def _example_source(self, example: FewShotExample) -> str:
        return released_request(example.article)

    def _item_source(self, example: Example) -> str:
        return released_request(example.source)


@dataclass(frozen=True, slots=True)
class ReleasedPromptSelfRefinePromptTemplate(ReleasedPromptSourceMixin, SelfRefinePromptTemplate):
    """The refine step on RAGTruth Summary: the released request replaces the article (D-191)."""


@dataclass(frozen=True, slots=True)
class ReleasedPromptQASelfRefinePromptTemplate(ReleasedPromptSourceMixin, SelfRefinePromptTemplate):
    """The refine step on RAGTruth QA: the released request replaces the article, and the
    history numbers answers instead of summaries (D-191)."""

    OUTPUT_LABEL: ClassVar[str] = "Answer"


#: D-104 wording: rewrite the latest summary from its feedback, using only the article. "One
#: sentence" restates D-016's task format; it is not length feedback. D-110 layout: chat turns,
#: and the item under work labelled explicitly.
XSUM_SELF_REFINE = SelfRefinePromptTemplate(
    name="xsum_self_refine",
    version="v2",
    instruction=(
        "Rewrite the latest summary so that it fixes every problem listed in its feedback. Use "
        "only information stated in the article. Keep it to one sentence. Reply with only the "
        "rewritten summary."
    ),
    target_label="Now rewrite the latest summary of the article below.",
    examples=XSUM_SELF_REFINE_EXAMPLES,
)

#: D-150: D-104's refine sentences around T0's ALCE instruction (D-118), word for word, so a rewrite
#: is held to the same task and citation rules as the draft. D-110 layout.
ASQA_SELF_REFINE = QASelfRefinePromptTemplate(
    name="asqa_self_refine",
    version="v1",
    instruction=(
        "Rewrite the latest answer so that it fixes every problem listed in its feedback. Use only "
        "information stated in the search results. Write an accurate, engaging, and concise "
        "answer in an unbiased and journalistic tone. Always cite for any factual claim. When "
        "citing several search results, use [1][2][3]. Cite at least one document and at most "
        "three documents in each sentence. If multiple documents support the sentence, only cite "
        "a minimum sufficient subset of the documents. Reply with only the rewritten answer."
    ),
    target_label="Now rewrite the latest answer to the question below.",
    examples=ASQA_SELF_REFINE_EXAMPLES,
)

#: D-191: XSUM_SELF_REFINE with D-037's three-sentence count.
CNNDM_SELF_REFINE = SelfRefinePromptTemplate(
    name="cnndm_self_refine",
    version="v1",
    instruction=(
        "Rewrite the latest summary so that it fixes every problem listed in its feedback. Use "
        "only information stated in the article. Keep it to three sentences. Reply with only the "
        "rewritten summary."
    ),
    target_label="Now rewrite the latest summary of the article below.",
    examples=CNNDM_SELF_REFINE_EXAMPLES,
)

#: D-191: XSUM_SELF_REFINE about a dialogue; D-043 sets no length, so none is restated.
SAMSUM_SELF_REFINE = SelfRefinePromptTemplate(
    name="samsum_self_refine",
    version="v1",
    instruction=(
        "Rewrite the latest summary so that it fixes every problem listed in its feedback. Use "
        "only information stated in the dialogue. Reply with only the rewritten summary."
    ),
    target_label="Now rewrite the latest summary of the dialogue below.",
    examples=SAMSUM_SELF_REFINE_EXAMPLES,
    source_label="Dialogue",
)

#: D-191: D-104's refine sentences around the item's own released request (D-159), which keeps the
#: question, the passages and the fallback sentence for unanswerable questions.
RAGTRUTH_QA_SELF_REFINE = ReleasedPromptQASelfRefinePromptTemplate(
    name="ragtruth_qa_self_refine",
    version="v1",
    instruction=(
        "Rewrite the latest answer so that it fixes every problem listed in its feedback, "
        "following the request below. Use only information stated in the passages. Reply with "
        "only the rewritten answer."
    ),
    target_label="Now rewrite the latest answer to the request below.",
    examples=RAGTRUTH_QA_SELF_REFINE_EXAMPLES,
)

#: D-191: D-104's refine sentences around the item's own released request (D-159), which keeps its
#: word limit.
RAGTRUTH_SUMMARY_SELF_REFINE = ReleasedPromptSelfRefinePromptTemplate(
    name="ragtruth_summary_self_refine",
    version="v1",
    instruction=(
        "Rewrite the latest summary so that it fixes every problem listed in its feedback, "
        "following the request below, including its word limit. Use only information stated in "
        "the article. Reply with only the rewritten summary."
    ),
    target_label="Now rewrite the latest summary for the request below.",
    examples=RAGTRUTH_SUMMARY_SELF_REFINE_EXAMPLES,
)

#: Dataset name -> the refine template: XSum (D-105), ASQA (D-150), CNN/DM, SAMSum and RAGTruth
#: (D-191). Another dataset gets one with worked examples from its own train split.
REFINE_TEMPLATES: dict[str, SelfRefinePromptTemplate] = {
    "tier1_xsum": XSUM_SELF_REFINE,
    "tier2_asqa": ASQA_SELF_REFINE,
    "tier1_cnndm": CNNDM_SELF_REFINE,
    "tier1_samsum": SAMSUM_SELF_REFINE,
    "tier3_ragtruth_qa": RAGTRUTH_QA_SELF_REFINE,
    "tier3_ragtruth_summary": RAGTRUTH_SUMMARY_SELF_REFINE,
}
