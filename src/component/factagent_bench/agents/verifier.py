"""The Verifier role of T4: breaks the latest draft into atomic facts with FActScore's prompt (Min
et al. 2023) and checks every fact against the article with the shared NLI tool (D-253), run on
the GPU in batches of article sentences (D-216), and against runs of consecutive sentences for a
fact no single sentence entails (D-218). On ASQA it checks the answer's facts, citation markers
removed, against the five search results, one passage at a time (D-220). On SAMSum it checks
the summary's facts against the dialogue turn by turn, one ``Speaker: message`` line each
(D-221). On RAGTruth it checks against the news, or the three passages one at a time, and passes
a QA answer that opens with RAGTruth's fallback sentence unchecked (D-230)."""

from __future__ import annotations

import re
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..config import AgentConfig
from ..datasets.asqa import parse_passages
from ..logging_utils import get_logger
from ..registry import AGENTS
from ..serving.base import ChatClient, Completion
from ..types import AgentState, Example, Message, TokenCost
from .base import Agent, AgentError, VersionedTemplate
from .tools import (
    MAX_INPUT_TOKENS,
    NLIFactCheckTool,
    WeakClaim,
    classify_claim,
    is_truncation_error,
    rank_entailment,
)

__all__ = [
    "ANSWER_REPORT",
    "ATOMIC_FACTS_TEMPLATES",
    "DIALOGUE_REPORT",
    "FACTSCORE_ATOMIC_FACTS",
    "FAILED_HEADER",
    "NLI_BATCH_SIZE",
    "PASSAGE_DATASETS",
    "PASSED_HEADER",
    "RAGTRUTH_PASSAGE_DATASETS",
    "RAGTRUTH_QA_FALLBACK",
    "REFUSAL_FALLBACKS",
    "REFUSED_HEADER",
    "RELEASED_REQUEST_DATASETS",
    "REPORT_WORDING",
    "SUMMARY_REPORT",
    "TURN_DATASETS",
    "WINDOW_MIN_ENTAILMENT",
    "WINDOW_SIZES",
    "AtomicFactsPromptTemplate",
    "BatchedNLIFactCheckTool",
    "ReportWording",
    "Verifier",
    "dialogue_turns",
    "passage_premises",
    "ragtruth_passages",
]

logger = get_logger(__name__)

#: D-216: article sentences scored in one NLI forward pass. Beside vLLM at a 0.75 memory share,
#: the smoke runs left at least 2.4 GiB of the GPU free; 8 pairs at the 512-token cap peak at
#: 2.84 GiB, model weights included. A whole CNN/DM article (up to 88 sentences) in one pass
#: would not fit.
NLI_BATCH_SIZE = 8

#: D-218: runs of consecutive article sentences a fact is also checked against when no single
#: sentence entails it, so a fact that joins a name in one sentence to what is said of it in the
#: next ("Manchester City" ... "The Premier League champions were fined £50million") can pass.
WINDOW_SIZES = (2, 3)
#: D-218: the entailment probability a window needs to clear a fact. Stricter than the
#: single-sentence rule (top label entailment): in the smoke-run rescore, every window match that
#: was questionable or wrong scored 0.50-0.65, and every one above 0.80 was supported.
WINDOW_MIN_ENTAILMENT = 0.8

#: First line of a report whose every fact the NLI tool found entailed; ``Verifier.is_stop``
#: reads it. The Verifier writes the report itself, so no model output is parsed for the stop.
PASSED_HEADER = "Every fact in the summary is supported by the article:"
#: First line of a report listing the facts that are not; the Executor reads the report verbatim
#: as CoVe's "From another source" verification context (Dhuliawala et al. 2023, App. A).
FAILED_HEADER = "From another source, these facts in the summary are not supported by the article:"
#: Marks a fact on its own line, in FActScore's demonstrations and in the report.
_FACT_MARK = "- "


@dataclass(frozen=True, slots=True)
class ReportWording:
    """The two first lines a report can open with: a pass, read by ``Verifier.is_stop``, or a fail.

    Attributes:
        passed_header: Opens a report whose every fact is supported.
        failed_header: Opens a report listing the facts that are not, in CoVe's "From another
            source" wording, which the Executor reads verbatim.
    """

    passed_header: str
    failed_header: str


#: The summarization wording (D-214), unchanged.
SUMMARY_REPORT = ReportWording(PASSED_HEADER, FAILED_HEADER)
#: D-220: the same sentences with "answer" for "summary" and "search results" for "article", the
#: words the Executor's ASQA request uses.
ANSWER_REPORT = ReportWording(
    passed_header="Every fact in the answer is supported by the search results:",
    failed_header=(
        "From another source, these facts in the answer are not supported by the search results:"
    ),
)
#: D-221: the summarization sentences with "dialogue" for "article", the word the Executor's
#: SAMSum revision request uses.
DIALOGUE_REPORT = ReportWording(
    passed_header="Every fact in the summary is supported by the dialogue:",
    failed_header=(
        "From another source, these facts in the summary are not supported by the dialogue:"
    ),
)
#: D-230: the summarization sentences with "news" for "article", the word the Executor's RAGTruth
#: Summary revision request uses.
NEWS_REPORT = ReportWording(
    passed_header="Every fact in the summary is supported by the news:",
    failed_header="From another source, these facts in the summary are not supported by the news:",
)
#: D-230: the ASQA sentences with "passages" for "search results", the word the Executor's
#: RAGTruth QA revision request uses.
PASSAGES_REPORT = ReportWording(
    passed_header="Every fact in the answer is supported by the passages:",
    failed_header=(
        "From another source, these facts in the answer are not supported by the passages:"
    ),
)
#: Dataset name -> its report wording.
REPORT_WORDING: dict[str, ReportWording] = {
    "tier1_xsum": SUMMARY_REPORT,
    "tier1_cnndm": SUMMARY_REPORT,
    "tier1_samsum": DIALOGUE_REPORT,
    "tier2_asqa": ANSWER_REPORT,
    "tier3_ragtruth_qa": PASSAGES_REPORT,
    "tier3_ragtruth_summary": NEWS_REPORT,
}
#: D-220: datasets whose evidence is passages in ALCE's format and whose outputs cite them as
#: ``[1][2]``. Their facts are split with the markers removed and checked passage by passage.
PASSAGE_DATASETS: frozenset[str] = frozenset({"tier2_asqa"})
#: D-221: datasets whose source is a dialogue, one ``Speaker: message`` turn per line. Each turn,
#: speaker included, is one premise, and D-218's windows join consecutive turns: NLTK's sentence
#: split merges a turn with no closing stop into the next speaker's turn and drops the speaker
#: from a turn's later sentences.
TURN_DATASETS: frozenset[str] = frozenset({"tier1_samsum"})
#: D-230: RAGTruth sets, whose ``source`` is the whole released prompt (D-159): facts are checked
#: against the context inside it, ``evidence`` (D-160), never the prompt's own instructions.
RELEASED_REQUEST_DATASETS: frozenset[str] = frozenset(
    {"tier3_ragtruth_qa", "tier3_ragtruth_summary"}
)
#: D-230: of those, the sets whose evidence is RAGTruth's numbered passages, checked one passage
#: at a time so a window (D-218) never joins two passages, as on ASQA (D-220).
RAGTRUTH_PASSAGE_DATASETS: frozenset[str] = frozenset({"tier3_ragtruth_qa"})
#: RAGTruth's QA fallback sentence, as its released prompt words it (Niu et al. 2024, App. B,
#: Table 9) and as ``metrics.refusal.fallback`` sets it in ``tier3_ragtruth_qa.yaml``.
RAGTRUTH_QA_FALLBACK = "Unable to answer based on given passages."
#: D-230: dataset name -> the fallback sentence whose use passes a draft unchecked. A refusal is
#: not a claim about the passages, so NLI would fail it and the Executor would be told to answer a
#: question the request lets it decline. A draft passes when it opens with the sentence, the
#: refusal metric's rule (D-169): Mistral-7B's T0 refusals all add an explanation after it.
REFUSAL_FALLBACKS: dict[str, str] = {"tier3_ragtruth_qa": RAGTRUTH_QA_FALLBACK}
#: First line of the report on a refusal, read by ``Verifier.is_stop``; the draft follows it.
REFUSED_HEADER = "The answer declines, as the request allows:"
#: A passage's opening marker in RAGTruth QA's context, ``passage 1:`` to ``passage 3:``.
_RAGTRUTH_PASSAGE_MARK = re.compile(r"(?:^|\n\n)passage \d+:")


@dataclass(frozen=True, slots=True)
class AtomicFactsPromptTemplate(VersionedTemplate):
    """A versioned few-shot request to break one sentence into independent facts.

    Attributes:
        instruction: The request, followed by a space and the sentence.
        demonstrations: Worked examples as (sentence, its facts) pairs, sent as earlier turns.
    """

    instruction: str
    demonstrations: tuple[tuple[str, tuple[str, ...]], ...]

    def render(self, sentence: str) -> str:
        """The user message for one sentence: the instruction, then the sentence."""
        return f"{self.instruction} {sentence}"

    def turns(self) -> tuple[tuple[str, str], ...]:
        """Each demonstration as a (user, assistant) chat turn, its facts one per line."""
        return tuple(
            (self.render(sentence), "\n".join(f"{_FACT_MARK}{fact}" for fact in facts))
            for sentence, facts in self.demonstrations
        )


#: Min et al. 2023 (arXiv 2305.14251), App. Table 13: the prompt FActScore gave InstructGPT to
#: generate atomic facts, its instruction and eight demonstrations verbatim (including "a
#: engineer"). FActScore sent them as one completion prompt; here each is an earlier chat turn,
#: the layout this project uses for worked examples (D-110, D-118).
FACTSCORE_ATOMIC_FACTS = AtomicFactsPromptTemplate(
    name="factscore_atomic_facts",
    version="v1",
    instruction="Please breakdown the following sentence into independent facts:",
    demonstrations=(
        (
            "He made his acting debut in the film The Moon is the Sun's Dream (1992), and "
            "continued to appear in small and supporting roles throughout the 1990s.",
            (
                "He made his acting debut in the film.",
                "He made his acting debut in The Moon is the Sun's Dream.",
                "The Moon is the Sun's Dream is a film.",
                "The Moon is the Sun's Dream was released in 1992.",
                "After his acting debut, he appeared in small and supporting roles.",
                "After his acting debut, he appeared in small and supporting roles throughout "
                "the 1990s.",
            ),
        ),
        (
            "He is also a successful producer and engineer, having worked with a wide variety "
            "of artists, including Willie Nelson, Tim McGraw, and Taylor Swift.",
            (
                "He is successful.",
                "He is a producer.",
                "He is a engineer.",
                "He has worked with a wide variety of artists.",
                "Willie Nelson is an artist.",
                "He has worked with Willie Nelson.",
                "Tim McGraw is an artist.",
                "He has worked with Tim McGraw.",
                "Taylor Swift is an artist.",
                "He has worked with Taylor Swift.",
            ),
        ),
        (
            "In 1963, Collins became one of the third group of astronauts selected by NASA and "
            "he served as the back-up Command Module Pilot for the Gemini 7 mission.",
            (
                "Collins became an astronaut.",
                "Collins became one of the third group of astronauts.",
                "Collins became one of the third group of astronauts selected.",
                "Collins became one of the third group of astronauts selected by NASA.",
                "Collins became one of the third group of astronauts selected by NASA in 1963.",
                "He served as the Command Module Pilot.",
                "He served as the back-up Command Module Pilot.",
                "He served as the Command Module Pilot for the Gemini 7 mission.",
            ),
        ),
        (
            "In addition to his acting roles, Bateman has written and directed two short films "
            "and is currently in development on his feature debut.",
            (
                "Bateman has acting roles.",
                "Bateman has written two short films.",
                "Bateman has directed two short films.",
                "Bateman has written and directed two short films.",
                "Bateman is currently in development on his feature debut.",
            ),
        ),
        (
            "Michael Collins (born October 31, 1930) is a retired American astronaut and test "
            "pilot who was the Command Module Pilot for the Apollo 11 mission in 1969.",
            (
                "Michael Collins was born on October 31, 1930.",
                "Michael Collins is retired.",
                "Michael Collins is an American.",
                "Michael Collins was an astronaut.",
                "Michael Collins was a test pilot.",
                "Michael Collins was the Command Module Pilot.",
                "Michael Collins was the Command Module Pilot for the Apollo 11 mission.",
                "Michael Collins was the Command Module Pilot for the Apollo 11 mission in 1969.",
            ),
        ),
        (
            "He was an American composer, conductor, and musical director.",
            (
                "He was an American.",
                "He was a composer.",
                "He was a conductor.",
                "He was a musical director.",
            ),
        ),
        (
            "She currently stars in the romantic comedy series, Love and Destiny, which "
            "premiered in 2019.",
            (
                "She currently stars in Love and Destiny.",
                "Love and Destiny is a romantic comedy series.",
                "Love and Destiny premiered in 2019.",
            ),
        ),
        (
            "During his professional career, McCoy played for the Broncos, the San Diego "
            "Chargers, the Minnesota Vikings, and the Jacksonville Jaguars.",
            (
                "McCoy played for the Broncos.",
                "McCoy played for the Broncos during his professional career.",
                "McCoy played for the San Diego Chargers.",
                "McCoy played for the San Diego Chargers during his professional career.",
                "McCoy played for the Minnesota Vikings.",
                "McCoy played for the Minnesota Vikings during his professional career.",
                "McCoy played for the Jacksonville Jaguars.",
                "McCoy played for the Jacksonville Jaguars during his professional career.",
            ),
        ),
    ),
)

#: Dataset name -> the Verifier's fact-splitting template. FActScore's prompt does not depend on
#: the task; a dataset without an entry cannot be verified for.
ATOMIC_FACTS_TEMPLATES: dict[str, AtomicFactsPromptTemplate] = {
    "tier1_xsum": FACTSCORE_ATOMIC_FACTS,
    "tier1_cnndm": FACTSCORE_ATOMIC_FACTS,
    "tier1_samsum": FACTSCORE_ATOMIC_FACTS,
    "tier2_asqa": FACTSCORE_ATOMIC_FACTS,
    "tier3_ragtruth_qa": FACTSCORE_ATOMIC_FACTS,
    "tier3_ragtruth_summary": FACTSCORE_ATOMIC_FACTS,
}


def passage_premises(evidence: str) -> list[str]:
    """ALCE-format passages as the NLI premises: ``Title: <title>``, a newline, then the text.

    The form the citation metric gives its judge (``metrics/citation.py``, ALCE's
    ``eval.py``), one string per passage, in retrieval order (D-220).

    Raises:
        ValueError: If ``evidence`` is not passages in ALCE's format.
    """
    return [f"Title: {p['title']}\n{p['text']}" for p in parse_passages(evidence)]


def ragtruth_passages(evidence: str) -> list[str]:
    """RAGTruth QA's context as one premise document per passage, markers removed (D-230).

    The context is ``passage 1:<text>``, a blank line, ``passage 2:<text>`` and so on, as the
    released prompt shows it.

    Raises:
        ValueError: If ``evidence`` does not open with a passage marker.
    """
    if not _RAGTRUTH_PASSAGE_MARK.match(evidence):
        raise ValueError("RAGTruth QA evidence must open with 'passage 1:'")
    return [p.strip() for p in _RAGTRUTH_PASSAGE_MARK.split(evidence)[1:] if p.strip()]


def dialogue_turns(dialogue: str) -> list[str]:
    """A dialogue's turns as the NLI premises: each non-blank line, stripped, in order (D-221).

    SAMSum gives one ``Speaker: message`` turn per line (``datasets/samsum.py``), so each premise
    keeps the speaker its message belongs to.
    """
    return [line.strip() for line in dialogue.splitlines() if line.strip()]


class BatchedNLIFactCheckTool(NLIFactCheckTool):
    """The shared NLI tool, batched on the GPU (D-216), with a window check for T4 (D-218).

    A claim is first checked as ``NLIFactCheckTool.check_claims`` does: the same model, rule and
    truncation, against every article sentence. Only the forward pass is split, so a long article
    fits in the GPU memory vLLM leaves free; padding is per batch and masked, so the
    probabilities match one whole-article pass up to float rounding.

    A claim no single sentence entails is then checked against every run of ``window_sizes``
    consecutive article sentences, joined by a space, and cleared if one reaches
    ``window_min_entailment``. A claim that stays weak is reported with its single-sentence
    label and probability, as before. Claims a single sentence entails cost no window pass.

    The device is auto-detected (``NLIFactCheckTool``): the GPU when there is one. T2's Critic
    keeps building the unbatched, single-sentence tool on CPU.

    Args:
        device: Torch device, or None to use CUDA when available.
        batch_size: Premises per forward pass. Safe range: >= 1.
        window_sizes: Consecutive-sentence run lengths to try; empty turns the window check off.
            Safe range: each >= 2.
        window_min_entailment: Entailment probability a window needs. Safe range: (0, 1].

    Raises:
        ValueError: If ``batch_size`` is below 1, a window size is below 2, or
            ``window_min_entailment`` is outside (0, 1].
    """

    def __init__(
        self,
        device: str | None = None,
        batch_size: int = NLI_BATCH_SIZE,
        window_sizes: tuple[int, ...] = WINDOW_SIZES,
        window_min_entailment: float = WINDOW_MIN_ENTAILMENT,
    ) -> None:
        if batch_size < 1:
            raise ValueError(f"NLI batch size must be >= 1, got {batch_size!r}")
        if any(size < 2 for size in window_sizes):
            raise ValueError(f"window sizes must each be >= 2, got {window_sizes!r}")
        if not 0 < window_min_entailment <= 1:
            raise ValueError(
                f"window entailment cutoff must be in (0, 1], got {window_min_entailment!r}"
            )
        super().__init__(device)
        self._batch_size = batch_size
        self._window_sizes = window_sizes
        self._window_min_entailment = window_min_entailment

    def check_claims(self, article: str, claims: list[str]) -> list[WeakClaim]:
        """Flag every claim no article sentence entails and no window clears.

        Args:
            article: The source article.
            claims: The claims to check, each against every article sentence, then, if weak,
                against every window.

        Returns:
            One ``WeakClaim`` per weak claim, in the given order, with its best single
            sentence's label. Empty if every claim is entailed or cleared, or if there are no
            claims or no article sentences.
        """
        return self.check_claims_in([article], claims)

    def check_claims_in(self, documents: Sequence[str], claims: list[str]) -> list[WeakClaim]:
        """``check_claims`` over several documents: every sentence of each is a premise, and a
        window never joins the end of one document to the start of the next (D-220).

        Args:
            documents: The source documents, e.g. one per passage.
            claims: The claims to check.

        Returns:
            As ``check_claims``; one document gives exactly ``check_claims``'s result.
        """
        import nltk

        return self.check_claims_on([nltk.tokenize.sent_tokenize(d) for d in documents], claims)

    def check_claims_on(self, units: Sequence[Sequence[str]], claims: list[str]) -> list[WeakClaim]:
        """``check_claims_in`` on premises already split: each inner sequence is one document's
        units, every unit is a premise, and windows run only within one document (D-221).

        Args:
            units: Per document, its premise units in order, e.g. a dialogue's turns.
            claims: The claims to check.

        Returns:
            As ``check_claims_in``; sentences from ``sent_tokenize`` give exactly its result.
        """
        split = [list(document) for document in units]
        article_sentences = [sentence for sentences in split for sentence in sentences]
        if not article_sentences or not claims:
            return []
        windows = [w for sentences in split for w in _windows(sentences, self._window_sizes)]
        weak: list[WeakClaim] = []
        for claim in claims:
            probs = self._claim_probs(article_sentences, claim)
            best_row = rank_entailment(probs, self._entailment)
            flagged = classify_claim(claim, probs[best_row], self._entailment, self._contradiction)
            if flagged is not None and not self._window_entails(windows, claim):
                weak.append(flagged)
        return weak

    def _window_entails(self, windows: list[str], claim: str) -> bool:
        """Whether some window's entailment probability reaches the cutoff."""
        if not windows:
            return False
        probs = self._claim_probs(windows, claim)
        return bool(probs[:, self._entailment].max() >= self._window_min_entailment)

    def _claim_probs(self, premises: list[str], claim: str) -> np.ndarray:
        """NLI probabilities of ``claim`` against every premise, shape (premises, 3)."""
        import torch

        chunks = []
        for start in range(0, len(premises), self._batch_size):
            batch = premises[start : start + self._batch_size]
            tokens = self._encode(batch, claim)
            with torch.inference_mode():
                logits = self._model(**{k: v.to(self._device) for k, v in tokens.items()}).logits
            chunks.append(torch.softmax(logits, dim=-1).float().cpu().numpy())
        return np.concatenate(chunks)

    def _encode(self, premises: list[str], claim: str) -> Any:
        """Premise side truncated; a claim too long to fit on its own cuts both sides (D-231).

        Every pair in a batch shares the claim, so either all of them fit or none does.
        """
        kwargs = {"padding": True, "max_length": MAX_INPUT_TOKENS, "return_tensors": "pt"}
        hypotheses = [claim] * len(premises)
        try:
            return self._tokenizer(premises, hypotheses, truncation="only_first", **kwargs)
        except Exception as error:  # the tokenizers library raises a bare Exception
            if not is_truncation_error(error):
                raise
        logger.warning("Verifier: fact longer than the NLI input cap; both sides cut (D-231)")
        return self._tokenizer(premises, hypotheses, truncation="longest_first", **kwargs)


def _windows(sentences: list[str], sizes: tuple[int, ...]) -> list[str]:
    """Every run of ``size`` consecutive sentences, joined by a space, for each size in turn.

    A size longer than the article gives no window; the whole article is then already covered
    by a shorter size or by a single sentence.
    """
    return [
        " ".join(sentences[start : start + size])
        for size in sizes
        for start in range(len(sentences) - size + 1)
    ]


@AGENTS.register("verifier")
class Verifier(Agent):
    """Checks the latest draft fact by fact against the article.

    Each draft sentence is sent to the model with FActScore's prompt, as FActScore splits a
    generation sentence by sentence; the reply's ``- `` lines are the sentence's facts. A reply
    with no such line leaves the sentence itself as its one fact; a draft with no sentences
    fails. A fact repeated in the draft is kept once, in first-seen order. The NLI tool then
    checks every fact against every article sentence (D-253's rule), and a fact none entails
    against runs of 2 and 3 consecutive sentences (D-218), and the Verifier writes the report:
    under ``PASSED_HEADER`` when every fact is entailed or cleared, otherwise under
    ``FAILED_HEADER`` with the facts that are not and their NLI labels. No prompt carries a
    persona line; ``state.include_role_preface`` is not read.

    A fact's NLI result depends only on the fact and the article, so the Verifier keeps each
    result per example and checks only facts it has not seen for that example: a revision that
    keeps a fact word for word does not pay for it again (D-216). The cache lives as long as the
    Verifier, so it serves a staged run, where every example's check runs before any revision.

    The message's cost is the sum over the sentence calls, and its latency adds the NLI check's
    time to theirs, so a staged run's wall-clock time counts the check (``StagedTopology``).
    Facts answered from the cache add no check time.

    On a dataset in ``PASSAGE_DATASETS`` (ASQA, D-220), each draft sentence's citation markers
    are removed before it is split, and the facts are checked against the passages one at a
    time with ``check_claims_in``. On a dataset in ``TURN_DATASETS`` (SAMSum, D-221), facts are
    checked against the dialogue's turns, and windows of consecutive turns, with
    ``check_claims_on``. The report's wording follows the dataset (``REPORT_WORDING``).

    Args:
        cfg: Selects the template and report wording by dataset and supplies the request seed.
        client: The serving client.
        tool: The NLI fact-check tool. When not given, a ``BatchedNLIFactCheckTool`` on the GPU
            when there is one (D-216); tests inject a fake.

    Raises:
        AgentError: If the dataset has no fact-splitting template or report wording.
    """

    ROLE = "verifier"

    def __init__(
        self, cfg: AgentConfig, client: ChatClient, tool: NLIFactCheckTool | None = None
    ) -> None:
        super().__init__(cfg, client)
        try:
            self._template = ATOMIC_FACTS_TEMPLATES[cfg.dataset]
            self._wording = REPORT_WORDING[cfg.dataset]
        except KeyError:
            raise AgentError(
                f"no Verifier prompt template for dataset {cfg.dataset!r}; available: "
                f"{', '.join(sorted(ATOMIC_FACTS_TEMPLATES))}"
            ) from None
        self._passages = cfg.dataset in PASSAGE_DATASETS
        self._dialogue = cfg.dataset in TURN_DATASETS
        self._released = cfg.dataset in RELEASED_REQUEST_DATASETS
        self._ragtruth_passages = cfg.dataset in RAGTRUTH_PASSAGE_DATASETS
        self._fallback = REFUSAL_FALLBACKS.get(cfg.dataset)
        self._turns = self._template.turns()
        self._tool = tool if tool is not None else BatchedNLIFactCheckTool()
        #: (example id, fact) -> its weak-claim record, or None if the article entails it.
        self._checked: dict[tuple[str, str], WeakClaim | None] = {}

    @property
    def prompt_templates(self) -> Mapping[str, str]:
        """The one template this role sends."""
        return {self._template.name: self._template.label}

    def is_stop(self, message: Message) -> bool:
        """Whether a report passes its draft, ending T4's loop.

        Args:
            message: A report this role wrote.

        Returns:
            True if the report opens with the dataset's pass header, or passes a refusal.
        """
        return message.content.startswith((self._wording.passed_header, REFUSED_HEADER))

    def act(self, state: AgentState) -> Message:
        """Split the latest Executor draft into facts and check each against the article.

        Args:
            state: The example and round; the last message in history must be the draft.

        Returns:
            The report as a message, with the summed cost, the calls' and the check's latency,
            and ``"length"`` as finish reason if any split was cut at the token cap.

        Raises:
            AgentError: If the history is empty or does not end with a draft.
            ServingError: If a model call fails.
        """
        import nltk

        if not state.history or state.history[-1].role != "executor":
            raise AgentError("the Verifier needs the Executor's draft as the last message")
        draft = state.history[-1].content
        if self._refuses(draft):
            return Message(
                role=self.ROLE,
                content=f"{REFUSED_HEADER}\n{draft.strip()}",
                round_index=state.round_index,
                token_cost=TokenCost.zero(),
                latency_s=0.0,
            )
        sentences = nltk.tokenize.sent_tokenize(draft)
        if self._passages:
            sentences = _uncited(sentences)
        completions = [
            self._client.complete(self._template.render(s), seed=self._seed, turns=self._turns)
            for s in sentences
        ]
        facts = list(
            dict.fromkeys(
                fact
                for sentence, completion in zip(sentences, completions, strict=True)
                for fact in _facts(completion.text, sentence)
            )
        )
        weak, check_s = self._check(state.example, facts)
        return Message(
            role=self.ROLE,
            content=_report(facts, weak, self._wording),
            round_index=state.round_index,
            token_cost=sum((c.token_cost for c in completions), start=TokenCost.zero()),
            latency_s=sum(c.latency_s for c in completions) + check_s,
            finish_reason=_finish_reason(completions),
        )

    def _refuses(self, draft: str) -> bool:
        """Whether the draft opens with the dataset's fallback sentence (D-230), compared as the
        refusal metric compares it: lower-cased, punctuation removed, whole words."""
        if self._fallback is None:
            return False
        from ..metrics.refusal import normalize_refusal_text

        return f" {normalize_refusal_text(draft)} ".startswith(
            f" {normalize_refusal_text(self._fallback)} "
        )

    def _check(self, example: Example, facts: list[str]) -> tuple[list[WeakClaim], float]:
        """The weak facts, in ``facts`` order, and the seconds spent on the NLI check.

        Only facts not yet checked for this example go to the tool; the rest come from the cache.
        With none new, the tool is not called and the check takes no time. Summaries are checked
        against the article; ASQA answers against each passage of the evidence (D-220); SAMSum
        summaries against the dialogue's turns (D-221).
        """
        example_id = example.id
        new = [fact for fact in facts if (example_id, fact) not in self._checked]
        check_s = 0.0
        if new:
            started = time.perf_counter()
            if self._ragtruth_passages:
                found = self._tool.check_claims_in(ragtruth_passages(example.evidence), new)
            elif self._released:
                found = self._tool.check_claims(example.evidence, new)
            elif self._passages:
                found = self._tool.check_claims_in(passage_premises(example.evidence), new)
            elif self._dialogue:
                found = self._tool.check_claims_on([dialogue_turns(example.source)], new)
            else:
                found = self._tool.check_claims(example.source, new)
            flagged = {claim.sentence: claim for claim in found}
            check_s = time.perf_counter() - started
            for fact in new:
                self._checked[(example_id, fact)] = flagged.get(fact)
        weak = [self._checked[(example_id, fact)] for fact in facts]
        return [claim for claim in weak if claim is not None], check_s


def _facts(reply: str, sentence: str) -> list[str]:
    """The ``- `` lines of one split reply, marks removed; the sentence itself if there are none."""
    lines = [line.strip() for line in reply.splitlines()]
    facts = [line.removeprefix(_FACT_MARK).strip() for line in lines if line.startswith(_FACT_MARK)]
    return [fact for fact in facts if fact] or [sentence]


def _uncited(sentences: list[str]) -> list[str]:
    """Draft sentences with ALCE's citation markers removed (D-126's rule), empty ones dropped.

    The markers say which passage a sentence cites; they are not facts, so the split never sees
    them (D-220). Imported here: ``metrics`` imports ``agents``.
    """
    from ..metrics.citation_markers import remove_citations

    stripped = (remove_citations(sentence).strip() for sentence in sentences)
    return [sentence for sentence in stripped if sentence]


def _report(
    facts: list[str], weak: list[WeakClaim], wording: ReportWording = SUMMARY_REPORT
) -> str:
    """The Verifier's report: every fact under the pass header, or the weak ones and labels.

    A draft with no sentences has no facts to support, so it fails with no fact listed rather
    than passing vacuously.
    """
    if facts and not weak:
        return "\n".join([wording.passed_header, *(f"{_FACT_MARK}{fact}" for fact in facts)])
    lines = (f"{_FACT_MARK}{claim.sentence} ({claim.label.lower()})" for claim in weak)
    return "\n".join([wording.failed_header, *lines])


def _finish_reason(completions: list[Completion]) -> str | None:
    """``"length"`` if any split was cut at the cap, else the last call's reason."""
    if any(c.finish_reason == "length" for c in completions):
        return "length"
    return completions[-1].finish_reason if completions else None
