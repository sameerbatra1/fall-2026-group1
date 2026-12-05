"""Shared NLI fact-check tool the Critic uses to scrutinize a draft against its article (D-253).

Not a registered ``Metric``: this runs during generation, inside the Critic's own prompt-building,
not during the separate scoring phase (see ``BenchmarkRunner`` docstring -- generation and scoring
are kept apart because the backbone and the scorer models do not fit on one 24 GiB GPU together).
The pure ranking/labelling logic is split out as plain functions so it is testable on CPU without
loading the real model, the same way ``metrics/summac.py`` splits ``zero_shot_score`` out from
``SummaC``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..logging_utils import get_logger

__all__ = [
    "NLI_MODEL",
    "NLI_REVISION",
    "MAX_INPUT_TOKENS",
    "NLI_BATCH_SIZE",
    "WeakClaim",
    "classify_claim",
    "rank_entailment",
    "NLIFactCheckTool",
    "is_truncation_error",
]

logger = get_logger(__name__)

#: D-253: microsoft/deberta-large-mnli (He et al. 2021, DeBERTa), pinned commit.
NLI_MODEL = "microsoft/deberta-large-mnli"
NLI_REVISION = "7296194b9009373def4f7c5dad292651e4b5cf4e"
MAX_INPUT_TOKENS = 512
#: D-228: premises per forward pass. 8 pairs at the 512-token cap peak at 2.84 GiB with the model's
#: weights (A10G, D-216), inside what vLLM leaves free at a 0.75 memory share.
NLI_BATCH_SIZE = 8


def is_truncation_error(error: Exception) -> bool:
    """Whether a tokenizer call failed because the second sequence alone exceeds ``max_length``
    under ``only_first`` truncation (D-231)."""
    return "Sequence to truncate too short" in str(error)


@dataclass(frozen=True, slots=True)
class WeakClaim:
    """One draft sentence not clearly entailed by any single article sentence.

    Attributes:
        sentence: The draft sentence.
        label: The top NLI label of its best-matching article sentence: "CONTRADICTION" or
            "NEUTRAL" -- never "ENTAILMENT", since those sentences are not flagged.
        best_entailment_prob: That best-matching article sentence's own entailment probability.
    """

    sentence: str
    label: str
    best_entailment_prob: float


def rank_entailment(probs: np.ndarray, entailment_index: int) -> int:
    """Which article sentence most supports one draft sentence.

    Args:
        probs: Shape (article sentences, 3): NLI class probabilities for one draft sentence
            paired with every article sentence.
        entailment_index: Column holding P(entailment).

    Returns:
        Row index of the article sentence with the highest entailment probability.
    """
    return int(np.argmax(probs[:, entailment_index]))


def classify_claim(
    sentence: str, probs_row: np.ndarray, entailment_index: int, contradiction_index: int
) -> WeakClaim | None:
    """Label one draft sentence from its best-matching article sentence's NLI probabilities.

    Args:
        sentence: The draft sentence being judged.
        probs_row: The 3-class probability row for its best-matching article sentence.
        entailment_index: Column holding P(entailment).
        contradiction_index: Column holding P(contradiction).

    Returns:
        None if that row's own top label is entailment (the claim is supported); otherwise a
        ``WeakClaim`` recording the sentence, that row's top label, and its entailment
        probability.
    """
    top = int(np.argmax(probs_row))
    if top == entailment_index:
        return None
    label = "CONTRADICTION" if top == contradiction_index else "NEUTRAL"
    return WeakClaim(
        sentence=sentence, label=label, best_entailment_prob=float(probs_row[entailment_index])
    )


class NLIFactCheckTool:
    """Scores every draft sentence against every article sentence and flags the weak ones.

    Loaded once, like every ``Metric``'s resident model -- normally by the Critic's own
    ``__init__``, so it is a genuine resident model, not reloaded per example.

    Args:
        device: Torch device to run on. Auto-detected ("cuda" if available, else "cpu") when
            not given: this tool loads alongside the backbone during generation, not during the
            separate scoring phase, so it makes its own device choice rather than reading
            ``MetricsConfig``.
        batch_size: Article sentences scored per forward pass (D-228). Padding is per batch and
            masked, so the result matches one whole-article pass up to float rounding. Safe
            range: >= 1.

    Raises:
        ValueError: If ``batch_size`` is below 1.
    """

    def __init__(self, device: str | None = None, batch_size: int = NLI_BATCH_SIZE) -> None:
        if batch_size < 1:
            raise ValueError(f"NLI batch size must be >= 1, got {batch_size!r}")
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self._batch_size = batch_size
        self._device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._tokenizer = AutoTokenizer.from_pretrained(NLI_MODEL, revision=NLI_REVISION)
        model = AutoModelForSequenceClassification.from_pretrained(
            NLI_MODEL, revision=NLI_REVISION, dtype=torch.float32
        )
        model.eval().to(self._device)
        self._model = model
        label2id = model.config.label2id
        self._entailment = label2id["ENTAILMENT"]
        self._contradiction = label2id["CONTRADICTION"]
        logger.info("loaded Critic NLI tool (%s) on %s", NLI_MODEL, self._device)

    def find_weak_claims(self, article: str, draft: str) -> list[WeakClaim]:
        """Flag every draft sentence not clearly entailed by some article sentence.

        Args:
            article: The source article.
            draft: The summary to check, sentence by sentence.

        Returns:
            One ``WeakClaim`` per weak draft sentence, in draft order. Empty if every draft
            sentence is entailed by some article sentence, or if either text has no sentences.
        """
        import nltk

        return self.check_claims(article, nltk.tokenize.sent_tokenize(draft))

    def check_claims(self, article: str, claims: list[str]) -> list[WeakClaim]:
        """Flag every claim not clearly entailed by some article sentence.

        The same check as :meth:`find_weak_claims`, on claims given directly: T4's Verifier
        passes the atomic facts of a draft rather than its sentences.

        Args:
            article: The source article.
            claims: The claims to check, each against every article sentence.

        Returns:
            One ``WeakClaim`` per weak claim, in the given order. Empty if every claim is
            entailed by some article sentence, or if there are no claims or no article sentences.
        """
        import nltk

        return self._check(nltk.tokenize.sent_tokenize(article), claims)

    def check_sentences(self, article_sentences: list[str], draft: str) -> list[WeakClaim]:
        """:meth:`find_weak_claims` with the source already split into sentences (D-238).

        ASQA's Critic passes the sentences of each passage, so no sentence spans two passages.

        Args:
            article_sentences: The source sentences each draft sentence is scored against.
            draft: The output to check, sentence by sentence.

        Returns:
            As :meth:`find_weak_claims`.
        """
        import nltk

        return self._check(article_sentences, nltk.tokenize.sent_tokenize(draft))

    def _check(self, article_sentences: list[str], claims: list[str]) -> list[WeakClaim]:
        """The shared check: each claim against every article sentence, weak ones returned."""
        if not article_sentences or not claims:
            return []

        weak: list[WeakClaim] = []
        for sentence in claims:
            probs = self._sentence_probs(article_sentences, sentence)
            best_row = rank_entailment(probs, self._entailment)
            claim = classify_claim(sentence, probs[best_row], self._entailment, self._contradiction)
            if claim is not None:
                weak.append(claim)
        return weak

    def _sentence_probs(self, article_sentences: list[str], sentence: str) -> np.ndarray:
        """NLI probabilities of ``sentence`` against every article sentence, shape (n, 3)."""
        import torch

        chunks = []
        for start in range(0, len(article_sentences), self._batch_size):
            batch = article_sentences[start : start + self._batch_size]
            tokens = self._tokenizer(
                batch,
                [sentence] * len(batch),
                padding=True,
                truncation="only_first",
                max_length=MAX_INPUT_TOKENS,
                return_tensors="pt",
            )
            with torch.inference_mode():
                logits = self._model(**{k: v.to(self._device) for k, v in tokens.items()}).logits
            chunks.append(torch.softmax(logits, dim=-1).float().cpu().numpy())
        return np.concatenate(chunks)
