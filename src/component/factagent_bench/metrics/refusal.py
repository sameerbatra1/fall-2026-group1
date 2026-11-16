"""Refusal counts for RAGTruth QA, reported beside MiniCheck (D-162, D-169).

RAGTruth's QA prompt asks the model to reply with a fixed fallback sentence when the passages lack
the answer (Niu et al. 2024, App. B, Table 9). Both counts compare text lower-cased, with
punctuation removed and whitespace collapsed:

- ``refusal``: the output starts with the fallback sentence. In the pilot every refusal of all
  three backbones began with it, some followed by an explanation, and no answer did (D-169).
- ``refusal_mention``: the output contains the fallback sentence anywhere.

The sentence itself is configuration (``metrics.refusal.fallback``), set by the dataset's config.
"""

from __future__ import annotations

import string

from ..config import MetricsConfig
from ..registry import METRICS
from .base import Metric, MetricError

__all__ = ["Refusal", "normalize_refusal_text"]

_PUNCTUATION = str.maketrans("", "", string.punctuation)


def normalize_refusal_text(text: str) -> str:
    """Lower-cased, punctuation removed, whitespace collapsed to single spaces.

    Args:
        text: An output or the fallback sentence.

    Returns:
        The normalized text.
    """
    return " ".join(text.lower().translate(_PUNCTUATION).split())


@METRICS.register("refusal")
class Refusal(Metric):
    """Whether each output is, or mentions, the dataset's fallback sentence.

    Output range: ``refusal`` and ``refusal_mention`` are each 0.0 or 1.0, so their means are
    shares of outputs.

    Args:
        cfg: Metric configuration; reads ``cfg.refusal.fallback``.

    Raises:
        MetricError: If no fallback sentence is configured.
    """

    KEYS = ("refusal", "refusal_mention")

    def __init__(self, cfg: MetricsConfig) -> None:
        super().__init__(cfg)
        self._fallback = normalize_refusal_text(cfg.refusal.fallback)
        if not self._fallback:
            raise MetricError("the refusal metric needs metrics.refusal.fallback to be set")

    def _score_examples(
        self,
        predictions: list[str],
        references: list[str],
        evidence: list[str],
        gold: list[str | None],
    ) -> list[dict[str, float]]:
        # Padded with spaces so the sentence matches whole words only.
        fallback = f" {self._fallback} "
        rows = []
        for prediction in predictions:
            text = f" {normalize_refusal_text(prediction)} "
            rows.append(
                {
                    "refusal": float(text.startswith(fallback)),
                    "refusal_mention": float(fallback in text),
                }
            )
        return rows
