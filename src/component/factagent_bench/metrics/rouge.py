"""ROUGE-L of each output against its reference summary (D-026)."""

from __future__ import annotations

from ..config import MetricsConfig
from ..registry import METRICS
from .base import Metric

__all__ = ["RougeL"]


@METRICS.register("rouge_l")
class RougeL(Metric):
    """ROUGE-L precision, recall and F1 from ``rouge-score``.

    Output range: every key lies in [0, 1].

    Args:
        cfg: Metric configuration; reads ``cfg.rouge_l``.
    """

    KEYS = ("rouge_l_precision", "rouge_l_recall", "rouge_l_f1")

    def __init__(self, cfg: MetricsConfig) -> None:
        super().__init__(cfg)
        from rouge_score import rouge_scorer

        self._scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=cfg.rouge_l.use_stemmer)

    def _score_examples(
        self,
        predictions: list[str],
        references: list[str],
        evidence: list[str],
        gold: list[str | None],
    ) -> list[dict[str, float]]:
        rows = []
        for prediction, reference in zip(predictions, references, strict=True):
            result = self._scorer.score(reference, prediction)["rougeL"]
            rows.append(
                {
                    "rouge_l_precision": float(result.precision),
                    "rouge_l_recall": float(result.recall),
                    "rouge_l_f1": float(result.fmeasure),
                }
            )
        return rows
