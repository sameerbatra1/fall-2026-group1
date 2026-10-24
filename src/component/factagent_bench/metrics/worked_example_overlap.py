"""Whether an output copies T1's worked examples instead of summarizing its own article (D-110).

T1's feedback and refine prompts carry worked examples (D-103). D-109 found Llama and Mistral
outputs that summarize one of those examples instead of the article under work. This metric flags
such an output automatically, so the leak rate is part of every run's ``summary.json``.
"""

from __future__ import annotations

import re

from ..agents.self_refine_examples import XSUM_SELF_REFINE_EXAMPLES
from ..config import MetricsConfig
from ..registry import METRICS
from .base import Metric

__all__ = ["WorkedExampleOverlap"]

_WORD = re.compile(r"\w+")


def _ngrams(text: str, n: int) -> set[tuple[str, ...]]:
    words = _WORD.findall(text.casefold())
    return {tuple(words[i : i + n]) for i in range(len(words) - n + 1)}


@METRICS.register("worked_example_overlap")
class WorkedExampleOverlap(Metric):
    """1.0 when an output shares an n-word sequence with a worked example and not with its article.

    Words are lowercased runs of letters and digits. The worked examples' articles, drafts,
    feedback and revised summaries are all checked. A sequence that also occurs in the output's own
    article (the evidence) is ignored, so shared news phrasing is not counted as copying.

    Output range: ``worked_example_overlap`` is 0.0 or 1.0; its run mean is the leak rate.

    Args:
        cfg: Metric configuration; reads ``cfg.worked_example_overlap.ngram``.
    """

    KEYS = ("worked_example_overlap",)

    def __init__(self, cfg: MetricsConfig) -> None:
        super().__init__(cfg)
        self._n = cfg.worked_example_overlap.ngram
        texts = (
            f"{e.article} {e.draft} {e.feedback} {e.revised}" for e in XSUM_SELF_REFINE_EXAMPLES
        )
        self._example_ngrams = set().union(*(_ngrams(text, self._n) for text in texts))

    def _score_examples(
        self,
        predictions: list[str],
        references: list[str],
        evidence: list[str],
        gold: list[str | None],
    ) -> list[dict[str, float]]:
        rows = []
        for prediction, article in zip(predictions, evidence, strict=True):
            copied = (_ngrams(prediction, self._n) & self._example_ngrams) - _ngrams(
                article, self._n
            )
            rows.append({"worked_example_overlap": 1.0 if copied else 0.0})
        return rows
