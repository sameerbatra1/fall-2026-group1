"""BERTScore of each output against its reference summary (D-019)."""

from __future__ import annotations

from ..config import MetricsConfig
from ..logging_utils import get_logger
from ..registry import METRICS
from .base import Metric, MetricError

__all__ = ["BertScore"]

logger = get_logger(__name__)

# ``bert-score`` picks special loaders when the model path contains these (``utils.get_model``).
_SPECIAL_LOADER_MARKERS = ("scibert", "t5")


@METRICS.register("bertscore")
class BertScore(Metric):
    """BERTScore precision, recall and F1 from ``bert-score``, no IDF and no rescaling.

    The pinned snapshot is passed to the library by local path, so the revision holds.

    Output range: cosine-similarity based, in [-1, 1]; without baseline rescaling, values for
    English text sit near the top of that range.

    Args:
        cfg: Metric configuration; reads ``cfg.bertscore`` and ``cfg.device``.
    """

    KEYS = ("bertscore_precision", "bertscore_recall", "bertscore_f1")

    def __init__(self, cfg: MetricsConfig) -> None:
        super().__init__(cfg)
        from bert_score import BERTScorer
        from huggingface_hub import snapshot_download

        path = snapshot_download(cfg.bertscore.model, revision=cfg.bertscore.revision)
        if any(marker in path for marker in _SPECIAL_LOADER_MARKERS):
            raise MetricError(f"snapshot path {path} would select a special bert-score loader")
        self._scorer = BERTScorer(
            model_type=path, num_layers=cfg.bertscore.num_layers, device=self._device
        )
        logger.info(
            "loaded BERTScore (%s, layer %d)", cfg.bertscore.model, cfg.bertscore.num_layers
        )

    def _score_examples(
        self,
        predictions: list[str],
        references: list[str],
        evidence: list[str],
        gold: list[str | None],
    ) -> list[dict[str, float]]:
        precision, recall, f1 = self._scorer.score(predictions, references)
        return [
            {
                "bertscore_precision": float(p),
                "bertscore_recall": float(r),
                "bertscore_f1": float(f),
            }
            for p, r, f in zip(precision.tolist(), recall.tolist(), f1.tolist(), strict=True)
        ]
