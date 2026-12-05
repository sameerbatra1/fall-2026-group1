"""FactCC through the HuggingFace conversion of the original checkpoint (D-025, D-029, D-030)."""

from __future__ import annotations

from typing import Any

from ..agents.tools import is_truncation_error
from ..config import MetricsConfig
from ..logging_utils import get_logger
from ..registry import METRICS
from .base import Metric, MetricError

__all__ = ["FactCC"]

logger = get_logger(__name__)

# The checkpoint's label for a consistent summary (config ``id2label``).
_CONSISTENT_LABEL = "CORRECT"


@METRICS.register("factcc")
class FactCC(Metric):
    """FactCC probability that each output is consistent with its article.

    Pairs are encoded as the model card does: padded to ``max_input_tokens``, article side
    truncated, segment ids requested explicitly (D-029).

    Output range: [0, 1].

    Args:
        cfg: Metric configuration; reads ``cfg.factcc`` and ``cfg.device``.
    """

    KEYS = ("factcc",)

    def __init__(self, cfg: MetricsConfig) -> None:
        super().__init__(cfg)
        import torch
        from transformers import BertForSequenceClassification, BertTokenizer

        self._cfg = cfg.factcc
        self._tokenizer = BertTokenizer.from_pretrained(
            self._cfg.model, revision=self._cfg.revision
        )
        self._model = BertForSequenceClassification.from_pretrained(
            self._cfg.model, revision=self._cfg.revision, dtype=torch.float32
        )
        self._model.eval().to(self._device)
        label2id = self._model.config.label2id
        if _CONSISTENT_LABEL not in label2id:
            raise MetricError(f"FactCC labels {sorted(label2id)} lack {_CONSISTENT_LABEL}")
        self._consistent_index = int(label2id[_CONSISTENT_LABEL])
        logger.info("loaded FactCC (%s) on %s", self._cfg.model, self._device)

    def pair_scores(self, documents: list[str], summaries: list[str]) -> list[float]:
        """P(CORRECT) for every (document, summary) pair.

        Args:
            documents: Articles.
            summaries: Summaries, aligned with ``documents``.

        Returns:
            One probability per pair.
        """
        import torch

        scores: list[float] = []
        for start in range(0, len(documents), self._cfg.batch_size):
            stop = start + self._cfg.batch_size
            tokens = self._encode(documents[start:stop], summaries[start:stop])
            with torch.inference_mode():
                logits = self._model(**{k: v.to(self._device) for k, v in tokens.items()}).logits
            probabilities = torch.softmax(logits, dim=-1)[:, self._consistent_index]
            scores.extend(probabilities.float().cpu().tolist())
        return scores

    def _encode(self, documents: list[str], summaries: list[str]) -> dict[str, Any]:
        """The batch encoded as the model card does, article side truncated (D-029).

        A summary too long to fit even with the article cut away is encoded with both sides cut
        (``longest_first``), as AlignScore falls back (D-231); only that pair changes, since every
        pair is padded to ``max_input_tokens`` either way.
        """
        import torch

        try:
            return self._tokenizer(documents, summaries, truncation="only_first", **self._kwargs())
        except Exception as error:  # the tokenizers library raises a bare Exception
            if not is_truncation_error(error):
                raise
        rows = []
        for document, summary in zip(documents, summaries, strict=True):
            try:
                rows.append(
                    self._tokenizer(document, summary, truncation="only_first", **self._kwargs())
                )
            except Exception as error:
                if not is_truncation_error(error):
                    raise
                logger.warning("FactCC: summary longer than the input cap; both sides cut (D-231)")
                rows.append(
                    self._tokenizer(document, summary, truncation="longest_first", **self._kwargs())
                )
        return {key: torch.cat([row[key] for row in rows]) for key in rows[0]}

    def _kwargs(self) -> dict[str, Any]:
        return {
            "max_length": self._cfg.max_input_tokens,
            "padding": "max_length",
            "return_tensors": "pt",
            "return_token_type_ids": True,
        }

    def _score_examples(
        self,
        predictions: list[str],
        references: list[str],
        evidence: list[str],
        gold: list[str | None],
    ) -> list[dict[str, float]]:
        return [{"factcc": float(score)} for score in self.pair_scores(evidence, predictions)]
