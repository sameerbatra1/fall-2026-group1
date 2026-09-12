"""XSum's raw loading and column mapping; all dataset policy lives in DatasetAdapter."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from datasets import Dataset, load_dataset

from ..registry import DATASETS
from .base import DatasetAdapter, DatasetError


@DATASETS.register("tier1_xsum")
class XSumAdapter(DatasetAdapter):
    """Tier 1 summarization, with XSum's training split eligible for either backbone track."""

    TIER = 1
    TASK = "summarization"
    TRAINABLE_SPLITS = frozenset({"train"})
    TRAINABLE_TRACKS = frozenset({"deep", "shallow"})

    def _load_raw(self) -> Dataset:
        raw = load_dataset(
            self._hf_path,
            revision=self._hf_revision,
            split=self._split,
            token=False,
        )
        if not isinstance(raw, Dataset):
            raise DatasetError("XSum requires one non-streaming dataset split")
        return raw

    def _map_row(self, row: Mapping[str, Any]) -> Mapping[str, Any]:
        return {
            "id": row["id"],
            "source": row["document"],
            "evidence": row["document"],
            "reference": row["summary"],
            "question": None,
        }
