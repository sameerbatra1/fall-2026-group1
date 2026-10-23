"""ASQA from ALCE's release: retrieved passages in, gold answers out, strata by ambiguity.

ALCE (Gao et al. 2023) ships ASQA's development split with each question's top 100 GTR passages in
one archive on the Hub (D-116). The adapter reads that pinned, checksummed file, gives the model the
first ``data.n_passages`` passages in ALCE's format (D-117), and keeps the gold annotations the
metrics need in ``Example.gold`` (D-126). The sample is stratified by number of sub-questions
(D-122).
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from typing import Any, ClassVar

from datasets import Dataset

from ..config import DataConfig
from ..logging_utils import get_logger
from ..registry import DATASETS
from .base import DatasetAdapter, DatasetError

__all__ = ["ASQAAdapter", "PASSAGE_FORMAT", "format_passages", "parse_passages"]

logger = get_logger(__name__)

#: ALCE's passage format (``doc_prompt`` in ``prompts/asqa_default.json``, commit ``246c476``),
#: numbered from 1 (D-117). Shared with the Generator's ASQA prompt so examples and the question
#: under work read the same way.
PASSAGE_FORMAT = "Document [{number}](Title: {title}): {text}"
_PASSAGE_LINE = re.compile(r"Document \[(\d+)\]\(Title: (.*?)\): (.*)")


def format_passages(passages: Sequence[Mapping[str, Any]]) -> str:
    """Render passages in ALCE's format, one per line, numbered from 1.

    Args:
        passages: Each with ``title`` and ``text``, in retrieval order.

    Returns:
        The passages joined by newlines, with no trailing newline.
    """
    return "\n".join(
        PASSAGE_FORMAT.format(number=number, title=passage["title"], text=passage["text"])
        for number, passage in enumerate(passages, start=1)
    )


def parse_passages(text: str) -> list[dict[str, str]]:
    """Recover the passages from text written by :func:`format_passages`.

    Args:
        text: Passages in ALCE's format, one per line, numbered from 1.

    Returns:
        Each passage's ``title`` and ``text``, in order.

    Raises:
        ValueError: If a line is not in the format, the numbering is not 1, 2, ..., or the
            passages do not render back to exactly ``text``.
    """
    passages = []
    for number, line in enumerate(text.split("\n"), start=1):
        match = _PASSAGE_LINE.fullmatch(line)
        if match is None or int(match.group(1)) != number:
            raise ValueError(f"line {number} is not passage [{number}] in ALCE's format")
        passages.append({"title": match.group(2), "text": match.group(3)})
    if format_passages(passages) != text:
        raise ValueError("the parsed passages do not render back to the same text")
    return passages


@DATASETS.register("tier2_asqa")
class ASQAAdapter(DatasetAdapter):
    """Tier 2 grounded long-form QA. Evaluation-only here: ALCE's file holds the dev split only.

    Per question: ``source`` and ``evidence`` are the first ``data.n_passages`` passages in ALCE's
    format, ``question`` is the ambiguous question, ``reference`` is ALCE's ``answer`` field (the
    second of the two human answers), and ``gold`` holds every sub-question's short answers and
    both human answers.

    Args:
        cfg: Must set ``n_passages`` and use split ``dev``.

    Raises:
        DatasetError: If ``n_passages`` is unset or the split is not the file's.
    """

    TIER = 2
    TASK = "grounded_qa"
    #: The only split in ALCE's ASQA file (Gao et al. 2023, §2).
    FILE_SPLIT: ClassVar[str] = "dev"

    def __init__(self, cfg: DataConfig) -> None:
        super().__init__(cfg)
        if self._n_passages is None:
            raise DatasetError(f"{self._name} needs data.n_passages (D-117)")
        if self._split != self.FILE_SPLIT:
            raise DatasetError(
                f"{self._name} reads ALCE's ASQA file, which holds split {self.FILE_SPLIT!r} only"
            )

    def _load_split(self, split: str) -> Dataset:
        if split != self.FILE_SPLIT:
            raise DatasetError(f"{self._name} has no split {split!r}")
        rows = []
        for item in json.loads(self._read_pinned_file()):
            passages = item["docs"][: self._n_passages]
            if len(passages) < self._n_passages:
                raise DatasetError(
                    f"question {item['sample_id']} has {len(passages)} passages, fewer than "
                    f"data.n_passages={self._n_passages}"
                )
            gold = {
                "short_answers": [pair["short_answers"] for pair in item["qa_pairs"]],
                "long_answers": [annotation["long_answer"] for annotation in item["annotations"]],
            }
            rows.append(
                {
                    "sample_id": item["sample_id"],
                    "question": item["question"],
                    "passages": format_passages(passages),
                    "answer": item["answer"],
                    "gold": json.dumps(gold, ensure_ascii=False),
                }
            )
        return Dataset.from_list(rows)

    def _map_row(self, row: Mapping[str, Any]) -> Mapping[str, Any]:
        return {
            "id": row["sample_id"],
            "source": row["passages"],
            "evidence": row["passages"],
            "reference": row["answer"],
            "question": row["question"],
            "gold": row["gold"],
        }

    def _partition(self, pool: Dataset) -> tuple[tuple[int, ...], ...]:
        """One stratum per group of sub-question counts in ``data.strata`` (D-122)."""
        if self._stratify_by != "sub_questions":
            return super()._partition(pool)
        stratum_of = {count: index for index, group in enumerate(self._strata) for count in group}
        buckets: list[list[int]] = [[] for _ in self._strata]
        for index, gold in enumerate(pool["gold"]):
            count = len(json.loads(gold)["short_answers"])
            if count not in stratum_of:
                raise DatasetError(
                    f"{pool['id'][index]} has {count} sub-questions, in no group of data.strata"
                )
            buckets[stratum_of[count]].append(index)
        logger.info(
            "%s sub-question strata %s; stratum sizes=%s",
            self._name,
            self._strata,
            [len(bucket) for bucket in buckets],
        )
        return tuple(tuple(bucket) for bucket in buckets)
