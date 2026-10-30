"""RAGTruth (Niu et al. 2024): Tier 3's generation test, one dataset per task type (D-155, D-158).

RAGTruth releases two files: its source items with the prompt used for each, and six models'
annotated responses, which carry the train/test split. Both are ``data.source_files`` pinned to a
commit and checked by SHA-256 (D-157). :class:`RAGTruthFiles` reads and joins them once; the
adapters here use its sources, and the judge checks (D-163) use its labelled responses.

Each source is generated for with RAGTruth's own prompt, verbatim (D-159), and scored against the
context that prompt contains (D-160). RAGTruth has no reference outputs, so ``reference`` is empty.
"""

from __future__ import annotations

import json
from abc import abstractmethod
from collections.abc import Callable, Mapping
from typing import Any, ClassVar

from datasets import Dataset

from ..logging_utils import get_logger
from ..registry import DATASETS
from .base import DatasetAdapter, DatasetError

__all__ = [
    "RAGTruthAdapter",
    "RAGTruthData2txtAdapter",
    "RAGTruthFiles",
    "RAGTruthQAAdapter",
    "RAGTruthSummaryAdapter",
]

logger = get_logger(__name__)


def _json_lines(content: bytes, name: str) -> list[dict[str, Any]]:
    """Parse a JSON-lines file, skipping blank lines; each line must be an object."""
    rows = []
    for number, line in enumerate(content.decode("utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row, dict):
            raise DatasetError(f"{name} line {number} is not a JSON object")
        rows.append(row)
    return rows


class RAGTruthFiles:
    """RAGTruth's two released files, read once and joined by source.

    A source's split is not stored with the source but with each of its responses; every response
    of one source must carry the same split (D-158).

    Args:
        read: Returns a file's bytes by its configured name; the adapter passes its checksummed
            ``_read_source_file``.

    Raises:
        DatasetError: If a source ID repeats, a task type is unknown, a response names an unknown
            source, a source has no responses, or a source's responses disagree on the split.
    """

    #: ``data.source_files`` names (the cache is flat, so prefixed) of RAGTruth's
    #: ``dataset/source_info.jsonl`` and ``dataset/response.jsonl``.
    SOURCES_FILE: ClassVar[str] = "ragtruth_source_info.jsonl"
    RESPONSES_FILE: ClassVar[str] = "ragtruth_response.jsonl"
    #: RAGTruth's three task types (Niu et al. 2024, §3.2).
    TASK_TYPES: ClassVar[tuple[str, ...]] = ("QA", "Data2txt", "Summary")

    def __init__(self, read: Callable[[str], bytes]) -> None:
        sources = _json_lines(read(self.SOURCES_FILE), self.SOURCES_FILE)
        responses = _json_lines(read(self.RESPONSES_FILE), self.RESPONSES_FILE)
        self._sources: dict[str, dict[str, Any]] = {}
        for source in sources:
            key = str(source["source_id"])
            if key in self._sources:
                raise DatasetError(f"RAGTruth source {key} appears twice")
            if source["task_type"] not in self.TASK_TYPES:
                raise DatasetError(f"RAGTruth source {key} has task type {source['task_type']!r}")
            self._sources[key] = source
        self._responses: dict[str, list[dict[str, Any]]] = {key: [] for key in self._sources}
        for response in responses:
            key = str(response["source_id"])
            if key not in self._responses:
                raise DatasetError(f"RAGTruth response {response['id']} names unknown source {key}")
            self._responses[key].append(response)
        self._split = {key: self._split_of(key) for key in self._sources}
        logger.info("RAGTruth: %d sources, %d responses", len(self._sources), len(responses))

    def _split_of(self, key: str) -> str:
        splits = {response["split"] for response in self._responses[key]}
        if len(splits) != 1:
            raise DatasetError(
                f"RAGTruth source {key} has responses in splits {sorted(splits) or 'none'}"
            )
        return splits.pop()

    def sources(self, task_type: str, split: str) -> list[dict[str, Any]]:
        """Every source of one task type in one split, in file order.

        Args:
            task_type: One of :attr:`TASK_TYPES`.
            split: ``train`` or ``test``.

        Returns:
            The source records as released: ``source_id``, ``task_type``, ``source``,
            ``source_info`` and ``prompt``.

        Raises:
            DatasetError: If the task type is unknown or the split holds none of its sources.
        """
        if task_type not in self.TASK_TYPES:
            raise DatasetError(f"RAGTruth has no task type {task_type!r}")
        selected = [
            source
            for key, source in self._sources.items()
            if source["task_type"] == task_type and self._split[key] == split
        ]
        if not selected:
            raise DatasetError(f"RAGTruth has no {task_type} sources in split {split!r}")
        return selected

    def responses(self, source_id: str) -> list[dict[str, Any]]:
        """The annotated responses to one source, as released, in file order.

        Args:
            source_id: A RAGTruth source ID.

        Returns:
            Each response with its ``model``, ``response``, ``labels`` and ``split``.

        Raises:
            DatasetError: If the source is unknown.
        """
        if source_id not in self._responses:
            raise DatasetError(f"RAGTruth has no source {source_id}")
        return list(self._responses[source_id])


class RAGTruthAdapter(DatasetAdapter):
    """Tier 3: one RAGTruth task type. Evaluation only; Tier 3 is never trainable (D-155).

    Per source: ``source`` is RAGTruth's released prompt, which the Generator sends unchanged
    (D-159); ``evidence`` is the context inside that prompt (D-160), which must appear in it
    verbatim; ``reference`` is empty; ``question`` is the question for QA, else None.

    Subclasses set ``TASK``, ``TASK_TYPE`` and how the evidence is taken from ``source_info``. The
    judge checks (D-163) take the evidence through :meth:`for_task_type` the same way.

    Raises:
        DatasetError: On loading, as :class:`RAGTruthFiles`, or if a source's evidence is not in
            its prompt.
    """

    TIER = 3
    #: RAGTruth's ``task_type`` value for this dataset.
    TASK_TYPE: ClassVar[str]

    def _load_split(self, split: str) -> Dataset:
        files = RAGTruthFiles(self._read_source_file)
        rows = [self._row(source) for source in files.sources(self.TASK_TYPE, split)]
        logger.info("%s: %d %s sources in split %s", self._name, len(rows), self.TASK_TYPE, split)
        return Dataset.from_list(rows)

    def _row(self, source: Mapping[str, Any]) -> dict[str, str | None]:
        """One flat raw row; the nested ``source_info`` is reduced to text here."""
        key = str(source["source_id"])
        prompt = source["prompt"]
        evidence = self.evidence(source["source_info"])
        if not evidence.strip() or evidence not in prompt:
            raise DatasetError(f"RAGTruth source {key}: its context is not in its prompt (D-160)")
        return {
            "source_id": key,
            "prompt": prompt,
            "evidence": evidence,
            "question": self._question(source["source_info"]),
        }

    @classmethod
    def for_task_type(cls, task_type: str) -> type[RAGTruthAdapter]:
        """The registered adapter of one RAGTruth task type.

        Args:
            task_type: One of :attr:`RAGTruthFiles.TASK_TYPES`.

        Returns:
            The adapter class.

        Raises:
            DatasetError: If no adapter handles the task type.
        """
        for adapter in cls.__subclasses__():
            if task_type == adapter.TASK_TYPE:
                return adapter
        raise DatasetError(f"no RAGTruth adapter handles task type {task_type!r}")

    @classmethod
    @abstractmethod
    def evidence(cls, source_info: Any) -> str:
        """The context a response is judged against, as the prompt shows it (D-160)."""

    def _question(self, source_info: Any) -> str | None:
        """The question, for QA; None for the other task types."""
        return None

    def _map_row(self, row: Mapping[str, Any]) -> Mapping[str, Any]:
        return {
            "id": row["source_id"],
            "source": row["prompt"],
            "evidence": row["evidence"],
            "reference": "",
            "question": row["question"],
        }


@DATASETS.register("tier3_ragtruth_qa")
class RAGTruthQAAdapter(RAGTruthAdapter):
    """RAGTruth QA: MS MARCO questions with three retrieved passages."""

    TASK = "grounded_qa"
    TASK_TYPE = "QA"

    @classmethod
    def evidence(cls, source_info: Any) -> str:
        return source_info["passages"]

    def _question(self, source_info: Any) -> str | None:
        return source_info["question"]


@DATASETS.register("tier3_ragtruth_data2txt")
class RAGTruthData2txtAdapter(RAGTruthAdapter):
    """RAGTruth Data2txt: a Yelp business record, written in the prompt as a Python mapping."""

    TASK = "data_to_text"
    TASK_TYPE = "Data2txt"

    @classmethod
    def evidence(cls, source_info: Any) -> str:
        return str(source_info)


@DATASETS.register("tier3_ragtruth_summary")
class RAGTruthSummaryAdapter(RAGTruthAdapter):
    """RAGTruth Summary: CNN/DM and recent news articles."""

    TASK = "summarization"
    TASK_TYPE = "Summary"

    @classmethod
    def evidence(cls, source_info: Any) -> str:
        return source_info
