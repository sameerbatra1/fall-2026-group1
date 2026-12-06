"""Data and statistics for validating the metric ports against published numbers.

The statistics reproduce what the source papers computed: balanced accuracy with SummaC's threshold
search (``summac/utils_scorer.py``, ``choose_best_threshold``) and ROC AUC. The data loaders rebuild
the SummaC benchmark's XSumFaith split exactly as ``summac/benchmark.py`` does, and read the
AggreFact-XSum subset of LLM-AggreFact.

For Tier 3 (D-163), two more loaders read RAGTruth's labelled responses and HaluEval's QA and
summarization pairs. Like :func:`load_aggrefact`, they return ``document``, ``claim`` and ``label``
records (label 1 is supported), with an ``id`` so each score can be traced.
"""

from __future__ import annotations

import csv
import json
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..config import MetricValidationConfig, SourceFile
from ..datasets.base import DatasetError
from ..datasets.ragtruth import RAGTruthAdapter, RAGTruthFiles
from .artifacts import fetch_pinned, sha256_file
from .base import MetricError

__all__ = [
    "HALUEVAL_SUBSETS",
    "HaluEvalSubset",
    "balanced_accuracy",
    "build_xsumfaith",
    "choose_best_threshold",
    "form_statistics",
    "load_aggrefact",
    "load_halueval",
    "load_ragtruth_responses",
    "load_xsumfaith",
    "roc_auc",
]


@dataclass(frozen=True, slots=True)
class HaluEvalSubset:
    """Where one HaluEval subset keeps its fields, and how its outputs are judged (D-163).

    Attributes:
        file: The ``metrics.validation.halueval_files`` name of its data file.
        document: Field holding the grounding text.
        right: Field holding the right output.
        hallucinated: Field holding the hallucinated output.
        question: Field holding the question, joined before the answer into one claim; None when
            the output is judged alone.
        by_sentence: Judge each sentence of the output (the any-sentence rule) rather than the
            output as one claim.
    """

    file: str
    document: str
    right: str
    hallucinated: str
    question: str | None
    by_sentence: bool


#: The two HaluEval subsets checked (D-163), keyed as ``metrics.validation.halueval_subsets`` names
#: them. Field names as released (Li et al. 2023, §2). A QA answer is one claim; a summary is
#: judged sentence by sentence.
HALUEVAL_SUBSETS: dict[str, HaluEvalSubset] = {
    "qa": HaluEvalSubset(
        file="halueval_qa_data.json",
        document="knowledge",
        right="right_answer",
        hallucinated="hallucinated_answer",
        question="question",
        by_sentence=False,
    ),
    "summarization": HaluEvalSubset(
        file="halueval_summarization_data.json",
        document="document",
        right="right_summary",
        hallucinated="hallucinated_summary",
        question=None,
        by_sentence=True,
    ),
}


def balanced_accuracy(labels: Sequence[int], predictions: Sequence[int]) -> float:
    """Mean recall over the classes present in ``labels``, as scikit-learn computes it.

    Args:
        labels: Gold binary labels.
        predictions: Predicted binary labels, aligned with ``labels``.

    Returns:
        Balanced accuracy in [0, 1].

    Raises:
        MetricError: If the inputs are empty or misaligned.
    """
    gold = np.asarray(labels)
    pred = np.asarray(predictions)
    if gold.size == 0 or gold.shape != pred.shape:
        raise MetricError("balanced accuracy needs non-empty, aligned labels and predictions")
    recalls = [float(np.mean(pred[gold == cls] == cls)) for cls in np.unique(gold)]
    return float(np.mean(recalls))


def choose_best_threshold(
    labels: Sequence[int], scores: Sequence[float], percentile_step: float
) -> tuple[float, float]:
    """SummaC's threshold search: the percentile threshold with the best balanced accuracy.

    Candidates are the score percentiles at ``0, step, 2*step, ...`` below 100; a score strictly
    above the threshold is predicted consistent. Ties keep the later threshold, as the original
    ``>=`` comparison does.

    Args:
        labels: Gold binary labels.
        scores: Metric scores, aligned with ``labels``.
        percentile_step: Spacing of candidate percentiles.

    Returns:
        ``(threshold, balanced_accuracy)`` for the best candidate.
    """
    values = np.asarray(scores, dtype=float)
    best_threshold, best_accuracy = 0.0, 0.0
    for percentile in np.arange(0, 100, percentile_step):
        threshold = float(np.percentile(values, percentile))
        accuracy = balanced_accuracy(labels, (values > threshold).astype(int))
        if accuracy >= best_accuracy:
            best_threshold, best_accuracy = threshold, accuracy
    return best_threshold, best_accuracy


def roc_auc(labels: Sequence[int], scores: Sequence[float]) -> float:
    """Area under the ROC curve, with tied scores counted as half, as scikit-learn computes it.

    Args:
        labels: Gold binary labels; 1 is the positive class.
        scores: Metric scores, aligned with ``labels``.

    Returns:
        ROC AUC in [0, 1].

    Raises:
        MetricError: If either class is absent or the inputs are misaligned.
    """
    gold = np.asarray(labels).astype(bool)
    values = np.asarray(scores, dtype=float)
    positives, negatives = int(gold.sum()), int((~gold).sum())
    if gold.shape != values.shape or positives == 0 or negatives == 0:
        raise MetricError("ROC AUC needs aligned inputs containing both classes")
    _, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
    upper = np.cumsum(counts)
    ranks = (upper - (counts - 1) / 2.0)[inverse]
    return float((ranks[gold].sum() - positives * (positives + 1) / 2.0) / (positives * negatives))


def build_xsumfaith(
    rows: Sequence[Mapping[str, str]], documents: Mapping[str, str]
) -> dict[str, list[dict[str, object]]]:
    """Group XSumFaith annotations into labelled pairs and split them as the SummaC benchmark does.

    Annotations are grouped by (article, system) in file order. The label is 1 when the most common
    annotation is ``NULL`` (no hallucination), else 0. Groups alternate between validation and test.

    Args:
        rows: Annotation rows with ``bbcid``, ``system``, ``summary`` and ``hallucination_type``.
        documents: Article text keyed by BBC id.

    Returns:
        ``{"val": [...], "test": [...]}``, each item holding ``document``, ``summary``, ``label``.

    Raises:
        MetricError: If an annotated article is missing from ``documents``.
    """
    groups: dict[tuple[str, str], list[Mapping[str, str]]] = {}
    for row in rows:
        groups.setdefault((row["bbcid"], row["system"]), []).append(row)
    split: dict[str, list[dict[str, object]]] = {"val": [], "test": []}
    for index, ((bbcid, _system), members) in enumerate(groups.items()):
        if bbcid not in documents:
            raise MetricError(f"XSumFaith article {bbcid} is missing from the XSum test split")
        majority = Counter(member["hallucination_type"] for member in members).most_common(1)[0][0]
        item = {
            "document": documents[bbcid],
            "summary": members[0]["summary"],
            "label": 1 if majority == "NULL" else 0,
        }
        split["val" if index % 2 == 0 else "test"].append(item)
    return split


def load_xsumfaith(
    cfg: MetricValidationConfig, cache_dir: Path
) -> dict[str, list[dict[str, object]]]:
    """Download the pinned annotations and pinned XSum articles, and build the benchmark split.

    Args:
        cfg: Validation configuration.
        cache_dir: Where the annotation file is cached.

    Returns:
        As :func:`build_xsumfaith`.
    """
    from datasets import load_dataset

    path = fetch_pinned(cfg.xsumfaith_url, cfg.xsumfaith_sha256, cache_dir / "validation")
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    xsum = load_dataset(cfg.xsum_path, revision=cfg.xsum_revision, split="test")
    documents = dict(zip(xsum["id"], xsum["document"], strict=True))
    return build_xsumfaith(rows, documents)


def load_aggrefact(
    cfg: MetricValidationConfig, subset: str | None = None
) -> list[dict[str, object]]:
    """Read the pinned LLM-AggreFact test file and keep one subset.

    The dataset is gated: the account behind the environment's HuggingFace token must have accepted
    its terms.

    Args:
        cfg: Validation configuration.
        subset: Subset to keep, as the file names it; defaults to ``cfg.aggrefact_dataset``.

    Returns:
        Items holding ``document``, ``claim`` and ``label``.

    Raises:
        MetricError: If the file does not match its pinned digest or the subset is empty.
    """
    from datasets import Dataset
    from huggingface_hub import hf_hub_download

    path = Path(
        hf_hub_download(
            cfg.aggrefact_repo,
            cfg.aggrefact_file,
            repo_type="dataset",
            revision=cfg.aggrefact_revision,
        )
    )
    actual = sha256_file(path)
    if actual != cfg.aggrefact_sha256:
        raise MetricError(f"{path} has sha256 {actual}, expected {cfg.aggrefact_sha256}")
    wanted = cfg.aggrefact_dataset if subset is None else subset
    table = Dataset.from_parquet(str(path)).filter(lambda row: row["dataset"] == wanted)
    if len(table) == 0:
        raise MetricError(f"LLM-AggreFact has no rows for {wanted}")
    return [
        {"document": str(doc), "claim": str(claim), "label": int(label)}
        for doc, claim, label in zip(table["doc"], table["claim"], table["label"], strict=True)
    ]


def _pinned_reader(
    files: Sequence[SourceFile] | None, directory: Path, setting: str
) -> Callable[[str], bytes]:
    """Read pinned files by name, each downloaded once into ``directory`` and checked every time."""
    if not files:
        raise MetricError(f"metrics.validation.{setting} is not set (D-166)")
    by_name = {entry.name: entry for entry in files}

    def read(name: str) -> bytes:
        """The bytes of one pinned validation file, downloaded and checked on first use."""
        entry = by_name.get(name)
        if entry is None:
            raise MetricError(f"metrics.validation.{setting} has no file named {name!r}")
        return fetch_pinned(entry.url, entry.sha256, directory, filename=entry.name).read_bytes()

    return read


def load_ragtruth_responses(
    cfg: MetricValidationConfig, cache_dir: Path, task_type: str
) -> list[dict[str, object]]:
    """RAGTruth's labelled responses to one task type's sources in ``cfg.ragtruth_split`` (D-163).

    Each response is judged against the context its source's prompt contains, taken exactly as the
    Tier 3 adapter takes it (D-160). A response is labelled hallucinated (0) when its annotators
    marked at least one span, else supported (1).

    Args:
        cfg: Validation configuration; reads ``ragtruth_files`` and ``ragtruth_split``.
        cache_dir: Where the files are cached, under ``validation/``.
        task_type: A RAGTruth task type, e.g. ``QA``.

    Returns:
        Items holding ``id``, ``model``, ``document``, ``claim`` and ``label``, in file order.

    Raises:
        MetricError: If a file is unset, fails its digest, or does not join (as
            :class:`RAGTruthFiles`), or no adapter handles ``task_type``.
    """
    read = _pinned_reader(cfg.ragtruth_files, cache_dir / "validation", "ragtruth_files")
    try:
        files = RAGTruthFiles(read)
        evidence = RAGTruthAdapter.for_task_type(task_type).evidence
        items = [
            {
                "id": str(response["id"]),
                "model": response["model"],
                "document": evidence(source["source_info"]),
                "claim": response["response"],
                "label": 0 if response["labels"] else 1,
            }
            for source in files.sources(task_type, cfg.ragtruth_split)
            for response in files.responses(str(source["source_id"]))
        ]
    except DatasetError as exc:
        raise MetricError(f"RAGTruth: {exc}") from exc
    return items


def load_halueval(
    cfg: MetricValidationConfig, cache_dir: Path, subset: str
) -> list[dict[str, object]]:
    """Every row of one HaluEval subset, as two items: its right and its hallucinated output.

    A QA item's claim is the question and the answer joined by ``cfg.halueval_qa_join`` (D-163);
    a summarization item's claim is the summary.

    Args:
        cfg: Validation configuration; reads ``halueval_files`` and ``halueval_qa_join``.
        cache_dir: Where the files are cached, under ``validation/``.
        subset: A key of :data:`HALUEVAL_SUBSETS`.

    Returns:
        Items holding ``id``, ``row``, ``document``, ``claim``, ``output`` (the answer or summary
        alone) and ``label`` (1 for the right output, 0 for the hallucinated one), row by row.

    Raises:
        MetricError: If the subset is unknown, a file is unset or fails its digest, a line is not
            a JSON object, or QA has no joining text.
    """
    spec = HALUEVAL_SUBSETS.get(subset)
    if spec is None:
        raise MetricError(f"HaluEval has no subset {subset!r}; known: {sorted(HALUEVAL_SUBSETS)}")
    if spec.question is not None and cfg.halueval_qa_join is None:
        raise MetricError("metrics.validation.halueval_qa_join is not set (D-163)")
    read = _pinned_reader(cfg.halueval_files, cache_dir / "validation", "halueval_files")
    items: list[dict[str, object]] = []
    lines = read(spec.file).decode("utf-8").splitlines()
    for index, row in enumerate(json.loads(line) for line in lines if line.strip()):
        if not isinstance(row, dict):
            raise MetricError(f"{spec.file} row {index} is not a JSON object")
        outputs = (("right", spec.right, 1), ("hallucinated", spec.hallucinated, 0))
        for kind, field, label in outputs:
            output = row[field]
            claim = output
            if spec.question is not None:
                claim = f"{row[spec.question]}{cfg.halueval_qa_join}{output}"
            items.append(
                {
                    "id": f"{index}-{kind}",
                    "row": index,
                    "document": row[spec.document],
                    "claim": claim,
                    "output": output,
                    "label": label,
                }
            )
    return items


def form_statistics(
    items: Sequence[Mapping[str, object]], predictions: Sequence[int], short_words: int
) -> dict[str, float | int | None]:
    """D-163's report beside the HaluEval accuracy: how output length relates to the verdict.

    Args:
        items: As :func:`load_halueval` returns them.
        predictions: 1 where the judge accepted the item, aligned with ``items``.
        short_words: Outputs of this many words or fewer count as short.

    Returns:
        The share of right outputs accepted, short and longer separately (None when a group is
        empty), with each group's size; the number of rows whose hallucinated output has more
        words than its right one; and the median word count of each kind.
    """
    words = [len(str(item["output"]).split()) for item in items]
    right = [(n, p) for item, n, p in zip(items, words, predictions, strict=True) if item["label"]]
    short = [p for n, p in right if n <= short_words]
    longer = [p for n, p in right if n > short_words]
    by_row: dict[object, dict[int, int]] = {}
    for item, n in zip(items, words, strict=True):
        by_row.setdefault(item["row"], {})[int(item["label"])] = n
    return {
        "right_accepted_short": float(np.mean(short)) if short else None,
        "n_right_short": len(short),
        "right_accepted_longer": float(np.mean(longer)) if longer else None,
        "n_right_longer": len(longer),
        "rows_hallucinated_longer": sum(1 for n in by_row.values() if n[0] > n[1]),
        "n_rows": len(by_row),
        "median_words_right": float(np.median([n for n, _ in right])),
        "median_words_hallucinated": float(
            np.median([n for item, n in zip(items, words, strict=True) if not item["label"]])
        ),
    }
