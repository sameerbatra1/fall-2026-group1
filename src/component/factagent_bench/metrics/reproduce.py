"""Reproduce the published validation number of each metric port (D-018, D-023 to D-025, D-124).

    python3 src/validate_metrics.py --metric summac --metric alignscore
    python3 src/validate_metrics.py --metric claude_judge     # D-172 pilot; bills Amazon Bedrock

This checks the ports; it is not a run, so nothing goes to ``results/``. The summary and every
per-item score go to ``<metrics.cache_dir>/validation/`` so each reported number can be traced.

The Tier 3 judge checks (D-163) read settings kept in the Tier 3 config (D-166):

    python3 src/validate_metrics.py --config src/configs/data/tier3_ragtruth.yaml \
        --metric minicheck_ragtruth --metric minicheck_halueval

Two of them have no published target; their ``target`` is None.
"""

from __future__ import annotations

import argparse
import dataclasses
import gc
import json
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import partial
from pathlib import Path

from ..config import (
    ClaudeJudgeConfig,
    ConfigError,
    LoggingConfig,
    MetricsConfig,
    ServingConfig,
    load_group,
)
from ..env import EnvFileError, load_env_file
from ..logging_utils import configure_logging, get_logger
from ..seeding import make_sampling_rng
from .base import MetricError
from .minicheck import sentence_min
from .validation import (
    HALUEVAL_SUBSETS,
    balanced_accuracy,
    choose_best_threshold,
    form_statistics,
    load_aggrefact,
    load_halueval,
    load_ragtruth_responses,
    load_xsumfaith,
    roc_auc,
)

__all__ = ["Reproduction", "main", "reproduce", "unset_settings"]

logger = get_logger(__name__)

_XSUMFAITH = "SummaC benchmark XSumFaith, test split"


@dataclass(frozen=True, slots=True)
class Reproduction:
    """One achieved number next to its published target, both in percent.

    Attributes:
        score: Metric key the number is computed from.
        dataset: Evaluation data.
        statistic: What was computed, including how any threshold was set.
        achieved: Value this port produced.
        target: Published value; None where none is published for this setting.
        n_items: Items the value was computed over.
    """

    score: str
    dataset: str
    statistic: str
    achieved: float
    target: float | None
    n_items: int

    @property
    def gap(self) -> float | None:
        """Achieved minus target, in percentage points; None without a target."""
        return None if self.target is None else self.achieved - self.target


Details = dict[str, object]
Reproducer = Callable[[MetricsConfig, dict[str, object]], tuple[list[Reproduction], Details]]


def _columns(items: list[dict[str, object]], summary_key: str) -> tuple[list, list, list]:
    return (
        [item["document"] for item in items],
        [item[summary_key] for item in items],
        [item["label"] for item in items],
    )


def _xsumfaith(cfg: MetricsConfig, cache: dict[str, object]) -> dict[str, list[dict[str, object]]]:
    if "xsumfaith" not in cache:
        cache["xsumfaith"] = load_xsumfaith(cfg.validation, Path(cfg.cache_dir).expanduser())
    return cache["xsumfaith"]


def _reproduce_summac(
    cfg: MetricsConfig, cache: dict[str, object]
) -> tuple[list[Reproduction], Details]:
    from .summac import SummaC

    data = _xsumfaith(cfg, cache)
    val_docs, val_sums, val_labels = _columns(data["val"], "summary")
    test_docs, test_sums, test_labels = _columns(data["test"], "summary")
    metric = SummaC(cfg)
    val_scores = metric.pair_scores(val_docs, val_sums)
    test_scores = metric.pair_scores(test_docs, test_sums)
    targets = {
        "summac_zs": cfg.validation.target_summac_zs_bacc,
        "summac_conv": cfg.validation.target_summac_conv_bacc,
    }
    results, thresholds = [], {}
    for key, target in targets.items():
        threshold, _ = choose_best_threshold(
            val_labels, val_scores[key], cfg.validation.threshold_percentile_step
        )
        thresholds[key] = threshold
        predictions = [int(score > threshold) for score in test_scores[key]]
        results.append(
            Reproduction(
                score=key,
                dataset=_XSUMFAITH,
                statistic="balanced accuracy, threshold selected on the validation split",
                achieved=100.0 * balanced_accuracy(test_labels, predictions),
                target=target,
                n_items=len(test_labels),
            )
        )
    details = {
        "thresholds": thresholds,
        "val_labels": val_labels,
        "val_scores": val_scores,
        "test_labels": test_labels,
        "test_scores": test_scores,
    }
    return results, details


def _auc_reproducer(key: str, target_field: str) -> Reproducer:
    def run(cfg: MetricsConfig, cache: dict[str, object]) -> tuple[list[Reproduction], Details]:
        """Score XSumFaith's test split and compare its ROC AUC with the published number."""
        from . import AlignScore, FactCC

        data = _xsumfaith(cfg, cache)
        docs, sums, labels = _columns(data["test"], "summary")
        metric = {"alignscore": AlignScore, "factcc": FactCC}[key](cfg)
        scores = metric.pair_scores(docs, sums)
        result = Reproduction(
            score=key,
            dataset=_XSUMFAITH,
            statistic="ROC AUC",
            achieved=100.0 * roc_auc(labels, scores),
            target=getattr(cfg.validation, target_field),
            n_items=len(labels),
        )
        return [result], {"test_labels": labels, "test_scores": scores}

    return run


def _reproduce_minicheck(
    cfg: MetricsConfig, cache: dict[str, object]
) -> tuple[list[Reproduction], Details]:
    from .minicheck import MiniCheck

    items = load_aggrefact(cfg.validation)
    docs, claims, labels = _columns(items, "claim")
    metric = MiniCheck(cfg)
    scores = [metric.claim_support(doc, claim) for doc, claim in zip(docs, claims, strict=True)]
    predictions = [int(score > cfg.minicheck.threshold) for score in scores]
    result = Reproduction(
        score="minicheck",
        dataset=f"LLM-AggreFact {cfg.validation.aggrefact_dataset}, test split",
        statistic=f"balanced accuracy, fixed threshold {cfg.minicheck.threshold}",
        achieved=100.0 * balanced_accuracy(labels, predictions),
        target=cfg.validation.target_minicheck_bacc,
        n_items=len(labels),
    )
    return [result], {"labels": labels, "scores": scores}


def _reproduce_claude_judge(
    cfg: MetricsConfig, cache: dict[str, object]
) -> tuple[list[Reproduction], Details]:
    """D-172's pilot: each Claude labeler on AggreFact-XSum's human labels.

    The target is MiniCheck-FT5's published balanced accuracy on the same split, the judge the
    labels are meant to check. Balanced accuracy is over the labelled items; unlabelled items are
    counted in the details. With ``pilot_items: heldout`` only the held-out half is labelled
    (D-175), and the details list which items those were.
    """
    from .claude_judge import ClaudeJudge

    judge_cfg = cfg.claude_judge
    docs, claims, labels = _columns(load_aggrefact(cfg.validation), "claim")
    indices = _pilot_indices(len(labels), judge_cfg)
    docs, claims = [docs[i] for i in indices], [claims[i] for i in indices]
    labels = [labels[i] for i in indices]
    results: list[Reproduction] = []
    details: Details = {
        "prompt_version": judge_cfg.prompt_version,
        "pilot_items": judge_cfg.pilot_items,
        "item_indices": indices,
        "labels": labels,
    }
    for model in judge_cfg.models:
        verdicts = ClaudeJudge(cfg, model=model).judge_many(list(zip(docs, claims, strict=True)))
        kept = [(y, v.label) for y, v in zip(labels, verdicts, strict=True) if v.label is not None]
        if not kept:
            raise MetricError(f"{model} labelled none of the {len(labels)} items")
        results.append(
            Reproduction(
                score=f"claude_judge {model}",
                dataset=(
                    f"LLM-AggreFact {cfg.validation.aggrefact_dataset}, test split, "
                    f"{judge_cfg.pilot_items} items"
                ),
                statistic=(
                    f"balanced accuracy, {judge_cfg.prompt_version}; target is MiniCheck-FT5's"
                ),
                achieved=100.0 * balanced_accuracy([y for y, _ in kept], [int(p) for _, p in kept]),
                target=cfg.validation.target_minicheck_bacc,
                n_items=len(kept),
            )
        )
        details[model] = {
            "unlabelled": len(labels) - len(kept),
            "verdicts": [
                {
                    "label": v.label,
                    "failure": v.failure,
                    "claims": json.loads(v.claims_json()),
                    "input_tokens": v.input_tokens,
                    "output_tokens": v.output_tokens,
                }
                for v in verdicts
            ],
        }
    return results, details


def _pilot_indices(n_items: int, judge_cfg: ClaudeJudgeConfig) -> list[int]:
    """Positions of the AggreFact-XSum items the pilot labels, in file order (D-175).

    ``all`` is every item. ``heldout`` is half of all items, rounded down, drawn with
    ``sample_seed`` from those not in ``pilot_read_items``, so no item read while writing a prompt
    can score it.

    Raises:
        MetricError: If a read position is out of range.
    """
    if judge_cfg.pilot_items == "all":
        return list(range(n_items))
    read = set(judge_cfg.pilot_read_items)
    if read and max(read) >= n_items:
        raise MetricError(f"pilot_read_items holds positions past the {n_items} items")
    unread = [i for i in range(n_items) if i not in read]
    return sorted(make_sampling_rng(judge_cfg.sample_seed).sample(unread, n_items // 2))


def _aggrefact_reproducer(key: str, subsets_field: str, targets: str) -> Reproducer:
    """MiniCheck or AlignScore on named LLM-AggreFact subsets.

    The long-form QA subsets check ASQA's judges (D-124); the RAGTruth subset checks Tier 3's
    (D-163). Balanced accuracy at a fixed threshold, the setting of Tang et al. 2024, Table 2:
    MiniCheck's configured threshold, and AlignScore's ``validation.alignscore_threshold``.

    Args:
        key: ``minicheck`` or ``alignscore``.
        subsets_field: ``metrics.validation`` field listing the subsets.
        targets: Middle of the target fields' names, ``target_<key>_<targets>_bacc``.
    """

    def run(cfg: MetricsConfig, cache: dict[str, object]) -> tuple[list[Reproduction], Details]:
        """Score each configured subset and compare balanced accuracy with the published target."""
        from .alignscore import AlignScore
        from .minicheck import MiniCheck

        validation = cfg.validation
        published = getattr(validation, f"target_{key}_{targets}_bacc")
        if key == "minicheck":
            checker = MiniCheck(cfg)
            threshold = cfg.minicheck.threshold

            def scores_of(docs: list, claims: list) -> list[float]:
                """Support score of each claim against its document."""
                return [checker.claim_support(d, c) for d, c in zip(docs, claims, strict=True)]

        else:
            aligner = AlignScore(cfg)
            threshold = validation.alignscore_threshold

            def scores_of(docs: list, claims: list) -> list[float]:
                """Support score of each claim against its document."""
                return [float(s) for s in aligner.pair_scores(docs, claims)]

        results, details = [], {}
        subsets = getattr(validation, subsets_field)
        for subset, target in zip(subsets, published, strict=True):
            docs, claims, labels = _columns(load_aggrefact(validation, subset), "claim")
            scores = scores_of(docs, claims)
            predictions = [int(score > threshold) for score in scores]
            results.append(
                Reproduction(
                    score=key,
                    dataset=f"LLM-AggreFact {subset}, test split",
                    statistic=f"balanced accuracy, fixed threshold {threshold}",
                    achieved=100.0 * balanced_accuracy(labels, predictions),
                    target=target,
                    n_items=len(labels),
                )
            )
            details[subset] = {"labels": labels, "scores": scores}
        return results, details

    return run


def _judge(key: str, cfg: MetricsConfig) -> tuple[Callable[[str, str], float], float]:
    """One judge's support for a (document, claim) pair, and its fixed threshold (D-163)."""
    if key == "minicheck":
        from .minicheck import MiniCheck

        return MiniCheck(cfg).claim_support, cfg.minicheck.threshold
    from .alignscore import AlignScore

    return AlignScore(cfg).claim_support, cfg.validation.alignscore_threshold


def _judged(
    items: list[dict[str, object]], support: Callable[[str, str], float], by_sentence: bool
) -> list[float]:
    """Each item's score: its weakest sentence's support (D-163), or the support of its claim."""
    if by_sentence:
        return [sentence_min(item["claim"], partial(support, item["document"])) for item in items]
    return [support(item["document"], item["claim"]) for item in items]


def _cached(cache: dict[str, object], key: str, load: Callable[[], list]) -> list:
    if key not in cache:
        cache[key] = load()
    return cache[key]


def _ragtruth_reproducer(key: str) -> Reproducer:
    """MiniCheck or AlignScore on RAGTruth's labelled responses, one result per task type (D-163).

    A response is accepted only if every sentence is: its weakest sentence must score above the
    judge's fixed threshold. Balanced accuracy against the human labels; no published target.
    """

    def run(cfg: MetricsConfig, cache: dict[str, object]) -> tuple[list[Reproduction], Details]:
        """Score each RAGTruth task type; balanced accuracy against the human labels."""
        validation = cfg.validation
        cache_dir = Path(cfg.cache_dir).expanduser()
        support, threshold = _judge(key, cfg)
        results, details = [], {}
        for task_type in validation.ragtruth_task_types:
            items = _cached(
                cache,
                f"ragtruth:{task_type}",
                partial(load_ragtruth_responses, validation, cache_dir, task_type),
            )
            scores = _judged(items, support, by_sentence=True)
            labels = [item["label"] for item in items]
            predictions = [int(score > threshold) for score in scores]
            results.append(
                Reproduction(
                    score=key,
                    dataset=f"RAGTruth {task_type}, {validation.ragtruth_split} split responses",
                    statistic=(
                        f"balanced accuracy, fixed threshold {threshold}, "
                        "accepted only if every sentence is"
                    ),
                    achieved=100.0 * balanced_accuracy(labels, predictions),
                    target=None,
                    n_items=len(items),
                )
            )
            details[task_type] = {
                "ids": [item["id"] for item in items],
                "labels": labels,
                "scores": scores,
            }
        return results, details

    return run


def _halueval_reproducer(key: str) -> Reproducer:
    """MiniCheck or AlignScore on HaluEval's QA and summarization pairs (D-163).

    Every row gives two items, its right and its hallucinated output, so the classes are balanced
    and balanced accuracy equals Li et al. 2023's accuracy (§3.2.1). A QA claim is judged as one;
    a summary is accepted only if every sentence is. Each subset's length report goes in the
    details; no published target.
    """

    def run(cfg: MetricsConfig, cache: dict[str, object]) -> tuple[list[Reproduction], Details]:
        """Score each HaluEval subset; balanced accuracy, with each subset's length report."""
        validation = cfg.validation
        cache_dir = Path(cfg.cache_dir).expanduser()
        support, threshold = _judge(key, cfg)
        results, details = [], {}
        for subset in validation.halueval_subsets:
            items = _cached(
                cache, f"halueval:{subset}", partial(load_halueval, validation, cache_dir, subset)
            )
            by_sentence = HALUEVAL_SUBSETS[subset].by_sentence
            scores = _judged(items, support, by_sentence)
            labels = [item["label"] for item in items]
            predictions = [int(score > threshold) for score in scores]
            form = form_statistics(items, predictions, validation.halueval_short_answer_words)
            unit = "accepted only if every sentence is" if by_sentence else "one claim per output"
            results.append(
                Reproduction(
                    score=key,
                    dataset=f"HaluEval {subset}, every row, both outputs",
                    statistic=f"accuracy (balanced classes), fixed threshold {threshold}, {unit}",
                    achieved=100.0 * balanced_accuracy(labels, predictions),
                    target=None,
                    n_items=len(items),
                )
            )
            logger.info("HaluEval %s, %s, by output length: %s", subset, key, form)
            details[subset] = {
                "ids": [item["id"] for item in items],
                "labels": labels,
                "scores": scores,
                "form": form,
            }
        return results, details

    return run


REPRODUCERS: dict[str, Reproducer] = {
    "summac": _reproduce_summac,
    "alignscore": _auc_reproducer("alignscore", "target_alignscore_auc"),
    "factcc": _auc_reproducer("factcc", "target_factcc_auc"),
    "minicheck": _reproduce_minicheck,
    "minicheck_qa": _aggrefact_reproducer("minicheck", "aggrefact_qa_subsets", "qa"),
    "alignscore_qa": _aggrefact_reproducer("alignscore", "aggrefact_qa_subsets", "qa"),
    "minicheck_aggrefact_ragtruth": _aggrefact_reproducer(
        "minicheck", "aggrefact_ragtruth_subsets", "ragtruth"
    ),
    "alignscore_aggrefact_ragtruth": _aggrefact_reproducer(
        "alignscore", "aggrefact_ragtruth_subsets", "ragtruth"
    ),
    "minicheck_ragtruth": _ragtruth_reproducer("minicheck"),
    "alignscore_ragtruth": _ragtruth_reproducer("alignscore"),
    "minicheck_halueval": _halueval_reproducer("minicheck"),
    "alignscore_halueval": _halueval_reproducer("alignscore"),
    "claude_judge": _reproduce_claude_judge,
}

#: Reproductions that bill an external API; they run only when named with ``--metric``.
PAID = frozenset({"claude_judge"})

_RAGTRUTH_SETTINGS = ("ragtruth_files", "ragtruth_split", "ragtruth_task_types")
_HALUEVAL_SETTINGS = (
    "halueval_files",
    "halueval_subsets",
    "halueval_qa_join",
    "halueval_short_answer_words",
)
#: ``metrics.validation`` settings each Tier 3 check reads. They are set in the Tier 3 config, not
#: in ``base.yaml`` (D-166), so these checks are skipped by default and refused when unset.
_TIER3_SETTINGS: dict[str, tuple[str, ...]] = {
    "minicheck_aggrefact_ragtruth": ("aggrefact_ragtruth_subsets",),
    "alignscore_aggrefact_ragtruth": ("aggrefact_ragtruth_subsets",),
    "minicheck_ragtruth": _RAGTRUTH_SETTINGS,
    "alignscore_ragtruth": _RAGTRUTH_SETTINGS,
    "minicheck_halueval": _HALUEVAL_SETTINGS,
    "alignscore_halueval": _HALUEVAL_SETTINGS,
}


def unset_settings(cfg: MetricsConfig, name: str) -> list[str]:
    """The ``metrics.validation`` settings a reproduction needs that are empty in ``cfg``.

    Args:
        cfg: Metric configuration.
        name: Key of :data:`REPRODUCERS`.

    Returns:
        Field names, in order; empty when the reproduction can run.
    """
    return [f for f in _TIER3_SETTINGS.get(name, ()) if getattr(cfg.validation, f) in (None, ())]


def reproduce(cfg: MetricsConfig, names: list[str], out_dir: Path) -> list[Reproduction]:
    """Run the named reproductions one at a time, freeing each model before the next loads.

    Args:
        cfg: Metric configuration.
        names: Keys of :data:`REPRODUCERS`.
        out_dir: Where each reproduction's JSON record is written.

    Returns:
        Every achieved number with its target.

    Raises:
        MetricError: If a requested reproduction's settings are unset (checked before any model
            loads), or a download, digest check or scorer fails.
    """
    import torch

    unset = {name: fields for name in names if (fields := unset_settings(cfg, name))}
    if unset:
        listed = "; ".join(f"{name}: {', '.join(fields)}" for name, fields in unset.items())
        raise MetricError(
            f"metrics.validation settings unset ({listed}); the Tier 3 checks run with the "
            "Tier 3 config (D-166)"
        )
    out_dir.mkdir(parents=True, exist_ok=True)
    cache: dict[str, object] = {}
    everything: list[Reproduction] = []
    for name in names:
        started = time.monotonic()
        results, details = REPRODUCERS[name](cfg, cache)
        elapsed = time.monotonic() - started
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        record = {
            "metric": name,
            "finished_utc": stamp,
            "elapsed_s": elapsed,
            "results": [{**dataclasses.asdict(r), "gap": r.gap} for r in results],
            "config": dataclasses.asdict(cfg),
            "details": details,
        }
        path = out_dir / f"{name}-{stamp}.json"
        path.write_text(json.dumps(record, indent=1), encoding="utf-8")
        for r in results:
            logger.info(
                "%s | %s | %s: achieved %.1f, target %s, gap %s (n=%d, %.0f s) -> %s",
                r.score,
                r.dataset,
                r.statistic,
                r.achieved,
                "none published" if r.target is None else f"{r.target:.1f}",
                "-" if r.gap is None else f"{r.gap:+.1f}",
                r.n_items,
                elapsed,
                path,
            )
        everything.extend(results)
    return everything


def main(argv: list[str] | None, repo_root: Path, default_config: Path) -> int:
    """Command-line wrapper for :func:`reproduce`.

    Args:
        argv: Arguments, excluding the program name.
        repo_root: Repository root, against which the ``.env`` path resolves.
        default_config: Config used when ``--config`` is not given.

    Returns:
        0 when every requested reproduction ran, 1 otherwise. A gap to the target is reported, not
        treated as a failure.
    """
    parser = argparse.ArgumentParser(
        description="Reproduce the published validation number of each metric port."
    )
    parser.add_argument(
        "--metric",
        dest="metrics",
        action="append",
        choices=sorted(REPRODUCERS),
        help="metric to validate; repeat for several; default every one the config sets up, "
        "except claude_judge, which bills Amazon Bedrock",
    )
    parser.add_argument("--config", type=Path, default=default_config, help="config file to use")
    parser.add_argument("--set", dest="overrides", action="append", help="key.path=value")
    args = parser.parse_args(argv)
    try:
        configure_logging(load_group(args.config, "logging", LoggingConfig, args.overrides))
        cfg = load_group(args.config, "metrics", MetricsConfig, args.overrides)
        serving = load_group(args.config, "serving", ServingConfig, args.overrides)
        # LLM-AggreFact is gated; the HuggingFace token comes from the same .env serving uses.
        load_env_file(repo_root / serving.env_file)
        names = args.metrics or [
            name for name in REPRODUCERS if name not in PAID and not unset_settings(cfg, name)
        ]
        reproduce(cfg, names, Path(cfg.cache_dir).expanduser() / "validation")
    except (ConfigError, EnvFileError, MetricError) as exc:
        logger.error("metric validation failed: %s", exc)
        return 1
    return 0
