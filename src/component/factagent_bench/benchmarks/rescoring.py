"""What the scoring-only controls share (D-206, D-208): checking source runs, scoring texts, and
per-article intervals.

A scoring-only control serves no model. It reads finished runs, scores texts with the metrics
those runs used, and compares articles with the D-115 paired bootstrap.
"""

from __future__ import annotations

import dataclasses
import json
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from ..analysis.bootstrap import PairedBootstrap
from ..config import ConfigError, ExperimentConfig, MetricsConfig, load_config
from ..logging_utils import get_logger
from ..registry import METRICS
from ..types import Example
from .runner import _release_gpu_memory

__all__ = ["article_interval", "check_source", "score_texts"]

logger = get_logger(__name__)


def check_source(path: Path, first: ExperimentConfig) -> tuple[dict[str, Any], int]:
    """A source run's record and seed, after checking it can be compared with ``first``.

    Args:
        path: The source run's directory.
        first: The resolved config of the run every source is compared with.

    Returns:
        The run's ID, commit and dirty flag, and its seed.

    Raises:
        ConfigError: If the run's articles or metric settings differ from ``first``'s, or it did
            not finish with status success.
    """
    source = load_config(path / "config.resolved.yaml")
    if source.data != first.data or source.metrics != first.metrics:
        raise ConfigError(f"{path.name} differs from the first run in its articles or metrics")
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    summary = json.loads((path / "summary.json").read_text(encoding="utf-8"))
    if summary.get("status") != "success":
        raise ConfigError(f"{path.name} did not finish with status success")
    git = manifest.get("git", {})
    record = {"run_id": path.name, "sha": git.get("sha"), "dirty": git.get("dirty")}
    return record, source.run.seed


def score_texts(
    metric_names: Sequence[str],
    metrics_cfg: MetricsConfig,
    texts: Sequence[str],
    examples: Sequence[Example],
) -> tuple[list[str], list[dict[str, float | None]]]:
    """Score each text against its example with every named metric, one metric loaded at a time.

    Args:
        metric_names: Registered metric names, scored in this order.
        metrics_cfg: The source runs' metric settings.
        texts: The texts to score.
        examples: Each text's article, reference and evidence, in the same order.

    Returns:
        The metric keys in order, and one dict of key -> score per text.
    """
    keys: list[str] = []
    rows: list[dict[str, float | None]] = [{} for _ in texts]
    for name in metric_names:
        keys.extend(METRICS.get(name).KEYS)
        logger.info("scoring %d texts with %s", len(texts), name)
        metric = METRICS.build(name, metrics_cfg)
        values = metric.score(
            list(texts),
            [e.reference for e in examples],
            [e.evidence for e in examples],
            [e.gold for e in examples],
        )
        for row, scored in zip(rows, values, strict=True):
            row.update(scored)
        del metric
        _release_gpu_memory()
    return keys, rows


def article_interval(
    values: Sequence[tuple[str, float | None]], bootstrap: PairedBootstrap
) -> dict[str, Any]:
    """The mean per-article difference and its D-115 interval.

    Args:
        values: (article ID, difference) pairs; an article's values are averaged first, and a
            missing difference is left out.
        bootstrap: The paired bootstrap.

    Returns:
        ``estimate``, ``low``, ``high`` and the number of ``articles``.
    """
    per_article: dict[str, list[float]] = defaultdict(list)
    for example_id, value in values:
        if value is not None:
            per_article[example_id].append(value)
    articles = sorted(per_article)
    interval = bootstrap.mean(np.array([np.mean(per_article[a]) for a in articles]))
    return dataclasses.asdict(interval) | {"articles": len(articles)}
