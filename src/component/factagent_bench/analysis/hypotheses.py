"""The pooled tests of H1 to H5a and the per-cell table marks (D-234, D-244).

Reads the finished runs that the cost analyses list (one or more configs per dataset) and reports:

- ``hypotheses``: one pooled statistic per hypothesis with its bootstrap interval, its two-sided
  p-value and Holm's correction over the five (D-234):

  - **H1**, mean over cells of the slope of the gain on the level's rank (T0 = 0 ... T4 = 4);
  - **H2**, a Wald test that the backbones' mean orchestration gains are equal;
  - **H3**, mean of a heterogeneous topology's gain minus the mean gain of its homogeneous
    counterpart over the backbones, per dataset and pair;
  - **H4**, Spearman correlation over cells between log tokens per item relative to the baseline
    and the gain;
  - **H5a**, mean over cells of the trained topology's gain minus the mean orchestration gain;

- ``levels``: H1's mean gain at each level, with intervals, to show a plateau or reversal;
- ``backbones``: H2's mean orchestration gain per backbone;
- ``cells``: how many table cells Benjamini-Hochberg marks at ``fdr_q``.

A cell is one dataset, topology and backbone (and, for the trained topology, one config). Each
bootstrap resample draws one set of items per dataset, from one generator in ``datasets`` order,
and every cell of that dataset uses it, so all comparisons stay paired (D-115). It generates
nothing. ``metrics.csv`` has one row per table cell with its gain, interval, p-value and
Benjamini-Hochberg result.

Usage::

    python src/run_hypothesis_tests.py --config src/configs/analysis/hypotheses.yaml \\
        --set run.owner=<name>
"""

from __future__ import annotations

import argparse
import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np

from ..config import (
    AnalysisConfig,
    ConfigError,
    ExperimentConfig,
    HypothesisConfig,
    HypothesisDatasetConfig,
    load_config,
    load_group,
)
from ..logging_utils import configure_logging, get_logger
from ..run import RunDirectory
from .bootstrap import AnalysisError
from .sources import SourceRun, read_source_run

__all__ = [
    "Cell",
    "Estimate",
    "HypothesisTests",
    "benjamini_hochberg",
    "bootstrap_p",
    "chi2_sf",
    "holm",
    "main",
    "spearman_rows",
]

logger = get_logger(__name__)


class Cell(NamedTuple):
    """One table cell: a topology's gain over the baseline on one dataset and backbone.

    ``config`` names the analysis config the runs came from for the trained topology, whose runs
    differ by config (one per T5 adapter); it is empty for every other topology.
    """

    dataset: str
    topology: str
    backbone: str
    config: str = ""


@dataclass(frozen=True)
class Estimate:
    """A statistic on all items and on every bootstrap resample."""

    point: float
    draws: np.ndarray

    def __add__(self, other: Estimate) -> Estimate:
        return Estimate(self.point + other.point, self.draws + other.draws)

    def __sub__(self, other: Estimate) -> Estimate:
        return Estimate(self.point - other.point, self.draws - other.draws)


def mean_of(estimates: Sequence[Estimate]) -> Estimate:
    """The mean of several estimates, resample by resample.

    Args:
        estimates: Estimates over the same resamples.

    Returns:
        Their mean.

    Raises:
        AnalysisError: If there are none.
    """
    if not estimates:
        raise AnalysisError("nothing to average")
    return Estimate(
        float(np.mean([e.point for e in estimates])),
        np.mean([e.draws for e in estimates], axis=0),
    )


def bootstrap_p(draws: np.ndarray) -> float:
    """Two-sided bootstrap p-value of a statistic against 0 (D-234).

    Args:
        draws: The statistic on every resample; resamples where it is undefined (NaN) are left out.

    Returns:
        Twice the smaller of the shares at or below 0 and at or above 0, at most 1. In [0, 1];
        its resolution is one over the number of resamples.

    Raises:
        AnalysisError: If no resample has a value.
    """
    values = draws[~np.isnan(draws)]
    if values.size == 0:
        raise AnalysisError("the statistic is undefined on every resample")
    return float(min(1.0, 2.0 * min(np.mean(values <= 0.0), np.mean(values >= 0.0))))


def chi2_sf(x: float, df: int) -> float:
    """Upper tail of the chi-square distribution with an integer number of degrees of freedom.

    Args:
        x: The statistic, >= 0.
        df: Degrees of freedom, >= 1.

    Returns:
        P(X >= x), in [0, 1].

    Raises:
        AnalysisError: If ``df`` < 1 or ``x`` < 0.
    """
    if df < 1 or x < 0:
        raise AnalysisError(f"chi-square needs df >= 1 and x >= 0, got df={df}, x={x}")
    half = x / 2.0
    if df % 2 == 0:
        term, total = 1.0, 1.0
        for i in range(1, df // 2):
            term *= half / i
            total += term
        return float(min(1.0, math.exp(-half) * total))
    total = math.erfc(math.sqrt(half))
    term = math.sqrt(half) * math.exp(-half) * 2.0 / math.sqrt(math.pi)
    for i in range(1, (df + 1) // 2):
        total += term
        term *= half / (i + 0.5)
    return float(min(1.0, total))


def holm(p_values: Mapping[str, float], alpha: float) -> dict[str, dict[str, Any]]:
    """Holm's step-down correction (Holm 1979).

    Args:
        p_values: Name -> raw p-value.
        alpha: Family-wise error rate, in (0, 1).

    Returns:
        Name -> ``{"p_adjusted", "reject"}``; adjusted p-values in [0, 1].
    """
    order = sorted(p_values, key=lambda k: p_values[k])
    m, running, result = len(order), 0.0, {}
    for i, name in enumerate(order):
        running = max(running, min(1.0, (m - i) * p_values[name]))
        result[name] = {"p_adjusted": running, "reject": running <= alpha}
    return result


def benjamini_hochberg(p_values: Sequence[float], q: float) -> list[dict[str, Any]]:
    """Benjamini-Hochberg's step-up correction (Benjamini and Hochberg 1995).

    Args:
        p_values: Raw p-values.
        q: False-discovery rate, in (0, 1).

    Returns:
        One ``{"q_value", "significant"}`` per p-value, in input order; q-values in [0, 1].
    """
    m = len(p_values)
    order = sorted(range(m), key=lambda i: p_values[i], reverse=True)
    result: list[dict[str, Any]] = [{} for _ in range(m)]
    running = 1.0
    for rank_from_top, i in enumerate(order):
        rank = m - rank_from_top
        running = min(running, p_values[i] * m / rank)
        result[i] = {"q_value": running, "significant": running <= q}
    return result


def spearman_rows(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Spearman correlation of ``x`` with ``y`` along the last axis, row by row.

    Ranks are by order of value; ties, which continuous scores almost never have, are broken by
    position rather than averaged.

    Args:
        x: Values, one row per resample.
        y: Values of the same shape.

    Returns:
        One correlation per row, in [-1, 1].
    """
    rx = np.argsort(np.argsort(x, axis=-1), axis=-1).astype(float)
    ry = np.argsort(np.argsort(y, axis=-1), axis=-1).astype(float)
    rx -= rx.mean(axis=-1, keepdims=True)
    ry -= ry.mean(axis=-1, keepdims=True)
    return (rx * ry).sum(axis=-1) / np.sqrt((rx**2).sum(axis=-1) * (ry**2).sum(axis=-1))


@dataclass(frozen=True)
class _Group:
    """One topology and backbone (and config) on one dataset: per-item values, items in order."""

    score: dict[int, np.ndarray]
    flag: dict[int, np.ndarray]
    tokens: np.ndarray


class HypothesisTests:
    """Reads the configured datasets' runs and writes the hypothesis tests.

    Args:
        cfg: A config with a ``hypotheses`` section; its ``run`` and ``logging`` sections are used.
        repo_root: Repository root; the analysis configs and ``results/`` resolve against it.
    """

    def __init__(self, cfg: ExperimentConfig, repo_root: Path) -> None:
        if cfg.hypotheses is None:
            raise ConfigError("the config has no hypotheses section")
        self._cfg = cfg
        self._hyp: HypothesisConfig = cfg.hypotheses
        self._repo_root = repo_root
        self._results = repo_root / cfg.run.output_root
        boot = cfg.hypotheses.bootstrap
        tail = (1.0 - boot.ci_level) / 2.0 * 100.0
        self._percentiles = (tail, 100.0 - tail)

    def run(self) -> Path:
        """Read every dataset's runs, test the hypotheses and write the run directory.

        Returns:
            The run directory.

        Raises:
            AnalysisError: If a run cannot be read or a dataset lacks a cell the tests need.
            ConfigError: If a dataset's configs disagree.
        """
        rng = np.random.default_rng(self._hyp.bootstrap.seed)
        cells: dict[Cell, Estimate] = {}
        costs: dict[Cell, Estimate] = {}
        kept: dict[Cell, int] = {}
        sources: list[dict[str, str]] = []
        for dataset in self._hyp.datasets:
            groups, items, read = self._read_dataset(dataset)
            sources += read
            indices = rng.integers(
                0, len(items), size=(self._hyp.bootstrap.n_resamples, len(items))
            )
            self._dataset_cells(dataset.name, groups, indices, cells, costs, kept)
        self._check_cells(cells)
        rows = self._cell_rows(cells, kept)
        summary = self._summarize(cells, costs, rows)
        with RunDirectory(
            self._cfg, self._repo_root, manifest_extra={"source_runs": sources}
        ) as run:
            for row in rows:
                run.metrics.write(row)
            run.add_summary(**summary)
        return run.path

    def _read_dataset(
        self, dataset: HypothesisDatasetConfig
    ) -> tuple[dict[Cell, _Group], list[str], list[dict[str, str]]]:
        """One dataset's groups, its items in order, and a record of every run read."""
        analyses = [
            load_group(self._repo_root / c, "analysis", AnalysisConfig) for c in dataset.configs
        ]
        self._check_analyses(dataset, analyses)
        flag_key = analyses[0].pair_exclude
        keys = [self._hyp.metric, self._hyp.tokens_key, *([flag_key] if flag_key else [])]
        runs: dict[str, str] = {}
        listed: dict[str, int] = defaultdict(int)
        for config, analysis in zip(dataset.configs, analyses, strict=True):
            for run_id in analysis.runs:
                runs.setdefault(run_id, config)
                listed[run_id] += 1
        by_group: dict[Cell, list[SourceRun]] = defaultdict(list)
        read: list[dict[str, str]] = []
        for run_id, config in runs.items():
            source = read_source_run(self._results / run_id, keys, require_trace=False)
            if source.task != analyses[0].task:
                raise AnalysisError(f"{run_id}: task {source.task!r}, not {analyses[0].task!r}")
            trained = source.topology == self._hyp.trained_topology
            if not trained and listed[run_id] != len(analyses):
                raise ConfigError(f"{dataset.name}: {run_id} is not in every config")
            cell = Cell(dataset.name, source.topology, source.backbone, config if trained else "")
            by_group[cell].append(source)
            read.append({"run_id": run_id, "metrics_sha256": source.metrics_sha256})
        baseline = [s for c, ss in by_group.items() if c.topology == self._hyp.baseline for s in ss]
        if not baseline:
            raise AnalysisError(f"{dataset.name}: no {self._hyp.baseline} runs")
        items = sorted(baseline[0].scores)
        groups = {c: self._group(c, ss, items, flag_key) for c, ss in by_group.items()}
        return groups, items, read

    def _check_analyses(
        self, dataset: HypothesisDatasetConfig, analyses: Sequence[AnalysisConfig]
    ) -> None:
        """Refuse configs of one dataset that disagree on the task, baseline or pairing."""
        first = analyses[0]
        for analysis in analyses[1:]:
            if (analysis.task, analysis.pair_exclude) != (first.task, first.pair_exclude):
                raise ConfigError(f"{dataset.name}: its configs differ in task or pair_exclude")
        for analysis in analyses:
            if analysis.baseline != self._hyp.baseline:
                raise ConfigError(
                    f"{dataset.name}: a config's baseline is not {self._hyp.baseline}"
                )

    def _group(
        self, cell: Cell, sources: Sequence[SourceRun], items: Sequence[str], flag_key: str
    ) -> _Group:
        """Per-seed scores and flags and per-item mean tokens of one cell's runs."""
        seeds = [s.seed for s in sources]
        if len(set(seeds)) != len(seeds):
            raise AnalysisError(f"{cell}: two runs with one seed")
        score, flag, tokens = {}, {}, []
        for source in sources:
            if set(source.scores) != set(items):
                raise AnalysisError(f"{source.run_id}: answers other items than the baseline")
            rows = [source.scores[q] for q in items]
            score[source.seed] = np.array([r[self._hyp.metric] for r in rows], dtype=float)
            flag[source.seed] = np.array(
                [bool(r[flag_key]) if flag_key else False for r in rows], dtype=bool
            )
            tokens.append([r[self._hyp.tokens_key] for r in rows])
        return _Group(score=score, flag=flag, tokens=np.mean(tokens, axis=0))

    def _dataset_cells(
        self,
        dataset: str,
        groups: Mapping[Cell, _Group],
        indices: np.ndarray,
        cells: dict[Cell, Estimate],
        costs: dict[Cell, Estimate],
        kept: dict[Cell, int],
    ) -> None:
        """Every cell's gain and token ratio over the baseline of its backbone, on one dataset."""
        for cell, group in sorted(groups.items()):
            if cell.topology == self._hyp.baseline:
                continue
            base = groups.get(Cell(dataset, self._hyp.baseline, cell.backbone))
            if base is None:
                raise AnalysisError(f"{cell}: no {self._hyp.baseline} runs on {cell.backbone}")
            diffs = _item_diffs(group, base)
            cells[cell] = _mean_estimate(diffs, indices)
            kept[cell] = int(np.sum(~np.isnan(diffs)))
            costs[cell] = _log_ratio(group.tokens, base.tokens, indices)

    def _check_cells(self, cells: Mapping[Cell, Estimate]) -> None:
        """Refuse a dataset that lacks a level or the trained topology on a backbone, or whose
        heterogeneous topology does not have exactly one backbone."""
        for dataset in self._hyp.datasets:
            backbones = self._backbones(cells, dataset.name)
            for topology in (*self._hyp.orchestrated, self._hyp.trained_topology):
                for backbone in backbones:
                    if not _gains(cells, dataset.name, topology, backbone):
                        raise AnalysisError(f"{dataset.name}: no {topology} on {backbone}")
            for pair in self._hyp.pairs:
                found = [
                    c
                    for c in cells
                    if (c.dataset, c.topology) == (dataset.name, pair.heterogeneous)
                ]
                if len(found) != 1:
                    raise AnalysisError(
                        f"{dataset.name}: expected one backbone of {pair.heterogeneous}, "
                        f"found {len(found)}"
                    )

    def _backbones(self, cells: Mapping[Cell, Estimate], dataset: str) -> list[str]:
        """The backbones the first orchestrated level ran on, for one dataset."""
        first = self._hyp.orchestrated[0]
        return sorted({c.backbone for c in cells if (c.dataset, c.topology) == (dataset, first)})

    def _gain(
        self, cells: Mapping[Cell, Estimate], dataset: str, topology: str, backbone: str
    ) -> Estimate:
        """A topology's gain on one dataset and backbone, averaged over its configs."""
        return mean_of(_gains(cells, dataset, topology, backbone))

    def _summarize(
        self,
        cells: Mapping[Cell, Estimate],
        costs: Mapping[Cell, Estimate],
        rows: Sequence[Mapping[str, Any]],
    ) -> dict[str, Any]:
        """The five pooled tests with Holm's correction, the level and backbone profiles, and
        the Benjamini-Hochberg count."""
        h1, levels = self._h1(cells)
        h2, backbones = self._h2(cells)
        tests = {"H1": h1, "H2": h2, "H3": self._h3(cells), "H4": self._h4(cells, costs)}
        tests["H5a"] = self._h5a(cells)
        corrected = holm({k: v["p"] for k, v in tests.items()}, self._hyp.holm_alpha)
        return {
            "hypotheses": {k: v | corrected[k] for k, v in tests.items()},
            "levels": levels,
            "backbones": backbones,
            "cells": {
                "n": len(rows),
                "significant_bh": sum(r["significant_bh"] for r in rows),
                "fdr_q": self._hyp.fdr_q,
            },
            "holm_alpha": self._hyp.holm_alpha,
            "p_resolution": 1.0 / self._hyp.bootstrap.n_resamples,
        }

    def _cells_by_backbone(self, cells: Mapping[Cell, Estimate]) -> list[tuple[str, str]]:
        """Every (dataset, backbone) the orchestrated levels ran on, in config order."""
        return [(d.name, b) for d in self._hyp.datasets for b in self._backbones(cells, d.name)]

    def _h1(self, cells: Mapping[Cell, Estimate]) -> tuple[dict[str, Any], dict[str, Any]]:
        """Mean over (dataset, backbone) of the least-squares slope of gain on level rank."""
        ranks = np.arange(len(self._hyp.levels), dtype=float)
        weights = (ranks - ranks.mean()) / np.sum((ranks - ranks.mean()) ** 2)
        slopes, by_level = [], defaultdict(list)
        for dataset, backbone in self._cells_by_backbone(cells):
            gains = [self._gain(cells, dataset, t, backbone) for t in self._hyp.orchestrated]
            slope = Estimate(0.0, np.zeros_like(gains[0].draws))
            for weight, gain in zip(weights[1:], gains, strict=True):
                slope = slope + Estimate(weight * gain.point, weight * gain.draws)
            slopes.append(slope)
            for topology, gain in zip(self._hyp.orchestrated, gains, strict=True):
                by_level[topology].append(gain)
        h1 = self._test(mean_of(slopes), n_cells=len(slopes), statistic="mean slope per level")
        levels = {t: self._interval(mean_of(g)) for t, g in by_level.items()}
        return h1, levels

    def _orchestration_gain(
        self, cells: Mapping[Cell, Estimate], dataset: str, backbone: str
    ) -> Estimate:
        """The mean gain of the orchestrated levels on one dataset and backbone."""
        return mean_of([self._gain(cells, dataset, t, backbone) for t in self._hyp.orchestrated])

    def _h2(self, cells: Mapping[Cell, Estimate]) -> tuple[dict[str, Any], dict[str, Any]]:
        """Wald test that every backbone's mean orchestration gain over the datasets is equal."""
        per_backbone: dict[str, list[Estimate]] = defaultdict(list)
        for dataset, backbone in self._cells_by_backbone(cells):
            per_backbone[backbone].append(self._orchestration_gain(cells, dataset, backbone))
        names = sorted(per_backbone)
        if len(names) < 2:
            raise AnalysisError("H2 needs at least two backbones")
        means = [mean_of(per_backbone[b]) for b in names]
        point = np.array([m.point for m in means])
        draws = np.stack([m.draws for m in means], axis=1)
        contrast = np.eye(len(names))[:-1] - np.eye(len(names))[1:]
        delta, delta_draws = contrast @ point, draws @ contrast.T
        covariance = np.atleast_2d(np.cov(delta_draws, rowvar=False))
        try:
            wald = float(delta @ np.linalg.solve(covariance, delta))
        except np.linalg.LinAlgError as exc:
            raise AnalysisError("H2: the backbone differences do not vary over resamples") from exc
        df = len(names) - 1
        h2 = {
            "statistic": "Wald chi-square, backbone means equal",
            "estimate": wald,
            "df": df,
            "p": chi2_sf(wald, df),
            "n_cells": len(self._cells_by_backbone(cells)),
        }
        return h2, {b: self._interval(m) for b, m in zip(names, means, strict=True)}

    def _h3(self, cells: Mapping[Cell, Estimate]) -> dict[str, Any]:
        """Mean over datasets and pairs of heterogeneous gain minus mean homogeneous gain."""
        differences, parts = [], {}
        for dataset in self._hyp.datasets:
            backbones = self._backbones(cells, dataset.name)
            for pair in self._hyp.pairs:
                (hetero,) = [
                    e
                    for c, e in cells.items()
                    if (c.dataset, c.topology) == (dataset.name, pair.heterogeneous)
                ]
                homo = mean_of(
                    [self._gain(cells, dataset.name, pair.homogeneous, b) for b in backbones]
                )
                differences.append(hetero - homo)
                parts[f"{dataset.name}/{pair.heterogeneous}"] = self._interval(hetero - homo)
        test = self._test(mean_of(differences), n_cells=len(differences))
        return test | {"statistic": "heterogeneous minus mean homogeneous gain", "parts": parts}

    def _h4(self, cells: Mapping[Cell, Estimate], costs: Mapping[Cell, Estimate]) -> dict[str, Any]:
        """Spearman correlation over cells between log token ratio and gain."""
        chosen = [c for c in sorted(cells) if c.topology in self._hyp.orchestrated]
        x_point = np.array([costs[c].point for c in chosen])
        y_point = np.array([cells[c].point for c in chosen])
        x_draws = np.stack([costs[c].draws for c in chosen], axis=1)
        y_draws = np.stack([cells[c].draws for c in chosen], axis=1)
        point = float(spearman_rows(x_point, y_point))
        estimate = Estimate(point, spearman_rows(x_draws, y_draws))
        test = self._test(estimate, n_cells=len(chosen))
        return test | {"statistic": "Spearman, log tokens x baseline against gain"}

    def _h5a(self, cells: Mapping[Cell, Estimate]) -> dict[str, Any]:
        """Mean over (dataset, backbone) of trained gain minus mean orchestration gain."""
        differences = [
            self._gain(cells, d, self._hyp.trained_topology, b)
            - self._orchestration_gain(cells, d, b)
            for d, b in self._cells_by_backbone(cells)
        ]
        test = self._test(mean_of(differences), n_cells=len(differences))
        return test | {"statistic": "trained gain minus mean orchestration gain"}

    def _test(self, estimate: Estimate, n_cells: int, statistic: str = "") -> dict[str, Any]:
        """A pooled statistic's interval and bootstrap p-value."""
        return {
            "statistic": statistic,
            **self._interval(estimate),
            "p": bootstrap_p(estimate.draws),
            "n_cells": n_cells,
        }

    def _interval(self, estimate: Estimate) -> dict[str, float]:
        """The estimate with its percentile interval over the resamples."""
        draws = estimate.draws[~np.isnan(estimate.draws)]
        low, high = np.percentile(draws, self._percentiles)
        return {"estimate": estimate.point, "low": float(low), "high": float(high)}

    def _cell_rows(
        self, cells: Mapping[Cell, Estimate], kept: Mapping[Cell, int]
    ) -> list[dict[str, Any]]:
        """One row per table cell, with Benjamini-Hochberg over all of them."""
        order = sorted(cells)
        p_values = [bootstrap_p(cells[c].draws) for c in order]
        marks = benjamini_hochberg(p_values, self._hyp.fdr_q)
        rows = []
        for cell, p, mark in zip(order, p_values, marks, strict=True):
            rows.append(
                {
                    **cell._asdict(),
                    "n_items": kept[cell],
                    **{k: v for k, v in self._interval(cells[cell]).items()},
                    "p": p,
                    "q_bh": mark["q_value"],
                    "significant_bh": mark["significant"],
                }
            )
        return rows


def _gains(
    cells: Mapping[Cell, Estimate], dataset: str, topology: str, backbone: str
) -> list[Estimate]:
    """A topology's gains on one dataset and backbone, one per config."""
    return [
        e
        for c, e in sorted(cells.items())
        if (c.dataset, c.topology, c.backbone) == (dataset, topology, backbone)
    ]


def _item_diffs(group: _Group, base: _Group) -> np.ndarray:
    """Per-item gain over the baseline, seeds averaged within an item (D-115).

    Without flags: an item's mean over seeds minus the baseline's. With flags (D-162): seeds are
    matched by number, an item averages its pairs where neither output is flagged, and an item
    with no such pair is NaN.
    """
    if not any(f.any() for f in (*group.flag.values(), *base.flag.values())):
        return np.mean(list(group.score.values()), axis=0) - np.mean(
            list(base.score.values()), axis=0
        )
    seeds = sorted(set(group.score) & set(base.score))
    if not seeds:
        raise AnalysisError("no seed is shared with the baseline")
    diffs = np.stack([group.score[s] - base.score[s] for s in seeds])
    keep = np.stack([~group.flag[s] & ~base.flag[s] for s in seeds])
    counts = keep.sum(axis=0)
    total = np.where(keep, diffs, 0.0).sum(axis=0)
    return np.where(counts > 0, total / np.maximum(counts, 1), np.nan)


def _mean_estimate(diffs: np.ndarray, indices: np.ndarray) -> Estimate:
    """Mean over the kept (non-NaN) items, on all items and on every resample of the items."""
    present = ~np.isnan(diffs)
    if not present.any():
        raise AnalysisError("no item is left once flagged pairs are excluded")
    values = np.where(present, diffs, 0.0)
    counts = present[indices].sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        draws = np.where(counts > 0, values[indices].sum(axis=1) / counts, np.nan)
    return Estimate(float(values.sum() / present.sum()), draws)


def _log_ratio(tokens: np.ndarray, base: np.ndarray, indices: np.ndarray) -> Estimate:
    """Log of mean tokens per item over the baseline's, on all items and every resample."""
    point = math.log(float(tokens.mean()) / float(base.mean()))
    draws = np.log(tokens[indices].mean(axis=1) / base[indices].mean(axis=1))
    return Estimate(point, draws)


def main(argv: list[str] | None, repo_root: Path) -> int:
    """Command-line wrapper: run the hypothesis tests the config describes.

    Args:
        argv: Arguments, excluding the program name.
        repo_root: Repository root.

    Returns:
        0 on success, 1 on failure.
    """
    parser = argparse.ArgumentParser(description="Test H1 to H5a on finished runs (D-244).")
    parser.add_argument(
        "--config", required=True, type=Path, help="a config with a hypotheses section"
    )
    parser.add_argument("--set", dest="overrides", action="append", help="key.path=value")
    args = parser.parse_args(argv)
    try:
        cfg = load_config(repo_root / args.config, args.overrides or [])
        configure_logging(cfg.logging)
        path = HypothesisTests(cfg, repo_root).run()
    except (AnalysisError, ConfigError) as exc:
        logger.error("the hypothesis tests did not complete: %s", exc)
        return 1
    logger.info("hypothesis tests written to %s", path)
    return 0
