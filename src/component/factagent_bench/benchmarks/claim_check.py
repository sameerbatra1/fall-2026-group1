"""The claim-by-claim check (D-211): fewer claims, or fewer wrong claims?

T6's 10-pass edit raised every checker's score by making the model name a topic in shorter
sentences (D-210). This tool reads a finished labelling run, in which two Claude labelers split each
summary into claims and marked each supported or not by the article (``metrics.judge_check``, on
the ground-truth branch, D-172), and compares each system with a baseline, paired by article:

    python3 src/score_claim_check.py --config src/configs/analysis/claim_check_t6_xsum.yaml \
        --set run.owner=sameer

Nothing is labelled or scored here. Per system and labeler, ``summary.json`` reports:

- ``means``: claims per summary, unsupported claims per summary, the share of a summary's claims
  unsupported (averaged over summaries), the same share pooled over all claims, and the share of
  summaries with every claim supported (D-172's faithful label);
- ``comparisons``: per ``<system>_minus_<baseline>``, the mean per-article difference in claims,
  unsupported claims, unsupported share and faithful label, with its D-115 interval;
- ``readings``: D-211's reading of each comparison: ``says_less`` (fewer claims, unsupported share
  not lower), ``more_accurate`` (unsupported share lower, claims not fewer), ``both``, or
  ``neither``;
- ``counts``: per system, the summaries labelled and unlabelled per labeler, and the openings the
  labelling run removed.

``metrics.csv`` has one row per (system, article) with each labeler's counts.
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from ..analysis.bootstrap import AnalysisError, PairedBootstrap
from ..config import ClaimCheckConfig, ConfigError, ExperimentConfig, load_config
from ..logging_utils import configure_logging, get_logger
from ..run import RunDirectory
from .rescoring import article_interval

__all__ = ["MEASURES", "ClaimCheck", "main", "reading"]

logger = get_logger(__name__)

#: The per-summary measures compared, in report order.
MEASURES = ("claims", "unsupported_claims", "unsupported_share", "faithful")


def reading(comparison: Mapping[str, Mapping[str, Any]]) -> str:
    """D-211's reading of one comparison against the baseline.

    Args:
        comparison: Per measure, the interval (``low``, ``high``) of system minus baseline.

    Returns:
        ``says_less``, ``more_accurate``, ``both`` or ``neither``.
    """
    fewer = comparison["claims"]["high"] < 0
    lower = comparison["unsupported_share"]["high"] < 0
    if fewer and lower:
        return "both"
    if lower:
        return "more_accurate"
    if fewer:
        return "says_less"
    return "neither"


class ClaimCheck:
    """Compare the systems of a finished labelling run, as the ``claim_check`` section names.

    Args:
        cfg: A config with a ``claim_check`` section; its ``run`` and ``logging`` are used.
        repo_root: Repository root; a relative ``check_dir`` and ``results/`` resolve against it.
    """

    def __init__(self, cfg: ExperimentConfig, repo_root: Path) -> None:
        if cfg.claim_check is None:
            raise ConfigError("the config has no claim_check section")
        self._cfg = cfg
        self._check: ClaimCheckConfig = cfg.claim_check
        self._repo_root = repo_root

    def run(self) -> Path:
        """Read the labelling run, compare every system with the baseline, write the run directory.

        Returns:
            The run directory.

        Raises:
            AnalysisError: If the labelling run did not succeed, is dirty, lacks a configured
                labeler, or does not hold a configured system's run.
        """
        check_dir = Path(self._check.check_dir).expanduser()
        if not check_dir.is_absolute():
            check_dir = self._repo_root / check_dir
        summary = json.loads((check_dir / "summary.json").read_text(encoding="utf-8"))
        manifest = json.loads((check_dir / "manifest.json").read_text(encoding="utf-8"))
        if summary.get("status") != "success":
            raise AnalysisError(f"{check_dir.name} did not finish with status success")
        if manifest.get("git", {}).get("dirty") is not False:
            raise AnalysisError(f"{check_dir.name} is not from a clean tree")
        raw = (check_dir / "metrics.csv").read_bytes()
        rows = list(csv.DictReader(raw.decode("utf-8").splitlines()))
        values, counts, outputs = self._read(rows)

        bootstrap = PairedBootstrap(self._check.bootstrap)
        names = [s.name for s in self._check.systems]
        means = {
            name: {key: _means(values[name][key]) for key in self._check.labelers} for name in names
        }
        comparisons: dict[str, Any] = {}
        readings: dict[str, Any] = {}
        base = values[self._check.baseline]
        for name in names:
            if name == self._check.baseline:
                continue
            label = f"{name}_minus_{self._check.baseline}"
            comparisons[label] = {}
            readings[label] = {}
            for key in self._check.labelers:
                block = {
                    measure: article_interval(
                        [
                            (a, _diff(values[name][key][a], base[key].get(a), measure))
                            for a in sorted(values[name][key])
                        ],
                        bootstrap,
                    )
                    for measure in MEASURES
                }
                comparisons[label][key] = block
                readings[label][key] = reading(block)

        cfg = dataclasses.replace(self._cfg, data=None, topology=None)
        extra = {
            "claim_check_run": check_dir.name,
            "claim_check_metrics_sha256": hashlib.sha256(raw).hexdigest(),
            "claim_check_git": manifest.get("git", {}),
        }
        with RunDirectory(cfg, self._repo_root, manifest_extra=extra) as run:
            for name in names:
                for article in outputs[name]:
                    row: dict[str, Any] = {"system": name, "example_id": article}
                    for key in self._check.labelers:
                        item = values[name][key].get(article)
                        for measure in MEASURES:
                            row[f"{measure}_{key}"] = None if item is None else item[measure]
                    run.metrics.write(row)
            run.add_summary(
                means=means,
                comparisons=comparisons,
                readings=readings,
                counts=counts,
                primary_labeler=self._check.labelers[0],
            )
        return run.path

    def _read(
        self, rows: list[dict[str, str]]
    ) -> tuple[
        dict[str, dict[str, dict[str, dict[str, Any]]]], dict[str, Any], dict[str, list[str]]
    ]:
        """Per system, labeler and article, the summary's counts; per system, the counts; and per
        system, every article it has an output for, labelled or not.

        Raises:
            AnalysisError: If a labeler's columns are missing, or a system's run is not in the
                labelling run or carries another system name.
        """
        if rows:
            missing = [key for key in self._check.labelers if f"n_claims_{key}" not in rows[0]]
            if missing:
                raise AnalysisError(f"the labelling run has no claim counts for {missing}")
        values: dict[str, dict[str, dict[str, dict[str, Any]]]] = {}
        counts: dict[str, Any] = {}
        outputs: dict[str, list[str]] = {}
        for system in self._check.systems:
            mine = [r for r in rows if r["source_run_id"] == system.run]
            if not mine:
                raise AnalysisError(f"the labelling run holds no outputs of {system.run}")
            names = {r["system"] for r in mine}
            if names != {system.system}:
                raise AnalysisError(f"{system.run} is {sorted(names)} there, not {system.system}")
            values[system.name] = {}
            outputs[system.name] = sorted(r["example_id"] for r in mine)
            counts[system.name] = {
                "outputs": len(mine),
                "openings_removed": sum(bool(r["opening_removed"]) for r in mine),
            }
            for key in self._check.labelers:
                per_article: dict[str, dict[str, Any]] = {}
                for r in mine:
                    if r[f"label_{key}"] in ("", None):
                        continue
                    n, u = int(r[f"n_claims_{key}"]), int(r[f"n_unsupported_{key}"])
                    per_article[r["example_id"]] = {
                        "claims": n,
                        "unsupported_claims": u,
                        "unsupported_share": u / n if n else None,
                        "faithful": float(r[f"label_{key}"]),
                    }
                values[system.name][key] = per_article
                counts[system.name][f"labelled_{key}"] = len(per_article)
                counts[system.name][f"unlabelled_{key}"] = len(mine) - len(per_article)
        return values, counts, outputs


def _means(per_article: Mapping[str, Mapping[str, Any]]) -> dict[str, float | None]:
    """A system's means over its labelled summaries, for one labeler."""
    items = list(per_article.values())
    if not items:
        return {measure: None for measure in (*MEASURES, "pooled_unsupported_share")}
    shares = [i["unsupported_share"] for i in items if i["unsupported_share"] is not None]
    claims = sum(i["claims"] for i in items)
    return {
        "claims": sum(i["claims"] for i in items) / len(items),
        "unsupported_claims": sum(i["unsupported_claims"] for i in items) / len(items),
        "unsupported_share": sum(shares) / len(shares) if shares else None,
        "faithful": sum(i["faithful"] for i in items) / len(items),
        "pooled_unsupported_share": (
            sum(i["unsupported_claims"] for i in items) / claims if claims else None
        ),
    }


def _diff(item: Mapping[str, Any], base: Mapping[str, Any] | None, measure: str) -> float | None:
    """One article's difference in ``measure``, or None if either side lacks it."""
    if base is None or item[measure] is None or base[measure] is None:
        return None
    return float(item[measure] - base[measure])


def main(argv: list[str] | None, repo_root: Path) -> int:
    """Command-line wrapper: compare the systems of the labelling run the config names.

    Args:
        argv: Arguments, excluding the program name.
        repo_root: Repository root.

    Returns:
        0 on success, 1 on failure.
    """
    parser = argparse.ArgumentParser(description="Compare a labelling run's claims (D-211).")
    parser.add_argument("--config", required=True, help="a config with a claim_check section")
    parser.add_argument("--set", dest="overrides", action="append", help="key.path=value")
    args = parser.parse_args(argv)
    try:
        cfg = load_config(repo_root / args.config, args.overrides)
        configure_logging(cfg.logging)
        path = ClaimCheck(cfg, repo_root).run()
    except (AnalysisError, ConfigError, OSError) as exc:
        logger.error("the claim check comparison did not complete: %s", exc)
        return 1
    logger.info("claim check comparison written to %s", path)
    return 0
