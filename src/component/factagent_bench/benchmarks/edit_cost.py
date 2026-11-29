"""What each T6 edit and each T5 fine-tune cost, with the credential wait left out (D-205).

A T6 run holds its instance for its whole wall clock, and part of that wall clock is spent waiting
for new AWS credentials (D-201), which depends on the account's key rotation, not on the method.
Each run records that wait apart from its cost (D-202). This tool reads the recorded fields and
charges each edit its editor dollars plus the instance hours it worked, and each fine-tune its
training GPU-hours, at one hourly rate. Nothing is generated or scored.

    python3 src/score_edit_cost.py --config src/configs/analysis/edit_cost_t6_xsum.yaml \
        --set run.owner=sameer

Writes one ``results/<run_id>/``: a row per edit and per fine-tune in ``metrics.csv``, and in
``summary.json`` the same rows under ``edits`` and ``fine_tunes`` (each with the total as recorded
beside it, for an edit) and the ``range`` of totals of each kind.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from ..analysis.bootstrap import AnalysisError
from ..config import ConfigError, CostRunConfig, ExperimentConfig, load_config
from ..logging_utils import configure_logging, get_logger
from ..run import RunDirectory

__all__ = ["EditCost", "main"]

logger = get_logger(__name__)

#: Seconds per hour.
_HOUR_S = 3600.0


class EditCost:
    """Price each T6 edit and each T5 fine-tune from what their runs recorded.

    Args:
        cfg: A config with an ``edit_cost`` section; its ``run`` and ``logging`` sections are used.
        repo_root: Repository root; ``results/`` resolves against it.
    """

    def __init__(self, cfg: ExperimentConfig, repo_root: Path) -> None:
        if cfg.edit_cost is None:
            raise ConfigError("the config has no edit_cost section")
        self._cfg = cfg
        self._cost = cfg.edit_cost
        self._repo_root = repo_root

    def run(self) -> Path:
        """Read every source run, price it, and write the run directory.

        Returns:
            The run directory.

        Raises:
            AnalysisError: If a source run did not succeed, is dirty, or lacks a cost field.
            ConfigError: If an edit was priced at another hourly rate than the config's.
        """
        root = self._repo_root / self._cfg.run.output_root
        edits = [self._edit(root, entry) for entry in self._cost.edits]
        tunes = [self._fine_tune(root, entry) for entry in self._cost.fine_tunes]
        sources = [
            _source_record(root / e.run) for e in (*self._cost.edits, *self._cost.fine_tunes)
        ]
        with RunDirectory(
            self._cfg, self._repo_root, manifest_extra={"source_runs": sources}
        ) as run:
            for row in (*edits, *tunes):
                run.metrics.write(row)
            run.add_summary(
                edits=edits,
                fine_tunes=tunes,
                range={
                    "edit_total_usd": _span(row["total_usd"] for row in edits),
                    "fine_tune_total_usd": _span(row["total_usd"] for row in tunes),
                },
                instance_usd_per_hour=self._cost.instance_usd_per_hour,
            )
        return run.path

    def _edit(self, root: Path, entry: CostRunConfig) -> dict[str, Any]:
        """An edit's editor dollars and the instance hours it worked, without the wait."""
        summary = _read_summary(root / entry.run)
        cost = summary.get("cost") or {}
        fields = ("wall_clock_s", "editor_usd", "total_usd", "instance_usd_per_hour")
        missing = [f for f in fields if cost.get(f) is None]
        if missing or summary.get("credential_wait_s") is None or not cost.get("complete"):
            raise AnalysisError(f"{entry.run} lacks a complete cost record: {missing}")
        if cost["instance_usd_per_hour"] != self._cost.instance_usd_per_hour:
            raise ConfigError(
                f"{entry.run} was priced at ${cost['instance_usd_per_hour']}/h, not "
                f"${self._cost.instance_usd_per_hour}/h"
            )
        wait_h = summary["credential_wait_s"] / _HOUR_S
        worked_h = cost["wall_clock_s"] / _HOUR_S - wait_h
        instance_usd = worked_h * self._cost.instance_usd_per_hour
        return _row(
            "edit",
            entry,
            editor_usd=cost["editor_usd"],
            wall_clock_hours=cost["wall_clock_s"] / _HOUR_S,
            credential_wait_hours=wait_h,
            instance_hours=worked_h,
            instance_usd=instance_usd,
            total_usd=cost["editor_usd"] + instance_usd,
            recorded_total_usd=cost["total_usd"],
        )

    def _fine_tune(self, root: Path, entry: CostRunConfig) -> dict[str, Any]:
        """A fine-tune's training GPU-hours at the instance rate; it makes no editor calls."""
        summary = _read_summary(root / entry.run)
        hours = summary.get("training_gpu_hours")
        if hours is None:
            raise AnalysisError(f"{entry.run} records no training_gpu_hours")
        instance_usd = hours * self._cost.instance_usd_per_hour
        return _row(
            "fine_tune",
            entry,
            editor_usd=0.0,
            wall_clock_hours=None,
            credential_wait_hours=None,
            instance_hours=hours,
            instance_usd=instance_usd,
            total_usd=instance_usd,
            recorded_total_usd=None,
        )


def _row(kind: str, entry: CostRunConfig, **values: float | None) -> dict[str, Any]:
    return {"kind": kind, "name": entry.name, "source_run": entry.run} | values


def _read_summary(path: Path) -> dict[str, Any]:
    """A source run's ``summary.json``, after checking it succeeded on a clean tree."""
    summary = json.loads((path / "summary.json").read_text(encoding="utf-8"))
    if summary.get("status") != "success":
        raise AnalysisError(f"{path.name} did not finish with status success")
    if _source_record(path)["dirty"] is not False:
        raise AnalysisError(f"{path.name} ran from a dirty tree and may not be cited")
    return summary


def _source_record(path: Path) -> dict[str, Any]:
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    git = manifest.get("git", {})
    return {"run_id": path.name, "sha": git.get("sha"), "dirty": git.get("dirty")}


def _span(values: Any) -> dict[str, float]:
    values = list(values)
    return {"min": min(values), "max": max(values)}


def main(argv: list[str] | None, repo_root: Path) -> int:
    """Command-line wrapper: price the edits and fine-tunes the config names.

    Args:
        argv: Arguments, excluding the program name.
        repo_root: Repository root.

    Returns:
        0 on success, 1 on failure.
    """
    parser = argparse.ArgumentParser(description="Price T6 edits and T5 fine-tunes (D-205).")
    parser.add_argument("--config", required=True, help="a config with an edit_cost section")
    parser.add_argument("--set", dest="overrides", action="append", help="key.path=value")
    args = parser.parse_args(argv)
    try:
        cfg = load_config(repo_root / args.config, args.overrides)
        configure_logging(cfg.logging)
        path = EditCost(cfg, repo_root).run()
    except (AnalysisError, ConfigError) as exc:
        logger.error("the cost comparison did not complete: %s", exc)
        return 1
    logger.info("cost comparison written to %s", path)
    return 0
