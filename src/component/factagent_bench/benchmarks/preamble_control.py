"""The preamble check (D-248): finished outputs re-scored with their opening line removed.

Llama-3.1-8B opens many CNN/DM summaries with a line such as "Here is a three-sentence summary of
the article:". The benchmark scores outputs as written, so a topology that drops the line may
gain over one that keeps it without its facts improving. This tool measures that: it serves no
model, loads one metric, and scores the outputs the source runs wrote.

    python3 src/score_preamble_control.py --config src/configs/analysis/preamble_llama_cnndm.yaml \\
        --set run.owner=sameer

An output's first line is a preamble when it starts with one of ``preamble.starts`` (ignoring
case), ends with a colon, and text follows it. Each such output is scored as written and with the
line removed; every other output keeps the score its run recorded.

Writes one ``results/<run_id>/``: a row per (source run, article) in ``metrics.csv``, and in
``summary.json``:

- ``counts``: outputs and preambles per topology;
- ``means``: each topology's mean as written and with preambles removed;
- ``gains``: each topology's gain over the baseline as written, with preambles removed, and the
  change between the two, with D-115 paired bootstrap intervals (an article's seeds averaged);
- ``recorded_max_abs_diff``: the largest gap between a score as written here and the score its
  run recorded. Above ``preamble.recorded_tolerance`` the run fails.
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import json
import math
import time
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from ..analysis.bootstrap import PairedBootstrap
from ..config import ConfigError, ExperimentConfig, PreambleConfig, load_config
from ..env import EnvFileError, load_env_file
from ..logging_utils import configure_logging, get_logger
from ..metrics import MetricError
from ..registry import DATASETS, METRICS, RegistryError
from ..run import RunDirectory
from .rescoring import article_interval
from .runner import _release_gpu_memory

__all__ = ["PreambleControl", "compare", "main", "strip_preamble"]

logger = get_logger(__name__)


def strip_preamble(text: str, starts: Sequence[str]) -> str | None:
    """An output with its preamble line removed, or None if it has none.

    The first line is a preamble when it starts with one of ``starts`` (ignoring case), ends with
    a colon, and text follows it. The line and the blank lines after it are removed; nothing else
    changes.
    """
    stripped = text.strip()
    first, newline, rest = stripped.partition("\n")
    first = first.strip()
    if not newline or not rest.strip() or not first.endswith(":"):
        return None
    if not first.lower().startswith(tuple(s.lower() for s in starts)):
        return None
    return rest.strip()


@dataclasses.dataclass(slots=True)
class _Output:
    """One source output, its recorded score, and its scores here."""

    topology: str
    source_run_id: str
    seed: int
    example_id: str
    text: str
    stripped: str | None
    recorded: float | None
    as_written: float | None = None
    without: float | None = None

    @property
    def written_score(self) -> float | None:
        """The score as written: the run's recorded score."""
        return self.recorded

    @property
    def stripped_score(self) -> float | None:
        """The score with the preamble removed; the recorded score if there is none."""
        return self.without if self.stripped is not None else self.recorded


class PreambleControl:
    """Score the outputs that open with a preamble, as written and with the line removed.

    Args:
        cfg: A config with a ``preamble`` section; its ``run`` and ``logging`` sections are used.
            The articles and metric settings come from the source runs.
        repo_root: Repository root; ``results/`` resolves against it.
    """

    def __init__(self, cfg: ExperimentConfig, repo_root: Path) -> None:
        if cfg.preamble is None:
            raise ConfigError("the config has no preamble section")
        self._cfg = cfg
        self._preamble: PreambleConfig = cfg.preamble
        self._repo_root = repo_root

    def run(self) -> Path:
        """Score every preamble of every source run and write the run directory.

        Returns:
            The run directory.

        Raises:
            ConfigError: If the source runs differ in articles or metric settings, a topology
                repeats a seed, or a score as written differs from the recorded one by more than
                ``preamble.recorded_tolerance``.
        """
        pre = self._preamble
        root = self._repo_root / self._cfg.run.output_root
        first_id = pre.topologies[0].runs[0]
        first = load_config(root / first_id / "config.resolved.yaml")
        if first.data is None:
            raise ConfigError(f"{first_id} has no data section")
        sources: list[dict[str, Any]] = []
        outputs: list[_Output] = []
        for topology in pre.topologies:
            seeds = []
            for run_id in topology.runs:
                source, seed = _check_source(root / run_id, first)
                sources.append(source | {"topology": topology.topology})
                seeds.append(seed)
                outputs += self._read(root / run_id, topology.topology, seed)
            if len(set(seeds)) != len(seeds):
                raise ConfigError(f"{topology.topology} repeats a seed: {seeds}")
        cfg = dataclasses.replace(
            first, name=self._cfg.name, run=self._cfg.run, logging=self._cfg.logging, preamble=pre
        )
        adapter = DATASETS.build(cfg.data.name, cfg.data)
        examples = {e.id: e for e in (adapter.as_example(row) for row in adapter.build())}
        if missing := sorted({o.example_id for o in outputs} - set(examples)):
            raise ConfigError(f"articles not in the source runs' dataset: {missing[:5]}")
        manifest = {"source_runs": sources, "n_outputs": len(outputs)}
        with RunDirectory(cfg, self._repo_root, manifest_extra=manifest) as run:
            self._score(cfg, outputs, examples)
            gap = _recorded_gap(outputs)
            for o in outputs:
                run.metrics.write(
                    {
                        "topology": o.topology,
                        "source_run_id": o.source_run_id,
                        "seed": o.seed,
                        "example_id": o.example_id,
                        "has_preamble": o.stripped is not None,
                        f"{pre.metric}_recorded": o.recorded,
                        f"{pre.metric}_as_written": o.as_written,
                        f"{pre.metric}_without_preamble": o.without,
                        "output_without_preamble": o.stripped or "",
                    }
                )
            run.add_summary(
                metric=pre.metric,
                **compare(outputs, pre, PairedBootstrap(pre.bootstrap)),
                recorded_max_abs_diff=gap,
            )
            if gap is not None and gap > pre.recorded_tolerance:
                raise ConfigError(
                    f"scores as written differ from the recorded ones by {gap:.4f}, more than "
                    f"{pre.recorded_tolerance}"
                )
        return run.path

    def _read(self, run_dir: Path, topology: str, seed: int) -> list[_Output]:
        """A source run's outputs, each with its preamble-free version where it has one."""
        csv.field_size_limit(1 << 30)
        out = []
        with (run_dir / "metrics.csv").open(encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                text = row["output"]
                out.append(
                    _Output(
                        topology=topology,
                        source_run_id=run_dir.name,
                        seed=seed,
                        example_id=row["example_id"],
                        text=text,
                        stripped=strip_preamble(text, self._preamble.starts),
                        recorded=_float(row.get(self._preamble.metric)),
                    )
                )
        return out

    def _score(
        self, cfg: ExperimentConfig, outputs: list[_Output], examples: dict[str, Any]
    ) -> None:
        """Score each preamble output as written and without the line, logging progress.

        The metric is loaded once and scores ``preamble.progress_every`` texts at a time, so the
        log shows how many are done, the time taken and the time left.
        """
        flagged = [o for o in outputs if o.stripped is not None]
        texts = [o.text for o in flagged] + [o.stripped or "" for o in flagged]
        refs = [examples[o.example_id] for o in flagged] * 2
        logger.info("%d outputs open with a preamble; scoring %d texts", len(flagged), len(texts))
        if not flagged:
            return
        key, step = self._preamble.metric, self._preamble.progress_every
        metric = METRICS.build(key, cfg.metrics)
        rows: list[dict[str, float | None]] = []
        start = time.monotonic()
        for begin in range(0, len(texts), step):
            chunk, chunk_refs = texts[begin : begin + step], refs[begin : begin + step]
            rows += metric.score(
                chunk,
                [e.reference for e in chunk_refs],
                [e.evidence for e in chunk_refs],
                [e.gold for e in chunk_refs],
            )
            done, elapsed = len(rows), time.monotonic() - start
            logger.info(
                "scored %d / %d texts (%.0f%%), %.1f min elapsed, about %.1f min left",
                done,
                len(texts),
                100.0 * done / len(texts),
                elapsed / 60.0,
                elapsed / done * (len(texts) - done) / 60.0,
            )
        del metric
        _release_gpu_memory()
        for o, written, without in zip(
            flagged, rows[: len(flagged)], rows[len(flagged) :], strict=True
        ):
            o.as_written = written.get(key)
            o.without = without.get(key)


def compare(
    outputs: Sequence[_Output], pre: PreambleConfig, bootstrap: PairedBootstrap
) -> dict[str, Any]:
    """Counts, means and gains over the baseline, as written and with preambles removed.

    A gain pairs a topology's output with the baseline's of the same seed and article; an
    article's differences are averaged over its seeds before the articles are resampled (D-115).

    Returns:
        ``counts``, ``means`` and ``gains``, as the module docstring describes.
    """
    by_key: dict[tuple[str, int, str], _Output] = {
        (o.topology, o.seed, o.example_id): o for o in outputs
    }
    names = [t.topology for t in pre.topologies]
    counts = {
        name: {
            "outputs": sum(o.topology == name for o in outputs),
            "with_preamble": sum(o.topology == name and o.stripped is not None for o in outputs),
        }
        for name in names
    }
    means = {
        name: {
            "as_written": _mean(o.written_score for o in outputs if o.topology == name),
            "without_preamble": _mean(o.stripped_score for o in outputs if o.topology == name),
        }
        for name in names
    }
    gains: dict[str, Any] = {}
    for name in names:
        if name == pre.baseline:
            continue
        diffs: dict[str, list[tuple[str, float | None]]] = defaultdict(list)
        for (topology, seed, example_id), o in by_key.items():
            base = by_key.get((pre.baseline, seed, example_id))
            if topology != name or base is None:
                continue
            written = _diff(o.written_score, base.written_score)
            without = _diff(o.stripped_score, base.stripped_score)
            diffs["as_written"].append((example_id, written))
            diffs["without_preamble"].append((example_id, without))
            diffs["change"].append((example_id, _diff(without, written)))
        gains[name] = {
            variant: article_interval(values, bootstrap) for variant, values in diffs.items()
        }
    return {"counts": counts, "means": means, "gains": gains}


def _check_source(path: Path, first: ExperimentConfig) -> tuple[dict[str, Any], int]:
    """A source run's record and seed, after checking it can be compared with ``first``.

    As ``rescoring.check_source``, except that the metric suite may differ: runs written after
    the worked-example overlap check was added (D-110) list it in their suite, and the metric
    this check scores keeps the same settings in every run.

    Raises:
        ConfigError: If the run's articles or metric settings, the suite aside, differ from
            ``first``'s, or it did not finish with status success.
    """
    source = load_config(path / "config.resolved.yaml")
    metrics = dataclasses.replace(source.metrics, suite=first.metrics.suite)
    if source.data != first.data or metrics != first.metrics:
        raise ConfigError(f"{path.name} differs from the first run in its articles or metrics")
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    summary = json.loads((path / "summary.json").read_text(encoding="utf-8"))
    if summary.get("status") != "success":
        raise ConfigError(f"{path.name} did not finish with status success")
    git = manifest.get("git", {})
    record = {"run_id": path.name, "sha": git.get("sha"), "dirty": git.get("dirty")}
    return record, source.run.seed


def _recorded_gap(outputs: Sequence[_Output]) -> float | None:
    """The largest gap between a score as written here and the recorded one."""
    found = [
        abs(o.as_written - o.recorded)
        for o in outputs
        if o.as_written is not None and o.recorded is not None
    ]
    return max(found) if found else None


def _diff(a: float | None, b: float | None) -> float | None:
    return None if a is None or b is None else a - b


def _mean(values: Any) -> float | None:
    present = [v for v in values if v is not None]
    return math.fsum(present) / len(present) if present else None


def _float(value: str | None) -> float | None:
    try:
        return float(value) if value not in (None, "") else None
    except ValueError:
        return None


def main(argv: list[str] | None, repo_root: Path) -> int:
    """Command-line wrapper: run the preamble check the config describes.

    Args:
        argv: Arguments, excluding the program name.
        repo_root: Repository root.

    Returns:
        0 on success, 1 on failure.
    """
    parser = argparse.ArgumentParser(description="Re-score outputs with their preamble removed.")
    parser.add_argument("--config", required=True, help="a config with a preamble section")
    parser.add_argument("--set", dest="overrides", action="append", help="key.path=value")
    args = parser.parse_args(argv)
    try:
        cfg = load_config(repo_root / args.config, args.overrides)
        configure_logging(cfg.logging)
        load_env_file(repo_root / cfg.serving.env_file)
        path = PreambleControl(cfg, repo_root).run()
    except (ConfigError, EnvFileError, MetricError, RegistryError) as exc:
        logger.error("the preamble check did not complete: %s", exc)
        return 1
    logger.info("preamble check written to %s", path)
    return 0
