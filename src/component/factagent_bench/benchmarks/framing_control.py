"""The T6 framing control: finished summaries re-scored with the edit's frame swapped (D-206).

The 10-pass T6 edit makes nearly every summary open with one frame, "The article discusses ...",
and raises MiniCheck by about +0.20. This tool separates two explanations: the checkers score the
frame itself higher, or the content after it is more faithful. Nothing is generated: no model is
served, only the metrics load, and they score the summaries the source runs wrote.

    python3 src/score_framing_control.py --config src/configs/analysis/framing_t6_xsum.yaml \
        --set run.owner=sameer

Every summary is scored twice:

- an edited (T6) summary as written, and with the frame (and the joiner after it) removed;
- a baseline (T0) summary as written, and with the frame and joiner put in front of it.

Writes one ``results/<run_id>/``: a row per (source run, article, variant) in ``metrics.csv``,
and in ``summary.json`` per metric key:

- ``means``: each arm's mean as written and with the frame swapped;
- ``comparisons``: paired differences with D-115 bootstrap intervals, an article's seeds averaged
  first: ``frame_on_edited`` (edited as written minus frame removed), ``frame_on_baseline``
  (frame added minus as written), ``content`` (edited with the frame removed minus baseline as
  written) and ``total`` (edited minus baseline, both as written);
- ``recorded_max_abs_diff``: the largest gap between a summary's score as written here and the
  score its source run recorded. Above ``framing.recorded_tolerance`` the run fails.
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from ..analysis.bootstrap import PairedBootstrap
from ..config import ConfigError, ExperimentConfig, FramingConfig, load_config
from ..env import EnvFileError, load_env_file
from ..logging_utils import configure_logging, get_logger
from ..metrics import MetricError
from ..registry import DATASETS, METRICS, RegistryError
from ..run import RunDirectory
from .runner import _release_gpu_memory

__all__ = ["FramingControl", "add_frame", "compare", "main", "remove_frame"]

logger = get_logger(__name__)

#: The two arms: the unedited model's summaries and the edited model's.
BASELINE, EDITED = "baseline", "edited"
#: The two ways each summary is scored.
AS_WRITTEN, SWAPPED = "as_written", "frame_swapped"


def remove_frame(text: str, frame: str, joiner: str) -> str | None:
    """An edited summary with its opening frame removed, or None if it has none.

    The frame is removed with the joiner after it, when present, and the rest starts with a
    capital: "The article discusses a fire in ..." becomes "A fire in ...".
    """
    stripped = text.lstrip()
    if not stripped.startswith(frame):
        return None
    rest = stripped[len(frame) :].lstrip()
    if joiner and rest.split(maxsplit=1)[:1] == [joiner]:
        rest = rest[len(joiner) :].lstrip()
    if not rest:
        return None
    return rest[0].upper() + rest[1:]


def add_frame(text: str, cfg: FramingConfig) -> str | None:
    """A baseline summary with the frame put in front, or None if it is blank or already framed.

    "A man was arrested ..." becomes "The article discusses how a man was arrested ...": the
    first letter is lowered only for a first word in ``cfg.lowercase_first_words``.
    """
    stripped = text.strip()
    prefixes = (cfg.frame, *cfg.already_framed_prefixes)
    if not stripped or stripped.startswith(prefixes):
        return None
    if stripped.split(maxsplit=1)[0] in cfg.lowercase_first_words:
        stripped = stripped[0].lower() + stripped[1:]
    return " ".join(part for part in (cfg.frame, cfg.joiner, stripped) if part)


@dataclasses.dataclass(slots=True)
class _Summary:
    """One source summary and its scores."""

    arm: str
    source_run_id: str
    seed: int
    example_id: str
    texts: dict[str, str]
    recorded: dict[str, float | None]
    scores: dict[str, dict[str, float]] = dataclasses.field(default_factory=dict)


class FramingControl:
    """Score finished baseline and edited summaries as written and with the frame swapped.

    Args:
        cfg: A config with a ``framing`` section; its ``run`` and ``logging`` sections are used.
            The articles and metric settings come from the source runs.
        repo_root: Repository root; ``results/`` resolves against it.
    """

    def __init__(self, cfg: ExperimentConfig, repo_root: Path) -> None:
        if cfg.framing is None:
            raise ConfigError("the config has no framing section")
        self._cfg = cfg
        self._framing = cfg.framing
        self._repo_root = repo_root

    def run(self) -> Path:
        """Score every summary of every source run and write the run directory.

        Returns:
            The run directory.

        Raises:
            ConfigError: If the source runs differ in articles or metric settings, do not pair
                one baseline with one edited run per seed, or a score as written differs from
                the recorded one by more than ``framing.recorded_tolerance``.
        """
        framing = self._framing
        root = self._repo_root / self._cfg.run.output_root
        arms = {BASELINE: framing.baseline_runs, EDITED: framing.edited_runs}
        first = load_config(root / framing.baseline_runs[0] / "config.resolved.yaml")
        if first.data is None:
            raise ConfigError(f"{framing.baseline_runs[0]} has no data section")
        sources, seeds = [], {}
        for arm, run_ids in arms.items():
            for run_id in run_ids:
                source, seed = _check_source(root / run_id, first)
                sources.append(source | {"arm": arm})
                seeds.setdefault(arm, []).append(seed)
        if sorted(seeds[BASELINE]) != sorted(seeds[EDITED]) or len(set(seeds[BASELINE])) != len(
            seeds[BASELINE]
        ):
            raise ConfigError(
                f"framing runs must pair one baseline and one edited run per seed, got {seeds}"
            )
        cfg = dataclasses.replace(
            first,
            name=self._cfg.name,
            run=self._cfg.run,
            logging=self._cfg.logging,
            framing=framing,
        )
        adapter = DATASETS.build(cfg.data.name, cfg.data)
        examples = {e.id: e for e in (adapter.as_example(row) for row in adapter.build())}
        summaries = [
            summary
            for arm, run_ids in arms.items()
            for run_id in run_ids
            for summary in self._read(root / run_id, arm, seeds[arm][run_ids.index(run_id)])
        ]
        missing = sorted({s.example_id for s in summaries} - set(examples))
        if missing:
            raise ConfigError(f"articles not in the source runs' dataset: {missing[:5]}")
        manifest = {"source_runs": sources, "n_summaries": len(summaries)}
        with RunDirectory(cfg, self._repo_root, manifest_extra=manifest) as run:
            keys = self._score(cfg, summaries, examples)
            gaps = _recorded_gaps(summaries, keys)
            for summary in summaries:
                for variant, text in summary.texts.items():
                    run.metrics.write(
                        {
                            "arm": summary.arm,
                            "source_run_id": summary.source_run_id,
                            "seed": summary.seed,
                            "example_id": summary.example_id,
                            "variant": variant,
                            "output": text,
                        }
                        | {key: summary.scores[variant].get(key) for key in keys}
                    )
            run.add_summary(
                **compare(summaries, keys, PairedBootstrap(framing.bootstrap)),
                recorded_max_abs_diff=gaps,
            )
            over = {
                k: v for k, v in gaps.items() if v is not None and v > framing.recorded_tolerance
            }
            if over:
                raise ConfigError(
                    f"scores as written differ from the recorded ones by more than "
                    f"{framing.recorded_tolerance}: {over}"
                )
        return run.path

    def _read(self, run_dir: Path, arm: str, seed: int) -> list[_Summary]:
        """A source run's summaries, each with its frame-swapped version where one exists."""
        framing = self._framing
        out = []
        csv.field_size_limit(1 << 30)
        with (run_dir / "metrics.csv").open(encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                text = row["output"]
                if arm == EDITED:
                    swapped = remove_frame(text, framing.frame, framing.joiner)
                else:
                    swapped = add_frame(text, framing)
                texts = {AS_WRITTEN: text} | ({SWAPPED: swapped} if swapped is not None else {})
                recorded = {k: _float(v) for k, v in row.items()}
                out.append(_Summary(arm, run_dir.name, seed, row["example_id"], texts, recorded))
        return out

    def _score(
        self, cfg: ExperimentConfig, summaries: list[_Summary], examples: dict[str, Any]
    ) -> list[str]:
        """Fill every summary's ``scores``, one dict per variant; returns the metric keys."""
        items = [
            (summary, variant, text)
            for summary in summaries
            for variant, text in summary.texts.items()
            if text.strip()
        ]
        for summary in summaries:
            summary.scores = {variant: {} for variant in summary.texts}
        keys: list[str] = []
        for name in self._framing.metrics:
            metric_class = METRICS.get(name)
            keys.extend(metric_class.KEYS)
            logger.info("scoring %d summaries with %s", len(items), name)
            metric = METRICS.build(name, cfg.metrics)
            chosen = [examples[summary.example_id] for summary, _, _ in items]
            values = metric.score(
                [text for _, _, text in items],
                [e.reference for e in chosen],
                [e.evidence for e in chosen],
                [e.gold for e in chosen],
            )
            for (summary, variant, _), row in zip(items, values, strict=True):
                summary.scores[variant].update(row)
            del metric
            _release_gpu_memory()
        return keys


def compare(
    summaries: list[_Summary], keys: list[str], bootstrap: PairedBootstrap
) -> dict[str, Any]:
    """Means per arm and variant, and the four paired comparisons, per metric key.

    The unit of every interval is one article: its differences are averaged over the seeds it
    has, then the articles are resampled (D-115). Edited and baseline summaries pair by seed
    and article.

    Returns:
        ``means``, ``comparisons`` and ``counts``, as the module docstring describes.
    """
    by_pair: dict[tuple[int, str], dict[str, _Summary]] = defaultdict(dict)
    for summary in summaries:
        by_pair[(summary.seed, summary.example_id)][summary.arm] = summary
    counts = {
        arm: {
            "summaries": sum(s.arm == arm for s in summaries),
            "frame_swapped": sum(s.arm == arm and SWAPPED in s.texts for s in summaries),
        }
        for arm in (BASELINE, EDITED)
    }
    means: dict[str, Any] = {}
    comparisons: dict[str, Any] = {}
    for key in keys:
        means[key] = {
            arm: {
                variant: _mean(
                    s.scores[variant].get(key)
                    for s in summaries
                    if s.arm == arm and variant in s.scores
                )
                for variant in (AS_WRITTEN, SWAPPED)
            }
            for arm in (BASELINE, EDITED)
        }
        diffs: dict[str, list[tuple[str, float]]] = defaultdict(list)
        for (_, example_id), pair in by_pair.items():
            base, edit = pair.get(BASELINE), pair.get(EDITED)
            if edit is not None and SWAPPED in edit.scores:
                diffs["frame_on_edited"].append(
                    (example_id, _diff(edit, AS_WRITTEN, edit, SWAPPED, key))
                )
            if base is not None and SWAPPED in base.scores:
                diffs["frame_on_baseline"].append(
                    (example_id, _diff(base, SWAPPED, base, AS_WRITTEN, key))
                )
            if base is not None and edit is not None:
                content = SWAPPED if SWAPPED in edit.scores else AS_WRITTEN
                diffs["content"].append((example_id, _diff(edit, content, base, AS_WRITTEN, key)))
                diffs["total"].append((example_id, _diff(edit, AS_WRITTEN, base, AS_WRITTEN, key)))
        comparisons[key] = {
            name: _interval(values, bootstrap)
            for name in ("frame_on_edited", "frame_on_baseline", "content", "total")
            if (values := diffs.get(name))
        }
    return {"means": means, "comparisons": comparisons, "counts": counts}


def _diff(a: _Summary, va: str, b: _Summary, vb: str, key: str) -> float | None:
    x, y = a.scores[va].get(key), b.scores[vb].get(key)
    return None if x is None or y is None else x - y


def _interval(values: list[tuple[str, float | None]], bootstrap: PairedBootstrap) -> dict:
    per_article: dict[str, list[float]] = defaultdict(list)
    for example_id, value in values:
        if value is not None:
            per_article[example_id].append(value)
    articles = sorted(per_article)
    interval = bootstrap.mean(np.array([np.mean(per_article[a]) for a in articles]))
    return dataclasses.asdict(interval) | {"articles": len(articles)}


def _recorded_gaps(summaries: list[_Summary], keys: list[str]) -> dict[str, float | None]:
    """Per key, the largest gap between a score as written and the source run's record."""
    gaps: dict[str, float | None] = {}
    for key in keys:
        found = [
            abs(s.scores[AS_WRITTEN][key] - s.recorded[key])
            for s in summaries
            if s.scores[AS_WRITTEN].get(key) is not None and s.recorded.get(key) is not None
        ]
        gaps[key] = max(found) if found else None
    return gaps


def _check_source(path: Path, first: ExperimentConfig) -> tuple[dict[str, Any], int]:
    """A source run's ID, commit and status, and its seed, after checking it matches the first."""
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


def _mean(values: Any) -> float | None:
    present = [v for v in values if v is not None]
    return math.fsum(present) / len(present) if present else None


def _float(value: str | None) -> float | None:
    try:
        return float(value) if value not in (None, "") else None
    except ValueError:
        return None


def main(argv: list[str] | None, repo_root: Path) -> int:
    """Command-line wrapper: run the framing control the config describes.

    Args:
        argv: Arguments, excluding the program name.
        repo_root: Repository root.

    Returns:
        0 on success, 1 on failure.
    """
    parser = argparse.ArgumentParser(description="Re-score T6 and T0 summaries, frame swapped.")
    parser.add_argument("--config", required=True, help="a config with a framing section")
    parser.add_argument("--set", dest="overrides", action="append", help="key.path=value")
    args = parser.parse_args(argv)
    try:
        cfg = load_config(repo_root / args.config, args.overrides)
        configure_logging(cfg.logging)
        load_env_file(repo_root / cfg.serving.env_file)
        path = FramingControl(cfg, repo_root).run()
    except (ConfigError, EnvFileError, MetricError, RegistryError) as exc:
        logger.error("the framing control did not complete: %s", exc)
        return 1
    logger.info("framing control written to %s", path)
    return 0
