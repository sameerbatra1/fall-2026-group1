"""Score every round of finished T3 debates, to show where T3's faithfulness is gained or lost.

A T3 run scores only the summary the judge chose. Its ``trace.jsonl`` also holds every debater's
summary from every round, so this tool scores all of them with the run's own metrics and the
articles the run used. Nothing is generated: no model is served, only the metrics load.

    python3 src/score_debate_rounds.py --run results/<t3 run> --run results/<t3 run> \
        --metric minicheck --metric alignscore

Writes one ``results/<run_id>/``: a row per (source run, article, debater, round) in
``metrics.csv``, and in ``summary.json`` per metric:

- ``by_round``: each debater's mean in every round, so round 0 (T0's prompt) can be compared with
  the rounds after it has read the other's summary;
- ``chosen``, ``better_final`` and ``worse_final``: the mean of the final summary the judge chose,
  of the better and of the worse of the two finals, per article;
- ``judge_picked_better_rate``: how often the judge chose the higher-scoring final, over articles
  whose two finals score differently, overall and by how the choice was made (D-178);
- ``chosen_max_abs_diff``: the largest gap between this tool's score of the chosen summary and the
  score the source run recorded, a check that the articles and metrics match.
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

from ..config import ConfigError, ExperimentConfig, load_config
from ..env import EnvFileError, load_env_file
from ..logging_utils import configure_logging, get_logger
from ..metrics import MetricError
from ..metrics.citation_markers import remove_citations
from ..registry import DATASETS, METRICS, RegistryError
from ..run import RunDirectory
from ..topologies.t3_debate import DECISION_ROLE, Debate
from .runner import _release_gpu_memory

__all__ = ["DebateRounds", "main", "read_debates", "round_summary"]

logger = get_logger(__name__)

#: The registered topology whose runs this tool reads.
_TOPOLOGY = "t3_debate"
#: Prefix of this tool's run name; the dataset name follows.
_RUN_PREFIX = "t3_debate_rounds"
#: How an output was chosen when the debaters' finals were identical and no judge was asked.
_CONVERGED = "converged"
#: The debater roles, in the order the topology names them.
_DEBATERS = tuple(role for role in Debate.ROLES if role != Debate.NAMING_ROLE)


@dataclasses.dataclass(frozen=True, slots=True)
class DebateRecord:
    """One article's debate read back from a trace.

    Attributes:
        summaries: ``(role, round_index)`` mapped to that debater's summary.
        chosen: The debater whose final summary is the run's output.
        decided_by: ``verdict``, ``comparison``, ``coin_flip`` or ``converged``.
    """

    summaries: dict[tuple[str, int], str]
    chosen: str
    decided_by: str


def read_debates(trace_path: Path) -> dict[str, DebateRecord]:
    """Every article's debate in a T3 ``trace.jsonl``, keyed by example ID.

    Raises:
        ConfigError: If an article has no summary from a debater.
    """
    summaries: dict[str, dict[tuple[str, int], str]] = defaultdict(dict)
    decisions: dict[str, str] = {}
    with trace_path.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if row["role"] in _DEBATERS:
                summaries[row["example_id"]][(row["role"], row["round_index"])] = row["content"]
            elif row["role"] == DECISION_ROLE:
                decisions[row["example_id"]] = row["content"]
    debates = {}
    for example_id, texts in summaries.items():
        if {role for role, _ in texts} != set(_DEBATERS):
            raise ConfigError(f"{trace_path}: {example_id} lacks a summary from every debater")
        decision = decisions.get(example_id)
        if decision is None:
            chosen, how = _DEBATERS[0], _CONVERGED
        else:
            chosen = decision.split(";", 1)[0].removeprefix("chosen=")
            how = decision.rsplit("decided_by=", 1)[1]
        debates[example_id] = DebateRecord(texts, chosen, how)
    return debates


class DebateRounds:
    """Score each debater's summary in every round of one or more T3 runs.

    Args:
        cfg: The first source run's resolved config; its data and metric settings are used.
        repo_root: Repository root; ``.env`` and ``results/`` resolve against it.
        metrics: Registered metric names to score with.
    """

    def __init__(self, cfg: ExperimentConfig, repo_root: Path, metrics: list[str]) -> None:
        if cfg.data is None:
            raise ConfigError("the source run's config has no data section")
        self._cfg = dataclasses.replace(cfg, name=f"{_RUN_PREFIX}_{cfg.data.name}")
        self._repo_root = repo_root
        self._metrics = metrics

    def run(self, run_dirs: list[Path]) -> Path:
        """Score every round of every source run and write the run directory.

        Args:
            run_dirs: T3 run directories, all on the same articles and role backbones.

        Returns:
            The run directory.

        Raises:
            ConfigError: If a run is not T3, or the runs differ in articles or backbones.
        """
        cfg = self._cfg
        sources = [_check_source(path, cfg) for path in run_dirs]
        adapter = DATASETS.build(cfg.data.name, cfg.data)
        examples = {e.id: e for e in (adapter.as_example(row) for row in adapter.build())}
        items: list[dict[str, Any]] = []
        for path in run_dirs:
            recorded = _recorded_scores(path / "metrics.csv")
            for example_id, debate in read_debates(path / "trace.jsonl").items():
                for (role, round_index), text in sorted(debate.summaries.items()):
                    items.append(
                        {
                            "source_run_id": path.name,
                            "example_id": example_id,
                            "role": role,
                            "round_index": round_index,
                            "chosen": role == debate.chosen,
                            "decided_by": debate.decided_by,
                            "text": text,
                            "recorded": recorded.get(example_id, {}),
                        }
                    )
        missing = sorted({item["example_id"] for item in items} - set(examples))
        if missing:
            raise ConfigError(f"articles not in the source runs' dataset: {missing[:5]}")
        manifest = {
            "source_runs": sources,
            "role_backbones": cfg.topology.backbone_by_role(),
            "n_summaries": len(items),
        }
        with RunDirectory(cfg, self._repo_root, manifest_extra=manifest) as run:
            keys = self._score(items, examples)
            n_rounds = 1 + max(item["round_index"] for item in items)
            for item in items:
                run.metrics.write(
                    {
                        k: item[k]
                        for k in (
                            "source_run_id",
                            "example_id",
                            "role",
                            "round_index",
                            "chosen",
                            "decided_by",
                        )
                    }
                    | {"output": item["text"]}
                    | {key: item["scores"].get(key) for key in keys}
                )
            run.add_summary(**round_summary(items, keys, n_rounds))
        return run.path

    def _score(self, items: list[dict[str, Any]], examples: dict[str, Any]) -> list[str]:
        """Add each item's ``scores``; blank summaries are left unscored. Returns the keys."""
        strip = self._cfg.data.strip_citations
        texts = [remove_citations(i["text"]) if strip else i["text"] for i in items]
        scored = [n for n, text in enumerate(texts) if text.strip()]
        for item in items:
            item["scores"] = {}
        keys: list[str] = []
        for name in self._metrics:
            metric_class = METRICS.get(name)
            keys.extend(metric_class.KEYS)
            logger.info("scoring %d summaries with %s", len(scored), name)
            metric = METRICS.build(name, self._cfg.metrics)
            chosen = [items[n] for n in scored]
            values = metric.score(
                [items[n]["text"] if metric_class.READS_CITATIONS else texts[n] for n in scored],
                [examples[i["example_id"]].reference for i in chosen],
                [examples[i["example_id"]].evidence for i in chosen],
                [examples[i["example_id"]].gold for i in chosen],
            )
            for item, row in zip(chosen, values, strict=True):
                item["scores"].update(row)
            del metric
            _release_gpu_memory()
        return keys


def round_summary(items: list[dict[str, Any]], keys: list[str], n_rounds: int) -> dict[str, Any]:
    """Per metric key: means by debater and round, the judge's choice against the better final.

    Args:
        items: Scored summaries with ``source_run_id``, ``example_id``, ``role``,
            ``round_index``, ``chosen``, ``decided_by``, ``scores`` and ``recorded``.
        keys: Metric keys to summarize.
        n_rounds: Rounds per debate, round 0 included.

    Returns:
        ``rounds``: per key, the fields the module docstring lists; plus ``decided_by`` counts.
    """
    last = n_rounds - 1
    finals: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for item in items:
        if item["round_index"] == last:
            finals[(item["source_run_id"], item["example_id"])].append(item)
    counts: dict[str, int] = defaultdict(int)
    for pair in finals.values():
        counts[pair[0]["decided_by"]] += 1
    out: dict[str, Any] = {}
    for key in keys:
        by_round = {
            role: [
                _mean(
                    i["scores"].get(key)
                    for i in items
                    if i["role"] == role and i["round_index"] == r
                )
                for r in range(n_rounds)
            ]
            for role in _DEBATERS
        }
        chosen, better, worse, gaps = [], [], [], []
        picked: dict[str, list[bool]] = defaultdict(list)
        for pair in finals.values():
            values = [p["scores"].get(key) for p in pair]
            if any(v is None for v in values):
                continue
            pick = next(p for p in pair if p["chosen"])
            chosen.append(pick["scores"][key])
            better.append(max(values))
            worse.append(min(values))
            if key in pick["recorded"] and pick["recorded"][key] is not None:
                gaps.append(abs(pick["scores"][key] - pick["recorded"][key]))
            if values[0] != values[1]:
                won = pick["scores"][key] == max(values)
                picked["all"].append(won)
                picked[pick["decided_by"]].append(won)
        out[key] = {
            "by_round": by_round,
            "chosen": _mean(chosen),
            "better_final": _mean(better),
            "worse_final": _mean(worse),
            "judge_picked_better_rate": {how: _mean(map(float, v)) for how, v in picked.items()},
            "chosen_max_abs_diff": max(gaps) if gaps else None,
        }
    return {"rounds": out, "decided_by": dict(counts)}


def _mean(values: Any) -> float | None:
    present = [v for v in values if v is not None]
    return math.fsum(present) / len(present) if present else None


def _check_source(path: Path, cfg: ExperimentConfig) -> dict[str, Any]:
    """The source run's ID and commit, after checking it matches the first run."""
    source = load_config(path / "config.resolved.yaml")
    if source.topology is None or source.topology.name != _TOPOLOGY:
        raise ConfigError(f"{path} is not a {_TOPOLOGY} run")
    if source.data != cfg.data or source.topology.role_backbones != cfg.topology.role_backbones:
        raise ConfigError(f"{path} differs from the first run in its articles or backbones")
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    git = manifest.get("git", {})
    return {"run_id": path.name, "sha": git.get("sha"), "dirty": git.get("dirty")}


def _recorded_scores(path: Path) -> dict[str, dict[str, float | None]]:
    """Each example's metric values as the source run recorded them, keyed by example ID."""
    csv.field_size_limit(1 << 30)
    out: dict[str, dict[str, float | None]] = {}
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            out[row["example_id"]] = {k: _float(v) for k, v in row.items()}
    return out


def _float(value: str | None) -> float | None:
    try:
        return float(value) if value not in (None, "") else None
    except ValueError:
        return None


def main(argv: list[str] | None, repo_root: Path) -> int:
    """Command-line wrapper: score every round of the given T3 runs and write the run.

    Args:
        argv: Arguments, excluding the program name.
        repo_root: Repository root.

    Returns:
        0 on success, 1 on failure.
    """
    parser = argparse.ArgumentParser(description="Score every round of finished T3 debates.")
    parser.add_argument(
        "--run", dest="runs", action="append", required=True, help="a T3 results/<run_id>"
    )
    parser.add_argument(
        "--metric", dest="metrics", action="append", required=True, help="registered metric name"
    )
    parser.add_argument("--set", dest="overrides", action="append", help="key.path=value")
    args = parser.parse_args(argv)
    run_dirs = [(repo_root / run).resolve() for run in args.runs]
    try:
        cfg = load_config(run_dirs[0] / "config.resolved.yaml", args.overrides)
        configure_logging(cfg.logging)
        load_env_file(repo_root / cfg.serving.env_file)
        path = DebateRounds(cfg, repo_root, args.metrics).run(run_dirs)
    except (ConfigError, EnvFileError, MetricError, RegistryError) as exc:
        logger.error("scoring debate rounds did not complete: %s", exc)
        return 1
    logger.info("debate rounds written to %s", path)
    return 0
