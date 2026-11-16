"""Choose heterogeneous T4's backbone for each role on held-out data, before any run (D-224).
The three roles always run on three different models (D-225).

Three commands, each writing one ``results/<run_id>/``:

``verifier`` (step 1): every backbone fills T4's Verifier on AggreFact-XSum. It splits each
human-labelled summary into facts with its fact-splitting prompt, and the item is predicted
faithful when T4's NLI check passes every fact (D-214, D-218). Items whose article is one of the
500 XSum evaluation articles are left out. Score: balanced accuracy against the labels (D-177).

``pair`` (step 2): one T4 run of a Planner and Executor pair with step 1's Verifier, on the
frozen XSum validation sample (``tier1_xsum_dev.yaml``), through the benchmark runner exactly as
an evaluation run, but named ``t4_pev_hetero_tier1_xsum_dev_<executor>``. One pair per call, so
pairs can be split across machines. The topology refuses two roles on one backbone (D-225).

``rank`` (step 2): ranks the pair runs by mean MiniCheck. It refuses a pair that uses the
Verifier's backbone, so with three backbones two pairs are candidates (D-225).

Both choices follow one rule: the highest score wins, unless the 95% paired bootstrap interval
of the difference between the top two includes 0; then the one with fewer total tokens wins.

    python3 src/select_t4_roles.py verifier --backbone qwen2.5-7b-instruct \
        --backbone mistral-7b-instruct-v0.3 --backbone llama-3.1-8b-instruct --set run.owner=sameer
    python3 src/select_t4_roles.py pair --planner qwen2.5-7b-instruct \
        --executor llama-3.1-8b-instruct --verifier mistral-7b-instruct-v0.3 \
        --set run.owner=sameer --set run.seed=0
    python3 src/select_t4_roles.py rank --run results/<pair run> ... --set run.owner=sameer
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import json
import tempfile
from collections.abc import Collection, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from ..agents import AgentError
from ..agents.verifier import BatchedNLIFactCheckTool, Verifier
from ..analysis.bootstrap import AnalysisError, Interval, PairedBootstrap
from ..config import AgentConfig, BootstrapConfig, ConfigError, ExperimentConfig, load_config
from ..datasets import DatasetError
from ..env import EnvFileError, load_env_file
from ..logging_utils import configure_logging, get_logger
from ..metrics import MetricError
from ..metrics.validation import balanced_accuracy, load_aggrefact
from ..registry import DATASETS, RegistryError
from ..run import RunDirectory
from ..serving import (
    BackboneSpec,
    ModelRegistryError,
    ServingError,
    VLLMServer,
    get_client,
    load_model_registry,
    select_backbone,
)
from ..topologies import TopologyError
from ..topologies.t4_pev import HeterogeneousPlannerExecutorVerifier
from ..types import AgentState, Example, Message, TokenCost
from .runner import BenchmarkCell, BenchmarkError, BenchmarkRunner

__all__ = [
    "VerifierSelection",
    "choose",
    "drop_evaluation_articles",
    "main",
    "rank_pairs",
    "run_pair",
    "verifier_scores",
]

logger = get_logger(__name__)

#: Task whose prompts every role sends; D-224 chooses on XSum data only.
_TASK = "tier1_xsum"
#: The validation sample's config, and its name in the pair runs' names.
_DEV_DATA = "tier1_xsum_dev"
#: The registered heterogeneous topology the pair runs use.
_TOPOLOGY = "t4_pev_hetero"
_PLANNER, _EXECUTOR, _VERIFIER = HeterogeneousPlannerExecutorVerifier.ROLES
#: Run names, so selection runs are told apart from benchmark cells.
_VERIFIER_RUN = "t4_verifier_selection_aggrefact_xsum"
_RANK_RUN = "t4_pair_selection_tier1_xsum_dev"
#: The headline metric the pairs are ranked by (D-224).
_PAIR_METRIC = "minicheck"
#: Log progress every N items. Affects the log only.
_PROGRESS_EVERY = 100


def _normalized(text: str) -> str:
    """Text with every run of whitespace made one space, for the overlap check."""
    return " ".join(text.split())


def drop_evaluation_articles(
    items: Sequence[dict[str, Any]], evaluation_sources: Collection[str]
) -> tuple[list[tuple[int, dict[str, Any]]], int]:
    """AggreFact items whose article is not one of the evaluation articles (D-224).

    Args:
        items: AggreFact-XSum items with ``document``.
        evaluation_sources: The 500 XSum evaluation articles.

    Returns:
        The kept items with their index in ``items``, and how many were left out. An article is
        an evaluation article when the two texts match exactly after whitespace normalisation.
    """
    held = {_normalized(text) for text in evaluation_sources}
    kept = [(i, item) for i, item in enumerate(items) if _normalized(item["document"]) not in held]
    return kept, len(items) - len(kept)


def choose(
    scores: dict[str, float],
    tokens: dict[str, int],
    difference: Interval | None,
) -> dict[str, Any]:
    """D-224's rule: the top score wins unless the top two are tied; then fewer tokens wins.

    Args:
        scores: Candidate mapped to its score; higher is better.
        tokens: Candidate mapped to its total tokens.
        difference: The top score minus the second's, with its paired bootstrap interval; None
            when there is a single candidate.

    Returns:
        ``ranking`` (best first), ``top_two_difference`` with its interval, ``tied`` (the
        interval includes 0), ``chosen`` and ``chosen_by`` (``score`` or ``fewer_tokens``).
    """
    ranking = sorted(scores, key=lambda name: scores[name], reverse=True)
    tied = difference is not None and difference.low <= 0.0 <= difference.high
    chosen = min(ranking[:2], key=lambda name: tokens[name]) if tied else ranking[0]
    return {
        "ranking": ranking,
        "top_two_difference": None if difference is None else dataclasses.asdict(difference),
        "tied": tied,
        "chosen": chosen,
        "chosen_by": "fewer_tokens" if tied else "score",
    }


def _balanced_accuracy_rows(labels: np.ndarray, predictions: np.ndarray) -> np.ndarray:
    """Balanced accuracy (%) of each row; a class absent from a row is left out of its mean."""
    recalls = []
    for cls in (0, 1):
        present = labels == cls
        hits = (present & (predictions == cls)).sum(axis=1)
        count = present.sum(axis=1)
        recalls.append(np.where(count > 0, hits / np.maximum(count, 1), np.nan))
    return 100.0 * np.nanmean(np.stack(recalls), axis=0)


def verifier_scores(
    labels: Sequence[int],
    predictions: dict[str, list[bool]],
    tokens: dict[str, int],
    bootstrap: PairedBootstrap,
) -> dict[str, Any]:
    """Each backbone's balanced accuracy as the Verifier, and the one D-224's rule chooses.

    Args:
        labels: Human labels, 1 faithful and 0 unfaithful.
        predictions: Backbone mapped to its prediction per item; True is faithful.
        tokens: Backbone mapped to the total tokens its fact splits took.
        bootstrap: The resampling of items for the tie rule (D-115's settings).

    Returns:
        ``verifiers``: per backbone ``selection_score`` (balanced accuracy, %),
        ``rated_faithful_rate`` and ``total_tokens``; and :func:`choose`'s fields.
    """
    gold = np.asarray(labels)
    as_int = {name: np.asarray(p, dtype=int) for name, p in predictions.items()}
    verifiers = {
        name: {
            "selection_score": 100.0 * balanced_accuracy(gold, pred),
            "rated_faithful_rate": float(pred.mean()),
            "total_tokens": tokens[name],
        }
        for name, pred in as_int.items()
    }
    scores = {name: v["selection_score"] for name, v in verifiers.items()}
    difference = None
    if len(scores) > 1:
        first, second = sorted(scores, key=lambda name: scores[name], reverse=True)[:2]
        difference = bootstrap.statistic(
            len(gold),
            lambda idx: (
                _balanced_accuracy_rows(gold[idx], as_int[first][idx])
                - _balanced_accuracy_rows(gold[idx], as_int[second][idx])
            ),
        )
    return {"verifiers": verifiers, **choose(scores, tokens, difference)}


class VerifierSelection:
    """Step 1: every backbone as T4's Verifier on AggreFact-XSum, one backbone at a time.

    Args:
        cfg: A resolved config for the XSum task with T4's serving settings; ``metrics.validation``
            pins AggreFact.
        repo_root: Repository root; registry, ``.env`` and ``results/`` resolve against it.
    """

    #: Server lifecycle. Tests substitute one that launches nothing.
    server_class: type[VLLMServer] = VLLMServer

    def __init__(self, cfg: ExperimentConfig, repo_root: Path) -> None:
        if cfg.data is None or cfg.data.name != _TASK:
            raise ConfigError(f"Verifier selection needs the {_TASK} config")
        self._cfg = dataclasses.replace(cfg, name=_VERIFIER_RUN)
        self._repo_root = repo_root

    def run(
        self,
        backbones: list[str],
        items: list[dict[str, Any]],
        evaluation_sources: Collection[str],
        tool: Any | None = None,
    ) -> Path:
        """Check every kept item with every backbone as the Verifier, and score them.

        Args:
            backbones: Names from ``model_registry.csv``.
            items: AggreFact-XSum items with ``document``, ``claim`` and ``label``.
            evaluation_sources: The 500 XSum evaluation articles; items on them are left out.
            tool: The NLI check; None loads T4's (D-216, D-218) before any server starts, so it
                takes its GPU memory first, as in a T4 run. Tests inject a fake.

        Returns:
            The run directory.
        """
        cfg = self._cfg
        registry = load_model_registry(self._repo_root / cfg.serving.model_registry)
        specs = [select_backbone(registry, name) for name in backbones]
        kept, n_dropped = drop_evaluation_articles(items, evaluation_sources)
        examples = [
            Example(
                id=f"aggrefact_xsum_{i}",
                tier=1,
                task="summarization",
                source=item["document"],
                evidence=item["document"],
                reference=item["claim"],
            )
            for i, item in kept
        ]
        labels = [item["label"] for _, item in kept]
        logger.info(
            "%d AggreFact-XSum items kept, %d on evaluation articles left out", len(kept), n_dropped
        )
        tool = tool if tool is not None else BatchedNLIFactCheckTool()
        agent_cfg = AgentConfig(dataset=_TASK, seed=cfg.run.seed)
        manifest = {
            "backbones": [dataclasses.asdict(spec) for spec in specs],
            "dataset": f"LLM-AggreFact {cfg.metrics.validation.aggrefact_dataset}, test split",
            "n_items": len(items),
            "n_items_on_evaluation_articles": n_dropped,
        }
        with RunDirectory(cfg, self._repo_root, manifest_extra=manifest) as run:
            predictions: dict[str, list[bool]] = {}
            tokens: dict[str, int] = {}
            for spec in specs:
                verifier = Verifier(
                    agent_cfg, get_client(cfg.serving, cfg.sampling, spec), tool=tool
                )
                predictions[spec.name], tokens[spec.name] = self._verify_all(
                    run, spec, verifier, examples, labels
                )
            run.add_summary(
                n_items=len(examples),
                n_items_on_evaluation_articles=n_dropped,
                **verifier_scores(labels, predictions, tokens, PairedBootstrap(BootstrapConfig())),
            )
        return run.path

    def _verify_all(
        self,
        run: RunDirectory,
        spec: BackboneSpec,
        verifier: Verifier,
        examples: list[Example],
        labels: list[int],
    ) -> tuple[list[bool], int]:
        log_path = Path(tempfile.gettempdir()) / f"factagent_vllm_{run.run_id}_{spec.name}.log"
        out: list[bool] = []
        total = 0
        with self.server_class(spec, self._cfg.serving, log_path):
            for index, (example, label) in enumerate(zip(examples, labels, strict=True), 1):
                draft = Message(_EXECUTOR, example.reference, 0, TokenCost.zero(), 0.0)
                report = verifier.act(AgentState(example, (draft,), 0, include_role_preface=False))
                faithful = verifier.is_stop(report)
                out.append(faithful)
                total += report.token_cost.total
                run.metrics.write(
                    {
                        "backbone": spec.name,
                        "example_id": example.id,
                        "label": label,
                        "faithful": int(faithful),
                        "report": report.content,
                        "finish_reason": report.finish_reason,
                        **report.token_cost.as_dict(),
                        "latency_s": report.latency_s,
                    }
                )
                if index % _PROGRESS_EVERY == 0 or index == len(examples):
                    logger.info("%s: %d / %d verified", spec.name, index, len(examples))
        return out, total


def run_pair(
    planner: str,
    executor: str,
    verifier: str,
    overrides: list[str] | None,
    repo_root: Path,
    configs_dir: Path,
) -> Path:
    """Step 2: one T4 run of a Planner and Executor pair on the XSum validation sample.

    The run goes through the benchmark runner exactly as an evaluation run, with
    ``tier1_xsum_dev.yaml`` and ``t4_pev_hetero.yaml``; only its name says ``tier1_xsum_dev``.

    Returns:
        The run directory.

    Raises:
        TopologyError: If the Planner and Executor are one backbone.
        BenchmarkError, ConfigError and the runner's errors: From the run.
    """
    roles = f"{_PLANNER}={planner},{_EXECUTOR}={executor},{_VERIFIER}={verifier}"
    cfg = load_config(
        configs_dir / "data" / f"{_DEV_DATA}.yaml",
        [*(overrides or []), f"topology.role_backbones={roles}"],
        extra_paths=[configs_dir / "topology" / f"{_TOPOLOGY}.yaml"],
    )
    configure_logging(cfg.logging)
    cell = BenchmarkCell(topology=_TOPOLOGY, backbone=executor, task=_TASK)
    return BenchmarkRunner(cfg, repo_root, data_label=_DEV_DATA).run(cell)


def _read_pair(run_dir: Path) -> dict[str, Any]:
    """One pair run's roles, seed, per-article MiniCheck and total tokens.

    Raises:
        ConfigError: If the run is not a finished ``t4_pev_hetero`` run on the validation
            sample with MiniCheck scores.
    """
    try:
        manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
        summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
        resolved = yaml.safe_load((run_dir / "config.resolved.yaml").read_text(encoding="utf-8"))
        with (run_dir / "metrics.csv").open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
    except (OSError, ValueError, yaml.YAMLError) as exc:
        raise ConfigError(f"{run_dir}: cannot read the run ({exc})") from exc
    if manifest.get("cell", {}).get("topology") != _TOPOLOGY:
        raise ConfigError(f"{run_dir} is not a {_TOPOLOGY} run")
    named = str(resolved.get("name", "")).startswith(f"{_TOPOLOGY}_{_DEV_DATA}_")
    if not named or resolved.get("data", {}).get("split") != "validation":
        raise ConfigError(f"{run_dir} did not run on the {_DEV_DATA} validation sample")
    if summary.get("status") != "success":
        raise ConfigError(f"{run_dir} did not finish (status {summary.get('status')!r})")
    if not rows or _PAIR_METRIC not in rows[0]:
        raise ConfigError(f"{run_dir}: metrics.csv has no {_PAIR_METRIC} column")
    roles = {role: spec["name"] for role, spec in manifest["role_backbones"].items()}
    return {
        "run_id": summary["run_id"],
        "roles": roles,
        "seed": summary["seed"],
        "dirty": bool(manifest.get("git", {}).get("dirty")),
        "scores": {row["example_id"]: float(row[_PAIR_METRIC]) for row in rows},
        "total_tokens": int(summary["total_tokens"]),
    }


def rank_pairs(run_dirs: Sequence[Path], bootstrap: PairedBootstrap) -> dict[str, Any]:
    """Step 2's ranking: every pair run's mean MiniCheck, and the pair D-224's rule chooses.

    Candidates are the pairs that leave out the Verifier's backbone, so the three roles run on
    three different models (D-225).

    Args:
        run_dirs: The pair runs, one per Planner and Executor pair.
        bootstrap: The resampling of articles for the tie rule (D-115's settings).

    Returns:
        ``pairs``: per pair (``planner+executor``) its run, roles, ``mean_minicheck`` and
        ``total_tokens``; the shared ``verifier``; and :func:`choose`'s fields.

    Raises:
        ConfigError: If a run is unfit (see ``_read_pair``) or dirty, the runs differ in
            Verifier, seed or articles, a pair uses the Verifier's backbone, or a pair appears
            twice.
    """
    runs = [_read_pair(Path(path)) for path in run_dirs]
    if not runs:
        raise ConfigError("no pair runs given")
    dirty = [run["run_id"] for run in runs if run["dirty"]]
    if dirty:
        raise ConfigError(f"dirty runs cannot be used: {dirty}")
    if len({run["roles"][_VERIFIER] for run in runs}) != 1:
        raise ConfigError("the pair runs must share one Verifier (D-224 step 1)")
    shared = [run["run_id"] for run in runs if len(set(run["roles"].values())) != len(run["roles"])]
    if shared:
        raise ConfigError(f"pairs must leave out the Verifier's backbone (D-225): {shared}")
    if len({run["seed"] for run in runs}) != 1:
        raise ConfigError("the pair runs must share one seed")
    if len({frozenset(run["scores"]) for run in runs}) != 1:
        raise ConfigError("the pair runs must cover the same articles")
    pairs: dict[str, dict[str, Any]] = {}
    for run in runs:
        name = f"{run['roles'][_PLANNER]}+{run['roles'][_EXECUTOR]}"
        if name in pairs:
            raise ConfigError(f"pair {name} is given twice")
        pairs[name] = run
    ids = sorted(runs[0]["scores"])
    per_article = {name: np.array([run["scores"][i] for i in ids]) for name, run in pairs.items()}
    scores = {name: float(values.mean()) for name, values in per_article.items()}
    tokens = {name: run["total_tokens"] for name, run in pairs.items()}
    difference = None
    if len(scores) > 1:
        first, second = sorted(scores, key=lambda name: scores[name], reverse=True)[:2]
        difference = bootstrap.mean(per_article[first] - per_article[second])
    return {
        "pairs": {
            name: {
                "run_id": run["run_id"],
                "planner": run["roles"][_PLANNER],
                "executor": run["roles"][_EXECUTOR],
                "mean_minicheck": scores[name],
                "total_tokens": tokens[name],
            }
            for name, run in pairs.items()
        },
        "verifier": runs[0]["roles"][_VERIFIER],
        "n_articles": len(ids),
        **choose(scores, tokens, difference),
    }


def _rank(run_dirs: list[Path], cfg: ExperimentConfig, repo_root: Path) -> Path:
    """Rank the pair runs and record the ranking as its own run."""
    result = rank_pairs(run_dirs, PairedBootstrap(BootstrapConfig()))
    named = dataclasses.replace(cfg, name=_RANK_RUN)
    manifest = {"pair_runs": [str(path) for path in run_dirs]}
    with RunDirectory(named, repo_root, manifest_extra=manifest) as run:
        for name, pair in result["pairs"].items():
            run.metrics.write({"pair": name, **pair})
        run.add_summary(**result)
    return run.path


def _evaluation_sources(configs_dir: Path, overrides: list[str] | None) -> list[str]:
    """The 500 XSum evaluation articles, from the frozen sample (D-006)."""
    cfg = load_config(configs_dir / "data" / f"{_TASK}.yaml", overrides)
    if cfg.data is None:
        raise ConfigError(f"{_TASK}.yaml defines no data group")
    adapter = DATASETS.build(cfg.data.name, cfg.data)
    return [adapter.as_example(row).source for row in adapter.build()]


def main(argv: list[str] | None, repo_root: Path, configs_dir: Path) -> int:
    """Command-line wrapper for the three steps; see the module docstring.

    Args:
        argv: Arguments, excluding the program name.
        repo_root: Repository root.
        configs_dir: ``src/configs``.

    Returns:
        0 on success, 1 on failure.
    """
    parser = argparse.ArgumentParser(description="Choose heterogeneous T4's roles (D-224).")
    commands = parser.add_subparsers(dest="command", required=True)
    step1 = commands.add_parser("verifier", help="step 1: each backbone as the Verifier")
    step1.add_argument("--backbone", dest="backbones", action="append", required=True)
    step2 = commands.add_parser("pair", help="step 2: one Planner and Executor pair")
    step2.add_argument("--planner", required=True)
    step2.add_argument("--executor", required=True)
    step2.add_argument("--verifier", required=True)
    ranking = commands.add_parser("rank", help="step 2: rank the pair runs")
    ranking.add_argument("--run", dest="runs", action="append", required=True, type=Path)
    for command in (step1, step2, ranking):
        command.add_argument("--set", dest="overrides", action="append", help="key.path=value")
    args = parser.parse_args(argv)
    try:
        if args.command == "pair":
            path = run_pair(
                args.planner, args.executor, args.verifier, args.overrides, repo_root, configs_dir
            )
        else:
            cfg = load_config(
                configs_dir / "data" / f"{_TASK}.yaml",
                args.overrides,
                extra_paths=[configs_dir / "topology" / f"{_TOPOLOGY}.yaml"],
            )
            configure_logging(cfg.logging)
            if args.command == "rank":
                path = _rank(args.runs, cfg, repo_root)
            else:
                # The registry's gated backbones and AggreFact both need the .env token.
                load_env_file(repo_root / cfg.serving.env_file)
                items = load_aggrefact(cfg.metrics.validation)
                sources = _evaluation_sources(configs_dir, args.overrides)
                path = VerifierSelection(cfg, repo_root).run(args.backbones, items, sources)
    except (
        AgentError,
        AnalysisError,
        BenchmarkError,
        ConfigError,
        DatasetError,
        EnvFileError,
        MetricError,
        ModelRegistryError,
        RegistryError,
        ServingError,
        TopologyError,
    ) as exc:
        logger.error("T4 role selection did not complete: %s", exc)
        return 1
    logger.info("T4 role selection written to %s", path)
    return 0
