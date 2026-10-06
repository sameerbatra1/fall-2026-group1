"""Run benchmark cells end to end: generate, score, and write one ``results/<run_id>/`` per cell.

A cell is one (topology, backbone, task) at the seed in ``run.seed``. Generation and scoring are
separate phases because vLLM and the scorer models do not fit on one 24 GiB GPU together: every
output is generated while the server runs, the server is stopped, and each metric then loads,
scores and is freed in turn. Rows are written to ``metrics.csv`` once every output is scored.

    python3 src/run_benchmark.py --topology t0_single_agent --backbone qwen2.5-7b-instruct \\
        --task tier1_xsum --set run.owner=sameer --set run.seed=0
"""

from __future__ import annotations

import argparse
import dataclasses
import gc
import itertools
import math
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

from ..agents import AgentError
from ..config import (
    AgentConfig,
    ConfigError,
    ExperimentConfig,
    LoggingConfig,
    ServingConfig,
    load_config,
    load_group,
)
from ..datasets import DatasetError
from ..env import EnvFileError, load_env_file
from ..logging_utils import configure_logging, get_logger
from ..metrics import MetricError
from ..registry import AGENTS, DATASETS, METRICS, TOPOLOGIES, RegistryError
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
from ..types import Example, Message, TopologyResult

__all__ = ["BenchmarkCell", "BenchmarkError", "BenchmarkRunner", "main"]

logger = get_logger(__name__)

#: Log generation progress every N examples. Affects the log only.
_PROGRESS_EVERY = 50

#: Selector value meaning every available name.
_ALL = "all"


class BenchmarkError(ValueError):
    """Raised when a cell cannot run as requested."""


#: Failures that end one cell but let the remaining cells run.
_CELL_ERRORS = (
    AgentError,
    BenchmarkError,
    ConfigError,
    DatasetError,
    EnvFileError,
    MetricError,
    ModelRegistryError,
    RegistryError,
    ServingError,
    TopologyError,
)


@dataclass(frozen=True, slots=True)
class BenchmarkCell:
    """One (topology, backbone, task) combination; the seed comes from ``run.seed``.

    Attributes:
        topology: Registered topology name.
        backbone: Name from ``model_registry.csv``.
        task: Registered dataset name; its config is ``src/configs/data/<task>.yaml``.
    """

    topology: str
    backbone: str
    task: str


class BenchmarkRunner:
    """Runs cells for one resolved config.

    Args:
        cfg: The resolved experiment config, including ``data``.
        repo_root: Repository root; registry, ``.env`` and ``results/`` resolve against it.
    """

    #: Server lifecycle for generation. Tests substitute one that launches nothing.
    server_class: ClassVar[type[VLLMServer]] = VLLMServer

    def __init__(self, cfg: ExperimentConfig, repo_root: Path) -> None:
        self._cfg = cfg
        self._repo_root = repo_root

    def run(self, cell: BenchmarkCell) -> Path:
        """Generate, score and record one cell.

        Args:
            cell: What to run.

        Returns:
            The run directory written.

        Raises:
            BenchmarkError: If the config does not match the cell or the metric suite is invalid.
            RegistryError, DatasetError, ModelRegistryError, ServingError, MetricError: From the
                component that failed. The run directory still records the failure.
        """
        cfg = self._cfg
        if cfg.data is None or cfg.data.name != cell.task:
            raise BenchmarkError(f"config data group must be task {cell.task!r}")
        suite = cfg.metrics.suite
        if not suite or len(set(suite)) != len(suite):
            raise BenchmarkError(f"metrics.suite must be non-empty and unique, got {suite}")
        metric_classes = [METRICS.get(name) for name in suite]

        load_env_file(self._repo_root / cfg.serving.env_file)
        registry = load_model_registry(self._repo_root / cfg.serving.model_registry)
        backbone = select_backbone(registry, cell.backbone)
        topology_cfg = dataclasses.replace(cfg.topology, name=cell.topology)
        topology = TOPOLOGIES.build(cell.topology, topology_cfg)
        client = get_client(cfg.serving, cfg.sampling, backbone)
        agent_cfg = AgentConfig(dataset=cfg.data.name, seed=cfg.run.seed)
        agents = {role: AGENTS.build(role, agent_cfg, client) for role in topology.ROLES}
        adapter = DATASETS.build(cfg.data.name, cfg.data)
        examples = [adapter.as_example(row) for row in adapter.build()]

        manifest = {
            "cell": dataclasses.asdict(cell),
            "backbone": dataclasses.asdict(backbone),
            "prompt_templates": {
                role: dict(agent.prompt_templates) for role, agent in agents.items()
            },
            "metric_suite": list(suite),
            "metric_keys": [key for cls in metric_classes for key in cls.KEYS],
            "n_examples": len(examples),
        }
        named = dataclasses.replace(
            cfg, name=f"{cell.topology}_{cell.task}_{cell.backbone}", topology=topology_cfg
        )
        with RunDirectory(named, self._repo_root, manifest_extra=manifest) as run:
            results = self._generate(run.run_id, backbone, topology, agents, examples)
            scores = self._score(results, examples)
            for example, result, row_scores in zip(examples, results, scores, strict=True):
                final = _output_message(result)
                run.record_result(
                    result,
                    example_id=example.id,
                    source_words=example.source_words,
                    finish_reason=final.finish_reason,
                    hit_length_cap=final.finish_reason == "length",
                    blank_output=not result.output.strip(),
                    **row_scores,
                )
            run.add_summary(**self._summarize(results, scores))
        return run.path

    def _generate(
        self,
        run_id: str,
        backbone: BackboneSpec,
        topology: Any,
        agents: dict[str, Any],
        examples: list[Example],
    ) -> list[TopologyResult]:
        log_path = Path(tempfile.gettempdir()) / f"factagent_vllm_{run_id}.log"
        results: list[TopologyResult] = []
        with self.server_class(backbone, self._cfg.serving, log_path):
            for index, example in enumerate(examples, start=1):
                results.append(topology.run(example, agents))
                if index % _PROGRESS_EVERY == 0 or index == len(examples):
                    logger.info("generated %d / %d", index, len(examples))
        return results

    def _score(
        self, results: list[TopologyResult], examples: list[Example]
    ) -> list[dict[str, float | None]]:
        rows: list[dict[str, float | None]] = [{} for _ in results]
        scored = [i for i, result in enumerate(results) if result.output.strip()]
        if len(scored) < len(results):
            logger.warning(
                "%d blank output(s) recorded as generation failures and not scored",
                len(results) - len(scored),
            )
        predictions = [results[i].output for i in scored]
        references = [examples[i].reference for i in scored]
        evidence = [examples[i].evidence for i in scored]
        for name in self._cfg.metrics.suite:
            keys = METRICS.get(name).KEYS
            for row in rows:
                row.update(dict.fromkeys(keys))
            if not scored:
                continue
            logger.info("scoring %d outputs with %s", len(scored), name)
            metric = METRICS.build(name, self._cfg.metrics)
            for index, values in zip(
                scored, metric.score(predictions, references, evidence), strict=True
            ):
                rows[index].update(values)
            del metric
            _release_gpu_memory()
        return rows

    @staticmethod
    def _summarize(
        results: list[TopologyResult], scores: list[dict[str, float | None]]
    ) -> dict[str, Any]:
        n = len(results)
        keys = list(scores[0]) if scores else []
        means = {}
        for key in keys:
            values = [row[key] for row in scores if row[key] is not None]
            means[key] = math.fsum(values) / len(values) if values else None
        return {
            "n_examples": n,
            "n_blank_outputs": sum(not r.output.strip() for r in results),
            "length_cap_rate": sum(_output_message(r).finish_reason == "length" for r in results)
            / n,
            "prompt_tokens": sum(r.token_cost.prompt_tokens for r in results),
            "completion_tokens": sum(r.token_cost.completion_tokens for r in results),
            "total_tokens": sum(r.token_cost.total for r in results),
            "generation_wall_clock_s": math.fsum(r.wall_clock_s for r in results),
            "mean_example_wall_clock_s": math.fsum(r.wall_clock_s for r in results) / n,
            "metric_means": means,
        }


def _output_message(result: TopologyResult) -> Message:
    """The message that produced ``result.output``: the latest one whose text it is.

    Not simply the last message, since a topology may end on a message that is not the output,
    such as T1's NONE feedback (D-051). Falls back to the last message if none matches.
    """
    return next((m for m in reversed(result.trace) if m.content == result.output), result.trace[-1])


def _release_gpu_memory() -> None:
    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _expand(value: str, available: tuple[str, ...], kind: str) -> list[str]:
    if value == _ALL:
        return list(available)
    if value not in available:
        raise BenchmarkError(f"unknown {kind} {value!r}; available: {', '.join(available)}")
    return [value]


def main(argv: list[str] | None, repo_root: Path, configs_dir: Path) -> int:
    """Command-line wrapper: expand the three selectors and run every cell in turn.

    Args:
        argv: Arguments, excluding the program name.
        repo_root: Repository root.
        configs_dir: ``src/configs``; a task's config is ``data/<task>.yaml`` inside it.

    Returns:
        0 when every cell finished, 1 when any failed. Each failed cell still writes its run
        directory with the error recorded.
    """
    parser = argparse.ArgumentParser(description="Run benchmark cells and write results/.")
    parser.add_argument("--topology", required=True, help="topology name, or 'all'")
    parser.add_argument("--backbone", required=True, help="model_registry.csv name, or 'all'")
    parser.add_argument("--task", required=True, help="dataset name, or 'all'")
    parser.add_argument("--set", dest="overrides", action="append", help="key.path=value")
    args = parser.parse_args(argv)
    base = configs_dir / "base.yaml"
    try:
        configure_logging(load_group(base, "logging", LoggingConfig, args.overrides))
        serving = load_group(base, "serving", ServingConfig, args.overrides)
        backbones = tuple(load_model_registry(repo_root / serving.model_registry))
        tasks = tuple(n for n in DATASETS.names() if (configs_dir / "data" / f"{n}.yaml").is_file())
        cells = [
            BenchmarkCell(topology=t, backbone=b, task=k)
            for k, t, b in itertools.product(
                _expand(args.task, tasks, "task"),
                _expand(args.topology, TOPOLOGIES.names(), "topology"),
                _expand(args.backbone, backbones, "backbone"),
            )
        ]
    except (BenchmarkError, ConfigError, ModelRegistryError) as exc:
        logger.error("benchmark not started: %s", exc)
        return 1

    failures = 0
    for cell in cells:
        try:
            cfg = load_config(configs_dir / "data" / f"{cell.task}.yaml", args.overrides)
            configure_logging(cfg.logging)
            path = BenchmarkRunner(cfg, repo_root).run(cell)
            configure_logging(cfg.logging)
            logger.info("cell %s finished: %s", cell, path)
        except _CELL_ERRORS as exc:
            configure_logging(load_group(base, "logging", LoggingConfig, args.overrides))
            logger.error("cell %s failed: %s", cell, exc)
            failures += 1
    return 1 if failures else 0
