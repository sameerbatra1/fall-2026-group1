"""Choose T3's judge: each backbone answers T3's judge question on AggreFact-XSum (D-174).

Every backbone is served alone, exactly as in a benchmark run, and the ``judge`` role asks its
Yes/No question (``xsum_judge@v1``) about every AggreFact-XSum summary. Its answers are scored
against the human labels with balanced accuracy, and the backbone that scores highest is the
recommended judge. AggreFact-XSum is human-labelled data separate from the 500 evaluation
articles, so choosing the judge never looks at a T3 result.

An unreadable reply counts as wrong in ``selection_score``: in T3 it would not pick a summary.

    python3 src/select_judge.py --backbone qwen2.5-7b-instruct --backbone \
        mistral-7b-instruct-v0.3 --backbone llama-3.1-8b-instruct --set run.owner=sameer

Writes one ``results/<run_id>/`` with a row per (backbone, item) and the scores in
``summary.json``.
"""

from __future__ import annotations

import argparse
import dataclasses
import tempfile
from pathlib import Path
from typing import Any

from ..agents import AgentError, Judge
from ..config import AgentConfig, ConfigError, ExperimentConfig, load_config
from ..env import EnvFileError, load_env_file
from ..logging_utils import configure_logging, get_logger
from ..metrics import MetricError
from ..metrics.validation import balanced_accuracy, load_aggrefact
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
from ..types import AgentState, Example, Message, TokenCost

__all__ = ["JudgeSelection", "main", "selection_scores"]

logger = get_logger(__name__)

#: Task whose judge template is asked; T3 runs on XSum (D-174).
_TASK = "tier1_xsum"
#: Name of the run directory's config, so the run is told apart from benchmark cells.
_RUN_NAME = "judge_selection_aggrefact_xsum"
#: Role the AggreFact summary is handed to the judge under; any non-judge role would do.
_SUMMARY_ROLE = "summary"
#: Log progress every N items. Affects the log only.
_PROGRESS_EVERY = 100


class JudgeSelection:
    """Ask every backbone the judge question on AggreFact-XSum and score the answers.

    Args:
        cfg: A resolved config for the XSum task; ``metrics.validation`` pins AggreFact.
        repo_root: Repository root; registry, ``.env`` and ``results/`` resolve against it.
    """

    #: Server lifecycle. Tests substitute one that launches nothing.
    server_class: type[VLLMServer] = VLLMServer

    def __init__(self, cfg: ExperimentConfig, repo_root: Path) -> None:
        if cfg.data is None or cfg.data.name != _TASK:
            raise ConfigError(f"judge selection needs the {_TASK} config")
        self._cfg = dataclasses.replace(cfg, name=_RUN_NAME)
        self._repo_root = repo_root

    def run(self, backbones: list[str], items: list[dict[str, Any]]) -> Path:
        """Judge every item with every backbone, one backbone on the GPU at a time.

        Args:
            backbones: Names from ``model_registry.csv``.
            items: AggreFact-XSum items with ``document``, ``claim`` and ``label``.

        Returns:
            The run directory.
        """
        cfg = self._cfg
        registry = load_model_registry(self._repo_root / cfg.serving.model_registry)
        specs = [select_backbone(registry, name) for name in backbones]
        examples = [
            Example(
                id=f"aggrefact_xsum_{i}",
                tier=1,
                task="summarization",
                source=item["document"],
                evidence=item["document"],
                reference=item["claim"],
            )
            for i, item in enumerate(items)
        ]
        labels = [item["label"] for item in items]
        agent_cfg = AgentConfig(dataset=_TASK, seed=cfg.run.seed)
        manifest = {
            "backbones": [dataclasses.asdict(spec) for spec in specs],
            "dataset": f"LLM-AggreFact {cfg.metrics.validation.aggrefact_dataset}, test split",
            "n_items": len(items),
        }
        with RunDirectory(cfg, self._repo_root, manifest_extra=manifest) as run:
            verdicts: dict[str, list[bool | None]] = {}
            for spec in specs:
                verdicts[spec.name] = self._judge_all(run, spec, agent_cfg, examples, labels)
            run.add_summary(**selection_scores(labels, verdicts))
        return run.path

    def _judge_all(
        self,
        run: RunDirectory,
        spec: BackboneSpec,
        agent_cfg: AgentConfig,
        examples: list[Example],
        labels: list[int],
    ) -> list[bool | None]:
        log_path = Path(tempfile.gettempdir()) / f"factagent_vllm_{run.run_id}_{spec.name}.log"
        judge = Judge(agent_cfg, get_client(self._cfg.serving, self._cfg.sampling, spec))
        out: list[bool | None] = []
        with self.server_class(spec, self._cfg.serving, log_path):
            for index, (example, label) in enumerate(zip(examples, labels, strict=True), 1):
                summary = Message(_SUMMARY_ROLE, example.reference, 0, TokenCost.zero(), 0.0)
                reply = judge.act(AgentState(example, (summary,), 0, include_role_preface=False))
                verdict = judge.verdict(reply)
                out.append(verdict)
                run.metrics.write(
                    {
                        "backbone": spec.name,
                        "example_id": example.id,
                        "label": label,
                        "verdict": None if verdict is None else int(verdict),
                        "reply": reply.content,
                        "finish_reason": reply.finish_reason,
                        **reply.token_cost.as_dict(),
                        "latency_s": reply.latency_s,
                    }
                )
                if index % _PROGRESS_EVERY == 0 or index == len(examples):
                    logger.info("%s: %d / %d judged", spec.name, index, len(examples))
        return out


def selection_scores(labels: list[int], verdicts: dict[str, list[bool | None]]) -> dict[str, Any]:
    """Each backbone's scores, and the backbone with the highest ``selection_score``.

    Args:
        labels: Human labels, 1 faithful and 0 unfaithful.
        verdicts: Backbone name mapped to its verdict per item; None is an unreadable reply.

    Returns:
        ``judges``: per backbone, ``selection_score`` (balanced accuracy with an unreadable reply
        counted wrong), ``balanced_accuracy_readable`` (over readable replies only),
        ``unreadable_rate`` and ``rated_faithful_rate``; and ``recommended_judge``.
    """
    judges: dict[str, dict[str, float | None]] = {}
    for name, answers in verdicts.items():
        scored = [int(v) if v is not None else 1 - y for y, v in zip(labels, answers, strict=True)]
        readable = [(y, int(v)) for y, v in zip(labels, answers, strict=True) if v is not None]
        judges[name] = {
            "selection_score": 100.0 * balanced_accuracy(labels, scored),
            "balanced_accuracy_readable": (
                100.0 * balanced_accuracy([y for y, _ in readable], [p for _, p in readable])
                if readable
                else None
            ),
            "unreadable_rate": sum(v is None for v in answers) / len(answers),
            "rated_faithful_rate": sum(v is True for v in answers) / len(answers),
        }
    best = max(judges, key=lambda name: judges[name]["selection_score"] or 0.0)
    return {"judges": judges, "recommended_judge": best}


def main(argv: list[str] | None, repo_root: Path, configs_dir: Path) -> int:
    """Command-line wrapper: judge AggreFact-XSum with each backbone and write the run.

    Args:
        argv: Arguments, excluding the program name.
        repo_root: Repository root.
        configs_dir: ``src/configs``.

    Returns:
        0 on success, 1 on failure.
    """
    parser = argparse.ArgumentParser(description="Choose T3's judge on AggreFact-XSum.")
    parser.add_argument(
        "--backbone",
        dest="backbones",
        action="append",
        required=True,
        help="model_registry.csv name; repeat once per candidate judge",
    )
    parser.add_argument("--set", dest="overrides", action="append", help="key.path=value")
    args = parser.parse_args(argv)
    try:
        cfg = load_config(configs_dir / "data" / f"{_TASK}.yaml", args.overrides)
        configure_logging(cfg.logging)
        # The registry's backbones and the gated AggreFact file both need the .env token.
        load_env_file(repo_root / cfg.serving.env_file)
        items = load_aggrefact(cfg.metrics.validation)
        path = JudgeSelection(cfg, repo_root).run(args.backbones, items)
    except (
        AgentError,
        ConfigError,
        EnvFileError,
        MetricError,
        ModelRegistryError,
        ServingError,
    ) as exc:
        logger.error("judge selection did not complete: %s", exc)
        return 1
    logger.info("judge selection written to %s", path)
    return 0
