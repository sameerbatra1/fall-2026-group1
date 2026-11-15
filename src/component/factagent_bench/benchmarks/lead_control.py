"""The Lead-1 control: finished runs compared with each article's first sentence (D-208).

Two of the three 50-pass T6 edits rewrote the instruction the model reads into "copy a sentence
from the article", and a copied sentence is supported by the article almost by construction. This
tool scores the plainest copy, each article's first sentence (Lead-1), with the metrics the
source runs used, and compares any set of finished runs with it and with each other. Nothing is
generated; the metrics load only when a comparison names ``lead1``.

    python3 src/score_lead_control.py --config src/configs/analysis/lead1_t6_xsum.yaml \
        --set run.owner=sameer

Every arm's scores are the ones its runs recorded; an article's scores are averaged over the
arm's runs (seeds) first. Writes one ``results/<run_id>/``: a row per (arm, article) in
``metrics.csv`` with the arm's mean scores, and the Lead-1 text in ``output``; and in
``summary.json``:

- ``means``: each arm's mean per metric key, over articles;
- ``comparisons``: per ``<arm>_minus_<against>`` and key, the mean per-article difference with
  its D-115 bootstrap interval and the number of articles both sides have;
- ``interactions``: per ``interaction_<first>_<second>`` and key, the mean per-article
  ``both - first - second + neither`` with its interval (D-209); empty when none is configured;
- ``counts``: each arm's runs and articles, and the articles with no Lead-1 sentence.
"""

from __future__ import annotations

import argparse
import dataclasses
import math
from collections import defaultdict
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from ..analysis.bootstrap import AnalysisError, PairedBootstrap
from ..analysis.sources import read_source_run
from ..config import LEAD1, ConfigError, ExperimentConfig, load_config
from ..env import EnvFileError, load_env_file
from ..logging_utils import configure_logging, get_logger
from ..metrics import MetricError
from ..registry import DATASETS, METRICS, RegistryError
from ..run import RunDirectory
from .rescoring import article_interval, check_source, score_texts

__all__ = ["LeadControl", "lead_sentence", "main"]

logger = get_logger(__name__)

#: Splits a text into sentences.
SentenceSplitter = Callable[[str], Sequence[str]]


def lead_sentence(text: str, split_sentences: SentenceSplitter) -> str | None:
    """The first non-blank sentence of ``text``, stripped; None if it has none.

    Args:
        text: The article.
        split_sentences: The sentence splitter.

    Returns:
        The Lead-1 summary, or None for an article with no sentence.
    """
    for sentence in split_sentences(text):
        if sentence.strip():
            return sentence.strip()
    return None


def _nltk_sentences(text: str) -> list[str]:
    import nltk

    return nltk.tokenize.sent_tokenize(text)


class LeadControl:
    """Compare finished runs with each other and with each article's first sentence.

    Args:
        cfg: A config with a ``lead_control`` section; its ``run`` and ``logging`` sections are
            used. The articles and metric settings come from the first arm's first run.
        repo_root: Repository root; ``results/`` resolves against it.
        split_sentences: Sentence splitter for Lead-1; NLTK's ``sent_tokenize`` when None.
    """

    def __init__(
        self,
        cfg: ExperimentConfig,
        repo_root: Path,
        split_sentences: SentenceSplitter | None = None,
    ) -> None:
        if cfg.lead_control is None:
            raise ConfigError("the config has no lead_control section")
        self._cfg = cfg
        self._lead = cfg.lead_control
        self._repo_root = repo_root
        self._split = split_sentences or _nltk_sentences

    def run(self) -> Path:
        """Read every arm, score Lead-1 if a comparison needs it, and write the run directory.

        Returns:
            The run directory.

        Raises:
            ConfigError: If a run differs from the first in articles or metric settings, did not
                succeed, or an arm has two runs with the same seed.
            AnalysisError: If a run is dirty or its ``metrics.csv`` lacks a metric key.
        """
        root = self._repo_root / self._cfg.run.output_root
        first = load_config(root / self._lead.arms[0].runs[0] / "config.resolved.yaml")
        if first.data is None:
            raise ConfigError(f"{self._lead.arms[0].runs[0]} has no data section")
        keys = [key for name in self._lead.metrics for key in METRICS.get(name).KEYS]
        sources, scores = self._read_arms(root, first, keys)
        cfg = dataclasses.replace(
            first,
            name=self._cfg.name,
            run=self._cfg.run,
            logging=self._cfg.logging,
            topology=None,
            lead_control=self._lead,
        )
        adapter = DATASETS.build(cfg.data.name, cfg.data)
        examples = {e.id: e for e in (adapter.as_example(row) for row in adapter.build())}
        leads: dict[str, str] = {}
        blank: list[str] = []
        manifest = {"source_runs": sources}
        with RunDirectory(cfg, self._repo_root, manifest_extra=manifest) as run:
            if self._lead.scores_lead1:
                leads, blank = self._lead_texts(examples)
                scores[LEAD1] = self._score_leads(cfg, leads, examples)
            for arm, by_article in scores.items():
                for example_id, row in sorted(by_article.items()):
                    run.metrics.write(
                        {"arm": arm, "example_id": example_id, "output": leads.get(example_id, "")}
                        | {key: row.get(key) for key in keys}
                    )
            run.add_summary(
                **self._compare(scores, keys),
                counts=self._counts(scores) | {"lead1_without_sentence": len(blank)},
            )
        return run.path

    def _read_arms(
        self, root: Path, first: ExperimentConfig, keys: list[str]
    ) -> tuple[list[dict[str, Any]], dict[str, dict[str, dict[str, float]]]]:
        """Each run's record, and each arm's per-article scores averaged over its runs."""
        sources: list[dict[str, Any]] = []
        scores: dict[str, dict[str, dict[str, float]]] = {}
        for arm in self._lead.arms:
            seeds: list[int] = []
            per_article: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
            for run_id in arm.runs:
                record, seed = check_source(root / run_id, first)
                seeds.append(seed)
                sources.append(record | {"arm": arm.name, "seed": seed})
                for example_id, row in read_source_run(root / run_id, keys).scores.items():
                    for key, value in row.items():
                        if math.isfinite(value):
                            per_article[example_id][key].append(value)
            if len(set(seeds)) != len(seeds):
                raise ConfigError(f"lead_control arm {arm.name!r} has two runs with one seed")
            scores[arm.name] = {
                example_id: {key: math.fsum(v) / len(v) for key, v in row.items()}
                for example_id, row in per_article.items()
            }
        return sources, scores

    def _lead_texts(self, examples: dict[str, Any]) -> tuple[dict[str, str], list[str]]:
        """Each article's first sentence, and the articles that have none."""
        leads, blank = {}, []
        for example_id, example in sorted(examples.items()):
            text = lead_sentence(example.source, self._split)
            if text is None:
                blank.append(example_id)
            else:
                leads[example_id] = text
        return leads, blank

    def _score_leads(
        self, cfg: ExperimentConfig, leads: dict[str, str], examples: dict[str, Any]
    ) -> dict[str, dict[str, float]]:
        ids = sorted(leads)
        _, rows = score_texts(
            self._lead.metrics, cfg.metrics, [leads[i] for i in ids], [examples[i] for i in ids]
        )
        return {
            example_id: {k: v for k, v in row.items() if v is not None}
            for example_id, row in zip(ids, rows, strict=True)
        }

    def _compare(
        self, scores: dict[str, dict[str, dict[str, float]]], keys: list[str]
    ) -> dict[str, Any]:
        """Each arm's means and every configured comparison, per key."""
        bootstrap = PairedBootstrap(self._lead.bootstrap)
        means = {
            arm: {key: _mean(row.get(key) for row in by_article.values()) for key in keys}
            for arm, by_article in scores.items()
        }
        comparisons: dict[str, Any] = {}
        for comparison in self._lead.comparisons:
            a, b = scores[comparison.arm], scores[comparison.against]
            common = sorted(set(a) & set(b))
            comparisons[f"{comparison.arm}_minus_{comparison.against}"] = {
                key: article_interval(
                    [(i, _diff(a[i].get(key), b[i].get(key))) for i in common], bootstrap
                )
                for key in keys
                if any(key in a[i] and key in b[i] for i in common)
            }
        interactions: dict[str, Any] = {}
        for interaction in self._lead.interactions:
            arms = [
                scores[interaction.both],
                scores[interaction.first],
                scores[interaction.second],
                scores[interaction.neither],
            ]
            common = sorted(set.intersection(*(set(arm) for arm in arms)))
            interactions[interaction.name] = {
                key: article_interval(
                    [(i, _interaction([arm[i].get(key) for arm in arms])) for i in common],
                    bootstrap,
                )
                for key in keys
                if any(all(key in arm[i] for arm in arms) for i in common)
            }
        return {"means": means, "comparisons": comparisons, "interactions": interactions}

    def _counts(self, scores: dict[str, dict[str, dict[str, float]]]) -> dict[str, Any]:
        runs = {arm.name: len(arm.runs) for arm in self._lead.arms}
        return {
            arm: {"runs": runs.get(arm, 0), "articles": len(by_article)}
            for arm, by_article in scores.items()
        }


def _diff(x: float | None, y: float | None) -> float | None:
    return None if x is None or y is None else x - y


def _interaction(values: list[float | None]) -> float | None:
    """``both - first - second + neither``, or None if any is missing."""
    if any(v is None for v in values):
        return None
    both, first, second, neither = values
    return both - first - second + neither


def _mean(values: Any) -> float | None:
    present = [v for v in values if v is not None]
    return math.fsum(present) / len(present) if present else None


def main(argv: list[str] | None, repo_root: Path) -> int:
    """Command-line wrapper: run the Lead-1 control the config describes.

    Args:
        argv: Arguments, excluding the program name.
        repo_root: Repository root.

    Returns:
        0 on success, 1 on failure.
    """
    parser = argparse.ArgumentParser(description="Compare finished runs with Lead-1.")
    parser.add_argument("--config", required=True, help="a config with a lead_control section")
    parser.add_argument("--set", dest="overrides", action="append", help="key.path=value")
    args = parser.parse_args(argv)
    try:
        cfg = load_config(repo_root / args.config, args.overrides)
        configure_logging(cfg.logging)
        load_env_file(repo_root / cfg.serving.env_file)
        path = LeadControl(cfg, repo_root).run()
    except (AnalysisError, ConfigError, EnvFileError, MetricError, RegistryError) as exc:
        logger.error("the Lead-1 control did not complete: %s", exc)
        return 1
    logger.info("Lead-1 control written to %s", path)
    return 0
