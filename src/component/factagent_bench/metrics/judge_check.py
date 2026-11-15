"""The ground-truth check (D-172): Claude labels a sample of finished XSum outputs.

Reads the outputs of finished runs, generating nothing, and has every labeler in
``metrics.claude_judge.models`` label each sampled output against its article. The articles are a
stratified draw of ``sample_size`` from the frozen evaluation sample; every source run contributes
its output for each of them. Outputs are labelled in a shuffled order, and the labeler sees the
article and the summary only.

Usage, after the D-172 pilot (bills Amazon Bedrock)::

    python -m factagent_bench.metrics.judge_check \\
        --config src/configs/metrics/xsum_ground_truth.yaml --set run.owner=sameer \\
        --runs results/<run id> ...

The check writes an ordinary ``results/<run_id>/``: one row per labelled output in
``metrics.csv``, the agreement and judge statistics in ``summary.json``, and ``human_review.csv``,
which lists every output the labelers disagree on or could not label, without its topology or
backbone, for a human to label. The source runs are named in the manifest with the SHA-256 of each
``metrics.csv`` read.

A source run is identified by its topology, plus its prompt template when it used one other than
the default (D-211): T0 with a different instruction is a system of its own. With
``metrics.claude_judge.remove_openings`` set, a meta opening ("The article discusses") is removed
from each summary before it is labelled, as D-207 removes T6's frame; each row records the opening
removed and its claim counts.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from ..config import ExperimentConfig, LoggingConfig, load_config
from ..logging_utils import configure_logging, get_logger
from ..registry import DATASETS
from ..run import RunDirectory
from ..seeding import make_sampling_rng
from .claude_judge import ClaudeJudge, JudgeResult
from .validation import balanced_accuracy, roc_auc

__all__ = [
    "JudgeCheck",
    "JudgeCheckError",
    "SourceOutput",
    "SourceRun",
    "cohen_kappa",
    "draw_articles",
    "label_key",
    "main",
    "read_source_run",
    "remove_opening",
    "summarize",
]

logger = get_logger(__name__)

#: The task every source run must be.
_TASK = "tier1_xsum"
#: Judge scores the source runs recorded, compared against the labels.
_JUDGES = ("minicheck", "alignscore")


class JudgeCheckError(RuntimeError):
    """A source run cannot be read, or does not match the check's dataset."""


@dataclass(frozen=True, slots=True)
class SourceOutput:
    """One output with the judge scores its run recorded."""

    example_id: str
    output: str
    minicheck: float
    alignscore: float


@dataclass(frozen=True, slots=True)
class SourceRun:
    """A finished XSum run read from its directory."""

    run_id: str
    topology: str
    backbone: str
    seed: int
    metrics_sha256: str
    outputs: Mapping[str, SourceOutput]
    prompt_template: str | None = None

    @property
    def system(self) -> str:
        """The topology, with the prompt template when the run used a non-default one."""
        return (
            self.topology
            if self.prompt_template is None
            else (f"{self.topology}+{self.prompt_template}")
        )


def read_source_run(path: Path) -> SourceRun:
    """Read a finished XSum run's non-blank outputs and their recorded judge scores.

    Args:
        path: The run directory.

    Returns:
        The run, its outputs keyed by example ID.

    Raises:
        JudgeCheckError: If the run did not succeed, is not on XSum, or has no outputs.
    """
    summary = json.loads((path / "summary.json").read_text(encoding="utf-8"))
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    if summary.get("status") != "success":
        raise JudgeCheckError(f"{path.name}: status {summary.get('status')!r}, not success")
    cell = manifest.get("cell") or {}
    if cell.get("task") != _TASK:
        raise JudgeCheckError(f"{path.name}: not a {_TASK} run: {cell}")
    raw = (path / "metrics.csv").read_bytes()
    outputs = {
        row["example_id"]: SourceOutput(
            example_id=row["example_id"],
            output=row["output"],
            minicheck=float(row["minicheck"]),
            alignscore=float(row["alignscore"]),
        )
        for row in csv.DictReader(raw.decode("utf-8").splitlines())
        if row["blank_output"] != "True"
    }
    if not outputs:
        raise JudgeCheckError(f"{path.name}: no non-blank outputs")
    return SourceRun(
        run_id=summary["run_id"],
        topology=cell["topology"],
        backbone=cell["backbone"],
        seed=int(summary["seed"]),
        metrics_sha256=hashlib.sha256(raw).hexdigest(),
        outputs=outputs,
        prompt_template=_prompt_template(path),
    )


def _prompt_template(path: Path) -> str | None:
    """The run's ``topology.prompt_template`` from its resolved config, or None for the default."""
    resolved = path / "config.resolved.yaml"
    if not resolved.exists():
        return None
    topology = (yaml.safe_load(resolved.read_text(encoding="utf-8")) or {}).get("topology") or {}
    template = topology.get("prompt_template")
    return str(template) if template else None


def remove_opening(text: str, openings: Sequence[str], joiner: str) -> tuple[str, str]:
    """A summary with its meta opening removed, as D-207 removes T6's frame (D-211).

    The longest matching opening is removed with ``joiner`` after it, when present, and the rest
    starts with a capital: "The article discusses a fire in ..." becomes "A fire in ...". A summary
    with no opening, or nothing after it, is returned as written.

    Args:
        text: The summary.
        openings: Openings to remove.
        joiner: A word removed after the opening when it follows it; empty for none.

    Returns:
        The summary to label, and the opening removed ("" for none).
    """
    stripped = text.lstrip()
    for opening in sorted(openings, key=len, reverse=True):
        if not stripped.startswith(opening):
            continue
        rest = stripped[len(opening) :].lstrip()
        if joiner and rest.split(maxsplit=1)[:1] == [joiner]:
            rest = rest[len(joiner) :].lstrip()
        if not rest:
            return text, ""
        return rest[0].upper() + rest[1:], opening
    return text, ""


def draw_articles(
    sample_ids: Sequence[str], n_strata: int, size: int, seed: int
) -> list[tuple[str, int]]:
    """A stratified draw from the frozen evaluation sample (D-002, D-172).

    The frozen IDs are stored in stratum order, ``len // n_strata`` per stratum with the remainder
    going to the first strata, as the sampler drew them. ``size`` is split across strata the same
    way and drawn without replacement with the project's sampling generator.

    Args:
        sample_ids: The frozen evaluation sample, in stratum order.
        n_strata: Strata the sample was drawn in.
        size: Articles to draw.
        seed: Seed of the draw.

    Returns:
        (example ID, stratum from 1) pairs, in stratum order.

    Raises:
        JudgeCheckError: If ``size`` is not between ``n_strata`` and the sample size.
    """
    if not n_strata <= size <= len(sample_ids):
        raise JudgeCheckError(f"cannot draw {size} articles from {len(sample_ids)} in {n_strata}")
    base, extra = divmod(len(sample_ids), n_strata)
    quota_base, quota_extra = divmod(size, n_strata)
    rng = make_sampling_rng(seed)
    drawn: list[tuple[str, int]] = []
    start = 0
    for index in range(n_strata):
        stop = start + base + (index < extra)
        stratum = list(sample_ids[start:stop])
        quota = quota_base + (index < quota_extra)
        drawn += [(example_id, index + 1) for example_id in rng.sample(stratum, quota)]
        start = stop
    return drawn


def label_key(model: str) -> str:
    """A column-safe name for a model ID: ``us.anthropic.claude-sonnet-4-5-20250929-v1:0`` gives
    ``claude_sonnet_4_5``. The inference-profile region, provider and version suffix are dropped."""
    name = re.sub(r"^(?:[a-z]+\.)?anthropic\.", "", model.lower())
    name = re.sub(r"-\d{8}-v\d+(?::\d+)?$", "", name)
    return re.sub(r"[^a-z0-9]+", "_", name).strip("_")


def cohen_kappa(a: Sequence[int], b: Sequence[int]) -> float | None:
    """Cohen's kappa between two binary label series, or None when chance agreement is 1."""
    n = len(a)
    if n == 0 or n != len(b):
        raise ValueError("need two equal, non-empty series")
    observed = sum(x == y for x, y in zip(a, b, strict=True)) / n
    pa, pb = sum(a) / n, sum(b) / n
    expected = pa * pb + (1 - pa) * (1 - pb)
    if expected == 1:
        return None
    return (observed - expected) / (1 - expected)


class JudgeCheck:
    """Label a sample of finished XSum outputs with every configured Claude labeler.

    Args:
        cfg: The check's config: the XSum evaluation data and ``metrics.claude_judge``.
        repo_root: Repository root.
        clients: Model ID to Anthropic client; built for Bedrock when omitted. For tests.
    """

    def __init__(
        self, cfg: ExperimentConfig, repo_root: Path, clients: Mapping[str, Any] | None = None
    ) -> None:
        if cfg.data.name != _TASK or cfg.data.sample_ids is None:
            raise JudgeCheckError(f"the check needs the frozen {_TASK} evaluation sample")
        self._cfg = cfg
        self._repo_root = repo_root
        self._clients = dict(clients or {})

    def run(self, run_dirs: Sequence[Path]) -> Path:
        """Label every source run's outputs for the drawn articles and write the comparison.

        Args:
            run_dirs: Finished XSum run directories.

        Returns:
            The check's run directory.

        Raises:
            JudgeCheckError: If a source run cannot be read, two share a topology and backbone, or
                one lacks an output for a drawn article.
            MetricError: If a labeler's API call fails.
        """
        judge_cfg = self._cfg.metrics.claude_judge
        sources = [read_source_run(Path(d).expanduser()) for d in run_dirs]
        cells = [(s.system, s.backbone) for s in sources]
        if len(set(cells)) != len(cells):
            raise JudgeCheckError(f"a topology and backbone appear twice: {cells}")
        articles = draw_articles(
            self._cfg.data.sample_ids,
            self._cfg.data.n_strata,
            judge_cfg.sample_size,
            judge_cfg.sample_seed,
        )
        adapter = DATASETS.build(self._cfg.data.name, self._cfg.data)
        examples = {e.id: e for e in (adapter.as_example(row) for row in adapter.build())}
        items = []
        for source in sources:
            for example_id, stratum in articles:
                output = source.outputs.get(example_id)
                if output is None:
                    raise JudgeCheckError(f"{source.run_id}: no output for article {example_id}")
                items.append((source, output, stratum))
        make_sampling_rng(judge_cfg.sample_seed).shuffle(items)
        manifest = {
            "source_runs": [
                {"run_id": s.run_id, "metrics_sha256": s.metrics_sha256} for s in sources
            ],
            "judge_prompt_version": judge_cfg.prompt_version,
            "judge_models": list(judge_cfg.models),
            "sampled_articles": [example_id for example_id, _ in articles],
            "removed_openings": list(judge_cfg.remove_openings),
        }
        with RunDirectory(self._cfg, self._repo_root, manifest_extra=manifest) as run:
            judged = [
                remove_opening(o.output, judge_cfg.remove_openings, judge_cfg.opening_joiner)
                for _, o, _ in items
            ]
            pairs = [
                (examples[o.example_id].evidence, text)
                for (_, o, _), (text, _) in zip(items, judged, strict=True)
            ]
            verdicts: dict[str, list[JudgeResult]] = {}
            for model in judge_cfg.models:
                logger.info("%s labelling %d outputs", model, len(pairs))
                judge = ClaudeJudge(self._cfg.metrics, model=model, client=self._clients.get(model))
                verdicts[model] = judge.judge_many(pairs)
            rows = _rows(items, verdicts, [opening for _, opening in judged])
            for row in rows:
                run.metrics.write(row)
            _write_review(run.path / "human_review.csv", rows, pairs, judge_cfg.models)
            run.add_summary(**summarize(rows, judge_cfg.models, judge_cfg.prompt_version))
        return run.path


def _rows(
    items: Sequence[tuple[SourceRun, SourceOutput, int]],
    verdicts: Mapping[str, Sequence[JudgeResult]],
    removed: Sequence[str],
) -> list[dict[str, Any]]:
    rows = []
    for index, (source, output, stratum) in enumerate(items):
        row: dict[str, Any] = {
            "item": index,
            "source_run_id": source.run_id,
            "topology": source.topology,
            "system": source.system,
            "backbone": source.backbone,
            "example_id": output.example_id,
            "stratum": stratum,
            "minicheck": output.minicheck,
            "alignscore": output.alignscore,
            "opening_removed": removed[index],
        }
        for model, results in verdicts.items():
            key, result = label_key(model), results[index]
            labelled = result.label is not None
            row[f"label_{key}"] = result.label
            row[f"n_claims_{key}"] = len(result.claims) if labelled else None
            row[f"n_unsupported_{key}"] = (
                sum(not c.supported for c in result.claims) if labelled else None
            )
            row[f"supported_fraction_{key}"] = result.supported_fraction
            row[f"failure_{key}"] = result.failure
            row[f"claims_{key}"] = result.claims_json()
            row[f"input_tokens_{key}"] = result.input_tokens
            row[f"output_tokens_{key}"] = result.output_tokens
        rows.append(row)
    return rows


def _needs_review(row: Mapping[str, Any], keys: Sequence[str]) -> bool:
    labels = [row[f"label_{k}"] for k in keys]
    return any(label is None for label in labels) or len(set(labels)) > 1


def _write_review(
    path: Path,
    rows: Sequence[Mapping[str, Any]],
    pairs: Sequence[tuple[str, str]],
    models: Sequence[str],
) -> None:
    """Every output to label by hand, blind to its topology and backbone."""
    keys = [label_key(m) for m in models]
    with path.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["item", "article", "summary"]
            + [f"{c}_{k}" for k in keys for c in ("label", "claims")]
            + ["human_label", "human_note"]
        )
        for row, (article, summary) in zip(rows, pairs, strict=True):
            if _needs_review(row, keys):
                writer.writerow(
                    [row["item"], article, summary]
                    + [
                        "" if row[f"{c}_{k}"] is None else row[f"{c}_{k}"]
                        for k in keys
                        for c in ("label", "claims")
                    ]
                    + ["", ""]
                )


def _judge_stats(group: Sequence[Mapping[str, Any]], label_column: str) -> dict[str, Any]:
    """MiniCheck and AlignScore against one label column, over the rows that have a label."""
    kept = [r for r in group if r[label_column] is not None]
    labels = [int(r[label_column]) for r in kept]
    result: dict[str, Any] = {
        "n": len(kept),
        "faithful_rate": sum(labels) / len(kept) if kept else None,
    }
    for judge in _JUDGES:
        scores = [r[judge] for r in kept]
        both = 0 < sum(labels) < len(labels)
        result[judge] = {
            "roc_auc": roc_auc(labels, scores) if both else None,
            "balanced_accuracy_at_0_5": (
                balanced_accuracy(labels, [int(s > 0.5) for s in scores]) if both else None
            ),
        }
    return result


def summarize(
    rows: Sequence[Mapping[str, Any]], models: Sequence[str], prompt_version: str
) -> dict[str, Any]:
    """Labeler agreement, judge statistics, and faithful rates by topology and backbone.

    Args:
        rows: The check's per-output rows.
        models: Labeler model IDs, primary first.
        prompt_version: The labelling instruction the labels came from.

    Returns:
        ``labelers`` (per model: labelled, unlabelled, faithful rate), ``agreement`` between the
        first two labelers, ``judges`` per label source (each labeler and, with two, ``agreed``)
        and system (topology, with its prompt template when not the default), ``by_cell``
        faithful rates, ``t5_minus_t0`` per backbone on the same articles, and
        ``openings_removed`` per system.
    """
    keys = [label_key(m) for m in models]
    rows = [dict(r) for r in rows]
    sources = {k: f"label_{k}" for k in keys}
    if len(keys) >= 2:
        a, b = sources[keys[0]], sources[keys[1]]
        for r in rows:
            r["label_agreed"] = r[a] if r[a] is not None and r[a] == r[b] else None
        sources["agreed"] = "label_agreed"
    out: dict[str, Any] = {"prompt_version": prompt_version, "n_outputs": len(rows)}
    out["labelers"] = {
        m: {
            "labelled": sum(r[f"label_{k}"] is not None for r in rows),
            "unlabelled": sum(r[f"label_{k}"] is None for r in rows),
            "faithful_rate": _judge_stats(rows, f"label_{k}")["faithful_rate"],
        }
        for m, k in zip(models, keys, strict=True)
    }
    if len(keys) >= 2:
        pairs = [(int(r[a]), int(r[b])) for r in rows if r[a] is not None and r[b] is not None]
        out["agreement"] = {
            "n": len(pairs),
            "percent": 100.0 * sum(x == y for x, y in pairs) / len(pairs) if pairs else None,
            "cohen_kappa": (
                cohen_kappa([x for x, _ in pairs], [y for _, y in pairs]) if pairs else None
            ),
            "needs_human_review": sum(_needs_review(r, keys) for r in rows),
        }
    by_topology: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_cell: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_topology[r["system"]].append(r)
        by_cell[f"{r['system']}|{r['backbone']}"].append(r)
    out["judges"] = {
        name: {"all": _judge_stats(rows, column)}
        | {t: _judge_stats(g, column) for t, g in sorted(by_topology.items())}
        for name, column in sources.items()
    }
    out["by_cell"] = {
        cell: {name: _judge_stats(g, column)["faithful_rate"] for name, column in sources.items()}
        for cell, g in sorted(by_cell.items())
    }
    out["t5_minus_t0"] = _t5_minus_t0(rows, sources)
    out["openings_removed"] = {
        system: sum(bool(r["opening_removed"]) for r in group)
        for system, group in sorted(by_topology.items())
    }
    return out


def _t5_minus_t0(rows: Sequence[Mapping[str, Any]], sources: Mapping[str, str]) -> dict[str, Any]:
    """Mean paired difference in label, T5 minus T0, per backbone, on articles both have."""
    labels: dict[tuple[str, str, str], Mapping[str, Any]] = {
        (r["system"], r["backbone"], r["example_id"]): r for r in rows
    }
    result: dict[str, Any] = {}
    for backbone in sorted({r["backbone"] for r in rows}):
        block = {}
        for name, column in sources.items():
            diffs = []
            for (topology, b, example_id), r in labels.items():
                if topology != "t5_rl_agent" or b != backbone:
                    continue
                base = labels.get(("t0_single_agent", backbone, example_id))
                if base is not None and r[column] is not None and base[column] is not None:
                    diffs.append(r[column] - base[column])
            block[name] = {"n": len(diffs), "mean": sum(diffs) / len(diffs) if diffs else None}
        result[backbone] = block
    return result


def main(argv: list[str] | None, repo_root: Path) -> int:
    """Command-line wrapper for the check.

    Args:
        argv: Arguments, excluding the program name.
        repo_root: Repository root.

    Returns:
        0 on success, 1 otherwise.
    """
    parser = argparse.ArgumentParser(description="Ground-truth check of the judges (D-172).")
    parser.add_argument("--config", required=True, type=Path, help="check config")
    parser.add_argument("--set", dest="overrides", action="append", help="key.path=value")
    parser.add_argument("--runs", required=True, nargs="+", type=Path, help="XSum run dirs")
    args = parser.parse_args(argv)
    try:
        cfg = load_config(args.config, args.overrides or [])
        configure_logging(cfg.logging)
        JudgeCheck(cfg, repo_root).run(args.runs)
    except Exception:  # the one top-level catch (AGENTS.md §6)
        configure_logging(LoggingConfig())
        logger.exception("ground-truth check did not complete")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:], Path(__file__).resolve().parents[4]))
