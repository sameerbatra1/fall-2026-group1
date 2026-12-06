"""FRANK error types of the ground-truth set's unsupported claims (D-245).

Reads the finished ground-truth check (D-172) and its ground-truth step (D-213). Every claim the
primary labeler marked unsupported, in an output whose ground truth is unfaithful, is typed with
one FRANK category (Pagnoni et al., 2021) by a Claude labeler on Bedrock, which sees the article,
the summary, the claim and the checker's evidence and note. Which outputs are unfaithful and
which claims are unsupported are taken as they stand.

Stages (``error_types.stage``):

- ``pilot`` types ``pilot_size`` claims drawn at random and writes ``pilot_review.csv`` to read.
- ``full`` types every claim. ``metrics.csv`` has one row per claim with the raw reply.
  ``summary.json`` has errors of each type per 100 outputs by system and backbone, each compared
  system's difference from the baseline per backbone and pooled over the backbones both have
  (paired bootstrap over the articles, Benjamini-Hochberg over the comparisons), and each
  category's share of the claims. ``human_check.csv`` lists the claims drawn for the blind human
  check, without system, backbone or category.
- ``agreement`` compares a full run's categories with the human's (percent agreement, Cohen's
  kappa, confusion) and calls no model. The human may also mark a claim ``NE``, FRANK's "Not an
  Error"; agreement is computed on the claims the human calls errors.

Usage (``pilot`` and ``full`` bill Amazon Bedrock)::

    python src/run_error_types.py --config src/configs/analysis/error_types_xsum_pilot.yaml \\
        --set run.owner=<name>
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ..config import ConfigError, ErrorTypeConfig, ExperimentConfig, load_config
from ..logging_utils import configure_logging, get_logger
from ..metrics.base import MetricError
from ..metrics.claude_judge import ERROR_TYPES, Claim, ErrorTypeLabeler, ErrorTypeResult
from ..metrics.judge_check import JudgeCheckError, read_source_run
from ..registry import DATASETS
from ..run import RunDirectory
from ..seeding import make_sampling_rng
from .bootstrap import AnalysisError
from .hypotheses import benjamini_hochberg, bootstrap_p

__all__ = [
    "ErrorTypeAgreement",
    "ErrorTypes",
    "NOT_AN_ERROR",
    "TypedClaim",
    "allocate",
    "cohen_kappa_multi",
    "main",
    "read_claims",
]

logger = get_logger(__name__)

#: FRANK's "Not an Error": the human's label for a claim that is not wrong (D-245). Only the human
#: may give it; the labeler always picks one of :data:`ERROR_TYPES`.
NOT_AN_ERROR = "NE"

#: The columns of ``human_check.csv``; the human fills the last two.
_HUMAN_COLUMNS = (
    "check_id",
    "article",
    "summary",
    "claim",
    "evidence",
    "note",
    "human_category",
    "human_note",
)


@dataclass(frozen=True, slots=True)
class TypedClaim:
    """One unsupported claim of an unfaithful output, to be typed.

    Attributes:
        check_id: ``<check item>-<claim index>``, unique in the check.
        item: The check's item number.
        source_run_id: The run that wrote the output.
        system: The output's topology.
        backbone: The output's backbone.
        example_id: The article's ID.
        claim_index: Position of the claim in the labeler's list.
        claim: The claim with the checker's evidence and note.
    """

    check_id: str
    item: int
    source_run_id: str
    system: str
    backbone: str
    example_id: str
    claim_index: int
    claim: Claim


def _read_run(path: Path) -> tuple[dict[str, Any], dict[str, Any], bytes]:
    """A finished run's summary, manifest and raw ``metrics.csv``."""
    summary = json.loads((path / "summary.json").read_text(encoding="utf-8"))
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    if summary.get("status") != "success":
        raise AnalysisError(f"{path.name}: status {summary.get('status')!r}, not success")
    return summary, manifest, (path / "metrics.csv").read_bytes()


def _csv_rows(raw: bytes) -> list[dict[str, str]]:
    csv.field_size_limit(sys.maxsize)
    return list(csv.DictReader(raw.decode("utf-8").splitlines(keepends=True)))


def read_claims(
    check_rows: Sequence[Mapping[str, str]],
    truth_rows: Sequence[Mapping[str, str]],
    claims_labeler: str,
) -> tuple[list[TypedClaim], list[dict[str, Any]]]:
    """The unsupported claims of every output whose ground truth is unfaithful.

    Args:
        check_rows: The check's ``metrics.csv`` rows.
        truth_rows: The ground-truth step's ``metrics.csv`` rows.
        claims_labeler: Column key of the labeler whose claims are typed.

    Returns:
        The claims, ordered by item and claim index, and one row per output of the check with its
        ground truth and number of claims to type (every output, faithful ones included).

    Raises:
        AnalysisError: If the two runs do not list the same items, or an unfaithful output has
            unreadable claims.
    """
    truth = {int(r["item"]): r["label_ground_truth"] for r in truth_rows}
    if set(truth) != {int(r["item"]) for r in check_rows}:
        raise AnalysisError("the check and its ground truth do not list the same items")
    claims: list[TypedClaim] = []
    outputs: list[dict[str, Any]] = []
    for row in sorted(check_rows, key=lambda r: int(r["item"])):
        item = int(row["item"])
        system = row.get("system") or row["topology"]
        unfaithful = truth[item] in ("0", "0.0")
        typed: list[TypedClaim] = []
        if unfaithful:
            try:
                listed = json.loads(row[f"claims_{claims_labeler}"] or "[]")
                parsed = [Claim(**c) for c in listed]
            except (json.JSONDecodeError, KeyError, TypeError) as exc:
                raise AnalysisError(f"item {item}: unreadable claims: {exc}") from exc
            typed = [
                TypedClaim(
                    check_id=f"{item}-{index}",
                    item=item,
                    source_run_id=row["source_run_id"],
                    system=system,
                    backbone=row["backbone"],
                    example_id=row["example_id"],
                    claim_index=index,
                    claim=claim,
                )
                for index, claim in enumerate(parsed)
                if not claim.supported
            ]
        claims += typed
        outputs.append(
            {
                "item": item,
                "system": system,
                "backbone": row["backbone"],
                "example_id": row["example_id"],
                "unfaithful": unfaithful,
                "n_claims": len(typed),
            }
        )
    return claims, outputs


def allocate(counts: Mapping[str, int], size: int, cap: int) -> dict[str, int]:
    """How many claims of each category the human check draws (D-245).

    Proportional to the category's claims, at most ``cap`` from one category while others have
    claims left; the share a capped category gives up goes to the others in proportion. Once
    every category is at its cap, the rest is drawn in proportion to the claims left. Remainders
    go to the largest fractional parts, ties to the earlier category.

    Args:
        counts: Category to number of typed claims.
        size: Claims to draw; fewer when there are fewer claims.
        cap: Most claims from one category while others have claims left.

    Returns:
        Category to number to draw, summing to ``min(size, total)``.
    """
    total = sum(counts.values())
    size = min(size, total)
    limits = {c: min(n, cap) for c, n in counts.items()}
    if sum(limits.values()) < size:
        extra = _proportional(
            {c: counts[c] - limits[c] for c in counts}, size - sum(limits.values())
        )
        return {c: limits[c] + extra[c] for c in counts}
    fixed: dict[str, int] = {}
    active = {c: n for c, n in counts.items() if n > 0}
    remaining = size
    while True:
        quotas = {c: remaining * n / sum(active.values()) for c, n in active.items()}
        over = [c for c, q in quotas.items() if q >= limits[c]]
        if not over:
            break
        for c in over:
            fixed[c] = limits[c]
            remaining -= limits[c]
            del active[c]
        if not active:
            break
    shares = _proportional(active, remaining) if active else {}
    return {c: fixed.get(c, shares.get(c, 0)) for c in counts}


def _proportional(weights: Mapping[str, int], size: int) -> dict[str, int]:
    """``size`` split in proportion to ``weights`` by largest remainder; never above a weight."""
    total = sum(weights.values())
    if total == 0 or size == 0:
        return {c: 0 for c in weights}
    exact = {c: size * w / total for c, w in weights.items()}
    result = {c: int(q) for c, q in exact.items()}
    order = sorted(weights, key=lambda c: (-(exact[c] - result[c]), list(weights).index(c)))
    for c in order[: size - sum(result.values())]:
        result[c] += 1
    return result


def cohen_kappa_multi(a: Sequence[str], b: Sequence[str]) -> float | None:
    """Cohen's kappa between two category series, or None when chance agreement is 1."""
    n = len(a)
    if n == 0 or n != len(b):
        raise ValueError("need two equal, non-empty series")
    observed = sum(x == y for x, y in zip(a, b, strict=True)) / n
    ca, cb = Counter(a), Counter(b)
    expected = sum(ca[c] * cb[c] for c in set(ca) | set(cb)) / (n * n)
    if expected == 1:
        return None
    return (observed - expected) / (1 - expected)


class ErrorTypes:
    """Type the unsupported claims with FRANK categories: the pilot or the full run (D-245).

    Args:
        cfg: Config with an ``error_types`` section and the XSum evaluation data.
        repo_root: Repository root; the run paths are relative to it.
        client: An Anthropic client; built for Bedrock when omitted. For tests.
    """

    def __init__(self, cfg: ExperimentConfig, repo_root: Path, client: Any = None) -> None:
        if cfg.error_types is None:
            raise ConfigError("the error analysis needs an error_types section")
        if cfg.error_types.stage == "agreement":
            raise ConfigError("the agreement stage runs through ErrorTypeAgreement")
        if cfg.data is None or cfg.data.sample_ids is None:
            raise ConfigError("the error analysis needs the frozen XSum evaluation sample")
        self._cfg = cfg
        self._et: ErrorTypeConfig = cfg.error_types
        self._repo_root = repo_root
        self._client = client

    def run(self) -> Path:
        """Type the claims and write the run.

        Returns:
            The run directory.

        Raises:
            AnalysisError: If a source run is not the one the check read, or the ground truth is
                not of this check.
            MetricError: If an API call fails.
        """
        et = self._et
        check_dir = self._repo_root / et.check_run
        truth_dir = self._repo_root / et.ground_truth_run
        check_summary, check_manifest, check_raw = _read_run(check_dir)
        _, truth_manifest, truth_raw = _read_run(truth_dir)
        if truth_manifest.get("check_run_id") != check_summary["run_id"]:
            raise AnalysisError(
                f"{truth_dir.name} is the ground truth of {truth_manifest.get('check_run_id')!r}, "
                f"not of {check_summary['run_id']}"
            )
        claims, outputs = read_claims(_csv_rows(check_raw), _csv_rows(truth_raw), et.claims_labeler)
        summaries = self._summaries(check_manifest, {c.source_run_id for c in claims})
        articles = self._articles({c.example_id for c in claims})
        if et.stage == "pilot":
            claims = sorted(
                make_sampling_rng(et.pilot_seed).sample(claims, min(et.pilot_size, len(claims))),
                key=lambda c: (c.item, c.claim_index),
            )
        labeler = ErrorTypeLabeler(
            model=et.model,
            aws_region=self._cfg.metrics.claude_judge.aws_region,
            prompt_version=et.prompt_version,
            temperature=float(et.temperature),
            max_tokens=et.max_tokens,
            retries=et.retries,
            max_concurrent_requests=et.max_concurrent_requests,
            client=self._client,
        )
        extra = {
            "check_run_id": check_summary["run_id"],
            "check_metrics_sha256": hashlib.sha256(check_raw).hexdigest(),
            "ground_truth_run_id": truth_manifest["run_id"],
            "ground_truth_metrics_sha256": hashlib.sha256(truth_raw).hexdigest(),
            "error_type_model": et.model,
            "error_type_prompt_version": et.prompt_version,
            "error_type_stage": et.stage,
        }
        with RunDirectory(self._cfg, self._repo_root, manifest_extra=extra) as run:
            logger.info("typing %d claims with %s", len(claims), et.model)
            results = labeler.label_many(
                [
                    (articles[c.example_id], summaries[(c.source_run_id, c.example_id)], c.claim)
                    for c in claims
                ]
            )
            for c, r in zip(claims, results, strict=True):
                run.metrics.write(_claim_row(c, r))
            stats: dict[str, Any] = {
                "stage": et.stage,
                "n_claims": len(claims),
                "labelled": sum(r.category is not None for r in results),
                "failed": sum(r.category is None for r in results),
                "retried": sum(r.attempts > 1 for r in results),
                "input_tokens": sum(r.input_tokens for r in results),
                "output_tokens": sum(r.output_tokens for r in results),
                "categories": dict(Counter(r.category for r in results if r.category)),
            }
            if et.stage == "pilot":
                _write_claims_csv(
                    run.path / "pilot_review.csv",
                    claims,
                    articles,
                    summaries,
                    results,
                    blind=False,
                )
            else:
                stats |= _analyse(outputs, claims, results, et)
                drawn = _draw_human_check(claims, results, et)
                stats["human_check"] = {
                    "n": len(drawn),
                    "by_category": dict(Counter(r.category for _, r in drawn)),
                }
                _write_claims_csv(
                    run.path / "human_check.csv",
                    [c for c, _ in drawn],
                    articles,
                    summaries,
                    [r for _, r in drawn],
                    blind=True,
                )
            run.add_summary(**stats)
        return run.path

    def _summaries(
        self, check_manifest: Mapping[str, Any], run_ids: set[str]
    ) -> dict[tuple[str, str], str]:
        """(source run, example) to the summary as the check labelled it."""
        expected = {s["run_id"]: s["metrics_sha256"] for s in check_manifest["source_runs"]}
        if check_manifest.get("removed_openings"):
            raise AnalysisError("the check removed openings; summaries would differ from outputs")
        summaries: dict[tuple[str, str], str] = {}
        for run_id in sorted(run_ids):
            if run_id not in expected:
                raise AnalysisError(f"{run_id} is not a source run of the check")
            try:
                source = read_source_run(self._repo_root / "results" / run_id)
            except JudgeCheckError as exc:
                raise AnalysisError(str(exc)) from exc
            if source.metrics_sha256 != expected[run_id]:
                raise AnalysisError(f"{run_id}: metrics.csv changed since the check read it")
            for example_id, output in source.outputs.items():
                summaries[(run_id, example_id)] = output.output
        return summaries

    def _articles(self, example_ids: set[str]) -> dict[str, str]:
        """Example ID to article, from the frozen XSum evaluation data."""
        adapter = DATASETS.build(self._cfg.data.name, self._cfg.data)
        examples = {e.id: e for e in (adapter.as_example(row) for row in adapter.build())}
        if missing := sorted(example_ids - set(examples)):
            raise AnalysisError(f"articles not in the evaluation data: {missing[:5]}")
        return {i: examples[i].evidence for i in example_ids}


def _claim_row(c: TypedClaim, r: ErrorTypeResult) -> dict[str, Any]:
    return {
        "check_id": c.check_id,
        "item": c.item,
        "source_run_id": c.source_run_id,
        "system": c.system,
        "backbone": c.backbone,
        "example_id": c.example_id,
        "claim_index": c.claim_index,
        "claim": c.claim.claim,
        "evidence": c.claim.evidence,
        "note": c.claim.note,
        "category": r.category,
        "reason": r.reason,
        "failure": r.failure,
        "attempts": r.attempts,
        "input_tokens": r.input_tokens,
        "output_tokens": r.output_tokens,
        "raw_reply": r.raw_reply,
    }


def _write_claims_csv(
    path: Path,
    claims: Sequence[TypedClaim],
    articles: Mapping[str, str],
    summaries: Mapping[tuple[str, str], str],
    results: Sequence[ErrorTypeResult],
    blind: bool,
) -> None:
    """The claims to read: blind for the human check, with the labeler's answer for the pilot."""
    columns = list(_HUMAN_COLUMNS) if blind else [*_HUMAN_COLUMNS[:6], "category", "reason"]
    with path.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(columns)
        for c, r in zip(claims, results, strict=True):
            base = [
                c.check_id,
                articles[c.example_id],
                summaries[(c.source_run_id, c.example_id)],
                c.claim.claim,
                c.claim.evidence,
                c.claim.note,
            ]
            writer.writerow(base + (["", ""] if blind else [r.category or "", r.reason]))


def _draw_human_check(
    claims: Sequence[TypedClaim], results: Sequence[ErrorTypeResult], et: ErrorTypeConfig
) -> list[tuple[TypedClaim, ErrorTypeResult]]:
    """The claims for the blind human check, stratified by the labeler's category, shuffled."""
    by_category: dict[str, list[tuple[TypedClaim, ErrorTypeResult]]] = {c: [] for c in ERROR_TYPES}
    for c, r in zip(claims, results, strict=True):
        if r.category is not None:
            by_category[r.category].append((c, r))
    quotas = allocate(
        {c: len(v) for c, v in by_category.items()}, et.human_check_size, et.human_check_cap
    )
    rng = make_sampling_rng(et.human_check_seed)
    drawn = [pair for c in ERROR_TYPES for pair in rng.sample(by_category[c], quotas[c])]
    rng.shuffle(drawn)
    return drawn


def _analyse(
    outputs: Sequence[Mapping[str, Any]],
    claims: Sequence[TypedClaim],
    results: Sequence[ErrorTypeResult],
    et: ErrorTypeConfig,
) -> dict[str, Any]:
    """Rates per 100 outputs, comparisons with the baseline, and category shares."""
    cells = sorted({(o["system"], o["backbone"]) for o in outputs})
    articles_of = defaultdict(set)
    for o in outputs:
        articles_of[(o["system"], o["backbone"])].add(o["example_id"])
    article_ids = sorted(next(iter(articles_of.values())))
    if any(sorted(a) != article_ids for a in articles_of.values()):
        raise AnalysisError("the systems were not labelled on the same articles")
    position = {a: i for i, a in enumerate(article_ids)}
    keys = [*ERROR_TYPES, "all"]
    counts = {cell: {k: np.zeros(len(article_ids)) for k in keys} for cell in cells}
    for c, r in zip(claims, results, strict=True):
        if r.category is None:
            continue
        row = counts[(c.system, c.backbone)]
        row[r.category][position[c.example_id]] += 1
        row["all"][position[c.example_id]] += 1
    boot = et.bootstrap
    indices = np.random.default_rng(boot.seed).integers(
        0, len(article_ids), size=(boot.n_resamples, len(article_ids))
    )
    tail = (1.0 - boot.ci_level) / 2.0

    def estimate(values: np.ndarray) -> dict[str, Any]:
        """Rate per 100 outputs, with its bootstrap interval from the shared resample indices."""
        draws = 100.0 * values[indices].mean(axis=1)
        low, high = np.quantile(draws, [tail, 1.0 - tail])
        return {"point": 100.0 * float(values.mean()), "low": float(low), "high": float(high)}

    rates = {f"{s}|{b}": {k: estimate(counts[(s, b)][k]) for k in keys} for s, b in cells}
    comparisons: list[dict[str, Any]] = []
    for system in et.compared:
        backbones = sorted(b for s, b in cells if s == system and (et.baseline, b) in counts)
        for k in keys:
            diffs = {b: counts[(system, b)][k] - counts[(et.baseline, b)][k] for b in backbones}
            for scope, values in [*diffs.items(), ("pooled", np.mean(list(diffs.values()), 0))]:
                draws = 100.0 * values[indices].mean(axis=1)
                low, high = np.quantile(draws, [tail, 1.0 - tail])
                comparisons.append(
                    {
                        "system": system,
                        "backbone": scope,
                        "category": k,
                        "point": 100.0 * float(values.mean()),
                        "low": float(low),
                        "high": float(high),
                        "p_value": bootstrap_p(draws),
                    }
                )
    family = [i for i, row in enumerate(comparisons) if row["category"] != "all"]
    for i, mark in zip(
        family,
        benjamini_hochberg([comparisons[i]["p_value"] for i in family], et.fdr_q),
        strict=True,
    ):
        comparisons[i] |= mark
    shares: dict[str, dict[str, Any]] = {}
    typed = [(c, r.category) for c, r in zip(claims, results, strict=True) if r.category]
    for system in sorted({s for s, _ in cells}):
        tally = Counter(k for c, k in typed if c.system == system)
        n = sum(tally.values())
        shares[system] = {"n": n} | {k: (tally[k] / n if n else None) for k in ERROR_TYPES}
    return {
        "n_articles": len(article_ids),
        "outputs": {
            f"{s}|{b}": {
                "n": len(articles_of[(s, b)]),
                "unfaithful": sum(
                    o["unfaithful"] for o in outputs if (o["system"], o["backbone"]) == (s, b)
                ),
                "unfaithful_without_claims": sum(
                    o["unfaithful"] and o["n_claims"] == 0
                    for o in outputs
                    if (o["system"], o["backbone"]) == (s, b)
                ),
            }
            for s, b in cells
        },
        "failed_by_cell": dict(
            Counter(
                f"{c.system}|{c.backbone}"
                for c, r in zip(claims, results, strict=True)
                if r.category is None
            )
        ),
        "rates_per_100_outputs": rates,
        "comparisons": comparisons,
        "bh_significant": sum(bool(r.get("significant")) for r in comparisons),
        "bh_family_size": len(family),
        "shares": shares,
    }


class ErrorTypeAgreement:
    """The human's categories against the labeler's on a full run's human check (D-245).

    Reads the full run and the human's label file and writes a new run; calls no model and leaves
    the full run untouched.

    Args:
        cfg: Config with ``error_types.stage`` = ``agreement``.
        repo_root: Repository root; the paths are relative to it.
    """

    def __init__(self, cfg: ExperimentConfig, repo_root: Path) -> None:
        if cfg.error_types is None or cfg.error_types.stage != "agreement":
            raise ConfigError("ErrorTypeAgreement needs error_types.stage = agreement")
        self._cfg = cfg
        self._et: ErrorTypeConfig = cfg.error_types
        self._repo_root = repo_root

    def run(self) -> Path:
        """Compare the labels and write the run.

        Returns:
            The run directory.

        Raises:
            AnalysisError: If the label run is not a full run, or the human's file does not cover
                exactly its human check or gives an unknown category.

        The human may mark a claim ``NE`` (not an error). Those claims are counted, and agreement
        and kappa are computed on the claims the human calls errors.
        """
        labels_dir = self._repo_root / self._et.labels_run
        summary, manifest, raw = _read_run(labels_dir)
        if manifest.get("error_type_stage") != "full":
            raise AnalysisError(f"{labels_dir.name} is not a full error-type run")
        machine = {r["check_id"]: r["category"] for r in _csv_rows(raw)}
        drawn_raw = (labels_dir / "human_check.csv").read_bytes()
        drawn = [r["check_id"] for r in _csv_rows(drawn_raw)]
        human_path = self._repo_root / self._et.human_labels
        human_raw = human_path.read_bytes()
        human: dict[str, str] = {}
        for r in _csv_rows(human_raw):
            value = r["human_category"].strip()
            if value not in (*ERROR_TYPES, NOT_AN_ERROR):
                raise AnalysisError(f"{r['check_id']}: unknown category {value!r}")
            if r["check_id"] in human:
                raise AnalysisError(f"{r['check_id']} is labelled twice")
            human[r["check_id"]] = value
        if set(human) != set(drawn):
            raise AnalysisError("the human's labels do not cover exactly the human check")
        pairs = [(machine[i], human[i]) for i in drawn]
        errors = [(x, y) for x, y in pairs if y != NOT_AN_ERROR]
        if not errors:
            raise AnalysisError("the human marked every drawn claim not an error")
        a, b = [x for x, _ in errors], [y for _, y in errors]
        confusion = {m: {h: 0 for h in (*ERROR_TYPES, NOT_AN_ERROR)} for m in ERROR_TYPES}
        for x, y in pairs:
            confusion[x][y] += 1
        extra = {
            "labels_run_id": summary["run_id"],
            "labels_metrics_sha256": hashlib.sha256(raw).hexdigest(),
            "human_check_sha256": hashlib.sha256(drawn_raw).hexdigest(),
            "human_labels": self._et.human_labels,
            "human_labels_sha256": hashlib.sha256(human_raw).hexdigest(),
        }
        with RunDirectory(self._cfg, self._repo_root, manifest_extra=extra) as run:
            for check_id, (x, y) in zip(drawn, pairs, strict=True):
                run.metrics.write({"check_id": check_id, "labeler": x, "human": y})
            run.add_summary(
                n=len(pairs),
                not_an_error=len(pairs) - len(errors),
                n_errors=len(errors),
                percent_agreement=100.0 * sum(x == y for x, y in errors) / len(errors),
                cohen_kappa=cohen_kappa_multi(a, b),
                confusion_labeler_by_human=confusion,
                agreement_by_labeler_category={
                    c: {
                        "n": sum(x == c for x in a),
                        "agree": sum(x == y == c for x, y in pairs),
                        "not_an_error": sum(x == c and y == NOT_AN_ERROR for x, y in pairs),
                    }
                    for c in ERROR_TYPES
                },
            )
        return run.path


def main(argv: list[str] | None, repo_root: Path) -> int:
    """Command-line wrapper: run the stage the config names.

    Args:
        argv: Arguments, excluding the program name.
        repo_root: Repository root.

    Returns:
        0 on success, 1 on failure.
    """
    parser = argparse.ArgumentParser(description="FRANK error types of unsupported claims (D-245).")
    parser.add_argument("--config", required=True, type=Path, help="an error_types config")
    parser.add_argument("--set", dest="overrides", action="append", help="key.path=value")
    args = parser.parse_args(argv)
    try:
        cfg = load_config(repo_root / args.config, args.overrides or [])
        configure_logging(cfg.logging)
        if cfg.error_types is not None and cfg.error_types.stage == "agreement":
            path = ErrorTypeAgreement(cfg, repo_root).run()
        else:
            path = ErrorTypes(cfg, repo_root).run()
    except (AnalysisError, ConfigError, MetricError) as exc:
        logger.error("the error analysis did not complete: %s", exc)
        return 1
    logger.info("error analysis written to %s", path)
    return 0
