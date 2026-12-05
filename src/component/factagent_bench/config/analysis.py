"""Analyses of finished runs: which runs are read and how gains are bootstrapped (D-115, D-206,
D-208)."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .validation import ConfigError

#: The arm name that stands for each article's first sentence (D-208).
LEAD1 = "lead1"


@dataclass(frozen=True, slots=True)
class BootstrapConfig:
    """The percentile bootstrap behind every reported confidence interval (D-115).

    Attributes:
        n_resamples: Resamples of the per-question values. More only reduce the Monte Carlo noise
            in the interval ends. Safe range: >= 1; D-115 fixes 10,000.
        seed: Seed of the resampling generator, restarted for each interval so an interval does
            not depend on which others were computed before it. Safe range: >= 0; D-115 fixes 123.
        ci_level: Coverage of the interval. Safe range: (0, 1); D-115 fixes 0.95.
    """

    n_resamples: int = 10_000
    seed: int = 123
    ci_level: float = 0.95

    def __post_init__(self) -> None:
        if type(self.n_resamples) is not int or self.n_resamples < 1:
            raise ConfigError(
                f"analysis.bootstrap.n_resamples must be an integer >= 1, got {self.n_resamples!r}"
            )
        if type(self.seed) is not int or self.seed < 0:
            raise ConfigError(f"analysis.bootstrap.seed must be an integer >= 0, got {self.seed!r}")
        if not 0.0 < self.ci_level < 1.0:
            raise ConfigError(
                f"analysis.bootstrap.ci_level must lie in (0, 1), got {self.ci_level!r}"
            )


@dataclass(frozen=True, slots=True)
class TrainingCost:
    """One trained topology's one-off training cost on one backbone (H5a).

    Attributes:
        backbone: The backbone the adapter was trained on, as the runs' manifests name it.
        gpu_hours: GPU-hours of the fine-tune, wall clock on one GPU. Safe range: > 0.
        source: Where the figure is recorded, e.g. ``D-114``.
    """

    backbone: str
    gpu_hours: float
    source: str = ""

    def __post_init__(self) -> None:
        if not self.backbone:
            raise ConfigError("analysis.cost.training[].backbone must name a backbone")
        if not self.gpu_hours > 0:
            raise ConfigError(
                f"analysis.cost.training[].gpu_hours must be > 0, got {self.gpu_hours!r}"
            )


@dataclass(frozen=True, slots=True)
class CostConfig:
    """Inference cost, latency and the training break-even (H4, H5a).

    Every run records each item's ``total_tokens`` and ``wall_clock_s``; items run one after
    another, so the wall clock is both the latency and the GPU time of an item.

    Attributes:
        tokens_key: ``metrics.csv`` column with an item's tokens over all its calls.
        seconds_key: ``metrics.csv`` column with an item's generation wall clock, in seconds.
        per_items: Items the GPU-hour figures are given for. Safe range: >= 1; the samples are 500.
        gain_metric: The metric whose paired gain the break-even compares; must be among
            ``analysis.metrics``.
        trained_topology: The topology whose cost includes a one-off training run (T5).
        training: The trained topology's training cost per backbone. A backbone without an entry
            gets no break-even.
    """

    tokens_key: str = "total_tokens"
    seconds_key: str = "wall_clock_s"
    per_items: int = 500
    gain_metric: str = "minicheck"
    trained_topology: str = "t5_rl_agent"
    training: tuple[TrainingCost, ...] = ()

    def __post_init__(self) -> None:
        if type(self.per_items) is not int or self.per_items < 1:
            raise ConfigError(
                f"analysis.cost.per_items must be an integer >= 1, got {self.per_items!r}"
            )
        backbones = [t.backbone for t in self.training]
        if len(set(backbones)) != len(backbones):
            raise ConfigError("analysis.cost.training must not repeat a backbone")


@dataclass(frozen=True, slots=True)
class AnalysisConfig:
    """Which finished runs an analysis reads, and what it reports about them.

    Every run is compared with the ``baseline`` runs of the same backbone, question by question,
    with seeds averaged within each question first (D-115).

    Attributes:
        task: The task every source run must have answered, e.g. ``tier2_asqa``. Required.
        runs: Run ids under ``run.output_root``, baseline runs included. Required; no repeats.
        metrics: ``metrics.csv`` keys whose paired gain over the baseline is reported. Required.
        length_metrics: Keys among ``metrics`` also reported with answer length held fixed: the
            per-question change regressed on the per-question change in answer length, in tokens.
            Empty reports none.
        baseline: Topology every other topology is compared with (D-115: T0).
        bootstrap: The confidence-interval settings (D-115).
        pair_exclude: A ``metrics.csv`` key, e.g. ``refusal``. When set, the paired gain is also
            reported on the pairs where neither output has it non-zero (D-162, D-166): seeds are
            matched by number, each question averages its kept seeds, and a question with no kept
            seed is left out. Empty reports only the gain over all questions.
        cost: When set, also reports tokens, latency and GPU-hours per topology and the training
            break-even (H4, H5a). None reports none.
    """

    task: str
    runs: tuple[str, ...]
    metrics: tuple[str, ...]
    length_metrics: tuple[str, ...] = ()
    baseline: str = "t0_single_agent"
    bootstrap: BootstrapConfig = field(default_factory=BootstrapConfig)
    pair_exclude: str = ""
    cost: CostConfig | None = None

    def __post_init__(self) -> None:
        if not self.task:
            raise ConfigError("analysis.task must name a task")
        for name, values in (("runs", self.runs), ("metrics", self.metrics)):
            if not values or any(not isinstance(v, str) or not v for v in values):
                raise ConfigError(f"analysis.{name} must be a non-empty list of names")
            if len(set(values)) != len(values):
                raise ConfigError(f"analysis.{name} must not repeat a name")
        extra = sorted(set(self.length_metrics) - set(self.metrics))
        if extra:
            raise ConfigError(f"analysis.length_metrics must be among analysis.metrics: {extra}")
        if self.cost is not None and self.cost.gain_metric not in self.metrics:
            raise ConfigError("analysis.cost.gain_metric must be among analysis.metrics")
        if not isinstance(self.pair_exclude, str):
            raise ConfigError(
                f"analysis.pair_exclude must be a metric name, got {self.pair_exclude!r}"
            )


@dataclass(frozen=True, slots=True)
class FramingConfig:
    """The framing control for T6 (D-206): finished summaries re-scored with a frame swapped.

    The T6 edit makes nearly every summary open with one frame ("The article discusses ...").
    Each edited summary is scored as written and with the frame removed; each baseline summary
    as written and with the frame added in front of it. Nothing is generated.

    Attributes:
        baseline_runs: Run ids of the unedited model's summaries (T0), one per seed. Required.
        edited_runs: Run ids of the edited model's summaries (T6), one per seed, the same seeds
            as ``baseline_runs``. Required.
        metrics: Registered metrics to score with. Required.
        frame: The words the edit puts in front of a summary, e.g. "The article discusses".
            Required.
        joiner: The word between ``frame`` and a baseline summary, so a full sentence reads
            grammatically after the frame ("... discusses how a man was ..."). Removed along with
            the frame when an edited summary carries it. Empty: none. Required.
        lowercase_first_words: First words of a baseline summary whose first letter is lowered
            once the frame is put in front ("A man" becomes "a man"); any other first word, such
            as a name, keeps its capital.
        already_framed_prefixes: A baseline summary that starts with any of these (or with
            ``frame``) is already framed: it is scored as written and left out of the frame
            comparisons.
        other_frames: Further openings removed from an edited summary, besides ``frame``, for
            a system that opens with several ("The article is about ...", D-209). The longest
            opening a summary starts with is removed. Empty: only ``frame`` (D-206).
        recorded_tolerance: Largest difference allowed between a summary's score as written
            and the score its source run recorded; a larger one fails the run, since the
            articles or metrics would not match. Safe range: > 0.
        bootstrap: The confidence-interval settings (D-115).
    """

    baseline_runs: tuple[str, ...]
    edited_runs: tuple[str, ...]
    metrics: tuple[str, ...]
    frame: str
    joiner: str
    lowercase_first_words: tuple[str, ...] = ()
    already_framed_prefixes: tuple[str, ...] = ()
    other_frames: tuple[str, ...] = ()
    recorded_tolerance: float = 0.02
    bootstrap: BootstrapConfig = field(default_factory=BootstrapConfig)

    def __post_init__(self) -> None:
        for name in ("baseline_runs", "edited_runs", "metrics"):
            values = getattr(self, name)
            if not values or any(not isinstance(v, str) or not v for v in values):
                raise ConfigError(f"framing.{name} must be a non-empty list of names")
            if len(set(values)) != len(values):
                raise ConfigError(f"framing.{name} must not repeat a name")
        if len(self.baseline_runs) != len(self.edited_runs):
            raise ConfigError("framing.baseline_runs and framing.edited_runs must pair one to one")
        if set(self.baseline_runs) & set(self.edited_runs):
            raise ConfigError("framing: a run cannot be both a baseline and an edited run")
        if not isinstance(self.frame, str) or not self.frame.strip():
            raise ConfigError("framing.frame must be non-empty text")
        if not isinstance(self.joiner, str) or " " in self.joiner.strip():
            raise ConfigError("framing.joiner must be one word or empty")
        for name in ("lowercase_first_words", "already_framed_prefixes", "other_frames"):
            if any(not isinstance(v, str) or not v.strip() for v in getattr(self, name)):
                raise ConfigError(f"framing.{name} entries must be non-empty strings")
        if len(set(self.removed_frames)) != len(self.removed_frames):
            raise ConfigError("framing.other_frames must not repeat a frame or ``frame``")
        tolerance = self.recorded_tolerance
        if isinstance(tolerance, bool) or not isinstance(tolerance, (int, float)) or tolerance <= 0:
            raise ConfigError(f"framing.recorded_tolerance must be > 0, got {tolerance!r}")

    @property
    def removed_frames(self) -> tuple[str, ...]:
        """Every opening removed from an edited summary, longest first."""
        return tuple(sorted((self.frame, *self.other_frames), key=len, reverse=True))


#: An arm name: lower-case letters, digits and underscores.
_ARM_NAME = re.compile(r"[a-z0-9_]+")


@dataclass(frozen=True, slots=True)
class ArmConfig:
    """One system in the Lead-1 control (D-208): a name and its finished runs, one per seed.

    Attributes:
        name: Lower-case letters, digits and underscores, e.g. ``t6_p50_s1``. Required.
        runs: Run ids under ``run.output_root``; an article's scores are averaged over them.
            Required; no repeats.
    """

    name: str
    runs: tuple[str, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not _ARM_NAME.fullmatch(self.name):
            raise ConfigError(
                f"lead_control arm names use a-z, 0-9 and underscores, got {self.name!r}"
            )
        if not self.runs or any(not isinstance(r, str) or not r for r in self.runs):
            raise ConfigError(f"lead_control arm {self.name!r} needs a non-empty list of runs")
        if len(set(self.runs)) != len(self.runs):
            raise ConfigError(f"lead_control arm {self.name!r} repeats a run")


@dataclass(frozen=True, slots=True)
class ComparisonConfig:
    """One paired comparison in the Lead-1 control: ``arm`` minus ``against``, per article.

    Attributes:
        arm: An arm name, or ``lead1`` for each article's first sentence. Required.
        against: An arm name, or ``lead1``. Required; differs from ``arm``.
    """

    arm: str
    against: str

    def __post_init__(self) -> None:
        if self.arm == self.against:
            raise ConfigError(f"lead_control compares {self.arm!r} with itself")


@dataclass(frozen=True, slots=True)
class InteractionConfig:
    """How far two parts' effects fail to add up, per article (D-209).

    The interaction is ``both - first - second + neither``: zero when the effect of ``both``
    over ``neither`` is the sum of each part's effect alone.

    Attributes:
        both: The arm with both parts. Required.
        first: The arm with the first part only. Required.
        second: The arm with the second part only. Required.
        neither: The arm with neither part. Required; the four arms differ.
    """

    both: str
    first: str
    second: str
    neither: str

    def __post_init__(self) -> None:
        arms = (self.both, self.first, self.second, self.neither)
        if len(set(arms)) != len(arms):
            raise ConfigError(f"lead_control interaction needs four different arms: {arms}")

    @property
    def name(self) -> str:
        """The key it is reported under."""
        return f"interaction_{self.first}_{self.second}"


@dataclass(frozen=True, slots=True)
class LeadControlConfig:
    """The Lead-1 control (D-208): finished runs compared with each article's first sentence.

    Each article's first sentence is the Lead-1 summary. It is scored only when a comparison
    names ``lead1``; every arm's scores are the ones its runs recorded. Nothing is generated.

    Attributes:
        arms: The systems compared, each with its runs. Required; names unique and not ``lead1``.
        comparisons: The paired comparisons reported, each naming arms or ``lead1``. Required.
        metrics: Registered metrics the Lead-1 summaries are scored with; their keys are read from
            every arm's ``metrics.csv``. Required.
        interactions: Two-part interactions reported beside the comparisons, each naming four
            arms (D-209). Empty: none.
        bootstrap: The confidence-interval settings (D-115).
    """

    arms: tuple[ArmConfig, ...]
    comparisons: tuple[ComparisonConfig, ...]
    metrics: tuple[str, ...]
    interactions: tuple[InteractionConfig, ...] = ()
    bootstrap: BootstrapConfig = field(default_factory=BootstrapConfig)

    def __post_init__(self) -> None:
        names = [arm.name for arm in self.arms]
        if not names:
            raise ConfigError("lead_control.arms must name at least one arm")
        if len(set(names)) != len(names) or LEAD1 in names:
            raise ConfigError(f"lead_control arm names must be unique and not {LEAD1!r}: {names}")
        runs = [run for arm in self.arms for run in arm.runs]
        if len(set(runs)) != len(runs):
            raise ConfigError("lead_control: a run belongs to more than one arm")
        if not self.comparisons:
            raise ConfigError("lead_control.comparisons must name at least one comparison")
        known = {*names, LEAD1}
        for comparison in self.comparisons:
            unknown = sorted({comparison.arm, comparison.against} - known)
            if unknown:
                raise ConfigError(f"lead_control.comparisons name unknown arms: {unknown}")
        if not self.metrics or any(not isinstance(m, str) or not m for m in self.metrics):
            raise ConfigError("lead_control.metrics must be a non-empty list of names")
        if len(set(self.metrics)) != len(self.metrics):
            raise ConfigError("lead_control.metrics must not repeat a name")
        for interaction in self.interactions:
            arms = {interaction.both, interaction.first, interaction.second, interaction.neither}
            unknown = sorted(arms - set(names))
            if unknown:
                raise ConfigError(f"lead_control.interactions name unknown arms: {unknown}")
        keys = [interaction.name for interaction in self.interactions]
        if len(set(keys)) != len(keys):
            raise ConfigError("lead_control.interactions repeats a pair of parts")

    @property
    def scores_lead1(self) -> bool:
        """Whether any comparison needs the Lead-1 summaries, and so the metrics."""
        return any(LEAD1 in (c.arm, c.against) for c in self.comparisons)


@dataclass(frozen=True, slots=True)
class CostRunConfig:
    """One finished run whose cost the T6 cost comparison reads (D-205).

    Attributes:
        name: Lower-case letters, digits and underscores, e.g. ``p10``. Required.
        run: The run id under ``run.output_root``. Required.
    """

    name: str
    run: str

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not _ARM_NAME.fullmatch(self.name):
            raise ConfigError(f"edit_cost names use a-z, 0-9 and underscores, got {self.name!r}")
        if not isinstance(self.run, str) or not self.run:
            raise ConfigError(f"edit_cost entry {self.name!r} needs a run id")


@dataclass(frozen=True, slots=True)
class EditCostConfig:
    """What each T6 edit and each T5 fine-tune cost, with the credential wait left out (D-205).

    An edit is charged its recorded editor dollars (D-202) and the instance hours it worked: its
    recorded wall clock less the time it waited for new credentials (D-201), at its recorded
    hourly rate. A fine-tune is charged its recorded training GPU-hours at the same rate.

    Attributes:
        instance_usd_per_hour: US dollars per instance hour. Every edit's recorded rate must equal
            it, so edits and fine-tunes are priced alike. Required; > 0.
        edits: T6 weight-editing runs. Required; names and runs unique.
        fine_tunes: T5 training runs. Required; names and runs unique.
    """

    instance_usd_per_hour: float
    edits: tuple[CostRunConfig, ...]
    fine_tunes: tuple[CostRunConfig, ...]

    def __post_init__(self) -> None:
        rate = self.instance_usd_per_hour
        if isinstance(rate, bool) or not isinstance(rate, (int, float)) or not rate > 0:
            raise ConfigError(f"edit_cost.instance_usd_per_hour must be > 0, got {rate!r}")
        if not self.edits or not self.fine_tunes:
            raise ConfigError("edit_cost needs at least one edit and one fine-tune")
        entries = (*self.edits, *self.fine_tunes)
        names = [entry.name for entry in entries]
        runs = [entry.run for entry in entries]
        if len(set(names)) != len(names) or len(set(runs)) != len(runs):
            raise ConfigError("edit_cost repeats a name or a run")


@dataclass(frozen=True, slots=True)
class ClaimSystemConfig:
    """One system in the claim-by-claim check (D-211): its name, label and source run.

    Attributes:
        name: Lower-case letters, digits and underscores, e.g. ``t6_p10``. Required.
        system: The ``system`` the labelling run recorded for it: the topology, with ``+`` and the
            prompt template when not the default. Required.
        run: The source run id the labelling run read. Required.
    """

    name: str
    system: str
    run: str

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not _ARM_NAME.fullmatch(self.name):
            raise ConfigError(
                f"claim_check system names use a-z, 0-9 and underscores, got {self.name!r}"
            )
        for field_name in ("system", "run"):
            value = getattr(self, field_name)
            if not isinstance(value, str) or not value.strip():
                raise ConfigError(f"claim_check system {self.name!r} needs a {field_name}")


@dataclass(frozen=True, slots=True)
class ClaimCheckConfig:
    """The claim-by-claim check (D-211): a finished labelling run's claims, paired by article.

    The labelling run (``metrics.judge_check`` on the ground-truth branch) split each summary into
    claims and marked each supported or not. Nothing is labelled here: the counts are read from
    its ``metrics.csv`` and each system is compared with ``baseline``.

    Attributes:
        check_dir: The labelling run's directory, absolute or under the repository. Required.
        systems: The systems compared. Required; names, systems and runs unique.
        baseline: The system every other is compared with. Required; one of ``systems``.
        labelers: Label keys in the labelling run's columns (``claude_opus_5``); the first is the
            one D-211's reading uses. Required; no repeats.
        bootstrap: The confidence-interval settings (D-115).
    """

    check_dir: str
    systems: tuple[ClaimSystemConfig, ...]
    baseline: str
    labelers: tuple[str, ...]
    bootstrap: BootstrapConfig = field(default_factory=BootstrapConfig)

    def __post_init__(self) -> None:
        if not isinstance(self.check_dir, str) or not self.check_dir.strip():
            raise ConfigError("claim_check.check_dir must name the labelling run's directory")
        if len(self.systems) < 2:
            raise ConfigError("claim_check.systems must name at least two systems")
        for attr in ("name", "system", "run"):
            values = [getattr(s, attr) for s in self.systems]
            if len(set(values)) != len(values):
                raise ConfigError(f"claim_check.systems repeat a {attr}: {values}")
        if self.baseline not in {s.name for s in self.systems}:
            raise ConfigError(f"claim_check.baseline {self.baseline!r} is not one of the systems")
        if not self.labelers or any(not isinstance(k, str) or not k for k in self.labelers):
            raise ConfigError("claim_check.labelers must be a non-empty list of label keys")
        if len(set(self.labelers)) != len(self.labelers):
            raise ConfigError("claim_check.labelers must not repeat a key")


@dataclass(frozen=True, slots=True)
class HypothesisDatasetConfig:
    """One dataset in the hypothesis tests (D-244): the cost analyses that list its runs.

    Attributes:
        name: Short name the results are reported under, e.g. ``xsum``. Required; a-z, 0-9, ``_``.
        configs: Analysis configs (paths under the repository) whose ``analysis.runs`` are read.
            Required. With more than one, every topology but the trained one must list the same
            runs in each, and the trained topology's gain is averaged over the configs (one per
            T5 adapter on RAGTruth, D-244).
    """

    name: str
    configs: tuple[str, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not _ARM_NAME.fullmatch(self.name):
            raise ConfigError(
                f"hypotheses dataset names use a-z, 0-9 and underscores, got {self.name!r}"
            )
        if not self.configs or any(not isinstance(c, str) or not c for c in self.configs):
            raise ConfigError(f"hypotheses dataset {self.name!r} needs a non-empty list of configs")
        if len(set(self.configs)) != len(self.configs):
            raise ConfigError(f"hypotheses dataset {self.name!r} repeats a config")


@dataclass(frozen=True, slots=True)
class HeterogeneousPairConfig:
    """A heterogeneous topology and its homogeneous counterpart, for H3 (D-244).

    Attributes:
        heterogeneous: The topology with each role on its own backbone, e.g. ``t3_debate``; its
            runs name one backbone. Required.
        homogeneous: The same topology with every role on the cell's backbone, e.g.
            ``t3_debate_homo``; must be one of ``levels``. Required.
    """

    heterogeneous: str
    homogeneous: str

    def __post_init__(self) -> None:
        if not self.heterogeneous or not self.homogeneous:
            raise ConfigError("hypotheses.pairs entries name two topologies")
        if self.heterogeneous == self.homogeneous:
            raise ConfigError(f"hypotheses.pairs compares {self.heterogeneous!r} with itself")


@dataclass(frozen=True, slots=True)
class HypothesisConfig:
    """The pooled tests of H1 to H5a and the per-cell table marks (D-234, D-244).

    Every gain is a topology's MiniCheck gain over the baseline on the same backbone, items paired
    and seeds averaged within an item as in the result tables (D-115; kept pairs only when the
    dataset's configs set ``pair_exclude``, D-162). Each bootstrap resample draws one set of items
    per dataset and uses it for every topology and backbone of that dataset.

    Attributes:
        datasets: The datasets pooled over. Required; names unique.
        levels: H1's topologies in order of elaboration, the baseline first (rank 0). The levels
            after the first are the orchestrated topologies of H2, H4 and H5a. Required; >= 3.
        trained_topology: The topology trained once (T5), compared in H5a.
        pairs: Heterogeneous topologies and their homogeneous counterparts, for H3. Required.
        metric: The ``metrics.csv`` key every gain is taken on.
        tokens_key: The ``metrics.csv`` key with an item's tokens over all its calls (H4).
        holm_alpha: Family-wise error rate for Holm's procedure over H1 to H5a. Safe range: (0, 1);
            D-234 fixes 0.05.
        fdr_q: False-discovery rate for Benjamini-Hochberg over the table cells. Safe range:
            (0, 1); D-234 fixes 0.05.
        bootstrap: The resampling settings (D-115).
    """

    datasets: tuple[HypothesisDatasetConfig, ...]
    levels: tuple[str, ...]
    pairs: tuple[HeterogeneousPairConfig, ...]
    trained_topology: str = "t5_rl_agent"
    metric: str = "minicheck"
    tokens_key: str = "total_tokens"
    holm_alpha: float = 0.05
    fdr_q: float = 0.05
    bootstrap: BootstrapConfig = field(default_factory=BootstrapConfig)

    def __post_init__(self) -> None:
        names = [d.name for d in self.datasets]
        if not names or len(set(names)) != len(names):
            raise ConfigError(f"hypotheses.datasets must be non-empty with unique names: {names}")
        if len(self.levels) < 3 or len(set(self.levels)) != len(self.levels):
            raise ConfigError("hypotheses.levels must name at least three different topologies")
        if self.trained_topology in self.levels:
            raise ConfigError("hypotheses.trained_topology must not be one of the levels")
        if not self.pairs:
            raise ConfigError("hypotheses.pairs must name at least one pair (H3)")
        for pair in self.pairs:
            if pair.homogeneous not in self.levels[1:]:
                raise ConfigError(f"hypotheses.pairs: {pair.homogeneous!r} is not a level")
            if pair.heterogeneous in (*self.levels, self.trained_topology):
                raise ConfigError(f"hypotheses.pairs: {pair.heterogeneous!r} is already tested")
        for name in ("holm_alpha", "fdr_q"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ConfigError(f"hypotheses.{name} must be a number, got {value!r}")
            if not 0.0 < value < 1.0:
                raise ConfigError(f"hypotheses.{name} must lie in (0, 1), got {value!r}")

    @property
    def baseline(self) -> str:
        """The topology every gain is taken against (rank 0 of ``levels``)."""
        return self.levels[0]

    @property
    def orchestrated(self) -> tuple[str, ...]:
        """The levels after the baseline: the per-request orchestration topologies."""
        return self.levels[1:]


#: The stages of the error analysis (D-245).
_ERROR_TYPE_STAGES = ("pilot", "full", "agreement")


@dataclass(frozen=True, slots=True)
class ErrorTypeConfig:
    """The FRANK error types of the ground-truth set's unsupported claims (D-245).

    Every claim the primary labeler marked unsupported, in an output whose ground truth is
    unfaithful, gets one FRANK category from a Claude labeler on Bedrock (region
    ``metrics.claude_judge.aws_region``). Which claims are unsupported is taken as it stands.

    Attributes:
        stage: ``pilot`` labels ``pilot_size`` claims for a read-through; ``full`` labels every
            claim, writes the rates and comparisons, and draws the human check; ``agreement``
            compares a full run's labels with the human's, calling no model.
        check_run: Repository-relative directory of the finished ground-truth check (D-172).
        ground_truth_run: Repository-relative directory of its ground-truth step (D-213).
        claims_labeler: Column key of the labeler whose claims are typed (``claims_<key>``).
        model: Bedrock model or inference-profile ID of the error-type labeler, pinned to a dated
            version (D-245).
        prompt_version: Instruction, a key of ``claude_judge.ERROR_TYPE_PROMPTS``.
        temperature: Sampling temperature. Safe range: [0, 1]; D-245 fixes 0.
        max_tokens: Output-token cap per call. Safe range: >= 100; a reply cut off is retried.
        max_concurrent_requests: Calls in flight at once. Changes speed only. Safe range: >= 1.
        retries: Further attempts after a reply that is cut off or unreadable. D-245 fixes 1.
        pilot_size: Claims the pilot labels, drawn at random. Safe range: >= 1.
        pilot_seed: Seed of the pilot's draw.
        human_check_size: Claims drawn for the blind human check. Safe range: >= 1.
        human_check_seed: Seed of that draw and of its order.
        human_check_cap: Most claims drawn from one category while others have claims left.
        baseline: The system every comparison is taken against.
        compared: The systems compared with the baseline.
        fdr_q: False-discovery rate for Benjamini-Hochberg over the comparisons. Safe range:
            (0, 1); D-245 fixes 0.05.
        labels_run: Repository-relative directory of the full run the agreement stage reads.
        human_labels: Repository-relative CSV of the human's categories for that run's human
            check (``check_id``, ``human_category``, ``human_note``).
        bootstrap: Paired resampling over the articles (D-115).
    """

    check_run: str
    ground_truth_run: str
    stage: str = "full"
    claims_labeler: str = "claude_opus_5"
    model: str = "us.anthropic.claude-sonnet-4-5-20250929-v1:0"
    prompt_version: str = "xsum_error_type@v3"
    temperature: float = 0.0
    max_tokens: int = 300
    max_concurrent_requests: int = 8
    retries: int = 1
    pilot_size: int = 20
    pilot_seed: int = 0
    human_check_size: int = 60
    human_check_seed: int = 1
    human_check_cap: int = 10
    baseline: str = "t0_single_agent"
    compared: tuple[str, ...] = ("t1_self_refine", "t5_rl_agent")
    fdr_q: float = 0.05
    labels_run: str = ""
    human_labels: str = ""
    bootstrap: BootstrapConfig = field(default_factory=BootstrapConfig)

    def __post_init__(self) -> None:
        group = "error_types"
        if self.stage not in _ERROR_TYPE_STAGES:
            raise ConfigError(f"{group}.stage must be one of {', '.join(_ERROR_TYPE_STAGES)}")
        for name in ("check_run", "ground_truth_run", "claims_labeler", "model", "prompt_version"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ConfigError(f"{group}.{name} must be a non-empty string")
        if self.stage == "agreement" and not (self.labels_run and self.human_labels):
            raise ConfigError(f"{group}: the agreement stage needs labels_run and human_labels")
        if isinstance(self.temperature, bool) or not isinstance(self.temperature, (int, float)):
            raise ConfigError(f"{group}.temperature must be a number")
        if not 0.0 <= self.temperature <= 1.0:
            raise ConfigError(f"{group}.temperature must lie in [0, 1]")
        if type(self.max_tokens) is not int or self.max_tokens < 100:
            raise ConfigError(f"{group}.max_tokens must be an integer >= 100")
        for name in (
            "max_concurrent_requests",
            "pilot_size",
            "human_check_size",
            "human_check_cap",
        ):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ConfigError(f"{group}.{name} must be an integer >= 1")
        for name in ("retries", "pilot_seed", "human_check_seed"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 0:
                raise ConfigError(f"{group}.{name} must be an integer >= 0")
        if not self.compared or self.baseline in self.compared:
            raise ConfigError(f"{group}.compared must be non-empty and exclude the baseline")
        if len(set(self.compared)) != len(self.compared):
            raise ConfigError(f"{group}.compared must not repeat a system")
        if isinstance(self.fdr_q, bool) or not isinstance(self.fdr_q, (int, float)):
            raise ConfigError(f"{group}.fdr_q must be a number")
        if not 0.0 < self.fdr_q < 1.0:
            raise ConfigError(f"{group}.fdr_q must lie in (0, 1)")


@dataclass(frozen=True, slots=True)
class PreambleTopologyConfig:
    """One topology's runs in the preamble check (D-248).

    Attributes:
        topology: The topology's name, as in the run IDs.
        runs: Its run IDs, one per seed. Required; unique.
    """

    topology: str
    runs: tuple[str, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.topology, str) or not self.topology.strip():
            raise ConfigError("preamble.topologies: every topology needs a name")
        if not self.runs or len(set(self.runs)) != len(self.runs):
            raise ConfigError(f"preamble.topologies[{self.topology}].runs: non-empty and unique")


@dataclass(frozen=True, slots=True)
class PreambleConfig:
    """The preamble check (D-248): finished outputs re-scored with an opening line removed.

    An output's first line is a preamble when it starts with one of ``starts`` (ignoring case)
    and ends with a colon, and text follows it. Each such output is scored as written and with
    the line removed; every other output keeps the score its run recorded. Nothing is generated.

    Attributes:
        topologies: The topologies compared, each with its runs. Required; names unique.
        baseline: The topology every gain is taken against; one of ``topologies``.
        metric: The registered metric to score with, and the ``metrics.csv`` key it writes.
        starts: First words that open a preamble line, e.g. "Here is".
        recorded_tolerance: Largest difference allowed between a score as written here and the
            score its run recorded; a larger one fails the run (D-206). Safe range: > 0.
        progress_every: Texts scored between progress lines in the log. Changes logging only.
            Safe range: >= 1.
        bootstrap: The confidence-interval settings (D-115).
    """

    topologies: tuple[PreambleTopologyConfig, ...]
    baseline: str = "t0_single_agent"
    metric: str = "minicheck"
    starts: tuple[str, ...] = ("Here is", "Here's", "Here’s")
    recorded_tolerance: float = 0.02
    progress_every: int = 100
    bootstrap: BootstrapConfig = field(default_factory=BootstrapConfig)

    def __post_init__(self) -> None:
        if type(self.progress_every) is not int or self.progress_every < 1:
            raise ConfigError("preamble.progress_every must be an integer >= 1")
        names = [t.topology for t in self.topologies]
        if not names or len(set(names)) != len(names):
            raise ConfigError(f"preamble.topologies must be non-empty and unique: {names}")
        if self.baseline not in names:
            raise ConfigError(f"preamble.baseline {self.baseline!r} is not one of the topologies")
        if not self.starts or any(not isinstance(s, str) or not s.strip() for s in self.starts):
            raise ConfigError("preamble.starts must be non-empty strings")
        if not isinstance(self.metric, str) or not self.metric.strip():
            raise ConfigError("preamble.metric must be a metric name")
        tolerance = self.recorded_tolerance
        if isinstance(tolerance, bool) or not isinstance(tolerance, (int, float)) or tolerance <= 0:
            raise ConfigError(f"preamble.recorded_tolerance must be > 0, got {tolerance!r}")
