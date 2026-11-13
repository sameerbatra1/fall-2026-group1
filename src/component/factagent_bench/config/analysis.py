"""Analyses of finished runs: which runs are read and how gains are bootstrapped (D-115, D-206)."""

from __future__ import annotations

from dataclasses import dataclass, field

from .validation import ConfigError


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
    """

    task: str
    runs: tuple[str, ...]
    metrics: tuple[str, ...]
    length_metrics: tuple[str, ...] = ()
    baseline: str = "t0_single_agent"
    bootstrap: BootstrapConfig = field(default_factory=BootstrapConfig)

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
        for name in ("lowercase_first_words", "already_framed_prefixes"):
            if any(not isinstance(v, str) or not v.strip() for v in getattr(self, name)):
                raise ConfigError(f"framing.{name} entries must be non-empty strings")
        tolerance = self.recorded_tolerance
        if isinstance(tolerance, bool) or not isinstance(tolerance, (int, float)) or tolerance <= 0:
            raise ConfigError(f"framing.recorded_tolerance must be > 0, got {tolerance!r}")
