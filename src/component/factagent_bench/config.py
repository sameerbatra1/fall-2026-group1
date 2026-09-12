"""Configuration: frozen dataclasses plus the only config parser in the package.

All experiment parameters live in ``src/configs/*.yaml`` and compose from ``base.yaml`` via a
``defaults:`` list. YAML loads into frozen dataclasses -- typed, validated, immutable -- so that
``config.resolved.yaml`` written into a run directory is enough to reproduce the run on its own.
Nothing mutates a config mid-run, because nothing can.

A misspelled key raises. Silently falling back to a default is how a sweep runs for six hours at
settings nobody chose.

Only the config groups whose modules exist are defined here. Backbone, dataset, topology, metric
and reward groups arrive with their modules, each carrying the parameter table that was approved
for it.
"""

from __future__ import annotations

import dataclasses
import re
from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from types import UnionType
from typing import Any, Union, get_args, get_origin, get_type_hints

import yaml

from .seeding import MAX_SEED

__all__ = [
    "ConfigError",
    "DataConfig",
    "RunConfig",
    "LoggingConfig",
    "SeedingConfig",
    "ExperimentConfig",
    "load_config",
    "apply_overrides",
    "to_dict",
]

_LOG_LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL")


class ConfigError(ValueError):
    """Raised for an unknown key, a missing required field, or a value out of range."""


@dataclass(frozen=True, slots=True)
class RunConfig:
    """Per-run identity and output location.

    Attributes:
        owner: Who is running this. Required, no default -- an unattributed run must not be
            possible to start. Validated against ``known_owners``.
        seed: This run's seed. The reporting protocol is three seeds (0, 1, 2) with mean and
            standard deviation; the sweep driver supplies one per run, so a single run holds a
            single seed here. Safe range: any non-negative int.
        output_root: Where run directories are created. Git-ignored.
        known_owners: Accepted values for ``owner``. An unknown name raises rather than being
            recorded, so a typo or an agent-invented value fails loudly.
    """

    owner: str
    seed: int = 0
    output_root: str = "runs"
    known_owners: tuple[str, ...] = ("sameer", "kartik", "siddhanth")

    def __post_init__(self) -> None:
        if self.seed < 0:
            raise ConfigError(f"run.seed must be non-negative, got {self.seed}")
        if self.owner not in self.known_owners:
            allowed = ", ".join(self.known_owners)
            raise ConfigError(
                f"run.owner {self.owner!r} is not a known owner. Allowed: {allowed}. "
                f"Add yourself to run.known_owners if this is a new team member."
            )


@dataclass(frozen=True, slots=True)
class LoggingConfig:
    """Log destinations and verbosity.

    Attributes:
        console_level: Level for the stream a human is watching. Safe range: any level name.
        file_level: Level for ``run.log``. Kept more verbose than the console: the log file is
            the forensic record for a run that failed unattended.
        flush_metrics_every: Flush ``metrics.jsonl`` every N records. 1 means every record, so a
            crashed or OOM run keeps its partial evidence -- and those are exactly the runs the
            evidence is needed for. Safe range: >= 1.
    """

    console_level: str = "INFO"
    file_level: str = "DEBUG"
    flush_metrics_every: int = 1

    def __post_init__(self) -> None:
        for name, level in (("console_level", self.console_level), ("file_level", self.file_level)):
            if level.upper() not in _LOG_LEVELS:
                raise ConfigError(
                    f"logging.{name} must be one of {', '.join(_LOG_LEVELS)}, got {level!r}"
                )
        if self.flush_metrics_every < 1:
            raise ConfigError(
                f"logging.flush_metrics_every must be >= 1, got {self.flush_metrics_every}"
            )


@dataclass(frozen=True, slots=True)
class SeedingConfig:
    """Determinism settings.

    Attributes:
        deterministic: Whether to request bitwise-deterministic kernels via
            ``torch.use_deterministic_algorithms``. Default off, pending a team decision: it
            does nothing for vLLM-served inference, which runs in another process, and may raise
            rather than merely slow down on 4-bit QLoRA kernels. Enabling it also needs
            ``CUBLAS_WORKSPACE_CONFIG`` set before the process starts, which is a shellscript
            concern, not a Python one.
    """

    deterministic: bool = False


@dataclass(frozen=True, slots=True)
class DataConfig:
    """Pinned dataset and frozen evaluation-sample recipe; see decisions D-002, D-005, D-006.

    ``sample_ids=None`` permits explicit sample preparation only. Evaluation must replay
    frozen IDs. Tier and task are adapter properties and cannot be supplied as configuration.
    """

    name: str = "tier1_xsum"  # Registered adapter name; non-empty.
    hf_path: str = "EdinburghNLP/xsum"  # Public dataset repository; non-empty.
    hf_revision: str = "7d4d486c2f8ef850b1a11aead99b894ff3dd7da9"  # Immutable commit SHA.
    split: str = "test"  # Raw split to load; non-empty, with training separately gated.
    n_samples: int = 500  # Frozen evaluation size; >= n_strata.
    n_strata: int = 3  # Within-dataset length quantiles; >= 1.
    stratify_by: str = "whitespace_words"  # Tokenizer-independent length measure.
    sample_seed: int = 123  # Isolated sampling seed; 0 through MAX_SEED, inclusive.
    min_source_words: int = 20  # Inclusive source-length floor; >= 0.
    max_source_words: int | None = None  # Inclusive ceiling; None or >= min_source_words.
    sample_ids: tuple[str, ...] | None = None  # Ordered unique IDs; None before preparation.

    def __post_init__(self) -> None:
        for name in ("name", "hf_path", "split"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ConfigError(f"data.{name} must be a non-empty string")
        if not isinstance(self.hf_revision, str) or not re.fullmatch(
            r"[0-9a-f]{40}", self.hf_revision
        ):
            raise ConfigError("data.hf_revision must be an immutable 40-character commit SHA")
        for name in ("n_samples", "n_strata", "sample_seed", "min_source_words"):
            if type(getattr(self, name)) is not int:
                raise ConfigError(f"data.{name} must be an integer")
        if not 1 <= self.n_strata <= self.n_samples:
            raise ConfigError("data requires n_samples >= n_strata >= 1")
        if not 0 <= self.sample_seed <= MAX_SEED:
            raise ConfigError(f"data.sample_seed must be in [0, {MAX_SEED}]")
        if self.min_source_words < 0:
            raise ConfigError("data.min_source_words must be non-negative")
        if self.max_source_words is not None and (
            type(self.max_source_words) is not int or self.max_source_words < self.min_source_words
        ):
            raise ConfigError(
                "data.max_source_words must be None or an integer >= min_source_words"
            )
        if self.stratify_by != "whitespace_words":
            raise ConfigError("data.stratify_by must be whitespace_words")
        self._validate_sample_ids()

    def _validate_sample_ids(self) -> None:
        if self.sample_ids is None:
            return
        if not isinstance(self.sample_ids, tuple) or any(
            not isinstance(value, str) or not value.strip() for value in self.sample_ids
        ):
            raise ConfigError("data.sample_ids must be a tuple of non-empty strings")
        if len(self.sample_ids) != self.n_samples:
            raise ConfigError("data.sample_ids length must equal data.n_samples")
        if len(set(self.sample_ids)) != len(self.sample_ids):
            raise ConfigError("data.sample_ids must be unique")


@dataclass(frozen=True, slots=True)
class ExperimentConfig:
    """The root config. Everything a run needs, fully resolved.

    Attributes:
        name: Short config name, used in the run id.
        run: Per-run identity and output location.
        logging: Log destinations and verbosity.
        seeding: Determinism settings.
        data: Dataset configuration, or None for infrastructure-only runs.
    """

    run: RunConfig
    name: str = "base"
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    seeding: SeedingConfig = field(default_factory=SeedingConfig)
    data: DataConfig | None = None


def _is_optional(annotation: Any) -> bool:
    return get_origin(annotation) in (Union, UnionType) and type(None) in get_args(annotation)


def _non_none_arg(annotation: Any) -> Any:
    return next(a for a in get_args(annotation) if a is not type(None))


def _coerce(value: Any, annotation: Any, path: str) -> Any:
    """Convert a YAML or --set value to the annotated type.

    Args:
        value: The raw value from YAML or the command line.
        annotation: The dataclass field's type annotation.
        path: Dotted key path, for error messages.

    Returns:
        The value converted to the annotated type.

    Raises:
        ConfigError: If the value cannot be converted.
    """
    if _is_optional(annotation):
        if value is None or (isinstance(value, str) and value.lower() in ("none", "null", "")):
            return None
        annotation = _non_none_arg(annotation)

    if is_dataclass(annotation):
        if not isinstance(value, dict):
            raise ConfigError(f"{path}: expected a mapping")
        return _build(annotation, value, path)

    origin = get_origin(annotation)
    if origin is tuple:
        item_type, _ = get_args(annotation)
        if isinstance(value, str):
            value = [v.strip() for v in value.split(",") if v.strip()]
        if not isinstance(value, (list, tuple)):
            raise ConfigError(f"{path}: expected a list or comma-separated values")
        if item_type is str and any(not isinstance(v, str) for v in value):
            raise ConfigError(f"{path}: list entries must be strings")
        return tuple(_coerce(v, item_type, f"{path}[{i}]") for i, v in enumerate(value))

    if annotation is bool:
        if isinstance(value, bool):
            return value
        if isinstance(value, str) and value.lower() in ("true", "yes", "1"):
            return True
        if isinstance(value, str) and value.lower() in ("false", "no", "0"):
            return False
        raise ConfigError(f"{path}: cannot read {value!r} as a boolean")

    for target in (int, float, str):
        if annotation is target:
            if annotation is int and isinstance(value, bool):
                raise ConfigError(f"{path}: expected int, got boolean {value!r}")
            if annotation is int and isinstance(value, float) and not value.is_integer():
                raise ConfigError(f"{path}: expected int, got fractional value {value!r}")
            try:
                return target(value)
            except (TypeError, ValueError) as exc:
                raise ConfigError(f"{path}: cannot read {value!r} as {target.__name__}") from exc

    return value


def _build(cls: type, data: dict[str, Any], path: str = "") -> Any:
    """Recursively construct a frozen dataclass from a nested dict.

    Args:
        cls: The dataclass to construct.
        data: Mapping of field name to value.
        path: Dotted key path so far, for error messages.

    Returns:
        An instance of ``cls``.

    Raises:
        ConfigError: On an unknown key or a missing required field.
    """
    hints = get_type_hints(cls)
    known = {f.name for f in fields(cls)}
    unknown = set(data) - known
    if unknown:
        prefix = f"{path}." if path else ""
        raise ConfigError(
            f"unknown config key(s): {', '.join(sorted(prefix + k for k in unknown))}. "
            f"Valid keys here: {', '.join(sorted(known))}"
        )

    kwargs: dict[str, Any] = {}
    for f in fields(cls):
        key_path = f"{path}.{f.name}" if path else f.name
        annotation = hints[f.name]
        if f.name in data:
            kwargs[f.name] = _coerce(data[f.name], annotation, key_path)
        elif f.default is dataclasses.MISSING and f.default_factory is dataclasses.MISSING:
            raise ConfigError(
                f"missing required config key {key_path!r}. It has no default on purpose; "
                f"set it in a config file or pass --set {key_path}=<value>"
            )
    return cls(**kwargs)


def _deep_merge(base: dict[str, Any], overlay: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in overlay.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _load_yaml_tree(path: Path, seen: tuple[Path, ...] = ()) -> dict[str, Any]:
    """Load one YAML file and everything in its ``defaults:`` list, merged in order."""
    resolved = path.resolve()
    if resolved in seen:
        chain = " -> ".join(p.name for p in (*seen, resolved))
        raise ConfigError(f"circular defaults: {chain}")
    if not resolved.exists():
        raise ConfigError(f"config file not found: {resolved}")

    raw = yaml.safe_load(resolved.read_text()) or {}
    if not isinstance(raw, dict):
        raise ConfigError(f"{resolved.name}: top level must be a mapping")

    merged: dict[str, Any] = {}
    for stem in raw.pop("defaults", []) or []:
        parent = resolved.parent / f"{stem}.yaml"
        merged = _deep_merge(merged, _load_yaml_tree(parent, (*seen, resolved)))
    return _deep_merge(merged, raw)


def apply_overrides(data: dict[str, Any], overrides: list[str] | None) -> dict[str, Any]:
    """Apply ``key.path=value`` strings to a nested dict.

    Args:
        data: The merged config dict.
        overrides: Strings of the form ``run.seed=1``. None or empty is a no-op.

    Returns:
        A new dict with the overrides applied.

    Raises:
        ConfigError: If an override is not of the form ``key=value``.
    """
    result = dict(data)
    for item in overrides or []:
        if "=" not in item:
            raise ConfigError(f"override {item!r} must be of the form key.path=value")
        key_path, value = item.split("=", 1)
        node = result
        parts = key_path.strip().split(".")
        for part in parts[:-1]:
            child = node.get(part)
            node[part] = dict(child) if isinstance(child, dict) else {}
            node = node[part]
        node[parts[-1]] = value.strip()
    return result


def load_config(path: str | Path, overrides: list[str] | None = None) -> ExperimentConfig:
    """Load, compose, override and validate a config.

    Args:
        path: Path to a YAML config. Its ``defaults:`` list is resolved relative to its own
            directory.
        overrides: ``key.path=value`` strings applied after composition.

    Returns:
        A fully resolved, frozen ExperimentConfig.

    Raises:
        ConfigError: On a missing file, circular defaults, an unknown key, a missing required
            field, or a value that fails validation.
    """
    data = apply_overrides(_load_yaml_tree(Path(path)), overrides)
    return _build(ExperimentConfig, data)


def to_dict(cfg: Any) -> Any:
    """Convert a config back to plain nested dicts, for writing ``config.resolved.yaml``.

    Args:
        cfg: A config dataclass instance, or any nested value inside one.

    Returns:
        Plain dicts, lists and scalars, safe for ``yaml.safe_dump``.
    """
    if is_dataclass(cfg) and not isinstance(cfg, type):
        return {f.name: to_dict(getattr(cfg, f.name)) for f in fields(cfg)}
    if isinstance(cfg, (tuple, list)):
        return [to_dict(v) for v in cfg]
    if isinstance(cfg, Path):
        return str(cfg)
    return cfg
