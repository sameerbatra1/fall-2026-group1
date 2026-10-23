"""The dataset group: pinned source and frozen evaluation-sample recipe."""

from __future__ import annotations

import re
from dataclasses import dataclass

from ..seeding import MAX_SEED
from .validation import ConfigError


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
    hf_config: str | None = None  # Hub dataset config name; None or non-empty (D-035).
    dedupe_sources: bool = False  # Keep only the lowest id among identical sources (D-035).
    # Drop rows whose source text also appears in this split, so a training article is never an
    # evaluation article (D-055). None, or a split other than `split`.
    exclude_sources_from_split: str | None = None
    n_samples: int = 500  # Frozen evaluation size; >= n_strata.
    n_strata: int = 3  # Within-dataset length quantiles; >= 1.
    stratify_by: str = "whitespace_words"  # Tokenizer-independent length measure.
    sample_seed: int = 123  # Isolated sampling seed; 0 through MAX_SEED, inclusive.
    min_source_words: int = 20  # Inclusive source-length floor; >= 0.
    max_source_words: int | None = None  # Inclusive ceiling; None or >= min_source_words.
    # Outputs cite passages as [1][2]; metrics other than citation metrics score them with the
    # markers removed (D-126). False for every Tier 1 dataset.
    strip_citations: bool = False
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
        if self.hf_config is not None and (
            not isinstance(self.hf_config, str) or not self.hf_config.strip()
        ):
            raise ConfigError("data.hf_config must be None or a non-empty string")
        if type(self.dedupe_sources) is not bool:
            raise ConfigError("data.dedupe_sources must be a boolean")
        if type(self.strip_citations) is not bool:
            raise ConfigError("data.strip_citations must be a boolean")
        excluded = self.exclude_sources_from_split
        if excluded is not None and (
            not isinstance(excluded, str) or not excluded.strip() or excluded == self.split
        ):
            raise ConfigError(
                "data.exclude_sources_from_split must be None or a split other than data.split"
            )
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
