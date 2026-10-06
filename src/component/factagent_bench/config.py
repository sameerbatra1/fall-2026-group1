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
from typing import Any, TypeVar, Union, get_args, get_origin, get_type_hints

import yaml

from .seeding import MAX_SEED

__all__ = [
    "AgentConfig",
    "ConfigError",
    "DataConfig",
    "RunConfig",
    "LoggingConfig",
    "MetricsConfig",
    "SamplingConfig",
    "SeedingConfig",
    "ServingConfig",
    "TopologyConfig",
    "ExperimentConfig",
    "load_config",
    "load_group",
    "apply_overrides",
    "to_dict",
]

_LOG_LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL")

T = TypeVar("T")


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
        output_root: Where run directories are created. Committed to git (D-031).
        known_owners: Accepted values for ``owner``. An unknown name raises rather than being
            recorded, so a typo or an agent-invented value fails loudly.
    """

    owner: str
    seed: int = 0
    output_root: str = "results"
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
        flush_metrics_every: Flush ``metrics.csv`` every N records. 1 means every record, so a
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
    hf_config: str | None = None  # Hub dataset config name; None or non-empty (D-035).
    dedupe_sources: bool = False  # Keep only the lowest id among identical sources (D-035).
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
        if self.hf_config is not None and (
            not isinstance(self.hf_config, str) or not self.hf_config.strip()
        ):
            raise ConfigError("data.hf_config must be None or a non-empty string")
        if type(self.dedupe_sources) is not bool:
            raise ConfigError("data.dedupe_sources must be a boolean")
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
class SamplingConfig:
    """Generation limits shared by every topology and backbone.

    Temperature, top-p, top-k and repetition penalty are deliberately absent: every backbone
    decodes with its own shipped defaults (D-011).

    Attributes:
        max_tokens: Completion cap per model call (D-012). Every response's finish reason is
            recorded, and the share of outputs stopped by this cap is reported. Safe range: >= 1.
    """

    max_tokens: int = 256

    def __post_init__(self) -> None:
        if type(self.max_tokens) is not int or self.max_tokens < 1:
            raise ConfigError(
                f"sampling.max_tokens must be an integer >= 1, got {self.max_tokens!r}"
            )


@dataclass(frozen=True, slots=True)
class ServingConfig:
    """How backbones are served and reached (D-008, D-013, D-014).

    Per-backbone details -- repository, pinned revision, quantization, context length -- live in
    ``model_registry.csv``, not here. Secrets and the endpoint URL reach code only through
    environment variables; config holds their names, never their values.

    Attributes:
        client: Registered serving client name.
        model_registry: Path to ``model_registry.csv``, relative to the repository root.
        env_file: Path to the local ``.env`` file, relative to the repository root. May be absent.
        endpoint_env: Name of the environment variable holding the vLLM endpoint URL.
        token_env: Name of the environment variable holding the HuggingFace access token.
        request_timeout_s: Seconds before one model call is abandoned and recorded as failed.
            Safe range: > 0.
        startup_timeout_s: Seconds to wait for a vLLM server to report healthy. Safe range: > 0.
        check_prompt: Connectivity probe sent by ``check_backbone.py``. Never scored.
    """

    client: str = "vllm_openai"
    model_registry: str = "src/model_registry.csv"
    env_file: str = ".env"
    endpoint_env: str = "FACTAGENT_VLLM_URL"
    token_env: str = "HF_TOKEN"
    request_timeout_s: float = 120.0
    startup_timeout_s: float = 600.0
    check_prompt: str = "Reply with one word: ready."

    def __post_init__(self) -> None:
        text_fields = (
            "client",
            "model_registry",
            "env_file",
            "endpoint_env",
            "token_env",
            "check_prompt",
        )
        for name in text_fields:
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ConfigError(f"serving.{name} must be a non-empty string")
        for name in ("request_timeout_s", "startup_timeout_s"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
                raise ConfigError(f"serving.{name} must be a positive number, got {value!r}")


_SHA40 = re.compile(r"[0-9a-f]{40}")
_SHA256 = re.compile(r"[0-9a-f]{64}")


def _check_text(group: str, obj: Any, names: tuple[str, ...]) -> None:
    for name in names:
        value = getattr(obj, name)
        if not isinstance(value, str) or not value.strip():
            raise ConfigError(f"{group}.{name} must be a non-empty string")


def _check_digest(group: str, obj: Any, names: tuple[str, ...], pattern: re.Pattern[str]) -> None:
    for name in names:
        value = getattr(obj, name)
        if not isinstance(value, str) or not pattern.fullmatch(value):
            raise ConfigError(
                f"{group}.{name} must be a lowercase hex digest of the pinned artifact"
            )


def _check_positive(group: str, obj: Any, names: tuple[str, ...]) -> None:
    for name in names:
        value = getattr(obj, name)
        if type(value) is not int or value < 1:
            raise ConfigError(f"{group}.{name} must be an integer >= 1, got {value!r}")


@dataclass(frozen=True, slots=True)
class SummaCConfig:
    """SummaC-ZS and SummaC-Conv, every value inherited from the official code (D-018, D-028).

    Attributes:
        nli_model: NLI checkpoint used by both variants ("vitc").
        nli_revision: Pinned commit of ``nli_model``.
        entailment_index: Position of entailment in the NLI output.
        contradiction_index: Position of contradiction in the NLI output.
        min_sentence_chars: Sentences of this many characters or fewer are dropped. Safe: >= 0.
        max_document_sentences: Only the first N article sentences are scored.
        max_input_tokens: Length each (article sentence, summary sentence) pair is encoded to.
        truncation: Truncation strategy the official tokenizer call resolved to.
        half_precision: Run the NLI model in float16 on CUDA, as the official code does.
        batch_size: Sentence pairs per NLI forward pass.
        conv_bins: SummaC-Conv histogram bin edges; strictly increasing from 0.0 to 1.0.
        conv_max_summary_sentences: Summary sentences SummaC-Conv reads.
        conv_checkpoint_url: SummaC-Conv weights at a pinned commit.
        conv_checkpoint_sha256: Digest the downloaded weights must match.
    """

    nli_model: str = "tals/albert-xlarge-vitaminc-mnli"
    nli_revision: str = "3082ba54344bd9ddada2be1c5e9b4131721d2a5d"
    entailment_index: int = 0
    contradiction_index: int = 1
    min_sentence_chars: int = 10
    max_document_sentences: int = 100
    max_input_tokens: int = 500
    truncation: str = "longest_first"
    half_precision: bool = True
    batch_size: int = 128
    conv_bins: tuple[float, ...] = (
        0.0,
        0.01,
        0.02,
        0.03,
        0.04,
        0.07,
        0.13,
        0.37,
        0.90,
        0.91,
        0.92,
        0.93,
        0.94,
        0.95,
        0.955,
        0.96,
        0.965,
        0.97,
        0.975,
        0.98,
        0.985,
        0.99,
        0.995,
        1.0,
    )
    conv_max_summary_sentences: int = 10
    conv_checkpoint_url: str = (
        "https://raw.githubusercontent.com/tingofurro/summac/"
        "525cb081993ad1c872d73a9d5d46ea3c3f73c24f/summac_conv_vitc_sent_perc_e.bin"
    )
    conv_checkpoint_sha256: str = "cd880581f59bd47b8968c7f48d754cd617dfe9b256d8d76fdcbc0fa4a3b3c6fe"

    def __post_init__(self) -> None:
        _check_text("metrics.summac", self, ("nli_model", "conv_checkpoint_url"))
        _check_digest("metrics.summac", self, ("nli_revision",), _SHA40)
        _check_digest("metrics.summac", self, ("conv_checkpoint_sha256",), _SHA256)
        _check_positive(
            "metrics.summac",
            self,
            (
                "max_document_sentences",
                "max_input_tokens",
                "batch_size",
                "conv_max_summary_sentences",
            ),
        )
        indices = (self.entailment_index, self.contradiction_index)
        if any(type(i) is not int or not 0 <= i <= 2 for i in indices) or len(set(indices)) != 2:
            raise ConfigError("metrics.summac label indices must be two distinct integers in 0..2")
        if type(self.min_sentence_chars) is not int or self.min_sentence_chars < 0:
            raise ConfigError("metrics.summac.min_sentence_chars must be a non-negative integer")
        if self.truncation not in ("longest_first", "only_first", "only_second"):
            raise ConfigError("metrics.summac.truncation must be a tokenizer truncation strategy")
        bins = self.conv_bins
        if (
            len(bins) < 2
            or bins[0] != 0.0
            or bins[-1] != 1.0
            or any(b <= a for a, b in zip(bins, bins[1:], strict=False))
        ):
            raise ConfigError("metrics.summac.conv_bins must increase strictly from 0.0 to 1.0")


@dataclass(frozen=True, slots=True)
class AlignScoreConfig:
    """AlignScore-large in its default ``nli_sp`` mode, inherited from the official code (D-023).

    Attributes:
        checkpoint_repo: HuggingFace repository holding the official checkpoints.
        checkpoint_revision: Pinned commit of ``checkpoint_repo``.
        checkpoint_file: Checkpoint file within the repository.
        checkpoint_sha256: Digest the checkpoint must match.
        backbone: Model whose configuration and tokenizer the checkpoint was trained on.
        backbone_revision: Pinned commit of ``backbone``.
        chunk_words: Target article-chunk size in whitespace words.
        batch_size: (chunk, sentence) pairs per forward pass.
    """

    checkpoint_repo: str = "yzha/AlignScore"
    checkpoint_revision: str = "8509e78d25bb914939fc585c626500c9b2944249"
    checkpoint_file: str = "AlignScore-large.ckpt"
    checkpoint_sha256: str = "ff4336312b377edcbcdad5694a2d09d73dc4225422c0422d810aa7e78485e32d"
    backbone: str = "FacebookAI/roberta-large"
    backbone_revision: str = "722cf37b1afa9454edce342e7895e588b6ff1d59"
    chunk_words: int = 350
    batch_size: int = 32

    def __post_init__(self) -> None:
        _check_text("metrics.alignscore", self, ("checkpoint_repo", "checkpoint_file", "backbone"))
        _check_digest(
            "metrics.alignscore", self, ("checkpoint_revision", "backbone_revision"), _SHA40
        )
        _check_digest("metrics.alignscore", self, ("checkpoint_sha256",), _SHA256)
        _check_positive("metrics.alignscore", self, ("chunk_words", "batch_size"))


@dataclass(frozen=True, slots=True)
class MiniCheckConfig:
    """MiniCheck-Flan-T5-Large through the authors' package (D-024).

    Attributes:
        model: HuggingFace repository of the checkpoint.
        revision: Pinned commit of ``model``.
        chunk_words: Article chunk size in whitespace words; whole sentences are kept.
        max_input_tokens: Encoder input length for (chunk, claim).
        batch_size: Chunks per forward pass.
        threshold: Support probability above which a claim is labelled supported. Safe: (0, 1).
    """

    model: str = "lytang/MiniCheck-Flan-T5-Large"
    revision: str = "96eafd01cee2d16cf81aaa2fb226b14f422a37b3"
    chunk_words: int = 500
    max_input_tokens: int = 2048
    batch_size: int = 16
    threshold: float = 0.5

    def __post_init__(self) -> None:
        _check_text("metrics.minicheck", self, ("model",))
        _check_digest("metrics.minicheck", self, ("revision",), _SHA40)
        _check_positive(
            "metrics.minicheck", self, ("chunk_words", "max_input_tokens", "batch_size")
        )
        if not isinstance(self.threshold, (int, float)) or not 0.0 < self.threshold < 1.0:
            raise ConfigError("metrics.minicheck.threshold must lie strictly between 0 and 1")


@dataclass(frozen=True, slots=True)
class FactCCConfig:
    """FactCC through the HuggingFace conversion of the original checkpoint (D-025).

    Attributes:
        model: HuggingFace repository of the checkpoint.
        revision: Pinned commit of ``model``.
        max_input_tokens: Length each (article, summary) pair is padded and truncated to.
        batch_size: Pairs per forward pass. Inputs are padded to a fixed length, so it changes
            speed only (D-030).
    """

    model: str = "manueldeprada/FactCC"
    revision: str = "c7b3148015d4ddc263f6e2acb2689e90ac061669"
    max_input_tokens: int = 512
    batch_size: int = 16

    def __post_init__(self) -> None:
        _check_text("metrics.factcc", self, ("model",))
        _check_digest("metrics.factcc", self, ("revision",), _SHA40)
        _check_positive("metrics.factcc", self, ("max_input_tokens", "batch_size"))


@dataclass(frozen=True, slots=True)
class RougeLConfig:
    """ROUGE-L against the reference summary (D-026).

    Attributes:
        use_stemmer: Porter-stem tokens before matching. The library default is False.
    """

    use_stemmer: bool = False


@dataclass(frozen=True, slots=True)
class BertScoreConfig:
    """BERTScore at its English default (D-019).

    Attributes:
        model: Embedding model; the library's English default.
        revision: Pinned commit of ``model``.
        num_layers: Layer whose representations are compared; the library's value for the model.
    """

    model: str = "FacebookAI/roberta-large"
    revision: str = "722cf37b1afa9454edce342e7895e588b6ff1d59"
    num_layers: int = 17

    def __post_init__(self) -> None:
        _check_text("metrics.bertscore", self, ("model",))
        _check_digest("metrics.bertscore", self, ("revision",), _SHA40)
        _check_positive("metrics.bertscore", self, ("num_layers",))


@dataclass(frozen=True, slots=True)
class MetricValidationConfig:
    """Published data and numbers each metric port is validated against (D-018, D-023 to D-025).

    Attributes:
        xsumfaith_url: XSumFaith annotation file at a pinned commit.
        xsumfaith_sha256: Digest the annotation file must match.
        xsum_path: XSum dataset supplying the XSumFaith articles.
        xsum_revision: Pinned commit of ``xsum_path``.
        threshold_percentile_step: Percentile spacing of SummaC's threshold search.
        aggrefact_repo: LLM-AggreFact dataset repository.
        aggrefact_revision: Pinned commit of ``aggrefact_repo``.
        aggrefact_file: Test split file within the repository.
        aggrefact_sha256: Digest the test file must match.
        aggrefact_dataset: Subset of LLM-AggreFact used for MiniCheck.
        target_summac_zs_bacc: Laban et al. 2022, Table 2, XSumFaith.
        target_summac_conv_bacc: Laban et al. 2022, Table 2, XSumFaith.
        target_alignscore_auc: Zha et al. 2023, Table 2, XSumFaith, AlignScore-large.
        target_factcc_auc: Zha et al. 2023, Table 2, XSumFaith, FactCC.
        target_minicheck_bacc: Tang et al. 2024, Table 2, AggreFact-XSum, MiniCheck-FT5.
    """

    xsumfaith_url: str = (
        "https://raw.githubusercontent.com/google-research-datasets/xsum_hallucination_annotations/"
        "4abdbb2c807cb93c1df1188a1992d20a55cdcc34/hallucination_annotations_xsum_summaries.csv"
    )
    xsumfaith_sha256: str = "fa7fb66a36cc0f32ede4135985d0d65591dc2a8d21103a0bacd0583d77d4c8ea"
    xsum_path: str = "EdinburghNLP/xsum"
    xsum_revision: str = "7d4d486c2f8ef850b1a11aead99b894ff3dd7da9"
    threshold_percentile_step: float = 0.2
    aggrefact_repo: str = "lytang/LLM-AggreFact"
    aggrefact_revision: str = "981dfd0bd8e58e7238a9ab92b2e6ea44bce918e4"
    aggrefact_file: str = "data/test-00000-of-00001.parquet"
    aggrefact_sha256: str = "ba6976c3da990a9d7b11670efaf4e3c93c1bd0530061ec742afd6b2d5bce698c"
    aggrefact_dataset: str = "AggreFact-XSum"
    target_summac_zs_bacc: float = 58.4
    target_summac_conv_bacc: float = 66.4
    target_alignscore_auc: float = 75.8
    target_factcc_auc: float = 55.1
    target_minicheck_bacc: float = 74.3

    def __post_init__(self) -> None:
        group = "metrics.validation"
        _check_text(
            group,
            self,
            ("xsumfaith_url", "xsum_path", "aggrefact_repo", "aggrefact_file", "aggrefact_dataset"),
        )
        _check_digest(group, self, ("xsum_revision", "aggrefact_revision"), _SHA40)
        _check_digest(group, self, ("xsumfaith_sha256", "aggrefact_sha256"), _SHA256)
        step = self.threshold_percentile_step
        if not isinstance(step, (int, float)) or not 0.0 < step < 100.0:
            raise ConfigError(f"{group}.threshold_percentile_step must lie in (0, 100)")


@dataclass(frozen=True, slots=True)
class MetricsConfig:
    """Every metric's configuration, plus where resident models run and cache (D-022).

    Attributes:
        device: Torch device for scorer models, e.g. "cuda" or "cpu".
        cache_dir: Local cache for artifacts not held by the HuggingFace cache. ``~`` is expanded.
        suite: Registered metrics every run scores, in order (D-022). ``summac`` emits both
            SummaC variants, so six names give the seven metrics.
        summac: SummaC-ZS and SummaC-Conv.
        alignscore: AlignScore.
        minicheck: MiniCheck.
        factcc: FactCC.
        rouge_l: ROUGE-L.
        bertscore: BERTScore.
        validation: Published data and targets for validating the ports.
    """

    device: str = "cuda"
    cache_dir: str = "~/.cache/factagent_bench/metrics"
    suite: tuple[str, ...] = ("summac", "factcc", "alignscore", "minicheck", "rouge_l", "bertscore")
    summac: SummaCConfig = field(default_factory=SummaCConfig)
    alignscore: AlignScoreConfig = field(default_factory=AlignScoreConfig)
    minicheck: MiniCheckConfig = field(default_factory=MiniCheckConfig)
    factcc: FactCCConfig = field(default_factory=FactCCConfig)
    rouge_l: RougeLConfig = field(default_factory=RougeLConfig)
    bertscore: BertScoreConfig = field(default_factory=BertScoreConfig)
    validation: MetricValidationConfig = field(default_factory=MetricValidationConfig)

    def __post_init__(self) -> None:
        _check_text("metrics", self, ("device", "cache_dir"))


@dataclass(frozen=True, slots=True)
class AgentConfig:
    """What one agent role binds at construction.

    Built by the benchmark runner from a resolved ``ExperimentConfig`` rather than read from YAML:
    each value is already decided elsewhere, and repeating it in a file would let the two drift.

    Attributes:
        dataset: Registered dataset name. Selects the role's prompt template (D-016).
        seed: Per-request sampling seed sent with every model call; the run's seed (D-003).
    """

    dataset: str
    seed: int

    def __post_init__(self) -> None:
        if not isinstance(self.dataset, str) or not self.dataset.strip():
            raise ConfigError("agent dataset must be a non-empty string")
        if type(self.seed) is not int or self.seed < 0:
            raise ConfigError(f"agent seed must be a non-negative integer, got {self.seed!r}")


@dataclass(frozen=True, slots=True)
class TopologyConfig:
    """What a topology binds at construction.

    Attributes:
        name: Registered topology name. Selected per cell by ``--topology`` rather than in YAML,
            so it is None in a config file and the runner fills it in before the run is recorded.
        max_rounds: Most feedback-and-refine rounds an iterating topology may run (D-051). Set in
            ``base.yaml``, never defaulted in code; None leaves it unset, which a single-pass
            topology accepts and an iterating one refuses. Safe range: >= 1.
    """

    name: str | None = None
    max_rounds: int | None = None

    def __post_init__(self) -> None:
        if self.name is not None and (not isinstance(self.name, str) or not self.name.strip()):
            raise ConfigError("topology name must be None or a non-empty string")
        rounds = self.max_rounds
        if rounds is not None and (type(rounds) is not int or rounds < 1):
            raise ConfigError(
                f"topology.max_rounds must be None or an integer >= 1, got {rounds!r}"
            )


@dataclass(frozen=True, slots=True)
class ExperimentConfig:
    """The root config. Everything a run needs, fully resolved.

    Attributes:
        name: Short config name, used in the run id.
        run: Per-run identity and output location.
        logging: Log destinations and verbosity.
        seeding: Determinism settings.
        sampling: Generation limits shared by every topology and backbone.
        serving: How backbones are served and reached.
        metrics: Every metric's configuration.
        topology: Topology parameters; the runner sets ``topology.name`` per cell.
        data: Dataset configuration, or None for infrastructure-only runs.
    """

    run: RunConfig
    name: str = "base"
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    seeding: SeedingConfig = field(default_factory=SeedingConfig)
    sampling: SamplingConfig = field(default_factory=SamplingConfig)
    serving: ServingConfig = field(default_factory=ServingConfig)
    metrics: MetricsConfig = field(default_factory=MetricsConfig)
    topology: TopologyConfig = field(default_factory=TopologyConfig)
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


def load_group(path: str | Path, group: str, cls: type[T], overrides: list[str] | None = None) -> T:
    """Load and validate one top-level config group without building a whole run config.

    For tools that are not runs -- such as the backbone check -- and so have no ``run.owner`` to
    supply. Composition, overrides and validation are exactly those of :func:`load_config`.

    Args:
        path: Path to a YAML config. Its ``defaults:`` list is resolved as usual.
        group: Top-level key to load, e.g. ``"serving"``.
        cls: The dataclass that group builds into.
        overrides: ``key.path=value`` strings applied after composition.

    Returns:
        The validated group. A group absent from the files is built from its dataclass defaults.

    Raises:
        ConfigError: On a missing file, an unknown key, or a value that fails validation.
    """
    data = apply_overrides(_load_yaml_tree(Path(path)), overrides)
    section = data.get(group, {})
    if not isinstance(section, dict):
        raise ConfigError(f"{group}: expected a mapping")
    return _build(cls, section, group)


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
