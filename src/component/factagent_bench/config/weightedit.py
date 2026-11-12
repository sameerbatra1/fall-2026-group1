"""What a T6 weight-editing run binds: the editor, the tools' budgets and the sandbox (D-200)."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field

from .validation import ConfigError, _check_positive, _check_text

#: Effort levels the Messages API accepts.
_EFFORTS = ("low", "medium", "high", "xhigh", "max")
#: Compute dtypes the 4-bit model may run its matmuls in, as for training.
_COMPUTE_DTYPES = ("bfloat16", "float16", "float32")
#: Token counts a price is given for: the four the editor's usage reports for every turn.
_PRICED_TOKENS = (
    "input_tokens",
    "cache_creation_input_tokens",
    "cache_read_input_tokens",
    "output_tokens",
)


@dataclass(frozen=True, slots=True)
class WeightEditConfig:
    """T6: Claude edits a backbone's weights directly, with no gradient step (D-200).

    The method follows Takehi et al. 2026, Exp 8: a Python kernel over the weights with no forward
    pass, a small budget of forward passes, and a fresh conversation every ``handoff_turns``
    turns. ``forward_passes`` has no default on purpose: D-200 runs 10, 25 and 50.

    Attributes:
        forward_passes: Forward passes one run may spend (D-200: 10, 25 or 50). Safe range: >= 1.
        editor_model: Bedrock model ID of the editor (D-173, D-200).
        aws_region: Bedrock region. Credentials come from the standard AWS chain, never config.
        effort: Messages API effort of every editor call; ``max``, as the paper's Exp 8 (D-200).
        max_tokens: Output cap of one editor call; the model's own ceiling, so thinking at
            ``max`` is never cut off (D-200). Safe range: >= 1.
        max_retries: Client retries of a failed editor call, with the SDK's backoff; one of the
            paper's runs lost its model connection for 4.7 hours (D-200). Safe range: >= 0.
        credential_check_s: Seconds between checks for new AWS credentials while Bedrock rejects
            the current ones as expired or invalid (D-201). Affects waiting only. Safe: > 0.
        stream_retries: Times one turn's call is sent again after it breaks off on a server
            error or a dropped connection, which the SDK does not retry once a stream has opened;
            the p10 run of 2026-11-12 was lost to one such error (D-204). Safe range: >= 0.
        stream_retry_wait_s: Seconds to wait before each resend, in order; the last value is
            reused for any further resend (D-204). Affects waiting only. Safe range: each > 0.
        python_runs: Code runs one run may spend in the kernel; the paper's Exp 8. Safe: >= 1.
        python_timeout_s: Seconds one code run may take before it is interrupted (D-200).
            Safe range: > 0.
        python_memory_gb: Address-space cap of the kernel process, in GiB (D-200): 30 GiB of RAM
            less room for vLLM's host process. Also caps one ``inspect`` request's arrays, since
            the kernel must be able to load them. Safe range: >= 1.
        python_output_chars: Characters of one code run's output returned to the editor; the
            rest is cut, with a note (D-200). Safe range: >= 1.
        generate_max_articles: Most practice articles one ``generate`` pass may summarise; the
            paper's 512 practice problems. Safe range: >= 1.
        inspect_max_texts: Most texts one ``inspect`` pass may read; the paper's 1,024.
            Safe range: >= 1.
        feedback_metric: Registered metric that scores each ``generate`` summary against its
            article: AlignScore, so MiniCheck stays held out as the headline (D-048, D-200).
        summaries_shown: Summaries, with their articles, written into a ``generate`` pass's
            reply; every summary is also saved for the kernel (D-200). Safe range: >= 0.
        handoff_turns: Turns per conversation before the editor writes notes and a fresh
            conversation starts; the paper's 40. Safe range: >= 2.
        prompt_version: Version of the editor's prompts in ``weightedit/prompts.py``.
        edit_root: Where each run's working folder, current weights and final edit are written,
            one folder per run id. Outside the repository, as adapters are (D-053).
        quant_type: 4-bit format ``inspect`` loads the edited model in; the format serving uses
            (D-008, D-041).
        double_quant: Quantize the quantization constants too, as serving does (D-008, D-041).
        compute_dtype: Dtype the 4-bit model computes in during ``inspect`` (D-041).
        hidden_packages: Name prefixes of entries in the environment's ``site-packages`` that
            the kernel's sandbox masks, so the editor cannot read what else the project has
            installed or built (D-200).
        leak_patterns: Regular expressions that must not appear in anything the harness sends
            the editor; a hit marks the run as not a result (D-200).
        usd_per_mtok: US dollars per million editor tokens, keyed by the four token counts
            recorded per turn (``input_tokens``, ``cache_creation_input_tokens``,
            ``cache_read_input_tokens``, ``output_tokens``), to report what a run cost (D-202).
            Thinking is billed as output. Empty: no dollar cost is reported. Affects reporting
            only, never the run. Safe range: every key, each >= 0.
        instance_usd_per_hour: US dollars per hour of the machine the run holds for its whole
            wall clock, waiting on the editor included (D-202). None: no instance cost is
            reported. Affects reporting only. Safe range: >= 0.
    """

    forward_passes: int
    editor_model: str = "us.anthropic.claude-opus-5"
    aws_region: str = "us-east-1"
    effort: str = "max"
    max_tokens: int = 128000
    max_retries: int = 8
    credential_check_s: float = 60.0
    stream_retries: int = 5
    stream_retry_wait_s: tuple[float, ...] = (30.0, 60.0, 120.0, 240.0)
    python_runs: int = 300
    python_timeout_s: float = 600.0
    python_memory_gb: int = 20
    python_output_chars: int = 20000
    generate_max_articles: int = 512
    inspect_max_texts: int = 1024
    feedback_metric: str = "alignscore"
    summaries_shown: int = 20
    handoff_turns: int = 40
    prompt_version: str = "xsum_weight_edit@v1"
    edit_root: str = "~/.cache/factagent_bench/weight_edits"
    quant_type: str = "nf4"
    double_quant: bool = True
    compute_dtype: str = "bfloat16"
    hidden_packages: tuple[str, ...] = ()
    leak_patterns: tuple[str, ...] = ()
    usd_per_mtok: Mapping[str, float] = field(default_factory=dict)
    instance_usd_per_hour: float | None = None

    def __post_init__(self) -> None:
        group = "weightedit"
        _check_text(
            group,
            self,
            (
                "editor_model",
                "aws_region",
                "prompt_version",
                "edit_root",
                "quant_type",
                "feedback_metric",
            ),
        )
        _check_positive(
            group,
            self,
            (
                "forward_passes",
                "max_tokens",
                "python_runs",
                "python_memory_gb",
                "python_output_chars",
                "generate_max_articles",
                "inspect_max_texts",
            ),
        )
        if self.effort not in _EFFORTS:
            raise ConfigError(f"{group}.effort must be one of {', '.join(_EFFORTS)}")
        if self.compute_dtype not in _COMPUTE_DTYPES:
            raise ConfigError(
                f"{group}.compute_dtype must be one of {', '.join(_COMPUTE_DTYPES)}, "
                f"got {self.compute_dtype!r}"
            )
        for name in ("max_retries", "stream_retries", "summaries_shown"):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ConfigError(f"{group}.{name} must be an integer >= 0, got {value!r}")
        if type(self.handoff_turns) is not int or self.handoff_turns < 2:
            raise ConfigError(
                f"{group}.handoff_turns must be an integer >= 2: one turn writes the notes, "
                f"got {self.handoff_turns!r}"
            )
        for name in ("python_timeout_s", "credential_check_s"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
                raise ConfigError(f"{group}.{name} must be > 0, got {value!r}")
        if not self.stream_retry_wait_s or any(
            isinstance(w, bool) or not isinstance(w, (int, float)) or w <= 0
            for w in self.stream_retry_wait_s
        ):
            raise ConfigError(
                f"{group}.stream_retry_wait_s must be one or more numbers > 0, "
                f"got {self.stream_retry_wait_s!r}"
            )
        if not isinstance(self.double_quant, bool):
            raise ConfigError(f"{group}.double_quant must be true or false")
        if any(not isinstance(p, str) or not p.strip() for p in self.hidden_packages):
            raise ConfigError(f"{group}.hidden_packages entries must be non-empty strings")
        for pattern in self.leak_patterns:
            try:
                re.compile(pattern)
            except (re.error, TypeError) as exc:
                raise ConfigError(f"{group}.leak_patterns: {pattern!r} is not a regex") from exc
        if self.usd_per_mtok and set(self.usd_per_mtok) != set(_PRICED_TOKENS):
            raise ConfigError(
                f"{group}.usd_per_mtok must price exactly {', '.join(_PRICED_TOKENS)}, "
                f"got {sorted(self.usd_per_mtok)}"
            )
        prices = dict(self.usd_per_mtok)
        if self.instance_usd_per_hour is not None:
            prices["instance_usd_per_hour"] = self.instance_usd_per_hour
        for name, value in prices.items():
            if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0:
                raise ConfigError(f"{group}: price {name} must be a number >= 0, got {value!r}")
