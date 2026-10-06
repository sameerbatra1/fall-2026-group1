"""The sampling and serving groups: generation limits and how backbones are reached."""

from __future__ import annotations

from dataclasses import dataclass

from .validation import ConfigError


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
